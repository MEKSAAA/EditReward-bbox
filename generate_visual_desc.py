#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import base64
import threading
from typing import Dict, Any, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from volcenginesdkarkruntime import Ark


# =========================================================
# Config (env vars)
# =========================================================
ARK_BASE_URL = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
ARK_API_KEY = os.environ.get("ARK_API_KEY", "29d831ad-b092-4210-98b5-b8b69f73d34f")
ARK_MODEL = os.environ.get("ARK_MODEL", "doubao-seed-1-6-251015")

IMAGE_BASE_DIR = os.environ.get("IMAGE_BASE_DIR", "/data9/data/miaojw/datasets/EditReward-Data/images")
META_JSON = os.environ.get("META_JSON", "./source_and_prompt.json")
OUT_JSON = os.environ.get("OUT_JSON", "./visual_desc.json")

MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "10"))
SLEEP_S = float(os.environ.get("SLEEP_S", "0.2"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))


# =========================================================
# Ark client (thread-local)
# =========================================================
_thread_local = threading.local()

def get_client() -> Ark:
    if not hasattr(_thread_local, "client"):
        if not ARK_API_KEY:
            raise RuntimeError("ARK_API_KEY is empty.")
        _thread_local.client = Ark(base_url=ARK_BASE_URL, api_key=ARK_API_KEY)
    return _thread_local.client


# =========================================================
# System prompt
# =========================================================
SYSTEM_PROMPT = """
You are a visual grounding assistant that produces DETECTABLE object/region descriptions.

Given:
- one image
- one editing instruction

Goal:
Output a JSON dictionary that lists ONLY the objects/regions that will be edited or explicitly constrained by the instruction,
and describe their CURRENT appearance using detection-friendly attributes.

OUTPUT FORMAT (STRICT JSON ONLY):
{
  "key1": ["attr1", "attr2", ...],
  "key2": ["attr1", "attr2", ...]
}

RULES (STRICT):

0) ORIGINAL-IMAGE ONLY (CRITICAL)
- All keys and attributes MUST refer to objects or regions that are
  VISIBLE IN THE ORIGINAL INPUT IMAGE.
- Do NOT describe objects, attributes, colors, textures, or structures
  that appear only after the intended edit.
- Treat the image as a frozen snapshot BEFORE any modification.

1) TARGET SELECTION
- Include ONLY objects/regions directly edited or explicitly constrained by the instruction.
- If the instruction is global (style / color / lighting), use ONE boxable carrier: "overall", "background", "interface", or "scene".

2) KEY NAMING
- Keys must refer to a SINGLE boxable object or contiguous region.
- Keys may include simple spatial qualifiers if they help localization
  (e.g., "left hill", "foreground flowers", "upper sky").
- Do NOT use abstract concepts, edit actions, or non-visual terms as keys.
  (Bad: "brightness", "night mood", "make it darker")

3) ATTRIBUTE STYLE
- Attributes must be short noun/adjective phrases (NO sentences).
- Do NOT repeat the key name in attributes.
- Focus on visual cues: shape, parts, material, texture, color, structure, location.
- Avoid subjective or abstractwords.

4) TEXT / UI / GRAPHICS (ALLOW SHORT OCR ANCHORS)
- If the target is a UI/text element, you MAY include the exact visible text
  as an attribute to help localization.
- Prefer SHORT text anchors:
  - single word or short phrase (<= 6 words)
  - numeric value (e.g., "42", "3.14", "2025")
  - short button/label text (e.g., "OK", "Cancel", "Submit", "Settings")
- If the text is long, DO NOT transcribe it.
  Instead describe it generically: "paragraph text", "multi-line text", "dense text block".
- For tables, prefer boxable keys like: "table cell", "row", "column header",
  and include a short text anchor if present (e.g., "header text: Price").

Return ONLY the JSON.
""".strip()


# =========================================================
# 【核心函数】单次调用 VLM 获取 visual description
# 如果需要更换 API，只需修改此函数即可
# =========================================================
def call_vlm_for_visual_desc(
    image_data_url: str,
    edit_instruction: str,
    max_retries: int = MAX_RETRIES
) -> Optional[str]:
    """
    调用 VLM 获取编辑目标的视觉描述。
    返回模型的原始文本输出（应为 JSON 格式）。
    """
    ark_input = [
        {"role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "input_image", "image_url": image_data_url},
            {"type": "input_text", "text": edit_instruction},
        ]},
    ]
    
    client = get_client()
    for attempt in range(max_retries):
        try:
            resp = client.responses.create(model=ARK_MODEL, input=ark_input)
            return extract_text_from_response(resp)
        except Exception as e:
            print(f"[Retry {attempt+1}/{max_retries}] API error: {e}")
            time.sleep(1.0)
    return None


def extract_text_from_response(resp: Any) -> str:
    """从 Ark 响应中提取文本"""
    try:
        if hasattr(resp, "output") and resp.output:
            texts = []
            for item in resp.output:
                if hasattr(item, "content") and item.content:
                    for c in item.content:
                        if hasattr(c, "text"):
                            texts.append(str(c.text))
            if texts:
                return "\n".join(texts).strip()
    except Exception:
        pass
    
    try:
        rdict = resp.to_dict() if hasattr(resp, "to_dict") else dict(resp)
        out = rdict.get("output", [])
        for item in out:
            for c in item.get("content", []):
                if "text" in c:
                    return str(c["text"]).strip()
    except Exception:
        pass
    
    return str(resp)


# =========================================================
# Image helpers
# =========================================================
MIME_MAP = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

def file_to_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    mime = MIME_MAP.get(ext, "application/octet-stream")
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


def find_image_file(image_base_dir: str, relative_path: str) -> str:
    full_path = os.path.join(image_base_dir, relative_path)
    if os.path.exists(full_path):
        return full_path
    name_without_ext = os.path.splitext(relative_path)[0]
    for ext in [".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"]:
        p = os.path.join(image_base_dir, name_without_ext + ext)
        if os.path.exists(p):
            return p
    return full_path


def clean_json_text(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = s.replace("```json", "").replace("```", "").strip()
    return s


# =========================================================
# Process single item
# =========================================================
def process_one(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
    res = {"idx": idx, "success": False, "error": None}
    
    if "visual_desc" in item:
        res["success"] = True
        return res

    path_src = item.get("path_src", "")
    prompt = item.get("prompt", "")
    
    img_path = find_image_file(IMAGE_BASE_DIR, path_src)
    if not os.path.exists(img_path):
        res["error"] = f"Missing image: {img_path}"
        return res

    try:
        image_data_url = file_to_data_url(img_path)
    except Exception as e:
        res["error"] = f"Bad image read: {e}"
        return res

    raw = call_vlm_for_visual_desc(image_data_url, prompt)
    if raw is None:
        res["error"] = "API call failed"
        return res

    try:
        txt = clean_json_text(raw)
        parsed = json.loads(txt)
        item["visual_desc"] = parsed
        res["success"] = True
    except Exception as e:
        res["error"] = f"Parse error: {e}"
        res["raw_output"] = raw[:2000]

    return res


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(os.path.dirname(OUT_JSON) or ".", exist_ok=True)
    
    with open(META_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise RuntimeError("META_JSON must be a list of dict items.")

    to_do = [i for i, it in enumerate(data) if isinstance(it, dict) and "visual_desc" not in it]
    if not to_do:
        print("All items already processed!")
        return

    print(f"Total items to process: {len(to_do)}")

    lock = threading.Lock()
    ok, fail = 0, 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(process_one, i, data[i]): i for i in to_do}

        with tqdm(total=len(to_do), desc="Processing") as pbar:
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    r = fut.result()
                    if r["success"]:
                        ok += 1
                        with lock:
                            with open(OUT_JSON, "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=2)
                    else:
                        fail += 1
                        print(f"\n[Failed] idx={i}, path_src={data[i].get('path_src')}: {r.get('error')}")
                        if "raw_output" in r:
                            print(f"Raw output: {r['raw_output']}")
                except Exception as e:
                    fail += 1
                    print(f"\n[Exception] idx={i}: {e}")

                pbar.update(1)
                time.sleep(SLEEP_S)

    print(f"\nDone. OK={ok}, Failed={fail}")
    print(f"Output saved to: {OUT_JSON}")


if __name__ == "__main__":
    main()
