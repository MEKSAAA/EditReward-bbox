#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import time
import base64
import threading
from typing import Dict, Any, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm
from PIL import Image

from volcenginesdkarkruntime import Ark


# =========================================================
# Config (env vars)
# =========================================================
ARK_BASE_URL = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
ARK_API_KEY = os.environ.get("ARK_API_KEY", "")  
ARK_MODEL = os.environ.get("ARK_MODEL", "doubao-seed-1-6-251015")

IMAGE_BASE_DIR = os.environ.get("IMAGE_BASE_DIR", "/data9/data/miaojw/datasets/EditReward-Data/images")
IN_JSON = os.environ.get("IN_JSON", "./visual_desc.json")
OUT_JSON = os.environ.get("OUT_JSON", "./editreward_bbox.json")

MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "10"))
SLEEP_S = float(os.environ.get("SLEEP_S", "0.1"))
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
# 【核心函数】单次调用 VLM 获取 bbox
# 如果需要更换 API，只需修改此函数即可
# =========================================================
def call_vlm_for_bbox(
    image_data_url: str,
    visual_desc: Dict[str, List[str]],
    edit_instruction: str,
    max_retries: int = MAX_RETRIES
) -> Optional[str]:
    # 构建 prompt
    categories = list(visual_desc.keys())
    desc_lines = [f"- {cat}: {'; '.join(attrs)}" if isinstance(attrs, list) and attrs else f"- {cat}"
                  for cat, attrs in visual_desc.items()]
    
    user_text = f"""
Please detect all objects or regions in the image that belong to the following categories: "{'、'.join(categories)}".

The visual description for each category is provided below:
{chr(10).join(desc_lines)}

Reference editing instruction (for contextual understanding only):
{edit_instruction}

For each detected object or region, output its category and bounding box in the following format:
[
  {{"category": category, "bbox": "<bbox>xmin, ymin, xmax, ymax</bbox>"}},
  {{"category": category, "bbox": "<bbox>xmin, ymin, xmax, ymax</bbox>"}}
]

Important rules:
1. You MUST output exactly one bounding box for EACH category listed above.
2. If a category corresponds to a global region (e.g., overall, scene, background), output the full-image bounding box:
   <bbox>0, 0, 1000, 1000</bbox>
3. The bbox should be [xmin,ymin,xmax,ymax] normalized to 0-1000.
4. Never drop or skip a category.
5. The "category" field MUST exactly match one of the provided category names.
"""
    
    # 构建请求
    ark_input = [{"role": "user", "content": [
        {"type": "input_image", "image_url": image_data_url},
        {"type": "input_text", "text": user_text},
    ]}]
    
    # 调用 API（带重试）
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
    # 尝试属性访问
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
    
    # 尝试 dict 访问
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


# =========================================================
# BBox 解析与转换
# =========================================================
def parse_bbox_response(raw_text: str, expected_keys: List[str]) -> Optional[Dict[str, List[float]]]:
    """解析 bbox 响应，返回 {category: [x1,y1,x2,y2]} 坐标范围 0-1000"""
    result = {}
    
    # 正则匹配（支持逗号或空格分隔）
    categories = re.findall(r'"category"\s*:\s*"?([^",}\]]+)"?', raw_text)
    bboxes = re.findall(r'<bbox>\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)\s*</bbox>', raw_text)
    
    if len(categories) == len(bboxes):
        for cat, bbox in zip(categories, bboxes):
            result[cat.strip()] = [float(x) for x in bbox]
    else:
        # 备用解析
        pattern = r'\{\s*"category"\s*:\s*"?([^",}\]]+)"?\s*,\s*"bbox"\s*:\s*"<bbox>\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)\s*</bbox>"?\s*\}'
        for m in re.findall(pattern, raw_text):
            result[m[0].strip()] = [float(m[1]), float(m[2]), float(m[3]), float(m[4])]
    
    if not result:
        return None
    
    missing = set(expected_keys) - set(result.keys())
    if missing:
        print(f"[Warning] Missing keys: {missing}")
    
    return result


def bbox_1000_to_px(b: List[float], w: int, h: int) -> List[int]:
    """将 0-1000 坐标转换为像素坐标"""
    def clamp(v, lo, hi): return max(lo, min(hi, v))
    
    x1, y1, x2, y2 = [clamp(float(v), 0, 1000) for v in b]
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    
    px = [int(x1 * w / 1000), int(y1 * h / 1000), int(x2 * w / 1000), int(y2 * h / 1000)]
    px = [clamp(px[0], 0, w-1), clamp(px[1], 0, h-1), clamp(px[2], 0, w-1), clamp(px[3], 0, h-1)]
    
    # 确保至少 1px
    if px[2] <= px[0]: px[2] = min(w-1, px[0]+1)
    if px[3] <= px[1]: px[3] = min(h-1, px[1]+1)
    return px


def validate_bbox_dict(d: Any) -> bool:
    """验证 bbox dict 格式"""
    if not isinstance(d, dict) or not d:
        return False
    for v in d.values():
        if not (isinstance(v, list) and len(v) == 4):
            return False
        try:
            floats = [float(x) for x in v]
            if any(x != x for x in floats):  # NaN check
                return False
        except Exception:
            return False
    return True


# =========================================================
# Process one item
# =========================================================
def process_one(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
    res = {"idx": idx, "success": False, "error": None}

    path_src = item.get("path_src", "")
    prompt = item.get("prompt", "")
    visual_desc = item.get("visual_desc")

    if not path_src or not isinstance(visual_desc, dict) or not visual_desc:
        res["error"] = "Missing path_src / visual_desc"
        return res

    if "bbox_px" in item:
        res["success"] = True
        return res

    img_path = find_image_file(IMAGE_BASE_DIR, path_src)
    if not os.path.exists(img_path):
        res["error"] = f"Missing image: {img_path}"
        return res

    try:
        image_data_url = file_to_data_url(img_path)
    except Exception as e:
        res["error"] = f"Bad image read: {e}"
        return res

    keys = list(visual_desc.keys())
    raw = call_vlm_for_bbox(image_data_url, visual_desc, prompt)
    if raw is None:
        res["error"] = "API call failed"
        return res

    parsed = parse_bbox_response(raw, keys)
    if parsed is None or not validate_bbox_dict(parsed):
        res["error"] = "Failed to parse bbox response"
        res["raw_output"] = raw[:2000]
        return res

    # 转换为像素坐标
    im = Image.open(img_path)
    w, h = im.size
    item["bbox_px"] = {k: bbox_1000_to_px(v, w, h) for k, v in parsed.items()}
    res["success"] = True
    return res


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    with open(IN_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise RuntimeError("IN_JSON must be a list of dict items.")

    to_do = [i for i, it in enumerate(data) if isinstance(it, dict) and "visual_desc" in it and "bbox_px" not in it]
    if not to_do:
        print("All items already have bbox.")
        return

    print(f"Total items to process: {len(to_do)}")

    lock = threading.Lock()
    ok, fail = 0, 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(process_one, i, data[i]): i for i in to_do}

        with tqdm(total=len(to_do), desc="BBox Grounding") as pbar:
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
    print(f"JSON saved to: {OUT_JSON}")


if __name__ == "__main__":
    main()
