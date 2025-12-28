import os
import io
import json
import glob
import argparse
from typing import Any, Dict, Optional, Set, Tuple, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from queue import Queue
import threading

import pandas as pd

try:
    from PIL import Image
except ImportError:
    raise ImportError("Please install pillow: pip install pillow")

# 可选：使用 tqdm 显示进度条
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("[INFO] Install tqdm for progress bar: pip install tqdm")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def basename_from_rel(rel_path: Optional[str]) -> Optional[str]:
    if not rel_path:
        return None
    return os.path.basename(rel_path.strip())


def save_image_obj(img_obj: Any, save_path: str) -> bool:
    """
    Supports common HF/parquet image encodings:
    - dict with {'bytes': ...}
    - dict with {'path': ...} (local path)
    - PIL.Image.Image
    Returns True if saved, False if cannot.
    """
    if img_obj is None or (isinstance(img_obj, float) and pd.isna(img_obj)):
        return False

    ensure_dir(os.path.dirname(save_path))

    try:
        # PIL image
        if isinstance(img_obj, Image.Image):
            img_obj.save(save_path)
            return True

        # dict encoding
        if isinstance(img_obj, dict):
            b = img_obj.get("bytes", None)
            if b is not None:
                im = Image.open(io.BytesIO(b))
                im.save(save_path)
                return True

            p = img_obj.get("path", None)
            if p is not None and os.path.exists(p):
                im = Image.open(p)
                im.save(save_path)
                return True

        # raw bytes
        if isinstance(img_obj, (bytes, bytearray)):
            im = Image.open(io.BytesIO(img_obj))
            im.save(save_path)
            return True
    except Exception as e:
        print(f"[WARN] Failed to save {save_path}: {e}")
        return False

    return False


def iter_parquet_rows(parquet_paths):
    for pq in parquet_paths:
        df = pd.read_parquet(pq)
        for row in df.to_dict(orient="records"):
            yield row


class ImageSaveTask:
    """封装一个图片保存任务"""
    __slots__ = ['img_obj', 'save_path', 'dedup_key']
    
    def __init__(self, img_obj, save_path, dedup_key):
        self.img_obj = img_obj
        self.save_path = save_path
        self.dedup_key = dedup_key


def process_image_task(task: ImageSaveTask) -> bool:
    """在线程池中执行的图片保存任务"""
    return save_image_obj(task.img_obj, task.save_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_dir", type=str, required=True, help="Directory containing *.parquet")
    ap.add_argument("--out_root", type=str, required=True, help="Output root directory for images")
    ap.add_argument("--jsonl_dir", type=str, default=None, help="Directory to save jsonl (default: script directory)")
    ap.add_argument("--jsonl_name", type=str, default="annotations.jsonl", help="Output jsonl filename")
    ap.add_argument("--workers", type=int, default=16, help="Number of parallel workers for image saving")
    ap.add_argument("--batch_size", type=int, default=1000, help="JSONL write buffer size")
    args = ap.parse_args()

    parquet_paths = sorted(glob.glob(os.path.join(args.parquet_dir, "*.parquet")))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found in: {args.parquet_dir}")

    out_root = args.out_root
    ensure_dir(out_root)
    # jsonl 保存位置：优先使用 --jsonl_dir，否则保存在脚本所在目录
    jsonl_dir = args.jsonl_dir if args.jsonl_dir else os.path.dirname(os.path.abspath(__file__))
    ensure_dir(jsonl_dir)
    jsonl_path = os.path.join(jsonl_dir, args.jsonl_name)

    # 去重集合（线程安全）
    saved_source_keys: Set[str] = set()
    saved_key_files: Set[Tuple[str, str]] = set()
    dedup_lock = Lock()

    n_rows = 0
    n_images_saved = 0
    images_saved_lock = Lock()

    # 收集所有记录和图片任务
    print("[INFO] Phase 1: Scanning parquet files and collecting tasks...")
    
    all_records: List[Dict[str, Any]] = []
    image_tasks: List[ImageSaveTask] = []

    # 首先遍历所有行，收集任务
    row_iter = iter_parquet_rows(parquet_paths)
    if HAS_TQDM:
        row_iter = tqdm(row_iter, desc="Scanning rows", unit="row")

    for row in row_iter:
        n_rows += 1

        key = row.get("key")
        if not key:
            continue

        key_dir = os.path.join(out_root, str(key))

        # source image
        source_rel = f"{key}/source.png"
        source_abs = os.path.join(out_root, source_rel)
        if key not in saved_source_keys:
            saved_source_keys.add(key)
            img_obj = row.get("source_img")
            if img_obj is not None and not (isinstance(img_obj, float) and pd.isna(img_obj)):
                image_tasks.append(ImageSaveTask(img_obj, source_abs, ('source', key)))

        # left / right images
        left_fn = basename_from_rel(row.get("left_img_rel")) or (
            f"{row.get('left_model','left')}_data_gen.png"
        )
        right_fn = basename_from_rel(row.get("right_img_rel")) or (
            f"{row.get('right_model','right')}_data_gen.png"
        )

        left_rel = f"{key}/{left_fn}"
        right_rel = f"{key}/{right_fn}"
        left_abs = os.path.join(out_root, left_rel)
        right_abs = os.path.join(out_root, right_rel)

        if (key, left_fn) not in saved_key_files:
            saved_key_files.add((key, left_fn))
            img_obj = row.get("left_output_image")
            if img_obj is not None and not (isinstance(img_obj, float) and pd.isna(img_obj)):
                image_tasks.append(ImageSaveTask(img_obj, left_abs, ('left', key, left_fn)))

        if (key, right_fn) not in saved_key_files:
            saved_key_files.add((key, right_fn))
            img_obj = row.get("right_output_image")
            if img_obj is not None and not (isinstance(img_obj, float) and pd.isna(img_obj)):
                image_tasks.append(ImageSaveTask(img_obj, right_abs, ('right', key, right_fn)))

        # 构建记录
        out_record: Dict[str, Any] = {
            "key": key,
            "unique_key": row.get("unique_key"),
            "pair_index": row.get("pair_index"),
            "instruction": row.get("instruction"),
            "left_model": row.get("left_model"),
            "right_model": row.get("right_model"),
            "left_overall_score": row.get("left_overall_score"),
            "left_instruction_following_score": row.get("left_instruction_following_score"),
            "left_quality_aesthetic_score": row.get("left_quality_aesthetic_score"),
            "right_overall_score": row.get("right_overall_score"),
            "right_instruction_following_score": row.get("right_instruction_following_score"),
            "right_quality_aesthetic_score": row.get("right_quality_aesthetic_score"),
            "vote_type": row.get("vote_type"),
            "metadata_index": row.get("metadata_index"),
            "source_image": source_rel,
            "left_image": left_rel,
            "right_image": right_rel,
        }
        all_records.append(out_record)

    print(f"[INFO] Collected {len(image_tasks)} image tasks from {n_rows} rows")

    # Phase 2: 并行保存图片
    print(f"[INFO] Phase 2: Saving images with {args.workers} workers...")
    
    if HAS_TQDM:
        pbar = tqdm(total=len(image_tasks), desc="Saving images", unit="img")
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_image_task, task): task for task in image_tasks}
        
        for future in as_completed(futures):
            try:
                if future.result():
                    n_images_saved += 1
            except Exception as e:
                task = futures[future]
                print(f"[WARN] Task failed for {task.save_path}: {e}")
            
            if HAS_TQDM:
                pbar.update(1)
    
    if HAS_TQDM:
        pbar.close()

    # Phase 3: 批量写入 JSONL
    print(f"[INFO] Phase 3: Writing JSONL ({len(all_records)} records)...")
    
    with open(jsonl_path, "w", encoding="utf-8") as fw:
        buffer = []
        for i, record in enumerate(all_records):
            buffer.append(json.dumps(record, ensure_ascii=False))
            if len(buffer) >= args.batch_size:
                fw.write("\n".join(buffer) + "\n")
                buffer.clear()
        if buffer:
            fw.write("\n".join(buffer) + "\n")

    print(f"[DONE] rows={n_rows}, images_saved={n_images_saved}")
    print(f"[DONE] jsonl={jsonl_path}")
    print(f"[DONE] images_root={out_root}")


if __name__ == "__main__":
    main()

