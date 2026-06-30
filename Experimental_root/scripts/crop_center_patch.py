#!/usr/bin/env python3
"""
Crop center patch from all images under a directory.

Example:
  python Experimental_root/scripts/crop_center_patch.py \
    --input_dir ./datasets/rxw-001/001_frames \
    --output_dir ./datasets/rxw-001/001_frames_center1024 \
    --patch_size 1024
"""

import argparse
import os
from pathlib import Path

import cv2


VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VALID_EXTS


def crop_center_patch(img, patch_size: int):
    h, w = img.shape[:2]
    if patch_size > h or patch_size > w:
        raise ValueError(f"patch_size={patch_size} exceeds image size ({h}, {w})")
    y0 = (h - patch_size) // 2
    x0 = (w - patch_size) // 2
    return img[y0:y0 + patch_size, x0:x0 + patch_size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="/WorkSpace/liuys/BSVD/datasets/rxw-001/001_frames_raw", help="Directory containing source images.")
    parser.add_argument("--output_dir", type=str, default="/WorkSpace/liuys/BSVD/datasets/rxw-001/001_frames_raw_center1024", help="Directory to save cropped images.")
    parser.add_argument("--patch_size", type=int, default=1024, help="Center crop size. Default: 1024.")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="If set, save all outputs directly in output_dir (no subfolder structure).",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    patch_size = int(args.patch_size)

    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {input_dir}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    image_paths = [p for p in input_dir.rglob("*") if is_image_file(p)]
    if len(image_paths) == 0:
        raise FileNotFoundError(f"No image files found under: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    ok_cnt = 0
    skip_cnt = 0
    for src_path in image_paths:
        img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] failed to read: {src_path}")
            skip_cnt += 1
            continue

        try:
            patch = crop_center_patch(img, patch_size)
        except ValueError as e:
            print(f"[WARN] skip {src_path}: {e}")
            skip_cnt += 1
            continue

        if args.flat:
            dst_path = output_dir / src_path.name
        else:
            rel = src_path.relative_to(input_dir)
            dst_path = output_dir / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)

        ok = cv2.imwrite(str(dst_path), patch)
        if not ok:
            print(f"[WARN] failed to write: {dst_path}")
            skip_cnt += 1
            continue
        ok_cnt += 1

    print(f"[DONE] cropped={ok_cnt}, skipped={skip_cnt}, output={output_dir}")


if __name__ == "__main__":
    main()

