import argparse
import os
import re
from typing import List

import numpy as np


def _sorted_by_number(file_paths: List[str]) -> List[str]:
    def key_fn(path: str):
        name = os.path.basename(path)
        digits = re.findall(r"\d+", name)
        if not digits:
            return (1, name)
        return (0, int("".join(digits)))

    return sorted(file_paths, key=key_fn)


def _discover_sequence_dirs(root_dir: str) -> List[str]:
    seq_dirs = []
    for root, _, files in os.walk(root_dir):
        npy_files = [f for f in files if f.endswith(".npy")]
        if npy_files:
            seq_dirs.append(root)
    return sorted(seq_dirs)


def _infer_layout_and_shape(arr: np.ndarray):
    if arr.ndim == 2:
        return "FHW", arr.shape
    if arr.ndim == 3 and arr.shape[0] == 3:
        return "FCHW", arr.shape
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return "FHWC", arr.shape
    raise ValueError(f"Unsupported frame shape: {arr.shape}")


def convert_sequence_dir(seq_dir: str, output_data_name: str, output_meta_name: str) -> None:
    frame_paths = _sorted_by_number(
        [os.path.join(seq_dir, f) for f in os.listdir(seq_dir) if f.endswith(".npy")]
    )
    if not frame_paths:
        return

    first = np.load(frame_paths[0])
    layout, frame_shape = _infer_layout_and_shape(first)
    dtype = first.dtype
    nframes = len(frame_paths)
    full_shape = (nframes,) + frame_shape

    mmap_path = os.path.join(seq_dir, output_data_name)
    meta_path = os.path.join(seq_dir, output_meta_name)

    mmap_arr = np.memmap(mmap_path, mode="w+", dtype=dtype, shape=full_shape)
    mmap_arr[0] = first

    for idx, p in enumerate(frame_paths[1:], start=1):
        arr = np.load(p)
        if arr.shape != frame_shape:
            raise ValueError(
                f"Inconsistent shape in {seq_dir}: first={frame_shape}, current={arr.shape} ({p})"
            )
        mmap_arr[idx] = arr

    mmap_arr.flush()

    meta = {
        "shape": full_shape,
        "dtype": str(dtype),
        "layout": layout,
        "source": "npy_sequence",
    }
    np.save(meta_path, meta, allow_pickle=True)


def main():
    parser = argparse.ArgumentParser(description="Pack per-frame npy sequences into per-sequence memmap files.")
    parser.add_argument("--root_dir", required=True, help="Dataset root to scan recursively for sequence dirs.")
    parser.add_argument("--output_data_name", default="frames.mmap", help="Memmap data file name.")
    parser.add_argument("--output_meta_name", default="frames_meta.npy", help="Meta file name.")
    args = parser.parse_args()

    seq_dirs = _discover_sequence_dirs(args.root_dir)
    print(f"Found {len(seq_dirs)} sequence directories under: {args.root_dir}")
    for i, seq_dir in enumerate(seq_dirs):
        print(f"[{i+1}/{len(seq_dirs)}] packing {seq_dir}")
        convert_sequence_dir(seq_dir, args.output_data_name, args.output_meta_name)
    print("Done.")


if __name__ == "__main__":
    main()
