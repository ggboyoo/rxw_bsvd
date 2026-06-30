#!/usr/bin/env python3
"""
Add ``raw_packed_fp16.npy`` to existing flow_gt caches (no SEA-RAFT recompute).

Use when you already have ``flow_gt.npy`` but train CPU is high from mp4 decode::

    python Experimental_root/scripts/backfill_flow_raw_cache.py \\
        -opt options/train/fwts_flow_only_c64_raw.yml
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Experimental_root.data.isp import InvISP
from Experimental_root.data.video_dali_dataset import _collect_mp4_files_two_levels, pack_raw_to_4ch
from Experimental_root.scripts.precompute_teacher_flow_gt import _read_rgb_frame_bgr, _rgb_hwc_to_tensor
from Experimental_root.utils.flow_gt_cache import (
    FLOW_NPY,
    RAW_PACKED_NPY,
    is_flow_cache_complete,
    is_raw_cache_complete,
    load_meta,
    train_cache_dir,
)


@torch.no_grad()
def backfill_mp4(mp4_path: str, cache_dir: str, inv_isp: InvISP, device: torch.device) -> bool:
    if is_raw_cache_complete(cache_dir):
        return False
    if not is_flow_cache_complete(cache_dir):
        return False

    meta = load_meta(cache_dir)
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {mp4_path}")

    frames = []
    while True:
        rgb = _read_rgb_frame_bgr(cap)
        if rgb is None:
            break
        raw = inv_isp(_rgb_hwc_to_tensor(rgb, device))
        frames.append(pack_raw_to_4ch(raw).squeeze(0).detach().cpu().numpy().astype(np.float16))

    cap.release()
    flow = np.load(os.path.join(cache_dir, FLOW_NPY), mmap_mode="r")
    num_pairs = int(flow.shape[0])
    if len(frames) != num_pairs + 1:
        raise RuntimeError(
            f"{mp4_path}: frames={len(frames)} but flow pairs={num_pairs}"
        )

    meta["num_frames"] = len(frames)
    meta["has_raw_packed"] = True
    raw_arr = np.stack(frames, axis=0)
    np.save(os.path.join(cache_dir, RAW_PACKED_NPY), raw_arr)
    import json

    with open(os.path.join(cache_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    opt_path = args.opt if os.path.isabs(args.opt) else os.path.join(_REPO_ROOT, args.opt)
    with open(opt_path, "r", encoding="utf-8") as f:
        opt = yaml.safe_load(f)

    cache_root = opt["datasets"]["train"].get("flow_gt_cache_root") or opt.get("train", {}).get(
        "flow_gt_cache_root"
    )
    if not os.path.isabs(cache_root):
        cache_root = os.path.join(_REPO_ROOT, cache_root)

    trainset_dir = opt["datasets"]["train"]["trainset_dir"]
    if not os.path.isabs(trainset_dir):
        trainset_dir = os.path.join(_REPO_ROOT, trainset_dir)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    teacher_opt = opt.get("train", {}).get("flow_teacher_opt", {}).get("rgb_isp_opt", {})
    inv_isp = InvISP(
        r_gain=float(teacher_opt.get("r_gain", 1.8)),
        b_gain=float(teacher_opt.get("b_gain", 1.5)),
        gamma=float(teacher_opt.get("gamma", 2.2)),
    ).to(device)

    mp4s = _collect_mp4_files_two_levels(trainset_dir)
    n = 0
    for mp4 in tqdm(mp4s, desc="backfill raw_packed"):
        rel = os.path.relpath(mp4, trainset_dir)
        cdir = train_cache_dir(cache_root, rel)
        try:
            if backfill_mp4(mp4, cdir, inv_isp, device):
                n += 1
        except Exception as e:
            print(f"FAILED {mp4}: {e}")
    print(f"Done. backfilled {n} / {len(mp4s)} videos under {cache_root}/train/")
