#!/usr/bin/env python3
"""
Offline SEA-RAFT flow GT for flow-only training (avoids GPU OOM during train).

Usage (from repo root)::
    python Experimental_root/scripts/precompute_teacher_flow_gt.py \\
        -opt options/train/fwts_flow_only_c64_raw.yml

Checks cache under ``train.flow_gt_cache_root``; runs teacher only for missing entries.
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
from Experimental_root.data.utils_common import get_imagenames, open_sequence
from Experimental_root.data.video_dali_dataset import _collect_mp4_files_two_levels, pack_raw_to_4ch
from Experimental_root.teachers.sea_raft_flow_teacher import build_sea_raft_flow_teacher
from Experimental_root.utils.flow_gt_cache import (
    is_raw_cache_complete,
    load_meta,
    save_flow_cache,
    train_cache_dir,
    val_cache_dir,
)


def _read_rgb_frame_bgr(cap: cv2.VideoCapture) -> np.ndarray:
    ok, bgr = cap.read()
    if not ok:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def _rgb_hwc_to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device=device)


@torch.no_grad()
def _rgb_hwc_to_packed_fp16(inv_isp: InvISP, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """One frame HWC float RGB -> packed 4ch half-res float16 numpy [4, Hp, Wp]."""
    raw = inv_isp(_rgb_hwc_to_tensor(rgb, device))
    packed = pack_raw_to_4ch(raw).squeeze(0)
    return packed.detach().cpu().numpy().astype(np.float16)


@torch.no_grad()
def _flow_pairs_batch_teacher(
    teacher,
    rgb_prev: torch.Tensor,
    rgb_curr: torch.Tensor,
    hp: int,
    wp: int,
) -> list:
    """B pairs [B,3,H,W] -> list of B arrays [2, Hp, Wp] float16."""
    from Experimental_root.utils.packed_raw_isp import rgb_flow_to_packed_resolution

    flow_rgb = teacher.calc_flow_rgb(rgb_prev, rgb_curr)
    flow_packed = rgb_flow_to_packed_resolution(
        flow_rgb,
        hp,
        wp,
        align_corners=teacher.flow_down_align_corners,
    )
    return [flow_packed[i].cpu().numpy().astype(np.float16) for i in range(flow_packed.size(0))]


@torch.no_grad()
def _flush_pair_buffer(
    teacher,
    inv_isp: InvISP,
    pair_buf: list,
    flows: list,
    hp: int,
    wp: int,
    device: torch.device,
) -> int:
    n = len(pair_buf)
    if n == 0:
        return 0
    rgb_prev = torch.cat([p[0] for p in pair_buf], dim=0)
    rgb_curr = torch.cat([p[1] for p in pair_buf], dim=0)
    with torch.no_grad():
        raw_prev = inv_isp(rgb_prev)
        raw_curr = inv_isp(rgb_curr)
    rgb_prev_isp = teacher.isp(raw_prev)
    rgb_curr_isp = teacher.isp(raw_curr)
    flows.extend(_flow_pairs_batch_teacher(teacher, rgb_prev_isp, rgb_curr_isp, hp, wp))
    pair_buf.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return n


@torch.no_grad()
def precompute_mp4(
    mp4_path: str,
    cache_dir: str,
    teacher,
    inv_isp: InvISP,
    device: torch.device,
    pair_batch_size: int = 1,
    max_frames: int = 0,
    force: bool = False,
) -> bool:
    if not force and is_raw_cache_complete(cache_dir):
        return False

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")

    rgb0 = _read_rgb_frame_bgr(cap)
    if rgb0 is None:
        raise RuntimeError(f"Empty video: {mp4_path}")

    h, w = rgb0.shape[:2]
    hp, wp = h // 2, w // 2
    flows: list = []
    raw_frames: list = [_rgb_hwc_to_packed_fp16(inv_isp, rgb0, device)]
    pair_buf: list = []
    prev_t = _rgb_hwc_to_tensor(rgb0, device)
    pair_batch_size = max(1, int(pair_batch_size))

    frame_idx = 1
    pbar = tqdm(desc=os.path.basename(mp4_path), unit="pair")
    while True:
        rgb1 = _read_rgb_frame_bgr(cap)
        if rgb1 is None:
            break
        if max_frames > 0 and frame_idx >= max_frames:
            break
        if rgb1.shape[0] != h or rgb1.shape[1] != w:
            rgb1 = cv2.resize(rgb1, (w, h), interpolation=cv2.INTER_AREA)

        raw_frames.append(_rgb_hwc_to_packed_fp16(inv_isp, rgb1, device))
        curr_t = _rgb_hwc_to_tensor(rgb1, device)
        pair_buf.append((prev_t, curr_t))
        if len(pair_buf) >= pair_batch_size:
            pbar.update(_flush_pair_buffer(teacher, inv_isp, pair_buf, flows, hp, wp, device))
        prev_t = curr_t
        frame_idx += 1

    pbar.update(_flush_pair_buffer(teacher, inv_isp, pair_buf, flows, hp, wp, device))
    pbar.close()
    cap.release()

    if len(flows) == 0:
        raise RuntimeError(f"No flow pairs produced for {mp4_path}")

    flow_arr = np.stack(flows, axis=0)
    raw_arr = np.stack(raw_frames, axis=0)
    if raw_arr.shape[0] != flow_arr.shape[0] + 1:
        raise RuntimeError(
            f"raw/frame count mismatch for {mp4_path}: raw={raw_arr.shape[0]} pairs={flow_arr.shape[0]}"
        )
    meta = {
        "source": mp4_path,
        "num_pairs": int(flow_arr.shape[0]),
        "num_frames": int(raw_arr.shape[0]),
        "hp": hp,
        "wp": wp,
        "h": h,
        "w": w,
        "inv_isp_r_gain": float(inv_isp.r_gain),
        "inv_isp_b_gain": float(inv_isp.b_gain),
        "has_raw_packed": True,
    }
    save_flow_cache(cache_dir, flow_arr, meta, raw_packed=raw_arr)
    return True


@torch.no_grad()
def precompute_val_folder(
    seq_dir: str,
    folder_name: str,
    cache_dir: str,
    teacher,
    inv_isp: InvISP,
    num_frames: int,
    device: torch.device,
    pair_batch_size: int = 1,
    force: bool = False,
) -> bool:
    if not force and is_raw_cache_complete(cache_dir):
        return False

    seq, _, _ = open_sequence(seq_dir, gray_mode=False, expand_if_needed=False, max_num_fr=num_frames)
    rgb = torch.from_numpy(seq).to(device=device)
    f, _, h, w = rgb.shape
    if f <= 1:
        return False

    hp, wp = h // 2, w // 2
    pair_batch_size = max(1, int(pair_batch_size))
    raw_frames: list = []
    for t in range(f):
        raw = inv_isp(rgb[t : t + 1])
        raw_frames.append(pack_raw_to_4ch(raw).squeeze(0).detach().cpu().numpy().astype(np.float16))
    flows: list = []
    pair_buf: list = []
    for t in range(f - 1):
        pair_buf.append((rgb[t : t + 1], rgb[t + 1 : t + 2]))
        if len(pair_buf) >= pair_batch_size:
            _flush_pair_buffer(teacher, inv_isp, pair_buf, flows, hp, wp, device)
    _flush_pair_buffer(teacher, inv_isp, pair_buf, flows, hp, wp, device)

    flow_np = np.stack(flows, axis=0)
    raw_arr = np.stack(raw_frames, axis=0)
    meta = {
        "source": seq_dir,
        "folder": folder_name,
        "num_pairs": int(flow_np.shape[0]),
        "num_frames": int(raw_arr.shape[0]),
        "hp": hp,
        "wp": wp,
        "h": h,
        "w": w,
        "inv_isp_r_gain": float(inv_isp.r_gain),
        "inv_isp_b_gain": float(inv_isp.b_gain),
        "has_raw_packed": True,
    }
    save_flow_cache(cache_dir, flow_np, meta, raw_packed=raw_arr)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", type=str, required=True, help="Training yaml (flow config).")
    parser.add_argument("--force", action="store_true", help="Recompute even if cache exists.")
    parser.add_argument("--max_frames", type=int, default=0, help="Max frames per mp4 (0=all).")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_val", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--pair_batch_size",
        type=int,
        default=1,
        help="SEA-RAFT frame-pairs per GPU forward (override run_precompute_flow_gt.PAIR_BATCH_SIZE).",
    )
    args = parser.parse_args()
    if args.pair_batch_size < 1:
        raise ValueError("pair_batch_size must be >= 1.")

    opt_path = args.opt
    if not os.path.isabs(opt_path):
        opt_path = os.path.join(_REPO_ROOT, opt_path)
    with open(opt_path, "r", encoding="utf-8") as f:
        opt = yaml.safe_load(f)

    train_opt = opt.get("train", {})
    teacher_opt = train_opt.get("flow_teacher_opt", {})
    if not teacher_opt.get("enable", False):
        raise ValueError("train.flow_teacher_opt.enable must be true in yaml.")

    cache_root = teacher_opt.get("flow_gt_cache_root") or train_opt.get("flow_gt_cache_root")
    if not cache_root:
        raise ValueError("Set flow_gt_cache_root under train.flow_teacher_opt or train.")
    if not os.path.isabs(cache_root):
        cache_root = os.path.join(_REPO_ROOT, cache_root)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Precompute pair_batch_size={args.pair_batch_size}")
    teacher = build_sea_raft_flow_teacher(teacher_opt).to(device)
    teacher.eval()

    inv_isp = InvISP(
        r_gain=float(teacher_opt.get("rgb_isp_opt", {}).get("r_gain", 1.8)),
        b_gain=float(teacher_opt.get("rgb_isp_opt", {}).get("b_gain", 1.5)),
        gamma=float(teacher_opt.get("rgb_isp_opt", {}).get("gamma", 2.2)),
    ).to(device)

    n_new = 0
    n_skip = 0

    if not args.skip_train:
        trainset_dir = opt["datasets"]["train"]["trainset_dir"]
        if not os.path.isabs(trainset_dir):
            trainset_dir = os.path.join(_REPO_ROOT, trainset_dir)
        mp4s = _collect_mp4_files_two_levels(trainset_dir)
        print(f"[train] {len(mp4s)} mp4 files -> cache {cache_root}/train/")
        for mp4 in tqdm(mp4s, desc="train videos"):
            rel = os.path.relpath(mp4, trainset_dir)
            cdir = train_cache_dir(cache_root, rel)
            try:
                if precompute_mp4(
                    mp4,
                    cdir,
                    teacher,
                    inv_isp,
                    device,
                    pair_batch_size=args.pair_batch_size,
                    max_frames=args.max_frames,
                    force=args.force,
                ):
                    n_new += 1
                else:
                    n_skip += 1
            except Exception as e:
                print(f"FAILED {mp4}: {e}")

    if not args.skip_val:
        val_opt = opt["datasets"]["val"]
        valsetdir = val_opt["valsetdir"]
        if not os.path.isabs(valsetdir):
            valsetdir = os.path.join(_REPO_ROOT, valsetdir)
        num_fr = int(val_opt.get("num_validation_frames", 85))
        import glob

        seqs_dirs = sorted([p for p in glob.glob(os.path.join(valsetdir, "*")) if os.path.isdir(p)])
        if len(seqs_dirs) == 0 and len(get_imagenames(valsetdir)) > 0:
            seqs_dirs = [valsetdir]
        folders = [os.path.basename(os.path.normpath(d)) for d in seqs_dirs]
        print(f"[val] {len(seqs_dirs)} sequences -> cache {cache_root}/val/")
        for seq_dir, folder in tqdm(list(zip(seqs_dirs, folders)), desc="val folders"):
            cdir = val_cache_dir(cache_root, folder)
            try:
                if precompute_val_folder(
                    seq_dir,
                    folder,
                    cdir,
                    teacher,
                    inv_isp,
                    num_fr,
                    device,
                    pair_batch_size=args.pair_batch_size,
                    force=args.force,
                ):
                    n_new += 1
                else:
                    n_skip += 1
            except Exception as e:
                print(f"FAILED {seq_dir}: {e}")

    print(f"Done. new={n_new}, skipped(existing)={n_skip}, cache_root={cache_root}")


if __name__ == "__main__":
    main()
