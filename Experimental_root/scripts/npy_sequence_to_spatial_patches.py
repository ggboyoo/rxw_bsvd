"""
将目录树中的 npy 帧序列按空间网格裁成多个子序列（时间上连续），默认 patch 512x512。

空间上采用覆盖式平铺：相邻 patch 在边界处可重叠，保证整幅画面被覆盖。
可选时间维切分：将长序列切成多段连续帧（每段长度由 --temporal_len 指定）。

用法示例：
  python Experimental_root/scripts/npy_sequence_to_spatial_patches.py \\
    --input_root /data/lys/rxw/dark_npy/train/train \\
    --output_root /data/lys/rxw/dark_npy/train/train_p512

若序列目录中存在 frames_meta.npy（memmap 元数据），会自动跳过该文件，不参与帧列表。
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _sorted_by_number(file_paths: List[str]) -> List[str]:
    def key_fn(p: str):
        name = os.path.basename(p)
        digits = re.findall(r"\d+", name)
        if not digits:
            return (1, name)
        return (0, int("".join(digits)))

    return sorted(file_paths, key=key_fn)


def _discover_sequence_dirs(root_dir: str, exclude_meta_name: str) -> List[str]:
    seq_dirs: List[str] = []
    for root, _, files in os.walk(root_dir):
        npy_files = [
            f for f in files
            if f.endswith(".npy") and f != exclude_meta_name
        ]
        if npy_files:
            seq_dirs.append(root)
    return sorted(seq_dirs)


def _axis_starts(length: int, patch: int) -> List[int]:
    """沿单轴生成起点，使相邻 patch 覆盖 [0, length)，最后一块贴底/贴右。"""
    if length <= 0:
        raise ValueError(f"invalid length={length}")
    if patch <= 0:
        raise ValueError(f"invalid patch={patch}")
    if length <= patch:
        return [0]
    starts: List[int] = []
    y = 0
    while y + patch < length:
        starts.append(y)
        y += patch
    last = length - patch
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def spatial_patch_grid(h: int, w: int, ph: int, pw: int) -> List[Tuple[int, int]]:
    """整幅 [h,w] 被若干 [ph,pw] 窗口覆盖（边界处可重叠）。"""
    ys = _axis_starts(h, ph)
    xs = _axis_starts(w, pw)
    return [(y, x) for y in ys for x in xs]


def _pad_frame_to_min(frame: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """若 H<ph 或 W<pw，零填充到至少 ph x pw。"""
    if frame.ndim != 2:
        raise ValueError(f"期望单帧 [H,W]，得到 shape={frame.shape}")
    H, W = frame.shape
    if H >= ph and W >= pw:
        return frame
    out = np.zeros((max(H, ph), max(W, pw)), dtype=frame.dtype)
    out[:H, :W] = frame
    return out


def _apply_jitter(
    y0: int,
    x0: int,
    ph: int,
    pw: int,
    H: int,
    W: int,
    rng: np.random.Generator,
    jitter_max: int,
) -> Tuple[int, int]:
    if jitter_max <= 0:
        return y0, x0
    jy = int(rng.integers(-jitter_max, jitter_max + 1))
    jx = int(rng.integers(-jitter_max, jitter_max + 1))
    ny = int(np.clip(y0 + jy, 0, max(0, H - ph)))
    nx = int(np.clip(x0 + jx, 0, max(0, W - pw)))
    return ny, nx


def _load_frames(frame_paths: Sequence[str]) -> np.ndarray:
    """堆叠为 [F,H,W] float32。"""
    frames: List[np.ndarray] = []
    for p in frame_paths:
        arr = np.load(p, allow_pickle=False)
        if arr.ndim != 2:
            raise ValueError(f"期望 [H,W]，得到 {p} shape={arr.shape}")
        frames.append(arr.astype(np.float32, copy=False))
    return np.stack(frames, axis=0)


def _temporal_segments(num_frames: int, temporal_len: Optional[int]) -> List[Tuple[int, int]]:
    """返回若干 [start, end) 连续区间，覆盖 0..num_frames。"""
    if temporal_len is None or temporal_len <= 0:
        return [(0, num_frames)]
    if temporal_len > num_frames:
        raise ValueError(f"temporal_len={temporal_len} 大于帧数 {num_frames}")
    segs: List[Tuple[int, int]] = []
    t = 0
    while t < num_frames:
        end = min(t + temporal_len, num_frames)
        segs.append((t, end))
        t = end
    return segs


def process_one_sequence(
    seq_dir: str,
    input_root: str,
    output_root: str,
    ph: int,
    pw: int,
    temporal_len: Optional[int],
    rng: np.random.Generator,
    jitter_max: int,
    shuffle_patches: bool,
    meta_name: str,
    dry_run: bool,
) -> None:
    files = [
        os.path.join(seq_dir, f)
        for f in os.listdir(seq_dir)
        if f.endswith(".npy") and f != meta_name
    ]
    files = _sorted_by_number(files)
    if not files:
        return

    rel = os.path.relpath(seq_dir, input_root)
    if rel == ".":
        rel = os.path.basename(os.path.normpath(seq_dir))

    vid = _load_frames(files)
    f_all, h0, w0 = vid.shape

    segments = _temporal_segments(f_all, temporal_len)

    padded = np.stack([_pad_frame_to_min(vid[i], ph, pw) for i in range(f_all)], axis=0)
    H, W = padded.shape[1], padded.shape[2]
    grid = spatial_patch_grid(H, W, ph, pw)
    if jitter_max > 0:
        grid = [
            _apply_jitter(y, x, ph, pw, H, W, rng, jitter_max) for y, x in grid
        ]
    positions = list(dict.fromkeys(grid))
    if shuffle_patches:
        rng.shuffle(positions)

    for seg_idx, (t0, t1) in enumerate(segments):
        clip = padded[t0:t1]
        f = clip.shape[0]
        for pi, (y0, x0) in enumerate(positions):
            patch_stack = clip[:, y0 : y0 + ph, x0 : x0 + pw]
            out_dir = os.path.join(
                output_root,
                rel,
                f"seg{seg_idx:04d}_t{t0:06d}_{t1:06d}_p{pi:04d}_y{y0:04d}_x{x0:04d}",
            )
            if dry_run:
                print(out_dir, patch_stack.shape)
                continue
            os.makedirs(out_dir, exist_ok=True)
            for i in range(f):
                out_path = os.path.join(out_dir, f"frame_{i:06d}.npy")
                np.save(out_path, patch_stack[i].astype(np.float32, copy=False))


def main():
    p = argparse.ArgumentParser(description="npy 序列按空间 patch 切分为多条连续时间子序列")
    p.add_argument("--input_root", type=str, required=True, help="输入数据根目录（递归扫描含 npy 的目录）")
    p.add_argument("--output_root", type=str, required=True, help="输出根目录")
    p.add_argument("--patch_h", type=int, default=512)
    p.add_argument("--patch_w", type=int, default=512)
    p.add_argument(
        "--temporal_len",
        type=int,
        default=None,
        help="每段子序列的帧数；不填则整段序列只做空间切分（时间不切）",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jitter_max", type=int, default=0, help="对每个网格起点施加随机像素偏移（仍保证落在有效范围）")
    p.add_argument("--shuffle_patches", action="store_true", help="随机打乱 patch 写出顺序")
    p.add_argument("--memmap_meta_name", type=str, default="frames_meta.npy", help="从帧列表中排除的元数据文件名")
    p.add_argument("--dry_run", action="store_true", help="只打印将创建的目录，不写文件")
    p.add_argument("--clean_output", action="store_true", help="开始前删除 output_root（谨慎）")
    args = p.parse_args()

    if args.clean_output and os.path.isdir(args.output_root):
        shutil.rmtree(args.output_root)
    os.makedirs(args.output_root, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    seq_dirs = _discover_sequence_dirs(args.input_root, args.memmap_meta_name)
    print(f"共发现 {len(seq_dirs)} 个序列目录")

    for idx, seq_dir in enumerate(seq_dirs):
        print(f"[{idx+1}/{len(seq_dirs)}] {seq_dir}")
        process_one_sequence(
            seq_dir=seq_dir,
            input_root=args.input_root,
            output_root=args.output_root,
            ph=args.patch_h,
            pw=args.patch_w,
            temporal_len=args.temporal_len,
            rng=rng,
            jitter_max=args.jitter_max,
            shuffle_patches=args.shuffle_patches,
            meta_name=args.memmap_meta_name,
            dry_run=args.dry_run,
        )
    print("完成。")


if __name__ == "__main__":
    main()
