"""
Read an npy video (single file) or a directory of per-frame npy files, then crop it
into multiple temporally-continuous video clips with spatial patches.

Requirements covered:
  - temporal continuity: each output clip is a consecutive frame window [t0:t1)
  - patch size defaults to 512x512
  - total spatial patches cover the whole frame (tiling with boundary-aligned last patch)
  - randomness: optional per-tile spatial jitter, random patch order, and/or random temporal starts

Output:
  - by default, save each spatiotemporal clip as ONE .npy file:
        out_root/<seq_name>/segXXXX_t000000_000011/pYYYY_yXXXX_xXXXX.npy
    where each file stores an array with shape [F, H, W] (or [F, H, W, C] if keep_channels)

Notes:
  - For RAW mosaic data in this repo, each frame is typically [H, W] (2D).
  - For RGB, frames may be [H, W, 3] or [3, H, W]. This script keeps the original
    per-frame layout unless you pass --force_layout.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Optional

import numpy as np


# Python 3.7 compatibility: avoid typing.Literal.
# Layout is expected to be one of: "HW" | "HWC" | "CHW".
Layout = str


def _sorted_by_number(file_paths: List[str]) -> List[str]:
    def key_fn(p: str):
        name = os.path.basename(p)
        digits = re.findall(r"\d+", name)
        if not digits:
            return (1, name)
        return (0, int("".join(digits)))

    return sorted(file_paths, key=key_fn)


def _axis_starts(length: int, patch: int) -> List[int]:
    """Generate starts so patches cover [0, length) with last aligned to end."""
    if length <= 0:
        raise ValueError(f"invalid length={length}")
    if patch <= 0:
        raise ValueError(f"invalid patch={patch}")
    if length <= patch:
        return [0]
    starts: List[int] = []
    pos = 0
    while pos + patch < length:
        starts.append(pos)
        pos += patch
    last = length - patch
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def spatial_patch_grid(h: int, w: int, ph: int, pw: int) -> List[Tuple[int, int]]:
    ys = _axis_starts(h, ph)
    xs = _axis_starts(w, pw)
    return [(y, x) for y in ys for x in xs]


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
    """Jitter within bounds. (Coverage is still ensured by the underlying tiling anchors.)"""
    if jitter_max <= 0:
        return y0, x0
    jy = int(rng.integers(-jitter_max, jitter_max + 1))
    jx = int(rng.integers(-jitter_max, jitter_max + 1))
    ny = int(np.clip(y0 + jy, 0, max(0, H - ph)))
    nx = int(np.clip(x0 + jx, 0, max(0, W - pw)))
    return ny, nx


def _infer_frame_layout(frame: np.ndarray) -> Layout:
    if frame.ndim == 2:
        return "HW"
    if frame.ndim == 3 and frame.shape[-1] == 3:
        return "HWC"
    if frame.ndim == 3 and frame.shape[0] == 3:
        return "CHW"
    raise ValueError(f"Unsupported frame shape: {frame.shape} (expect HW/HWC/CHW)")


def _frame_hw(frame: np.ndarray, layout: Layout) -> Tuple[int, int]:
    if layout == "HW":
        return int(frame.shape[0]), int(frame.shape[1])
    if layout == "HWC":
        return int(frame.shape[0]), int(frame.shape[1])
    # CHW
    return int(frame.shape[1]), int(frame.shape[2])


def _pad_frame_to_min(frame: np.ndarray, ph: int, pw: int, layout: Layout) -> np.ndarray:
    """If H<ph or W<pw, zero-pad to at least ph x pw (layout-preserving)."""
    H, W = _frame_hw(frame, layout)
    if H >= ph and W >= pw:
        return frame
    if layout == "HW":
        out = np.zeros((max(H, ph), max(W, pw)), dtype=frame.dtype)
        out[:H, :W] = frame
        return out
    if layout == "HWC":
        C = frame.shape[2]
        out = np.zeros((max(H, ph), max(W, pw), C), dtype=frame.dtype)
        out[:H, :W, :] = frame
        return out
    # CHW
    C = frame.shape[0]
    out = np.zeros((C, max(H, ph), max(W, pw)), dtype=frame.dtype)
    out[:, :H, :W] = frame
    return out


def _crop_frame(frame: np.ndarray, y0: int, x0: int, ph: int, pw: int, layout: Layout) -> np.ndarray:
    if layout == "HW":
        return frame[y0 : y0 + ph, x0 : x0 + pw]
    if layout == "HWC":
        return frame[y0 : y0 + ph, x0 : x0 + pw, :]
    # CHW
    return frame[:, y0 : y0 + ph, x0 : x0 + pw]


def _load_video_from_dir(seq_dir: str, exclude_name: str) -> Tuple[np.ndarray, Layout]:
    files = [
        os.path.join(seq_dir, f)
        for f in os.listdir(seq_dir)
        if f.endswith(".npy") and f != exclude_name
    ]
    files = _sorted_by_number(files)
    if not files:
        raise FileNotFoundError(f"No usable .npy frames found in: {seq_dir}")
    frames = [np.load(p, allow_pickle=False) for p in files]
    layout = _infer_frame_layout(frames[0])
    # validate consistent layout & shape
    for p, fr in zip(files, frames):
        if _infer_frame_layout(fr) != layout:
            raise ValueError(f"Inconsistent frame layout in {seq_dir}: {p} shape={fr.shape}")
    video = np.stack(frames, axis=0)  # [F,...]
    return video, layout


def _load_video_from_file(npy_path: str) -> Tuple[np.ndarray, Layout]:
    arr = np.load(npy_path, allow_pickle=False)
    if arr.ndim == 3:
        # [F,H,W]
        frame0 = arr[0]
        layout = _infer_frame_layout(frame0)
        return arr, layout
    if arr.ndim == 4:
        # [F,H,W,C] or [F,C,H,W]
        frame0 = arr[0]
        layout = _infer_frame_layout(frame0)
        return arr, layout
    raise ValueError(f"Unsupported video array shape: {arr.shape} (expect 3D/4D with leading F)")


def _temporal_segments(num_frames: int, temporal_len: Optional[int]) -> List[Tuple[int, int]]:
    """Return [start,end) segments that cover 0..num_frames."""
    if temporal_len is None or temporal_len <= 0:
        return [(0, num_frames)]
    if temporal_len > num_frames:
        raise ValueError(f"temporal_len={temporal_len} > num_frames={num_frames}")
    segs: List[Tuple[int, int]] = []
    t = 0
    while t < num_frames:
        end = min(t + temporal_len, num_frames)
        segs.append((t, end))
        t = end
    return segs


def _random_temporal_windows(
    num_frames: int,
    temporal_len: int,
    num_windows: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    if temporal_len <= 0:
        raise ValueError("temporal_len must be > 0 for random windows")
    if temporal_len > num_frames:
        raise ValueError(f"temporal_len={temporal_len} > num_frames={num_frames}")
    if num_windows <= 0:
        raise ValueError("num_windows must be > 0")
    max_start = num_frames - temporal_len
    starts = rng.integers(0, max_start + 1, size=int(num_windows)).tolist()
    return [(int(s), int(s) + temporal_len) for s in starts]


@dataclass(frozen=True)
class SeqSource:
    kind: str
    path: str
    name: str


def _discover_sources(input_path: str, exclude_name: str) -> List[SeqSource]:
    if os.path.isfile(input_path) and input_path.endswith(".npy"):
        name = os.path.splitext(os.path.basename(input_path))[0]
        return [SeqSource(kind="file", path=input_path, name=name)]
    if os.path.isdir(input_path):
        sources: List[SeqSource] = []
        for root, _, files in os.walk(input_path):
            npy_files = [f for f in files if f.endswith(".npy") and f != exclude_name]
            if not npy_files:
                continue
            rel = os.path.relpath(root, input_path)
            name = rel.replace(os.sep, "_")
            sources.append(SeqSource(kind="dir", path=root, name=name))
        if not sources:
            raise FileNotFoundError(f"No npy sequences found under: {input_path}")
        return sorted(sources, key=lambda s: s.path)
    raise FileNotFoundError(f"input_path not found: {input_path}")


def process_one_source(
    src: SeqSource,
    output_root: str,
    ph: int,
    pw: int,
    temporal_len: Optional[int],
    random_temporal_windows_n: int,
    rng: np.random.Generator,
    jitter_max: int,
    shuffle_patches: bool,
    exclude_name: str,
    force_layout: Optional[Layout],
    dry_run: bool,
) -> None:
    if src.kind == "file":
        video, layout = _load_video_from_file(src.path)
    else:
        video, layout = _load_video_from_dir(src.path, exclude_name=exclude_name)

    if force_layout is not None:
        # only allow forcing when compatible
        _ = _infer_frame_layout(video[0])
        layout = force_layout

    F = int(video.shape[0])
    # pad frames if needed (layout-preserving)
    padded_frames = [_pad_frame_to_min(video[i], ph, pw, layout) for i in range(F)]
    # get H/W after padding
    H, W = _frame_hw(padded_frames[0], layout)

    anchors = spatial_patch_grid(H, W, ph, pw)
    positions = [_apply_jitter(y, x, ph, pw, H, W, rng, jitter_max) for (y, x) in anchors]
    # de-dup if jitter causes collisions
    positions = list(dict.fromkeys(positions))
    if shuffle_patches:
        rng.shuffle(positions)

    if random_temporal_windows_n > 0:
        if temporal_len is None or temporal_len <= 0:
            raise ValueError("--random_temporal_windows_n requires --temporal_len > 0")
        segments = _random_temporal_windows(F, temporal_len=int(temporal_len), num_windows=random_temporal_windows_n, rng=rng)
    else:
        segments = _temporal_segments(F, temporal_len)

    out_seq_dir = os.path.join(output_root, src.name)
    for seg_idx, (t0, t1) in enumerate(segments):
        seg_dir = os.path.join(out_seq_dir, f"seg{seg_idx:04d}_t{t0:06d}_{t1:06d}")
        if dry_run:
            print(f"{seg_dir}  (F={t1-t0}, patches={len(positions)})")
            continue
        os.makedirs(seg_dir, exist_ok=True)
        clip_frames = padded_frames[t0:t1]
        for pi, (y0, x0) in enumerate(positions):
            patch_clip = np.stack([_crop_frame(fr, y0, x0, ph, pw, layout) for fr in clip_frames], axis=0)
            out_path = os.path.join(seg_dir, f"p{pi:04d}_y{y0:04d}_x{x0:04d}.npy")
            np.save(out_path, patch_clip)


def main() -> None:
    p = argparse.ArgumentParser(description="Crop npy video sequences into temporally-continuous spatial patches (covering tiling).")
    p.add_argument("--input_path", type=str, required=True, help="A single .npy video file OR a root dir to recursively scan for npy sequences.")
    p.add_argument("--output_root", type=str, required=True, help="Output root directory.")
    p.add_argument("--patch_h", type=int, default=512)
    p.add_argument("--patch_w", type=int, default=512)
    p.add_argument("--temporal_len", type=int, default=None, help="Frames per temporal clip. If omitted, use full sequence length.")
    p.add_argument("--random_temporal_windows_n", type=int, default=0, help="If >0, sample N random temporal windows (requires temporal_len).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jitter_max", type=int, default=0, help="Max pixel jitter applied to each tiling anchor (bounded).")
    p.add_argument("--shuffle_patches", action="store_true", help="Shuffle patch order (still covers spatially).")
    p.add_argument("--exclude_name", type=str, default="frames_meta.npy", help="Skip this filename when scanning directories.")
    p.add_argument("--force_layout", type=str, default=None, choices=[None, "HW", "HWC", "CHW"], help="Force per-frame layout (advanced).")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(int(args.seed))
    force_layout = args.force_layout  # type: ignore[assignment]

    sources = _discover_sources(args.input_path, exclude_name=str(args.exclude_name))
    os.makedirs(args.output_root, exist_ok=True)
    print(f"Found {len(sources)} sequence(s).")

    for i, src in enumerate(sources):
        print(f"[{i+1}/{len(sources)}] {src.kind}: {src.path}")
        process_one_source(
            src=src,
            output_root=str(args.output_root),
            ph=int(args.patch_h),
            pw=int(args.patch_w),
            temporal_len=args.temporal_len,
            random_temporal_windows_n=int(args.random_temporal_windows_n),
            rng=rng,
            jitter_max=int(args.jitter_max),
            shuffle_patches=bool(args.shuffle_patches),
            exclude_name=str(args.exclude_name),
            force_layout=force_layout,
            dry_run=bool(args.dry_run),
        )
    print("Done.")


if __name__ == "__main__":
    main()

