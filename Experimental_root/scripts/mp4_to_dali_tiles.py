#!/usr/bin/env python3
"""
mp4_to_dali_tiles.py

Convert an input mp4 into DALI-friendly H264 mp4(s), with optional spatial tiling.

Why:
  - DALI VideoReader expects H264 decodeable streams (FFmpeg backend), and is most stable with
    yuv420p + baseline/main H264 settings.
  - For high-res RAW/RGB videos, you may want to split into overlapped 512x512 tiles.

Output:
  - If tiling disabled: one mp4 under outdir
  - If tiling enabled: many mp4 tiles under outdir (default naming encodes x/y)

Example:
  python Experimental_root/scripts/mp4_to_dali_tiles.py \
    --in datasets/rxw-mp4/001.mp4 \
    --outdir datasets/rxw-mp4/001_tiles_512 \
    --tile 512 --enable_tiles \
    --drop_head 0 --drop_tail 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Tuple


def _run(cmd: List[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            f"  {' '.join(cmd)}\n"
            f"stdout:\n{p.stdout}\n"
            f"stderr:\n{p.stderr}\n"
        )
    return p.stdout.strip()


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    nb_frames: Optional[int]
    avg_fps: Optional[float]


def probe_video(path: str) -> VideoInfo:
    # json output is easier/safer than parsing multiple lines.
    out = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate",
            "-of",
            "json",
            path,
        ]
    )
    info = json.loads(out)["streams"][0]
    width = int(info["width"])
    height = int(info["height"])
    nb_frames = info.get("nb_frames", None)
    nb_frames = int(nb_frames) if nb_frames not in (None, "", "N/A") else None
    afr = info.get("avg_frame_rate", None)
    avg_fps = None
    if afr and afr not in ("0/0", "N/A"):
        num, den = afr.split("/")
        if float(den) != 0:
            avg_fps = float(num) / float(den)
    return VideoInfo(width=width, height=height, nb_frames=nb_frames, avg_fps=avg_fps)


def linspace_positions(total: int, tile: int, n: int) -> List[int]:
    """Generate n start positions in [0, total-tile], including both ends."""
    if n <= 1:
        return [0]
    max_start = total - tile
    if max_start <= 0:
        return [0]
    pos = []
    for i in range(n):
        # round() gives a near-even distribution and guarantees last == max_start
        p = int(round(i * max_start / (n - 1)))
        pos.append(p)
    # Ensure monotonic, within bounds
    pos = [max(0, min(max_start, p)) for p in pos]
    for i in range(1, len(pos)):
        if pos[i] < pos[i - 1]:
            pos[i] = pos[i - 1]
    pos[-1] = max_start
    return pos


def compute_tile_grid(width: int, height: int, tile: int) -> Tuple[List[int], List[int]]:
    """
    Auto compute a grid that covers full frame using tile x tile.
    We choose nx = ceil(W/tile), ny = ceil(H/tile), then distribute start positions evenly
    so last tile snaps to the right/bottom edge.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    if tile > width or tile > height:
        raise ValueError(f"tile ({tile}) exceeds frame ({width}x{height})")
    nx = int(math.ceil(width / tile))
    ny = int(math.ceil(height / tile))
    xs = linspace_positions(width, tile, nx)
    ys = linspace_positions(height, tile, ny)
    return xs, ys


def summarize_overlap(starts: List[int], tile: int) -> Tuple[int, int]:
    """Return (min_overlap, max_overlap) between adjacent tiles along one axis."""
    if len(starts) <= 1:
        return (tile, tile)
    overlaps = []
    for a, b in zip(starts[:-1], starts[1:]):
        stride = b - a
        overlaps.append(tile - stride)
    return (int(min(overlaps)), int(max(overlaps)))


def build_ffmpeg_cmd(
    in_path: str,
    out_path: str,
    *,
    crop: Optional[Tuple[int, int, int, int]] = None,  # (w,h,x,y)
    drop_head: int = 0,
    drop_tail: int = 0,
    total_frames: Optional[int] = None,
    fps: Optional[float] = None,
    crf: int = 18,
    preset: str = "veryfast",
    profile: str = "main",
    keyint: Optional[int] = None,
) -> List[str]:
    filters = []
    if drop_head or drop_tail:
        if total_frames is None:
            raise ValueError("total_frames is required when using drop_head/drop_tail")
        start = int(drop_head)
        end = int(total_frames - drop_tail)
        if end <= start:
            raise ValueError(f"Invalid trim: start={start}, end={end}, total={total_frames}")
        filters.append(f"trim=start_frame={start}:end_frame={end}")
        filters.append("setpts=PTS-STARTPTS")
    if crop is not None:
        w, h, x, y = crop
        filters.append(f"crop={w}:{h}:{x}:{y}")
    if fps is not None:
        filters.append(f"fps={fps}")

    vf = ",".join(filters) if filters else None

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_path]
    if vf:
        cmd += ["-vf", vf]

    # DALI-friendly encode defaults: H264 + yuv420p.
    cmd += [
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        profile,
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-movflags",
        "+faststart",
    ]
    if keyint is not None:
        # Force fixed GOP if desired (useful for seekability).
        cmd += ["-g", str(int(keyint)), "-keyint_min", str(int(keyint))]
    cmd += [out_path]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    # Defaults are intentionally provided so users can edit this script and run without CLI args.
    ap.add_argument("--in", dest="inp", default="datasets/011_raw.mp4", help="Input mp4 path")
    ap.add_argument("--outdir", default="datasets/011_rawtiles_512", help="Output directory")
    ap.add_argument("--name", default=None, help="Output base name (no ext). Default: input stem")

    ap.add_argument("--enable_tiles", default=True, help="Enable spatial tiling into multiple mp4s")
    ap.add_argument("--tile", type=int, default=512, help="Tile size (square), default 512")

    ap.add_argument("--drop_head", type=int, default=0, help="Drop first N frames before encoding")
    ap.add_argument("--drop_tail", type=int, default=0, help="Drop last N frames before encoding")
    ap.add_argument("--total_frames", type=int, default=None, help="Total frames (recommended for VFR). If omitted, probed when possible.")

    ap.add_argument("--fps", type=float, default=None, help="Force output fps (CFR). If omitted, keep timing.")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", type=str, default="veryfast")
    ap.add_argument("--profile", type=str, default="main", choices=["baseline", "main", "high"])
    ap.add_argument("--keyint", type=int, default=None, help="Force GOP size, e.g. 1 for all-I")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    vinfo = probe_video(args.inp)
    total_frames = args.total_frames if args.total_frames is not None else vinfo.nb_frames
    if (args.drop_head or args.drop_tail) and total_frames is None:
        raise RuntimeError(
            "Could not probe nb_frames; please pass --total_frames when using --drop_head/--drop_tail."
        )

    base = args.name
    if base is None:
        base = os.path.splitext(os.path.basename(args.inp))[0]

    if not args.enable_tiles:
        out_path = os.path.join(args.outdir, f"{base}.mp4")
        cmd = build_ffmpeg_cmd(
            args.inp,
            out_path,
            crop=None,
            drop_head=args.drop_head,
            drop_tail=args.drop_tail,
            total_frames=total_frames,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            profile=args.profile,
            keyint=args.keyint,
        )
        _run(cmd)
        print(f"[OK] wrote {out_path}")
        return

    xs, ys = compute_tile_grid(vinfo.width, vinfo.height, args.tile)
    x_ov = summarize_overlap(xs, args.tile)
    y_ov = summarize_overlap(ys, args.tile)
    print(
        f"Input: {args.inp}\n"
        f"Frame: {vinfo.width}x{vinfo.height}, nb_frames={total_frames}, avg_fps={vinfo.avg_fps}\n"
        f"Tile: {args.tile}x{args.tile}, grid={len(xs)}x{len(ys)}\n"
        f"Auto-overlap: x in [{x_ov[0]}, {x_ov[1]}], y in [{y_ov[0]}, {y_ov[1]}]\n"
        f"Output: {args.outdir}"
    )

    for y in ys:
        for x in xs:
            out_path = os.path.join(args.outdir, f"{base}_tile_y{y}_x{x}.mp4")
            cmd = build_ffmpeg_cmd(
                args.inp,
                out_path,
                crop=(args.tile, args.tile, x, y),
                drop_head=args.drop_head,
                drop_tail=args.drop_tail,
                total_frames=total_frames,
                fps=args.fps,
                crf=args.crf,
                preset=args.preset,
                profile=args.profile,
                keyint=args.keyint,
            )
            _run(cmd)

    print("[OK] done.")


if __name__ == "__main__":
    main()

