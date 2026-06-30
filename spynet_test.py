#!/usr/bin/env python3
"""Estimate optical flow between two images with SPyNet and save a color map.

Flow direction: ref (img1) -> supp (img2), same as :class:`SPyNet` / FWTS.
Warp: warp(img2, flow) aligns img2 to img1 (reference) coordinates.

Example:
  python spynet_test.py --img1 frame_001.png --img2 frame_002.png
  python spynet_test.py --img1 a.png --img2 b.png --max_side 768   # flow @768, warp @full res
  python spynet_test.py --img1 a.png --img2 b.png -o flow.png --panel
"""

from __future__ import annotations

import argparse
import os
import sys
from os import path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from Experimental_root.archs.flow_shift_ops import flow_warp
from Experimental_root.flow_model.spynet_module import SPyNet, default_spynet_pretrained
from Experimental_root.utils.flow_vis import flow_to_bgr


def rgb_tensor_to_bgr(rgb_1chw: torch.Tensor) -> np.ndarray:
    """[1, 3, H, W] RGB [0,1] -> BGR uint8."""
    rgb = rgb_1chw[0].permute(1, 2, 0).detach().float().cpu().numpy()
    return cv2.cvtColor((rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def load_rgb_tensor(path: str, device: torch.device) -> torch.Tensor:
    """Load image as RGB float tensor [1, 3, H, W] in [0, 1]."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    return t


def resize_for_spynet(
    ref: torch.Tensor,
    supp: torch.Tensor,
    max_side: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    """
    Downscale both frames so long edge <= max_side (if max_side > 0).

    Returns:
        ref_s, supp_s, h_full, w_full, h_s, w_s
    """
    _, _, h, w = ref.shape
    if max_side <= 0 or max(h, w) <= max_side:
        return ref, supp, h, w, h, w

    scale = float(max_side) / float(max(h, w))
    h_s = max(2, int(round(h * scale)))
    w_s = max(2, int(round(w * scale)))
    ref_s = F.interpolate(ref, size=(h_s, w_s), mode="bilinear", align_corners=False)
    supp_s = F.interpolate(supp, size=(h_s, w_s), mode="bilinear", align_corners=False)
    return ref_s, supp_s, h, w, h_s, w_s


def upsample_flow_to_full(
    flow_small: torch.Tensor,
    h_full: int,
    w_full: int,
    h_small: int,
    w_small: int,
) -> torch.Tensor:
    """Bilinear upsample flow and scale displacements to full-resolution pixels."""
    if flow_small.shape[-2:] == (h_full, w_full):
        return flow_small

    flow_up = F.interpolate(
        flow_small.unsqueeze(0),
        size=(h_full, w_full),
        mode="bilinear",
        align_corners=False,
    )[0]
    flow_up[0] = flow_up[0] * (float(w_full) / float(w_small))
    flow_up[1] = flow_up[1] * (float(h_full) / float(h_small))
    return flow_up


def print_flow_stats(flow_2chw: torch.Tensor, prefix: str = "") -> None:
    u = flow_2chw[0].detach().float().cpu().numpy()
    v = flow_2chw[1].detach().float().cpu().numpy()
    mag = np.sqrt(u * u + v * v)
    head = f"{prefix} " if prefix else ""
    print(f"{head}shape (H,W): {mag.shape}")
    print(f"{head}flow |u| max: {np.abs(u).max():.4f}  |v| max: {np.abs(v).max():.4f}")
    print(f"{head}magnitude min/mean/max: {mag.min():.4f} / {mag.mean():.4f} / {mag.max():.4f}")
    print(f"{head}magnitude p95/p99: {np.percentile(mag, 95):.4f} / {np.percentile(mag, 99):.4f}")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPyNet optical flow between two RGB images (ref -> supp)."
    )

    
    parser.add_argument("--img1", type=str,default="experiments/fwts_c64_raw_spynet/visualization/night/part_t017_y1648_x3328_seed0/00000000_fwts_c64_raw_spynet_gt.png", help="Reference frame (previous / anchor).")
    parser.add_argument("--img2", type=str,default="experiments/fwts_c64_raw_spynet/visualization/night/part_t017_y1648_x3328_seed0/00000001_fwts_c64_raw_spynet_gt.png", help="Supporting frame (current).")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output flow color PNG. Default: <img1_stem>_to_<img2_stem>_flow.png",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help=f"SPyNet weights. Default: {default_spynet_pretrained()}",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu",
    )
    parser.add_argument(
        "--swap",
        action="store_true",
        help="Swap img1/img2 (compute flow from img2 to img1).",
    )
    parser.add_argument(
        "--max_side",
        type=int,
        default=1080,
        help=(
            "Long-edge limit for SPyNet input (0=full resolution). "
            "Flow is computed at reduced size then upsampled/scaled back for warp & save."
        ),
    )
    parser.add_argument(
        "--mag_percentile",
        type=float,
        default=99.0,
        help="Magnitude clip percentile for color wheel (default 99).",
    )
    parser.add_argument(
        "--save_npy",
        type=str,
        default=None,
        help="Optional path to save raw flow [2,H,W] float32 .npy",
    )
    parser.add_argument(
        "--warp_output",
        type=str,
        default=None,
        help="Warp 结果图。默认: {warp对象img2}_to_{对齐目标img1}_warp.png",
    )
    parser.add_argument(
        "--panel",
        action="store_true",
        help="Also save panel: img1 | img2 | warped img2 | flow.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = args.ckpt or default_spynet_pretrained()
    if not osp.isfile(ckpt):
        raise FileNotFoundError(f"SPyNet checkpoint not found: {ckpt}")

    ref_path, supp_path = args.img1, args.img2
    if args.swap:
        ref_path, supp_path = supp_path, ref_path

    ref = load_rgb_tensor(ref_path, device)
    supp = load_rgb_tensor(supp_path, device)
    if ref.shape != supp.shape:
        raise ValueError(
            f"Image size mismatch: ref {tuple(ref.shape)} vs supp {tuple(supp.shape)}"
        )

    _, _, h_full, w_full = ref.shape
    ref_s, supp_s, h_full, w_full, h_s, w_s = resize_for_spynet(
        ref, supp, args.max_side
    )

    spynet = SPyNet(pretrained=ckpt).to(device).eval()
    flow_small = spynet(ref_s, supp_s)[0]  # [2, h_s, w_s]
    flow = upsample_flow_to_full(flow_small, h_full, w_full, h_s, w_s)

    print(f"ref:  {osp.abspath(ref_path)}")
    print(f"supp: {osp.abspath(supp_path)}")
    print(f"full size: {h_full} x {w_full}")
    if (h_s, w_s) != (h_full, w_full):
        print(f"SPyNet size (--max_side {args.max_side}): {h_s} x {w_s}")
    print_flow_stats(flow, prefix="full")
    if (h_s, w_s) != (h_full, w_full):
        print_flow_stats(flow_small, prefix="spynet")

    bgr_flow = flow_to_bgr(flow, mag_percentile=args.mag_percentile)

    stem_ref = osp.splitext(osp.basename(ref_path))[0]
    stem_supp = osp.splitext(osp.basename(supp_path))[0]
    flow_name = f"{stem_ref}_to_{stem_supp}_flow"
    # warp 对象 = supp（被采样变形的那张）；命名 {warp_obj}_to_{target}_warp.png
    warp_name = f"{stem_supp}_to_{stem_ref}_warp"

    if args.output is None:
        out_dir = osp.dirname(osp.abspath(ref_path))
        out_path = osp.join(out_dir, f"{flow_name}.png")
    else:
        out_path = osp.abspath(args.output)
        os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)

    if not cv2.imwrite(out_path, bgr_flow):
        raise RuntimeError(f"Failed to write: {out_path}")
    print(f"Saved flow vis: {out_path}")

    # warp(supp, flow): supp 对齐到 ref 坐标系
    warped = flow_warp(supp, flow.unsqueeze(0))
    if args.warp_output is None:
        warp_dir = osp.dirname(out_path) or "."
        warp_path = osp.join(warp_dir, f"{warp_name}.png")
    else:
        warp_path = osp.abspath(args.warp_output)
        os.makedirs(osp.dirname(warp_path) or ".", exist_ok=True)
    warp_bgr = rgb_tensor_to_bgr(warped)
    if not cv2.imwrite(warp_path, warp_bgr):
        raise RuntimeError(f"Failed to write: {warp_path}")
    print(f"Saved warp ({stem_supp} -> {stem_ref}): {warp_path}")

    if args.save_npy:
        npy_path = osp.abspath(args.save_npy)
        os.makedirs(osp.dirname(npy_path) or ".", exist_ok=True)
        np.save(npy_path, flow.detach().float().cpu().numpy())
        print(f"Saved flow npy: {npy_path}")

    if args.panel:
        panel = np.hstack(
            [rgb_tensor_to_bgr(ref), rgb_tensor_to_bgr(supp), warp_bgr, bgr_flow]
        )
        panel_path = osp.join(osp.dirname(out_path) or ".", f"{stem_supp}_to_{stem_ref}_panel.png")
        cv2.imwrite(panel_path, panel)
        print(f"Saved panel: {panel_path}")


if __name__ == "__main__":
    main()
