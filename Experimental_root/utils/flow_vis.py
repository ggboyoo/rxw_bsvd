"""Optical-flow and warp-error visualization (Middlebury / RAFT style)."""

from __future__ import annotations

import numpy as np
import torch


def _middlebury_colorwheel() -> np.ndarray:
    ry, yg, gc, cb, bm, mr = 15, 6, 4, 11, 13, 6
    ncols = ry + yg + gc + cb + bm + mr
    colorwheel = np.zeros((ncols, 3), dtype=np.float64)
    col = 0

    colorwheel[col : col + ry, 0] = 255
    colorwheel[col : col + ry, 1] = np.floor(255 * np.arange(ry) / ry)
    col += ry

    colorwheel[col : col + yg, 0] = 255 - np.floor(255 * np.arange(yg) / yg)
    colorwheel[col : col + yg, 1] = 255
    col += yg

    colorwheel[col : col + gc, 1] = 255
    colorwheel[col : col + gc, 2] = np.floor(255 * np.arange(gc) / gc)
    col += gc

    colorwheel[col : col + cb, 1] = 255 - np.floor(255 * np.arange(cb) / cb)
    colorwheel[col : col + cb, 2] = 255
    col += cb

    colorwheel[col : col + bm, 2] = 255
    colorwheel[col : col + bm, 0] = np.floor(255 * np.arange(bm) / bm)
    col += bm

    colorwheel[col : col + mr, 2] = 255 - np.floor(255 * np.arange(mr) / mr)
    colorwheel[col : col + mr, 0] = 255

    return colorwheel.astype(np.float32)


def flow_to_bgr(flow_2chw: torch.Tensor, mag_percentile: float = 99.0) -> np.ndarray:
    """
    Middlebury color wheel: hue = direction, saturation = magnitude (p95/p99 clip), V=1.
    """
    import cv2

    if flow_2chw.dim() != 3 or flow_2chw.size(0) != 2:
        raise ValueError(f"Expected flow [2,H,W], got {tuple(flow_2chw.shape)}")

    u = flow_2chw[0].detach().float().cpu().numpy()
    v = flow_2chw[1].detach().float().cpu().numpy()
    colorwheel = _middlebury_colorwheel()
    ncols = colorwheel.shape[0]

    nan_mask = np.isnan(u) | np.isnan(v)
    u = np.nan_to_num(u, nan=0.0)
    v = np.nan_to_num(v, nan=0.0)

    mag = np.sqrt(u * u + v * v)
    pct = float(mag_percentile)
    mag_clip = max(float(np.percentile(mag, pct)), 1e-6)
    mag_norm = np.clip(mag / mag_clip, 0.0, 1.0)

    ang = np.arctan2(-v, -u) / np.pi
    fk = (ang + 1.0) / 2.0 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = (k0 + 1) % ncols
    f = fk - k0

    dir_rgb = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.float32)
    for ch in range(3):
        col = colorwheel[k0, ch] * (1.0 - f) + colorwheel[k1, ch] * f
        dir_rgb[..., ch] = col

    hsv = cv2.cvtColor(np.clip(dir_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = mag_norm * 255.0
    hsv[..., 2] = 255.0
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    rgb[nan_mask] = 255
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def warp_error_to_bgr(
    gt_prev: torch.Tensor,
    gt_curr: torch.Tensor,
    flow_2hw: torch.Tensor,
    align_corners: bool = True,
    err_percentile: float = 99.0,
) -> np.ndarray:
    """
    |warp(gt_prev, flow) - gt_curr| mean over RAW channels -> JET heatmap (BGR uint8).

    Args:
        gt_prev, gt_curr: [4, H, W]
        flow_2hw: [2, H, W]
    """
    import cv2

    from Experimental_root.archs.flow_shift_ops import flow_warp

    prev = gt_prev.unsqueeze(0)
    curr = gt_curr.unsqueeze(0)
    flow = flow_2hw.unsqueeze(0)
    warped = flow_warp(prev, flow, align_corners=align_corners)
    err = (warped - curr).abs().mean(dim=1, keepdim=False)[0]
    err_np = err.detach().float().cpu().numpy()
    err_np = np.nan_to_num(err_np, nan=0.0)

    scale = max(float(np.percentile(err_np, err_percentile)), 1e-6)
    norm = np.clip(err_np / scale, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)
