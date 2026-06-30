"""Flow warp + past-only channel shift for sequence features [N, F, C, H, W]."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def flow_warp(
    feat_flat: torch.Tensor,
    flow_flat: torch.Tensor,
    align_corners: bool = True,
) -> torch.Tensor:
    """Backward warp features; feat_flat [B,C,H,W], flow_flat [B,2,H,W]."""
    if feat_flat.dim() != 4 or flow_flat.dim() != 4:
        raise ValueError("feat_flat and flow_flat must be 4D")
    b, _, h, w = feat_flat.shape
    if flow_flat.shape[0] != b or flow_flat.shape[2:] != (h, w):
        raise ValueError("Batch/spatial mismatch between feat and flow")

    device, dtype = feat_flat.device, feat_flat.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0) + flow_flat[:, 0]
    grid_y = yy.unsqueeze(0) + flow_flat[:, 1]

    if align_corners:
        if h == 1 or w == 1:
            raise ValueError("align_corners=True requires H,W > 1")
        norm_x = 2.0 * grid_x / (w - 1) - 1.0
        norm_y = 2.0 * grid_y / (h - 1) - 1.0
    else:
        norm_x = 2.0 * (grid_x + 0.5) / w - 1.0
        norm_y = 2.0 * (grid_y + 0.5) / h - 1.0

    grid = torch.stack((norm_x, norm_y), dim=-1)
    return F.grid_sample(
        feat_flat,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=align_corners,
    )


def resize_flow_to_feature_resolution(
    flow_seq: torch.Tensor,
    target_h: int,
    target_w: int,
    align_corners: bool = True,
) -> torch.Tensor:
    """Resize flow [N, F-1, 2, H0, W0] to (target_h, target_w) and scale displacements."""
    if flow_seq.numel() == 0:
        return flow_seq
    n, fm1, _, h0, w0 = flow_seq.shape
    if h0 == target_h and w0 == target_w:
        return flow_seq

    flat = flow_seq.reshape(n * fm1, 2, h0, w0)
    resized = F.interpolate(
        flat, size=(target_h, target_w), mode="bilinear", align_corners=align_corners
    )
    resized[:, 0] = resized[:, 0] * (target_w / float(w0))
    resized[:, 1] = resized[:, 1] * (target_h / float(h0))
    return resized.view(n, fm1, 2, target_h, target_w)


def shift_channels_from_div(channels: int, shift_div: int) -> int:
    if shift_div <= 0:
        return 0
    return max(1, channels // shift_div)


def apply_flow_past_shift(
    feat_seq: torch.Tensor,
    flow_seq: torch.Tensor,
    shift_div: int = 8,
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Warp previous-frame features and graft into the first ``C // shift_div`` channels.

    Args:
        feat_seq: [N, F, C, H, W]
        flow_seq: [N, F-1, 2, H, W] at full resolution (frame t -> t+1)
    """
    n, f, c, h, w = feat_seq.shape
    c_shift = shift_channels_from_div(c, shift_div)
    if c_shift <= 0 or f <= 1 or flow_seq.numel() == 0:
        return feat_seq

    flow_resized = resize_flow_to_feature_resolution(
        flow_seq, target_h=h, target_w=w, align_corners=align_corners
    )
    prev_flat = feat_seq[:, :-1].reshape(n * (f - 1), c, h, w)
    flow_flat = flow_resized.reshape(n * (f - 1), 2, h, w)
    aligned_prev_flat = flow_warp(prev_flat, flow_flat, align_corners=align_corners)
    aligned_prev = aligned_prev_flat.view(n, f - 1, c, h, w)

    aligned_past = torch.zeros_like(feat_seq)
    aligned_past[:, 1:] = aligned_prev

    out = feat_seq.clone()
    out[:, :, :c_shift] = aligned_past[:, :, :c_shift]
    return out
