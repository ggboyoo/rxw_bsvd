"""Packed 4ch pseudo-RAW <-> Bayer mosaic and forward ISP (ISPTensor)."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from Experimental_root.data.isp import ISPTensor


def packed_4ch_to_mosaic(packed: torch.Tensor) -> torch.Tensor:
    """
    RGGB pack [..., 4, Hp, Wp] -> Bayer mosaic [..., 1, 2*Hp, 2*Wp].
    """
    if packed.size(-3) != 4:
        raise ValueError(f"Expected 4-channel packed RAW, got shape {tuple(packed.shape)}")
    hp, wp = packed.shape[-2], packed.shape[-1]
    h, w = hp * 2, wp * 2
    lead = packed.shape[:-3]
    raw = packed.new_zeros(*lead, 1, h, w)
    # Channel is dim -3 ([..., 4, Hp, Wp]); do NOT use packed[..., 0] (that slices W).
    raw[..., 0, 0::2, 0::2] = packed[..., 0, :, :]
    raw[..., 0, 0::2, 1::2] = packed[..., 1, :, :]
    raw[..., 0, 1::2, 0::2] = packed[..., 2, :, :]
    raw[..., 0, 1::2, 1::2] = packed[..., 3, :, :]
    return raw


def packed_to_rgb(
    packed: torch.Tensor,
    isp: Union[ISPTensor, nn.Module],
) -> torch.Tensor:
    """[..., 4, Hp, Wp] -> [..., 3, 2*Hp, 2*Wp] via forward ISP."""
    raw = packed_4ch_to_mosaic(packed)
    return isp(raw)


def rgb_flow_to_packed_resolution(
    flow_rgb: torch.Tensor,
    hp: int,
    wp: int,
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Downsample RGB-domain flow (pixel displacements at full Bayer resolution)
    to packed-RAW grid (Hp x Wp). Magnitude scales by 0.5 when resolution halves.
    """
    flow = torch.nn.functional.interpolate(
        flow_rgb,
        size=(hp, wp),
        mode="bilinear",
        align_corners=align_corners,
    )
    return flow * 0.5


def sequence_packed_to_rgb_pairs(
    packed_seq: torch.Tensor,
    isp: Union[ISPTensor, nn.Module],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    packed_seq [N, F, 4, Hp, Wp] -> rgb_prev, rgb_curr [N*(F-1), 3, H, W].
    """
    n, f, _, hp, wp = packed_seq.shape
    if f <= 1:
        raise ValueError("sequence_packed_to_rgb_pairs needs F > 1")
    prev = packed_seq[:, :-1].reshape(n * (f - 1), 4, hp, wp)
    curr = packed_seq[:, 1:].reshape(n * (f - 1), 4, hp, wp)
    rgb_prev = packed_to_rgb(prev, isp)
    rgb_curr = packed_to_rgb(curr, isp)
    return rgb_prev, rgb_curr
