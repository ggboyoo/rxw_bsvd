"""
Partial-channel multi-delay causal shift (TSM style) + legacy full-channel Module API.

Primary API: :func:`multi_delay_causal_shift` on ``[N*T, C, H, W]`` (see temporal_shift.shift).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def _split_shift_channels(shift_channels: int, max_delay: int) -> List[Tuple[int, int]]:
    """
    Channel ranges [c0, c1) per delay=1..max_delay.
    Earlier delays are even-sized; the last delay takes the remainder.
    """
    shift_channels = int(shift_channels)
    max_delay = int(max_delay)
    if shift_channels < max_delay:
        raise ValueError(
            f"shift_channels ({shift_channels}) must be >= max_delay ({max_delay}), "
            "because each delay should have at least one channel."
        )
    base = shift_channels // max_delay
    remainder = shift_channels % max_delay
    groups: List[Tuple[int, int]] = []
    start = 0
    for d in range(max_delay):
        size = base if d < max_delay - 1 else base + remainder
        groups.append((start, start + size))
        start += size
    return groups


def multi_delay_causal_shift(
    x: torch.Tensor,
    n_segment: int,
    max_delay: int = 4,
    fold_div: int = 8,
    shift_channels: Optional[int] = None,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Partial-channel past-only multi-delay shift on [N*T, C, H, W].

    ``shift_channels = C // fold_div`` unless overridden. Channels
    ``[shift_channels:, ...)`` keep the current frame; the first ``shift_channels``
    are split across delay=1..max_delay (causal, zero-pad when t < delay).
    """
    nt, c, h, w = x.size()
    max_delay = int(max_delay)
    if max_delay <= 0:
        return x

    if shift_channels is None:
        shift_ch = c // int(fold_div)
    else:
        shift_ch = int(shift_channels)

    if shift_ch <= 0:
        return x

    if shift_ch > c:
        raise ValueError(f"shift_channels ({shift_ch}) must be <= C ({c})")

    if inplace:
        print("WARNING: use inplace shift. it has bugs")
        raise NotImplementedError

    n_batch = nt // n_segment
    x = x.view(n_batch, n_segment, c, h, w)
    out = torch.zeros_like(x)
    out[:, :, shift_ch:] = x[:, :, shift_ch:]

    for delay, (c0, c1) in enumerate(_split_shift_channels(shift_ch, max_delay), start=1):
        if c1 <= c0:
            continue
        if delay < n_segment:
            out[:, delay:, c0:c1] = x[:, :-delay, c0:c1]

    return out.view(nt, c, h, w)


def split_channel_groups(num_channels: int, num_delays: int) -> List[Tuple[int, int]]:
    """
    Channel ranges [start, end) per delay group.
    Earlier groups share floor(C / n); all remainder channels go to the last group.
    """
    if num_delays <= 0:
        raise ValueError(f"num_delays must be positive, got {num_delays}")
    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}")
    base = num_channels // num_delays
    remainder = num_channels % num_delays
    groups: List[Tuple[int, int]] = []
    start = 0
    for i in range(num_delays):
        if i < num_delays - 1:
            size = base
        else:
            size = base + remainder
        groups.append((start, start + size))
        start += size
    if start != num_channels:
        raise RuntimeError(f"channel split mismatch: {start} vs {num_channels}")
    return groups


class MultiDelayCausalShift(nn.Module):
    """
    Past-only multi-delay shift on [B, T, C, H, W].

    Each delay d uses a channel group; delay=0 copies current frame, d>0 copies t-d
  into t and leaves t < d as zero. No future frames are used.
    """

    def __init__(self, delays: Sequence[int] = (0, 1, 2, 3)):
        super().__init__()
        self.delays = tuple(int(d) for d in delays)
        if any(d < 0 for d in self.delays):
            raise ValueError(f"delays must be non-negative, got {self.delays}")

    @property
    def max_delay(self) -> int:
        return max(self.delays) if self.delays else 0

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.dim() != 5:
            raise ValueError(
                f"MultiDelayCausalShift expects [B,T,C,H,W], got shape {tuple(feat.shape)}"
            )
        b, t, c, h, w = feat.shape
        out = feat.new_zeros(b, t, c, h, w)
        groups = split_channel_groups(c, len(self.delays))
        for (c0, c1), delay in zip(groups, self.delays):
            if c1 <= c0:
                continue
            src = feat[:, :, c0:c1]
            if delay == 0:
                out[:, :, c0:c1] = src
            elif delay >= t:
                pass  # all zeros
            else:
                out[:, delay:, c0:c1] = src[:, :-delay]
        return out


# Alias requested in spec
SingleShiftTemporalBank = MultiDelayCausalShift


class TemporalBankFusion(nn.Module):
    """
    Lightweight fusion after multi-delay shift.
    Default: residual + 1x1 conv on shifted features.
    """

    def __init__(
        self,
        channels: int,
        fusion_type: str = "conv1x1",
        residual: bool = True,
        act: str = "leaky_relu",
    ):
        super().__init__()
        self.residual = bool(residual)
        act_layer: nn.Module
        if act == "relu":
            act_layer = nn.ReLU(inplace=True)
        elif act == "relu6":
            act_layer = nn.ReLU6(inplace=True)
        else:
            act_layer = nn.LeakyReLU(0.1, inplace=True)

        layers: List[nn.Module] = []
        if fusion_type == "conv1x1_3x3":
            layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel_size=1, bias=True),
                    act_layer,
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
                ]
            )
        else:
            layers.extend([nn.Conv2d(channels, channels, kernel_size=1, bias=True), act_layer])
        self.fuse = nn.Sequential(*layers)

    def forward(self, feat: torch.Tensor, shifted_feat: torch.Tensor) -> torch.Tensor:
        if feat.shape != shifted_feat.shape:
            raise ValueError(
                f"TemporalBankFusion shape mismatch: {tuple(feat.shape)} vs {tuple(shifted_feat.shape)}"
            )
        if feat.dim() == 5:
            b, t, c, h, w = feat.shape
            x = shifted_feat.reshape(b * t, c, h, w)
            x = self.fuse(x)
            x = x.view(b, t, c, h, w)
        elif feat.dim() == 4:
            x = self.fuse(shifted_feat)
        else:
            raise ValueError(f"expected 4D or 5D tensor, got {feat.dim()}D")
        return feat + x if self.residual else x


def to_btchw(
    x: torch.Tensor, num_frames: Optional[int] = None
) -> Tuple[torch.Tensor, bool]:
    """[B,T,C,H,W] or [B*T,C,H,W] -> [B,T,C,H,W]. Returns (tensor, was_flattened)."""
    if x.dim() == 5:
        return x, False
    if x.dim() != 4:
        raise ValueError(f"expected 4D or 5D input, got {x.dim()}D")
    nt, c, h, w = x.shape
    if num_frames is None or int(num_frames) <= 0:
        raise ValueError(
            "num_frames is required when input is [B*T,C,H,W]; pass num_segments / num_frames."
        )
    f = int(num_frames)
    if nt % f != 0:
        raise ValueError(f"NT={nt} not divisible by num_frames={f}")
    b = nt // f
    return x.view(b, f, c, h, w), True


def from_btchw(x: torch.Tensor, was_flattened: bool) -> torch.Tensor:
    if not was_flattened:
        return x
    b, t, c, h, w = x.shape
    return x.reshape(b * t, c, h, w)


def crop_warmup_frames(
    pred: torch.Tensor,
    target: torch.Tensor,
    warmup: int,
    num_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Drop first ``warmup`` time steps for loss (5D or 4D-with-num_frames).
    """
    warmup = int(warmup)
    if warmup <= 0:
        return pred, target
    if pred.dim() == 5:
        t = pred.size(1)
        if warmup >= t:
            raise ValueError(
                f"warmup_frames={warmup} must be < T={t} for pred [B,T,C,H,W]"
            )
        return pred[:, warmup:], target[:, warmup:]
    if pred.dim() == 4:
        if num_frames is None:
            raise ValueError("num_frames required for [B*T,C,H,W] loss cropping")
        f = int(num_frames)
        nt = pred.size(0)
        if warmup >= f:
            raise ValueError(f"warmup_frames={warmup} must be < num_frames={f}")
        b = nt // f
        pred = pred.view(b, f, *pred.shape[1:])[:, warmup:].reshape(-1, *pred.shape[2:])
        target = target.view(b, f, *target.shape[1:])[:, warmup:].reshape(
            -1, *target.shape[2:]
        )
        return pred, target
    raise ValueError(f"pred must be 4D or 5D, got {pred.dim()}D")
