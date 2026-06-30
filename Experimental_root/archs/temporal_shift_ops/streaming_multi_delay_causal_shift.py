"""
Stateful past-only multi-delay causal shift for frame-by-frame streaming.

Matches batch :func:`multi_delay_causal_shift` when histories are filled; early frames
use zero padding for t < delay (same as batch mode).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from Experimental_root.archs.temporal_shift_ops.multi_delay_causal_shift import (
    _split_shift_channels,
)


class StreamingMultiDelayCausalShift(nn.Module):
    """
    One step per frame on ``[N, C, H, W]`` (typically N=1).

    History stores only ``[:, :shift_ch]`` (C//fold_div by default); non-shift
    channels always come from the current frame. Up to ``max_delay`` past steps.
    """

    def __init__(
        self,
        max_delay: int = 4,
        fold_div: int = 8,
        shift_channels: Optional[int] = None,
    ):
        super().__init__()
        self.max_delay = int(max_delay)
        self.fold_div = int(fold_div)
        self.shift_channels_cfg = shift_channels
        self._history: List[torch.Tensor] = []

    def reset(self) -> None:
        self._history.clear()

    def _shift_ch(self, c: int) -> int:
        if self.shift_channels_cfg is not None:
            return int(self.shift_channels_cfg)
        return c // self.fold_div

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"StreamingMultiDelayCausalShift expects [N,C,H,W], got {x.dim()}D")
        n, c, h, w = x.shape
        shift_ch = self._shift_ch(c)
        if shift_ch <= 0 or self.max_delay <= 0:
            return x

        if shift_ch > c:
            raise ValueError(f"shift_channels ({shift_ch}) must be <= C ({c})")

        out = x.clone()
        out[:, shift_ch:] = x[:, shift_ch:]
        groups = _split_shift_channels(shift_ch, self.max_delay)
        for delay, (c0, c1) in enumerate(groups, start=1):
            if c1 <= c0:
                continue
            if len(self._history) >= delay:
                past = self._history[-delay]
                out[:, c0:c1] = past[:, c0:c1]
            else:
                out[:, c0:c1] = 0

        self._append_history(x, shift_ch)
        return out

    def _append_history(self, x: torch.Tensor, shift_ch: int) -> None:
        self._history.append(x[:, :shift_ch].detach().contiguous())
        if len(self._history) > self.max_delay:
            self._history.pop(0)
