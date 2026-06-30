"""
Single-shift BSVD blocks (does not modify DenBlockRaw).

Each :class:`DenBlockRawSingleShift`:
  shallow CvBlock + partial-channel multi-delay causal shift -> spatial U-Net.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from Experimental_root.archs.archs_2d.wnet_models import (
    CvBlock,
    DownBlock,
    OutputCvBlock,
    UpBlock,
)
from Experimental_root.archs.temporal_shift_ops.multi_delay_causal_shift import (
    multi_delay_causal_shift,
)


class DenBlockRawSingleShift(nn.Module):
    """One stage: shallow + partial-channel shift, then spatial path."""

    def __init__(
        self,
        chns=(32, 64, 128),
        out_ch=4,
        in_ch=4,
        norm="bn",
        bias=True,
        act="relu",
        num_segments=11,
        temporal_max_delay=4,
        fold_div=8,
        temporal_shift_channels: Optional[int] = None,
        use_single_temporal_bank=True,
    ):
        super().__init__()
        self.chs_lyr0, self.chs_lyr1, self.chs_lyr2 = chns
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.num_segments = int(num_segments)
        self.temporal_max_delay = int(temporal_max_delay)
        self.fold_div = int(fold_div)
        self.temporal_shift_channels = temporal_shift_channels
        self.use_single_temporal_bank = bool(use_single_temporal_bank)

        self.inc = CvBlock(in_ch=in_ch, out_ch=self.chs_lyr0, norm=norm, bias=bias, act=act)
        self.downc0 = DownBlock(
            in_ch=self.chs_lyr0, out_ch=self.chs_lyr1, norm=norm, bias=bias, act=act
        )
        self.downc1 = DownBlock(
            in_ch=self.chs_lyr1, out_ch=self.chs_lyr2, norm=norm, bias=bias, act=act
        )
        self.upc2 = UpBlock(
            in_ch=self.chs_lyr2, out_ch=self.chs_lyr1, norm=norm, bias=bias, act=act
        )
        self.upc1 = UpBlock(
            in_ch=self.chs_lyr1, out_ch=self.chs_lyr0, norm=norm, bias=bias, act=act
        )
        self.outc = OutputCvBlock(
            in_ch=self.chs_lyr0, out_ch=out_ch, norm=norm, bias=bias, act=act
        )
        self.reset_params()

    @staticmethod
    def weight_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def reset_params(self):
        for m in self.modules():
            self.weight_init(m)

    def forward_shallow_shift(self, in1: torch.Tensor) -> torch.Tensor:
        """Shallow CvBlock, then partial-channel past-only multi-delay shift."""
        x0 = self.inc(in1)
        if not self.use_single_temporal_bank or self.num_segments <= 1:
            return x0
        if x0.size(0) % self.num_segments != 0:
            raise ValueError(
                f"NT={x0.size(0)} not divisible by num_segments={self.num_segments}"
            )
        return multi_delay_causal_shift(
            x0,
            n_segment=self.num_segments,
            max_delay=self.temporal_max_delay,
            fold_div=self.fold_div,
            shift_channels=self.temporal_shift_channels,
            inplace=False,
        )

    def forward_spatial(self, x0: torch.Tensor, in1: torch.Tensor) -> torch.Tensor:
        x1 = self.downc0(x0)
        x2 = self.downc1(x1)
        x2 = self.upc2(x2)
        x1 = self.upc1(x1 + x2)
        x = self.outc(x0 + x1)
        n = min(4, in1.size(1), x.size(1))
        x[:, :n] = in1[:, :n] - x[:, :n]
        return x

    def forward(self, in1: torch.Tensor) -> torch.Tensor:
        x0 = self.forward_shallow_shift(in1)
        return self.forward_spatial(x0, in1)


class WNetRawSingleShift(nn.Module):
    """WNetRaw with every stage = DenBlockRawSingleShift (one partial shift per stage)."""

    def __init__(
        self,
        chns=(32, 64, 128),
        mid_ch=4,
        stage_num=2,
        in_ch=4,
        out_ch=4,
        norm="bn",
        act="relu",
        interm_ch=30,
        blind=False,
        num_segments=11,
        temporal_max_delay=4,
        fold_div=8,
        temporal_shift_channels: Optional[int] = None,
        use_single_temporal_bank=True,
        **kwargs,
    ):
        super().__init__()
        self.num_segments = int(num_segments)
        self.stage_num = int(stage_num)
        self.nets_list = nn.ModuleList()

        for i in np.arange(self.stage_num):
            stage_in_ch = in_ch if i == 0 else mid_ch
            stage_out_ch = out_ch if i == (self.stage_num - 1) else mid_ch
            self.nets_list.append(
                DenBlockRawSingleShift(
                    chns=chns,
                    out_ch=stage_out_ch,
                    in_ch=stage_in_ch,
                    norm=norm,
                    act=act,
                    num_segments=num_segments,
                    temporal_max_delay=temporal_max_delay,
                    fold_div=fold_div,
                    temporal_shift_channels=temporal_shift_channels,
                    use_single_temporal_bank=use_single_temporal_bank,
                )
            )
        self.reset_params()

    @staticmethod
    def weight_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def reset_params(self):
        for m in self.modules():
            self.weight_init(m)

    def forward(self, x, debug=False):
        for i in range(self.stage_num):
            x = self.nets_list[i](x)
        return x
