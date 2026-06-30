"""
Streaming (frame-by-frame) variant of DenBlockRawSingleShift / WNetRawSingleShift.

API mirrors BSVD/MSVD: ``reset()``, ``feedin_one_element(x)``, ``streaming_forward(seq)``.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from Experimental_root.archs.archs_2d.wnet_models import (
    CvBlock,
    DownBlock,
    OutputCvBlock,
    UpBlock,
)
from Experimental_root.archs.temporal_shift_ops.streaming_multi_delay_causal_shift import (
    StreamingMultiDelayCausalShift,
)


class DenBlockRawSingleShiftStreaming(nn.Module):
    """One stage: shallow CvBlock + streaming partial shift + spatial U-Net."""

    def __init__(
        self,
        chns=(32, 64, 128),
        out_ch=4,
        in_ch=4,
        norm="bn",
        bias=True,
        act="relu",
        temporal_max_delay=4,
        fold_div=8,
        temporal_shift_channels: Optional[int] = None,
        use_single_temporal_bank=True,
    ):
        super().__init__()
        self.chs_lyr0, self.chs_lyr1, self.chs_lyr2 = chns
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.temporal_max_delay = int(temporal_max_delay)
        self.fold_div = int(fold_div)
        self.temporal_shift_channels = temporal_shift_channels
        self.use_single_temporal_bank = bool(use_single_temporal_bank)

        self.inc = CvBlock(in_ch=in_ch, out_ch=self.chs_lyr0, norm=norm, bias=bias, act=act)
        self.shift_bank = StreamingMultiDelayCausalShift(
            max_delay=self.temporal_max_delay,
            fold_div=self.fold_div,
            shift_channels=self.temporal_shift_channels,
        )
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

    def reset(self) -> None:
        self.shift_bank.reset()

    def forward_shallow_shift(self, in1: torch.Tensor) -> torch.Tensor:
        x0 = self.inc(in1)
        if not self.use_single_temporal_bank:
            return x0
        return self.shift_bank.step(x0)

    def forward_spatial(self, x0: torch.Tensor, in1: torch.Tensor) -> torch.Tensor:
        x1 = self.downc0(x0)
        x2 = self.downc1(x1)
        x2 = self.upc2(x2)
        x1 = self.upc1(x1 + x2)
        x = self.outc(x0 + x1)
        n = min(4, in1.size(1), x.size(1))
        x[:, :n] = in1[:, :n] - x[:, :n]
        return x

    def feedin_one_element(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """One packed RAW frame ``[1,C,H,W]`` in, denoised ``[1,C,H,W]`` out. ``None`` -> ``None``."""
        if x is None:
            return None
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x0 = self.forward_shallow_shift(x)
        return self.forward_spatial(x0, x)


class WNetRawSingleShiftStreaming(nn.Module):
    """Multi-stage streaming WNet; weights match :class:`WNetRawSingleShift`."""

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
        temporal_max_delay=4,
        fold_div=8,
        temporal_shift_channels: Optional[int] = None,
        use_single_temporal_bank=True,
        **kwargs,
    ):
        super().__init__()
        del interm_ch, blind, kwargs
        self.stage_num = int(stage_num)
        self.shift_num = 0
        self.nets_list = nn.ModuleList()

        for i in np.arange(self.stage_num):
            stage_in_ch = in_ch if i == 0 else mid_ch
            stage_out_ch = out_ch if i == (self.stage_num - 1) else mid_ch
            self.nets_list.append(
                DenBlockRawSingleShiftStreaming(
                    chns=chns,
                    out_ch=stage_out_ch,
                    in_ch=stage_in_ch,
                    norm=norm,
                    act=act,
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

    def reset(self) -> None:
        for stage in self.nets_list:
            stage.reset()

    def feedin_one_element(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        cur = x
        for stage in self.nets_list:
            cur = stage.feedin_one_element(cur)
        return cur

    def streaming_forward(self, input_seq) -> torch.Tensor:
        """
        MSVD-style streaming: one output per input frame, no ``None`` flush.

        Args:
            input_seq: ``[T,C,H,W]`` or list of ``[1,C,H,W]`` tensors.

        Returns:
            ``[T,C,H,W]`` denoised sequence.
        """
        out_seq: List[torch.Tensor] = []
        if isinstance(input_seq, torch.Tensor):
            n, c, h, w = input_seq.shape
            input_seq = [input_seq[i : i + 1, ...] for i in range(n)]
        if not isinstance(input_seq, list):
            raise TypeError("input_seq must be a tensor [T,C,H,W] or a list of frames")

        with torch.no_grad():
            for x in input_seq:
                y = self.feedin_one_element(x)
                if y is not None:
                    out_seq.append(y)
            self.reset()
        return torch.cat(out_seq, dim=0)

    def forward(self, x, debug=False):
        del debug
        if x.dim() != 4:
            raise ValueError("batch forward expects [N*T,C,H,W]; use streaming_forward for streams")
        return self.streaming_forward(x)
