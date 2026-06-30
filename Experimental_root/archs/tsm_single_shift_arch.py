"""
TSN / BSVD with a single partial-channel multi-delay causal shift per stage.

Forward matches :class:`TSN` (single ``base_model(model_input)`` call).
Original :class:`TSN` / :class:`DenBlockRaw` are unchanged.

Frame-by-frame streaming inference: :class:`TSN_SingleShiftStreaming` in
``tsm_single_shift_streaming_arch.py`` (see ``test_single_shift_streaming.py``).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY

from Experimental_root.archs.archs_2d.denblock_raw_single_shift import WNetRawSingleShift


@ARCH_REGISTRY.register()
class TSN_SingleShift(nn.Module):
    """Same I/O as TSN; each stage does shallow + partial-channel shift once."""

    def __init__(
        self,
        num_segments=11,
        base_model="WNet_multistage_raw",
        shift_type="no_temporal_shift",
        shift_div=8,
        inplace=False,
        net2d_opt=None,
        enable_past_buffer=True,
        use_single_temporal_bank=True,
        temporal_max_delay=4,
        temporal_shift_channels=None,
        temporal_delays=None,
        disable_internal_tsm=True,
        **kwargs,
    ):
        super().__init__()

        if net2d_opt is None:
            net2d_opt = {}
        self.reshape = True
        self.num_segments = int(num_segments)
        self.shift_type = shift_type
        self.shift_div = int(shift_div)
        self.base_model_name = base_model
        self.net2d_opt = net2d_opt
        self.enable_past_buffer = enable_past_buffer
        self.inplace = inplace
        self.use_single_temporal_bank = bool(use_single_temporal_bank)

        if temporal_delays is not None and len(temporal_delays) > 0:
            delays = [int(d) for d in temporal_delays if int(d) > 0]
            self.temporal_max_delay = max(delays) if delays else int(temporal_max_delay)
        else:
            self.temporal_max_delay = int(temporal_max_delay)

        self.temporal_shift_channels = temporal_shift_channels

        if (
            not disable_internal_tsm
            and shift_type != "no_temporal_shift"
            and "TSM" in shift_type
        ):
            raise ValueError(
                "TSN_SingleShift only supports per-stage multi_delay_causal_shift in "
                "DenBlockRawSingleShift; set disable_internal_tsm: true and "
                "shift_type: no_temporal_shift (do not wrap CvBlock with TemporalShift)."
            )

        self._prepare_base_model(base_model)
        shift_ch = self.temporal_shift_channels
        if shift_ch is None:
            chns = self.net2d_opt.get("chns", [64, 128, 256])
            feat_c = chns[0] if isinstance(chns, (list, tuple)) else int(chns)
            shift_ch = feat_c // self.shift_div
        print(
            "=> TSN_SingleShift: max_delay={}, fold_div={}, shift_channels={}, "
            "internal_tsm=no (shift only in DenBlockRawSingleShift.forward_shallow_shift)".format(
                self.temporal_max_delay,
                self.shift_div,
                shift_ch,
            )
        )

    def _prepare_base_model(self, base_model: str):
        print("=> base model: {}".format(base_model))
        opt = self.net2d_opt

        if base_model == "WNet_multistage_raw":
            self.base_model = WNetRawSingleShift(
                chns=opt.get("chns", [64, 128, 256]),
                mid_ch=opt.get("mid_ch", 4),
                stage_num=opt.get("stage_num", 2),
                in_ch=opt.get("in_ch", 4),
                out_ch=opt.get("out_ch", 4),
                norm=opt.get("norm", "bn"),
                act=opt.get("act", "relu"),
                interm_ch=opt.get("interm_ch", 30),
                blind=opt.get("blind", False),
                num_segments=self.num_segments,
                temporal_max_delay=self.temporal_max_delay,
                fold_div=self.shift_div,
                temporal_shift_channels=self.temporal_shift_channels,
                use_single_temporal_bank=self.use_single_temporal_bank,
            )
        elif base_model == "WNet_multistage":
            raise NotImplementedError(
                "TSN_SingleShift only supports WNet_multistage_raw; use type: TSN for RGB WNet."
            )
        else:
            raise NotImplementedError(f"No such model: {base_model}")

    def forward(self, input: torch.Tensor, noise_map: Optional[torch.Tensor] = None):
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2)
        if len(input.shape) == 5:
            n, f, c, h, w = input.shape
            model_input = input.reshape(n * f, c, h, w)
        else:
            model_input = input
        base_out = self.base_model(model_input)
        if len(input.shape) == 5:
            nf, c, h, w = base_out.shape
            base_out = base_out.reshape(n, f, c, h, w)
        return base_out


BSVD_OneShotTSM = TSN_SingleShift
BSVD_SingleShift = TSN_SingleShift
