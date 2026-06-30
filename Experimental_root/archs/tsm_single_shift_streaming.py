"""
Streaming inference for TSN_SingleShift (frame-by-frame, past-only multi-delay shift).

Training uses :class:`TSN_SingleShift` + batch ``multi_delay_causal_shift``; this module
reuses the same weights with per-stage :class:`StreamingMultiDelayCausalShift` buffers.

API (same family as BSVD / MSVD):
    reset()
    feedin_one_element(x)  -> one denoised frame per call
    streaming_forward(seq) -> [T,C,H,W]
"""

from __future__ import annotations

from typing import List, Optional, Union

import torch
import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY

from Experimental_root.archs.archs_2d.denblock_raw_single_shift_streaming import (
    WNetRawSingleShiftStreaming,
)


def _extract_base_model_state(ckpt_state: dict, prefix: str = "base_model.") -> dict:
    out = {}
    for k, v in ckpt_state.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
        elif k.startswith("module." + prefix):
            out[k[len("module." + prefix) :]] = v
    return out


@ARCH_REGISTRY.register()
class TSN_SingleShiftStreaming(nn.Module):
    """
    Streaming TSN wrapper for :class:`WNetRawSingleShiftStreaming`.

    ``shift_num`` equals ``temporal_max_delay`` (for logging); like MSVD there is no
    pipeline flush — one output frame per input frame.
    """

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
        pretrain_ckpt=None,
        **kwargs,
    ):
        super().__init__()
        del enable_past_buffer, inplace, kwargs

        if net2d_opt is None:
            net2d_opt = {}
        self.reshape = True
        self.num_segments = int(num_segments)
        self.shift_type = shift_type
        self.shift_div = int(shift_div)
        self.base_model_name = base_model
        self.net2d_opt = net2d_opt
        self.use_single_temporal_bank = bool(use_single_temporal_bank)

        if temporal_delays is not None and len(temporal_delays) > 0:
            delays = [int(d) for d in temporal_delays if int(d) > 0]
            self.temporal_max_delay = max(delays) if delays else int(temporal_max_delay)
        else:
            self.temporal_max_delay = int(temporal_max_delay)

        self.temporal_shift_channels = temporal_shift_channels
        # MSVD-style: one denoised frame per input frame (no BSVD None-flush).
        self.shift_num = 0

        if (
            not disable_internal_tsm
            and shift_type != "no_temporal_shift"
            and "TSM" in shift_type
        ):
            raise ValueError(
                "TSN_SingleShiftStreaming uses DenBlockRawSingleShiftStreaming only; "
                "set disable_internal_tsm: true and shift_type: no_temporal_shift."
            )

        self._prepare_base_model(base_model)
        shift_ch = self.temporal_shift_channels
        if shift_ch is None:
            chns = self.net2d_opt.get("chns", [64, 128, 256])
            feat_c = chns[0] if isinstance(chns, (list, tuple)) else int(chns)
            shift_ch = feat_c // self.shift_div

        print(
            "=> TSN_SingleShiftStreaming: max_delay={}, fold_div={}, shift_channels={}, "
            "shift_num={} (MSVD-style, no None flush)".format(
                self.temporal_max_delay,
                self.shift_div,
                shift_ch,
                self.shift_num,
            )
        )

        if pretrain_ckpt is not None:
            self.load_from_checkpoint(pretrain_ckpt)

    def _prepare_base_model(self, base_model: str) -> None:
        print("=> streaming base model: {}".format(base_model))
        opt = self.net2d_opt

        if base_model == "WNet_multistage_raw":
            self.base_model = WNetRawSingleShiftStreaming(
                chns=opt.get("chns", [64, 128, 256]),
                mid_ch=opt.get("mid_ch", 4),
                stage_num=opt.get("stage_num", 2),
                in_ch=opt.get("in_ch", 4),
                out_ch=opt.get("out_ch", 4),
                norm=opt.get("norm", "bn"),
                act=opt.get("act", "relu"),
                interm_ch=opt.get("interm_ch", 30),
                blind=opt.get("blind", False),
                temporal_max_delay=self.temporal_max_delay,
                fold_div=self.shift_div,
                temporal_shift_channels=self.temporal_shift_channels,
                use_single_temporal_bank=self.use_single_temporal_bank,
            )
        else:
            raise NotImplementedError(
                f"TSN_SingleShiftStreaming only supports WNet_multistage_raw, got {base_model}"
            )

    def load_from_checkpoint(self, path: str, strict: bool = False) -> None:
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt.get("params", ckpt)
        sub = _extract_base_model_state(state)
        if not sub:
            sub = _extract_base_model_state(state, prefix="")
        missing, unexpected = self.base_model.load_state_dict(sub, strict=strict)
        print(f"load streaming weights from {path}")
        if missing:
            print(f"  missing keys: {len(missing)}")
        if unexpected:
            print(f"  unexpected keys: {len(unexpected)}")

    def reset(self) -> None:
        self.base_model.reset()

    def feedin_one_element(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return self.base_model.feedin_one_element(x)

    def streaming_forward(
        self, input_seq: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        return self.base_model.streaming_forward(input_seq)

    def forward(
        self, input: torch.Tensor, noise_map: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2)
        if len(input.shape) == 5:
            n, f, c, h, w = input.shape
            flat = input.reshape(n * f, c, h, w)
            base_out = self.streaming_forward(flat)
            return base_out.reshape(n, f, *base_out.shape[1:])
        return self.streaming_forward(input)


BSVD_SingleShiftStreaming = TSN_SingleShiftStreaming
