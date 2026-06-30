"""SPyNet-based flow on RGB (ISP from packed RAW); flow downsampled to feature grid."""

from __future__ import annotations

import importlib.util
import os
from contextlib import nullcontext
from typing import Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from Experimental_root.flow_model.spynet_module import (
    SPyNet,
    default_spynet_pretrained,
    load_spynet_checkpoint,
)


def _load_isp_tensor_class() -> Type[nn.Module]:
    """Load :class:`ISPTensor` without importing ``Experimental_root.data`` package."""
    isp_path = os.path.join(
        os.path.dirname(__file__), os.pardir, "data", "isp.py"
    )
    spec = importlib.util.spec_from_file_location("exp_isp_module", isp_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.ISPTensor


def _packed_4ch_to_mosaic(packed: torch.Tensor) -> torch.Tensor:
    if packed.size(-3) != 4:
        raise ValueError(f"Expected 4-channel packed RAW, got {tuple(packed.shape)}")
    hp, wp = packed.shape[-2], packed.shape[-1]
    h, w = hp * 2, wp * 2
    lead = packed.shape[:-3]
    raw = packed.new_zeros(*lead, 1, h, w)
    raw[..., 0, 0::2, 0::2] = packed[..., 0, :, :]
    raw[..., 0, 0::2, 1::2] = packed[..., 1, :, :]
    raw[..., 0, 1::2, 0::2] = packed[..., 2, :, :]
    raw[..., 0, 1::2, 1::2] = packed[..., 3, :, :]
    return raw


def _packed_to_rgb(packed: torch.Tensor, isp: nn.Module) -> torch.Tensor:
    return isp(_packed_4ch_to_mosaic(packed))


def _rgb_flow_to_packed_resolution(
    flow_rgb: torch.Tensor,
    hp: int,
    wp: int,
    align_corners: bool = True,
) -> torch.Tensor:
    flow = F.interpolate(
        flow_rgb, size=(hp, wp), mode="bilinear", align_corners=align_corners
    )
    return flow * 0.5


class SPyNetFlowEstimator(nn.Module):
    """
    Optical flow via frozen/pretrained SPyNet on RGB.

    - ``in_ch == 3``: treat input as RGB at native resolution.
    - ``in_ch == 4``: packed RGGB RAW [Hp, Wp] -> ISP -> RGB [2Hp, 2Wp] -> SPyNet
      -> downsample flow to [Hp, Wp] (displacement scale x0.5).
    - other ``in_ch``: single-channel Bayer [H, W] -> ISP -> RGB -> flow at [H, W].
    """

    def __init__(
        self,
        in_ch: int = 4,
        spynet_pretrained: Optional[str] = None,
        freeze_spynet: bool = True,
        flow_down_align_corners: bool = True,
        isp_r_gain: float = 1.8,
        isp_b_gain: float = 1.5,
        isp_gamma: float = 2.2,
        isp_ccm: Optional[list] = None,
        max_flow: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.flow_down_align_corners = bool(flow_down_align_corners)
        self.max_flow = max_flow

        if spynet_pretrained is None:
            spynet_pretrained = default_spynet_pretrained()

        self.spynet = SPyNet(pretrained=spynet_pretrained)
        self.freeze_spynet = bool(freeze_spynet)
        if self.freeze_spynet:
            for p in self.spynet.parameters():
                p.requires_grad = False
            self.spynet.eval()

        self._needs_isp = self.in_ch != 3
        if self._needs_isp:
            isp_cls = _load_isp_tensor_class()
            self.isp = isp_cls(
                r_gain=isp_r_gain,
                b_gain=isp_b_gain,
                ccm=isp_ccm,
                gamma=isp_gamma,
            )
            for p in self.isp.parameters():
                p.requires_grad = False
        else:
            self.isp = None

    def _seq_to_rgb_pairs(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return rgb_prev, rgb_curr flat [N*(F-1),3,H,W] and packed (hp, wp) if applicable."""
        n, f, c, h, w = seq.shape
        if f <= 1:
            raise ValueError("SPyNetFlowEstimator needs F > 1")

        if c == 3:
            prev = seq[:, :-1].reshape(n * (f - 1), 3, h, w)
            curr = seq[:, 1:].reshape(n * (f - 1), 3, h, w)
            return prev, curr, h, w

        if c == 4:
            hp, wp = h, w
            prev_p = seq[:, :-1].reshape(n * (f - 1), 4, hp, wp)
            curr_p = seq[:, 1:].reshape(n * (f - 1), 4, hp, wp)
            assert self.isp is not None
            rgb_prev = _packed_to_rgb(prev_p, self.isp)
            rgb_curr = _packed_to_rgb(curr_p, self.isp)
            return rgb_prev, rgb_curr, hp, wp

        if c == 1:
            prev = seq[:, :-1].reshape(n * (f - 1), 1, h, w)
            curr = seq[:, 1:].reshape(n * (f - 1), 1, h, w)
            assert self.isp is not None
            rgb_prev = self.isp(prev)
            rgb_curr = self.isp(curr)
            return rgb_prev, rgb_curr, h, w

        raise ValueError(
            f"SPyNetFlowEstimator: in_ch={c}, expected 3 (RGB), 4 (packed RAW), or 1 (Bayer)."
        )

    def _rgb_flow_to_grid(
        self,
        flow_rgb: torch.Tensor,
        hp: int,
        wp: int,
        packed_grid: bool,
    ) -> torch.Tensor:
        if not packed_grid:
            return flow_rgb
        return _rgb_flow_to_packed_resolution(
            flow_rgb,
            hp,
            wp,
            align_corners=self.flow_down_align_corners,
        )

    def _clamp_flow(self, flow: torch.Tensor) -> torch.Tensor:
        if self.max_flow is None:
            return flow
        mag = torch.sqrt(flow[:, 0:1] ** 2 + flow[:, 1:2] ** 2 + 1e-8)
        scale = torch.clamp(self.max_flow / mag, max=1.0)
        return flow * scale

    def forward(self, pre_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pre_seq: [N, F, C, H, W]
        Returns:
            flow_seq: [N, F-1, 2, H, W] aligned with ``pre_seq`` spatial size.
        """
        n, f, c, h, w = pre_seq.shape
        if f <= 1:
            return pre_seq.new_zeros(n, 0, 2, h, w)

        packed_grid = c == 4

        rgb_prev, rgb_curr, hp, wp = self._seq_to_rgb_pairs(pre_seq)
        grad_ctx = nullcontext() if not self.freeze_spynet else torch.no_grad()
        with grad_ctx:
            flow_flat = self.spynet(rgb_prev, rgb_curr)
            flow_flat = self._rgb_flow_to_grid(flow_flat, hp, wp, packed_grid=packed_grid)
            flow_flat = self._clamp_flow(flow_flat)

        return flow_flat.view(n, f - 1, 2, h, w)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_spynet:
            self.spynet.eval()
        return self

    def load_spynet_weights(self, ckpt_path: str, strict: bool = True) -> tuple:
        return load_spynet_checkpoint(self.spynet, ckpt_path, strict=strict)
