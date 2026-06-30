"""Frozen SEA-RAFT teacher: RGB optical flow -> downsampled packed-RAW grid flow."""

from __future__ import annotations

import json
import os
import sys
from argparse import Namespace
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from Experimental_root.data.isp import ISPTensor
from Experimental_root.utils.packed_raw_isp import (
    rgb_flow_to_packed_resolution,
    sequence_packed_to_rgb_pairs,
)

_SEA_RAFT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "sea_raft_teacher")
)
_SEA_RAFT_CORE = os.path.join(_SEA_RAFT_ROOT, "core")


def _load_sea_raft_args(cfg_path: str, overrides: Optional[Dict[str, Any]] = None) -> Namespace:
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if overrides:
        data.update(overrides)
    return Namespace(**data)


def _patch_hf_hub_mixin_for_raft_import() -> None:
    """
    SEA-RAFT ``raft.RAFT`` declares ``class RAFT(..., PyTorchModelHubMixin, repo_url=...)``.
    Older ``huggingface_hub`` raises ``TypeError: __init_subclass__() takes no keyword arguments``.
    Replace the mixin with a no-op base that accepts those kwargs before ``raft`` is imported.
    """
    try:
        import huggingface_hub
    except ImportError:
        return

    class _CompatPyTorchModelHubMixin:
        @classmethod
        def __init_subclass__(cls, **kwargs):
            del kwargs

    huggingface_hub.PyTorchModelHubMixin = _CompatPyTorchModelHubMixin


def _import_raft():
    if _SEA_RAFT_CORE not in sys.path:
        sys.path.insert(0, _SEA_RAFT_CORE)
    _patch_hf_hub_mixin_for_raft_import()
    from raft import RAFT  # noqa: WPS433
    from utils.utils import load_ckpt  # noqa: WPS433

    return RAFT, load_ckpt


class SeaRaftFlowTeacher(nn.Module):
    """
    Pipeline:
        packed RAW [N,F,4,Hp,Wp] -> ISPTensor -> RGB [*,3,2Hp,2Wp]
        -> SEA-RAFT -> flow_rgb -> downsample -> flow_packed [N,F-1,2,Hp,Wp]
    """

    def __init__(
        self,
        cfg_path: str,
        weight_path: str,
        scale: int = 0,
        iters: Optional[int] = None,
        rgb_input_scale: float = 255.0,
        flow_down_align_corners: bool = True,
        isp_r_gain: float = 1.8,
        isp_b_gain: float = 1.5,
        isp_gamma: float = 2.2,
        isp_ccm: Optional[list] = None,
    ) -> None:
        super().__init__()
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"SEA-RAFT cfg not found: {cfg_path}")
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f"SEA-RAFT weights not found: {weight_path}")

        RAFT, load_ckpt = _import_raft()
        self.args = _load_sea_raft_args(cfg_path)
        if iters is not None:
            self.args.iters = int(iters)
        self.scale = int(scale if scale is not None else getattr(self.args, "scale", 0))
        self.rgb_input_scale = float(rgb_input_scale)
        self.flow_down_align_corners = bool(flow_down_align_corners)

        self.raft = RAFT(self.args)
        load_ckpt(self.raft, weight_path)
        self.raft.eval()
        for p in self.raft.parameters():
            p.requires_grad = False

        self.isp = ISPTensor(
            r_gain=isp_r_gain,
            b_gain=isp_b_gain,
            ccm=isp_ccm,
            gamma=isp_gamma,
        )

    def set_isp_gains(self, r_gain: float, b_gain: float) -> None:
        self.isp.r_gain = float(r_gain)
        self.isp.b_gain = float(b_gain)

    @torch.no_grad()
    def calc_flow_rgb(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """
        image1/2: [B,3,H,W] in [0,1] (ISP output). Internally scaled to ~[0,255] for RAFT.
        Returns flow [B,2,H,W] at the same resolution as inputs (after internal scale undo).
        """
        img1 = (image1 * self.rgb_input_scale).contiguous()
        img2 = (image2 * self.rgb_input_scale).contiguous()

        if self.scale != 0:
            sf = 2 ** self.scale
            img1 = F.interpolate(img1, scale_factor=sf, mode="bilinear", align_corners=False)
            img2 = F.interpolate(img2, scale_factor=sf, mode="bilinear", align_corners=False)

        output = self.raft(img1, img2, iters=self.args.iters, test_mode=True)
        flow = output["flow"][-1]

        if self.scale != 0:
            inv = 0.5 ** self.scale
            flow = F.interpolate(flow, scale_factor=inv, mode="bilinear", align_corners=False) * inv
        return flow

    @torch.no_grad()
    def packed_sequence_flow(
        self,
        packed_seq: torch.Tensor,
        r_gain: Optional[float] = None,
        b_gain: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Args:
            packed_seq: [N, F, 4, Hp, Wp] clean pseudo-RAW (GT).
        Returns:
            flow_seq: [N, F-1, 2, Hp, Wp] teacher flow on packed grid.
        """
        n, f, _, hp, wp = packed_seq.shape
        if f <= 1:
            return packed_seq.new_zeros(n, 0, 2, hp, wp)

        if r_gain is not None:
            self.set_isp_gains(r_gain, b_gain if b_gain is not None else self.isp.b_gain)

        dtype = packed_seq.dtype
        packed = packed_seq.float() if packed_seq.dtype != torch.float32 else packed_seq
        self.to(device=packed.device)

        rgb_prev, rgb_curr = sequence_packed_to_rgb_pairs(packed, self.isp)
        flow_rgb = self.calc_flow_rgb(rgb_prev, rgb_curr)
        flow_packed = rgb_flow_to_packed_resolution(
            flow_rgb,
            hp,
            wp,
            align_corners=self.flow_down_align_corners,
        )
        return flow_packed.to(dtype=dtype).view(n, f - 1, 2, hp, wp)


def build_sea_raft_flow_teacher(opt: Dict[str, Any]) -> SeaRaftFlowTeacher:
    """Build from ``train.flow_teacher_opt``."""
    isp_opt = opt.get("rgb_isp_opt", {}) or {}
    return SeaRaftFlowTeacher(
        cfg_path=opt["cfg_path"],
        weight_path=opt["weight_path"],
        scale=int(opt.get("scale", 0)),
        iters=opt.get("iters"),
        rgb_input_scale=float(opt.get("rgb_input_scale", 255.0)),
        flow_down_align_corners=bool(opt.get("flow_down_align_corners", True)),
        isp_r_gain=float(isp_opt.get("r_gain", 1.8)),
        isp_b_gain=float(isp_opt.get("b_gain", 1.5)),
        isp_gamma=float(isp_opt.get("gamma", 2.2)),
        isp_ccm=isp_opt.get("ccm"),
    )
