"""Standalone SPyNet (no mmcv/mmedit). Weights: ``flow_model/spynet.pth``."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Warp ``x`` with ``flow`` [B, H, W, 2] (pixel displacements). Matches BasicSR ``flow_warp``."""
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, h, device=x.device, dtype=x.dtype),
        torch.arange(0, w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    grid = torch.stack((grid_x, grid_y), dim=2).float()
    vgrid = grid + flow
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
    return F.grid_sample(
        x,
        vgrid_scaled,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )


class SPyNetBasicModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.basic_module = nn.Sequential(
            nn.Conv2d(8, 32, 7, 1, 3),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 7, 1, 3),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 7, 1, 3),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 7, 1, 3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 7, 1, 3),
        )

    def forward(self, tensor_input: torch.Tensor) -> torch.Tensor:
        return self.basic_module(tensor_input)


class SPyNet(nn.Module):
    """SPyNet: ref -> supp optical flow at input resolution."""

    def __init__(self, pretrained: Optional[str] = None) -> None:
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if isinstance(pretrained, str):
            load_spynet_checkpoint(self, pretrained, strict=False)

    def _compute_flow(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        ref_list = [(ref - self.mean) / self.std]
        supp_list = [(supp - self.mean) / self.std]

        for _ in range(5):
            ref_list.insert(
                0,
                F.avg_pool2d(ref_list[0], kernel_size=2, stride=2, count_include_pad=False),
            )
            supp_list.insert(
                0,
                F.avg_pool2d(supp_list[0], kernel_size=2, stride=2, count_include_pad=False),
            )

        flow = ref_list[0].new_zeros(
            ref_list[0].size(0),
            2,
            int(math.floor(ref_list[0].size(2) / 2.0)),
            int(math.floor(ref_list[0].size(3) / 2.0)),
        )

        for level in range(len(ref_list)):
            upsampled_flow = F.interpolate(
                flow, scale_factor=2, mode="bilinear", align_corners=True
            ) * 2.0
            if upsampled_flow.size(2) != ref_list[level].size(2):
                upsampled_flow = F.pad(upsampled_flow, pad=[0, 0, 0, 1], mode="replicate")
            if upsampled_flow.size(3) != ref_list[level].size(3):
                upsampled_flow = F.pad(upsampled_flow, pad=[0, 1, 0, 0], mode="replicate")

            flow = self.basic_module[level](
                torch.cat(
                    [
                        ref_list[level],
                        _flow_warp(
                            supp_list[level],
                            upsampled_flow.permute(0, 2, 3, 1),
                            padding_mode="border",
                        ),
                        upsampled_flow,
                    ],
                    dim=1,
                )
            ) + upsampled_flow
        return flow

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        assert ref.size() == supp.size()
        h, w = ref.size(2), ref.size(3)
        h_floor = int(math.floor(math.ceil(h / 32.0) * 32.0))
        w_floor = int(math.floor(math.ceil(w / 32.0) * 32.0))
        ref_up = F.interpolate(ref, size=(h_floor, w_floor), mode="bilinear", align_corners=False)
        supp_up = F.interpolate(supp, size=(h_floor, w_floor), mode="bilinear", align_corners=False)

        flow = F.interpolate(
            self._compute_flow(ref_up, supp_up),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        flow[:, 0] *= float(w) / float(w_floor)
        flow[:, 1] *= float(h) / float(h_floor)
        return flow


def remap_spynet_state_dict(state_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    Map mmcv/mmedit SPyNet keys to this module.

    Checkpoint uses ``basic_module.L.basic_module.C.conv.*`` (C = ConvModule index 0..4).
    Our ``nn.Sequential`` uses conv at even indices 0,2,4,6,8 (ReLU at odd indices).
    """
    import re

    conv_pat = re.compile(
        r"^(basic_module\.\d+\.basic_module\.)(\d+)(\.conv\.(weight|bias))$"
    )
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = k[7:] if k.startswith("module.") else k
        if key.startswith("spynet."):
            key = key[len("spynet.") :]
        m = conv_pat.match(key)
        if m:
            prefix, conv_idx, param = m.group(1), int(m.group(2)), m.group(4)
            key = f"{prefix}{conv_idx * 2}.{param}"
        elif ".conv." in key:
            key = key.replace(".conv.", ".")
        out[key] = v
    return out


def load_spynet_checkpoint(
    spynet: SPyNet,
    ckpt_path: str,
    strict: bool = False,
) -> tuple:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"SPyNet checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "params" in ckpt and isinstance(ckpt["params"], dict):
            sd = ckpt["params"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
        else:
            sd = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    else:
        raise TypeError(f"Expected dict checkpoint, got {type(ckpt)}")
    return spynet.load_state_dict(remap_spynet_state_dict(sd), strict=strict)


def default_spynet_pretrained() -> str:
    return os.path.join(os.path.dirname(__file__), "spynet.pth")
