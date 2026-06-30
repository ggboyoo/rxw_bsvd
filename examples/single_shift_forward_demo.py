#!/usr/bin/env python3
"""
Minimal forward + loss demo for TSN_SingleShift.

  python examples/single_shift_forward_demo.py
"""

import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "BasicSR"))

import Experimental_root.archs  # noqa: F401 — register archs
from Experimental_root.archs.tsm_single_shift_arch import TSN_SingleShift
from Experimental_root.archs.temporal_shift_ops.multi_delay_causal_shift import crop_warmup_frames
from basicsr.utils.registry import ARCH_REGISTRY


def main():
    B, T, C, H, W = 2, 14, 4, 64, 64
    temporal_delays = [0, 1, 2, 3]
    warmup_frames = max(temporal_delays)
    supervised = T - warmup_frames

    net = TSN_SingleShift(
        num_segments=T,
        base_model="WNet_multistage_raw",
        use_single_temporal_bank=True,
        temporal_delays=temporal_delays,
        disable_internal_tsm=True,
        net2d_opt=dict(
            chns=[32, 64, 128],
            mid_ch=32,
            norm="none",
            interm_ch=32,
            act="relu6",
            in_ch=4,
            out_ch=4,
            stage_num=2,
        ),
    )
    assert "TSN_SingleShift" in ARCH_REGISTRY._obj_map

    x = torch.randn(B, T, C, H, W)
    pred = net(x)
    print("input:", tuple(x.shape))
    print("temporal_delays:", temporal_delays, "max_delay:", max(temporal_delays))
    print("warmup_frames:", warmup_frames, "supervised_frames:", supervised)
    print("pred:", tuple(pred.shape))

    target = torch.randn_like(pred)
    pred_l, target_l = crop_warmup_frames(pred, target, warmup_frames)
    loss = nn.MSELoss()(pred_l, target_l)
    loss.backward()
    print("loss shape:", tuple(pred_l.shape), "loss:", float(loss))


if __name__ == "__main__":
    main()
