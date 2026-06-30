"""Loss cropping for temporal warm-up / single-shift padding."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from Experimental_root.archs.temporal_shift_ops.multi_delay_causal_shift import (
    crop_warmup_frames,
)

__all__ = ["crop_warmup_frames", "effective_warmup_frames", "log_warmup_settings"]


def effective_warmup_frames(opt) -> int:
    """Train warm-up: ``warmup_frames`` > ``temporal_warm_k`` > 0."""
    train_opt = opt.get("train") or {}
    if train_opt.get("warmup_frames") is not None:
        return int(train_opt["warmup_frames"])
    if train_opt.get("temporal_warm_k") is not None:
        return int(train_opt["temporal_warm_k"])
    if train_opt.get("temporal_warmup_frames") is not None:
        return int(train_opt["temporal_warmup_frames"])
    net = opt.get("network_g") or {}
    if net.get("warmup_frames") is not None:
        return int(net["warmup_frames"])
    delays = net.get("temporal_delays")
    if delays:
        return max(int(d) for d in delays)
    return 0


def log_warmup_settings(logger, opt, num_frames: Optional[int] = None) -> None:
    net = opt.get("network_g") or {}
    delays = net.get("temporal_delays", [])
    max_delay = max(int(d) for d in delays) if delays else 0
    warmup = effective_warmup_frames(opt)
    supervised = None
    if num_frames is not None:
        supervised = int(num_frames) - warmup
    logger.info(
        "Temporal warm-up: temporal_delays={}, max_delay={}, warmup_frames={}, "
        "supervised_frames={}".format(delays, max_delay, warmup, supervised)
    )
