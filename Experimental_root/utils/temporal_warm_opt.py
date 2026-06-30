"""Resolve temporal warm-up frame counts from K + core (single source in YAML)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple


def temporal_warm_mode_from_opt(opt: Dict[str, Any]) -> str:
    """``past_only`` (causal / toFutureOnly) or ``symmetric`` (bidirectional TSM)."""
    for src in (opt, opt.get("train"), opt.get("val")):
        if isinstance(src, dict) and src.get("temporal_warm_mode"):
            return str(src["temporal_warm_mode"])
    shift = (opt.get("network_g") or {}).get("shift_type", "TSM")
    return "past_only" if "toFutureOnly" in shift else "symmetric"


def temporal_warm_head_tail(warm_k: int, mode: str) -> Tuple[int, int]:
    """
    Split total warm padding K into head/tail for loss cropping.

    - ``past_only``: all K frames are past prefix → drop first K, tail 0.
    - ``symmetric``: K = head + tail (each side K//2) → drop first head & last tail.
      E.g. K=4 → head=2, tail=2; clip [2 warm][11 core][2 warm], loss on middle 11.
    """
    warm_k = int(warm_k)
    if warm_k <= 0:
        return 0, 0
    if mode == "symmetric":
        head = warm_k // 2
        return head, warm_k - head
    return warm_k, 0


def _warm_k_from_opt(opt: Dict[str, Any]) -> int | None:
    train_opt = opt.get("train") or {}
    val_opt = opt.get("val") or {}
    for src in (opt, train_opt, val_opt):
        if src.get("temporal_warm_k") is not None:
            return int(src["temporal_warm_k"])
        if src.get("temporal_warmup_frames") is not None:
            return int(src["temporal_warmup_frames"])
    return None


def _core_frames_from_opt(opt: Dict[str, Any]) -> int | None:
    train_opt = opt.get("train") or {}
    for src in (opt, train_opt):
        if src.get("core_temporal_frames") is not None:
            return int(src["core_temporal_frames"])
    return None


def _apply_temporal_warm_runtime(opt: Dict[str, Any], warm_k: int) -> None:
    """Switch model / val dataset when temporal warm is enabled."""
    if opt.get("model_type", "DenoisingModel") == "DenoisingModel":
        opt["model_type"] = "DenoisingModelTemporalWarm"

    val_ds = (opt.get("datasets") or {}).get("val")
    if val_ds is not None:
        if val_ds.get("type") == "ValFolderRawDataset":
            val_ds["type"] = "ValFolderRawDatasetTemporalWarm"
        val_ds.setdefault("temporal_warm_k", warm_k)

    opt.setdefault("temporal_warm_k", warm_k)
    val_opt = opt.setdefault("val", {})
    val_opt.setdefault("temporal_warm_k", warm_k)


def resolve_temporal_warm_opt(opt: Dict[str, Any]) -> Dict[str, Any]:
    """
    Set ``total_temporal_frames`` = temporal_warm_k + core_temporal_frames and
    propagate to train ``temp_patch_size``, ``network_g.num_segments``, ``val.temp_psz``.

    Only runs when both K and core are present and K > 0. If ``total_temporal_frames``
    is set but disagrees with K + core, K + core wins (with a warning).

    When enabled, ``model_type`` defaults to ``DenoisingModelTemporalWarm`` and val
    dataset type to ``ValFolderRawDatasetTemporalWarm`` unless already overridden.
    """
    warm_k = _warm_k_from_opt(opt)
    core_f = _core_frames_from_opt(opt)
    if warm_k is None or core_f is None or warm_k <= 0:
        return opt

    f_total = warm_k + core_f
    mode = temporal_warm_mode_from_opt(opt)
    head, tail = temporal_warm_head_tail(warm_k, mode)
    opt["temporal_warm_mode"] = mode
    _apply_temporal_warm_runtime(opt, warm_k)
    explicit = opt.get("total_temporal_frames")
    if explicit is not None and int(explicit) != f_total:
        warnings.warn(
            f"total_temporal_frames={explicit} ignored; using K+core={warm_k}+{core_f}={f_total}",
            stacklevel=2,
        )
    opt["total_temporal_frames"] = f_total

    train_ds = (opt.get("datasets") or {}).get("train")
    if train_ds is not None:
        train_ds["temp_patch_size"] = f_total

    net_g = opt.get("network_g")
    if net_g is not None:
        net_g["num_segments"] = f_total

    val_opt = opt.get("val")
    if val_opt is not None:
        val_opt["temp_psz"] = f_total

    train_opt = opt.setdefault("train", {})
    train_opt.setdefault("temporal_warm_k", warm_k)
    train_opt.setdefault("core_temporal_frames", core_f)
    train_opt.setdefault("temporal_warm_mode", mode)
    train_opt.setdefault("temporal_warm_head", head)
    train_opt.setdefault("temporal_warm_tail", tail)
    val_opt = opt.get("val")
    if val_opt is not None:
        val_opt.setdefault("temporal_warm_mode", mode)
        val_opt.setdefault("temporal_warm_head", head)
        val_opt.setdefault("temporal_warm_tail", tail)

    return opt
