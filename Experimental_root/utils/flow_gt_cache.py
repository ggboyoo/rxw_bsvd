"""Paths and I/O for offline SEA-RAFT flow GT cache."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


FLOW_NPY = "flow_gt.npy"
RAW_PACKED_NPY = "raw_packed_fp16.npy"
META_JSON = "meta.json"


def cache_key_from_relpath(rel_path: str) -> str:
    key = rel_path.replace("\\", "/").strip("/")
    for ch in ("/", ":", " "):
        key = key.replace(ch, "_")
    return key


def train_cache_dir(cache_root: str, rel_mp4: str) -> str:
    return os.path.join(cache_root, "train", cache_key_from_relpath(rel_mp4))


def val_cache_dir(cache_root: str, folder_name: str) -> str:
    return os.path.join(cache_root, "val", cache_key_from_relpath(folder_name))


def is_flow_cache_complete(cache_dir: str) -> bool:
    return os.path.isfile(os.path.join(cache_dir, FLOW_NPY)) and os.path.isfile(
        os.path.join(cache_dir, META_JSON)
    )


def is_raw_cache_complete(cache_dir: str) -> bool:
    return is_flow_cache_complete(cache_dir) and os.path.isfile(
        os.path.join(cache_dir, RAW_PACKED_NPY)
    )


def is_train_cache_complete(cache_dir: str, require_raw: bool = True) -> bool:
    if require_raw:
        return is_raw_cache_complete(cache_dir)
    return is_flow_cache_complete(cache_dir)


def load_meta(cache_dir: str) -> Dict[str, Any]:
    with open(os.path.join(cache_dir, META_JSON), "r", encoding="utf-8") as f:
        return json.load(f)


def save_flow_cache(
    cache_dir: str,
    flow: np.ndarray,
    meta: Dict[str, Any],
    raw_packed: Optional[np.ndarray] = None,
) -> None:
    """
    flow: [T-1, 2, Hp, Wp] float32/float16 numpy
    raw_packed: optional [T, 4, Hp, Wp] per-frame packed pseudo-RAW for fast train I/O
    """
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, FLOW_NPY), flow.astype(np.float16))
    if raw_packed is not None:
        np.save(os.path.join(cache_dir, RAW_PACKED_NPY), raw_packed.astype(np.float16))
        meta = dict(meta)
        meta["num_frames"] = int(raw_packed.shape[0])
        meta["has_raw_packed"] = True
    with open(os.path.join(cache_dir, META_JSON), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


class FlowGtMmapCache:
    """Keep per-video flow_gt.npy as mmap; crop patches without loading the full file."""

    def __init__(self) -> None:
        self._mmap: Dict[str, np.ndarray] = {}

    def open(self, cache_dir: str) -> np.ndarray:
        cache_dir = os.path.abspath(cache_dir)
        if cache_dir not in self._mmap:
            path = os.path.join(cache_dir, FLOW_NPY)
            self._mmap[cache_dir] = np.load(path, mmap_mode="r")
        return self._mmap[cache_dir]

    def clear(self) -> None:
        self._mmap.clear()


# Process-wide reuse (one loader instance per worker)
_FLOW_MMAP_CACHE = FlowGtMmapCache()


class RawPackedMmapCache:
    """Per-video mmap for offline packed pseudo-RAW frames."""

    def __init__(self) -> None:
        self._mmap: Dict[str, np.ndarray] = {}

    def open(self, cache_dir: str) -> np.ndarray:
        cache_dir = os.path.abspath(cache_dir)
        if cache_dir not in self._mmap:
            path = os.path.join(cache_dir, RAW_PACKED_NPY)
            self._mmap[cache_dir] = np.load(path, mmap_mode="r")
        return self._mmap[cache_dir]


_RAW_MMAP_CACHE = RawPackedMmapCache()


def get_flow_mmap_cache() -> FlowGtMmapCache:
    return _FLOW_MMAP_CACHE


def get_raw_mmap_cache() -> RawPackedMmapCache:
    return _RAW_MMAP_CACHE


def load_flow_tensor(
    cache_dir: str,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    use_mmap: bool = True,
) -> torch.Tensor:
    """Load full sequence; prefer ``load_flow_crop`` in training for speed."""
    if use_mmap:
        arr = get_flow_mmap_cache().open(cache_dir)
        t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    else:
        arr = np.load(os.path.join(cache_dir, FLOW_NPY))
        t = torch.from_numpy(arr.astype(np.float32))
    if device is not None:
        t = t.to(device=device, dtype=dtype)
    elif dtype != torch.float32:
        t = t.to(dtype=dtype)
    return t


def load_flow_crop(
    cache_dir: str,
    t_start: int,
    num_pairs: int,
    y0: int,
    x0: int,
    hp: int,
    wp: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Read only the needed spatio-temporal crop via mmap (fast, low RAM).

    Returns [num_pairs, 2, hp, wp].
    """
    mmap_arr = get_flow_mmap_cache().open(cache_dir)
    patch = mmap_arr[t_start : t_start + num_pairs, :, y0 : y0 + hp, x0 : x0 + wp]
    return torch.from_numpy(np.asarray(patch, dtype=np.float32)).to(dtype=dtype)


def load_raw_crop(
    cache_dir: str,
    t_start: int,
    num_frames: int,
    y0: int,
    x0: int,
    hp: int,
    wp: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Packed pseudo-RAW crop via mmap.

    ``y0,x0`` are full-resolution RGB coords; packed grid uses half resolution.

    Returns [num_frames, 4, hp, wp].
    """
    yp, xp = y0 // 2, x0 // 2
    mmap_arr = get_raw_mmap_cache().open(cache_dir)
    patch = mmap_arr[t_start : t_start + num_frames, :, yp : yp + hp, xp : xp + wp]
    return torch.from_numpy(np.asarray(patch, dtype=np.float32)).to(dtype=dtype)


def crop_flow_sequence(
    flow_full,
    t_start: int,
    num_pairs: int,
    y0: int,
    x0: int,
    hp: int,
    wp: int,
) -> torch.Tensor:
    """
    flow_full: torch.Tensor or mmap ndarray [T-1, 2, Hp_full, Wp_full]
    returns [num_pairs, 2, hp, wp]
    """
    if isinstance(flow_full, torch.Tensor):
        sl = flow_full[t_start : t_start + num_pairs, :, y0 : y0 + hp, x0 : x0 + wp]
        return sl.contiguous()
    patch = flow_full[t_start : t_start + num_pairs, :, y0 : y0 + hp, x0 : x0 + wp]
    return torch.from_numpy(np.asarray(patch, dtype=np.float32))


def list_train_cache_entries(
    cache_root: str,
    require_raw: bool = False,
) -> List[Dict[str, Any]]:
    root = os.path.join(cache_root, "train")
    if not os.path.isdir(root):
        return []
    entries = []
    for name in sorted(os.listdir(root)):
        cdir = os.path.join(root, name)
        ok = is_raw_cache_complete(cdir) if require_raw else is_flow_cache_complete(cdir)
        if ok:
            meta = load_meta(cdir)
            meta["cache_dir"] = cdir
            entries.append(meta)
    return entries
