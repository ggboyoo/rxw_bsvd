"""Train/val: mmap flow_gt + mmap raw_packed (no mp4 decode during training)."""

from __future__ import annotations

import os
from typing import Any, Dict

import torch
from torch.utils.data.dataset import Dataset

from basicsr.utils.registry import DATASET_REGISTRY

from Experimental_root.data.utils_common import normalize_augment
from Experimental_root.utils.flow_gt_cache import (
    get_flow_mmap_cache,
    is_flow_cache_complete,
    is_raw_cache_complete,
    list_train_cache_entries,
    load_flow_crop,
    load_flow_tensor,
    load_meta,
    load_raw_crop,
    val_cache_dir,
)


@DATASET_REGISTRY.register()
class train_flow_cached_loader:
    """
    Training uses **only mmap** on ``flow_gt.npy`` + ``raw_packed_fp16.npy``.

    Mp4 is NOT read here (that caused ~1000%+ CPU). Run precompute or backfill first.
    """

    def __init__(self, opt: Dict[str, Any]) -> None:
        import random

        torch.set_num_threads(1)
        self.opt = opt
        cache_root = opt.get("flow_gt_cache_root") or opt.get("train", {}).get("flow_gt_cache_root")
        if not cache_root:
            raise ValueError("train_flow_cached_loader requires flow_gt_cache_root.")
        if not os.path.isabs(cache_root):
            repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
            cache_root = os.path.join(repo, cache_root)

        self.cache_root = cache_root
        self.batch_size = int(opt["batch_size_per_gpu"])
        self.sequence_length = int(opt["temp_patch_size"])
        self.patch_h = int(opt["patch_size"][0])
        self.patch_w = int(opt["patch_size"][1])
        self.epoch_size = int(opt.get("max_number_patches", 300000))
        self.use_flip_rot = bool(opt.get("use_flip", False) or opt.get("use_rot", False))
        self._flow_use_mmap = bool(opt.get("flow_gt_use_mmap", True))
        self._use_raw_cache = bool(opt.get("flow_train_use_raw_cache", True))

        all_entries = list_train_cache_entries(cache_root, require_raw=False)
        self.entries = list_train_cache_entries(cache_root, require_raw=True)
        if self._use_raw_cache and len(self.entries) == 0:
            raise FileNotFoundError(
                f"No raw_packed cache under {os.path.join(cache_root, 'train')}. "
                f"Run: python run_backfill_flow_raw.py   (or precompute with --force)"
            )
        if self._use_raw_cache and len(self.entries) < len(all_entries):
            missing = len(all_entries) - len(self.entries)
            print(
                f"WARN: {missing} videos have flow_gt but no raw_packed; "
                f"run run_backfill_flow_raw.py to include them."
            )

        self._iter_count = 0
        self._random = random
        print(
            f"train_flow_cached_loader: {len(self.entries)} videos | "
            f"train_io=mmap_only(raw+flow) flow_mmap={self._flow_use_mmap} "
            f"(no mp4 decode)"
        )

    def __len__(self) -> int:
        return self.epoch_size

    def __iter__(self):
        self._iter_count = 0
        return self

    def __next__(self) -> Dict[str, torch.Tensor]:
        if self._iter_count >= self.epoch_size:
            raise StopIteration
        return self._build_batch()

    def _build_batch(self) -> Dict[str, torch.Tensor]:
        remaining = self.epoch_size - self._iter_count
        b = min(self.batch_size, remaining)

        gt_list = []
        flow_list = []
        r_gains = []
        b_gains = []

        ph, pw = self.patch_h, self.patch_w
        hp, wp = ph // 2, pw // 2
        f = self.sequence_length

        for _ in range(b):
            entry = self._random.choice(self.entries)
            meta = entry if "source" in entry else load_meta(entry["cache_dir"])
            cache_dir = entry["cache_dir"]

            num_pairs = int(meta.get("num_pairs", 0))
            if num_pairs <= 0:
                num_pairs = int(get_flow_mmap_cache().open(cache_dir).shape[0])
            if num_pairs < f - 1:
                raise ValueError(f"Video too short for F={f}: {meta.get('source', cache_dir)}")

            h_full, w_full = int(meta["h"]), int(meta["w"])
            max_t0 = num_pairs - (f - 1)
            t0 = self._random.randint(0, max_t0 - 1) if max_t0 > 1 else 0
            y0 = self._random.randint(0, max(0, h_full - ph))
            x0 = self._random.randint(0, max(0, w_full - pw))
            yp, xp = y0 // 2, x0 // 2

            if not is_raw_cache_complete(cache_dir):
                raise FileNotFoundError(
                    f"Missing raw_packed_fp16.npy in {cache_dir}. "
                    f"Run: python run_backfill_flow_raw.py"
                )

            gt_patch = load_raw_crop(cache_dir, t0, f, y0, x0, hp, wp)
            if self._flow_use_mmap:
                flow_patch = load_flow_crop(cache_dir, t0, f - 1, yp, xp, hp, wp)
            else:
                flow_patch = load_flow_crop(cache_dir, t0, f - 1, yp, xp, hp, wp)

            gt_list.append(gt_patch)
            flow_list.append(flow_patch)
            r_gains.append(float(meta.get("inv_isp_r_gain", 2.0)))
            b_gains.append(float(meta.get("inv_isp_b_gain", 1.5)))

        gt_batch = torch.stack(gt_list, dim=0)
        flow_batch = torch.stack(flow_list, dim=0)

        if self.use_flip_rot:
            data = gt_batch.unsqueeze(0) * 255.0
            data, _ = normalize_augment(data)
            gt_batch = data.squeeze(0)

        self._iter_count += b
        return {
            "gt": gt_batch,
            "lq": gt_batch.clone(),
            "flow_gt": flow_batch,
            "inv_isp_r_gain": torch.tensor(r_gains, dtype=gt_batch.dtype),
            "inv_isp_b_gain": torch.tensor(b_gains, dtype=gt_batch.dtype),
        }


@DATASET_REGISTRY.register()
class ValFolderRawFlowCachedDataset(Dataset):
    """ValFolderRawDataset + precomputed ``flow_gt`` (mmap)."""

    def __init__(self, opt):
        from Experimental_root.data.video_dali_dataset import ValFolderRawDataset

        self.base = ValFolderRawDataset(opt)
        self.opt = opt
        cache_root = opt.get("flow_gt_cache_root")
        if not cache_root:
            raise ValueError("ValFolderRawFlowCachedDataset requires flow_gt_cache_root.")
        if not os.path.isabs(cache_root):
            repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
            cache_root = os.path.join(repo, cache_root)
        self.cache_root = cache_root

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        out = self.base[index]
        folder = out["folder"]
        cdir = val_cache_dir(self.cache_root, folder)
        if is_flow_cache_complete(cdir):
            flow = load_flow_tensor(cdir, use_mmap=True)
            out["flow_gt"] = flow.unsqueeze(0)
        return out
