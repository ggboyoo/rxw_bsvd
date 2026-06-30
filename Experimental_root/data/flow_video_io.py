"""Low-CPU video frame reads for flow-cached training (aligned with flow_gt mmap)."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

_DECORD_AVAILABLE = False
try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
    _DECORD_AVAILABLE = True
except ImportError:
    VideoReader = None  # type: ignore


def limit_video_decode_threads(opencv_threads: int = 1) -> None:
    """Avoid FFmpeg/OpenCV spawning dozens of cores per decode."""
    cv2.setNumThreads(max(0, int(opencv_threads)))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "threads;1|thread_type;slice",
    )


class FlowVideoReader:
    """
    Read RGB crops for a frame list.

    - decord: batch ``get_batch`` (preferred)
    - cv2: one seek to first frame, then sequential read when indices are contiguous
    """

    def __init__(self, backend: str = "auto", opencv_threads: int = 1) -> None:
        limit_video_decode_threads(opencv_threads)
        if backend == "auto":
            backend = "decord" if _DECORD_AVAILABLE else "cv2"
        if backend == "decord" and not _DECORD_AVAILABLE:
            raise ImportError("decord not installed; use video_backend: cv2 or pip install decord")
        self.backend = backend
        self._decord: Dict[str, VideoReader] = {}
        self._caps: Dict[str, cv2.VideoCapture] = {}
        self._cap_last_idx: Dict[str, int] = {}

    def read_rgb_crop(
        self,
        video_path: str,
        frame_indices: List[int],
        y0: int,
        x0: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        if self.backend == "decord":
            return self._read_decord(video_path, frame_indices, y0, x0, patch_h, patch_w)
        return self._read_cv2(video_path, frame_indices, y0, x0, patch_h, patch_w)

    def _read_decord(
        self,
        video_path: str,
        frame_indices: List[int],
        y0: int,
        x0: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        vr = self._decord.get(video_path)
        if vr is None:
            vr = VideoReader(video_path, num_threads=1)
            self._decord[video_path] = vr
        idx = list(frame_indices)
        frames = vr.get_batch(idx).asnumpy()
        out = []
        for rgb in frames:
            crop = rgb[y0 : y0 + patch_h, x0 : x0 + patch_w]
            out.append(torch.from_numpy(crop.transpose(2, 0, 1)).float().mul_(1.0 / 255.0))
        return torch.stack(out, dim=0)

    def _read_cv2(
        self,
        video_path: str,
        frame_indices: List[int],
        y0: int,
        x0: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        cap = self._caps.get(video_path)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {video_path}")
            self._caps[video_path] = cap
            self._cap_last_idx[video_path] = -1

        last = self._cap_last_idx.get(video_path, -1)
        frames = []
        for fi in frame_indices:
            fi = int(fi)
            if last != fi - 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to read frame {fi} from {video_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop = rgb[y0 : y0 + patch_h, x0 : x0 + patch_w]
            frames.append(torch.from_numpy(crop.transpose(2, 0, 1)).float().mul_(1.0 / 255.0))
            last = fi
        self._cap_last_idx[video_path] = last
        return torch.stack(frames, dim=0)
