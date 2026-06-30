#!/usr/bin/env python3
"""Process Xiaomi-style RAW frame folders with BSVD and export RGB frames.

Default Gradio UI:
  python img_process.py

CLI batch mode:
  python img_process.py --cli --input /data/lys/rxw/xiaomi_data/xiaomi_IMX586_20260115
"""

import argparse
import copy
import glob
import json
import logging
import os
import re
import socket
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from dataclasses import dataclass
from os import path as osp
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

REPO_ROOT = osp.abspath(osp.dirname(__file__))
LOCAL_BASICS = osp.join(REPO_ROOT, "BasicSR")
if osp.isdir(LOCAL_BASICS) and LOCAL_BASICS not in sys.path:
    sys.path.insert(0, LOCAL_BASICS)

_LOCAL_NO_PROXY = "localhost,127.0.0.1,0.0.0.0"
for _proxy_key in ("NO_PROXY", "no_proxy"):
    _current_no_proxy = os.environ.get(_proxy_key, "")
    _parts = [p.strip() for p in _current_no_proxy.split(",") if p.strip()]
    for _host in _LOCAL_NO_PROXY.split(","):
        if _host not in _parts:
            _parts.append(_host)
    os.environ[_proxy_key] = ",".join(_parts)

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    cv2 = types.ModuleType("cv2")

    def _missing_cv2(*args, **kwargs):
        raise ImportError("OpenCV (cv2) is not installed.")

    cv2.GaussianBlur = _missing_cv2
    cv2.getGaussianKernel = _missing_cv2
    cv2.imwrite = _missing_cv2
    cv2.cvtColor = _missing_cv2
    cv2.COLOR_RGB2BGR = 0
    sys.modules["cv2"] = cv2

DEFAULT_INPUT = "/data/lys/rxw/xiaomi_data/xiaomi_IMX586_20260115"
DEFAULT_OPT = "options/test/bsvd_c64_raw.yml"
RAW_EXTS = {".raw", ".RAW", ".bin", ".BIN"}
INFO_EXTS = {".json", ".txt", ".yaml", ".yml", ".info", ".metadata"}
CANCEL_EVENT = threading.Event()
JOB_LOCK = threading.Lock()
JOB: Dict[str, Any] = {"process": None, "log_path": None, "output_dir": None, "input_dir": None}
SERVER_ERROR_LOG = osp.join(REPO_ROOT, "results", "img_process_server_error.log")
FALLBACK_ERROR_LOG = osp.join(REPO_ROOT, "results", "img_process_fallback_error.log")
RUNTIME_ERROR_LOG = osp.join(REPO_ROOT, "results", "img_process_runtime.log")


class UserCancelled(RuntimeError):
    pass


class _TeeStream:
    def __init__(self, stream, log_path: str):
        self.stream = stream
        self.log_path = log_path

    def write(self, text: str) -> int:
        if self.stream is not None:
            self.stream.write(text)
            self.stream.flush()
        _append_log_text(self.log_path, text)
        return len(text)

    def flush(self) -> None:
        if self.stream is not None:
            self.stream.flush()

    def isatty(self) -> bool:
        return bool(self.stream is not None and self.stream.isatty())


def _terminal_write(text: str, *, stderr: bool = False) -> None:
    current_stream = sys.stderr if stderr else sys.stdout
    original_stream = getattr(sys, "__stderr__" if stderr else "__stdout__", None)
    streams = (current_stream,) if isinstance(current_stream, _TeeStream) else (current_stream, original_stream)
    seen = set()
    for stream in streams:
        if stream is None or id(stream) in seen:
            continue
        seen.add(id(stream))
        try:
            stream.write(text)
            stream.flush()
        except Exception:
            pass


def _append_log_text(log_path: Optional[str], text: str) -> None:
    if not log_path:
        return
    os.makedirs(osp.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(text)
        f.flush()


def _tee_subprocess_output(proc: subprocess.Popen, log_path: str) -> None:
    if proc.stdout is None:
        return
    try:
        with open(log_path, "a", encoding="utf-8") as log_f:
            for line in proc.stdout:
                _terminal_write(line)
                log_f.write(line)
                log_f.flush()
        ret = proc.wait()
        if ret != 0:
            text = f"\n[ERROR] 后台任务异常退出，returncode={ret}\n"
            _terminal_write(text, stderr=True)
            _append_log_text(log_path, text)
    except Exception:
        text = f"\n[TEE_OUTPUT_ERROR]\n{traceback.format_exc()}\n"
        _terminal_write(text, stderr=True)
        _append_log_text(log_path, text)


def _log_server_exception(prefix: str) -> str:
    err = traceback.format_exc()
    text = f"\n[{prefix}]\n{err}\n"
    _terminal_write(text, stderr=True)
    os.makedirs(osp.dirname(SERVER_ERROR_LOG), exist_ok=True)
    with open(SERVER_ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(text)
    return text


def _log_startup_error(message: str, log_path: Optional[str] = None) -> str:
    text = f"[ERROR] {message}\n"
    _terminal_write(text, stderr=True)
    os.makedirs(osp.dirname(SERVER_ERROR_LOG), exist_ok=True)
    with open(SERVER_ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(text)
    _append_log_text(log_path, text)
    return text


def _log_exception_text(prefix: str, err_text: str, log_path: str = FALLBACK_ERROR_LOG) -> str:
    text = f"\n[{prefix}]\n{err_text}\n"
    _terminal_write(text, stderr=True)
    _append_log_text(log_path, text)
    if log_path != SERVER_ERROR_LOG:
        _append_log_text(SERVER_ERROR_LOG, text)
    return text


def _log_runtime_event(prefix: str, message: str) -> str:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{prefix}] {message}\n"
    _append_log_text(RUNTIME_ERROR_LOG, text)
    stream = getattr(sys, "__stderr__", None)
    if stream is not None:
        try:
            stream.write(text)
            stream.flush()
        except Exception:
            pass
    return text


def _install_global_exception_logging() -> None:
    def excepthook(exc_type, exc_value, exc_tb):
        err_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        _log_exception_text("UNCAUGHT_EXCEPTION", err_text)
        if sys.__excepthook__ is not None:
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = excepthook

    if hasattr(threading, "excepthook"):
        def thread_excepthook(args):
            err_text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            _log_exception_text(f"UNCAUGHT_THREAD_EXCEPTION:{args.thread.name}", err_text)

        threading.excepthook = thread_excepthook


def _install_runtime_logging() -> None:
    os.makedirs(osp.dirname(RUNTIME_ERROR_LOG), exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    existing_files = {
        getattr(handler, "baseFilename", None)
        for handler in root_logger.handlers
    }
    if RUNTIME_ERROR_LOG not in existing_files:
        file_handler = logging.FileHandler(RUNTIME_ERROR_LOG, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        root_logger.addHandler(file_handler)

    for logger_name in ("gradio", "uvicorn", "uvicorn.error", "fastapi", "starlette"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = True

    if not isinstance(sys.stdout, _TeeStream):
        sys.stdout = _TeeStream(sys.stdout, RUNTIME_ERROR_LOG)
    if not isinstance(sys.stderr, _TeeStream):
        sys.stderr = _TeeStream(sys.stderr, RUNTIME_ERROR_LOG)


@dataclass
class RawMeta:
    height: Optional[int] = None
    width: Optional[int] = None
    raw_dtype: str = "uint16"
    white_level: float = 1023.0
    black_level: float = 64.0
    r_gain: float = 1.0 / 0.6015625
    b_gain: float = 1.0 / 0.3818359
    ccm: Optional[List[List[float]]] = None
    gamma: float = 2.2


@dataclass
class RawFrameRef:
    path: str
    frame_index: int
    byte_offset: int
    frame_bytes: int
    dtype: str
    stem: str


class ISP(nn.Module):
    def __init__(self, r_gain: float = 1.8, b_gain: float = 1.5, ccm: Optional[List[List[float]]] = None, gamma: float = 2.2):
        super().__init__()
        self.r_gain = r_gain
        self.b_gain = b_gain
        self.ccm = torch.eye(3, dtype=torch.float32) if ccm is None else torch.tensor(ccm, dtype=torch.float32)
        self.gamma = gamma

    def white_balance(self, raw: torch.Tensor) -> torch.Tensor:
        out = raw.clone()
        out[..., 0::2, 0::2] *= self.r_gain
        out[..., 1::2, 1::2] *= self.b_gain
        return out.clamp(0.0, 1.0)

    def demosaic(self, raw: torch.Tensor) -> torch.Tensor:
        _, channels, _, _ = raw.shape
        if channels != 1:
            raise ValueError("ISP expects single-channel Bayer RAW.")
        device, dtype = raw.device, raw.dtype
        f0 = torch.tensor(
            [[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]],
            dtype=dtype,
            device=device,
        ) / 8.0
        f1 = torch.tensor(
            [[0, 0, 1, 0, 0], [0, -2, 0, -2, 0], [-2, 8, 10, 8, -2], [0, -2, 0, -2, 0], [0, 0, 1, 0, 0]],
            dtype=dtype,
            device=device,
        ) / 16.0
        f2 = f1.t()
        f3 = torch.tensor(
            [[0, 0, -3, 0, 0], [0, 4, 0, 4, 0], [-3, 0, 12, 0, -3], [0, 4, 0, 4, 0], [0, 0, -3, 0, 0]],
            dtype=dtype,
            device=device,
        ) / 16.0
        raw_p = F.pad(raw, (2, 2, 2, 2), mode="reflect")

        def conv(kernel: torch.Tensor) -> torch.Tensor:
            return F.conv2d(raw_p, kernel.view(1, 1, 5, 5))

        d0, d1, d2, d3 = conv(f0), conv(f1), conv(f2), conv(f3)
        mask_r = torch.zeros_like(raw)
        mask_b = torch.zeros_like(raw)
        mask_r[..., 0::2, 0::2] = 1.0
        mask_b[..., 1::2, 1::2] = 1.0
        mask_g = 1.0 - mask_r - mask_b
        r = raw * mask_r + d1 * torch.roll(mask_r, shifts=1, dims=-1) + d2 * torch.roll(mask_r, shifts=1, dims=-2) + d3 * mask_b
        g = raw * mask_g + d0 * mask_r + d0 * mask_b
        b = raw * mask_b + d1 * torch.roll(mask_b, shifts=1, dims=-1) + d2 * torch.roll(mask_b, shifts=1, dims=-2) + d3 * mask_r
        return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)

    def apply_ccm(self, rgb: torch.Tensor) -> torch.Tensor:
        dtype = rgb.dtype
        ccm = self.ccm.to(device=rgb.device, dtype=torch.float32)
        out = torch.einsum("ij,bjhw->bihw", ccm, rgb.to(torch.float32))
        return out.clamp(0.0, 1.0).to(dtype=dtype)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        x = self.white_balance(raw)
        x = self.demosaic(x)
        x = self.apply_ccm(x)
        return torch.pow(x + 1e-8, 1.0 / self.gamma).clamp(0.0, 1.0)


def _abspath_maybe(p: Optional[str], runtime_root: str) -> Optional[str]:
    if p is None:
        return None
    if isinstance(p, str) and p.strip() in ("", "~", "None", "none"):
        return None
    return p if osp.isabs(p) else osp.abspath(osp.join(runtime_root, p))


def _is_blank(v: Any) -> bool:
    return v is None or v is False or (isinstance(v, str) and v.strip() in ("", "~", "None", "none"))


def _ckpt_is_legacy_bsvd_pretrained(ckpt_path: str) -> bool:
    """Legacy BSVD checkpoints are loaded by BSVDRaw.__init__ mapping code."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("params") if isinstance(ckpt, dict) else None
    if not isinstance(state, dict) or not state:
        return False
    for key in state.keys():
        if not isinstance(key, str):
            continue
        key = key[7:] if key.startswith("module.") else key
        if "base_model.nets_list" in key:
            return True
    return False


def _sorted_by_number(file_paths: Iterable[str]) -> List[str]:
    def key_fn(p: str):
        parent = osp.basename(osp.dirname(p))
        name = osp.basename(p)
        digits = re.findall(r"\d+", f"{parent}_{name}")
        if not digits:
            return (1, parent, name)
        return (0, int("".join(digits)), parent, name)

    return sorted(file_paths, key=key_fn)


def _read_mosaic_raw(path: str, height: int, width: int, dtype: np.dtype) -> np.ndarray:
    arr = np.fromfile(path, dtype=dtype)
    expected = height * width
    if arr.size != expected:
        raise ValueError(
            f"Unexpected RAW size for {path}: got {arr.size}, expected {expected} "
            f"(height={height}, width={width})."
        )
    return arr.reshape(height, width).astype(np.float32)


def _unpack_raw10_mipi(buf: bytes, height: int, width: int) -> np.ndarray:
    expected = height * width * 5 // 4
    if len(buf) != expected:
        raise ValueError(f"RAW10 frame bytes mismatch: got {len(buf)}, expected {expected}.")
    packed = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 5)
    out = np.empty((packed.shape[0], 4), dtype=np.uint16)
    out[:, 0] = (packed[:, 0].astype(np.uint16) << 2) | (packed[:, 4].astype(np.uint16) & 0x03)
    out[:, 1] = (packed[:, 1].astype(np.uint16) << 2) | ((packed[:, 4].astype(np.uint16) >> 2) & 0x03)
    out[:, 2] = (packed[:, 2].astype(np.uint16) << 2) | ((packed[:, 4].astype(np.uint16) >> 4) & 0x03)
    out[:, 3] = (packed[:, 3].astype(np.uint16) << 2) | ((packed[:, 4].astype(np.uint16) >> 6) & 0x03)
    return out.reshape(height, width).astype(np.float32)


def _read_mosaic_raw_frame(ref: RawFrameRef, height: int, width: int) -> np.ndarray:
    with open(ref.path, "rb") as f:
        f.seek(ref.byte_offset)
        buf = f.read(ref.frame_bytes)
    if len(buf) != ref.frame_bytes:
        raise ValueError(
            f"Short RAW frame read: {ref.path}, frame={ref.frame_index}, "
            f"got={len(buf)}, expected={ref.frame_bytes}."
        )
    if ref.dtype == "raw10":
        return _unpack_raw10_mipi(buf, height, width)

    dtype = np.dtype(ref.dtype)
    arr = np.frombuffer(buf, dtype=dtype)
    expected = height * width
    if arr.size != expected:
        raise ValueError(
            f"Unexpected RAW frame size for {ref.path}: got {arr.size}, expected {expected} "
            f"(height={height}, width={width}, dtype={ref.dtype})."
        )
    return arr.reshape(height, width).astype(np.float32)


def _normalize_raw(raw: np.ndarray, black_level: float, white_level: float) -> np.ndarray:
    denom = float(white_level - black_level)
    if denom <= 0:
        raise ValueError(f"Invalid levels: white_level={white_level}, black_level={black_level}")
    raw = (raw.astype(np.float32) - float(black_level)) / denom
    return np.clip(raw, 0.0, 1.0)


def pack_rggb_to_4ch(raw_mosaic: torch.Tensor) -> torch.Tensor:
    if raw_mosaic.dim() == 3:
        raw_mosaic = raw_mosaic.unsqueeze(0)
    if raw_mosaic.dim() != 4:
        raise ValueError(f"Expected raw mosaic dim 3/4, got {raw_mosaic.dim()}.")
    frames, channels, height, width = raw_mosaic.shape
    if channels != 1:
        raise ValueError(f"Expected single-channel Bayer RAW, got C={channels}.")
    if height % 2 or width % 2:
        raise ValueError(f"H/W must be even for RGGB packing. Got {height}x{width}.")
    del frames
    return torch.stack(
        [
            raw_mosaic[:, 0, 0::2, 0::2],
            raw_mosaic[:, 0, 0::2, 1::2],
            raw_mosaic[:, 0, 1::2, 0::2],
            raw_mosaic[:, 0, 1::2, 1::2],
        ],
        dim=1,
    )


def _flatten_dict(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out[key] = v
            out.update(_flatten_dict(v, key))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_flatten_dict(v, f"{prefix}.{i}"))
    return out


def _numbers_from_text(text: str) -> List[float]:
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?", text)]


def _parse_text_info(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    parsed: Dict[str, Any] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if ":" in line:
            key, val = line.split(":", 1)
        elif "=" in line:
            key, val = line.split("=", 1)
        else:
            continue
        key = key.strip()
        val = val.strip()
        nums = _numbers_from_text(val)
        parsed[key] = nums if len(nums) != 1 else nums[0]

    # Extra forgiving patterns for logs such as "width 4000 height 3000".
    for key in ("width", "height", "white_level", "whiteLevel", "black_level", "blackLevel"):
        m = re.search(rf"\b{key}\b\s*[:= ]\s*(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if m:
            parsed[key] = float(m.group(1))
    return parsed


def _load_info_file(path: str) -> Dict[str, Any]:
    ext = osp.splitext(path)[1].lower()
    try:
        if ext == ".json":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return json.load(f)
        if ext in (".yaml", ".yml"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                data = yaml.safe_load(f)
                return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return _parse_text_info(path)


def _pick_number(flat: Dict[str, Any], names: Tuple[str, ...]) -> Optional[float]:
    for key, val in flat.items():
        lk = key.lower().replace("-", "_")
        if any(name in lk for name in names):
            nums = val if isinstance(val, list) else _numbers_from_text(str(val))
            if nums:
                return float(nums[0])
    return None


def _pick_number_exact(flat: Dict[str, Any], names: Tuple[str, ...]) -> Optional[float]:
    normalized_names = {name.lower().replace("-", "_") for name in names}
    for key, val in flat.items():
        leaf = key.lower().replace("-", "_").split(".")[-1]
        if leaf in normalized_names:
            nums = val if isinstance(val, list) else _numbers_from_text(str(val))
            if nums:
                return float(nums[0])
    return None


def _pick_numeric_list(flat: Dict[str, Any], names: Tuple[str, ...], min_len: int) -> Optional[List[float]]:
    for key, val in flat.items():
        lk = key.lower().replace("-", "_")
        if any(name in lk for name in names):
            if isinstance(val, list):
                nums = []
                for item in val:
                    if isinstance(item, (int, float)):
                        nums.append(float(item))
                    else:
                        nums.extend(_numbers_from_text(str(item)))
            else:
                nums = _numbers_from_text(str(val))
            if len(nums) >= min_len:
                return nums
    return None


def _pick_numeric_list_exact(flat: Dict[str, Any], names: Tuple[str, ...], min_len: int) -> Optional[List[float]]:
    normalized_names = {name.lower().replace("-", "_") for name in names}
    for key, val in flat.items():
        leaf = key.lower().replace("-", "_").split(".")[-1]
        if leaf in normalized_names:
            if isinstance(val, list):
                nums = []
                for item in val:
                    if isinstance(item, (int, float)):
                        nums.append(float(item))
                    else:
                        nums.extend(_numbers_from_text(str(item)))
            else:
                nums = _numbers_from_text(str(val))
            if len(nums) >= min_len:
                return nums
    return None


def _ccm_from_list(values: List[float]) -> List[List[float]]:
    values = values[:9]
    return [values[0:3], values[3:6], values[6:9]]


def write_rgb_png(path: str, rgb: np.ndarray) -> None:
    if _HAS_CV2:
        ok = cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise IOError(f"Failed to write image: {path}")
        return
    from PIL import Image

    Image.fromarray(rgb, mode="RGB").save(path)


def find_available_port(start: int = 8960, end: int = 9060, host: str = "0.0.0.0") -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise OSError(f"Cannot find empty port in range: {start}-{end - 1}.")


def _merge_info_into_meta(info_paths: List[str], meta: RawMeta) -> RawMeta:
    merged: Dict[str, Any] = {}
    for path in info_paths:
        try:
            merged.update(_flatten_dict(_load_info_file(path)))
        except Exception:
            continue

    if not merged:
        return meta

    height = _pick_number(merged, ("raw_height", "image_height", "height"))
    width = _pick_number(merged, ("raw_width", "image_width", "width"))
    if height:
        meta.height = int(height)
    if width:
        meta.width = int(width)

    white = _pick_number(merged, ("white_level", "whitelevel", "white"))
    black = _pick_number(merged, ("black_level", "blacklevel", "black"))
    if white is not None:
        meta.white_level = float(white)
    if black is not None:
        meta.black_level = float(black)

    dtype_vals = [str(v) for k, v in merged.items() if "dtype" in k.lower() or "format" in k.lower()]
    if any("uint16" in v.lower() or "raw16" in v.lower() for v in dtype_vals):
        meta.raw_dtype = "uint16"
    rawbit = _pick_number(merged, ("rawbit", "raw_bit", "bitdepth", "bit_depth"))
    if rawbit is not None and int(rawbit) == 10:
        if meta.white_level in (65535.0, 4095.0) or meta.white_level <= 0:
            meta.white_level = 1023.0

    r_gain = _pick_number_exact(merged, ("r_gain", "red_gain", "rgain"))
    b_gain = _pick_number_exact(merged, ("b_gain", "blue_gain", "bgain"))
    if r_gain is not None:
        meta.r_gain = float(r_gain)
    if b_gain is not None:
        meta.b_gain = float(b_gain)

    wb = _pick_numeric_list_exact(merged, ("as_shot_neutral", "asneutral", "neutral"), 3)
    if wb:
        meta.r_gain = 1.0 / max(float(wb[0]), 1e-8)
        meta.b_gain = 1.0 / max(float(wb[2]), 1e-8)
    else:
        wb = _pick_numeric_list_exact(merged, ("white_balance", "whitebalance", "wb_gain", "wbgain", "awb"), 3)
        if wb:
            meta.r_gain = float(wb[0])
            meta.b_gain = float(wb[2] if len(wb) == 3 else wb[-1])

    ccm = _pick_numeric_list(merged, ("color_matrix", "colormatrix", "ccm", "color_correction"), 9)
    if ccm:
        meta.ccm = _ccm_from_list(ccm)

    gamma = _pick_number(merged, ("gamma",))
    if gamma is not None and gamma > 0:
        meta.gamma = float(gamma)
    return meta


def load_inference_opt(opt_path: str, runtime_root: str) -> Dict[str, Any]:
    with open(opt_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    path_raw = raw.get("path") or {}
    network_g = copy.deepcopy(raw["network_g"])
    ckpt = path_raw.get("pretrain_network_g")
    if _is_blank(ckpt):
        ckpt = network_g.get("pretrain_ckpt")
    if _is_blank(ckpt):
        raise ValueError("No checkpoint found in path.pretrain_network_g or network_g.pretrain_ckpt.")
    ckpt_abs = _abspath_maybe(ckpt, runtime_root)
    if not ckpt_abs or not osp.isfile(ckpt_abs):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_abs}")

    if _ckpt_is_legacy_bsvd_pretrained(ckpt_abs):
        network_g["pretrain_ckpt"] = ckpt_abs
        pretrain_network_g = None
    else:
        network_g["pretrain_ckpt"] = None
        pretrain_network_g = ckpt_abs

    return {
        "model_type": raw["model_type"],
        "name": raw.get("name", "img_process"),
        "num_gpu": raw.get("num_gpu", 1),
        "manual_seed": raw.get("manual_seed", 10),
        "is_train": False,
        "dist": False,
        "network_g": network_g,
        "path": {
            "pretrain_network_g": pretrain_network_g,
            "strict_load_g": path_raw.get("strict_load_g", True),
            "param_key_g": path_raw.get("param_key_g", "params"),
        },
        "val": copy.deepcopy(raw.get("val") or {}),
        "datasets": copy.deepcopy(raw.get("datasets") or {}),
    }


def collect_raw_and_info(input_dir: str) -> Tuple[List[str], List[str]]:
    raw_files: List[str] = []
    info_files: List[str] = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            ext = osp.splitext(name)[1]
            p = osp.join(root, name)
            if ext in RAW_EXTS:
                raw_files.append(p)
            elif ext.lower() in INFO_EXTS or "info" in name.lower() or "metadata" in name.lower():
                info_files.append(p)
    return _sorted_by_number(raw_files), _sorted_by_number(info_files)


def infer_shape_from_file(path: str, dtype: str, opt: Dict[str, Any]) -> Tuple[int, int]:
    file_size = osp.getsize(path)
    nvals = file_size * 4 // 5 if dtype == "raw10" else file_size // np.dtype(dtype).itemsize
    for dataset_opt in (opt.get("datasets") or {}).values():
        h = dataset_opt.get("height")
        w = dataset_opt.get("width")
        if h and w and int(h) * int(w) == nvals:
            return int(h), int(w)

    common = [
        (3000, 4000),
        (4000, 3000),
        (3008, 4000),
        (4000, 3008),
        (3024, 4032),
        (4032, 3024),
        (3072, 4096),
        (4096, 3072),
    ]
    for h, w in common:
        if nvals % (h * w) == 0:
            return h, w

    raise ValueError(
        f"Cannot infer RAW shape from {path} ({nvals} values). "
        "Please pass --height and --width, or add them to the info file."
    )


def _raw_frame_bytes(height: int, width: int, dtype: str) -> int:
    if dtype == "raw10":
        pixels = height * width
        if pixels % 4 != 0:
            raise ValueError(f"RAW10 packed requires pixel count divisible by 4, got {pixels}.")
        return pixels * 5 // 4
    return height * width * np.dtype(dtype).itemsize


def _raw_shape_matches_file(raw_path: str, height: int, width: int, dtype: str) -> bool:
    file_size = osp.getsize(raw_path)
    for candidate_dtype in (dtype, "raw10"):
        try:
            frame_bytes = _raw_frame_bytes(height, width, candidate_dtype)
        except Exception:
            continue
        if frame_bytes > 0 and file_size >= frame_bytes and file_size % frame_bytes == 0:
            return True
    return False


def _infer_even_shape_from_file_size(raw_path: str, dtype: str, prefer_landscape: bool = True) -> Optional[Tuple[int, int, str]]:
    file_size = osp.getsize(raw_path)
    candidates: List[Tuple[int, int, str]] = []

    dtype_options = [dtype]
    if dtype != "raw10":
        dtype_options.append("raw10")
    for candidate_dtype in dtype_options:
        if candidate_dtype == "raw10":
            if file_size % 5 != 0:
                continue
            pixels = file_size * 4 // 5
        else:
            itemsize = np.dtype(candidate_dtype).itemsize
            if file_size % itemsize != 0:
                continue
            pixels = file_size // itemsize

        for height in range(2, int(pixels ** 0.5) + 1, 2):
            if pixels % height != 0:
                continue
            width = pixels // height
            if width % 2 != 0:
                continue
            h, w = (height, int(width))
            if prefer_landscape and h > w:
                h, w = w, h
            elif not prefer_landscape and w > h:
                h, w = w, h
            candidates.append((h, w, candidate_dtype))

    if not candidates:
        return None

    def score(candidate: Tuple[int, int, str]) -> Tuple[float, int]:
        h, w, _ = candidate
        aspect = w / max(h, 1)
        return (abs(aspect - (4.0 / 3.0)), -h * w)

    return sorted(candidates, key=score)[0]


def build_frame_refs(raw_files: List[str], meta: RawMeta, max_frames: int) -> List[RawFrameRef]:
    if meta.height is None or meta.width is None:
        raise ValueError("Cannot build frame refs before RAW height/width are known.")

    refs: List[RawFrameRef] = []
    for raw_path in raw_files:
        file_size = osp.getsize(raw_path)
        dtype = meta.raw_dtype
        frame_bytes = _raw_frame_bytes(meta.height, meta.width, dtype)
        if file_size % frame_bytes != 0 and dtype != "raw10":
            raw10_bytes = _raw_frame_bytes(meta.height, meta.width, "raw10")
            if file_size % raw10_bytes == 0:
                dtype = "raw10"
                frame_bytes = raw10_bytes
        if file_size < frame_bytes or file_size % frame_bytes != 0:
            raise ValueError(
                f"RAW file size is not divisible by one-frame bytes: {raw_path}, "
                f"size={file_size}, frame_bytes={frame_bytes}, dtype={dtype}."
            )

        if dtype == "raw10":
            meta.raw_dtype = "raw10"
            meta.white_level = 1023.0

        num_in_file = file_size // frame_bytes
        parent = osp.basename(osp.dirname(raw_path))
        base = osp.splitext(osp.basename(raw_path))[0]
        for idx in range(int(num_in_file)):
            refs.append(
                RawFrameRef(
                    path=raw_path,
                    frame_index=idx,
                    byte_offset=idx * frame_bytes,
                    frame_bytes=frame_bytes,
                    dtype=dtype,
                    stem=f"{parent}_{base}_{idx:06d}",
                )
            )
            if len(refs) >= max_frames:
                return refs
    return refs


@torch.no_grad()
def packed_raw_to_rgb(packed_4ch: torch.Tensor, isp: ISP) -> np.ndarray:
    _, hp, wp = packed_4ch.shape
    raw = torch.zeros((1, 1, hp * 2, wp * 2), dtype=packed_4ch.dtype, device=packed_4ch.device)
    raw[:, 0, 0::2, 0::2] = packed_4ch[0]
    raw[:, 0, 0::2, 1::2] = packed_4ch[1]
    raw[:, 0, 1::2, 0::2] = packed_4ch[2]
    raw[:, 0, 1::2, 1::2] = packed_4ch[3]
    rgb = isp(raw)[0].clamp(0, 1)
    return (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def build_bsvd_model(opt_path: str, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    from basicsr.models import build_model

    # Populate BasicSR registries used by build_model/build_network.
    import Experimental_root.models.denoising_model  # noqa: F401
    import Experimental_root.archs.bsvd_arch  # noqa: F401
    import Experimental_root.archs.repvit_streaming_arch  # noqa: F401

    runtime_root = osp.abspath(osp.dirname(__file__))
    opt = load_inference_opt(opt_path, runtime_root)
    model = build_model(opt)
    net = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    net.eval().to(device)
    return net, opt


@torch.no_grad()
def process_folder(
    input_dir: str,
    output_dir: str = "results/img_process",
    opt_path: str = DEFAULT_OPT,
    num_frames: int = 30,
    height: int = 0,
    width: int = 0,
    raw_dtype: str = "",
    white_level: float = -1,
    black_level: float = -1,
    r_gain: float = 0,
    b_gain: float = 0,
    save_lq: bool = False,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    progress_state: Optional[Dict[str, Any]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, List[str]]:
    cancel_event = cancel_event or threading.Event()

    def check_cancel(stage: str = "") -> None:
        if cancel_event.is_set():
            msg = "用户已终止处理"
            if stage:
                msg += f": {stage}"
            raise UserCancelled(msg)

    def report(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(msg, int(progress_state.get("current", 0)) if progress_state else 0, int(progress_state.get("total", 0)) if progress_state else 0)

    def update_progress(current: int, total: int, stage: str) -> None:
        if progress_state is not None:
            progress_state["current"] = current
            progress_state["total"] = total
            progress_state["stage"] = stage
            progress_state["percent"] = 0.0 if total <= 0 else min(100.0, current * 100.0 / total)
        if progress_cb:
            progress_cb(stage, current, total)

    input_dir = osp.abspath(input_dir)
    output_dir = osp.abspath(output_dir)
    opt_path = osp.abspath(opt_path)
    check_cancel("开始前")

    raw_files, info_files = collect_raw_and_info(input_dir)
    check_cancel("扫描 RAW 后")
    if not raw_files:
        raise FileNotFoundError(f"No RAW frames found under: {input_dir}")
    update_progress(0, max(1, int(num_frames)), f"扫描 RAW 文件完成，共 {len(raw_files)} 个 RAW 文件")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    update_progress(0, len(raw_files), "加载 BSVD 模型")
    report(f"Loading BSVD model: {opt_path}")
    net, opt = build_bsvd_model(opt_path, device)
    check_cancel("模型加载后")
    update_progress(0, len(raw_files), "模型加载完成，解析 RAW/ISP 参数")

    dataset_opt = next(iter((opt.get("datasets") or {}).values()), {})
    meta = RawMeta(
        height=int(dataset_opt["height"]) if dataset_opt.get("height") else None,
        width=int(dataset_opt["width"]) if dataset_opt.get("width") else None,
        raw_dtype=str(dataset_opt.get("raw_dtype", "uint16")),
        white_level=float(dataset_opt.get("white_level", 1023.0)),
        black_level=float(dataset_opt.get("blacklevel", dataset_opt.get("black_level", 64.0))),
        r_gain=float(dataset_opt.get("isp_r_gain", 1.0 / 0.6015625)),
        b_gain=float(dataset_opt.get("isp_b_gain", 1.0 / 0.3818359)),
        gamma=float(dataset_opt.get("isp_gamma", 2.2)),
    )
    meta = _merge_info_into_meta(info_files, meta)
    if height > 0:
        meta.height = int(height)
    if width > 0:
        meta.width = int(width)
    if raw_dtype:
        meta.raw_dtype = raw_dtype
    if white_level >= 0:
        meta.white_level = float(white_level)
    if black_level >= 0:
        meta.black_level = float(black_level)
    if r_gain > 0:
        meta.r_gain = float(r_gain)
    if b_gain > 0:
        meta.b_gain = float(b_gain)
    if meta.height is None or meta.width is None:
        meta.height, meta.width = infer_shape_from_file(raw_files[0], meta.raw_dtype, opt)

    if meta.height % 2 or meta.width % 2:
        raise ValueError(f"RAW height/width must be even, got {meta.height}x{meta.width}.")
    if not _raw_shape_matches_file(raw_files[0], meta.height, meta.width, meta.raw_dtype):
        inferred = None if (height > 0 or width > 0) else _infer_even_shape_from_file_size(
            raw_files[0],
            meta.raw_dtype,
            prefer_landscape=bool(meta.width >= meta.height),
        )
        if inferred is None:
            expected_u16 = _raw_frame_bytes(meta.height, meta.width, meta.raw_dtype)
            expected_raw10 = _raw_frame_bytes(meta.height, meta.width, "raw10")
            raise ValueError(
                "RAW file size does not match the selected image size. "
                f"path={raw_files[0]}, size={osp.getsize(raw_files[0])}, "
                f"selected={meta.width}x{meta.height}, dtype={meta.raw_dtype}, "
                f"expected_frame_bytes={expected_u16}, raw10_frame_bytes={expected_raw10}. "
                "Please check that the RAW file is complete, or set the correct height/width manually."
            )
        inferred_h, inferred_w, inferred_dtype = inferred
        report(
            "Warning: info/config RAW size does not match file size; "
            f"use inferred size {inferred_w}x{inferred_h}, dtype={inferred_dtype} "
            f"for {osp.basename(raw_files[0])}."
        )
        meta.height = inferred_h
        meta.width = inferred_w
        meta.raw_dtype = inferred_dtype
        if inferred_dtype == "raw10":
            meta.white_level = 1023.0

    frame_refs = build_frame_refs(raw_files, meta, max(1, int(num_frames)))
    check_cancel("准备帧列表后")
    if not frame_refs:
        raise FileNotFoundError(f"No readable RAW frame found under: {input_dir}")
    update_progress(0, len(frame_refs), f"准备读取 {len(frame_refs)} 帧")

    scene_name = osp.basename(osp.normpath(input_dir))
    out_scene_dir = osp.join(output_dir, scene_name)
    os.makedirs(out_scene_dir, exist_ok=True)

    isp = ISP(r_gain=meta.r_gain, b_gain=meta.b_gain, ccm=meta.ccm, gamma=meta.gamma).eval().to(device)
    use_fp16 = bool((opt.get("val") or {}).get("fp16", False)) and device.type == "cuda"
    hp, wp = meta.height // 2, meta.width // 2
    mod_pad_h = 0 if hp % 4 == 0 else 4 - hp % 4
    mod_pad_w = 0 if wp % 4 == 0 else 4 - wp % 4
    shift_num = int(getattr(net, "shift_num", 0))
    out_seq_len = 0
    saved_paths: List[str] = []

    report(
        "Processing "
        f"{len(frame_refs)} frame(s), raw={meta.width}x{meta.height}, dtype={meta.raw_dtype}, "
        f"black={meta.black_level}, white={meta.white_level}, wb=({meta.r_gain:.4g}, {meta.b_gain:.4g})"
    )

    net.reset()

    def save_output(out_pred: Optional[torch.Tensor], out_seq_idx: int) -> None:
        frame_out_idx = out_seq_idx - shift_num
        if frame_out_idx < 0 or frame_out_idx >= len(frame_refs):
            return
        if out_pred is None:
            raise RuntimeError(f"Expected output at sequence index {out_seq_idx}, got None.")
        out_crop = out_pred[0, :, :hp, :wp].detach()
        stem = frame_refs[frame_out_idx].stem
        rgb = packed_raw_to_rgb(out_crop, isp)
        out_path = osp.join(out_scene_dir, f"{stem}_bsvd_rgb.png")
        write_rgb_png(out_path, rgb)
        saved_paths.append(out_path)

    total_frames = len(frame_refs)
    iterator = tqdm(enumerate(frame_refs, start=1), total=total_frames, desc="BSVD", leave=False)
    for frame_idx, frame_ref in iterator:
        check_cancel(f"第 {frame_idx}/{total_frames} 帧开始前")
        stem = frame_ref.stem
        update_progress(frame_idx - 1, total_frames, f"读取 RAW {frame_idx}/{total_frames}: {stem}")
        report(f"[{frame_idx}/{total_frames}] 读取 RAW: {stem}")
        raw = _read_mosaic_raw_frame(frame_ref, meta.height, meta.width)
        raw = _normalize_raw(raw, meta.black_level, meta.white_level)
        packed = pack_rggb_to_4ch(torch.from_numpy(raw).float().unsqueeze(0)).squeeze(0)
        x = packed.unsqueeze(0)
        if mod_pad_h or mod_pad_w:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")
        x = x.to(device, non_blocking=True)

        if save_lq:
            lq_rgb = packed_raw_to_rgb(x[0, :, :hp, :wp].detach(), isp)
            write_rgb_png(osp.join(out_scene_dir, f"{stem}_lq_rgb.png"), lq_rgb)

        update_progress(frame_idx - 1, total_frames, f"BSVD 推理 {frame_idx}/{total_frames}: {stem}")
        check_cancel(f"第 {frame_idx}/{total_frames} 帧推理前")
        with torch.amp.autocast("cuda", enabled=use_fp16):
            out_pred = net.feedin_one_element(x)
            if out_pred is not None:
                out_pred = torch.clamp(out_pred, 0.0, 1.0)
        check_cancel(f"第 {frame_idx}/{total_frames} 帧推理后")
        save_output(out_pred, out_seq_len)
        update_progress(frame_idx, total_frames, f"已送入模型 {frame_idx}/{total_frames}: {stem}")
        report(f"[{frame_idx}/{total_frames}] 推理完成: {stem}")
        out_seq_len += 1

    flush_idx = 0
    while out_seq_len < shift_num + len(frame_refs):
        check_cancel("刷新时序缓存前")
        flush_idx += 1
        update_progress(total_frames, total_frames, f"刷新时序缓存 {flush_idx}/{shift_num}")
        report(f"[flush {flush_idx}/{shift_num}] 刷新时序缓存")
        with torch.amp.autocast("cuda", enabled=use_fp16):
            out_pred = net.feedin_one_element(None)
            if out_pred is not None:
                out_pred = torch.clamp(out_pred, 0.0, 1.0)
        save_output(out_pred, out_seq_len)
        out_seq_len += 1

    with torch.amp.autocast("cuda", enabled=use_fp16):
        _ = net.feedin_one_element(None)
    net.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    update_progress(total_frames, total_frames, "处理完成")
    report(f"Done. Output: {out_scene_dir}")
    return out_scene_dir, saved_paths


def _tail_text(path: Optional[str], max_chars: int = 12000) -> str:
    if not path or not osp.isfile(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_chars), os.SEEK_SET)
        data = f.read()
    text = data.decode("utf-8", errors="replace")
    if len(text) >= max_chars:
        text = "...(日志过长，仅显示末尾)\n" + text
    return text


def _collect_gallery(output_dir: Optional[str], limit: int = 30) -> List[str]:
    if not output_dir or not osp.isdir(output_dir):
        return []
    files = glob.glob(osp.join(output_dir, "*_bsvd_rgb.png"))
    return _sorted_by_number(files)[:limit]


def _job_status_text(proc: Optional[subprocess.Popen], log_path: Optional[str]) -> str:
    if proc is None:
        return "空闲"
    ret = proc.poll()
    if ret is None:
        return f"运行中 pid={proc.pid}"
    if ret == 0:
        return "已完成"
    return f"已退出，returncode={ret}"


def start_background_job(
    input_dir: str,
    output_dir: str,
    opt_path: str,
    num_frames: int,
    height: int,
    width: int,
    white: float,
    black: float,
    r_gain: float,
    b_gain: float,
    save_lq: bool,
) -> Tuple[str, List[str], str, str]:
    input_dir = osp.abspath(input_dir)
    output_dir = osp.abspath(output_dir)
    opt_path = osp.abspath(opt_path)

    if not osp.isdir(input_dir):
        msg = f"输入文件夹不存在: {input_dir}"
        return "", [], "启动失败", _log_startup_error(msg)

    scene_name = osp.basename(osp.normpath(input_dir))
    out_scene_dir = osp.join(output_dir, scene_name)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(out_scene_dir, exist_ok=True)
    log_path = osp.join(out_scene_dir, "img_process.log")

    if not osp.isfile(opt_path):
        msg = (
            f"配置 YAML 不存在: {opt_path}\n"
            f"请在页面的“配置 YAML”中填写: {osp.join(REPO_ROOT, DEFAULT_OPT)}"
        )
        return out_scene_dir, _collect_gallery(out_scene_dir), "启动失败", _log_startup_error(msg, log_path)

    raw_files, _ = collect_raw_and_info(input_dir)
    if not raw_files:
        msg = f"输入文件夹下没有找到 RAW 文件: {input_dir}"
        return out_scene_dir, _collect_gallery(out_scene_dir), "启动失败", _log_startup_error(msg, log_path)

    with JOB_LOCK:
        proc = JOB.get("process")
        if proc is not None and proc.poll() is None:
            return JOB.get("output_dir") or "", _collect_gallery(JOB.get("output_dir")), _job_status_text(proc, JOB.get("log_path")), _tail_text(JOB.get("log_path"))

        cmd = [
            sys.executable,
            "-u",
            osp.abspath(__file__),
            "--cli",
            "--input",
            input_dir,
            "--output_dir",
            output_dir,
            "--opt",
            opt_path,
            "--num_frames",
            str(int(num_frames)),
            "--height",
            str(int(height or 0)),
            "--width",
            str(int(width or 0)),
            "--white_level",
            str(float(white if white is not None else -1)),
            "--black_level",
            str(float(black if black is not None else -1)),
            "--r_gain",
            str(float(r_gain or 0)),
            "--b_gain",
            str(float(b_gain or 0)),
        ]
        if save_lq:
            cmd.append("--save_lq")

        with open(log_path, "w", encoding="utf-8") as log_f:
            log_f.write("[START] 后台任务启动\n")
            log_f.write("cmd: " + " ".join(cmd) + "\n\n")
        _terminal_write(f"[img_process] Start background job: {' '.join(cmd)}\n")
        _terminal_write(f"[img_process] Log file: {log_path}\n")

        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        tee_thread = threading.Thread(target=_tee_subprocess_output, args=(proc, log_path), daemon=True)
        tee_thread.start()
        JOB.update({
            "process": proc,
            "log_path": log_path,
            "output_dir": out_scene_dir,
            "input_dir": input_dir,
            "tee_thread": tee_thread,
        })

    return out_scene_dir, _collect_gallery(out_scene_dir), f"已启动后台任务 pid={proc.pid}", _tail_text(log_path)


def refresh_background_job() -> Tuple[str, List[str], str, str]:
    try:
        with JOB_LOCK:
            proc = JOB.get("process")
            log_path = JOB.get("log_path")
            output_dir = JOB.get("output_dir")
        return output_dir or "", _collect_gallery(output_dir), _job_status_text(proc, log_path), _tail_text(log_path)
    except Exception:
        err = _log_server_exception("GRADIO_REFRESH_JOB_ERROR")
        return "", [], "刷新失败", err


def stop_background_job() -> Tuple[str, str]:
    with JOB_LOCK:
        proc = JOB.get("process")
        log_path = JOB.get("log_path")
        if proc is None or proc.poll() is not None:
            return _job_status_text(proc, log_path), _tail_text(log_path)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("\n[STOP] 已请求终止后台任务\n")
    return "已请求终止后台任务", _tail_text(log_path)


def launch_gradio(args: argparse.Namespace) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Gradio is not installed. Install it with `pip install gradio`.") from exc

    def run_ui(input_dir, output_dir, opt_path, num_frames, height, width, white, black, r_gain, b_gain, save_lq):
        _log_runtime_event(
            "GRADIO_RUN_UI_ENTER",
            f"input={input_dir!r}, output={output_dir!r}, opt={opt_path!r}, num_frames={num_frames!r}",
        )
        try:
            result = start_background_job(
                input_dir=input_dir,
                output_dir=output_dir,
                opt_path=opt_path,
                num_frames=int(num_frames),
                height=int(height or 0),
                width=int(width or 0),
                white=float(white if white is not None else -1),
                black=float(black if black is not None else -1),
                r_gain=float(r_gain or 0),
                b_gain=float(b_gain or 0),
                save_lq=bool(save_lq),
            )
            _log_runtime_event(
                "GRADIO_RUN_UI_OK",
                f"output={result[0]!r}, gallery_items={len(result[1])}, status={result[2]!r}",
            )
            return result
        except Exception:
            err = _log_server_exception("GRADIO_START_JOB_ERROR")
            return "", [], "启动失败", err

    def refresh_ui():
        _log_runtime_event("GRADIO_REFRESH_UI_ENTER", "refresh button clicked")
        result = refresh_background_job()
        _log_runtime_event(
            "GRADIO_REFRESH_UI_OK",
            f"output={result[0]!r}, gallery_items={len(result[1])}, status={result[2]!r}",
        )
        return result

    def stop_ui():
        _log_runtime_event("GRADIO_STOP_UI_ENTER", "stop button clicked")
        try:
            status, logs = stop_background_job()
            _log_runtime_event("GRADIO_STOP_UI_OK", f"status={status!r}")
            return status, logs
        except Exception:
            err = _log_server_exception("GRADIO_STOP_JOB_ERROR")
            return "终止失败", err

    with gr.Blocks(title="BSVD RAW img_process") as demo:
        gr.Markdown("## BSVD RAW img_process")
        with gr.Row():
            input_dir = gr.Textbox(label="输入文件夹", value=args.input)
            output_dir = gr.Textbox(label="输出文件夹", value=args.output_dir)
        opt_path = gr.Textbox(label="配置 YAML", value=_abspath_maybe(args.opt, REPO_ROOT) or osp.join(REPO_ROOT, DEFAULT_OPT))
        with gr.Row():
            num_frames = gr.Slider(1, 300, value=args.num_frames, step=1, label="处理帧数")
            save_lq = gr.Checkbox(label="同时保存输入 RAW 的 RGB 预览", value=args.save_lq)
        with gr.Accordion("手动覆盖参数（默认从 info/配置提取）", open=False):
            with gr.Row():
                height = gr.Number(label="height", value=args.height)
                width = gr.Number(label="width", value=args.width)
            with gr.Row():
                white = gr.Number(label="white_level (-1=自动)", value=args.white_level)
                black = gr.Number(label="black_level (-1=自动)", value=args.black_level)
            with gr.Row():
                r_gain = gr.Number(label="r_gain (0=自动)", value=args.r_gain)
                b_gain = gr.Number(label="b_gain (0=自动)", value=args.b_gain)
        with gr.Row():
            run_btn = gr.Button("开始处理", variant="primary")
            refresh_btn = gr.Button("刷新状态")
            stop_btn = gr.Button("终止处理", variant="stop")
        out_text = gr.Textbox(label="输出路径")
        progress_textbox = gr.Textbox(label="当前进度", value="等待开始", interactive=False)
        gallery = gr.Gallery(label="RGB 输出预览")
        logs = gr.Textbox(label="日志", lines=8)
        run_btn.click(
            run_ui,
            inputs=[input_dir, output_dir, opt_path, num_frames, height, width, white, black, r_gain, b_gain, save_lq],
            outputs=[out_text, gallery, progress_textbox, logs],
            queue=False,
        )
        refresh_btn.click(refresh_ui, outputs=[out_text, gallery, progress_textbox, logs], queue=False)
        stop_btn.click(stop_ui, outputs=[progress_textbox, logs], queue=False)
    server_port = args.server_port
    if server_port is None:
        server_port = find_available_port(host=args.server_name)
    demo.queue().launch(server_name=args.server_name, server_port=server_port, share=args.share, show_error=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BSVD RAW folder processor. Gradio UI is launched by default.")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Folder containing RAW frames and info files.")
    parser.add_argument("--output_dir", type=str, default="results/img_process", help="Output root directory.")
    parser.add_argument("--opt", type=str, default=DEFAULT_OPT, help="BSVD test option YAML.")
    parser.add_argument("--num_frames", type=int, default=30, help="Number of frames to process. Default: 30.")
    parser.add_argument("--height", type=int, default=0, help="Override RAW height. 0 means auto.")
    parser.add_argument("--width", type=int, default=0, help="Override RAW width. 0 means auto.")
    parser.add_argument("--raw_dtype", type=str, default="", help="Override RAW dtype, e.g. uint16.")
    parser.add_argument("--white_level", type=float, default=-1, help="Override white level. -1 means auto.")
    parser.add_argument("--black_level", type=float, default=-1, help="Override black level. -1 means auto.")
    parser.add_argument("--r_gain", type=float, default=0, help="Override ISP red gain. 0 means auto.")
    parser.add_argument("--b_gain", type=float, default=0, help="Override ISP blue gain. 0 means auto.")
    parser.add_argument("--save_lq", action="store_true", help="Also save RGB previews of noisy input frames.")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio UI. This is the default behavior.")
    parser.add_argument("--cli", action="store_true", help="Run immediate command-line processing instead of Gradio UI.")
    parser.add_argument("--server_name", type=str, default="0.0.0.0", help="Gradio server name.")
    parser.add_argument("--server_port", type=int, default=None, help="Gradio server port. Default: auto-pick an available port.")
    parser.add_argument("--share", action="store_true", help="Enable Gradio share link.")
    return parser.parse_args()


def main() -> None:
    _install_global_exception_logging()
    _install_runtime_logging()
    args = parse_args()
    if args.gradio or not args.cli:
        launch_gradio(args)
        return
    process_folder(
        input_dir=args.input,
        output_dir=args.output_dir,
        opt_path=args.opt,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        raw_dtype=args.raw_dtype,
        white_level=args.white_level,
        black_level=args.black_level,
        r_gain=args.r_gain,
        b_gain=args.b_gain,
        save_lq=args.save_lq,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _log_server_exception("MAIN_ERROR")
        raise
