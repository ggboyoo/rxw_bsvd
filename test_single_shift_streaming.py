"""
Streaming inference for TSN_SingleShiftStreaming on packed Bayer RAW sequences.

Same loop as test_msvd.py (MSVD-style: one output per input frame, shift_num=0).

Example:
  python test_single_shift_streaming.py \\
      -opt options/test/raw_video_single_shift_streaming.yml \\
      --patch_size 1024 \\
      --output_dir results/test_single_shift_streaming
"""
import os
import glob
import re
import argparse
from os import path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from basicsr.utils.options import parse_options
from basicsr.utils import get_root_logger
from basicsr.models import build_model
from Experimental_root.data.isp import ISP
from Experimental_root.data.raw_video_dataset import (
    pack_rggb_to_4ch,
    _read_mosaic_raw,
    _normalize_raw,
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import Experimental_root.models.denoising_model  # noqa: F401
import Experimental_root.archs.tsm_single_shift_streaming_arch  # noqa: F401


def _abspath_maybe(p: str, runtime_root: str) -> str:
    if p is None:
        return None
    return p if osp.isabs(p) else osp.abspath(osp.join(runtime_root, p))


def _is_blank_ckpt(v) -> bool:
    return v is None or v is False or (isinstance(v, str) and v.strip() in ("~", "None", "none", ""))


def _resolve_pretrained_ckpt(opt: dict, runtime_root: str) -> None:
    path_opt = opt.get("path") or {}
    ckpt = path_opt.get("pretrain_network_g")
    if _is_blank_ckpt(ckpt):
        ckpt = opt.get("network_g", {}).get("pretrain_ckpt")
    if _is_blank_ckpt(ckpt):
        return
    ckpt_abs = _abspath_maybe(ckpt, runtime_root)
    if not osp.isfile(ckpt_abs):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_abs}")
    opt.setdefault("network_g", {})["pretrain_ckpt"] = ckpt_abs
    opt.setdefault("path", {})["pretrain_network_g"] = ckpt_abs


def _sorted_by_number(file_paths):
    def key_fn(p):
        name = osp.basename(p)
        digits = re.findall(r"\d+", name)
        return int("".join(digits)) if digits else name

    return sorted(file_paths, key=key_fn)


@torch.no_grad()
def packed_raw_to_rgb(packed_4ch: torch.Tensor, isp: ISP) -> np.ndarray:
    if packed_4ch.dim() != 3 or packed_4ch.size(0) != 4:
        raise ValueError(f"Expected packed [4,Hp,Wp], got shape={tuple(packed_4ch.shape)}")
    _, hp, wp = packed_4ch.shape
    h, w = hp * 2, wp * 2
    raw = torch.zeros((1, 1, h, w), dtype=packed_4ch.dtype, device=packed_4ch.device)
    raw[:, 0, 0::2, 0::2] = packed_4ch[0]
    raw[:, 0, 0::2, 1::2] = packed_4ch[1]
    raw[:, 0, 1::2, 0::2] = packed_4ch[2]
    raw[:, 0, 1::2, 1::2] = packed_4ch[3]
    rgb = isp(raw)[0].clamp(0, 1)
    rgb = (rgb * 2.0).clamp(0, 1)
    return (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(
        description="TSN_SingleShiftStreaming inference on mosaic RAW folders."
    )
    parser.add_argument(
        "-opt", "--opt", dest="opt", type=str,
        default="options/test/raw_video_single_shift_streaming.yml",
    )
    parser.add_argument("--patch_size", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/test_single_shift_streaming")
    parser.add_argument("--save_suffix", type=str, default="_single_shift.png")
    parser.add_argument("--lq_suffix", type=str, default="_lq.png")
    parser.add_argument("--cuda_device", type=str, default=None)
    args = parser.parse_args()

    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    runtime_root = osp.abspath(osp.dirname(__file__))
    opt, _ = parse_options(runtime_root, is_train=False, cmd=["-opt", args.opt])
    _resolve_pretrained_ckpt(opt, runtime_root)

    logger = get_root_logger()
    logger.info("Loaded options from %s", args.opt)

    dataset_opt = list(opt["datasets"].values())[0]
    input_root = _abspath_maybe(dataset_opt["valsetdir"], runtime_root)
    raw_subdir = dataset_opt.get("raw_subdir", ".raw")
    raw_dtype = dataset_opt.get("raw_dtype", "uint16")
    height = int(dataset_opt["height"])
    width = int(dataset_opt["width"])
    white_level = float(dataset_opt.get("white_level", 65535.0))
    blacklevel = float(dataset_opt.get("blacklevel", dataset_opt.get("black_level", 0.0))
    num_validation_frames = int(dataset_opt.get("num_validation_frames", 85))

    patch_size = None if args.patch_size == 0 else args.patch_size
    if patch_size is not None:
        if patch_size % 2 != 0:
            raise ValueError("--patch_size must be even")
        patch_y0 = max(0, ((height - patch_size) // 2) // 2 * 2)
        patch_x0 = max(0, ((width - patch_size) // 2) // 2 * 2)
    else:
        patch_y0 = patch_x0 = None

    isp = ISP(
        r_gain=float(dataset_opt.get("isp_r_gain", 1 / 0.6015625)),
        b_gain=float(dataset_opt.get("isp_b_gain", 1 / 0.3818359)),
        gamma=float(dataset_opt.get("isp_gamma", 2.2)),
    ).eval().cuda()

    out_root = _abspath_maybe(args.output_dir, runtime_root)
    os.makedirs(out_root, exist_ok=True)

    model = build_model(opt)
    model_temporal = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    model_temporal.eval().cuda()
    device_gpu = next(model_temporal.parameters()).device

    net_type = model_temporal.__class__.__name__
    if net_type != "TSN_SingleShiftStreaming":
        logger.warning("Expected TSN_SingleShiftStreaming, got %s", net_type)

    shift_num = int(getattr(model_temporal, "shift_num", 0))
    max_delay = int(getattr(model_temporal, "temporal_max_delay", 0))
    logger.info(
        "Streaming inference: scenes under %s, shift_num=%d, max_delay=%d, net=%s",
        input_root, shift_num, max_delay, net_type,
    )

    scene_dirs = sorted([p for p in glob.glob(osp.join(input_root, "*")) if osp.isdir(p)])
    use_fp16 = bool(opt.get("val", {}).get("fp16", False))
    window_size = 4

    for scene_dir in scene_dirs:
        scene_name = osp.basename(scene_dir)
        raw_files = []
        for cand in ([osp.join(scene_dir, raw_subdir)] if raw_subdir else []) + [scene_dir]:
            raw_files = glob.glob(osp.join(cand, "*.raw")) + glob.glob(osp.join(cand, "*.RAW"))
            if raw_files:
                raw_files = _sorted_by_number(raw_files)[:num_validation_frames]
                break
        if not raw_files:
            logger.warning("Skip scene (no .raw): %s", scene_dir)
            continue

        eff_h = patch_size or height
        eff_w = patch_size or width
        Hp, Wp = eff_h // 2, eff_w // 2
        mod_pad_h = 0 if Hp % window_size == 0 else window_size - Hp % window_size
        mod_pad_w = 0 if Wp % window_size == 0 else window_size - Wp % window_size

        out_scene_dir = osp.join(out_root, scene_name)
        os.makedirs(out_scene_dir, exist_ok=True)
        numframes = len(raw_files)

        with torch.no_grad():
            model_temporal.reset()
            out_seq_len = 0

            def save_if_needed(out_pred, out_seq_idx: int):
                frame_idx = out_seq_idx - shift_num
                if frame_idx < 0 or frame_idx >= numframes or out_pred is None:
                    return
                stem = osp.splitext(osp.basename(raw_files[frame_idx]))[0]
                out_crop = out_pred[0, :, :Hp, :Wp].detach()
                bgr = cv2.cvtColor(packed_raw_to_rgb(out_crop, isp), cv2.COLOR_RGB2BGR)
                cv2.imwrite(osp.join(out_scene_dir, stem + args.save_suffix), bgr)

            for frame_idx in tqdm(range(numframes), desc=scene_name, leave=False):
                raw = _normalize_raw(
                    _read_mosaic_raw(raw_files[frame_idx], height, width, np.dtype(raw_dtype)),
                    blacklevel, white_level,
                )
                if patch_size:
                    raw = raw[patch_y0:patch_y0 + eff_h, patch_x0:patch_x0 + eff_w]
                x = pack_rggb_to_4ch(torch.from_numpy(raw).float().unsqueeze(0)).unsqueeze(0)
                if mod_pad_h or mod_pad_w:
                    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")
                x = x.to(device_gpu)
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(x)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)
                save_if_needed(out_pred, out_seq_len)
                out_seq_len += 1

            model_temporal.reset()
            torch.cuda.empty_cache()

    logger.info("Done. Output: %s", out_root)


if __name__ == "__main__":
    main()
