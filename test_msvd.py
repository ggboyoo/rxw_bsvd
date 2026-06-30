"""
Streaming inference for MSVDRaw (past-only / toFutureOnly) on packed Bayer RAW sequences.

Compared with test_raw.py (BSVDRaw):
  - shift_num == 0: one denoised frame per input frame, no pipeline flush with None.
  - Uses MSVDRaw + MonoBiBufferConv (past head only); weights from TSN onlypast ckpt
    (base_model.nets_list.0/1) are compatible via MSVDRaw.load().

Example:
  python test_msvd.py -opt options/test/raw_video_msvd_raw.yml \\
      --patch_size 1024 --output_dir results/test_msvd_rxw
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
import Experimental_root.archs.bsvd_arch  # noqa: F401


def _abspath_maybe(p: str, runtime_root: str) -> str:
    if p is None:
        return None
    return p if osp.isabs(p) else osp.abspath(osp.join(runtime_root, p))


def _is_blank_ckpt(v) -> bool:
    return v is None or v is False or (isinstance(v, str) and v.strip() in ("~", "None", "none", ""))


def _resolve_pretrained_ckpt(opt: dict, runtime_root: str) -> None:
    """Resolve network_g.pretrain_ckpt / path.pretrain_network_g to absolute paths."""
    path_opt = opt.get("path") or {}
    ckpt = path_opt.get("pretrain_network_g")
    if _is_blank_ckpt(ckpt):
        ckpt = opt.get("network_g", {}).get("pretrain_ckpt")
    if _is_blank_ckpt(ckpt):
        return
    ckpt_abs = _abspath_maybe(ckpt, runtime_root)
    if not osp.isfile(ckpt_abs):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_abs}")
    # MSVDRaw loads legacy TSN / nets_list weights in __init__ via pretrain_ckpt.
    opt.setdefault("network_g", {})["pretrain_ckpt"] = ckpt_abs
    opt.setdefault("path", {})["pretrain_network_g"] = None


def _sorted_by_number(file_paths):
    def key_fn(p):
        name = osp.basename(p)
        digits = re.findall(r"\d+", name)
        if not digits:
            return name
        return int("".join(digits))

    return sorted(file_paths, key=key_fn)


@torch.no_grad()
def packed_raw_to_rgb(packed_4ch: torch.Tensor, isp: ISP) -> np.ndarray:
    """
    packed_4ch: [4,Hp,Wp] float tensor in [0,1]
    return: HxWx3 uint8 RGB
    """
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
    # rgb = (rgb * 2.0).clamp(0, 1)
    rgb_u8 = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return rgb_u8


def main():
    parser = argparse.ArgumentParser(
        description="MSVDRaw streaming inference on mosaic RAW video folders."
    )
    parser.add_argument(
        "-opt",
        "--opt",
        dest="opt",
        type=str,
        default="options/test/raw_video_msvd_raw16.yml",
        help="Test YAML (RawVideoDataset-style fields under datasets.*).",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=0,
        help=(
            "Center-crop mosaic RAW patch size (Bayer pixels). 0 = full frame. "
            "Must be even for RGGB packing."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/test_msvd_16_norm",
        help="Output directory for denoised RGB PNGs.",
    )
    parser.add_argument(
        "--save_suffix",
        type=str,
        default="_msvd.png",
        help="Output filename suffix for denoised frames.",
    )
    parser.add_argument(
        "--lq_suffix",
        type=str,
        default="_lq.png",
        help="Output filename suffix for noisy LQ visualization.",
    )
    parser.add_argument(
        "--cuda_device",
        type=str,
        default=None,
        help="Override CUDA_VISIBLE_DEVICES (e.g. '0' or '1').",
    )
    args = parser.parse_args()

    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    runtime_root = osp.abspath(osp.dirname(__file__))
    opt, _ = parse_options(runtime_root, is_train=False, cmd=["-opt", args.opt])
    _resolve_pretrained_ckpt(opt, runtime_root)

    logger = get_root_logger()
    logger.info("Loaded options from %s", args.opt)

    if len(opt["datasets"]) == 0:
        raise ValueError("No datasets found in options.")
    dataset_opt = list(opt["datasets"].values())[0]

    input_root = _abspath_maybe(dataset_opt["valsetdir"], runtime_root)
    raw_subdir = dataset_opt.get("raw_subdir", ".raw")
    raw_dtype = dataset_opt.get("raw_dtype", "uint16")
    height = int(dataset_opt["height"])
    width = int(dataset_opt["width"])
    white_level = float(dataset_opt.get("white_level", 65535.0))
    blacklevel = float(dataset_opt.get("blacklevel", dataset_opt.get("black_level", 0.0)))
    num_validation_frames = int(dataset_opt.get("num_validation_frames", 85))

    patch_size = args.patch_size
    if patch_size == 0:
        patch_size = None

    if patch_size is not None:
        if patch_size < 0:
            raise ValueError(f"--patch_size must be >= 0. Got patch_size={patch_size}.")
        if patch_size % 2 != 0:
            raise ValueError(f"--patch_size must be even. Got patch_size={patch_size}.")
        if patch_size > height or patch_size > width:
            raise ValueError(
                f"--patch_size too large: patch_size={patch_size}, full=({height},{width})."
            )
        patch_y0 = (height - patch_size) // 2
        patch_x0 = (width - patch_size) // 2
        patch_y0 -= patch_y0 % 2
        patch_x0 -= patch_x0 % 2
        patch_y0 = max(0, patch_y0)
        patch_x0 = max(0, patch_x0)
    else:
        patch_y0 = patch_x0 = None

    isp_r_gain = float(dataset_opt.get("isp_r_gain", 1 / 0.6015625))
    isp_b_gain = float(dataset_opt.get("isp_b_gain", 1 / 0.3818359))
    isp_gamma = float(dataset_opt.get("isp_gamma", 2.2))
    isp = ISP(r_gain=isp_r_gain, b_gain=isp_b_gain, gamma=isp_gamma).eval().cuda()

    out_root = args.output_dir if args.output_dir is not None else opt["path"].get("visualization")
    out_root = _abspath_maybe(out_root, runtime_root)
    os.makedirs(out_root, exist_ok=True)

    model = build_model(opt)
    model_temporal = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    model_temporal.eval()
    model_temporal = model_temporal.cuda()
    device_gpu = next(model_temporal.parameters()).device

    net_type = model_temporal.__class__.__name__
    if net_type not in ("MSVDRaw", "MSVD"):
        logger.warning(
            "Expected MSVDRaw/MSVD but got %s; streaming logic assumes shift_num=0.",
            net_type,
        )

    shift_num = int(getattr(model_temporal, "shift_num", 0))
    if shift_num != 0:
        logger.warning(
            "MSVD family normally has shift_num=0; got shift_num=%d. "
            "Align save_if_needed / flush with test_raw.py if needed.",
            shift_num,
        )

    scene_dirs = sorted([p for p in glob.glob(osp.join(input_root, "*")) if osp.isdir(p)])
    if len(scene_dirs) == 0:
        raise FileNotFoundError(f"No scene subdirs found under: {input_root}")

    use_fp16 = bool(opt.get("val", {}).get("fp16", False))
    window_size = 4

    logger.info(
        "Start MSVD streaming inference: scenes=%d, shift_num=%d, net=%s",
        len(scene_dirs),
        shift_num,
        net_type,
    )

    for scene_dir in scene_dirs:
        scene_name = osp.basename(scene_dir)
        candidate_dirs = []
        if raw_subdir:
            candidate_dirs.append(osp.join(scene_dir, raw_subdir))
        candidate_dirs.append(scene_dir)

        raw_files = []
        for cand_dir in candidate_dirs:
            raw_files = glob.glob(osp.join(cand_dir, "*.raw")) + glob.glob(
                osp.join(cand_dir, "*.RAW")
            )
            if len(raw_files) > 0:
                raw_files = _sorted_by_number(raw_files)
                break
        if len(raw_files) == 0:
            logger.warning("Skip scene (no .raw found): %s", candidate_dirs)
            continue

        raw_files = raw_files[:num_validation_frames]
        logger.info("Processing scene=%s, frames=%d", scene_name, len(raw_files))

        out_scene_dir = osp.join(out_root, scene_name)
        os.makedirs(out_scene_dir, exist_ok=True)

        numframes = len(raw_files)
        if numframes == 0:
            continue

        if height % 2 != 0 or width % 2 != 0:
            raise ValueError(
                f"RAW H/W must be even for RGGB packing. Got height={height}, width={width}"
            )
        eff_height = patch_size if patch_size is not None else height
        eff_width = patch_size if patch_size is not None else width
        Hp = eff_height // 2
        Wp = eff_width // 2

        mod_pad_h = 0 if Hp % window_size == 0 else (window_size - Hp % window_size)
        mod_pad_w = 0 if Wp % window_size == 0 else (window_size - Wp % window_size)

        with torch.no_grad():
            model_temporal.reset()
            out_seq_len = 0

            def save_if_needed(out_pred, out_seq_idx: int):
                frame_out_idx = out_seq_idx - shift_num
                if frame_out_idx < 0 or frame_out_idx >= numframes:
                    return
                if out_pred is None:
                    raise RuntimeError(
                        f"Expected tensor at out_seq_idx={out_seq_idx}, got None."
                    )
                out_crop = out_pred[0, :, :Hp, :Wp].detach()
                fpath = raw_files[frame_out_idx]
                stem = osp.splitext(osp.basename(fpath))[0]
                rgb_u8 = packed_raw_to_rgb(out_crop, isp)
                bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
                out_path = osp.join(out_scene_dir, stem + args.save_suffix)
                if not cv2.imwrite(out_path, bgr):
                    logger.error("Failed to write: %s", out_path)
                del out_crop

            for frame_idx in tqdm(range(numframes), desc=f"scene {scene_name}", leave=False):
                fpath = raw_files[frame_idx]
                stem = osp.splitext(osp.basename(fpath))[0]

                raw_mosaic = _read_mosaic_raw(
                    fpath, height=height, width=width, dtype=np.dtype(raw_dtype)
                )
                raw_mosaic = _normalize_raw(
                    raw_mosaic, black_level=blacklevel, white_level=white_level
                )

                if patch_size is not None:
                    raw_mosaic = raw_mosaic[
                        patch_y0 : patch_y0 + eff_height,
                        patch_x0 : patch_x0 + eff_width,
                    ]

                raw_mosaic_t = torch.from_numpy(raw_mosaic).float().unsqueeze(0)
                packed_4ch = pack_rggb_to_4ch(raw_mosaic_t).squeeze(0)
                x = packed_4ch.unsqueeze(0)

                if mod_pad_h != 0 or mod_pad_w != 0:
                    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")

                x = x.to(device_gpu, non_blocking=True)

                lq_crop = x[0, :, :Hp, :Wp].detach()
                rgb_u8_lq = packed_raw_to_rgb(lq_crop, isp)
                bgr_lq = cv2.cvtColor(rgb_u8_lq, cv2.COLOR_RGB2BGR)
                out_path_lq = osp.join(out_scene_dir, stem + args.lq_suffix)
                if not cv2.imwrite(out_path_lq, bgr_lq):
                    logger.error("Failed to write LQ: %s", out_path_lq)
                del lq_crop

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(x)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)

                save_if_needed(out_pred, out_seq_len)
                out_seq_len += 1
                del out_pred
                del x

            # MSVD (shift_num=0): no BSVD-style pipeline flush; optional flush only if shift_num>0.
            while out_seq_len < (shift_num + numframes):
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(None)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)
                save_if_needed(out_pred, out_seq_len)
                out_seq_len += 1
                del out_pred

            model_temporal.reset()
            torch.cuda.empty_cache()

    logger.info("All done. Output at: %s", out_root)


if __name__ == "__main__":
    main()
