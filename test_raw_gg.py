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
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# Ensure BasicSR registries are populated.
# `build_model()` uses `MODEL_REGISTRY` and `build_network()` uses `ARCH_REGISTRY`,
# but BasicSR only auto-scans its own `basicsr/*` folders. Import our modules explicitly.
import Experimental_root.models.denoising_model  # noqa: F401
import Experimental_root.archs.bsvd_g  # noqa: F401


def _abspath_maybe(p: str, runtime_root: str) -> str:
    if p is None:
        return None
    return p if osp.isabs(p) else osp.abspath(osp.join(runtime_root, p))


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

    # Reconstruct Bayer mosaic [1,1,H,W]
    raw = torch.zeros((1, 1, h, w), dtype=packed_4ch.dtype, device=packed_4ch.device)
    raw[:, 0, 0::2, 0::2] = packed_4ch[0]  # R
    raw[:, 0, 0::2, 1::2] = packed_4ch[1]  # Gr
    raw[:, 0, 1::2, 0::2] = packed_4ch[2]  # Gb
    raw[:, 0, 1::2, 1::2] = packed_4ch[3]  # B
    # raw = (raw*2.0).clamp(0,1)
    rgb = isp(raw)[0].clamp(0, 1)  # [3,H,W] in [0,1]
    rgb = (rgb * 2.0).clamp(0, 1)
    rgb_u8 = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)  # RGB
    return rgb_u8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-opt",
        "--opt",
        dest="opt",
        type=str,
        default="options/test/raw_video_bsvd_c64_raw_gg.yml",
        help="Path to the test option YAML (should use RawVideoDataset style fields).",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=0,
        help=(
            "Center-crop a mosaic RAW patch of this size (in pixels on Bayer mosaic grid) "
            "before packing to 4ch. Use 0 for full-frame processing without cropping. "
            "Positive values must be even to preserve RGGB packing."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,      
        default=None,
        help="Override output directory (default: opt['path']['visualization']).",
    )
    parser.add_argument(
        "--save_suffix",
        type=str,
        default="_denoised.png",
        help="Output filename suffix.",
    )
    parser.add_argument(
        "--lq_suffix",
        type=str,
        default="_lq.png",
        help="Save corresponding LQ (noisy) RGB filename suffix.",
    )
    parser.add_argument(
        "--save_lq",
        action="store_true",
        default=False,
        help="Save corresponding LQ (noisy) RGB images.",
    )
    parser.add_argument(
        "--debug_stats",
        action="store_true",
        help="Print per-channel stats (min/max/mean, NaN/Inf) for LQ and prediction.",
    )
    args = parser.parse_args()

    runtime_root = osp.abspath(osp.dirname(__file__))
    opt, _ = parse_options(runtime_root, is_train=False, cmd=["-opt", args.opt])

    # Basic logging
    logger = get_root_logger()
    logger.info("Loaded options from %s", args.opt)

    # Grab dataset config (we won't construct dataset/dataloader)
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
    val_gain = float(dataset_opt.get("valrawgain", dataset_opt.get("raw_gain", 64.0)))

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

        # Center crop on Bayer mosaic. To preserve RGGB channel mapping,
        # crop top-left must be at even-even coordinates in original mosaic space.
        patch_y0 = (height - patch_size) // 2
        patch_x0 = (width - patch_size) // 2
        patch_y0 -= patch_y0 % 2
        patch_x0 -= patch_x0 % 2
        patch_y0 = max(0, patch_y0)
        patch_x0 = max(0, patch_x0)
    else:
        patch_y0 = patch_x0 = None

    # ISP for output (from opt if provided; otherwise use defaults)
    isp_r_gain = float(dataset_opt.get("isp_r_gain", 1 / 0.6015625))
    isp_b_gain = float(dataset_opt.get("isp_b_gain", 1 / 0.3818359))
    isp_gamma = float(dataset_opt.get("isp_gamma", 2.2))
    isp = ISP(r_gain=isp_r_gain, b_gain=isp_b_gain, gamma=isp_gamma).eval().cuda()

    # Output folder
    if args.output_dir is not None:
        out_root = args.output_dir
    else:
        out_root = f"results/test_gg{int(val_gain)}_rgb"
    out_root = _abspath_maybe(out_root, runtime_root)
    os.makedirs(out_root, exist_ok=True)

    # Build model (reuse existing BSVD/BSVDRaw + padding/crop/denoise_seq logic)
    model = build_model(opt)
    model_temporal = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    model_temporal.eval()
    model_temporal = model_temporal.cuda()
    device_gpu = next(model_temporal.parameters()).device

    # Scan scenes.
    # Supported folder structures:
    #  1) Multi-scene: <valsetdir>/<scene_name>/(<raw_subdir>/)*.raw
    #  2) Single-scene flat: <valsetdir>/(<raw_subdir>/)*.raw
    scene_dirs = sorted([p for p in glob.glob(osp.join(input_root, "*")) if osp.isdir(p)])
    if len(scene_dirs) == 0:
        # Fallback: treat input_root itself as one "scene" directory if it contains raw files.
        candidate_dirs = []
        if raw_subdir:
            candidate_dirs.append(osp.join(input_root, raw_subdir))
        candidate_dirs.append(input_root)
        has_raw = False
        for cand in candidate_dirs:
            raw_files = glob.glob(osp.join(cand, "*.raw")) + glob.glob(osp.join(cand, "*.RAW"))
            if len(raw_files) > 0:
                has_raw = True
                break
        if has_raw:
            scene_dirs = [input_root]
        else:
            raise FileNotFoundError(f"No scene subdirs (or raw files) found under: {input_root}")

    use_fp16 = bool(opt.get("val", {}).get("fp16", False))

    logger.info("Start processing %d scenes", len(scene_dirs))

    for scene_dir in scene_dirs:
        # If we are in the single-scene flat mode, use the folder name as scene_name.
        scene_name = osp.basename(scene_dir.rstrip("/"))
        # Some datasets store raw files under `scene_dir/<raw_subdir>/*.raw`,
        # while others store them directly under `scene_dir/*.raw`.
        candidate_dirs = []
        if raw_subdir:
            candidate_dirs.append(osp.join(scene_dir, raw_subdir))
        candidate_dirs.append(scene_dir)  # fallback: raw files directly under scene_dir

        raw_files = []
        for cand_dir in candidate_dirs:
            raw_files = glob.glob(osp.join(cand_dir, "*.raw")) + glob.glob(osp.join(cand_dir, "*.RAW"))
            if len(raw_files) > 0:
                raw_files = _sorted_by_number(raw_files)
                break
        if len(raw_files) == 0:
            logger.warning("Skip scene (no .raw found under candidates): %s", candidate_dirs)
            continue

        raw_files = raw_files[:num_validation_frames]
        logger.info("Processing scene=%s, frames=%d", scene_name, len(raw_files))

        out_scene_dir = osp.join(out_root, scene_name)
        os.makedirs(out_scene_dir, exist_ok=True)

        numframes = len(raw_files)
        if numframes == 0:
            continue

        # packed spatial sizes (full frame or center Bayer patch)
        if height % 2 != 0 or width % 2 != 0:
            raise ValueError(
                f"RAW H/W must be even for RGGB packing. Got height={height}, width={width}"
            )
        eff_height = patch_size if patch_size is not None else height
        eff_width = patch_size if patch_size is not None else width
        Hp = eff_height // 2
        Wp = eff_width // 2

        window_size = 4  # matches denoising_model.padding_input
        mod_pad_h = 0 if Hp % window_size == 0 else (window_size - Hp % window_size)
        mod_pad_w = 0 if Wp % window_size == 0 else (window_size - Wp % window_size)
        shift_num = int(getattr(model_temporal, "shift_num", 0))
        gain_scalar = val_gain / 100.0

        with torch.no_grad():
            model_temporal.reset()
            out_seq_len = 0  # mirrors out_seq length in bsvd_arch.py

            def _log_4ch_stats(tag: str, t4: torch.Tensor, stem: str):
                # t4: [4,Hp,Wp] or [4,H,W]
                if not args.debug_stats:
                    return
                if t4 is None:
                    logger.info("[%s] %s: None", tag, stem)
                    return
                if t4.dim() != 3 or t4.size(0) != 4:
                    logger.info("[%s] %s: unexpected shape=%s", tag, stem, tuple(t4.shape))
                    return
                stats = []
                for ci in range(4):
                    ch = t4[ci].float()
                    stats.append(
                        f"c{ci} min={ch.min().item():.4e} max={ch.max().item():.4e} mean={ch.mean().item():.4e} "
                        f"nan={torch.isnan(ch).float().mean().item():.2e} inf={torch.isinf(ch).float().mean().item():.2e}"
                    )
                logger.info("[%s] %s: %s", tag, stem, " | ".join(stats))

            def _assert_finite_4ch(tag: str, t4: torch.Tensor, stem: str):
                if t4 is None:
                    return
                bad = torch.isnan(t4).any() or torch.isinf(t4).any()
                if bad:
                    raise RuntimeError(f"{tag} has NaN/Inf at frame {stem}. shape={tuple(t4.shape)}")

            def save_if_needed(out_pred, out_seq_idx: int):
                """Save frame as soon as it becomes available (out_seq_idx >= shift_num)."""
                frame_out_idx = out_seq_idx - shift_num
                if frame_out_idx < 0 or frame_out_idx >= numframes:
                    return
                if out_pred is None:
                    raise RuntimeError(
                        f"Expected tensor output at out_seq_idx={out_seq_idx}, but got None."
                    )
                # out_pred: [1,4,Hpad,Wpad]
                out_crop = out_pred[0, :, :Hp, :Wp].detach()
                _assert_finite_4ch("pred_packed", out_crop, stem=str(frame_out_idx))
                _log_4ch_stats("pred_packed", out_crop, stem=str(frame_out_idx))
                fpath = raw_files[frame_out_idx]
                stem = osp.splitext(osp.basename(fpath))[0]
                rgb_u8 = packed_raw_to_rgb(out_crop, isp)
                bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
                out_path = osp.join(out_scene_dir, stem + args.save_suffix)
                ok = cv2.imwrite(out_path, bgr)
                if not ok:
                    logger.error("Failed to write: %s", out_path)
                # Explicitly drop GPU tensors early to reduce peak memory.
                del out_crop

            # 1) Feed input frames one by one (same order as streaming_forward in bsvd_arch.py)
            for frame_idx in tqdm(range(numframes), desc=f"scene {scene_name}", leave=False):
                fpath = raw_files[frame_idx]
                stem = osp.splitext(osp.basename(fpath))[0]

                raw_mosaic = _read_mosaic_raw(
                    fpath, height=height, width=width, dtype=np.dtype(raw_dtype)
                )  # [H,W]
                raw_mosaic = _normalize_raw(
                    raw_mosaic, black_level=blacklevel, white_level=white_level
                )  # [H,W] in [0,1]

                if patch_size is not None:
                    # Crop on the Bayer mosaic grid. Enforce that crop top-left is even-even
                    # (handled when computing patch_x0/patch_y0) so that RGGB packing stays valid.
                    raw_mosaic = raw_mosaic[
                        patch_y0 : patch_y0 + eff_height,
                        patch_x0 : patch_x0 + eff_width,
                    ]

                raw_mosaic_t = torch.from_numpy(raw_mosaic).float().unsqueeze(0)  # [1,H,W]
                packed_4ch = pack_rggb_to_4ch(raw_mosaic_t).squeeze(0)  # [4,Hp,Wp]
                x = packed_4ch.unsqueeze(0)  # [1,4,Hp,Wp]

                if mod_pad_h != 0 or mod_pad_w != 0:
                    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")

                x = x.to(device_gpu, non_blocking=True)
                g = torch.full((1, 1, 1, 1), fill_value=gain_scalar, device=device_gpu, dtype=x.dtype)

                if args.save_lq:
                    # Save LQ visualization (corresponds to the input raw frame).
                    # We save the padded crop-mapped region (Hp x Wp) to match denoised output size.
                    lq_crop = x[0, :, :Hp, :Wp].detach()
                    _assert_finite_4ch("lq_packed", lq_crop, stem=stem)
                    _log_4ch_stats("lq_packed", lq_crop, stem=stem)
                    rgb_u8_lq = packed_raw_to_rgb(lq_crop, isp)
                    bgr_lq = cv2.cvtColor(rgb_u8_lq, cv2.COLOR_RGB2BGR)
                    out_path_lq = osp.join(out_scene_dir, stem + args.lq_suffix)
                    ok_lq = cv2.imwrite(out_path_lq, bgr_lq)
                    if not ok_lq:
                        logger.error("Failed to write LQ: %s", out_path_lq)
                    del lq_crop

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(x, g)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)
                out_seq_idx = out_seq_len
                out_seq_len += 1
                save_if_needed(out_pred, out_seq_idx)
                del out_pred
                del x
                del g

            # 2) Flush pipeline: end_out + additional None until out_seq_len reaches shift_num + numframes
            while out_seq_len < (shift_num + numframes):
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(None, None)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)

                out_seq_idx = out_seq_len
                out_seq_len += 1
                save_if_needed(out_pred, out_seq_idx)
                del out_pred

            # Match `bsvd_arch.py::streaming_forward()` termination behavior:
            # it performs one extra `feedin_one_element(None)` that is not appended.
            # This helps drain internal `MemSkip` buffers; otherwise they may keep
            # references to GPU tensors and cause monotonically increasing memory.
            with torch.cuda.amp.autocast(enabled=use_fp16):
                _ = model_temporal.feedin_one_element(None, None)

            model_temporal.reset()
            torch.cuda.empty_cache()

    logger.info("All done. Output at: %s", out_root)


if __name__ == "__main__":
    main()

