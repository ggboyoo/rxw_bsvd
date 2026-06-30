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
from Experimental_root.data.isp import ISP, simulate_noise_map
from Experimental_root.data.raw_video_dataset import (
    pack_rggb_to_4ch,
    _read_mosaic_raw,
    _normalize_raw,
)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# Ensure BasicSR registries are populated.
# `build_model()` uses `MODEL_REGISTRY` and `build_network()` uses `ARCH_REGISTRY`,
# but BasicSR only auto-scans its own `basicsr/*` folders. Import our modules explicitly.
import Experimental_root.models.denoising_model  # noqa: F401
import Experimental_root.archs.bsvd_arch  # noqa: F401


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

    rgb = isp(raw)[0].clamp(0, 1)  # [3,H,W] in [0,1]
    rgb_u8 = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)  # RGB
    return rgb_u8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-opt",
        "--opt",
        dest="opt",
        type=str,
        default="options/test/raw_video_bsvd_c64_raw_val.yml",
        help="Path to the test option YAML (should use RawVideoDataset style fields).",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=2048,
        help=(
            "Center-crop a mosaic RAW patch of this size (in pixels on Bayer mosaic grid) "
            "before packing to 4ch. Must be even to preserve RGGB packing."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/test_raw_val",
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
        "--raw_gain",
        type=float,
        default=64,
        help="Gain used by simulate_noise_map (default: dataset valrawgain/raw_gain).",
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
    npy_subdir = dataset_opt.get("npy_subdir", "")
    num_validation_frames = int(dataset_opt.get("num_validation_frames", 85))
    raw_gain = float(
        args.raw_gain if args.raw_gain is not None
        else dataset_opt.get("valrawgain", dataset_opt.get("raw_gain", 64.0))
    )

    patch_size = args.patch_size

    # ISP for output (from opt if provided; otherwise use defaults)
    isp_r_gain = float(dataset_opt.get("isp_r_gain", 1 / 0.6015625))
    isp_b_gain = float(dataset_opt.get("isp_b_gain", 1 / 0.3818359))
    isp_gamma = float(dataset_opt.get("isp_gamma", 2.2))
    isp = ISP(r_gain=isp_r_gain, b_gain=isp_b_gain, gamma=isp_gamma).eval().cuda()

    # Output folder
    out_root = args.output_dir if args.output_dir is not None else opt["path"]["visualization"]
    out_root = _abspath_maybe(out_root, runtime_root)
    os.makedirs(out_root, exist_ok=True)

    # Build model (reuse existing BSVD/BSVDRaw + padding/crop/denoise_seq logic)
    model = build_model(opt)
    model_temporal = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    model_temporal.eval()
    model_temporal = model_temporal.cuda()
    device_gpu = next(model_temporal.parameters()).device

    # Scan scenes:
    # 1) If input_root has npy directly, treat as one scene.
    # 2) Otherwise use subdirectories as scenes.
    root_npy = _sorted_by_number(glob.glob(osp.join(input_root, "*.npy")))
    if len(root_npy) > 0:
        scene_dirs = [input_root]
    else:
        scene_dirs = sorted([p for p in glob.glob(osp.join(input_root, "*")) if osp.isdir(p)])
    if len(scene_dirs) == 0:
        raise FileNotFoundError(f"No npy scenes found under: {input_root}")

    use_fp16 = bool(opt.get("val", {}).get("fp16", False))

    logger.info("Start processing %d scenes", len(scene_dirs))

    for scene_dir in scene_dirs:
        scene_name = osp.basename(scene_dir)
        # Some datasets store npy files under `scene_dir/<npy_subdir>/*.npy`,
        # while others store them directly under `scene_dir/*.npy`.
        candidate_dirs = []
        if npy_subdir:
            candidate_dirs.append(osp.join(scene_dir, npy_subdir))
        candidate_dirs.append(scene_dir)  # fallback: npy files directly under scene_dir

        raw_files = []
        for cand_dir in candidate_dirs:
            raw_files = glob.glob(osp.join(cand_dir, "*.npy"))
            if len(raw_files) > 0:
                raw_files = _sorted_by_number(raw_files)
                break
        if len(raw_files) == 0:
            logger.warning("Skip scene (no .npy found under candidates): %s", candidate_dirs)
            continue

        raw_files = raw_files[:num_validation_frames]
        logger.info("Processing scene=%s, frames=%d", scene_name, len(raw_files))

        out_scene_dir = osp.join(out_root, scene_name)
        os.makedirs(out_scene_dir, exist_ok=True)

        numframes = len(raw_files)
        if numframes == 0:
            continue

        # infer H/W from first npy frame (already normalized raw mosaic [H,W]).
        first_mosaic = np.load(raw_files[0]).astype(np.float32)
        if first_mosaic.ndim != 2:
            raise ValueError(f"Expected npy raw mosaic [H,W], got shape={first_mosaic.shape} at {raw_files[0]}")
        height, width = first_mosaic.shape

        if patch_size is not None:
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

        with torch.no_grad():
            model_temporal.reset()
            out_seq_len = 0  # mirrors out_seq length in bsvd_arch.py

            def save_if_needed(out_pred, out_seq_idx: int):
                """Save frame as soon as it becomes available (out_seq_idx >= shift_num)."""
                nonlocal out_seq_len
                frame_out_idx = out_seq_idx - shift_num
                if frame_out_idx < 0 or frame_out_idx >= numframes:
                    return
                if out_pred is None:
                    raise RuntimeError(
                        f"Expected tensor output at out_seq_idx={out_seq_idx}, but got None."
                    )
                # out_pred: [1,4,Hpad,Wpad]
                out_crop = out_pred[0, :, :Hp, :Wp].detach()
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

                # npy is already normalized in [0,1]
                raw_mosaic = np.load(fpath).astype(np.float32)
                raw_mosaic = np.clip(raw_mosaic, 0.0, 1.0)

                if patch_size is not None:
                    # Crop on the Bayer mosaic grid. Enforce that crop top-left is even-even
                    # (handled when computing patch_x0/patch_y0) so that RGGB packing stays valid.
                    raw_mosaic = raw_mosaic[
                        patch_y0 : patch_y0 + eff_height,
                        patch_x0 : patch_x0 + eff_width,
                    ]

                # Add synthetic noise using the same simulator as dataset pipeline.
                raw_clean_t = torch.from_numpy(raw_mosaic).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
                noisy_t, _, _, _ = simulate_noise_map(raw_clean_t, raw_gain)
                noisy_mosaic = noisy_t[0, 0].cpu().numpy().astype(np.float32)

                raw_mosaic_t = torch.from_numpy(noisy_mosaic).float().unsqueeze(0)  # [1,H,W]
                packed_4ch = pack_rggb_to_4ch(raw_mosaic_t).squeeze(0)  # [4,Hp,Wp]
                x = packed_4ch.unsqueeze(0)  # [1,4,Hp,Wp]

                if mod_pad_h != 0 or mod_pad_w != 0:
                    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")

                x = x.to(device_gpu, non_blocking=True)

                # Save LQ visualization (corresponds to the input raw frame).
                # We save the padded crop-mapped region (Hp x Wp) to match denoised output size.
                lq_crop = x[0, :, :Hp, :Wp].detach()
                rgb_u8_lq = packed_raw_to_rgb(lq_crop, isp)
                bgr_lq = cv2.cvtColor(rgb_u8_lq, cv2.COLOR_RGB2BGR)
                out_path_lq = osp.join(out_scene_dir, stem + args.lq_suffix)
                ok_lq = cv2.imwrite(out_path_lq, bgr_lq)
                if not ok_lq:
                    logger.error("Failed to write LQ: %s", out_path_lq)
                del lq_crop

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(x)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)
                out_seq_idx = out_seq_len
                out_seq_len += 1
                save_if_needed(out_pred, out_seq_idx)
                del out_pred
                del x

            # 2) Flush pipeline: end_out + additional None until out_seq_len reaches shift_num + numframes
            while out_seq_len < (shift_num + numframes):
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(None)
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
                _ = model_temporal.feedin_one_element(None)

            model_temporal.reset()
            torch.cuda.empty_cache()

    logger.info("All done. Output at: %s", out_root)


if __name__ == "__main__":
    main()

