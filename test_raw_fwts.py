"""FWTSInfer streaming inference on mosaic RAW folders (cf. test_raw.py + BSVDRaw)."""

import argparse
import glob
import os
import re
import sys
from os import path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from basicsr.models import build_model
from basicsr.utils import get_root_logger
from basicsr.utils.options import parse_options
from Experimental_root.data.isp import ISP
from Experimental_root.data.raw_video_dataset import (
    _normalize_raw,
    _read_mosaic_raw,
    pack_rggb_to_4ch,
)

# Ensure registries are populated (FWTSInfer + DenoisingModel).
import Experimental_root.archs.fwts_infer_arch  # noqa: F401
import Experimental_root.models.denoising_model  # noqa: F401


os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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


from Experimental_root.utils.flow_vis import flow_to_bgr


def print_flow_magnitude_stats(flow_2chw: torch.Tensor, prefix: str = "") -> None:
    """Print min/max/mean/p95/p99 of optical-flow magnitude (pixels)."""
    flow = flow_2chw.detach().float().cpu().numpy()
    flow = np.transpose(flow, (1, 2, 0))
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    head = f"{prefix} " if prefix else ""
    print(head + "flow magnitude min:", mag.min())
    print(head + "flow magnitude max:", mag.max())
    print(head + "flow magnitude mean:", mag.mean())
    print(head + "flow magnitude p95:", np.percentile(mag, 95))
    print(head + "flow magnitude p99:", np.percentile(mag, 99))


def main():
    parser = argparse.ArgumentParser(description="FWTSInfer causal streaming RAW denoising.")
    parser.add_argument(
        "-opt",
        "--opt",
        dest="opt",
        type=str,
        default="options/test/raw_video_fwts_c64_raw.yml",
        help="Test YAML with network_g.type=FWTSInfer.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=None,
        help="Center Bayer crop (even, 0=full frame). Default: test_raw_fwts.patch_size in YAML.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory. Default: test_raw_fwts.output_dir or path.visualization in YAML.",
    )
    parser.add_argument("--save_suffix", type=str, default=None)
    parser.add_argument("--lq_suffix", type=str, default=None)
    parser.add_argument(
        "--save_flow_vis",
        action="store_true",
        help="Save optical-flow color map (YAML: test_raw_fwts.save_flow_vis).",
    )
    parser.add_argument(
        "--flow_suffix",
        type=str,
        default=None,
        help="Filename suffix for flow vis. Default: test_raw_fwts.flow_suffix in YAML.",
    )
    args = parser.parse_args()

    runtime_root = osp.abspath(osp.dirname(__file__))
    # BasicSR parse_options() always parses sys.argv once; hide custom flags from it.
    argv_backup = sys.argv
    sys.argv = [argv_backup[0], "-opt", args.opt]
    try:
        opt, _ = parse_options(runtime_root, is_train=False)
    finally:
        sys.argv = argv_backup
    logger = get_root_logger()
    logger.info("Loaded options from %s", args.opt)

    if len(opt["datasets"]) == 0:
        raise ValueError("No datasets found in options.")
    dataset_opt = list(opt["datasets"].values())[0]
    test_opt = opt.get("test_raw_fwts", {})

    input_root = _abspath_maybe(dataset_opt["valsetdir"], runtime_root)
    raw_subdir = dataset_opt.get("raw_subdir", ".raw")
    raw_dtype = dataset_opt.get("raw_dtype", "uint16")
    height = int(dataset_opt["height"])
    width = int(dataset_opt["width"])
    white_level = float(dataset_opt.get("white_level", 65535.0))
    blacklevel = float(dataset_opt.get("blacklevel", dataset_opt.get("black_level", 0.0)))
    num_validation_frames = int(dataset_opt.get("num_validation_frames", 85))

    patch_size_cfg = int(test_opt.get("patch_size", 0))
    patch_size_val = patch_size_cfg if args.patch_size is None else int(args.patch_size)
    patch_size = None if patch_size_val == 0 else patch_size_val
    save_suffix = args.save_suffix or test_opt.get("save_suffix", "_denoised.png")
    lq_suffix = args.lq_suffix or test_opt.get("lq_suffix", "_lq.png")
    save_flow_vis = bool(test_opt.get("save_flow_vis", False))
    print_flow_stats = bool(test_opt.get("print_flow_stats", True))
    flow_mag_percentile = float(test_opt.get("flow_mag_percentile", 99))
    flow_suffix = test_opt.get("flow_suffix", "_flow.png")
    if args.save_flow_vis:
        save_flow_vis = True
    if args.flow_suffix is not None:
        flow_suffix = args.flow_suffix
    if patch_size is not None:
        if patch_size < 0 or patch_size % 2 != 0:
            raise ValueError(f"--patch_size must be a positive even int, got {patch_size}")
        if patch_size > height or patch_size > width:
            raise ValueError(f"--patch_size too large: {patch_size} vs ({height},{width})")
        patch_y0 = max(0, ((height - patch_size) // 2) // 2 * 2)
        patch_x0 = max(0, ((width - patch_size) // 2) // 2 * 2)
    else:
        patch_y0 = patch_x0 = None

    isp = ISP(
        r_gain=float(dataset_opt.get("isp_r_gain", 1 / 0.6015625)),
        b_gain=float(dataset_opt.get("isp_b_gain", 1 / 0.3818359)),
        gamma=float(dataset_opt.get("isp_gamma", 2.2)),
    ).eval().cuda()

    out_root = _abspath_maybe(
        args.output_dir
        or test_opt.get("output_dir")
        or opt.get("path", {}).get("visualization", "results/test_fwts_rxw"),
        runtime_root,
    )
    os.makedirs(out_root, exist_ok=True)

    model = build_model(opt)
    model_temporal = model.net_g_ema if hasattr(model, "net_g_ema") else model.net_g
    if model_temporal.__class__.__name__ != "FWTSInfer":
        logger.warning(
            "Expected FWTSInfer but got %s; script assumes feedin_one_element streaming API.",
            model_temporal.__class__.__name__,
        )
    model_temporal.eval().cuda()
    device_gpu = next(model_temporal.parameters()).device
    use_fp16 = bool(opt.get("val", {}).get("fp16", False))
    shift_num = int(getattr(model_temporal, "shift_num", 0))

    scene_dirs = sorted([p for p in glob.glob(osp.join(input_root, "*")) if osp.isdir(p)])
    if not scene_dirs:
        raise FileNotFoundError(f"No scene subdirs under: {input_root}")

    logger.info(
        "FWTSInfer streaming: scenes=%d, shift_num=%d, save_flow_vis=%s, flow_mag_p%d",
        len(scene_dirs),
        shift_num,
        save_flow_vis,
        int(flow_mag_percentile),
    )

    for scene_dir in scene_dirs:
        scene_name = osp.basename(scene_dir)
        candidate_dirs = []
        if raw_subdir:
            candidate_dirs.append(osp.join(scene_dir, raw_subdir))
        candidate_dirs.append(scene_dir)

        raw_files = []
        for cand_dir in candidate_dirs:
            raw_files = glob.glob(osp.join(cand_dir, "*.raw")) + glob.glob(osp.join(cand_dir, "*.RAW"))
            if raw_files:
                raw_files = _sorted_by_number(raw_files)
                break
        if not raw_files:
            logger.warning("Skip scene (no .raw): %s", candidate_dirs)
            continue

        raw_files = raw_files[:num_validation_frames]
        numframes = len(raw_files)
        logger.info("scene=%s frames=%d", scene_name, numframes)

        out_scene_dir = osp.join(out_root, scene_name)
        os.makedirs(out_scene_dir, exist_ok=True)

        eff_height = patch_size if patch_size is not None else height
        eff_width = patch_size if patch_size is not None else width
        Hp, Wp = eff_height // 2, eff_width // 2
        window_size = 4
        mod_pad_h = 0 if Hp % window_size == 0 else (window_size - Hp % window_size)
        mod_pad_w = 0 if Wp % window_size == 0 else (window_size - Wp % window_size)

        with torch.no_grad():
            model_temporal.reset()
            out_seq_len = 0

            def save_if_needed(out_pred, out_seq_idx: int):
                frame_out_idx = out_seq_idx - shift_num
                if frame_out_idx < 0 or frame_out_idx >= numframes or out_pred is None:
                    return
                out_crop = out_pred[0, :, :Hp, :Wp].detach()
                stem = osp.splitext(osp.basename(raw_files[frame_out_idx]))[0]
                rgb_u8 = packed_raw_to_rgb(out_crop, isp)
                bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
                out_path = osp.join(out_scene_dir, stem + save_suffix)
                if not cv2.imwrite(out_path, bgr):
                    logger.error("Failed to write: %s", out_path)

            for frame_idx in tqdm(range(numframes), desc=f"scene {scene_name}", leave=False):
                fpath = raw_files[frame_idx]
                stem = osp.splitext(osp.basename(fpath))[0]

                raw_mosaic = _normalize_raw(
                    _read_mosaic_raw(fpath, height=height, width=width, dtype=np.dtype(raw_dtype)),
                    black_level=blacklevel,
                    white_level=white_level,
                )
                if patch_size is not None:
                    raw_mosaic = raw_mosaic[
                        patch_y0 : patch_y0 + eff_height,
                        patch_x0 : patch_x0 + eff_width,
                    ]

                raw_mosaic_t = torch.from_numpy(raw_mosaic).float().unsqueeze(0)  # [1,H,W]
                packed_4ch = pack_rggb_to_4ch(raw_mosaic_t).squeeze(0)  # [4,Hp,Wp]
                x = packed_4ch.unsqueeze(0)  # [1,4,Hp,Wp]
                if mod_pad_h or mod_pad_w:
                    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")
                x = x.to(device_gpu, non_blocking=True)

                lq_crop = x[0, :, :Hp, :Wp].detach()
                bgr_lq = cv2.cvtColor(packed_raw_to_rgb(lq_crop, isp), cv2.COLOR_RGB2BGR)
                cv2.imwrite(osp.join(out_scene_dir, stem + lq_suffix), bgr_lq)

                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(x)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)

                save_if_needed(out_pred, out_seq_len)

                flow_t = getattr(model_temporal, "last_flow", None)
                if flow_t is not None:
                    flow_crop = flow_t[0, :, :Hp, :Wp].detach()
                    if print_flow_stats:
                        print_flow_magnitude_stats(
                            flow_crop, prefix=f"[{scene_name}/{stem}]"
                        )
                        flow_np = flow_crop.float().cpu().numpy()
                        mag = np.sqrt(flow_np[0] ** 2 + flow_np[1] ** 2)
                        clip_p = float(np.percentile(mag, flow_mag_percentile))
                        print(
                            f"[{scene_name}/{stem}] flow vis clip (p{int(flow_mag_percentile)}):",
                            clip_p,
                        )
                    if save_flow_vis:
                        bgr_flow = flow_to_bgr(
                            flow_crop, mag_percentile=flow_mag_percentile
                        )
                        flow_path = osp.join(out_scene_dir, stem + flow_suffix)
                        if not cv2.imwrite(flow_path, bgr_flow):
                            logger.error("Failed to write flow vis: %s", flow_path)

                out_seq_len += 1

            while out_seq_len < shift_num + numframes:
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    out_pred = model_temporal.feedin_one_element(None)
                    if out_pred is not None:
                        out_pred = torch.clamp(out_pred, 0.0, 1.0)
                save_if_needed(out_pred, out_seq_len)
                out_seq_len += 1

            model_temporal.reset()
            torch.cuda.empty_cache()

    logger.info("Done. Output: %s", out_root)


if __name__ == "__main__":
    main()
