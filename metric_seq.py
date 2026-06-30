#!/usr/bin/env python3
"""Compute PSNR / SSIM / LPIPS for a visualization image sequence (pred vs gt).

Expects BasicSR-style filenames in one folder, e.g.:
  00000001_bsvd_c64_onlypast_toFutureOnly.png
  00000001_bsvd_c64_onlypast_toFutureOnly_gt.png
  00000001_bsvd_c64_onlypast_toFutureOnly_lq.png  (ignored)

Example:
  python Experimental_root/scripts/metric_seq.py \\
    experiments/bsvd_c64_onlypast_toFutureOnly/visualization/rxw001/001_frames

  python Experimental_root/scripts/metric_seq.py \\
    --folder experiments/bsvd_c64_onlypast_toFutureOnly_resume/visualization/rxw001/001_frames \\
    --csv metrics_001_frames.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from os import path as osp
from typing import List, Optional, Tuple

import cv2
import numpy as np

# BasicSR on path (repo layout: BSVD/BasicSR)
_SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
_REPO_ROOT = osp.abspath(osp.join(_SCRIPT_DIR, osp.pardir, osp.pardir))
_BSR_ROOT = osp.join(_REPO_ROOT, 'BasicSR')
if osp.isdir(_BSR_ROOT) and _BSR_ROOT not in sys.path:
    sys.path.insert(0, _BSR_ROOT)

from basicsr.metrics import calculate_psnr, calculate_ssim  # noqa: E402
from basicsr.utils.matlab_functions import bgr2ycbcr  # noqa: E402

try:
    import torch
    import lpips
    from torchvision.transforms.functional import normalize
    from basicsr.utils import img2tensor

    _HAS_LPIPS = True
except ImportError:
    _HAS_LPIPS = False


def _list_gt_images(folder: str) -> List[str]:
    exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    paths = []
    for name in sorted(os.listdir(folder)):
        base, ext = osp.splitext(name)
        if ext.lower() not in exts:
            continue
        if base.endswith('_gt'):
            paths.append(osp.join(folder, name))
    return paths


def _pred_path_from_gt(gt_path: str) -> str:
    base, ext = osp.splitext(gt_path)
    if not base.endswith('_gt'):
        raise ValueError(f'Not a *_gt image: {gt_path}')
    return base[:-3] + ext  # strip trailing '_gt'


def find_pred_gt_pairs(
    folder: str,
    pred_dir: Optional[str] = None,
    gt_dir: Optional[str] = None,
) -> List[Tuple[str, str, str]]:
    """Return list of (frame_id, pred_path, gt_path)."""
    pred_dir = pred_dir or folder
    gt_dir = gt_dir or folder
    pairs: List[Tuple[str, str, str]] = []

    if pred_dir == gt_dir:
        for gt_path in _list_gt_images(gt_dir):
            pred_path = _pred_path_from_gt(gt_path)
            if not osp.isfile(pred_path):
                print(f'[warn] skip (no pred): {gt_path}')
                continue
            frame_id = osp.splitext(osp.basename(gt_path))[0][:-3]  # drop _gt
            pairs.append((frame_id, pred_path, gt_path))
    else:
        for gt_path in _list_gt_images(gt_dir):
            name = osp.basename(gt_path)
            pred_path = osp.join(pred_dir, name.replace('_gt.', '.'))
            if not osp.isfile(pred_path):
                base, ext = osp.splitext(name)
                pred_path = osp.join(pred_dir, base.replace('_gt', '') + ext)
            if not osp.isfile(pred_path):
                print(f'[warn] skip (no pred): {gt_path}')
                continue
            frame_id = osp.splitext(name)[0][:-3]
            pairs.append((frame_id, pred_path, gt_path))

    if not pairs:
        raise FileNotFoundError(
            f'No pred/gt pairs under folder={folder!r} (pred_dir={pred_dir!r}, gt_dir={gt_dir!r}). '
            'Need files like 00000000_<exp_name>.png and 00000000_<exp_name>_gt.png.'
        )
    return pairs


def _read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f'Failed to read image: {path}')
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return img.astype(np.float32) / 255.0


def _prepare_for_metrics(
    img_gt: np.ndarray,
    img_pred: np.ndarray,
    crop_border: int,
    test_y_channel: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    if img_gt.shape != img_pred.shape:
        raise ValueError(
            f'Shape mismatch: pred {img_pred.shape} vs gt {img_gt.shape} '
            f'({osp.basename(img_pred)} vs {osp.basename(img_gt)})'
        )
    if test_y_channel and img_gt.ndim == 3 and img_gt.shape[2] == 3:
        img_gt = bgr2ycbcr(img_gt, y_only=True)
        img_pred = bgr2ycbcr(img_pred, y_only=True)
    return img_gt, img_pred


def _compute_psnr_ssim(
    img_gt: np.ndarray,
    img_pred: np.ndarray,
    crop_border: int,
) -> Tuple[float, float]:
    gt255 = img_gt * 255.0
    pred255 = img_pred * 255.0
    psnr = calculate_psnr(gt255, pred255, crop_border=crop_border, input_order='HWC')
    ssim = calculate_ssim(gt255, pred255, crop_border=crop_border, input_order='HWC')
    return float(psnr), float(ssim)


class LpipsCalculator:
    def __init__(self, device: str):
        if not _HAS_LPIPS:
            raise RuntimeError('lpips is not installed. Run: pip install lpips')
        self.device = torch.device(device)
        self.loss_fn = lpips.LPIPS(net='vgg').to(self.device)
        self.loss_fn.eval()
        self.mean = [0.5, 0.5, 0.5]
        self.std = [0.5, 0.5, 0.5]

    @torch.no_grad()
    def __call__(self, img_gt: np.ndarray, img_pred: np.ndarray) -> float:
        t_gt, t_pred = img2tensor([img_gt, img_pred], bgr2rgb=True, float32=True)
        normalize(t_gt, self.mean, self.std, inplace=True)
        normalize(t_pred, self.mean, self.std, inplace=True)
        val = self.loss_fn(
            t_pred.unsqueeze(0).to(self.device),
            t_gt.unsqueeze(0).to(self.device),
        )
        return float(val.item())


def run_metrics(
    folder: str,
    pred_dir: Optional[str] = None,
    gt_dir: Optional[str] = None,
    crop_border: int = 0,
    test_y_channel: bool = False,
    device: str = 'cuda',
    skip_lpips: bool = False,
    csv_path: Optional[str] = None,
) -> List[dict]:
    pairs = find_pred_gt_pairs(folder, pred_dir=pred_dir, gt_dir=gt_dir)
    lpips_fn: Optional[LpipsCalculator] = None
    if not skip_lpips:
        if not _HAS_LPIPS:
            print('[warn] lpips not available; skipping LPIPS. Install: pip install lpips')
        else:
            if device == 'cuda' and not torch.cuda.is_available():
                print('[warn] CUDA unavailable; LPIPS on CPU')
                device = 'cpu'
            lpips_fn = LpipsCalculator(device)

    rows: List[dict] = []
    psnr_all, ssim_all, lpips_all = [], [], []

    ch_msg = 'Y channel' if test_y_channel else 'RGB'
    print(f'Folder: {osp.abspath(folder)}')
    print(f'Pairs: {len(pairs)} | crop_border={crop_border} | {ch_msg}')
    print('-' * 88)
    print(f'{"#":>4}  {"frame_id":<40}  {"PSNR":>10}  {"SSIM":>10}  {"LPIPS":>10}')
    print('-' * 88)

    for i, (frame_id, pred_path, gt_path) in enumerate(pairs):
        img_gt = _read_image(gt_path)
        img_pred = _read_image(pred_path)
        img_gt, img_pred = _prepare_for_metrics(
            img_gt, img_pred, crop_border=crop_border, test_y_channel=test_y_channel
        )
        psnr, ssim = _compute_psnr_ssim(img_gt, img_pred, crop_border=crop_border)
        lpips_val = float('nan')
        if lpips_fn is not None:
            img_gt_rgb = _read_image(gt_path)
            img_pred_rgb = _read_image(pred_path)
            lpips_val = lpips_fn(img_gt_rgb, img_pred_rgb)

        row = {
            'index': i + 1,
            'frame_id': frame_id,
            'pred': osp.basename(pred_path),
            'gt': osp.basename(gt_path),
            'psnr': psnr,
            'ssim': ssim,
            'lpips': lpips_val,
        }
        rows.append(row)
        psnr_all.append(psnr)
        ssim_all.append(ssim)
        if not np.isnan(lpips_val):
            lpips_all.append(lpips_val)

        lpips_str = f'{lpips_val:10.6f}' if not np.isnan(lpips_val) else f'{"N/A":>10}'
        print(f'{i + 1:4d}  {frame_id:<40}  {psnr:10.4f}  {ssim:10.6f}  {lpips_str}')

    print('-' * 88)
    print(f'Mean PSNR : {np.mean(psnr_all):.6f} dB  (n={len(psnr_all)})')
    print(f'Mean SSIM : {np.mean(ssim_all):.6f}')
    if lpips_all:
        print(f'Mean LPIPS: {np.mean(lpips_all):.6f}')
    else:
        print('Mean LPIPS: (skipped)')

    if csv_path:
        csv_path = osp.abspath(csv_path)
        os.makedirs(osp.dirname(csv_path) or '.', exist_ok=True)
        fieldnames = ['index', 'frame_id', 'pred', 'gt', 'psnr', 'ssim', 'lpips']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
            w.writerow({
                'index': 'mean',
                'frame_id': '',
                'pred': '',
                'gt': '',
                'psnr': np.mean(psnr_all),
                'ssim': np.mean(ssim_all),
                'lpips': np.mean(lpips_all) if lpips_all else '',
            })
        print(f'CSV saved: {csv_path}')

    return rows


def parse_args():
    p = argparse.ArgumentParser(
        description='Per-frame PSNR/SSIM/LPIPS for visualization sequences (pred vs *_gt.png).',
    )
    p.add_argument(
        '--folder',
        type=str,
        default='experiments/bsvd_c64_onlypast_warm/visualization/rxw001_warm/001_frames',
        help='Directory with paired pred (*.png) and gt (*_gt.png) images.',
    )
    p.add_argument(
        '--pred_dir',
        type=str,
        default=None,
        help='Optional separate pred folder (default: same as folder).',
    )
    p.add_argument(
        '--gt_dir',
        type=str,
        default=None,
        help='Optional separate gt folder (default: same as folder).',
    )
    p.add_argument('--crop_border', type=int, default=0, help='Crop border per side for PSNR/SSIM.')
    p.add_argument(
        '--test_y_channel',
        action='store_true',
        help='Evaluate on Y channel (Matlab YCbCr) for PSNR/SSIM.',
    )
    p.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device for LPIPS.',
    )
    p.add_argument('--skip_lpips', action='store_true', help='Skip LPIPS even if lpips is installed.')
    p.add_argument(
        '--csv',
        type=str,
        default=None,
        help='Save per-frame metrics to CSV (appends a mean row).',
    )
    return p.parse_args()


def main():
    args = parse_args()
    folder = osp.abspath(args.folder)
    if not osp.isdir(folder):
        raise FileNotFoundError(f'Folder not found: {folder}')

    csv_path = args.csv
    if csv_path is None:
        csv_path = osp.join(folder, 'metrics_seq.csv')

    run_metrics(
        folder=folder,
        pred_dir=args.pred_dir,
        gt_dir=args.gt_dir,
        crop_border=args.crop_border,
        test_y_channel=args.test_y_channel,
        device=args.device,
        skip_lpips=args.skip_lpips,
        csv_path=csv_path,
    )


if __name__ == '__main__':
    main()
