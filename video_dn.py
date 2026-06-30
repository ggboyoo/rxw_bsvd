#!/usr/bin/env python3
"""BSVD：从 YAML 读取 network_g 与权重路径，对 RGB 视频或图片去噪（无 WB gain）。"""

import argparse
import copy
import os
import subprocess
from os import path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from basicsr.models import build_model
from basicsr.utils import get_root_logger

import Experimental_root.archs  # noqa: F401
import Experimental_root.models.denoising_model  # noqa: F401

from Experimental_root.data.isp import InvISP, isp_tensor
from Experimental_root.data.video_dali_dataset import pack_raw_to_4ch
from Experimental_root.models.validation_seq_infer import denoise_seq

# 无 WB gain：InvISP / isp_tensor 使用 r_gain=b_gain=1.0；gamma 仅作标准逆伽马/伽马链路
_ISP_R = 1.0
_ISP_B = 1.0
_ISP_GAMMA = 2.2

VIDEO_EXTS = {
    '.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.flv', '.wmv',
    '.MP4', '.AVI', '.MOV', '.MKV', '.WEBM', '.M4V', '.FLV', '.WMV',
}
IMAGE_EXTS = {
    '.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp',
    '.PNG', '.JPG', '.JPEG', '.BMP', '.TIF', '.TIFF', '.WEBP',
}

FOURCC_MAP = {
    '.mp4': 'mp4v',
    '.m4v': 'mp4v',
    '.mov': 'mp4v',
    '.avi': 'XVID',
    '.mkv': 'XVID',
    '.webm': 'VP80',
    '.wmv': 'WMV2',
    '.flv': 'FLV1',
}


def _abspath_maybe(p, runtime_root):
    if p is None:
        return None
    if isinstance(p, str) and p.strip() in ('~', 'None', 'none', ''):
        return None
    return p if osp.isabs(p) else osp.abspath(osp.join(runtime_root, p))


def _is_blank_ckpt(v):
    return v is None or v is False or (isinstance(v, str) and v.strip() in ('~', 'None', 'none', ''))


def _ckpt_is_legacy_bsvd_pretrained(ckpt_path):
    """params 里若为 base_model.nets_list.*，与当前 BSVD 的 temp1/temp2 键名不同，须走 BSVD.load 映射。"""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('params')
    if not isinstance(state, dict) or not state:
        return False
    for k in state:
        ks = k[7:] if isinstance(k, str) and k.startswith('module.') else k
        if isinstance(ks, str) and 'base_model.nets_list' in ks:
            return True
    return False


def load_inference_opt(opt_path, runtime_root):
    """仅使用 YAML 中的 model_type、network_g、path（权重与 strict_load）、val。"""
    with open(opt_path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)

    path_raw = raw.get('path') or {}
    network_g = copy.deepcopy(raw['network_g'])

    ckpt = path_raw.get('pretrain_network_g')
    if _is_blank_ckpt(ckpt):
        ckpt = raw['network_g'].get('pretrain_ckpt')
    if _is_blank_ckpt(ckpt):
        raise ValueError(
            'YAML 中未指定权重：请在 path.pretrain_network_g 或 network_g.pretrain_ckpt 中设置 .pth 路径。',
        )
    ckpt_abs = _abspath_maybe(ckpt, runtime_root)
    if not osp.isfile(ckpt_abs):
        raise FileNotFoundError(f'权重文件不存在: {ckpt_abs}')

    # 官方/旧版权重：BSVD.__init__ 里 self.load(pretrain_ckpt)；训练保存的 net_g：DenoisingModel.load_network
    if _ckpt_is_legacy_bsvd_pretrained(ckpt_abs):
        network_g['pretrain_ckpt'] = ckpt_abs
        pretrain_network_g = None
    else:
        network_g['pretrain_ckpt'] = None
        pretrain_network_g = ckpt_abs

    param_key_g = path_raw.get('param_key_g', 'params')
    if param_key_g == 'None':
        param_key_g = None

    opt = {
        'model_type': raw['model_type'],
        'name': raw.get('name', 'inference'),
        'num_gpu': raw.get('num_gpu', 1),
        'manual_seed': raw.get('manual_seed', 10),
        'is_train': False,
        'dist': False,
        'network_g': network_g,
        'path': {
            'pretrain_network_g': pretrain_network_g,
            'strict_load_g': path_raw.get('strict_load_g', True),
            'param_key_g': param_key_g,
        },
        'val': copy.deepcopy(raw.get('val') or {}),
    }
    return opt


def collect_inputs(path):
    path = osp.abspath(path)
    if osp.isfile(path):
        ext = osp.splitext(path)[1]
        if ext in IMAGE_EXTS:
            return [('image', path)]
        if ext in VIDEO_EXTS:
            return [('video', path)]
        raise ValueError(f'不支持的文件类型: {path}')

    if not osp.isdir(path):
        raise FileNotFoundError(f'输入路径不存在: {path}')

    items = []
    for root, _, files in os.walk(path):
        for name in sorted(files):
            ext = osp.splitext(name)[1]
            p = osp.join(root, name)
            if ext in IMAGE_EXTS:
                items.append(('image', p))
            elif ext in VIDEO_EXTS:
                items.append(('video', p))
    if not items:
        raise FileNotFoundError(f'目录下无支持的图片或视频: {path}')
    return items


def read_video(path, max_frames=0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f'无法打开视频: {path}')

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and fps > 1e-3 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()

    if len(frames) == 0:
        raise ValueError(f'视频无有效帧: {path}')
    return frames, fps, width, height


def read_image_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f'无法读取图片: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pad_sequence(lq, window_size=4):
    """lq: [F,C,H,W]，空间与时间维 mirror pad。"""
    _, _, h, w = lq.shape
    mod_pad_h = 0 if h % window_size == 0 else window_size - h % window_size
    mod_pad_w = 0 if w % window_size == 0 else window_size - w % window_size
    padding_list = [0, mod_pad_w, 0, mod_pad_h, 0, 0]

    padded = F.pad(lq, padding_list[0:4], 'reflect')
    padded = padded.permute(1, 2, 3, 0)
    padded = F.pad(padded, [padding_list[4], padding_list[5], 0, 0], 'reflect')
    padded = padded.permute(3, 0, 1, 2)
    return padded, padding_list


def crop_sequence(output, padding_list):
    pad_w1, pad_w2, pad_h1, pad_h2, temp_pad1, temp_pad2 = padding_list
    f, _, h, w = output.shape
    return output[temp_pad1:f - temp_pad2, :, pad_h1:h - pad_h2, pad_w1:w - pad_w2]


def packed_4ch_to_rgb(packed):
    """packed: [4,Hp,Wp] -> [H,W,3] uint8"""
    _, hp, wp = packed.shape
    h, w = hp * 2, wp * 2
    raw = torch.zeros((1, 1, h, w), dtype=packed.dtype, device=packed.device)
    raw[0, 0, 0::2, 0::2] = packed[0]
    raw[0, 0, 0::2, 1::2] = packed[1]
    raw[0, 0, 1::2, 0::2] = packed[2]
    raw[0, 0, 1::2, 1::2] = packed[3]
    rgb = isp_tensor(raw, r_gain=_ISP_R, b_gain=_ISP_B, gamma=_ISP_GAMMA)[0]
    rgb_u8 = (rgb.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return rgb_u8


@torch.no_grad()
def denoise_rgb_frames(frames_rgb, model, val_opt, inv_isp, device):
    """RGB uint8 帧列表 -> 去噪后 RGB uint8 帧列表。"""
    num_frames = len(frames_rgb)
    h0, w0 = frames_rgb[0].shape[:2]
    h_even, w_even = h0 - h0 % 2, w0 - w0 % 2
    if h_even == 0 or w_even == 0:
        raise ValueError(f'无效分辨率: {w0}x{h0}')

    arr = np.stack([f[:h_even, :w_even] for f in frames_rgb], axis=0)
    rgb = torch.from_numpy(arr).float().permute(0, 3, 1, 2).to(device) / 255.0

    raw = inv_isp(rgb)
    lq = pack_raw_to_4ch(raw)

    padded_lq, padding_list = pad_sequence(lq)
    use_fp16 = bool(val_opt.get('fp16', False)) and device.type == 'cuda'
    with torch.cuda.amp.autocast(enabled=use_fp16):
        denoised = denoise_seq(
            padded_lq,
            None,
            val_opt['temp_psz'],
            model,
            future_buffer_len=val_opt.get('future_buffer_len', 0),
        )
    denoised = crop_sequence(denoised, padding_list)
    denoised = torch.clamp(denoised, 0.0, 1.0)

    out_frames = [packed_4ch_to_rgb(denoised[i]) for i in range(denoised.shape[0])]

    if h_even != h0 or w_even != w0:
        out_frames = [
            cv2.resize(f, (w0, h0), interpolation=cv2.INTER_LINEAR) for f in out_frames
        ]

    if len(out_frames) != num_frames:
        raise RuntimeError(f'帧数不一致: in={num_frames}, out={len(out_frames)}')
    return out_frames


def _write_video_opencv(path, frames_rgb, fps, size_wh):
    w, h = size_wh
    ext = osp.splitext(path)[1].lower()
    fourcc_str = FOURCC_MAP.get(ext, 'mp4v')
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        return False

    for rgb in frames_rgb:
        if rgb.shape[1] != w or rgb.shape[0] != h:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    return osp.isfile(path) and osp.getsize(path) > 0


def _write_video_ffmpeg(path, frames_rgb, fps, size_wh):
    w, h = size_wh
    ext = osp.splitext(path)[1].lower()
    if ext in ('.webm',):
        codec, pix_fmt = 'libvpx-vp9', 'yuv420p'
    elif ext in ('.mp4', '.m4v', '.mov', '.mkv'):
        codec, pix_fmt = 'libx264', 'yuv420p'
    else:
        codec, pix_fmt = 'mpeg4', 'yuv420p'

    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps),
        '-i', '-', '-an', '-c:v', codec, '-pix_fmt', pix_fmt, path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for rgb in frames_rgb:
            if rgb.shape[1] != w or rgb.shape[0] != h:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f'ffmpeg 写视频失败 (exit={ret}): {path}')


def write_video(path, frames_rgb, fps, size_wh):
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    if _write_video_opencv(path, frames_rgb, fps, size_wh):
        return
    _write_video_ffmpeg(path, frames_rgb, fps, size_wh)


def write_image_rgb(path, rgb_uint8):
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))


def default_output_path(input_path, output_dir=None):
    folder, name = osp.split(input_path)
    stem, ext = osp.splitext(name)
    out_name = f'{stem}_denoised{ext}'
    if output_dir:
        return osp.join(osp.abspath(output_dir), out_name)
    return osp.join(folder, out_name)


def process_one_video(input_path, output_path, model, val_opt, inv_isp, device, max_frames):
    logger = get_root_logger()
    logger.info('Input : %s', input_path)
    logger.info('Output: %s', output_path)

    frames, fps, width, height = read_video(input_path, max_frames=max_frames)
    logger.info('Frames=%d, fps=%.3f, size=%dx%d', len(frames), fps, width, height)

    out_frames = denoise_rgb_frames(frames, model, val_opt, inv_isp, device)
    write_video(output_path, out_frames, fps, (width, height))
    logger.info('已保存: %s', output_path)


def process_one_image(input_path, output_path, model, val_opt, inv_isp, device):
    logger = get_root_logger()
    logger.info('Input : %s', input_path)
    logger.info('Output: %s', output_path)

    rgb = read_image_rgb(input_path)
    logger.info('Size=%dx%d', rgb.shape[1], rgb.shape[0])

    out_frames = denoise_rgb_frames([rgb], model, val_opt, inv_isp, device)
    write_image_rgb(output_path, out_frames[0])
    logger.info('已保存: %s', output_path)


def parse_args():
    runtime_root = osp.abspath(osp.dirname(__file__))
    default_opt = osp.join(runtime_root, 'options/test/bsvd_c64.yml')

    parser = argparse.ArgumentParser(description='BSVD RGB 视频/图片去噪（配置见 YAML）。')
    parser.add_argument('--input', '-i',default="test.mp4", help='输入视频、图片或含媒体文件的目录。')
    parser.add_argument(
        '--output_dir', '-o', default=None,
        help='输出目录；默认与输入文件同目录。',
    )
    parser.add_argument(
        '--opt', default=default_opt,
        help=f'YAML 配置（默认: {default_opt}），需含 network_g、path.pretrain_network_g 或 network_g.pretrain_ckpt、val。',
    )
    parser.add_argument('--max_frames', type=int, default=0, help='视频最大帧数（0 表示全部）。')
    parser.add_argument('--gpu', type=int, default=0, help='CUDA 设备序号（写入 CUDA_VISIBLE_DEVICES）。')
    return parser.parse_args(), runtime_root


def main():
    args, runtime_root = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    opt_path = _abspath_maybe(args.opt, runtime_root)
    opt = load_inference_opt(opt_path, runtime_root)
    if device.type == 'cpu':
        opt['num_gpu'] = 0

    logger = get_root_logger()
    logger.info('opt=%s', opt_path)
    logger.info(
        'ckpt=%s',
        opt['path']['pretrain_network_g'] or opt['network_g'].get('pretrain_ckpt'),
    )
    logger.info('device=%s', device)

    model_wrapped = build_model(opt)
    model = model_wrapped.net_g_ema if hasattr(model_wrapped, 'net_g_ema') else model_wrapped.net_g
    model.eval()
    model.to(device)

    val_opt = opt['val']
    inv_isp = InvISP(r_gain=_ISP_R, b_gain=_ISP_B, gamma=_ISP_GAMMA).eval().to(device)

    for kind, media_path in collect_inputs(_abspath_maybe(args.input, runtime_root)):
        out_path = default_output_path(media_path, args.output_dir)
        if kind == 'video':
            process_one_video(
                media_path, out_path, model, val_opt, inv_isp, device, args.max_frames,
            )
        else:
            process_one_image(media_path, out_path, model, val_opt, inv_isp, device)


if __name__ == '__main__':
    main()
