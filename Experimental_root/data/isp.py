import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

# ==========================================
# 1. 前向 ISP (RAW -> sRGB)
# ==========================================
class ISP(nn.Module):
    def __init__(self, r_gain=1.8, b_gain=1.5, ccm=None, gamma=2.2):
        super(ISP, self).__init__()
        self.r_gain = r_gain
        self.b_gain = b_gain
        
        if ccm is None:
            self.ccm = torch.eye(3, dtype=torch.float32)
        else:
            self.ccm = torch.tensor(ccm, dtype=torch.float32)
            
        self.gamma = gamma

    def white_balance(self, raw):
        wb_raw = raw.clone()
        wb_raw[..., 0::2, 0::2] *= self.r_gain
        wb_raw[..., 1::2, 1::2] *= self.b_gain
        return torch.clamp(wb_raw, 0.0, 1.0)

    def demosaic(self, raw):
            """Malvar-He-Cutler demosaicing for RGGB Bayer (single-channel RAW)."""
            B, C, H, W = raw.shape
            assert C == 1, "Malvar demosaic expects single-channel Bayer RAW (RGGB)."

            device, dtype = raw.device, raw.dtype

            # ----- 1. 定义 Malvar 卷积核（对应你提供的 f0~f3） -----
            f0 = torch.tensor(
                [[0, 0, -1, 0, 0],
                [0, 0,  2, 0, 0],
                [-1, 2,  4, 2, -1],
                [0, 0,  2, 0, 0],
                [0, 0, -1, 0, 0]], dtype=dtype, device=device
            ) / 8.0

            f1 = torch.tensor(
                [[0, 0,  1, 0, 0],
                [0, -2, 0, -2, 0],
                [-2, 8, 10, 8, -2],
                [0, -2, 0, -2, 0],
                [0, 0,  1, 0, 0]], dtype=dtype, device=device
            ) / 16.0

            f2 = f1.t()
            f3 = torch.tensor(
                [[0, 0, -3, 0, 0],
                [0, 4,  0, 4, 0],
                [-3, 0, 12, 0, -3],
                [0, 4,  0, 4, 0],
                [0, 0, -3, 0, 0]], dtype=dtype, device=device
            ) / 16.0

            # mirror padding -> 用 reflect pad 近似
            pad = 2
            raw_p = F.pad(raw, (pad, pad, pad, pad), mode='reflect')

            def conv(k):
                k = k.view(1, 1, 5, 5)
                return F.conv2d(raw_p, k)

            d0 = conv(f0)   # 对应 np.convolve(raw, f0, mode='mirror')
            d1 = conv(f1)
            d2 = conv(f2)
            d3 = conv(f3)

            # ----- 2. 构造 RGGB mask_r / mask_b -----
            # Bayer pattern:
            #   R G
            #   G B
            mask_r = torch.zeros_like(raw)
            mask_b = torch.zeros_like(raw)
            mask_r[..., 0::2, 0::2] = 1.0   # R at (even, even)
            mask_b[..., 1::2, 1::2] = 1.0   # B at (odd, odd)

            # roll(mask_r, 1, axis=1) / roll(mask_r, 1, axis=0) 等价的 PyTorch 实现
            def roll_y(m):  # axis=0: 向下平移 1
                return torch.roll(m, shifts=1, dims=-2)

            def roll_x(m):  # axis=1: 向右平移 1
                return torch.roll(m, shifts=1, dims=-1)

            mask_r_x = roll_x(mask_r)
            mask_r_y = roll_y(mask_r)
            mask_b_x = roll_x(mask_b)
            mask_b_y = roll_y(mask_b)

            # ----- 3. 按照公式重建三通道（修正版） -----
            # 生成 G 通道的 mask
            mask_g = 1.0 - mask_r - mask_b 

            # 使用 mask 提取出各自通道的原始已知真实像素（其余位置为 0）
            image_r = raw * mask_r
            image_g = raw * mask_g
            image_b = raw * mask_b

            # 将卷积预测出来的缺失像素填补进去
            image_r = image_r + d1 * mask_r_x + d2 * mask_r_y + d3 * mask_b
            image_g = image_g + d0 * mask_r + d0 * mask_b
            image_b = image_b + d1 * mask_b_x + d2 * mask_b_y + d3 * mask_r

            rgb = torch.cat([image_r, image_g, image_b], dim=1)
            return torch.clamp(rgb, 0.0, 1.0)

    def apply_ccm(self, rgb):
        # Under fp16 autocast, `rgb` can be float16 while `self.ccm` stays float32.
        # `torch.einsum` requires matching dtypes, so we cast to float32 for CCM
        # multiplication and cast back to the original dtype.
        rgb_dtype = rgb.dtype
        rgb_f = rgb.to(dtype=torch.float32)
        ccm_f = self.ccm.to(device=rgb.device, dtype=torch.float32)
        out = torch.einsum('ij, b j h w -> b i h w', ccm_f, rgb_f)
        out = torch.clamp(out, 0.0, 1.0)
        return out.to(dtype=rgb_dtype)

    def tone_mapping(self, rgb):
        """Tone Mapping: 使用 Smoothstep (3x^2 - 2x^3) 增强对比度"""
        # 确保输入在 [0, 1] 之间，否则平滑步进函数会跑偏
        x = torch.clamp(rgb, 0.0, 1.0)
        mapped = 3.0 * (x ** 2) - 2.0 * (x ** 3)
        return torch.clamp(mapped, 0.0, 1.0)

    def apply_gamma(self, rgb):
        out = torch.pow(rgb + 1e-8, 1.0 / self.gamma)
        return torch.clamp(out, 0.0, 1.0)

    def forward(self, raw):
        x = self.white_balance(raw)
        x = self.demosaic(x)
        x = self.apply_ccm(x)
        # x = self.tone_mapping(x)  # 使用新的 Smoothstep
        x = self.apply_gamma(x)
        return x


class ISPTensor(ISP):
    """Tensor-friendly ISP for differentiable RAW->RGB conversion on CUDA."""

    def __init__(self, r_gain=1.8, b_gain=1.5, ccm=None, gamma=2.2):
        super().__init__(r_gain=r_gain, b_gain=b_gain, ccm=ccm, gamma=gamma)


def isp_tensor(raw, r_gain=1.8, b_gain=1.5, ccm=None, gamma=2.2):
    """
    Convenience RAW->RGB ISP on tensor device.
    Keeps gradients for training-time RGB loss.
    """
    isp_mod = ISPTensor(r_gain=r_gain, b_gain=b_gain, ccm=ccm, gamma=gamma).to(raw.device)
    return isp_mod(raw)


# ==========================================
# 2. 逆向 ISP (sRGB -> Pseudo-RAW)
# ==========================================
class InvISP(nn.Module):
    def __init__(self, r_gain=1.8, b_gain=1.5, ccm=None, gamma=2.2):
        super(InvISP, self).__init__()
        self.r_gain = r_gain
        self.b_gain = b_gain
        
        if ccm is None:
            self.ccm = torch.eye(3, dtype=torch.float32)
        else:
            self.ccm = torch.tensor(ccm, dtype=torch.float32)
            
        self.gamma = gamma

    def inverse_gamma(self, rgb):
        out = torch.pow(torch.clamp(rgb, 0.0, 1.0), self.gamma)
        return out

    def inverse_tone_mapping(self, rgb):
        """逆 Tone Mapping: 使用 Inverse Smoothstep"""
        # 【关键保护】：防止 asin(1) 或 asin(-1) 导致的梯度爆炸 NaN
        # 当 y=0 时，1-2y = 1；当 y=1 时，1-2y = -1。限制在 [1e-6, 1 - 1e-6] 策安全
        y = torch.clamp(rgb, 1e-6, 1.0 - 1e-6)
        
        # 公式: 1/2 - sin( asin(1 - 2y) / 3 )
        angle = torch.asin(1.0 - 2.0 * y) / 3.0
        x = 0.5 - torch.sin(angle)
        
        return torch.clamp(x, 0.0, 1.0)

    def inverse_ccm(self, rgb):
        # Keep dtype consistent to avoid `einsum` mismatch.
        rgb_dtype = rgb.dtype
        rgb_f = rgb.to(dtype=torch.float32)
        ccm_f = self.ccm.to(device=rgb.device, dtype=torch.float32)
        ccm_inv = torch.linalg.inv(ccm_f)
        out = torch.einsum('ij, b j h w -> b i h w', ccm_inv, rgb_f)
        out = torch.clamp(out, 0.0, 1.0)
        return out.to(dtype=rgb_dtype)

    def mosaic(self, rgb):
        B, C, H, W = rgb.shape
        raw = torch.zeros((B, 1, H, W), dtype=rgb.dtype, device=rgb.device)
        raw[..., 0::2, 0::2] = rgb[:, 0:1, 0::2, 0::2]
        raw[..., 0::2, 1::2] = rgb[:, 1:2, 0::2, 1::2]
        raw[..., 1::2, 0::2] = rgb[:, 1:2, 1::2, 0::2]
        raw[..., 1::2, 1::2] = rgb[:, 2:3, 1::2, 1::2]
        return raw

    def inverse_white_balance(self, raw):
        inv_wb_raw = raw.clone()
        inv_wb_raw[..., 0::2, 0::2] /= self.r_gain
        inv_wb_raw[..., 1::2, 1::2] /= self.b_gain
        return torch.clamp(inv_wb_raw, 0.0, 1.0)

    def forward(self, rgb):
        # 逆序执行
        x = self.inverse_gamma(rgb)
        # x = self.inverse_tone_mapping(x) # 使用新的 Inverse Smoothstep
        x = self.inverse_ccm(x)
        x = self.mosaic(x)
        x = self.inverse_white_balance(x)
        return x



def simulate_noise_map(raw_data: torch.Tensor, gain: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    使用 PyTorch 模拟传感器噪声 (泊松散粒噪声 + 高斯读取噪声) 并输出噪声方差图。
    输入和输出都在 (0, 1) 范围内。
    """
    # 确保输入为 float32 并获取其所在的 device (CPU/GPU)
    data = raw_data.to(torch.float32)
    device = data.device

    # 1. 计算光子转换系数 k，并加入 [-0.1, 0.1] 的均匀随机扰动
    # 使用 torch.rand 生成 [0, 1) 的随机数，再映射到 [-0.1, 0.1)
    perturbation = (torch.rand(1, device=device).item() * 0.2) - 0.1
    k = 6e-5 * gain * (1.0 + perturbation) - 5e-5
    
    if k <= 0:
        raise ValueError(f"计算得出的 k ({k}) 必须大于 0，请调大 gain 值。")

    # 2. 添加泊松噪声 (散粒噪声 Shot Noise)
    # 将信号转换为光子数 (必须 >= 0)
    photons = torch.clamp(data / k, min=0.0)
    
    # 采样泊松分布
    noisy_photons = torch.poisson(photons)
    
    # 缩放回原始 RAW 信号尺度
    noisy = noisy_photons * k
    
    # 记录散粒噪声的方差图 (泊松分布的方差等于其期望值 photons，缩放回信号域需乘以 k^2)
    # 方差 map = (data / k) * (k ** 2) = k * data
    noise_map = k * data

    # 3. 添加高斯噪声 (读取噪声 Read Noise)
    # 计算高斯噪声的方差 (Variance)
    gaussian_var = 6e-9 * (gain ** 2) + 8e-8 * gain
    
    # 采样高斯分布 (标准差为方差的平方根)
    gaussian_noise = torch.randn_like(data) * (gaussian_var ** 0.5)
    
    # 将高斯噪声叠加到信号上，将其方差叠加到噪声图上
    noisy = noisy + gaussian_noise
    noise_map = noise_map + gaussian_var

    # 4. 裁切数值到 [0, 1] 范围
    noisy = torch.clamp(noisy, 0.0, 1.0)

    return noisy, noise_map, k ,gaussian_var

# ==========================================
# 3. 验证代码 (双向闭环测试)
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InvISP->ISP round-trip on an RGB PNG.")
    parser.add_argument("--input", "-i", type=str, default="/WorkSpace/liuys/BSVD/experiments/bsvd_c64_blind_raw/visualization/Set8/motorbike/00000031_bsvd_c64_blind_raw_gt.png", help="Path to an RGB PNG image.")
    parser.add_argument("--out_dir", "-o", type=str, default="./ISP_test", help="Output directory (default: same as input).")
    parser.add_argument("--r_gain", type=float, default=2.0)
    parser.add_argument("--b_gain", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=2.2)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir) if args.out_dir is not None else in_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(in_path).convert("RGB")
    rgb = np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0,1]
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW

    isp = ISP(r_gain=args.r_gain, b_gain=args.b_gain, gamma=args.gamma)
    inv_isp = InvISP(r_gain=args.r_gain, b_gain=args.b_gain, gamma=args.gamma)
    



    with torch.no_grad():
        pseudo_raw = inv_isp(rgb_t)
        pseudo_raw , _ = simulate_noise_map(pseudo_raw,64)
        rgb_roundtrip = isp(pseudo_raw)



    def save_rgb_tensor(t: torch.Tensor, path: Path) -> None:
        x = t.detach().cpu().clamp(0.0, 1.0)[0].permute(1, 2, 0).numpy()  # HWC
        Image.fromarray((x * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(path)

    stem = in_path.stem
    save_rgb_tensor(rgb_t, out_dir / f"{stem}_orig.png")
    save_rgb_tensor(rgb_roundtrip, out_dir / f"{stem}_isp_after_invisp.png")

    print(f"Saved: {out_dir / f'{stem}_orig.png'}")
    print(f"Saved: {out_dir / f'{stem}_isp_after_invisp.png'}")