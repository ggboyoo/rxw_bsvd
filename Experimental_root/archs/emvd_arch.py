import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from basicsr.utils.registry import ARCH_REGISTRY

# device = 'cpu'

cfa = np.array(
    [[0.5, 0.5, 0.5, 0.5], [-0.5, 0.5, 0.5, -0.5], [0.65, 0.2784, -0.2784, -0.65], [-0.2784, 0.65, -0.65, 0.2764]])

cfa = np.expand_dims(cfa, axis=2)
cfa = np.expand_dims(cfa, axis=3)
cfa = torch.tensor(cfa).float()  # .cuda()
cfa_inv = cfa.transpose(0, 1)

# dwt dec
h0 = np.array([1 / math.sqrt(2), 1 / math.sqrt(2)])
h1 = np.array([-1 / math.sqrt(2), 1 / math.sqrt(2)])
h0 = np.array(h0[::-1]).ravel()
h1 = np.array(h1[::-1]).ravel()
h0 = torch.tensor(h0).float().reshape((1, 1, -1))
h1 = torch.tensor(h1).float().reshape((1, 1, -1))
h0_col = h0.reshape((1, 1, -1, 1))  # col lowpass
h1_col = h1.reshape((1, 1, -1, 1))  # col highpass
h0_row = h0.reshape((1, 1, 1, -1))  # row lowpass
h1_row = h1.reshape((1, 1, 1, -1))  # row highpass
ll_filt = torch.cat([h0_row, h1_row], dim=0)

# dwt rec
g0 = np.array([1 / math.sqrt(2), 1 / math.sqrt(2)])
g1 = np.array([1 / math.sqrt(2), -1 / math.sqrt(2)])
g0 = np.array(g0).ravel()
g1 = np.array(g1).ravel()
g0 = torch.tensor(g0).float().reshape((1, 1, -1))
g1 = torch.tensor(g1).float().reshape((1, 1, -1))
g0_col = g0.reshape((1, 1, -1, 1))
g1_col = g1.reshape((1, 1, -1, 1))
g0_row = g0.reshape((1, 1, 1, -1))
g1_row = g1.reshape((1, 1, 1, -1))


class ColorTransfer(nn.Module):
    def __init__(self):
        super(ColorTransfer, self).__init__()
        self.net1 = nn.Conv2d(4, 4, kernel_size=1, stride=1, padding=0, bias=None)
        self.net1.weight = torch.nn.Parameter(cfa)

    def forward(self, x):
        out = self.net1(x)
        return out


class ColorTransferInv(nn.Module):
    def __init__(self):
        super(ColorTransferInv, self).__init__()
        self.net1 = nn.Conv2d(4, 4, kernel_size=1, stride=1, padding=0, bias=None)
        self.net1.weight = torch.nn.Parameter(cfa_inv)

    def forward(self, x):
        out = self.net1(x)
        return out


class FreTransfer(nn.Module):
    def __init__(self):
        super(FreTransfer, self).__init__()
        self.net1 = nn.Conv2d(1, 2, kernel_size=(1, 2), stride=(1, 2), padding=0,
                              bias=None)  # Cin = 1, Cout = 4, kernel_size = (1,2)
        self.net1.weight = torch.nn.Parameter(ll_filt)  # torch.Size([2, 1, 1, 2])

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        ll = torch.ones([B, 4, int(H / 2), int(W / 2)], device=device)
        hl = torch.ones([B, 4, int(H / 2), int(W / 2)], device=device)
        lh = torch.ones([B, 4, int(H / 2), int(W / 2)], device=device)
        hh = torch.ones([B, 4, int(H / 2), int(W / 2)], device=device)

        for i in range(C):
            ll_ = self.net1(x[:, i:(i + 1) * 1, :, :])  # 1 * 2 * 128 * 64
            y = []
            for j in range(2):
                weight = self.net1.weight.transpose(2, 3)
                y_out = F.conv2d(ll_[:, j:(j + 1) * 1, :, :], weight, stride=(2, 1), padding=0, bias=None)
                y.append(y_out)
            y_ = torch.cat([y[0], y[1]], dim=1)
            ll[:, i:(i + 1), :, :] = y_[:, 0:1, :, :]
            hl[:, i:(i + 1), :, :] = y_[:, 1:2, :, :]
            lh[:, i:(i + 1), :, :] = y_[:, 2:3, :, :]
            hh[:, i:(i + 1), :, :] = y_[:, 3:4, :, :]

        out = torch.cat([ll, hl, lh, hh], dim=1)
        return out


class FreTransferInv(nn.Module):
    def __init__(self):
        super(FreTransferInv, self).__init__()
        self.net1 = nn.ConvTranspose2d(1, 1, kernel_size=(2, 1), stride=(2, 1), padding=0, bias=None)
        self.net1.weight = torch.nn.Parameter(g0_col)  # torch.Size([1,1,2,1])
        self.net2 = nn.ConvTranspose2d(1, 1, kernel_size=(2, 1), stride=(2, 1), padding=0, bias=None)
        self.net2.weight = torch.nn.Parameter(g1_col)  # torch.Size([1,1,2,1])

    def forward(self, x):
        lls = x[:, 0:4, :, :]
        hls = x[:, 4:8, :, :]
        lhs = x[:, 8:12, :, :]
        hhs = x[:, 12:16, :, :]
        B, C, H, W = lls.shape
        device = lls.device
        out = torch.ones([B, C, int(H * 2), int(W * 2)], device=device)
        for i in range(C):
            ll = lls[:, i:i + 1, :, :]
            hl = hls[:, i:i + 1, :, :]
            lh = lhs[:, i:i + 1, :, :]
            hh = hhs[:, i:i + 1, :, :]

            lo = self.net1(ll) + self.net2(hl)  # 1 * 1 * 128 * 64
            hi = self.net1(lh) + self.net2(hh)  # 1 * 1 * 128 * 64
            weight_l = self.net1.weight.transpose(2, 3)
            weight_h = self.net2.weight.transpose(2, 3)
            l = F.conv_transpose2d(lo, weight_l, stride=(1, 2), padding=0, bias=None)
            h = F.conv_transpose2d(hi, weight_h, stride=(1, 2), padding=0, bias=None)
            out[:, i:i + 1, :, :] = l + h
        return out


class Fusion_down(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2):
        super(Fusion_down, self).__init__()
        assert num_layers >= 1
        layers = []
        in_ch = 5
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_ch, mid_channels, kernel_size=3, stride=1, padding=1))
            in_ch = mid_channels
        self.body = nn.ModuleList(layers)
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = x
        for conv in self.body:
            out = F.relu(conv(out))
        out = F.sigmoid(self.out_conv(out))
        return out


class Fusion_up(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2):
        super(Fusion_up, self).__init__()
        assert num_layers >= 1
        layers = []
        in_ch = 6
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_ch, mid_channels, kernel_size=3, stride=1, padding=1))
            in_ch = mid_channels
        self.body = nn.ModuleList(layers)
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = x
        for conv in self.body:
            out = F.relu(conv(out))
        out = F.sigmoid(self.out_conv(out))
        return out


class Denoise_down(nn.Module):

    def __init__(self, mid_channels=16, num_layers=2):
        super(Denoise_down, self).__init__()
        denoise_out_ch = 16
        assert num_layers >= 1
        layers = []
        in_ch = 21
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_ch, mid_channels, kernel_size=3, stride=1, padding=1))
            in_ch = mid_channels
        self.body = nn.ModuleList(layers)
        self.out_conv = nn.Conv2d(mid_channels, denoise_out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = x
        for conv in self.body:
            out = F.relu(conv(out))
        out = self.out_conv(out)
        return out


class Denoise_up(nn.Module):

    def __init__(self, mid_channels=16, num_layers=2):
        super(Denoise_up, self).__init__()
        denoise_out_ch = 16
        assert num_layers >= 1
        layers = []
        in_ch = 25
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_ch, mid_channels, kernel_size=3, stride=1, padding=1))
            in_ch = mid_channels
        self.body = nn.ModuleList(layers)
        self.out_conv = nn.Conv2d(mid_channels, denoise_out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = x
        for conv in self.body:
            out = F.relu(conv(out))
        out = self.out_conv(out)
        return out


class Refine(nn.Module):

    def __init__(self, mid_channels=16, num_layers=2):
        super(Refine, self).__init__()
        assert num_layers >= 1
        layers = []
        in_ch = 33
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_ch, mid_channels, kernel_size=3, stride=1, padding=1))
            in_ch = mid_channels
        self.body = nn.ModuleList(layers)
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = x
        for conv in self.body:
            out = F.relu(conv(out))
        out = F.sigmoid(self.out_conv(out))
        return out


def _zero_init_denoise_out_conv(denoise_mod: nn.Module) -> None:
    """Last conv outputs residual delta; zeros => initial denoise_out == fusion_out."""
    nn.init.zeros_(denoise_mod.out_conv.weight)
    if denoise_mod.out_conv.bias is not None:
        nn.init.zeros_(denoise_mod.out_conv.bias)


class VideoDenoise(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2, denoise_residual=True):
        super(VideoDenoise, self).__init__()

        self.denoise_residual = denoise_residual
        self.fusion = Fusion_down(mid_channels, num_layers=num_layers)
        self.denoise = Denoise_down(mid_channels, num_layers=num_layers)
        if denoise_residual:
            _zero_init_denoise_out_conv(self.denoise)

    def forward(self, ft0, ft1, coeff_a, coeff_b):
        ll0 = ft0[:, 0:4, :, :]
        ll1 = ft1[:, 0:4, :, :]

        # fusion
        sigma_ll1 = torch.clamp(ll1[:, 0:1, :, :], 0, 1) * coeff_a + coeff_b
        fusion_in = torch.cat([abs(ll1 - ll0), sigma_ll1], dim=1)
        gamma = self.fusion(fusion_in)
        fusion_out = torch.mul(ft0, (1 - gamma)) + torch.mul(ft1, gamma)

        # denoise
        sigma_ll0 = torch.clamp(ll0[:, 0:1, :, :], 0, 1) * coeff_a + coeff_b
        sigma = (1 - gamma) * (1 - gamma) * sigma_ll0 + gamma * gamma * sigma_ll1
        denoise_in = torch.cat([fusion_out, ll1, sigma], dim=1)
        denoise_delta = self.denoise(denoise_in)
        denoise_out = denoise_delta + fusion_out if self.denoise_residual else denoise_delta
        return gamma, denoise_out


class MultiVideoDenoise(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2, denoise_residual=True):
        super(MultiVideoDenoise, self).__init__()
        self.denoise_residual = denoise_residual
        self.fusion = Fusion_up(mid_channels, num_layers=num_layers)
        self.denoise = Denoise_up(mid_channels, num_layers=num_layers)
        if denoise_residual:
            _zero_init_denoise_out_conv(self.denoise)

    def forward(self, ft0, ft1, gamma_up, denoise_down, coeff_a, coeff_b):
        ll0 = ft0[:, 0:4, :, :]
        ll1 = ft1[:, 0:4, :, :]

        # fusion
        sigma_ll1 = torch.clamp(ll1[:, 0:1, :, :], 0, 1) * coeff_a + coeff_b
        fusion_in = torch.cat([abs(ll1 - ll0), gamma_up, sigma_ll1], dim=1)
        gamma = self.fusion(fusion_in)
        fusion_out = torch.mul(ft0, (1 - gamma)) + torch.mul(ft1, gamma)

        # denoise
        sigma_ll0 = torch.clamp(ll0[:, 0:1, :, :], 0, 1) * coeff_a + coeff_b
        sigma = (1 - gamma) * (1 - gamma) * sigma_ll0 + gamma * gamma * sigma_ll1
        denoise_in = torch.cat([fusion_out, denoise_down, ll1, sigma], dim=1)
        denoise_delta = self.denoise(denoise_in)
        denoise_out = denoise_delta + fusion_out if self.denoise_residual else denoise_delta

        return gamma, fusion_out, denoise_out, sigma


class MainDenoise(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2, denoise_residual=True):
        super(MainDenoise, self).__init__()
        self.ct = ColorTransfer()
        self.cti = ColorTransferInv()
        self.ft = FreTransfer()
        self.fti = FreTransferInv()
        self.vd = VideoDenoise(mid_channels, num_layers=num_layers, denoise_residual=denoise_residual)
        self.md1 = MultiVideoDenoise(mid_channels, num_layers=num_layers, denoise_residual=denoise_residual)
        self.md0 = MultiVideoDenoise(mid_channels, num_layers=num_layers, denoise_residual=denoise_residual)
        self.refine = Refine(mid_channels, num_layers=num_layers)

    def transform(self, x):
        net1 = self.ct(x)
        out = self.ft(net1)
        return out

    def transforminv(self, x):
        net1 = self.fti(x)
        out = self.cti(net1)
        return out

    @staticmethod
    def _upsample_like(src, ref):
        """Upsample/correct src to exactly match ref spatial shape."""
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode='bilinear', align_corners=False)

    def forward(self, x, coeff_a=1, coeff_b=1):
        ft0 = x[:, 0:4, :, :]  # 1*4*128*128, the t-1 fusion frame
        ft1 = x[:, 4:8, :, :]  # 1*4*128*128, the t frame

        ft0_d0 = self.transform(ft0)        # scale0, torch.Size([1, 16, 256, 256])
        ft1_d0 = self.transform(ft1)

        ft0_d1 = self.ft(ft0_d0[:,0:4,:,:])     # scale1,torch.Size([1, 16, 128, 128])
        ft1_d1 = self.ft(ft1_d0[:, 0:4, :, :])

        ft0_d2 = self.ft(ft0_d1[:,0:4,:,:])     # scale2, torch.Size([1, 16, 64, 64])
        ft1_d2 = self.ft(ft1_d1[:, 0:4, :, :])


        gamma, denoise_out = self.vd(ft0_d2, ft1_d2, coeff_a, coeff_b)
        denoise_out_d2 = self.fti(denoise_out)
        gamma_up_d2 = self._upsample_like(gamma, ft1_d1[:, 0:1, :, :])
        denoise_out_d2 = self._upsample_like(denoise_out_d2, ft1_d1)


        gamma, fusion_out, denoise_out, sigma = self.md1(ft0_d1, ft1_d1, gamma_up_d2, denoise_out_d2, coeff_a, coeff_b)
        denoise_up_d1 = self.fti(denoise_out)
        gamma_up_d1 = self._upsample_like(gamma, ft1_d0[:, 0:1, :, :])
        denoise_up_d1 = self._upsample_like(denoise_up_d1, ft1_d0)

        gamma, fusion_out, denoise_out, sigma = self.md0(ft0_d0, ft1_d0, gamma_up_d1, denoise_up_d1, coeff_a, coeff_b)

        # refine
        refine_in = torch.cat([fusion_out, denoise_out, sigma], axis=1)  # 1 * 36 * 128 * 128
        omega = self.refine(refine_in)  # 1 * 16 * 128 * 128
        refine_out = torch.mul(denoise_out, (1 - omega)) + torch.mul(fusion_out, omega)

        fusion_out = self.transforminv(fusion_out)
        refine_out = self.transforminv(refine_out)

        denoise_out = self.transforminv(denoise_out)
        return gamma, fusion_out, denoise_out, omega, refine_out


@ARCH_REGISTRY.register()
class EMVD(nn.Module):
    def __init__(self, mid_channels=16, num_layers=2, denoise_residual=True):
        super(EMVD, self).__init__()
        self.mid_channels = mid_channels
        self.num_layers = num_layers
        self.main_denoise = MainDenoise(
            mid_channels, num_layers=num_layers, denoise_residual=denoise_residual
        )
        
    def forward(self, x, coeff_a=1.0, coeff_b=1.0):
        """
        输入 x: (B, T*4, H, W) 或 (B, T, 4, H, W)
        输出: 包含整个序列结果的字典
        """
        # 如果输入是 (B, T*4, H, W)，先分解出时间维度 T
        if x.dim() == 4:
            B, C_total, H, W = x.shape
            T = C_total // 4
            # 变形为 (B, T, 4, H, W) 以便遍历
            x_seq = x.view(B, T, 4, H, W)
        else:
            x_seq = x
            B, T, _, H, W = x_seq.shape

        # 存储序列输出
        results = {
            'refine_out': [],
            'fusion_out': [],
            'denoise_out': [],
            'gamma': [],
            'omega': []
        }

        # 初始融合状态：t=0 时，ft0_fusion 为第一帧
        ft0_fusion = x_seq[:, 0, :, :, :]

        for t in range(T):
            # 当前输入帧 ft1
            ft1 = x_seq[:, t, :, :, :]
            
            # 构造 MainDenoise 的输入 (B, 8, H, W)
            # 包含前一帧融合结果和当前输入帧
            model_input = torch.cat([ft0_fusion, ft1], dim=1)
            
            # 调用核心去噪模块
            gamma, fusion_out, denoise_out, omega, refine_out = self.main_denoise(
                model_input, coeff_a, coeff_b
            )
            
            # 存储当前时间步的结果
            results['refine_out'].append(refine_out)
            results['fusion_out'].append(fusion_out)
            results['denoise_out'].append(denoise_out)
            results['gamma'].append(gamma)
            results['omega'].append(omega)
            
            # 更新递归状态：t 帧的融合结果将作为 t+1 帧的 ft0 [cite: 83-90]
            ft0_fusion = fusion_out

        # 将列表转换为张量 (B, T, 4, H, W)
        for key in results:
            results[key] = torch.stack(results[key], dim=1)
            
        return results

