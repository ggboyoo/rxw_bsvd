import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import BCEWithLogitsLoss


class Upsample(nn.Module):
    """Restormer-style 2x upsample: C -> C/2 after PixelShuffle."""

    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)

class MFF(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(MFF, self).__init__()
        
        # 1. 降维/特征整合 ( Bottleneck )
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True)
        
        # 2. GLU 门控部分
        # 注意：这里我们让 GLU 学习残差，所以输入输出通道要一致，方便相加
        self.conv2 = BasicConv(out_channel, out_channel * 2, kernel_size=3, stride=1, relu=False)
        
        # 3. 输出层
        self.conv3 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2, x4, z):
        # 1. 拼接
        x_cat = torch.cat([x1, x2, x4, z], dim=1)
        
        # 2. 压缩到标准维度 (Base Feature)
        x_base = self.conv1(x_cat) 
        
        # 3. 计算 GLU (Gate)
        glu_out = self.conv2(x_base)
        a, b = glu_out.chunk(2, dim=1)
        x_gate = a * torch.sigmoid(b)

        z = z+self.conv3(x_gate)  # 残差连接
        
        return z

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResBlockSingleConv(nn.Module):
    """单卷积残差块：只做一次卷积，再与输入相加。"""
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.main = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x):
        return self.main(x) + x
        

class EBlockSingleConv(nn.Module):
    def __init__(self, out_channel, num_res=8):
        super().__init__()
        layers = [ResBlockSingleConv(out_channel, out_channel) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DBlockSingleConv(nn.Module):
    def __init__(self, channel, num_res=8):
        super().__init__()
        layers = [ResBlockSingleConv(channel, channel) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x):
        return self.main(x) + x

class EBlock(nn.Module):
    def __init__(self, out_channel, num_res=8):
        super(EBlock, self).__init__()

        layers = [ResBlock(out_channel, out_channel) for _ in range(num_res)]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DBlock(nn.Module):
    def __init__(self, channel, num_res=8):
        super(DBlock, self).__init__()

        layers = [ResBlock(channel, channel) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class MLPG(nn.Module):
    def __init__(self, in_channel=1, out_channel=64):
        super(MLPG, self).__init__()
        self.out_channel = out_channel
        self.mlp = nn.Sequential(
            nn.Linear(in_channel, out_channel),
            nn.ReLU(),
            nn.Linear(out_channel, out_channel),
            nn.ReLU()
        )
    
    def forward(self, x):
        # 维度转换
        x = x.unsqueeze(-1)  # shape: (8, 1)
        x = self.mlp(x).view(-1,2, self.out_channel//2)
        alpha,beta = x.split(1, dim=1)

        alpha = alpha.squeeze(1).unsqueeze(-1).unsqueeze(-1)
        beta = beta.squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return alpha,beta

class MLPG8(nn.Module):
    def __init__(self, in_channel=1, out_channel=64, alpha_scale=0.1, beta_scale=0.01):
        super(MLPG8, self).__init__()
        self.out_channel = out_channel
        self.alpha_scale = alpha_scale
        self.beta_scale = beta_scale
        self.mlp = nn.Sequential(
            nn.Linear(in_channel, out_channel),
            nn.ReLU(),
            nn.Linear(out_channel, out_channel),
        )
        # safe init: biases zero so outputs start near zero
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)

    def forward(self, x):
        # x shape: (B,) or (B,1)
        x = x.view(-1, 1)
        out = self.mlp(x).view(-1, 2, self.out_channel // 2)  # (B,2,C)
        alpha_raw = out[:, 0, :]  # (B, C)
        beta_raw  = out[:, 1, :]  # (B, C)

        # map to small deltas
        alpha_delta = self.alpha_scale * torch.tanh(alpha_raw)  # in [-alpha_scale, +alpha_scale]
        beta_delta  = self.beta_scale  * torch.tanh(beta_raw)   # in [-beta_scale, +beta_scale]

        # reshape to (B, C, 1, 1) for broadcasting
        alpha_delta = alpha_delta.unsqueeze(-1).unsqueeze(-1)
        beta_delta  = beta_delta.unsqueeze(-1).unsqueeze(-1)
        return alpha_delta, beta_delta


class AFF(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(AFF, self).__init__()
        self.conv = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x1, x2, x4):
        x = torch.cat([x1, x2, x4], dim=1)
        return self.conv(x)


class SCM(nn.Module):
    def __init__(self, out_plane,in_channel=3):
        super(SCM, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_plane//4, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane-in_channel, kernel_size=1, stride=1, relu=True)
        )

        self.conv = BasicConv(out_plane, out_plane, kernel_size=1, stride=1, relu=False)

    def forward(self, x):
        x = torch.cat([x, self.main(x)], dim=1)
        return self.conv(x)

class SCA(nn.Module):
    def __init__(self, out_plane, in_channel=3, use_attention=True):
        super(SCA, self).__init__()
        
        self.main = nn.Sequential(
            BasicConv(in_channel, out_plane//2, kernel_size=3,  stride=1,relu=True),
            BasicConv(out_plane//2, out_plane, kernel_size=3, stride=1, relu=True) 
        )
        self.fusion_conv = BasicConv(in_channel + out_plane, out_plane, kernel_size=1, stride=1,relu=False)
        
        self.att = ChannelAttention(out_plane) if use_attention else nn.Identity()

    def forward(self, x):
        feat = self.main(x)
        
        cat = torch.cat([x, feat], dim=1) 
        out = self.fusion_conv(cat)
        
        out = self.att(out)
        
        return out

class FAM(nn.Module):
    def __init__(self, channel):
        super(FAM, self).__init__()
        self.merge = BasicConv(channel, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        x = x1 * x2
        out = x1 + self.merge(x)
        return out

class SFF(nn.Module):
    def __init__(self, channel):
        super(SFF, self).__init__()
        self.merge = BasicConv(channel, channel, kernel_size=3, stride=1, relu=False)
        self.channel_attention = ChannelAttention(channel)
    def forward(self, x1, x2):
        x = x1 * x2
        out = x1 + self.merge(x)
        out = self.channel_attention(out)
        return out




class NoiseEstimator(nn.Module):
    def __init__(self, in_channel=4, base_channel=24, num_conv_layers=6):
        """
        全分辨率噪声图估计 CNN。

        num_conv_layers: 3x3 卷积层总数（含输出层），默认 6（与旧版固定结构一致）：
          (in+1)->base -> (n-2) 层 base->base -> base->in_channel。
        GGDNnet_slim 可通过 noise_est_num_conv_layers 设为 5 等更浅配置。
        """
        super(NoiseEstimator, self).__init__()
        num_conv_layers = int(num_conv_layers)
        if num_conv_layers < 2:
            raise ValueError(f"num_conv_layers must be >= 2, got {num_conv_layers}")

        layers = [
            BasicConv(in_channel + 1, base_channel, kernel_size=3, relu=True, stride=1),
        ]
        for _ in range(num_conv_layers - 2):
            layers.append(
                BasicConv(base_channel, base_channel, kernel_size=3, relu=True, stride=1)
            )
        layers.append(
            BasicConv(base_channel, in_channel, kernel_size=3, relu=False, stride=1)
        )
        self.GEN = nn.Sequential(*layers)
        self.num_conv_layers = num_conv_layers

    def forward(self, x, g):
        """
        输入: 
            x: 原始图像 [B, C, H, W]
            g: 增益/噪声参数 [B, 1] 或 [B]
        输出:
            noise_map: 预测的噪声图 [B, C, H, W]
        """
        H, W = x.shape[2], x.shape[3]
        # 处理增益 g 的维度，使其与 x 匹配
        g = g.view(-1, 1, 1, 1).expand(-1, -1, H, W)
        gen_input = torch.cat([x, g], dim=1)
        
        noise_map = self.GEN(gen_input)
        return noise_map
        
class NoiseEstimator_wog(nn.Module):
    def __init__(self, in_channel=4, base_channel=24):
        super(NoiseEstimator_wog, self).__init__()
        # 预测噪声水平cnn网络 (原 self.GEN)
        self.GEN = nn.Sequential(
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, in_channel, kernel_size=3, relu=False, stride=1),
        )

    def forward(self, x):
        """
        输入: 
            x: 原始图像 [B, C, H, W]
        输出:
            noise_map: 预测的噪声图 [B, C, H, W]
        """
        # 处理增益 g 的维度，使其与 x 匹配
        
        noise_map = self.GEN(x)
        return noise_map

class DenoisingUNet(nn.Module):
    def __init__(self, num_res=4, input_dim=8, out_dim=4, base_channel=24):
        """
        input_dim: 这里应该是 cat(x, noise_map) 后的通道数，默认为 4+4=8
        out_dim: 输出残差的通道数，默认为 4
        """
        super(DenoisingUNet, self).__init__()
        
        # --- Encoder 部分 ---
        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        # --- Feature Extraction 部分 ---
        # 注意：这里第一个卷积的输入通道变成了 input_dim
        self.feat_extract = nn.ModuleList([
            BasicConv(input_dim, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_dim, kernel_size=3, relu=False, stride=1)
        ])

        # --- Decoder 部分 ---
        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

        self.AFFs = nn.ModuleList([
            AFF(base_channel * 7, base_channel*1),
            AFF(base_channel * 7, base_channel*2)
        ])
        
        self.FAM1 = FAM(base_channel * 4)
        # SCM 的输入通道也需要匹配 downsample 后的 cat 特征
        self.SCM1 = SCM(base_channel * 4, input_dim) 
        self.FAM2 = FAM(base_channel * 2)
        self.SCM2 = SCM(base_channel * 2, input_dim)

    def forward(self, x_cat):
        """
        输入: x_cat (已经拼接了 noise_map 的张量)
        输出: 预测的残差 (residual)
        """
        # 生成多尺度输入用于 SCM
        x_2 = F.interpolate(x_cat, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)

        # U-Net 流程
        x_ = self.feat_extract[0](x_cat)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        z = self.FAM2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.FAM1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)

        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)

        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)

        z = torch.cat([z, res2], dim=1)
        z = self.Convs[0](z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)

        z = torch.cat([z, res1], dim=1)
        z = self.Convs[1](z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z) # 输出残差特征

        return z

class MIMFF(nn.Module):
    def __init__(self, num_res=4,in_channel=4,bc=16,out_channel=4):
        super(MIMFF, self).__init__()

        base_channel = bc

        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
   


        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])


        self.MFFs = nn.ModuleList([
            MFF(base_channel * 8, base_channel*1),
            MFF(base_channel * 9, base_channel*2)
        ])

        self.SFF1 = SFF(base_channel * 4)
        self.SCA1 = SCA(base_channel * 4,in_channel)
        self.SFF2 = SFF(base_channel * 2)
        self.SCA2 = SCA(base_channel * 2,in_channel)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCA2(x_2)
        z4 = self.SCA1(x_4)

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        z = self.SFF2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.SFF1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)


        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)


        z = self.MFFs[1](z12, res2, z42,z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)


        z = self.MFFs[0](res1, z21, z41,z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)


        return z

class MIMFF_womi(nn.Module):
    def __init__(self, num_res=4,in_channel=4,bc=16,out_channel=4):
        super(MIMFF_womi, self).__init__()

        base_channel = bc

        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
   


        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])


        self.MFFs = nn.ModuleList([
            MFF(base_channel * 8, base_channel*1),
            MFF(base_channel * 9, base_channel*2)
        ])

        # self.SFF1 = SFF(base_channel * 4)
        # self.SCA1 = SCA(base_channel * 4,in_channel)
        # self.SFF2 = SFF(base_channel * 2)
        # self.SCA2 = SCA(base_channel * 2,in_channel)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        # z2 = self.SCA2(x_2)
        # z4 = self.SCA1(x_4)

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        # z = self.SFF2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        # z = self.SFF1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)


        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)


        z = self.MFFs[1](z12, res2, z42,z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)


        z = self.MFFs[0](res1, z21, z41,z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)


        return z


class MIMFF_womff(nn.Module):
    def __init__(self, num_res=4,in_channel=4,bc=16,out_channel=4):
        super(MIMFF_womff, self).__init__()

        base_channel = bc

        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
   
        self.Skip1= BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1)
        self.Skip2= BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1)

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])


        # self.MFFs = nn.ModuleList([
        #     MFF(base_channel * 8, base_channel*1),
        #     MFF(base_channel * 9, base_channel*2)
        # ])

        self.SFF1 = SFF(base_channel * 4)
        self.SCA1 = SCA(base_channel * 4,in_channel)
        self.SFF2 = SFF(base_channel * 2)
        self.SCA2 = SCA(base_channel * 2,in_channel)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCA2(x_2)
        z4 = self.SCA1(x_4)

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        z = self.SFF2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.SFF1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)


        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)


        # z = self.MFFs[1](z12, res2, z42,z)
        z = torch.cat([z,res2], dim=1)
        z = self.Skip1(z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)


        # z = self.MFFs[0](res1, z21, z41,z)
        z = torch.cat([z, res1], dim=1)
        z = self.Skip2(z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)


        return z


class MIMFF_only(nn.Module):
    def __init__(self, num_res=4,in_channel=4,bc=16,out_channel=4):
        super(MIMFF_only, self).__init__()

        base_channel = bc

        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
   
        self.Skip1= BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1)
        self.Skip2= BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1)

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])


        # self.MFFs = nn.ModuleList([
        #     MFF(base_channel * 8, base_channel*1),
        #     MFF(base_channel * 9, base_channel*2)
        # ])

        # self.SFF1 = SFF(base_channel * 4)
        # self.SCA1 = SCA(base_channel * 4,in_channel)
        # self.SFF2 = SFF(base_channel * 2)
        # self.SCA2 = SCA(base_channel * 2,in_channel)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        # z2 = self.SCA2(x_2)
        # z4 = self.SCA1(x_4)

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        # z = self.SFF2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        # z = self.SFF1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)


        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)


        # z = self.MFFs[1](z12, res2, z42,z)
        z = torch.cat([z,res2], dim=1)
        z = self.Skip1(z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)


        # z = self.MFFs[0](res1, z21, z41,z)
        z = torch.cat([z, res1], dim=1)
        z = self.Skip2(z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)


        return z

class MIMFF_solo(nn.Module):
    def __init__(self, num_res=4,in_channel=4,bc=16,out_channel=4):
        super(MIMFF_solo, self).__init__()

        base_channel = bc

        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
   


        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])


        self.MFFs = nn.ModuleList([
            MFF(base_channel * 8, base_channel*1),
            MFF(base_channel * 9, base_channel*2)
        ])

        self.SFF1 = SFF(base_channel * 4)
        self.SCA1 = SCA(base_channel * 4,in_channel)
        self.SFF2 = SFF(base_channel * 2)
        self.SCA2 = SCA(base_channel * 2,in_channel)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCA2(x_2)
        z4 = self.SCA1(x_4)

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        z = self.SFF2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.SFF1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)


        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)


        z = self.MFFs[1](z12, res2, z42,z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)


        z = self.MFFs[0](res1, z21, z41,z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)


        return z+x
    



class GGDNnet(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x, g)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map
    

class GGDNnet_wog(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_wog, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator_wog(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map


class GGDNnet_womi(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_womi, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_womi(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x,g)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map



class GGDNnet_womff(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_womff, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_womff(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x,g)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map


class GGDNnet_bs(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_bs, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator_wog(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_only(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map

class GGDNnet_onlyg(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_onlyg, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_only(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x,g)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map


class GGDNnet_onlymi(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_onlymi, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator_wog(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_womff(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map


class GGDNnet_onlymff(nn.Module):
    def __init__(self, num_res=4, in_channel=4, base_channel=16, denoiser_model=None):
        super(GGDNnet_onlymff, self).__init__()
        
        # 1. 实例化噪声估计器
        self.noise_estimator = NoiseEstimator_wog(in_channel, base_channel)
        
        # 2. 实例化去噪主干
        # 如果你传入了自定义的去噪模型 (比如 NAFNet)，就用传入的
        # 否则默认使用上面定义的 DenoisingUNet
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        else:
            # 默认去噪网络的输入通道是 in_channel * 2 (因为拼接了 noise_map)
            self.denoiser = MIMFF_womi(
                num_res=num_res, 
                in_channel=in_channel * 2, # 4+4=8
                out_channel=in_channel,       # 输出通道 4
                bc=base_channel
            )

    def forward(self, x, g):
        # --- Step 1: 噪声估计 ---
        noise_map = self.noise_estimator(x)

        # --- Step 2: 拼接特征 ---
        # [B, 4, H, W] + [B, 4, H, W] -> [B, 8, H, W]
        x_cat = torch.cat([x, noise_map], dim=1)

        # --- Step 3: 去噪主干推理 ---
        # 这里可以是任何网络，只要它接受 8 通道输入，输出 4 通道残差
        res = self.denoiser(x_cat)
        out = x + res

        
        return out, noise_map
    



class GGDNnet_slim(nn.Module):
    """
    基于 GGDNnet_onlyg：可选 NoiseEstimator + 去噪主干 MIMFF_only_slim（无 MFF/SCA/SFF）。

    noise_est_num_conv_layers=0：不预测噪声图，denoiser 为 in_channel 进 / out_channel 出的 UNet（默认 4→4）。
    noise_est_num_conv_layers>0：预测噪声图并与输入拼接后送入 denoiser（8→4 残差）。

    denoiser_type: 'mimff_only_slim'（UNet，含下/上采样）、'mimff_only_slim_shuffle'（PixelShuffle 上采样）
        或 'dncnn'（全分辨率平铺，无下采样）。
    high_res_single_conv=True 时，最高分辨率 Encoder[0] / Decoder[2] 使用单卷积残差块（mimff_only_slim / shuffle）。
    num_res_enc / num_res_dec 可为 int 或长度 3 序列，缺省时三阶段共用 num_res（dncnn 仅用 num_res）。
    """

    def __init__(
        self,
        num_res=4,
        num_res_enc=None,
        num_res_dec=None,
        high_res_single_conv=False,
        in_channel=4,
        base_channel=16,
        noise_est_num_conv_layers=6,
        denoiser_type='mimff_only_slim',
        denoiser_model=None,
    ):
        super().__init__()

        noise_est_num_conv_layers = int(noise_est_num_conv_layers)
        self.noise_est_num_conv_layers = noise_est_num_conv_layers
        self.use_noise_estimator = noise_est_num_conv_layers > 0

        if self.use_noise_estimator:
            self.noise_estimator = NoiseEstimator(
                in_channel,
                base_channel,
                num_conv_layers=noise_est_num_conv_layers,
            )
            denoiser_in_channel = in_channel * 2
        else:
            self.noise_estimator = None
            denoiser_in_channel = in_channel

        self.denoiser_type = str(denoiser_type).lower()
        if denoiser_model is not None:
            self.denoiser = denoiser_model
        elif self.denoiser_type == 'dncnn':
            self.denoiser = DnCNN(
                num_res=num_res,
                in_channel=denoiser_in_channel,
                out_channel=in_channel,
                bc=base_channel,
                high_res_single_conv=high_res_single_conv,
            )
        elif self.denoiser_type in ('mimff_only_slim_shuffle', 'mimff_shuffle'):
            self.denoiser = MIMFF_only_slim_shuffle(
                num_res=num_res,
                num_res_enc=num_res_enc,
                num_res_dec=num_res_dec,
                in_channel=denoiser_in_channel,
                out_channel=in_channel,
                bc=base_channel,
                high_res_single_conv=high_res_single_conv,
            )
        elif self.denoiser_type in ('mimff_only_slim', 'mimff', 'unet'):
            self.denoiser = MIMFF_only_slim(
                num_res=num_res,
                num_res_enc=num_res_enc,
                num_res_dec=num_res_dec,
                in_channel=denoiser_in_channel,
                out_channel=in_channel,
                bc=base_channel,
                high_res_single_conv=high_res_single_conv,
            )
        else:
            raise ValueError(
                f"Unknown denoiser_type={denoiser_type!r}, "
                "expected 'mimff_only_slim', 'mimff_only_slim_shuffle' or 'dncnn'."
            )

    def forward(self, x, g=None):
        if self.use_noise_estimator:
            noise_map = self.noise_estimator(x, g)
            x_in = torch.cat([x, noise_map], dim=1)
        else:
            noise_map = None
            x_in = x
        res = self.denoiser(x_in)
        out = x + res
        return out, noise_map

class MIMFF_only_slim(nn.Module):
    """
    在 MIMFF_only（无 MFF/SCA/SFF，Skip1/Skip2 融合）基础上增加可选瘦身：

    - high_res_single_conv=True：最高分辨率 Encoder[0] / Decoder[2] 使用
      EBlockSingleConv / DBlockSingleConv（单卷积 ResBlock），其余尺度仍为双卷积。
    - num_res_enc / num_res_dec：int 或长度为 3 的序列 [高, 中, 低] / Decoder 为 [低, 中, 高]；
      缺省时退回 num_res（三阶段相同）。
    """

    def __init__(
        self,
        num_res=4,
        num_res_enc=None,
        num_res_dec=None,
        in_channel=4,
        bc=16,
        out_channel=4,
        high_res_single_conv=False,
    ):
        super().__init__()

        def _expand_3(v):
            if isinstance(v, (list, tuple)):
                if len(v) != 3:
                    raise ValueError(f"num_res 需要是 int 或长度为3的序列，但得到 len={len(v)}")
                return [int(x) for x in v]
            return [int(v), int(v), int(v)]

        n_enc = _expand_3(num_res if num_res_enc is None else num_res_enc)
        n_dec = _expand_3(num_res if num_res_dec is None else num_res_dec)
        base_channel = bc

        if high_res_single_conv:
            self.Encoder = nn.ModuleList([
                EBlockSingleConv(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlockSingleConv(base_channel, n_dec[2]),
            ])
        else:
            self.Encoder = nn.ModuleList([
                EBlock(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlock(base_channel, n_dec[2]),
            ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 2, base_channel * 4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel * 2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1),
        ])

        self.Skip1 = BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1)
        self.Skip2 = BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1)

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

    def forward(self, x):
        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.Encoder[2](z)

        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)

        z = torch.cat([z, res2], dim=1)
        z = self.Skip1(z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)

        z = torch.cat([z, res1], dim=1)
        z = self.Skip2(z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)

        return z


class MIMFF_only_slim_shuffle(nn.Module):
    """
    MIMFF_only_slim 的 PixelShuffle 上采样版：

    - feat_extract[3]/[4] 使用 restormer.Upsample 替代 ConvTranspose2d。
    - 其余与 MIMFF_only_slim 相同（high_res_single_conv、num_res_enc/dec 等）。
    """

    def __init__(
        self,
        num_res=4,
        num_res_enc=None,
        num_res_dec=None,
        in_channel=4,
        bc=16,
        out_channel=4,
        high_res_single_conv=False,
    ):
        super().__init__()

        def _expand_3(v):
            if isinstance(v, (list, tuple)):
                if len(v) != 3:
                    raise ValueError(f"num_res 需要是 int 或长度为3的序列，但得到 len={len(v)}")
                return [int(x) for x in v]
            return [int(v), int(v), int(v)]

        n_enc = _expand_3(num_res if num_res_enc is None else num_res_enc)
        n_dec = _expand_3(num_res if num_res_dec is None else num_res_dec)
        base_channel = bc

        if high_res_single_conv:
            self.Encoder = nn.ModuleList([
                EBlockSingleConv(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlockSingleConv(base_channel, n_dec[2]),
            ])
        else:
            self.Encoder = nn.ModuleList([
                EBlock(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlock(base_channel, n_dec[2]),
            ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 2, base_channel * 4, kernel_size=3, relu=True, stride=2),
            Upsample(base_channel * 4),
            Upsample(base_channel * 2),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1),
        ])

        self.Skip1 = BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1)
        self.Skip2 = BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1)

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

    def forward(self, x):
        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.Encoder[2](z)

        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)

        z = torch.cat([z, res2], dim=1)
        z = self.Skip1(z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)

        z = torch.cat([z, res1], dim=1)
        z = self.Skip2(z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)

        return z


class DnCNN(nn.Module):
    """
    MIMFF_only_slim 的全分辨率平铺版：无下采样/上采样、无 skip，恒定在 base_channel 上堆叠残差块。

    结构: in -> Conv -> EBlock(×num_res) -> Conv -> residual
    与 models.network_dncnn.DnCNN 不同，此处复用 GGDNnet 的 BasicConv / EBlock，输出残差由 GGDNnet_slim 做 x+res。

    num_res_enc / num_res_dec 仅保留接口兼容，实际只使用 num_res。
    """

    def __init__(
        self,
        num_res=4,
        num_res_enc=None,
        num_res_dec=None,
        in_channel=4,
        bc=16,
        out_channel=4,
        high_res_single_conv=False,
    ):
        super().__init__()
        _ = num_res_enc, num_res_dec  # API 兼容 MIMFF_only_slim
        base_channel = int(bc)

        self.head = BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1)
        if high_res_single_conv:
            self.body = EBlockSingleConv(base_channel, num_res)
        else:
            self.body = EBlock(base_channel, num_res)
        self.tail = BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1)

    def forward(self, x):
        z = self.head(x)
        z = self.body(z)
        return self.tail(z)


class Unet_slim(nn.Module):
    def __init__(
        self,
        num_res=4,
        num_res_enc=None,
        num_res_dec=None,
        in_channel=4,
        bc=16,
        out_channel=4,
        high_res_single_conv=False,
    ):
        super().__init__()

        def _expand_3(v):
            if isinstance(v, (list, tuple)):
                if len(v) != 3:
                    raise ValueError(f"num_res 需要是 int 或长度为3的序列，但得到 len={len(v)}")
                return [int(x) for x in v]
            return [int(v), int(v), int(v)]

        n_enc = _expand_3(num_res if num_res_enc is None else num_res_enc)
        n_dec = _expand_3(num_res if num_res_dec is None else num_res_dec)
        base_channel = bc

        if high_res_single_conv:
            self.Encoder = nn.ModuleList([
                EBlockSingleConv(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlockSingleConv(base_channel, n_dec[2]),
            ])
        else:
            self.Encoder = nn.ModuleList([
                EBlock(base_channel, n_enc[0]),
                EBlock(base_channel * 2, n_enc[1]),
                EBlock(base_channel * 4, n_enc[2]),
            ])
            self.Decoder = nn.ModuleList([
                DBlock(base_channel * 4, n_dec[0]),
                DBlock(base_channel * 2, n_dec[1]),
                DBlock(base_channel, n_dec[2]),
            ])

        self.feat_extract = nn.ModuleList([
            BasicConv(in_channel, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 2, base_channel * 4, kernel_size=3, relu=True, stride=2),
            Upsample(base_channel * 4),
            Upsample(base_channel * 2),
            BasicConv(base_channel, out_channel, kernel_size=3, relu=False, stride=1),
        ])

        self.Skip1 = BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1)
        self.Skip2 = BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1)

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

    def forward(self, x):
        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.Encoder[2](z)

        z = self.Decoder[0](z)
        z = self.feat_extract[3](z)

        z = torch.cat([z, res2], dim=1)
        z = self.Skip1(z)
        z = self.Decoder[1](z)
        z = self.feat_extract[4](z)

        z = torch.cat([z, res1], dim=1)
        z = self.Skip2(z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)

        return z+x
