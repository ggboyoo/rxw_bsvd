import torch
import torch.nn as nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, module, drop=0.0):
        super().__init__()
        self.module = module
        self.drop = float(drop)

    def forward(self, x):
        if self.training and self.drop > 0:
            keep = torch.rand(x.size(0), 1, 1, 1, device=x.device).ge_(self.drop)
            return x + self.module(x) * keep.div(1 - self.drop).detach()
        return x + self.module(x)


class SqueezeExciteNoBN(nn.Module):
    def __init__(self, channels, rd_ratio=0.25):
        super().__init__()
        rd_channels = max(1, int(channels * rd_ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, rd_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(rd_channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class RepVGGDWNoBN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=True)
        self.conv1 = nn.Conv2d(channels, channels, 1, 1, 0, groups=channels, bias=True)

    def forward(self, x):
        return self.conv3(x) + self.conv1(x) + x

    @torch.no_grad()
    def fuse(self):
        """Fuse the 3x3, 1x1, and identity branches into one depthwise conv."""
        conv = nn.Conv2d(
            in_channels=self.conv3.in_channels,
            out_channels=self.conv3.out_channels,
            kernel_size=3,
            stride=self.conv3.stride,
            padding=self.conv3.padding,
            dilation=self.conv3.dilation,
            groups=self.conv3.groups,
            bias=True,
            device=self.conv3.weight.device,
            dtype=self.conv3.weight.dtype,
        )

        conv1_weight = F.pad(self.conv1.weight, [1, 1, 1, 1])
        identity_weight = torch.zeros_like(self.conv3.weight)
        identity_weight[:, 0, 1, 1] = 1.0

        conv.weight.copy_(self.conv3.weight + conv1_weight + identity_weight)
        conv.bias.copy_(self.conv3.bias + self.conv1.bias)
        return conv


class RepViTBlock(nn.Module):
    """RepViT-style block for restoration, without BatchNorm."""

    def __init__(self, channels, kernel_size=3, expansion=2, use_se=False, drop=0.0):
        super().__init__()
        hidden_dim = int(channels * expansion)
        padding = (kernel_size - 1) // 2
        self.token_mixer = nn.Sequential(
            RepVGGDWNoBN(channels) if kernel_size == 3 else nn.Conv2d(
                channels, channels, kernel_size, 1, padding, groups=channels, bias=True),
            SqueezeExciteNoBN(channels, 0.25) if use_se else nn.Identity(),
        )
        self.channel_mixer = Residual(
            nn.Sequential(
                nn.Conv2d(channels, hidden_dim, 1, 1, 0, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden_dim, channels, 1, 1, 0, bias=True),
            ),
            drop=drop,
        )

    def forward(self, x):
        return self.channel_mixer(self.token_mixer(x))

    @torch.no_grad()
    def fuse(self):
        token_mixer = self.token_mixer[0]
        if isinstance(token_mixer, RepVGGDWNoBN):
            self.token_mixer[0] = token_mixer.fuse()
        return self


def make_repvit_stage(channels, num_blocks, kernel_size=3, expansion=2, use_se=False, drop=0.0):
    return nn.Sequential(
        *[
            RepViTBlock(
                channels=channels,
                kernel_size=kernel_size,
                expansion=expansion,
                use_se=use_se,
                drop=drop,
            )
            for _ in range(int(num_blocks))
        ]
    )


class DarkIRRepViT(nn.Module):
    """DarkIR U-Net scaffold whose encoder, middle, and decoder all use RepViT blocks."""

    def __init__(
        self,
        img_channel=3,
        width=32,
        middle_blk_num_enc=2,
        middle_blk_num_dec=2,
        enc_blk_nums=(1, 2, 3),
        dec_blk_nums=(3, 1, 1),
        repvit_kernel_size=3,
        repvit_expansion=2,
        repvit_use_se=False,
        repvit_drop=0.0,
    ):
        super().__init__()

        self.intro = nn.Conv2d(img_channel, width, 3, 1, 1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, 1, 1, bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        for num_blocks in enc_blk_nums:
            self.encoders.append(
                make_repvit_stage(
                    chan, num_blocks, repvit_kernel_size, repvit_expansion, repvit_use_se, repvit_drop)
            )
            self.downs.append(nn.Conv2d(chan, chan * 2, 2, 2, bias=True))
            chan *= 2

        self.middle_blks_enc = make_repvit_stage(
            chan, middle_blk_num_enc, repvit_kernel_size, repvit_expansion, repvit_use_se, repvit_drop)
        self.middle_blks_dec = make_repvit_stage(
            chan, middle_blk_num_dec, repvit_kernel_size, repvit_expansion, repvit_use_se, repvit_drop)

        for num_blocks in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(
                make_repvit_stage(
                    chan, num_blocks, repvit_kernel_size, repvit_expansion, repvit_use_se, repvit_drop)
            )

        self.padder_size = 2 ** len(self.encoders)
        self.side_out = nn.Conv2d(width * 2 ** len(self.encoders), img_channel, 3, 1, 1, bias=True)

    def forward(self, input, side_loss=False, use_adapter=None):
        _, _, h, w = input.shape
        input = self.check_image_size(input)

        x = self.intro(input)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)

        x_light = self.middle_blks_enc(x)
        if side_loss:
            out_side = self.side_out(x_light)

        x = self.middle_blks_dec(x_light) + x_light

        for decoder, up, skip in zip(self.decoders, self.ups, skips[::-1]):
            x = up(x)
            x = decoder(x + skip)

        out = self.ending(x) + input
        out = out[:, :, :h, :w]
        if side_loss:
            return out_side, out
        return out

    @torch.no_grad()
    def fuse(self):
        """Convert all re-parameterizable token mixers to deploy form."""
        self.eval()
        for module in self.modules():
            if isinstance(module, RepViTBlock):
                module.fuse()
        return self

    def check_image_size(self, x):
        _, _, h, w = x.size()
        pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, pad_w, 0, pad_h), value=0)


# Backward-compatible alias for existing imports/configs using models.darkir_self.DarkIR.
DarkIR = DarkIRRepViT
