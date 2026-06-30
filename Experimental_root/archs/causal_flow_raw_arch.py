"""
Flow-guided Temporal Shift RAW denoiser (clip-parallel, multi-stage U-Net).

Pipeline:
  noisy [N,F,4,H,W]
    -> [optional PreDenoiser] -> feat_seq
    -> SPyNetFlowEstimator -> flow_seq [N,F-1,2,H,W]
    -> MultiStageFlowAwareDenoiser(feat_seq, flow_seq)
         each stage: FlowAwareDenBlockRaw (U-Net; shift inside DownFlowBlock/UpFlowBlock)

No per-frame temporal recursion.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from Experimental_root.archs.archs_2d.wnet_models import (
    CvBlock,
    FWSBlock,
    InputCvBlock,
    OutputCvBlock,
    get_act_function,
    get_norm_function,
)
from Experimental_root.archs.flow_shift_ops import (
    flow_warp,
    resize_flow_to_feature_resolution,
)


# ---------------------------------------------------------------------------
# Sequence / flow utilities (batch-parallel, no temporal for-loop)
# ---------------------------------------------------------------------------


def seq_to_flat(seq: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    """[N, F, C, H, W] -> [N*F, C, H, W], returns (flat, N, F)."""
    n, f, c, h, w = seq.shape
    return seq.reshape(n * f, c, h, w), n, f


def flat_to_seq(flat: torch.Tensor, n: int, f: int) -> torch.Tensor:
    _, c, h, w = flat.shape
    return flat.view(n, f, c, h, w)


# ---------------------------------------------------------------------------
# PreDenoiser
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class PreDenoiser(nn.Module):
    """
    Lightweight clip pre-denoising.

    Residual formulation (chosen for stability with small magnitude RAW):
        pre_out = input + predicted_residual
    i.e. network predicts a correction delta, not plain noise.
    """

    def __init__(self, in_ch: int = 4, hidden_ch: int = 24, num_blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_ch) for _ in range(num_blocks)])
        self.head = nn.Conv2d(hidden_ch, in_ch, 3, padding=1, bias=True)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [N, F, 4, H, W] -> same shape."""
        flat, n, f = seq_to_flat(seq)
        h = self.stem(flat)
        h = self.blocks(h)
        pre_flat = flat + self.head(h)
        return flat_to_seq(pre_flat, n, f)


# ---------------------------------------------------------------------------
# Flow estimator factory (SPyNet only)
# ---------------------------------------------------------------------------


def _parse_max_flow(max_flow) -> Optional[float]:
    """YAML ``max_flow: ~`` -> unbounded flow magnitude clamp."""
    if max_flow is None:
        return None
    return float(max_flow)


def build_flow_estimator(cfg: Dict[str, Any], in_ch: int) -> nn.Module:
    """Build :class:`SPyNetFlowEstimator` (RGB via ISP when ``in_ch != 3``)."""
    from .spynet_flow_estimator import SPyNetFlowEstimator

    return SPyNetFlowEstimator(
        in_ch=in_ch,
        spynet_pretrained=cfg.get("spynet_pretrained"),
        freeze_spynet=bool(cfg.get("freeze_spynet", True)),
        flow_down_align_corners=bool(cfg.get("align_corners", True)),
        isp_r_gain=float(cfg.get("isp_r_gain", 1.8)),
        isp_b_gain=float(cfg.get("isp_b_gain", 1.5)),
        isp_gamma=float(cfg.get("isp_gamma", 2.2)),
        isp_ccm=cfg.get("isp_ccm"),
        max_flow=_parse_max_flow(cfg.get("max_flow")),
    )


def _apply_2d_on_seq(block: nn.Module, x_seq: torch.Tensor) -> torch.Tensor:
    """Run a plain 2D block on [N,F,C,H,W] -> [N,F,C',H',W']."""
    n, f, c, h, w = x_seq.shape
    x = x_seq.reshape(n * f, c, h, w)
    x = block(x)
    _, c2, h2, w2 = x.shape
    return x.reshape(n, f, c2, h2, w2)


# ---------------------------------------------------------------------------
# DownFlowBlock / UpFlowBlock (DownBlock/UpBlock + internal flow shift)
# ---------------------------------------------------------------------------


class DownFlowBlock(nn.Module):
    """DownBlock layout: downsample Conv; then FWSBlock (shift inside FWSBlock)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        shift_div: int = 8,
        align_corners: bool = True,
        enable_shift: bool = True,
        norm: str = "bn",
        bias: bool = True,
        act: str = "relu",
        fws_num: int = 2,
    ) -> None:
        super().__init__()
        norm_fn = get_norm_function(norm)
        act_fn = get_act_function(act)
        self.downsample = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=2, bias=bias)
        self.norm = norm_fn(out_ch)
        self.act = act_fn(inplace=True)
        self.fws = FWSBlock(
            out_ch,
            out_ch,
            num=fws_num,
            enable_shift=enable_shift,
            shift_div=shift_div,
            align_corners=align_corners,
            norm=norm,
            bias=bias,
            act=act,
        )

    def forward(self, x_seq: torch.Tensor, flow_seq: torch.Tensor) -> torch.Tensor:
        n, f, c, h, w = x_seq.shape
        x = x_seq.reshape(n * f, c, h, w)
        x = self.act(self.norm(self.downsample(x)))
        _, c2, h2, w2 = x.shape
        x_seq = x.reshape(n, f, c2, h2, w2)
        return self.fws(x_seq, flow_seq)


class UpFlowBlock(nn.Module):
    """UpBlock layout: FWSBlock; upsample Conv + PixelShuffle (shift inside FWSBlock)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        shift_div: int = 8,
        align_corners: bool = True,
        enable_shift: bool = True,
        norm: str = "bn",
        bias: bool = True,
        act: str = "relu",
        fws_num: int = 2,
    ) -> None:
        super().__init__()
        self.fws = FWSBlock(
            in_ch,
            in_ch,
            num=fws_num,
            enable_shift=enable_shift,
            shift_div=shift_div,
            align_corners=align_corners,
            norm=norm,
            bias=bias,
            act=act,
        )
        self.up_conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=bias)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x_seq: torch.Tensor, flow_seq: torch.Tensor) -> torch.Tensor:
        x_seq = self.fws(x_seq, flow_seq)
        n, f, c, h, w = x_seq.shape
        x = x_seq.reshape(n * f, c, h, w)
        x = self.pixel_shuffle(self.up_conv(x))
        _, c2, h2, w2 = x.shape
        return x.reshape(n, f, c2, h2, w2)


# ---------------------------------------------------------------------------
# FlowAwareDenBlockRaw
# ---------------------------------------------------------------------------


class FlowAwareDenBlockRaw(nn.Module):
    """DenBlockRaw layout; flow shift lives inside DownFlowBlock / UpFlowBlock."""

    def __init__(
        self,
        chns: Tuple[int, int, int] = (32, 64, 128),
        in_ch: int = 4,
        out_ch: int = 4,
        shift_input: bool = False,
        norm: str = "bn",
        bias: bool = True,
        act: str = "relu",
        interm_ch: int = 30,
        blind: bool = False,
        shift_div: int = 8,
        shift_ratio: Optional[float] = None,
        enable_shift: bool = True,
        align_corners: bool = True,
    ) -> None:
        super().__init__()
        self.chs_lyr0, self.chs_lyr1, self.chs_lyr2 = chns
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.residual_ch = min(in_ch, out_ch)

        if shift_ratio is not None:
            shift_div = max(1, int(round(1.0 / float(shift_ratio))))

        flow_kw = dict(
            shift_div=shift_div,
            align_corners=align_corners,
            enable_shift=enable_shift,
            norm=norm,
            bias=bias,
            act=act,
        )

        if shift_input:
            self.inc = CvBlock(in_ch=in_ch, out_ch=self.chs_lyr0, norm=norm, bias=bias, act=act)
        else:
            self.inc = InputCvBlock(
                num_in_frames=1,
                out_ch=self.chs_lyr0,
                in_ch=in_ch,
                norm=norm,
                bias=bias,
                act=act,
                interm_ch=interm_ch,
                blind=blind,
            )
        self.downc0 = DownFlowBlock(in_ch=self.chs_lyr0, out_ch=self.chs_lyr1, **flow_kw)
        self.downc1 = DownFlowBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr2, **flow_kw)
        self.upc2 = UpFlowBlock(in_ch=self.chs_lyr2, out_ch=self.chs_lyr1, **flow_kw)
        self.upc1 = UpFlowBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr0, **flow_kw)
        self.outc = OutputCvBlock(in_ch=self.chs_lyr0, out_ch=out_ch, norm=norm, bias=bias, act=act)

        self.reset_params()

    @staticmethod
    def weight_init(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def reset_params(self) -> None:
        for m in self.modules():
            self.weight_init(m)

    def forward(self, in_seq: torch.Tensor, flow_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            in_seq: [N, F, C, H, W]
            flow_seq: [N, F-1, 2, H, W]
        Returns:
            out_seq: [N, F, C, H, W]
        """
        x0 = _apply_2d_on_seq(self.inc, in_seq)
        x1 = self.downc0(x0, flow_seq)
        x2 = self.downc1(x1, flow_seq)
        x2 = self.upc2(x2, flow_seq)
        x1 = self.upc1(x1 + x2, flow_seq)
        noise_pred = _apply_2d_on_seq(self.outc, x0 + x1)

        out_seq = in_seq.clone()
        out_seq[:, :, : self.residual_ch] = (
            in_seq[:, :, : self.residual_ch] - noise_pred[:, :, : self.residual_ch]
        )
        return out_seq


# ---------------------------------------------------------------------------
# MultiStageFlowAwareDenoiser
# ---------------------------------------------------------------------------


class MultiStageFlowAwareDenoiser(nn.Module):
    """WNetRaw-style multi-stage denoiser; each stage is FlowAwareDenBlockRaw."""

    def __init__(
        self,
        stage_num: int = 2,
        chns: Tuple[int, int, int] = (32, 64, 128),
        in_ch: int = 4,
        out_ch: int = 4,
        shift_input: bool = False,
        norm: str = "bn",
        act: str = "relu",
        interm_ch: int = 30,
        blind: bool = False,
        shift_div: int = 8,
        shift_ratio: Optional[float] = None,
        enable_shift: bool = True,
        align_corners: bool = True,
    ) -> None:
        super().__init__()
        self.stage_num = stage_num
        self.stages = nn.ModuleList(
            [
                FlowAwareDenBlockRaw(
                    chns=chns,
                    in_ch=in_ch,
                    out_ch=out_ch,
                    shift_input=shift_input,
                    norm=norm,
                    act=act,
                    interm_ch=interm_ch,
                    blind=blind,
                    shift_div=shift_div,
                    shift_ratio=shift_ratio,
                    enable_shift=enable_shift,
                    align_corners=align_corners,
                )
                for _ in range(stage_num)
            ]
        )
        self.reset_params()

    @staticmethod
    def weight_init(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def reset_params(self) -> None:
        for m in self.modules():
            self.weight_init(m)

    def forward(
        self,
        pre_seq: torch.Tensor,
        flow_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            pre_seq: [N, F, 4, H, W]
            flow_seq: [N, F-1, 2, H, W]
        Returns:
            final_seq, stage_outputs (list length stage_num)
        """
        x = pre_seq
        stage_outputs: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x, flow_seq)
            stage_outputs.append(x)
        return x, stage_outputs


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------


def tv_loss_flow(flow_seq: torch.Tensor) -> torch.Tensor:
    """TV on [N, F-1, 2, H, W] or [B, 2, H, W]."""
    if flow_seq.dim() == 5:
        dx = flow_seq[:, :, :, :, 1:] - flow_seq[:, :, :, :, :-1]
        dy = flow_seq[:, :, :, 1:, :] - flow_seq[:, :, :, :-1, :]
    elif flow_seq.dim() == 4:
        dx = flow_seq[:, :, :, 1:] - flow_seq[:, :, :, :-1]
        dy = flow_seq[:, :, 1:, :] - flow_seq[:, :, :-1, :]
    else:
        raise ValueError(f"Unsupported flow shape {tuple(flow_seq.shape)}")
    return dx.abs().mean() + dy.abs().mean()


def warp_loss_clean_seq(
    clean_seq: torch.Tensor,
    flow_seq: torch.Tensor,
    align_corners: bool = True,
) -> torch.Tensor:
    """L_warp = L1(warp(clean[:,:-1], flow), clean[:,1:])."""
    n, f, c, h, w = clean_seq.shape
    if f <= 1:
        return clean_seq.new_tensor(0.0)
    prev_flat = clean_seq[:, :-1].reshape(n * (f - 1), c, h, w)
    curr_flat = clean_seq[:, 1:].reshape(n * (f - 1), c, h, w)
    flow_flat = flow_seq.reshape(n * (f - 1), 2, h, w)
    warped = flow_warp(prev_flat, flow_flat, align_corners=align_corners)
    return F.l1_loss(warped, curr_flat)


# Suggested loss weights (for training scripts)
DEFAULT_LOSS_WEIGHTS = {
    "lambda_pre": 0.1,
    "lambda_warp": 0.05,
    "lambda_tv": 0.005,
    "lambda_stage": 0.5,
}
