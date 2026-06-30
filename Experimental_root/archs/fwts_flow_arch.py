# FWTSFlow: optional PreDenoiser + SPyNet flow (flow-only training / pretrain).

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn

from basicsr.utils.registry import ARCH_REGISTRY

from .causal_flow_raw_arch import PreDenoiser, _parse_max_flow, build_flow_estimator
from .fwts_arch import FWTS


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _normalize_flow_cfg(
    num_segments: int = 11,
    in_ch: int = 4,
    use_pre_denoiser: bool = False,
    pre_hidden_ch: int = 24,
    pre_num_blocks: int = 2,
    spynet_pretrained: Optional[str] = None,
    freeze_spynet: bool = True,
    max_flow: Optional[float] = None,
    align_corners: bool = True,
    isp_r_gain: float = 1.8,
    isp_b_gain: float = 1.5,
    isp_gamma: float = 2.2,
    isp_ccm: Optional[list] = None,
    net2d_opt: Optional[dict] = None,
    **kwargs,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "num_segments": num_segments,
        "in_ch": in_ch,
        "use_pre_denoiser": bool(use_pre_denoiser),
        "pre_hidden_ch": pre_hidden_ch,
        "pre_num_blocks": pre_num_blocks,
        "spynet_pretrained": spynet_pretrained,
        "freeze_spynet": freeze_spynet,
        "max_flow": _parse_max_flow(max_flow),
        "align_corners": align_corners,
        "isp_r_gain": isp_r_gain,
        "isp_b_gain": isp_b_gain,
        "isp_gamma": isp_gamma,
        "isp_ccm": isp_ccm,
    }
    if net2d_opt:
        cfg.update(net2d_opt)
    cfg.update(kwargs)
    return cfg


@ARCH_REGISTRY.register()
class FWTSFlow(nn.Module):
    """
    Flow-only branch of :class:`FWTS` (SPyNet on RAW).

    Forward (default, no pre-denoiser)::

        raw_seq -> SPyNetFlowEstimator -> flow_seq

    Optional ``use_pre_denoiser: true`` inserts PreDenoiser before flow.

    Supervision (in :class:`FlowTrainModel`): distill / warp / TV on ``flow_seq``.
    """

    def __init__(
        self,
        num_segments: int = 11,
        in_ch: int = 4,
        use_pre_denoiser: bool = False,
        pre_hidden_ch: int = 24,
        pre_num_blocks: int = 2,
        spynet_pretrained: Optional[str] = None,
        freeze_spynet: bool = True,
        max_flow: Optional[float] = None,
        align_corners: bool = True,
        isp_r_gain: float = 1.8,
        isp_b_gain: float = 1.5,
        isp_gamma: float = 2.2,
        isp_ccm: Optional[list] = None,
        net2d_opt: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        cfg = _normalize_flow_cfg(
            num_segments=num_segments,
            in_ch=in_ch,
            use_pre_denoiser=use_pre_denoiser,
            pre_hidden_ch=pre_hidden_ch,
            pre_num_blocks=pre_num_blocks,
            spynet_pretrained=spynet_pretrained,
            freeze_spynet=freeze_spynet,
            max_flow=max_flow,
            align_corners=align_corners,
            isp_r_gain=isp_r_gain,
            isp_b_gain=isp_b_gain,
            isp_gamma=isp_gamma,
            isp_ccm=isp_ccm,
            net2d_opt=net2d_opt,
            **kwargs,
        )
        self.num_segments = int(cfg["num_segments"])
        self.in_ch = int(cfg["in_ch"])
        self.use_pre_denoiser = bool(cfg["use_pre_denoiser"])
        self.align_corners = bool(cfg["align_corners"])
        self.last_aux: Optional[Dict[str, torch.Tensor]] = None

        self.pre_denoiser = None
        if self.use_pre_denoiser:
            self.pre_denoiser = PreDenoiser(
                in_ch=self.in_ch,
                hidden_ch=int(cfg["pre_hidden_ch"]),
                num_blocks=int(cfg["pre_num_blocks"]),
            )
        self.flow_estimator = build_flow_estimator(cfg, in_ch=self.in_ch)

        n_flow = _count_params(self.flow_estimator)
        if self.pre_denoiser is not None:
            n_pre = _count_params(self.pre_denoiser)
            print(
                f"=> FWTSFlow: PreDenoiser ({n_pre/1e3:.1f}K) + SPyNet ({n_flow/1e3:.1f}K)"
            )
        else:
            print(f"=> FWTSFlow: SPyNet only ({n_flow/1e3:.1f}K params)")

    def reset(self) -> None:
        self.last_aux = None

    def forward(
        self,
        input: torch.Tensor,
        noise_map: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2)

        raw_seq, _ = FWTS._to_video(input, self.num_segments)
        feat_seq = self.pre_denoiser(raw_seq) if self.pre_denoiser is not None else raw_seq
        flow_seq = self.flow_estimator(feat_seq)

        aux = {
            "pre_denoised_seq": feat_seq,
            "flow_seq": flow_seq,
        }
        self.last_aux = aux

        if return_aux:
            return feat_seq, aux
        return feat_seq
