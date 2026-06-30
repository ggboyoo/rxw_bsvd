# FWTSInfer: streaming inference counterpart of FWTS (cf. BSVDRaw vs TSN).

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from basicsr.utils.registry import ARCH_REGISTRY

from .causal_flow_raw_arch import (
    MultiStageFlowAwareDenoiser,
    PreDenoiser,
    build_flow_estimator,
)
from .fwts_arch import (
    extract_flow_estimator_state_dict,
    load_pretrained_flow_estimator,
    strip_flow_estimator_keys,
)


def _build_fwts_submodules(cfg: Dict[str, Any]) -> Tuple[PreDenoiser, nn.Module, MultiStageFlowAwareDenoiser]:
    """Shared backbone with :class:`FWTS` (same state_dict keys for weight loading)."""
    in_ch = int(cfg["in_ch"])
    chns_tuple = tuple(cfg["chns"]) if isinstance(cfg["chns"], (list, tuple)) else (32, 64, 128)
    pre_denoiser = PreDenoiser(
        in_ch=in_ch,
        hidden_ch=int(cfg["pre_hidden_ch"]),
        num_blocks=int(cfg["pre_num_blocks"]),
    )
    flow_estimator = build_flow_estimator(cfg, in_ch=in_ch)
    denoiser = MultiStageFlowAwareDenoiser(
        stage_num=int(cfg["stage_num"]),
        chns=chns_tuple,
        in_ch=in_ch,
        out_ch=int(cfg["out_ch"]),
        shift_input=bool(cfg["shift_input"]),
        norm=str(cfg["norm"]),
        act=str(cfg["act"]),
        interm_ch=int(cfg["interm_ch"]),
        blind=bool(cfg["blind"]),
        shift_div=int(cfg["shift_div"]),
        shift_ratio=cfg.get("shift_ratio"),
        enable_shift=bool(cfg.get("enable_shift", True)),
        align_corners=bool(cfg["align_corners"]),
    )
    return pre_denoiser, flow_estimator, denoiser


def _normalize_fwts_cfg(
    num_segments: int = 11,
    stage_num: int = 2,
    in_ch: int = 4,
    out_ch: int = 4,
    chns: Tuple[int, int, int] = (32, 64, 128),
    pre_hidden_ch: int = 24,
    pre_num_blocks: int = 2,
    max_flow: float = 16.0,
    shift_div: int = 8,
    shift_ratio: Optional[float] = None,
    enable_shift: bool = True,
    shift_input: bool = False,
    norm: str = "bn",
    act: str = "relu",
    interm_ch: int = 30,
    blind: bool = False,
    align_corners: bool = True,
    net2d_opt: Optional[dict] = None,
    **kwargs,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "num_segments": num_segments,
        "stage_num": stage_num,
        "in_ch": in_ch,
        "out_ch": out_ch,
        "chns": chns,
        "pre_hidden_ch": pre_hidden_ch,
        "pre_num_blocks": pre_num_blocks,
        "max_flow": max_flow,
        "shift_div": shift_div,
        "shift_ratio": shift_ratio,
        "enable_shift": enable_shift,
        "shift_input": shift_input,
        "norm": norm,
        "act": act,
        "interm_ch": interm_ch,
        "blind": blind,
        "align_corners": align_corners,
    }
    if net2d_opt:
        cfg.update(net2d_opt)
    cfg.update(kwargs)
    return cfg


def _load_checkpoint_state(
    path: str,
    param_key: Optional[str] = "params",
) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(ckpt)}")
    if param_key is not None and param_key in ckpt and isinstance(ckpt[param_key], dict):
        sd = ckpt[param_key]
    elif "params" in ckpt and isinstance(ckpt["params"], dict):
        sd = ckpt["params"]
    elif "params_ema" in ckpt and isinstance(ckpt["params_ema"], dict):
        sd = ckpt["params_ema"]
    else:
        sd = ckpt
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            out[k] = v
    return out


def _is_flow_only_state_dict(state: Dict[str, torch.Tensor]) -> bool:
    """True if checkpoint has flow_estimator (or bare flow) weights only."""
    has_flow = False
    has_other = False
    for k in state:
        key = k[7:] if k.startswith("module.") else k
        if key.startswith("flow_estimator."):
            has_flow = True
        elif key.startswith(("pre_denoiser.", "denoiser.")):
            has_other = True
    if has_other:
        return False
    try:
        extract_flow_estimator_state_dict(state, param_key=None)
        return True
    except KeyError:
        return False


@ARCH_REGISTRY.register()
class FWTSInfer(nn.Module):
    """
    Causal streaming RAW denoiser (FWTS training weights).

    Only caches **one** previous pre-denoised frame for flow; one previous
    stage-1 output for the second denoiser stage::

        pre_t = PreDenoiser(raw_t)
        flow_{t-1} = FlowEstimator(pre_{t-1}, pre_t)   # needs cached pre_{t-1}
        out_t      = Denoiser(pre_{t-1}, pre_t, flow)  # 2-frame window, take frame 1

    Matches the local temporal receptive field of flow-guided shift (t-1 -> t).
    """

    def __init__(
        self,
        num_segments: int = 11,
        stage_num: int = 2,
        in_ch: int = 4,
        out_ch: int = 4,
        chns: Tuple[int, int, int] = (32, 64, 128),
        pre_hidden_ch: int = 24,
        pre_num_blocks: int = 2,
        max_flow: float = 16.0,
        shift_div: int = 8,
        shift_ratio: Optional[float] = None,
        enable_shift: bool = True,
        shift_input: bool = False,
        norm: str = "bn",
        act: str = "relu",
        interm_ch: int = 30,
        blind: bool = False,
        align_corners: bool = True,
        net2d_opt: Optional[dict] = None,
        pretrain_ckpt: Optional[str] = None,
        pretrain_flow_ckpt: Optional[str] = None,
        strict_load_flow: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        cfg = _normalize_fwts_cfg(
            num_segments=num_segments,
            stage_num=stage_num,
            in_ch=in_ch,
            out_ch=out_ch,
            chns=chns,
            pre_hidden_ch=pre_hidden_ch,
            pre_num_blocks=pre_num_blocks,
            max_flow=max_flow,
            shift_div=shift_div,
            shift_ratio=shift_ratio,
            enable_shift=enable_shift,
            shift_input=shift_input,
            norm=norm,
            act=act,
            interm_ch=interm_ch,
            blind=blind,
            align_corners=align_corners,
            net2d_opt=net2d_opt,
            **kwargs,
        )

        pretrain_flow_ckpt = cfg.pop("pretrain_flow_ckpt", pretrain_flow_ckpt)
        strict_load_flow = bool(cfg.pop("strict_load_flow", strict_load_flow))

        self.num_segments = int(cfg["num_segments"])
        self.stage_num = int(cfg["stage_num"])
        self.in_ch = int(cfg["in_ch"])
        self.out_ch = int(cfg["out_ch"])
        self.shift_num = 0

        print("=> FWTSInfer: streaming RAW denoiser (1-frame pre cache for flow)")

        self.max_flow = float(cfg["max_flow"])
        self.pre_denoiser, self.flow_estimator, self.denoiser = _build_fwts_submodules(cfg)
        self._prev_pre: Optional[torch.Tensor] = None
        self._prev_s1: Optional[torch.Tensor] = None
        self.last_flow: Optional[torch.Tensor] = None

        # Deferred until after DenoisingModel loads path.pretrain_network_g (see apply_pretrained_weights).
        self._pending_init_ckpt: Optional[str] = pretrain_ckpt
        self._pending_flow_ckpt: Optional[str] = pretrain_flow_ckpt
        self._strict_load_flow: bool = strict_load_flow

    def reset(self) -> None:
        self._prev_pre = None
        self._prev_s1 = None
        self.last_flow = None

    @staticmethod
    def _empty_flow(ref_seq: torch.Tensor) -> torch.Tensor:
        n, f, _, h, w = ref_seq.shape
        return ref_seq.new_zeros(n, 0, 2, h, w)

    def _run_stage(self, stage_idx: int, in_seq: torch.Tensor, flow_seq: torch.Tensor) -> torch.Tensor:
        return self.denoiser.stages[stage_idx](in_seq, flow_seq)

    def _run_all_stages(self, in_seq: torch.Tensor, flow_seq: torch.Tensor) -> torch.Tensor:
        x = in_seq
        for stage in self.denoiser.stages:
            x = stage(x, flow_seq)
        return x

    @torch.no_grad()
    def feedin_one_element(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        Feed one noisy packed-RAW frame ``[B, 4, H, W]``.

        Returns denoised ``[B, 4, H, W]`` or ``None`` when ``x is None``.
        """
        if x is None:
            return None

        if x.dim() != 4:
            raise ValueError(f"FWTSInfer expects [B,4,H,W], got {tuple(x.shape)}")

        pre = self.pre_denoiser(x.unsqueeze(1))[:, 0]

        if self._prev_pre is None:
            pre_seq = pre.unsqueeze(1)
            flow = self._empty_flow(pre_seq)
            self.last_flow = None
            out = self._run_all_stages(pre_seq, flow)[:, 0]
            if self.stage_num >= 1:
                self._prev_s1 = self._run_stage(0, pre_seq, flow)[:, 0]
        else:
            pre_pair = torch.stack([self._prev_pre, pre], dim=1)
            flow = self.flow_estimator(pre_pair)
            # flow[:, 0]: pre_{t-1} -> pre_t at full resolution [B, 2, H, W]
            self.last_flow = flow[:, 0].detach()
            s1_pair = self._run_stage(0, pre_pair, flow)
            s1_curr = s1_pair[:, 1]
            if self.stage_num == 1:
                out = s1_curr
            else:
                s2_pair = torch.stack([self._prev_s1, s1_curr], dim=1)
                out = self._run_stage(1, s2_pair, flow)[:, 1]
            self._prev_s1 = s1_curr

        self._prev_pre = pre.detach()
        return out

    def forward(
        self,
        input: torch.Tensor,
        noise_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``[N, F, C, H, W]`` in -> same shape out (via :meth:`streaming_forward`)."""
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2)
        n, f, c, h, w = input.shape
        flat = input.reshape(n * f, c, h, w)
        out_flat = self.streaming_forward(flat)
        return out_flat.reshape(n, f, c, h, w)

    @torch.no_grad()
    def streaming_forward(self, input_seq: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
        """Frame-by-frame causal inference; no warm-up / flush frames (shift_num=0)."""
        if isinstance(input_seq, torch.Tensor):
            n = input_seq.shape[0]
            input_seq = [input_seq[i : i + 1] for i in range(n)]
        assert isinstance(input_seq, list)

        self.reset()
        out_list: List[torch.Tensor] = []
        for x in input_seq:
            y = self.feedin_one_element(x)
            if y is not None:
                out_list.append(y)
        self.reset()
        return torch.cat(out_list, dim=0)

    def load_pretrained_flow_estimator(
        self,
        ckpt_path: str,
        strict: Optional[bool] = None,
        param_key: Optional[str] = "params",
    ) -> Tuple[List[str], List[str]]:
        """Load flow branch from FWTSFlow / FWTS / flow-only ``net_g`` checkpoint."""
        if strict is None:
            strict = self._strict_load_flow
        missing, unexpected = load_pretrained_flow_estimator(
            self.flow_estimator,
            ckpt_path,
            strict=strict,
            param_key=param_key,
        )
        print(
            f"=> FWTSInfer: FlowEstimator from {ckpt_path} "
            f"(strict={strict}, missing={len(missing)}, unexpected={len(unexpected)})"
        )
        return missing, unexpected

    def apply_pretrained_weights(self) -> None:
        """
        Apply weights deferred from YAML.

        Call after ``path.pretrain_network_g`` (e.g. from :class:`DenoisingModel`):
        init ckpt first, then ``pretrain_flow_ckpt`` overrides flow.
        """
        if self._pending_init_ckpt:
            self.load(self._pending_init_ckpt, strict=False)
            self._pending_init_ckpt = None
        if self._pending_flow_ckpt:
            self.load_pretrained_flow_estimator(self._pending_flow_ckpt)
            self._pending_flow_ckpt = None

    def load(
        self,
        path: str,
        strict: bool = True,
        skip_flow_estimator: bool = False,
        param_key: Optional[str] = "params",
    ) -> None:
        """
        Load checkpoint into FWTSInfer.

        - Full FWTS / FWTSInfer ``net_g``: all submodules (or skip flow via ``skip_flow_estimator``).
        - FWTSFlow / flow-only: ``flow_estimator`` only (auto-detected).
        """
        state = _load_checkpoint_state(path, param_key=param_key)

        if _is_flow_only_state_dict(state):
            flow_sd = extract_flow_estimator_state_dict(state, param_key=None)
            missing, unexpected = self.flow_estimator.load_state_dict(flow_sd, strict=strict)
            print(f"FWTSInfer: flow-only load from {path}")
            if missing:
                print("  missing keys:", missing)
            if unexpected:
                print("  unexpected keys:", unexpected)
            return

        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            nk = k[7:] if k.startswith("module.") else k
            cleaned[nk] = v
        if skip_flow_estimator:
            cleaned = strip_flow_estimator_keys(cleaned)
            print(f"FWTSInfer: load {path} (skip flow_estimator, strict={strict})")
        else:
            print(f"FWTSInfer: full load from {path} (strict={strict})")
        missing, unexpected = self.load_state_dict(cleaned, strict=strict)
        if missing:
            print("  missing keys:", missing)
        if unexpected:
            print("  unexpected keys:", unexpected)
