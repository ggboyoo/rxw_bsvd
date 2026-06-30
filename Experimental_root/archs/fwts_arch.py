# FWTS: Flow-guided Temporal Shift RAW denoiser (TSN-style sequence API)

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from basicsr.utils.registry import ARCH_REGISTRY

from .causal_flow_raw_arch import (
    MultiStageFlowAwareDenoiser,
    PreDenoiser,
    build_flow_estimator,
)
from .spynet_flow_estimator import SPyNetFlowEstimator


def _strip_module_prefix(key: str) -> str:
    return key[7:] if key.startswith("module.") else key


def extract_flow_estimator_state_dict(
    checkpoint: Union[str, Dict[str, Any]],
    param_key: Optional[str] = "params",
) -> Dict[str, torch.Tensor]:
    """
    Extract flow-estimator (SPyNet) weights from a checkpoint.

    Supports:
        - FWTSFlow / FWTS ``net_g`` dicts (keys ``flow_estimator.*``)
        - bare SPyNet / flow module state dicts
    """
    if isinstance(checkpoint, str):
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Flow checkpoint not found: {checkpoint}")
        checkpoint = torch.load(checkpoint, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(checkpoint)}")

    sd: Dict[str, Any] = checkpoint
    if param_key is not None and param_key in sd and isinstance(sd[param_key], dict):
        sd = sd[param_key]
    elif "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]

    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = _strip_module_prefix(k)
        if key.startswith("flow_estimator."):
            out[key[len("flow_estimator.") :]] = v
        elif key.startswith("spynet."):
            out[key] = v
        elif not any(
            key.startswith(p)
            for p in ("pre_denoiser.", "denoiser.", "module.pre_denoiser.", "module.denoiser.")
        ):
            # Bare SPyNet ckpt (no submodule prefix).
            out[key] = v

    if len(out) == 0:
        raise KeyError(
            "No flow_estimator weights in checkpoint. "
            "Expected keys like 'flow_estimator.*' (FWTSFlow/FWTS net_g), "
            "'spynet.*', or bare flow module keys."
        )
    return out


def strip_flow_estimator_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove ``flow_estimator.*`` entries (for loading full FWTS without touching flow)."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        key = _strip_module_prefix(k)
        if not key.startswith("flow_estimator."):
            out[k] = v
    return out


def load_pretrained_flow_estimator(
    flow_estimator: nn.Module,
    ckpt_path: str,
    strict: bool = False,
    param_key: Optional[str] = "params",
) -> Tuple[List[str], List[str]]:
    """
    Load weights into ``flow_estimator`` from FWTSFlow / FWTS / flow-only / SPyNet checkpoint.

    Returns:
        (missing_keys, unexpected_keys) from :meth:`load_state_dict`.
    """
    if isinstance(flow_estimator, SPyNetFlowEstimator):
        state = extract_flow_estimator_state_dict(ckpt_path, param_key=param_key)
        spynet_only = all(
            k.startswith("basic_module.") or k.startswith("spynet.")
            for k in state
        )
        if spynet_only and not any(k.startswith("spynet.") for k in state):
            return flow_estimator.load_spynet_weights(ckpt_path, strict=strict)
        remapped = {}
        for k, v in state.items():
            key = k[len("spynet.") :] if k.startswith("spynet.") else k
            remapped[key] = v
        if all(k.startswith("basic_module.") for k in remapped):
            return flow_estimator.load_spynet_weights(ckpt_path, strict=strict)
        return flow_estimator.load_state_dict(remapped, strict=strict)

    raise TypeError(
        f"load_pretrained_flow_estimator expects SPyNetFlowEstimator, got {type(flow_estimator)}"
    )


@ARCH_REGISTRY.register()
class FWTS(nn.Module):
    """
    Flow-guided Temporal Shift RAW denoiser.

    Mirrors :class:`TSN` clip-level API:
        input:  [N, F, 4, H, W] or [N*F, 4, H, W]
        output: same layout

    Forward (batch-parallel over time, no recurrent state)::

        raw_seq  -> [optional PreDenoiser] -> flow_input_seq
        flow_input_seq -> SPyNetFlowEstimator -> flow_seq
        (flow_input_seq, flow_seq) -> MultiStageFlowAwareDenoiser -> denoised_seq

    When ``use_pre_denoiser=False`` (default), flow and denoiser both operate on noisy RAW.
    Flow past-shift runs inside :class:`FWSBlock` within DownFlowBlock / UpFlowBlock.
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
        use_pre_denoiser: bool = False,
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
        pretrain_flow_ckpt: Optional[str] = None,
        strict_load_flow: bool = False,
        freeze_flow_estimator: bool = False,
        spynet_pretrained: Optional[str] = None,
        freeze_spynet: Optional[bool] = None,
        isp_r_gain: float = 1.8,
        isp_b_gain: float = 1.5,
        isp_gamma: float = 2.2,
        isp_ccm: Optional[list] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        cfg: Dict[str, Any] = {
            "num_segments": num_segments,
            "stage_num": stage_num,
            "in_ch": in_ch,
            "out_ch": out_ch,
            "chns": chns,
            "pre_hidden_ch": pre_hidden_ch,
            "pre_num_blocks": pre_num_blocks,
            "use_pre_denoiser": use_pre_denoiser,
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
            "spynet_pretrained": spynet_pretrained,
            "freeze_spynet": freeze_spynet,
            "isp_r_gain": isp_r_gain,
            "isp_b_gain": isp_b_gain,
            "isp_gamma": isp_gamma,
            "isp_ccm": isp_ccm,
        }
        if net2d_opt:
            cfg.update(net2d_opt)
        cfg.update(kwargs)

        pretrain_flow_ckpt = cfg.pop("pretrain_flow_ckpt", pretrain_flow_ckpt)
        strict_load_flow = bool(cfg.pop("strict_load_flow", strict_load_flow))
        freeze_flow_estimator = bool(cfg.pop("freeze_flow_estimator", freeze_flow_estimator))
        if cfg.get("freeze_spynet") is None:
            cfg["freeze_spynet"] = freeze_flow_estimator

        self.reshape = True
        self.num_segments = int(cfg["num_segments"])
        self.in_ch = int(cfg["in_ch"])
        self.out_ch = int(cfg["out_ch"])
        self.use_pre_denoiser = bool(cfg.get("use_pre_denoiser", False))
        self.last_aux: Optional[Dict[str, Any]] = None

        print("=> FWTS: Flow-guided Temporal Shift RAW denoiser (clip-parallel)")

        if self.use_pre_denoiser:
            self.pre_denoiser = PreDenoiser(
                in_ch=self.in_ch,
                hidden_ch=int(cfg["pre_hidden_ch"]),
                num_blocks=int(cfg["pre_num_blocks"]),
            )
            print("=> FWTS: PreDenoiser enabled (flow + denoiser on pre-denoised RAW)")
        else:
            self.pre_denoiser = None
            print("=> FWTS: PreDenoiser disabled (flow + denoiser on noisy RAW)")
        if cfg.get("freeze_spynet") is None:
            cfg["freeze_spynet"] = freeze_flow_estimator
        freeze_flow_estimator = bool(cfg["freeze_spynet"])
        self.flow_estimator = build_flow_estimator(cfg, in_ch=self.in_ch)
        self._pending_flow_ckpt: Optional[str] = pretrain_flow_ckpt
        self._strict_load_flow = strict_load_flow
        self.freeze_flow_estimator = freeze_flow_estimator
        if freeze_flow_estimator:
            for p in self.flow_estimator.parameters():
                p.requires_grad = False
            print(
                f"=> FWTS: SPyNet flow ({type(self.flow_estimator).__name__}), frozen"
            )
        else:
            print(
                f"=> FWTS: SPyNet flow ({type(self.flow_estimator).__name__}), trainable"
            )

        chns_tuple = tuple(cfg["chns"]) if isinstance(cfg["chns"], (list, tuple)) else (32, 64, 128)
        self.denoiser = MultiStageFlowAwareDenoiser(
            stage_num=int(cfg["stage_num"]),
            chns=chns_tuple,
            in_ch=self.in_ch,
            out_ch=self.out_ch,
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

    def reset(self) -> None:
        self.last_aux = None

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_flow_estimator:
            self.flow_estimator.eval()
        return self

    def _flow_input_seq(self, raw_seq: torch.Tensor) -> torch.Tensor:
        if self.pre_denoiser is not None:
            return self.pre_denoiser(raw_seq)
        return raw_seq

    def estimate_flow(
        self,
        seq: torch.Tensor,
        apply_pre_denoiser: bool = False,
    ) -> torch.Tensor:
        """
        Predict pairwise optical flow on ``seq``.

        GT supervision uses ``apply_pre_denoiser=False`` so teacher flow is computed
        directly on clean RAW without altering its distribution.
        """
        video, _ = self._to_video(seq, self.num_segments)
        if apply_pre_denoiser and self.pre_denoiser is not None:
            video = self.pre_denoiser(video)
        return self.flow_estimator(video)

    def load_pretrained_flow_estimator(
        self,
        ckpt_path: str,
        strict: Optional[bool] = None,
        param_key: Optional[str] = "params",
    ) -> Tuple[List[str], List[str]]:
        """Load ``flow_estimator`` from FWTSFlow / FWTS checkpoint."""
        if strict is None:
            strict = self._strict_load_flow
        missing, unexpected = load_pretrained_flow_estimator(
            self.flow_estimator,
            ckpt_path,
            strict=strict,
            param_key=param_key,
        )
        print(
            f"=> FWTS: FlowEstimator from {ckpt_path} "
            f"(strict={strict}, missing={len(missing)}, unexpected={len(unexpected)})"
        )
        return missing, unexpected

    def load(
        self,
        path: str,
        strict: bool = True,
        skip_flow_estimator: bool = False,
        param_key: Optional[str] = "params",
    ) -> None:
        """Load full FWTS ckpt; optionally skip ``flow_estimator`` (load flow separately)."""
        ckpt = torch.load(path, map_location="cpu")
        if not isinstance(ckpt, dict):
            raise TypeError(f"Checkpoint must be a dict, got {type(ckpt)}")
        if param_key is not None and param_key in ckpt and isinstance(ckpt[param_key], dict):
            state = ckpt[param_key]
        elif "params" in ckpt and isinstance(ckpt["params"], dict):
            state = ckpt["params"]
        else:
            state = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}

        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            nk = _strip_module_prefix(k)
            cleaned[nk] = v
        if skip_flow_estimator:
            cleaned = strip_flow_estimator_keys(cleaned)
            print(f"=> FWTS: loading {path} (skip flow_estimator, strict={strict})")
        else:
            print(f"=> FWTS: loading {path} (strict={strict})")
        missing, unexpected = self.load_state_dict(cleaned, strict=strict)
        if missing:
            print("  missing keys:", missing)
        if unexpected:
            print("  unexpected keys:", unexpected)

    def apply_pretrained_weights(self) -> None:
        """Load deferred ``pretrain_flow_ckpt`` after main ``pretrain_network_g``."""
        if self._pending_flow_ckpt:
            self.load_pretrained_flow_estimator(self._pending_flow_ckpt)
            self._pending_flow_ckpt = None

    @staticmethod
    def _to_video(input: torch.Tensor, num_segments: int) -> Tuple[torch.Tensor, bool]:
        if input.dim() == 5:
            return input, True
        if input.dim() == 4:
            nf, c, h, w = input.shape
            if nf % num_segments != 0:
                raise ValueError(
                    f"FWTS: NT={nf} not divisible by num_segments={num_segments}"
                )
            n = nf // num_segments
            return input.view(n, num_segments, c, h, w), False
        raise ValueError(f"FWTS expects 4D or 5D input, got {tuple(input.shape)}")

    @staticmethod
    def _from_video(video: torch.Tensor, was_5d: bool) -> torch.Tensor:
        if was_5d:
            return video
        n, f, c, h, w = video.shape
        return video.reshape(n * f, c, h, w)

    def forward(
        self,
        input: torch.Tensor,
        noise_map: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        debug: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """
        Args:
            input: noisy RAW sequence.
            noise_map: optional, concat along C (TSN-compatible).
            return_aux: if True, return ``(output, aux_dict)``.
            debug: reserved; ignored unless extended later.

        Returns:
            denoised sequence, same layout as input.
        """
        del debug  # hook for future debug tensors
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2)

        raw_seq, was_5d = self._to_video(input, self.num_segments)

        flow_input_seq = self._flow_input_seq(raw_seq)
        flow_seq = self.flow_estimator(flow_input_seq)
        denoised_seq, stage_outputs = self.denoiser(flow_input_seq, flow_seq)

        out = self._from_video(denoised_seq, was_5d)

        if return_aux:
            aux = {
                "pre_denoised_seq": flow_input_seq if self.use_pre_denoiser else None,
                "flow_input_seq": flow_input_seq,
                "flow_seq": flow_seq,
                "stage_outputs": stage_outputs,
            }
            self.last_aux = aux
            return out, aux

        self.last_aux = None
        return out

    def forward_with_aux(
        self,
        input: torch.Tensor,
        noise_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Convenience wrapper: always returns ``(output, aux)``."""
        return self.forward(input, noise_map=noise_map, return_aux=True)
