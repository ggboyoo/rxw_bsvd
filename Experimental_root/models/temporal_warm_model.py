"""
Denoising model with temporal warm-up.

- past_only: clip [K past][core], loss on last ``core`` frames (causal / toFutureOnly).
- symmetric: clip [head][core][tail], loss on middle ``core`` only (bidirectional TSM).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from basicsr.utils.registry import MODEL_REGISTRY

from Experimental_root.models.denoising_model import DenoisingModel
from Experimental_root.models.validation_seq_infer_temporal_warm import denoise_seq_temporal_warm
from Experimental_root.utils.temporal_warm_opt import temporal_warm_head_tail, temporal_warm_mode_from_opt
from Experimental_root.utils.warmup_loss import effective_warmup_frames


def _slice_time_dim(tensor: Optional[torch.Tensor], warm_k: int) -> Optional[torch.Tensor]:
    if tensor is None or warm_k <= 0:
        return tensor
    if tensor.dim() == 5 and tensor.size(1) > warm_k:
        return tensor[:, warm_k:, ...].contiguous()
    if tensor.dim() == 4 and tensor.size(0) > warm_k:
        return tensor[warm_k:, ...].contiguous()
    return tensor


def _slice_time_both(
    tensor: Optional[torch.Tensor], head: int, tail: int
) -> Optional[torch.Tensor]:
    """Drop ``head`` frames from start and ``tail`` from end (symmetric warm loss)."""
    if tensor is None or (head <= 0 and tail <= 0):
        return tensor
    end = None if tail <= 0 else -tail
    if tensor.dim() == 5 and tensor.size(1) > head + tail:
        return tensor[:, head:end, ...].contiguous()
    if tensor.dim() == 4 and tensor.size(0) > head + tail:
        return tensor[head:end, ...].contiguous()
    return tensor


def _loss_crop_head_tail(opt: Dict[str, Any], warm_k: int, is_train: bool) -> Tuple[int, int]:
    phase = "train" if is_train else "val"
    phase_opt = opt.get(phase) or {}
    mode = phase_opt.get("temporal_warm_mode") or temporal_warm_mode_from_opt(opt)
    if phase_opt.get("temporal_warm_head") is not None:
        head = int(phase_opt["temporal_warm_head"])
        tail = int(phase_opt.get("temporal_warm_tail", 0))
        return head, tail
    return temporal_warm_head_tail(warm_k, mode)


def _slice_for_loss(
    tensor: Optional[torch.Tensor], opt: Dict[str, Any], warm_k: int, is_train: bool
) -> Optional[torch.Tensor]:
    head, tail = _loss_crop_head_tail(opt, warm_k, is_train)
    if tail > 0:
        return _slice_time_both(tensor, head, tail)
    return _slice_time_dim(tensor, head)


def _slice_aux(aux: Optional[Dict[str, Any]], head: int, tail: int = 0) -> Optional[Dict[str, Any]]:
    if aux is None or head <= 0 and tail <= 0:
        return aux
    out = dict(aux)
    if "pre_denoised_seq" in out:
        out["pre_denoised_seq"] = _slice_time_both(out["pre_denoised_seq"], head, tail)
    if "flow_seq" in out and out["flow_seq"] is not None:
        flow = out["flow_seq"]
        flow_tail = tail + 1 if tail > 0 else 1
        if flow.dim() == 5 and flow.size(1) > head + tail:
            out["flow_seq"] = flow[:, head:-flow_tail, ...].contiguous()
        elif flow.dim() == 5 and flow.size(1) > head:
            out["flow_seq"] = flow[:, head:-1, ...].contiguous()
    if "stage_outputs" in out and isinstance(out["stage_outputs"], list):
        out["stage_outputs"] = [_slice_time_both(t, head, tail) for t in out["stage_outputs"]]
    return out


@MODEL_REGISTRY.register()
class DenoisingModelTemporalWarm(DenoisingModel):
    """
    Temporal warm-up wrapper for clip-based TSN / FWTS training.

    Config (either key accepted):
        train.temporal_warm_k / train.temporal_warmup_frames
        val.temporal_warm_k   (defaults to train value)
        temporal_warm_mode: ``past_only`` | ``symmetric`` (auto from shift_type)

    Data should provide ``temp_patch_size`` / ``num_segments`` = core_frames + K.
    Loss uses middle ``core_frames`` timesteps (symmetric: drop head+tail; past_only: drop prefix K).
    """

    def __init__(self, opt):
        super().__init__(opt)
        train_opt = opt.get("train", {})
        val_opt = opt.get("val", {})
        self.temporal_warm_mode = temporal_warm_mode_from_opt(opt)
        self.temporal_warm_k_train = int(
            train_opt.get("temporal_warm_k", train_opt.get("temporal_warmup_frames", 0))
        )
        self.temporal_warm_k_val = int(
            val_opt.get("temporal_warm_k", val_opt.get("temporal_warmup_frames", self.temporal_warm_k_train))
        )
        self.core_frames = int(train_opt.get("core_temporal_frames", 0))
        if self.core_frames <= 0:
            net_opt = opt.get("network_g", {})
            ns = int(net_opt.get("num_segments", 0))
            self.core_frames = max(0, ns - self.temporal_warm_k_train)
        self.warm_head_train, self.warm_tail_train = _loss_crop_head_tail(
            opt, self.temporal_warm_k_train, is_train=True
        )
        self.warm_head_val, self.warm_tail_val = _loss_crop_head_tail(
            opt, self.temporal_warm_k_val, is_train=False
        )
        self.loss_warmup_frames = effective_warmup_frames(opt)
        net_opt = opt.get("network_g", {})
        delays = net_opt.get("temporal_delays", [])
        max_delay = max(int(d) for d in delays) if delays else 0
        ns = int(net_opt.get("num_segments", 0))
        supervised = self.core_frames if self.core_frames > 0 else (
            (ns - self.loss_warmup_frames) if ns > 0 else None
        )
        print(
            f"=> DenoisingModelTemporalWarm: mode={self.temporal_warm_mode}, "
            f"K_train={self.temporal_warm_k_train}, K_val={self.temporal_warm_k_val}, "
            f"head/tail_train={self.warm_head_train}/{self.warm_tail_train}, "
            f"head/tail_val={self.warm_head_val}/{self.warm_tail_val}, "
            f"core_frames={self.core_frames}, "
            f"temporal_delays={delays}, max_delay={max_delay}, "
            f"warmup_frames(loss)={self.loss_warmup_frames}, supervised_frames={supervised}"
        )

    def _warm_k(self) -> int:
        return self.temporal_warm_k_train if self.is_train else self.temporal_warm_k_val

    def _loss_warm_k(self) -> int:
        """Frames dropped before loss (warmup_frames overrides clip K when set)."""
        train_opt = self.opt.get("train", {})
        if train_opt.get("warmup_frames") is not None:
            return int(train_opt["warmup_frames"])
        if not self.is_train and self.opt.get("val", {}).get("warmup_frames") is not None:
            return int(self.opt["val"]["warmup_frames"])
        return self._warm_k()

    def optimize_parameters(self, current_iter):
        warm_k = self._loss_warm_k()
        if warm_k <= 0:
            return super().optimize_parameters(current_iter)

        self.optimizer_g.zero_grad()
        net_g = self.net_g.module if hasattr(self.net_g, "module") else self.net_g
        is_emvd = (net_g.__class__.__name__ == "EMVD") or hasattr(net_g, "main_denoise")

        use_g_value = self._use_g_value_input()
        cond_map = self.g_value if (use_g_value and self.g_value is not None) else self.noise_map
        return_aux = self.is_train and self._needs_aux_losses() and self._is_fwts_model()

        if is_emvd and (self.coeff_a is not None) and (self.coeff_b is not None):
            return super().optimize_parameters(current_iter)

        if is_emvd:
            return super().optimize_parameters(current_iter)

        if cond_map is not None:
            if return_aux:
                out = self.net_g(self.lq, cond_map, return_aux=True)
            else:
                out = self.net_g(self.lq, cond_map)
        else:
            if return_aux:
                out = self.net_g(self.lq, return_aux=True)
            else:
                out = self.net_g(self.lq)

        loss_dict = OrderedDict()
        aux = None

        if isinstance(out, tuple) and len(out) == 2:
            self.output, aux = out
        elif isinstance(out, dict) and "refine_out" in out:
            self.output_dict = out
            self.output = out["refine_out"]
        else:
            self.output = out
        if aux is None and return_aux:
            aux = getattr(net_g, "last_aux", None)

        loss_head, loss_tail = _loss_crop_head_tail(self.opt, warm_k, is_train=True)
        self.output = _slice_for_loss(self.output, self.opt, warm_k, is_train=True)
        aux = _slice_aux(aux, loss_head, loss_tail)
        gt = _slice_for_loss(self.gt, self.opt, warm_k, is_train=True)
        gt_seq = gt if (gt is not None and gt.dim() == 5) else None
        noise_map_loss = _slice_for_loss(self.noise_map, self.opt, warm_k, is_train=True)

        l_total = 0
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, gt)
            l_total += l_pix
            loss_dict["l_pix"] = l_pix

        if self._is_gg_model() and (noise_map_loss is not None):
            pred_noise_map = self._predict_noise_var_for_gg(net_g)
            if pred_noise_map is not None:
                if self.cri_pix:
                    l_noise_map = self.cri_pix(pred_noise_map, noise_map_loss)
                else:
                    l_noise_map = F.l1_loss(pred_noise_map, noise_map_loss)
                l_noise_map = l_noise_map * self.noise_map_loss_weight
                l_total += l_noise_map
                loss_dict["l_noise_map"] = l_noise_map

        if self.cri_rgb_pix and self.output is not None and gt is not None:
            pred_rgb = self._packed_raw_to_rgb_for_loss(self.output)
            gt_rgb = self._packed_raw_to_rgb_for_loss(gt)
            if pred_rgb is not None and gt_rgb is not None:
                l_rgb_pix = self.cri_rgb_pix(pred_rgb, gt_rgb)
                l_total += l_rgb_pix
                loss_dict["l_rgb_pix"] = l_rgb_pix

        if (
            self.cri_pre is not None
            and aux is not None
            and "pre_denoised_seq" in aux
            and gt_seq is not None
        ):
            l_pre = self.cri_pre(aux["pre_denoised_seq"], gt_seq)
            l_total += l_pre
            loss_dict["l_pre"] = l_pre

        if (
            self.cri_flow_warp is not None
            and aux is not None
            and "flow_seq" in aux
            and gt_seq is not None
        ):
            l_flow_warp = self._compute_flow_warp_loss(aux["flow_seq"], gt_seq, net_g)
            if l_flow_warp is not None:
                l_total += l_flow_warp
                loss_dict["l_flow_warp"] = l_flow_warp

        if self.cri_flow_tv is not None and aux is not None and "flow_seq" in aux:
            l_flow_tv = self.cri_flow_tv(aux["flow_seq"])
            l_total += l_flow_tv
            loss_dict["l_flow_tv"] = l_flow_tv

        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict["l_percep"] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict["l_style"] = l_style

        l_total.backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        # Always use configured K; do not infer from seq_len - core_frames (breaks full-sequence val).
        warm_k = self.temporal_warm_k_val
        if warm_k <= 0:
            return super().test()

        model_temporal = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g
        model_temporal.eval()
        is_emvd = (model_temporal.__class__.__name__ == "EMVD") or hasattr(
            model_temporal, "main_denoise"
        )
        coeff_a = self.coeff_a if is_emvd else None
        coeff_b = self.coeff_b if is_emvd else None

        with torch.no_grad():
            padded_lq, padding_list = self.padding_input(self.lq)
            use_g_value = self._use_g_value_input()
            cond_map = self.g_value if (use_g_value and self.g_value is not None) else self.noise_map
            if cond_map is not None:
                if cond_map.dim() >= 4 and cond_map.shape[-2:] == (1, 1):
                    if self.lq.dim() == 4:
                        _, _, h, w = self.lq.shape
                        cond_map = cond_map.expand(*cond_map.shape[:-2], h, w)
                    elif self.lq.dim() == 5:
                        _, _, _, h, w = self.lq.shape
                        cond_map = cond_map.expand(*cond_map.shape[:-2], h, w)
                padded_noise_map, _ = self.padding_input(cond_map)
            else:
                padded_noise_map = None

            temp_psz = int(self.opt["val"].get("temp_psz", -1))
            if temp_psz > 0 and temp_psz <= warm_k:
                raise ValueError(
                    f"val.temp_psz ({temp_psz}) must be > temporal_warm_k ({warm_k})"
                )

            denoised = denoise_seq_temporal_warm(
                padded_lq,
                padded_noise_map,
                temp_psz,
                model_temporal,
                temporal_warm_k=warm_k,
                core_frames=self.core_frames,
                temporal_warm_mode=self.temporal_warm_mode,
                warm_head=self.warm_head_val,
                warm_tail=self.warm_tail_val,
                future_buffer_len=self.opt["val"].get("future_buffer_len", 0),
                coeff_a=coeff_a,
                coeff_b=coeff_b,
            )
            self.output = denoised[None, ...]
            self.crop_output(padding_list)

        self.net_g.train()

    @staticmethod
    def _time_len(tensor: torch.Tensor) -> int:
        if tensor.dim() == 5:
            return int(tensor.size(1))
        if tensor.dim() == 4:
            return int(tensor.size(0))
        return 0

    def _align_visuals_to_result(self, out_dict: OrderedDict) -> OrderedDict:
        """Drop lq/gt prefix only when result is shorter (e.g. train clip); val full-seq keeps equal T."""
        lq = out_dict.get("lq")
        res = out_dict.get("result")
        if lq is None or res is None:
            return out_dict
        offset = self._time_len(lq) - self._time_len(res)
        if offset <= 0:
            return out_dict
        if self.temporal_warm_mode == "symmetric":
            out_dict["lq"] = _slice_time_both(out_dict["lq"], self.warm_head_train, self.warm_tail_train)
            if "gt" in out_dict:
                out_dict["gt"] = _slice_time_both(out_dict["gt"], self.warm_head_train, self.warm_tail_train)
        else:
            out_dict["lq"] = _slice_time_dim(out_dict["lq"], offset)
            if "gt" in out_dict:
                out_dict["gt"] = _slice_time_dim(out_dict["gt"], offset)
        return out_dict

    def get_current_visuals(self):
        return self._align_visuals_to_result(super().get_current_visuals())
