"""Train FWTSFlow: L1 warp alignment + flow TV only."""

from __future__ import annotations

import os
from collections import OrderedDict
from os import path as osp

import torch
import torch.nn.functional as F
from tqdm import tqdm

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.utils import get_root_logger, imwrite
from basicsr.utils.registry import MODEL_REGISTRY

from Experimental_root.models.denoising_model import DenoisingModel
from Experimental_root.teachers.sea_raft_flow_teacher import build_sea_raft_flow_teacher
from Experimental_root.utils.flow_vis import flow_to_bgr, warp_error_to_bgr


@MODEL_REGISTRY.register()
class FlowTrainModel(DenoisingModel):
    """
    Flow-only trainer for :class:`FWTSFlow`.

    Default: forward on clean pseudo-RAW (``gt`` after InvISP), no sensor noise.

    Losses (no teacher):
        - L1( warp(gt_{t-1}, flow_t), gt_t )
        - FlowTV(flow)

    With ``train.flow_teacher_opt.enable``:
        - packed RAW -> ISPTensor -> SEA-RAFT RGB flow -> downsample to packed grid as GT
        - L1( student_flow, teacher_flow ) + optional FlowTV
    """

    def _use_clean_gt_raw(self) -> bool:
        return bool(self.opt.get("train", {}).get("use_clean_gt_raw", True))

    def _flow_input(self) -> torch.Tensor:
        """Network input: clean GT RAW when ``train.use_clean_gt_raw`` (default True)."""
        if self._use_clean_gt_raw():
            if self.gt is None:
                raise RuntimeError(
                    "FlowTrainModel use_clean_gt_raw=True requires 'gt' in the batch."
                )
            return self.gt
        return self.lq

    def feed_data(self, data) -> None:
        super().feed_data(data)
        if self._use_clean_gt_raw() and self.gt is not None:
            self.lq = self.gt
        self.flow_gt = None
        if "flow_gt" in data:
            fg = data["flow_gt"].to(self.device)
            if fg.dim() == 5 and fg.size(0) == 1:
                fg = fg.squeeze(0)
            self.flow_gt = fg

    def init_training_settings(self) -> None:
        self.net_g.train()
        train_opt = self.opt["train"]

        self.ema_decay = train_opt.get("ema_decay", 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info("Use Exponential Moving Average with decay: %s", self.ema_decay)
            self.net_g_ema = build_network(self.opt["network_g"]).to(self.device)
            load_path = self.opt["path"].get("pretrain_network_g", None)
            if load_path is not None:
                self.load_network(
                    self.net_g_ema,
                    load_path,
                    self.opt["path"].get("strict_load_g", True),
                    "params_ema",
                )
            else:
                self.model_ema(0)
            self.net_g_ema.eval()

        self.cri_pix = None
        self.cri_perceptual = None
        self.cri_rgb_pix = None
        self.cri_pre = None

        if train_opt.get("flow_warp_opt"):
            self.cri_flow_warp = build_loss(train_opt["flow_warp_opt"]).to(self.device)
        else:
            self.cri_flow_warp = None

        if train_opt.get("flow_tv_opt"):
            self.cri_flow_tv = build_loss(train_opt["flow_tv_opt"]).to(self.device)
        else:
            self.cri_flow_tv = None

        teacher_opt = train_opt.get("flow_teacher_opt") or {}
        self.use_flow_teacher = bool(teacher_opt.get("enable", False))
        self.use_teacher_flow_only = bool(train_opt.get("use_teacher_flow_only", True))
        self.use_precomputed_flow_gt = bool(teacher_opt.get("use_precomputed_gt", True))
        self.flow_teacher = None
        self.cri_flow_distill = None
        if self.use_flow_teacher:
            if not train_opt.get("flow_distill_opt"):
                raise ValueError(
                    "flow_teacher_opt.enable requires train.flow_distill_opt (e.g. L1Loss)."
                )
            self.cri_flow_distill = build_loss(train_opt["flow_distill_opt"]).to(self.device)
            if self.use_precomputed_flow_gt:
                cache_root = teacher_opt.get("flow_gt_cache_root", "")
                get_root_logger().info(
                    "FlowTrainModel: use precomputed flow GT from cache (no SEA-RAFT on GPU). root=%s",
                    cache_root,
                )
            else:
                self.flow_teacher = build_sea_raft_flow_teacher(teacher_opt).to(self.device)
                self.flow_teacher.eval()
                get_root_logger().info(
                    "FlowTrainModel: SEA-RAFT teacher on GPU (distill GT on packed RAW grid)."
                )
            if self.use_teacher_flow_only:
                self.cri_flow_warp = None

        if (
            self.cri_flow_warp is None
            and self.cri_flow_tv is None
            and self.cri_flow_distill is None
        ):
            raise ValueError(
                "FlowTrainModel requires flow_warp_opt, flow_tv_opt, and/or flow_distill_opt."
            )

        train_pre = bool(train_opt.get("train_pre_denoiser", False))
        net_g = self.net_g.module if hasattr(self.net_g, "module") else self.net_g
        pre = getattr(net_g, "pre_denoiser", None)
        if pre is None:
            if train_pre:
                get_root_logger().warning(
                    "train_pre_denoiser=True but network has no PreDenoiser; ignored."
                )
        elif not train_pre:
            for param in pre.parameters():
                param.requires_grad = False
            get_root_logger().info("FWTSFlow: PreDenoiser frozen; only FlowEstimator is trained.")

        self.setup_optimizers()
        self.setup_schedulers()

    def _is_fwts_model(self) -> bool:
        net_g = self.net_g.module if hasattr(self.net_g, "module") else self.net_g
        return net_g.__class__.__name__ in {"FWTS", "FWTSFlow"}

    def _flow_warp_align_corners(self, net_g) -> bool:
        if hasattr(net_g, "align_corners"):
            return bool(net_g.align_corners)
        denoiser = getattr(net_g, "denoiser", None)
        if denoiser is not None and hasattr(denoiser, "align_corners"):
            return bool(denoiser.align_corners)
        return True

    def _isp_gains_for_teacher(self):
        r = getattr(self, "inv_isp_r_gain", None)
        b = getattr(self, "inv_isp_b_gain", None)
        if r is None:
            r = getattr(self, "rgb_isp_r_gain", 1.8)
        if b is None:
            b = getattr(self, "rgb_isp_b_gain", 1.5)
        return float(r), float(b)

    def _pad_flow_with_padding_list(
        self, flow_seq: torch.Tensor, padding_list: list
    ) -> torch.Tensor:
        """Apply the same reflect pad as ``padding_input`` (spatial only)."""
        pad_l, pad_r, pad_t, pad_b = padding_list[0:4]
        return F.pad(flow_seq, (pad_l, pad_r, pad_t, pad_b), mode="reflect")

    def _precomputed_flow_gt_for_val(
        self, padding_list: list, target_shape: torch.Size
    ) -> torch.Tensor:
        """Pad cached flow_gt to match student flow after validation padding."""
        if getattr(self, "flow_gt", None) is None:
            raise RuntimeError("flow_gt missing in validation batch")

        fg = self.flow_gt
        if fg.dim() == 5 and fg.size(0) == 1:
            fg = fg.squeeze(0)
        elif fg.dim() == 5:
            fg = fg[0]
        if fg.dim() == 3:
            fg = fg.unsqueeze(0)

        fg = self._pad_flow_with_padding_list(fg, padding_list)

        if len(target_shape) == 5 and fg.dim() == 4:
            fg = fg.unsqueeze(0)
        elif len(target_shape) == 4 and fg.dim() == 5 and fg.size(0) == 1:
            fg = fg.squeeze(0)

        if fg.shape[-2:] != target_shape[-2:]:
            th, tw = int(target_shape[-2]), int(target_shape[-1])
            fg = fg[..., :th, :tw]

        if fg.shape != target_shape:
            raise RuntimeError(
                f"Padded flow_gt {tuple(fg.shape)} != student flow {tuple(target_shape)}"
            )
        return fg

    def _get_teacher_flow_gt(self, gt_seq: torch.Tensor) -> torch.Tensor:
        if getattr(self, "flow_gt", None) is not None:
            flow_gt = self.flow_gt
            if flow_gt.dim() == 5:
                if flow_gt.size(0) != gt_seq.size(0):
                    flow_gt = flow_gt[: gt_seq.size(0)]
            elif flow_gt.dim() == 4:
                flow_gt = flow_gt.unsqueeze(0)
            if flow_gt.shape[-2:] != gt_seq.shape[-2:]:
                raise RuntimeError(
                    f"flow_gt spatial {flow_gt.shape[-2:]} != gt {gt_seq.shape[-2:]}. "
                    "Use padded flow in validation (test() handles this)."
                )
            return flow_gt
        if self.flow_teacher is None:
            raise RuntimeError(
                "Teacher flow missing: set flow_gt in batch (precomputed cache) or "
                "flow_teacher_opt.use_precomputed_gt=false."
            )
        r_gain, b_gain = self._isp_gains_for_teacher()
        return self.flow_teacher.packed_sequence_flow(gt_seq, r_gain=r_gain, b_gain=b_gain)

    def _forward_flow_aux(self, net_g, lq: torch.Tensor):
        if lq.dim() == 4:
            lq = lq.unsqueeze(0)
        return net_g(lq, return_aux=True)

    def optimize_parameters(self, current_iter: int) -> None:
        del current_iter
        self.optimizer_g.zero_grad()
        net_g = self.net_g.module if hasattr(self.net_g, "module") else self.net_g

        _, aux = self._forward_flow_aux(net_g, self._flow_input())
        if aux is None:
            aux = getattr(net_g, "last_aux", None)
        if aux is None or "flow_seq" not in aux:
            raise RuntimeError("FWTSFlow forward did not return flow_seq in aux.")

        flow_in = self._flow_input()
        gt_seq = self.gt
        if gt_seq is None or gt_seq.dim() != 5:
            raise RuntimeError("FlowTrainModel requires gt with shape [N,F,C,H,W].")
        if gt_seq.size(0) != flow_in.size(0):
            gt_seq = gt_seq[: flow_in.size(0)]

        loss_dict = OrderedDict()
        l_total = 0.0
        flow_student = aux["flow_seq"]

        if self.cri_flow_distill is not None:
            with torch.no_grad():
                flow_teacher = self._get_teacher_flow_gt(gt_seq)
            if flow_student.shape != flow_teacher.shape:
                raise RuntimeError(
                    f"Student/teacher flow shape mismatch: {flow_student.shape} vs {flow_teacher.shape}"
                )
            l_distill = self.cri_flow_distill(flow_student, flow_teacher)
            l_total = l_total + l_distill
            loss_dict["l_flow_distill"] = l_distill

        if self.cri_flow_warp is not None:
            l_flow_warp = self._compute_flow_warp_loss(flow_student, gt_seq, net_g)
            if l_flow_warp is None:
                raise RuntimeError("flow_warp loss is None (check F>1 and flow_seq).")
            l_total = l_total + l_flow_warp
            loss_dict["l_flow_warp"] = l_flow_warp

        if self.cri_flow_tv is not None:
            l_flow_tv = self.cri_flow_tv(flow_student)
            l_total = l_total + l_flow_tv
            loss_dict["l_flow_tv"] = l_flow_tv

        l_total.backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    @torch.no_grad()
    def test(self) -> None:
        """Validation forward + scalar losses; images saved in nondist_validation."""
        net_g = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g
        net_g.eval()

        flow_in = self._flow_input()
        padded_in, padding_list = self.padding_input(flow_in)
        if padded_in.dim() == 4:
            padded_in = padded_in.unsqueeze(0)
        _, aux = self._forward_flow_aux(net_g, padded_in)

        padded_gt = None
        if self.gt is not None:
            padded_gt, _ = self.padding_input(self.gt)
            if padded_gt.dim() == 4:
                padded_gt = padded_gt.unsqueeze(0)

        self._val_aux = aux
        self._val_gt_padded = padded_gt
        self._val_align_corners = self._flow_warp_align_corners(net_g)

        self._val_flow_warp = None
        self._val_flow_tv = None
        self._val_flow_distill = None
        self._val_flow_teacher = None
        if padded_gt is not None and aux is not None and "flow_seq" in aux:
            flow_student = aux["flow_seq"]
            if getattr(self, "flow_gt", None) is not None:
                flow_teacher = self._precomputed_flow_gt_for_val(
                    padding_list, flow_student.shape
                )
            else:
                flow_teacher = self._get_teacher_flow_gt(padded_gt)
            self._val_flow_teacher = flow_teacher
            if self.cri_flow_distill is not None:
                self._val_flow_distill = self.cri_flow_distill(flow_student, flow_teacher)
            if self.cri_flow_warp is not None:
                self._val_flow_warp = self._compute_flow_warp_loss(
                    flow_student, padded_gt, net_g
                )
            if self.cri_flow_tv is not None:
                self._val_flow_tv = self.cri_flow_tv(flow_student)

        logger = get_root_logger()
        if self._val_flow_distill is not None:
            logger.info("val l_flow_distill: %.6e", float(self._val_flow_distill))
        if self._val_flow_warp is not None:
            logger.info("val l_flow_warp: %.6e", float(self._val_flow_warp))
        if self._val_flow_tv is not None:
            logger.info("val l_flow_tv: %.6e", float(self._val_flow_tv))

        self.output = padded_in
        self.net_g.train()

    @torch.no_grad()
    def _save_flow_val_visuals(
        self,
        vis_root: str,
        folder: str,
        current_iter: int,
        save_flow: bool,
        save_warp: bool,
        flow_mag_percentile: float,
        warp_err_percentile: float,
        save_flow_gt: bool = False,
        save_warp_gt: bool = False,
    ) -> None:
        aux = getattr(self, "_val_aux", None)
        gt = getattr(self, "_val_gt_padded", None)
        if aux is None or gt is None or "flow_seq" not in aux:
            get_root_logger().warning("Skip flow val vis (missing aux or gt): %s", folder)
            return

        flow_seq = aux["flow_seq"]
        flow_gt_seq = getattr(self, "_val_flow_teacher", None)
        if flow_seq.numel() == 0:
            return

        _, num_frames, _, _, _ = gt.shape
        val_opt = self.opt.get("val", {})
        flow_subdir = str(val_opt.get("flow_vis_subdir", "flow"))
        out_dir = osp.join(vis_root, folder, flow_subdir)
        os.makedirs(out_dir, exist_ok=True)
        align_corners = bool(getattr(self, "_val_align_corners", True))

        for t in range(1, num_frames):
            flow_t = flow_seq[0, t - 1]
            if save_flow:
                flow_bgr = flow_to_bgr(flow_t, mag_percentile=flow_mag_percentile)
                imwrite(flow_bgr, osp.join(out_dir, f"{t:08d}_flow.png"))
            if save_warp:
                err_bgr = warp_error_to_bgr(
                    gt[0, t - 1],
                    gt[0, t],
                    flow_t,
                    align_corners=align_corners,
                    err_percentile=warp_err_percentile,
                )
                imwrite(err_bgr, osp.join(out_dir, f"{t:08d}_warp_err.png"))

            if flow_gt_seq is not None and flow_gt_seq.numel() > 0:
                flow_gt_t = flow_gt_seq[0, t - 1]
                if save_flow_gt:
                    flow_gt_bgr = flow_to_bgr(flow_gt_t, mag_percentile=flow_mag_percentile)
                    imwrite(flow_gt_bgr, osp.join(out_dir, f"{t:08d}_flow_gt.png"))
                if save_warp_gt:
                    err_gt_bgr = warp_error_to_bgr(
                        gt[0, t - 1],
                        gt[0, t],
                        flow_gt_t,
                        align_corners=align_corners,
                        err_percentile=warp_err_percentile,
                    )
                    imwrite(err_gt_bgr, osp.join(out_dir, f"{t:08d}_warp_err_gt.png"))

        get_root_logger().info(
            "Saved flow val vis (iter %d) -> %s (frames 1..%d, flow=%s, warp_err=%s, flow_gt=%s, warp_err_gt=%s)",
            current_iter,
            out_dir,
            num_frames - 1,
            save_flow,
            save_warp,
            save_flow_gt and flow_gt_seq is not None,
            save_warp_gt and flow_gt_seq is not None,
        )

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img=False):
        """Val: scalar flow losses + optional flow / warp-error PNGs (no denoiser vis)."""
        del save_img
        dataset = dataloader.dataset
        dataset_name = dataset.opt["name"]
        val_opt = self.opt.get("val", {})
        save_flow = bool(val_opt.get("save_flow_vis", True))
        save_warp = bool(val_opt.get("save_warp_err_vis", True))
        # GT flow vis: default on; uses _val_flow_teacher (precomputed or online teacher)
        save_flow_gt = bool(
            val_opt.get("save_teacher_flow_vis", val_opt.get("save_gt_flow_vis", True))
        )
        save_warp_gt = bool(
            val_opt.get("save_teacher_warp_err_vis", val_opt.get("save_gt_warp_err_vis", True))
        )
        flow_pct = float(val_opt.get("flow_mag_percentile", 99))
        warp_pct = float(val_opt.get("warp_err_percentile", 99))

        num_folders = len(dataset)
        if num_folders == 0:
            get_root_logger().warning(
                "Validation dataset is empty (name=%s). Skipping.", dataset_name
            )
            return {}

        vis_root = osp.join(self.opt["path"]["visualization"], dataset_name)
        pbar = tqdm(total=num_folders, unit="folder")
        for i in range(num_folders):
            val_data = dataset[i]
            folder = val_data["folder"]
            self.feed_data(val_data)
            if self.lq.dim() == 5 and self.lq.size(0) == 1:
                self.lq = self.lq.squeeze(0)
            if hasattr(self, "gt") and self.gt is not None:
                if self.gt.dim() == 5 and self.gt.size(0) == 1:
                    self.gt = self.gt.squeeze(0)
            if hasattr(self, "flow_gt") and self.flow_gt is not None:
                if self.flow_gt.dim() == 5 and self.flow_gt.size(0) == 1:
                    self.flow_gt = self.flow_gt.squeeze(0)

            self.test()
            has_val_flow_gt = getattr(self, "_val_flow_teacher", None) is not None
            if save_flow or save_warp or (save_flow_gt and has_val_flow_gt) or (save_warp_gt and has_val_flow_gt):
                self._save_flow_val_visuals(
                    vis_root,
                    folder,
                    current_iter,
                    save_flow=save_flow,
                    save_warp=save_warp,
                    flow_mag_percentile=flow_pct,
                    warp_err_percentile=warp_pct,
                    save_flow_gt=save_flow_gt and has_val_flow_gt,
                    save_warp_gt=save_warp_gt and has_val_flow_gt,
                )

            del self.lq
            del self.output
            if hasattr(self, "gt"):
                del self.gt
            if hasattr(self, "flow_gt"):
                del self.flow_gt
            for attr in ("_val_aux", "_val_gt_padded", "_val_flow_teacher"):
                if hasattr(self, attr):
                    delattr(self, attr)
            torch.cuda.empty_cache()
            pbar.update(1)
            pbar.set_description(f"Val flow {folder}")

        pbar.close()
        return {}

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt["rank"] == 0:
            return self.nondist_validation(dataloader, current_iter, tb_logger, save_img)
        return {}
