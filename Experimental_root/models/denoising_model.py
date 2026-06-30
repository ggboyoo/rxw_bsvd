import os

import torch
import torch.nn.functional as F
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.models.base_model import BaseModel
from Experimental_root.models.validation_seq_infer import denoise_seq
from Experimental_root.models.validation_seq_infer import denoise_seq
from Experimental_root.data.isp import isp_tensor
from Experimental_root.archs.flow_shift_ops import flow_warp
from Experimental_root.utils.flow_vis import flow_to_bgr, warp_error_to_bgr


def loss_color(model, layers, device):
    """Color Transform orthogonal regularization.

    layers argument is kept for compatibility with the original code;
    this implementation uses fixed parameter names.
    """
    loss_orth = torch.tensor(0.0, dtype=torch.float32, device=device)
    params = {name: param for name, param in model.named_parameters()}
    ct = params['ct.net1.weight'].squeeze()
    cti = params['cti.net1.weight'].squeeze()
    weight_squared = torch.matmul(ct, cti)
    diag = torch.eye(weight_squared.shape[0], dtype=torch.float32, device=device)
    loss = ((weight_squared - diag) ** 2).sum()
    loss_orth += loss
    return loss_orth


def loss_wavelet(model, device):
    """Frequency Transform orthogonal regularization."""
    loss_orth = torch.tensor(0.0, dtype=torch.float32, device=device)
    params = {name: param for name, param in model.named_parameters()}
    ft = params['ft.net1.weight'].squeeze()
    fti = torch.cat([params['fti.net1.weight'], params['fti.net2.weight']], dim=0).squeeze()
    weight_squared = torch.matmul(ft, fti)
    diag = torch.eye(weight_squared.shape[1], dtype=torch.float32, device=device)
    loss = ((weight_squared - diag) ** 2).sum()
    loss_orth += loss
    return loss_orth


@MODEL_REGISTRY.register()
class DenoisingModel(BaseModel):
    """Base SR model for single image super-resolution."""

    @staticmethod
    def _looks_like_state_dict(obj):
        return isinstance(obj, dict) and len(obj) > 0 and all(
            hasattr(v, 'shape') for v in obj.values()
        )

    @staticmethod
    def _maybe_prefix_tsn_base_model_keys(net, load_net):
        """Allow pure base_model checkpoints to initialize TSN wrappers."""
        if net.__class__.__name__ != 'TSN':
            return load_net
        if not hasattr(net, 'base_model') or not hasattr(net, 'base_model_name'):
            return load_net
        if net.base_model_name not in ('Unet_slim', 'UnetSlim', 'unet_slim', 'Unet_slim_raw'):
            return load_net
        if any(k.startswith('base_model.') for k in load_net.keys()):
            return load_net

        base_keys = set(net.base_model.state_dict().keys())
        matched = [
            k for k in load_net.keys()
            if k in base_keys or (k.startswith('denoiser.') and k[len('denoiser.'):] in base_keys)
        ]
        if len(matched) == 0:
            return load_net

        remapped = OrderedDict()
        for k, v in load_net.items():
            if k in base_keys:
                remapped['base_model.' + k] = v
            elif k.startswith('denoiser.') and k[len('denoiser.'):] in base_keys:
                remapped['base_model.' + k[len('denoiser.'):]] = v
            else:
                remapped[k] = v
        get_root_logger().info(
            f'Auto-remap {len(matched)} base_model checkpoint keys to "base_model." for TSN.'
        )
        return remapped

    def load_network_g(self, load_path, strict=True, param_key='params', net=None):
        """Load net_g, with TSN(Unet_slim) pure-base-model checkpoint support."""
        logger = get_root_logger()
        net = self.net_g if net is None else net
        net = self.get_bare_model(net)
        load_net = torch.load(load_path, map_location=lambda storage, loc: storage)

        if param_key is not None:
            if param_key in load_net:
                load_net = load_net[param_key]
            elif 'params' in load_net:
                param_key = 'params'
                logger.info('Loading: requested param key does not exist, use params.')
                load_net = load_net[param_key]
            elif self._looks_like_state_dict(load_net):
                logger.info(
                    'Loading: checkpoint root looks like a state_dict; ignore param key.'
                )
                param_key = None
            else:
                raise KeyError(f'Param key [{param_key}] is not found in {load_path}.')

        logger.info(f'Loading {net.__class__.__name__} model from {load_path}, with param key: [{param_key}].')
        for k, v in list(load_net.items()):
            if k.startswith('module.'):
                load_net[k[7:]] = v
                load_net.pop(k)

        load_net = self._maybe_prefix_tsn_base_model_keys(net, load_net)
        self._print_different_keys_loading(net, load_net, strict)
        net.load_state_dict(load_net, strict=strict)

    def __init__(self, opt):
        super(DenoisingModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.center_frame_only = self.opt.get('center_frame_only', False)
        self.print_network(self.net_g)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            if param_key == 'None':
                param_key = None
            strict = self.opt['path'].get('strict_load_g', True)
            self.load_network_g(load_path, strict, param_key, net=self.net_g)

        bare_g = self.get_bare_model(self.net_g)
        if hasattr(bare_g, 'apply_pretrained_weights'):
            bare_g.apply_pretrained_weights()

        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']
        self.noise_map_loss_weight = float(train_opt.get('noise_map_loss_weight', 0.1))

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network_g(
                    load_path,
                    self.opt['path'].get('strict_load_g', True),
                    'params_ema',
                    net=self.net_g_ema,
                )
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        # define losses
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('perceptual_opt'):
            self.cri_perceptual = build_loss(train_opt['perceptual_opt']).to(self.device)
        else:
            self.cri_perceptual = None

        rgb_pixel_opt = train_opt.get('rgb_pixel_opt', train_opt.get('rgb_pixel'))
        if rgb_pixel_opt:
            self.cri_rgb_pix = build_loss(rgb_pixel_opt).to(self.device)
            rgb_isp_opt = train_opt.get('rgb_isp_opt', {})
            self.rgb_isp_r_gain = float(rgb_isp_opt.get('r_gain', 1.8))
            self.rgb_isp_b_gain = float(rgb_isp_opt.get('b_gain', 1.5))
            self.rgb_isp_ccm = rgb_isp_opt.get('ccm', None)
            self.rgb_isp_gamma = float(rgb_isp_opt.get('gamma', 2.2))
        else:
            self.cri_rgb_pix = None
            self.rgb_isp_r_gain = 1.8
            self.rgb_isp_b_gain = 1.5
            self.rgb_isp_ccm = None
            self.rgb_isp_gamma = 2.2

        if train_opt.get('pre_pixel_opt'):
            self.cri_pre = build_loss(train_opt['pre_pixel_opt']).to(self.device)
        else:
            self.cri_pre = None

        if train_opt.get('flow_supervision_opt'):
            self.cri_flow_supervision = build_loss(train_opt['flow_supervision_opt']).to(self.device)
        else:
            self.cri_flow_supervision = None

        self._flow_frozen = self._flow_estimator_frozen()
        if self._flow_frozen:
            self.cri_flow_warp = None
            self.cri_flow_tv = None
            if train_opt.get('flow_warp_opt') or train_opt.get('flow_tv_opt'):
                get_root_logger().info(
                    'Flow estimator is frozen; flow_warp_opt / flow_tv_opt are disabled.'
                )
        else:
            if train_opt.get('flow_warp_opt'):
                self.cri_flow_warp = build_loss(train_opt['flow_warp_opt']).to(self.device)
            else:
                self.cri_flow_warp = None

            if train_opt.get('flow_tv_opt'):
                self.cri_flow_tv = build_loss(train_opt['flow_tv_opt']).to(self.device)
            else:
                self.cri_flow_tv = None

        if (
            self.cri_pix is None
            and self.cri_perceptual is None
            and self.cri_rgb_pix is None
            and self.cri_pre is None
            and self.cri_flow_supervision is None
            and self.cri_flow_warp is None
            and self.cri_flow_tv is None
        ):
            raise ValueError('All training losses are None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def _flow_estimator_frozen(self) -> bool:
        """True when flow_estimator (e.g. SPyNet) is not trained."""
        net_g = self._get_bare_net_g()
        if getattr(net_g, 'freeze_flow_estimator', False):
            return True
        fe = getattr(net_g, 'flow_estimator', None)
        if fe is None:
            return False
        params = list(fe.parameters())
        if not params:
            return False
        return not any(p.requires_grad for p in params)

    @staticmethod
    def _is_flow_estimator_param(name: str) -> bool:
        return name.startswith('flow_estimator.') or name.startswith('module.flow_estimator.')

    def setup_optimizers(self):
        train_opt = self.opt['train']
        flow_frozen = getattr(self, '_flow_frozen', self._flow_estimator_frozen())
        optim_params = []
        skipped_flow = 0
        logger = get_root_logger()
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            elif flow_frozen and self._is_flow_estimator_param(k):
                skipped_flow += 1
            else:
                logger.warning(f'Params {k} will not be optimized.')

        if flow_frozen and skipped_flow > 0:
            logger.info(
                'Flow estimator frozen: %d param tensors excluded from optimizer.',
                skipped_flow,
            )

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def _use_g_value_input(self):
        net_g = self.net_g.module if hasattr(self.net_g, 'module') else self.net_g
        return net_g.__class__.__name__ in {'TSN_G', 'TSN_GG', 'BSVD_G', 'BSVDRaw_G', 'BSVD_GG', 'BSVDRaw_GG'}

    def _is_gg_model(self):
        net_g = self.net_g.module if hasattr(self.net_g, 'module') else self.net_g
        return net_g.__class__.__name__ in {'TSN_GG', 'BSVD_GG', 'BSVDRaw_GG'}

    def _is_fwts_model(self):
        net_g = self.net_g.module if hasattr(self.net_g, 'module') else self.net_g
        return net_g.__class__.__name__ == 'FWTS'

    def _get_bare_net_g(self):
        return self.net_g.module if hasattr(self.net_g, 'module') else self.net_g

    def _fwts_val_save_flow_vis(self) -> bool:
        val_opt = self.opt.get('val', {})
        if not self._is_fwts_model():
            return False
        return bool(val_opt.get('save_flow_vis', True))

    @torch.no_grad()
    def _save_fwts_val_flow_visuals(
        self,
        lq_seq: torch.Tensor,
        gt_seq: torch.Tensor,
        vis_root: str,
        folder: str,
        current_iter: int,
        save_flow: bool = True,
        save_warp: bool = True,
        flow_mag_percentile: float = 99.0,
        warp_err_percentile: float = 99.0,
    ) -> None:
        """Save predicted optical-flow color maps (and optional warp error) for FWTS val."""
        net_g = self._get_bare_net_g()
        if lq_seq.dim() != 4:
            get_root_logger().warning(
                'FWTS flow vis: expected lq [F,C,H,W], got %s', tuple(lq_seq.shape)
            )
            return

        num_frames = lq_seq.size(0)
        if num_frames <= 1:
            return

        seq_in = lq_seq.unsqueeze(0)
        try:
            _, aux = net_g(seq_in, return_aux=True)
        except TypeError:
            get_root_logger().warning('FWTS flow vis: model does not support return_aux')
            return

        flow_seq = aux.get('flow_seq') if aux else None
        if flow_seq is None or flow_seq.numel() == 0:
            get_root_logger().warning('FWTS flow vis: empty flow_seq for %s', folder)
            return

        align_corners = self._flow_warp_align_corners(net_g)
        val_opt = self.opt.get('val', {})
        flow_subdir = str(val_opt.get('flow_vis_subdir', 'flow'))
        # Fixed subdir: overwrite on each val, do not create iter_XXXXXXXX folders.
        out_dir = osp.join(vis_root, folder, flow_subdir)
        os.makedirs(out_dir, exist_ok=True)

        for t in range(1, num_frames):
            flow_t = flow_seq[0, t - 1]
            if save_flow:
                flow_bgr = flow_to_bgr(flow_t, mag_percentile=flow_mag_percentile)
                imwrite(flow_bgr, osp.join(out_dir, f'{t:08d}_flow.png'))
            if save_warp and gt_seq is not None and gt_seq.dim() == 4 and gt_seq.size(0) > t:
                err_bgr = warp_error_to_bgr(
                    gt_seq[t - 1],
                    gt_seq[t],
                    flow_t,
                    align_corners=align_corners,
                    err_percentile=warp_err_percentile,
                )
                imwrite(err_bgr, osp.join(out_dir, f'{t:08d}_warp_err.png'))

        get_root_logger().info(
            'Saved FWTS flow val vis (iter %d) -> %s (frames 1..%d, flow=%s, warp_err=%s)',
            current_iter,
            out_dir,
            num_frames - 1,
            save_flow,
            save_warp and gt_seq is not None,
        )

    def _needs_aux_losses(self):
        return (
            self.cri_pre is not None
            or self.cri_flow_supervision is not None
            or self.cri_flow_warp is not None
            or self.cri_flow_tv is not None
        )

    def _compute_flow_supervision_loss(self, flow_noisy, gt_seq, net_g):
        """Supervise noisy flow with flow estimated on clean GT (teacher detached)."""
        if (
            self.cri_flow_supervision is None
            or flow_noisy is None
            or flow_noisy.numel() == 0
            or gt_seq is None
            or gt_seq.dim() != 5
        ):
            return None
        if not hasattr(net_g, 'estimate_flow'):
            get_root_logger().warning('flow_supervision_opt set but net_g has no estimate_flow().')
            return None

        with torch.no_grad():
            flow_gt = net_g.estimate_flow(gt_seq, apply_pre_denoiser=False)
        if flow_noisy.shape != flow_gt.shape:
            get_root_logger().warning(
                'Skip flow_supervision: shape mismatch %s vs %s',
                tuple(flow_noisy.shape),
                tuple(flow_gt.shape),
            )
            return None
        return self.cri_flow_supervision(flow_noisy, flow_gt)

    def _flow_warp_align_corners(self, net_g):
        denoiser = getattr(net_g, 'denoiser', None)
        if denoiser is not None and hasattr(denoiser, 'align_corners'):
            return bool(denoiser.align_corners)
        return True

    def _compute_flow_warp_loss(self, flow_seq, gt_seq, net_g):
        """Warp clean previous frames with predicted flow; supervise against clean current."""
        if gt_seq is None or gt_seq.dim() != 5 or flow_seq is None or flow_seq.numel() == 0:
            return None

        clean_prev = gt_seq[:, :-1]
        clean_curr = gt_seq[:, 1:]
        n, fm1, c, h, w = clean_prev.shape
        if fm1 == 0:
            return None

        clean_prev_flat = clean_prev.reshape(n * fm1, c, h, w)
        clean_curr_flat = clean_curr.reshape(n * fm1, c, h, w)
        flow_flat = flow_seq.reshape(n * fm1, 2, h, w)
        align_corners = self._flow_warp_align_corners(net_g)
        warped_clean_prev_flat = flow_warp(
            clean_prev_flat, flow_flat, align_corners=align_corners
        )
        return self.cri_flow_warp(warped_clean_prev_flat, clean_curr_flat)

    def _format_g_value(self, g_value, ref):
        """Broadcast scalar/low-dim gain to tensor compatible with ref input."""
        if g_value is None:
            return None
        g_value = torch.as_tensor(g_value, device=self.device, dtype=ref.dtype)
        if g_value.dim() == 0:
            if ref.dim() == 5:
                n, f, _, _, _ = ref.shape
                g_value = g_value.view(1, 1, 1, 1, 1).expand(n, f, 1, 1, 1)
            else:
                n, _, _, _ = ref.shape
                g_value = g_value.view(1, 1, 1, 1).expand(n, 1, 1, 1)
        return g_value

    def _predict_noise_var_for_gg(self, net_g):
        """Predict per-pixel noise variance for GG models from lq + g_value."""
        if not hasattr(net_g, 'noise_predictor') or self.lq is None:
            return None

        if self.lq.dim() == 5:
            n, f, c, h, w = self.lq.shape
            if self.g_value is None:
                g_map = torch.zeros((n, f, 1, h, w), device=self.lq.device, dtype=self.lq.dtype)
            else:
                g_map = self.g_value
                if g_map.dim() == 3:
                    g_map = g_map.unsqueeze(-1).unsqueeze(-1)
                elif g_map.dim() == 4:
                    g_map = g_map.unsqueeze(-1)
                if g_map.shape[-2:] == (1, 1):
                    g_map = g_map.expand(-1, -1, -1, h, w)
            lq_nf = self.lq.reshape(n * f, c, h, w)
            g_nf = g_map.reshape(n * f, g_map.shape[2], h, w)
            pred_nf = net_g.noise_predictor(torch.cat([lq_nf, g_nf], dim=1))
            return pred_nf.reshape(n, f, pred_nf.shape[1], h, w)

        if self.lq.dim() == 4:
            n, _, h, w = self.lq.shape
            if self.g_value is None:
                g_map = torch.zeros((n, 1, h, w), device=self.lq.device, dtype=self.lq.dtype)
            else:
                g_map = self.g_value
                if g_map.dim() == 2:
                    g_map = g_map.unsqueeze(-1).unsqueeze(-1)
                if g_map.shape[-2:] == (1, 1):
                    g_map = g_map.expand(-1, -1, h, w)
            return net_g.noise_predictor(torch.cat([self.lq, g_map], dim=1))

        return None

    def _packed_raw_to_rgb_for_loss(self, packed):
        """Convert packed RAW tensor (...,4,H,W) to RGB (...,3,2H,2W) for RGB loss."""
        if packed.size(-3) != 4:
            return None
        r_gain = self.inv_isp_r_gain if self.inv_isp_r_gain is not None else self.rgb_isp_r_gain
        b_gain = self.inv_isp_b_gain if self.inv_isp_b_gain is not None else self.rgb_isp_b_gain

        if packed.dim() == 5:
            b, t, c, hp, wp = packed.shape
            x = packed.reshape(b * t, c, hp, wp)
            h, w = hp * 2, wp * 2
            raw = torch.zeros((b * t, 1, h, w), dtype=x.dtype, device=x.device)
            raw[:, 0, 0::2, 0::2] = x[:, 0]
            raw[:, 0, 0::2, 1::2] = x[:, 1]
            raw[:, 0, 1::2, 0::2] = x[:, 2]
            raw[:, 0, 1::2, 1::2] = x[:, 3]
            rgb = isp_tensor(
                raw,
                r_gain=r_gain,
                b_gain=b_gain,
                ccm=self.rgb_isp_ccm,
                gamma=self.rgb_isp_gamma,
            )
            return rgb.reshape(b, t, 3, h, w)

        if packed.dim() == 4:
            b, c, hp, wp = packed.shape
            h, w = hp * 2, wp * 2
            raw = torch.zeros((b, 1, h, w), dtype=packed.dtype, device=packed.device)
            raw[:, 0, 0::2, 0::2] = packed[:, 0]
            raw[:, 0, 0::2, 1::2] = packed[:, 1]
            raw[:, 0, 1::2, 0::2] = packed[:, 2]
            raw[:, 0, 1::2, 1::2] = packed[:, 3]
            return isp_tensor(
                raw,
                r_gain=r_gain,
                b_gain=b_gain,
                ccm=self.rgb_isp_ccm,
                gamma=self.rgb_isp_gamma,
            )

        return None

    def feed_data(self, data):
        # Feedin clean image, synthesize noisy image
        self.lq = data['lq'].to(self.device)
        self.coeff_a = None
        self.coeff_b = None
        self.noise_map = None
        self.g_value = None
        self.inv_isp_r_gain = None
        self.inv_isp_b_gain = None
        if 'noise_map' in data:
            self.noise_map = data['noise_map'].to(self.device)
        if 'g_value' in data:
            self.g_value = self._format_g_value(data['g_value'], self.lq) / 100.0
        if 'inv_isp_r_gain' in data:
            self.inv_isp_r_gain = float(torch.as_tensor(data['inv_isp_r_gain']).reshape(-1)[0].item())
        if 'inv_isp_b_gain' in data:
            self.inv_isp_b_gain = float(torch.as_tensor(data['inv_isp_b_gain']).reshape(-1)[0].item())

        # EMVD needs per-clip noise statistics (coeff_a/coeff_b).
        # We support float scalars or tensors from the dataloader.
        if 'coeff_a' in data:
            self.coeff_a = torch.as_tensor(data['coeff_a'], device=self.device, dtype=self.lq.dtype)
            if self.coeff_a.dim() == 1:
                # (B,) -> (B,1,1,1) for broadcasting with (B,1,H,W)
                self.coeff_a = self.coeff_a[:, None, None, None]
        if 'coeff_b' in data:
            self.coeff_b = torch.as_tensor(data['coeff_b'], device=self.device, dtype=self.lq.dtype)
            if self.coeff_b.dim() == 1:
                # (B,) -> (B,1,1,1) for broadcasting with (B,1,H,W)
                self.coeff_b = self.coeff_b[:, None, None, None]

        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        net_g = self.net_g.module if hasattr(self.net_g, 'module') else self.net_g
        is_emvd = (net_g.__class__.__name__ == 'EMVD') or hasattr(net_g, 'main_denoise')

        use_g_value = self._use_g_value_input()
        cond_map = self.g_value if (use_g_value and self.g_value is not None) else self.noise_map
        return_aux = self.is_train and self._needs_aux_losses() and self._is_fwts_model()

        if is_emvd and (self.coeff_a is not None) and (self.coeff_b is not None):
            out = self.net_g(self.lq, self.coeff_a, self.coeff_b)
        elif return_aux:
            if cond_map is not None:
                out = self.net_g(self.lq, cond_map, return_aux=True)
            else:
                out = self.net_g(self.lq, return_aux=True)
        else:
            if cond_map is not None:
                out = self.net_g(self.lq, cond_map)
            else:
                out = self.net_g(self.lq)

        loss_dict = OrderedDict()
        aux = None

        # EMVD: out is a dict, each value is already stacked by time.
        if is_emvd and isinstance(out, dict) and 'refine_out' in out and self.cri_pix is not None:
            self.output_dict = out
            refine_out = out['refine_out']  # [B, T, 4, H, W]
            self.output = refine_out

            assert self.gt is not None, "EMVD training requires 'gt' in feed_data()."
            assert refine_out.shape[1] == self.gt.shape[1], "Time dimension mismatch between refine_out and gt."

            frame_num = refine_out.shape[1]
            l1loss_total = 0.0
            for t in range(frame_num):
                # Keep the same logic as the original EMVD trainer: sum over frames then average.
                loss_refine = self.cri_pix(refine_out[:, t, ...], self.gt[:, t, ...])
                l1loss_total = l1loss_total + loss_refine

            l1loss = l1loss_total / frame_num

            # Regularizations are defined on MainDenoise submodule.
            # MainDenoise named parameters are: ct.*, cti.*, ft.*, fti.*
            main_denoise = net_g.main_denoise if hasattr(net_g, 'main_denoise') else net_g
            loss_ct = loss_color(main_denoise, ['ct.net1.weight', 'cti.net1.weight'], self.device)
            loss_ft = loss_wavelet(main_denoise, self.device)
            total_loss = l1loss + loss_ct + loss_ft

            loss_dict['l_pix'] = l1loss
            loss_dict['l_color'] = loss_ct
            loss_dict['l_wavelet'] = loss_ft

            total_loss.backward()
        else:
            # Generic path: model returns a tensor and we use pixel/perceptual losses.
            if isinstance(out, tuple) and len(out) == 2:
                self.output, aux = out
            elif isinstance(out, dict) and 'refine_out' in out:
                self.output_dict = out
                self.output = out['refine_out']
            else:
                self.output = out
            if aux is None and return_aux:
                aux = getattr(net_g, 'last_aux', None)

            gt_seq = self.gt if (self.gt is not None and self.gt.dim() == 5) else None

            l_total = 0
            # pixel loss (final RAW output vs clean RAW)
            if self.cri_pix:
                l_pix = self.cri_pix(self.output, self.gt)
                l_total += l_pix
                loss_dict['l_pix'] = l_pix
            # For GG models, if dataset provides noise_map, also supervise noise predictor.
            if self._is_gg_model() and (self.noise_map is not None):
                pred_noise_map = self._predict_noise_var_for_gg(net_g)
                if pred_noise_map is not None:
                    if self.cri_pix:
                        l_noise_map = self.cri_pix(pred_noise_map, self.noise_map)
                    else:
                        l_noise_map = F.l1_loss(pred_noise_map, self.noise_map)
                    l_noise_map = l_noise_map * self.noise_map_loss_weight
                    l_total += l_noise_map
                    loss_dict['l_noise_map'] = l_noise_map
            # RGB loss (ISP-converted final output vs clean RGB)
            if self.cri_rgb_pix and self.output is not None and self.gt is not None:
                pred_rgb = self._packed_raw_to_rgb_for_loss(self.output)
                gt_rgb = self._packed_raw_to_rgb_for_loss(self.gt)
                if pred_rgb is not None and gt_rgb is not None:
                    l_rgb_pix = self.cri_rgb_pix(pred_rgb, gt_rgb)
                    l_total += l_rgb_pix
                    loss_dict['l_rgb_pix'] = l_rgb_pix
            # pre-denoise loss (PreDenoiser output vs clean RAW)
            if (
                self.cri_pre is not None
                and aux is not None
                and aux.get('pre_denoised_seq') is not None
                and gt_seq is not None
            ):
                l_pre = self.cri_pre(aux['pre_denoised_seq'], gt_seq)
                l_total += l_pre
                loss_dict['l_pre'] = l_pre
            # flow supervision: noisy flow vs clean-GT flow (train SPyNet / flow estimator)
            if (
                self.cri_flow_supervision is not None
                and aux is not None
                and 'flow_seq' in aux
                and gt_seq is not None
            ):
                l_flow_sup = self._compute_flow_supervision_loss(
                    aux['flow_seq'], gt_seq, net_g
                )
                if l_flow_sup is not None:
                    l_total += l_flow_sup
                    loss_dict['l_flow_sup'] = l_flow_sup
            # flow warp alignment loss (clean_prev warped to clean_curr)
            if (
                self.cri_flow_warp is not None
                and aux is not None
                and 'flow_seq' in aux
                and gt_seq is not None
            ):
                l_flow_warp = self._compute_flow_warp_loss(aux['flow_seq'], gt_seq, net_g)
                if l_flow_warp is not None:
                    l_total += l_flow_warp
                    loss_dict['l_flow_warp'] = l_flow_warp
            # flow spatial TV smoothness
            if self.cri_flow_tv is not None and aux is not None and 'flow_seq' in aux:
                l_flow_tv = self.cri_flow_tv(aux['flow_seq'])
                l_total += l_flow_tv
                loss_dict['l_flow_tv'] = l_flow_tv
            # perceptual loss
            if self.cri_perceptual:
                l_percep, l_style = self.cri_perceptual(self.output, self.gt)
                if l_percep is not None:
                    l_total += l_percep
                    loss_dict['l_percep'] = l_percep
                if l_style is not None:
                    l_total += l_style
                    loss_dict['l_style'] = l_style

            l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def padding_input(self, padded_lq):
        # make size a multiple of four (we have two scales in the denoiser)
        window_size = 4 
        temp_pad = 0
        ref_pad = 0
        mod_pad_h, mod_pad_w = 0, 0
        _, _, h, w = self.lq.size()
        if h % window_size != 0:
            mod_pad_h = window_size - h % window_size
        if w % window_size != 0:
            mod_pad_w = window_size - w % window_size
        
        padding_list = [ref_pad, ref_pad+mod_pad_w, ref_pad, ref_pad+mod_pad_h,temp_pad,0]
        padded_lq = F.pad(padded_lq, padding_list[0:4], 'reflect')
        padded_lq_permute = padded_lq.permute(1,2,3,0)
        padded_lq = F.pad(padded_lq_permute, [padding_list[4],padding_list[5], 0,0], 'reflect')
        padded_lq = padded_lq.permute(3,0,1,2)
        # (0, 2, 0, 0, 0, 0)
        # padded_lq = F.pad(lq_permute, **padding_list, 'reflect')
        # padded_lq = F.pad(lq_permute, (0, 2, 0, 0, 0, 0), 'reflect')
        
        # if self.noise_map is not None:
            # padded_noise_map = F.pad(self.noise_map, padding_list, 'reflect')
        # else:
            # padded_noise_map = None
        
        return padded_lq, padding_list
    
    def crop_output(self, padding_list):
        # scale = self.opt.get('scale', 1)
        # _, _, h, w = self.scaled_lr.shape
        # self.scaled_lr = self.scaled_lr[:, :, 0:h - int(mod_pad_h / scale), 0:w - int(mod_pad_w / scale)]
        # self.scaled_degrade_lr = self.scaled_degrade_lr[:, :, 0:h - int(mod_pad_h / scale), 0:w - int(mod_pad_w / scale)]
        pad_w1, pad_w2, pad_h1, pad_h2, temp_pad1,temp_pad2, = padding_list
        _, F, _, h, w = self.output.shape
        self.output = self.output[:, temp_pad1:F-temp_pad2, :, pad_h1:h - pad_h2, pad_w1:w - pad_w2]
        
    def test(self):
        # Always use the temporal inference path (denoise_seq) since this project
        # runs on frame sequences [F, C, H, W] during validation.
        model_temporal = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        model_temporal.eval()
        is_emvd = (model_temporal.__class__.__name__ == 'EMVD') or hasattr(model_temporal, 'main_denoise')
        coeff_a = self.coeff_a if is_emvd else None
        coeff_b = self.coeff_b if is_emvd else None

        with torch.no_grad():
            padded_lq, padding_list = self.padding_input(self.lq)
            use_g_value = self._use_g_value_input()
            cond_map = self.g_value if (use_g_value and self.g_value is not None) else self.noise_map
            if cond_map is not None:
                # Gain/noise condition can be scalar-per-frame ([F,1,1,1] or [1,F,1,1,1]).
                # Expand to image spatial size before reflect padding.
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

            self.output = denoise_seq(
                padded_lq,
                padded_noise_map,
                self.opt['val']['temp_psz'],
                model_temporal,
                future_buffer_len=self.opt['val'].get('future_buffer_len', 0),
                coeff_a=coeff_a,
                coeff_b=coeff_b,
            )[None, ...]
            self.crop_output(padding_list)

        # Restore train mode for the main network (optimizer uses self.net_g).
        self.net_g.train()
            
    def validation(self, dataloader, current_iter, tb_logger, save_img=False):
        """Validation function.

        Args:
            dataloader (torch.utils.data.DataLoader): Validation dataloader.
            current_iter (int): Current iteration.
            tb_logger (tensorboard logger): Tensorboard logger.
            save_img (bool): Whether to save images. Default: False.
        """
        if self.opt['dist']:
            return self.dist_validation(dataloader, current_iter, tb_logger, save_img)
        else:
            with torch.cuda.amp.autocast(self.opt['val'].get('fp16', False)):
                logger = get_root_logger()
                if self.opt['val'].get('fp16', False):
                    logger.info("Warning: validate at fp16, performance may be lower")
            # have been validate by same ckpt, 0.002 difference in PSNR
                return self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset = dataloader.dataset
        dataset_name = dataset.opt['name']
        with_metrics = self.opt['val']['metrics'] is not None
        # initialize self.metric_results
        # It is a dict: {
        #    'folder1': tensor (num_frame x len(metrics)),
        #    'folder2': tensor (num_frame x len(metrics))
        # }
        # if with_metrics and not hasattr(self, 'metric_results'):
        if with_metrics:
            self.metric_results = {}
            self._val_num_frames_per_folder = {}
            # num_frame = self.opt['datasets']['val']['num_validation_frames']
            # seqs_dirs = dataset.seqs_dirs
            for index, folder in enumerate(dataset.base_folder):
                # NOTE: metric cache does not need to live on GPU.
                # Keeping per-folder per-frame metrics on CUDA can easily OOM when there are many folders.
                self.metric_results[folder] = torch.zeros(
                    dataset.num_frames[index],
                    len(self.opt['val']['metrics']),
                    dtype=torch.float32,
                    device='cpu',
                )

            # rank, world_size = get_dist_info()
            # if with_metrics:
            for _, tensor in self.metric_results.items():
                tensor.zero_()
            metric_data = dict()
            metric_data_float = dict()
        # Always define a default return value to avoid UnboundLocalError
        # when the validation dataset is empty.
        if with_metrics:
            total_avg_results = {metric: 0.0 for metric in self.opt['val']['metrics'].keys()}
        else:
            total_avg_results = {}
        num_folders = len(dataset)
        if num_folders == 0:
            # Nothing to validate; return a safe default.
            logger = get_root_logger()
            logger.warning(f"Validation dataset is empty (name={dataset_name}). Skipping metric computation.")
            return total_avg_results
        # num_pad = (world_size - (num_folders % world_size)) % world_size
        # if rank == 0:
        pbar = tqdm(total=len(dataset), unit='folder')
        # Will evaluate (num_folders + num_pad) times, but only the first
        # num_folders results will be recorded. (To avoid wait-dead)
        for i in range(0, num_folders, 1):
            idx = min(i, num_folders - 1)
            val_data = dataset[idx]
            folder = val_data['folder']

            # compute outputs
            # val_data['lq'].unsqueeze_(0)
            # val_data['gt'].unsqueeze_(0)
            self.feed_data(val_data)
            # test() in this project expects sequence tensors as [F, C, H, W]
            # while dataloader provides [1, F, C, H, W] for val.
            if self.lq.dim() == 5 and self.lq.size(0) == 1:
                self.lq = self.lq.squeeze(0)
            if hasattr(self, 'gt') and self.gt.dim() == 5 and self.gt.size(0) == 1:
                self.gt = self.gt.squeeze(0)
            if self.noise_map is not None and self.noise_map.dim() == 5 and self.noise_map.size(0) == 1:
                self.noise_map = self.noise_map.squeeze(0)
            if self.g_value is not None and self.g_value.dim() == 5 and self.g_value.size(0) == 1:
                self.g_value = self.g_value.squeeze(0)
            lq_for_flow_vis = self.lq.clone() if self._fwts_val_save_flow_vis() else None
            gt_for_flow_vis = self.gt.clone() if (
                hasattr(self, 'gt') and self.gt is not None and self._fwts_val_save_flow_vis()
            ) else None

            with torch.no_grad(): self.test()
            visuals = self.get_current_visuals()

            if lq_for_flow_vis is not None:
                val_opt = self.opt.get('val', {})
                vis_root = osp.join(self.opt['path']['visualization'], dataset_name)
                self._save_fwts_val_flow_visuals(
                    lq_for_flow_vis,
                    gt_for_flow_vis,
                    vis_root,
                    folder,
                    current_iter,
                    save_flow=bool(val_opt.get('save_flow_vis', True)),
                    save_warp=bool(val_opt.get('save_warp_err_vis', True)),
                    flow_mag_percentile=float(val_opt.get('flow_mag_percentile', 99)),
                    warp_err_percentile=float(val_opt.get('warp_err_percentile', 99)),
                )
            # unify to [1, F, C, H, W] so idx-based save/eval stays correct
            if visuals['lq'].dim() == 4:
                visuals['lq'] = visuals['lq'].unsqueeze(0)
            if visuals['result'].dim() == 4:
                visuals['result'] = visuals['result'].unsqueeze(0)
            if 'gt' in visuals and visuals['gt'].dim() == 4:
                visuals['gt'] = visuals['gt'].unsqueeze(0)

            # Diagnose "pred PNG == lq PNG" reports: identical file size usually means identical pixels.
            vr = visuals["result"]
            vl = visuals["lq"]
            if vr.shape == vl.shape:
                max_pred_lq = (vr.float() - vl.float()).abs().max().item()
                log_extra = ""
                if "gt" in visuals and visuals["gt"].shape == vr.shape:
                    max_pred_gt = (vr.float() - visuals["gt"].float()).abs().max().item()
                    log_extra = f", max|pred-gt|={max_pred_gt:.6e}"
                get_root_logger().info(
                    f"Validation [{dataset_name}] seq={folder}: max|pred-lq|={max_pred_lq:.6e}{log_extra}"
                )
                if max_pred_lq < 1e-6:
                    get_root_logger().warning(
                        "pred and lq tensors are (almost) identical — PNG size will match; "
                        "this is not a save bug. Check EMVD forward / training (compare pred vs gt above)."
                    )
            else:
                get_root_logger().warning(
                    f"Validation [{dataset_name}] seq={folder}: pred shape {tuple(vr.shape)} != lq shape {tuple(vl.shape)}"
                )

            # tentative for out of GPU memory
            del self.lq
            del self.output
            del self.noise_map
            del self.g_value
            if 'gt' in visuals:
                del self.gt
            torch.cuda.empty_cache()

            if self.center_frame_only:
                visuals['result'] = visuals['result'].unsqueeze(1)
                if 'gt' in visuals:
                    visuals['gt'] = visuals['gt'].unsqueeze(1)

            # evaluate (only real frames; ignore denoise_seq mirror-pad / metric buffer slots)
            if i < num_folders:
                num_valid_frames = int(
                    val_data.get('num_frames', dataset.num_frames[idx])
                )
                num_valid_frames = min(num_valid_frames, visuals['result'].size(1))
                if 'gt' in visuals:
                    num_valid_frames = min(num_valid_frames, visuals['gt'].size(1))
                if with_metrics:
                    self._val_num_frames_per_folder[folder] = num_valid_frames
                for idx in range(num_valid_frames):
                    result = visuals['result'][0, idx, :, :, :]
                    result_img = tensor2img([result])  # uint8, bgr
                    if visuals['lq'].dim() == 5:
                        lq = visuals['lq'][0, idx, :, :, :]
                    else:
                        lq = visuals['lq'][0, :, :, :]
                    lq_img = tensor2img([lq])  # uint8, bgr
                    metric_data['img'] = result_img
                    metric_data_float['img_float'] = result
                    if 'gt' in visuals:
                        if visuals['gt'].dim() == 5:
                            gt = visuals['gt'][0, idx, :, :, :]
                        else:
                            gt = visuals['gt'][0, :, :, :]
                        gt_img = tensor2img([gt])  # uint8, bgr
                        metric_data['img2'] = gt_img
                        metric_data_float['img2_float'] = gt

                    if save_img:
                        # if self.opt['is_train']:
                        #     raise NotImplementedError('saving image is not supported during training.')
                        # else:
                        if self.center_frame_only:  # vimeo-90k
                            clip_ = val_data['lq_path'].split('/')[-3]
                            seq_ = val_data['lq_path'].split('/')[-2]
                            name_ = f'{clip_}_{seq_}'
                            img_path_pred = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                      f"{name_}_{self.opt['name']}.png")
                            img_path_lq = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                     f"{name_}_{self.opt['name']}_lq.png")
                            img_path_gt = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                     f"{name_}_{self.opt['name']}_gt.png")
                        else:  # others
                            img_path_pred = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                      f"{idx:08d}_{self.opt['name']}.png")
                            img_path_lq = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                     f"{idx:08d}_{self.opt['name']}_lq.png")
                            img_path_gt = osp.join(self.opt['path']['visualization'], dataset_name, folder,
                                                     f"{idx:08d}_{self.opt['name']}_gt.png")
                            # image name only for REDS dataset
                        imwrite(result_img, img_path_pred)
                        imwrite(lq_img, img_path_lq)
                        if 'gt' in visuals:
                            imwrite(gt_img, img_path_gt)

                    # calculate metrics
                    if with_metrics:
                        for metric_idx, opt_ in enumerate(self.opt['val']['metrics'].values()):
                            if 'float' in opt_['type']:
                                result = calculate_metric(metric_data_float, opt_)
                            else:    
                                result = calculate_metric(metric_data, opt_)
                            # Store metrics on CPU to avoid validation-time CUDA memory growth.
                            self.metric_results[folder][idx, metric_idx] += float(result)
                pbar.update(1)
                pbar.set_description(f'Test {folder}')
            total_avg_results = self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
        pbar.close()
        # if rank == 0:
        return total_avg_results

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        
        logger = get_root_logger()
        
        # average all frames for each sub-folder
        # metric_results_avg is a dict:{
        #    'folder1': tensor (len(metrics)),
        #    'folder2': tensor (len(metrics))
        # }
        metric_results_avg = {}
        n_frames_map = getattr(self, '_val_num_frames_per_folder', {})
        for folder, tensor in self.metric_results.items():
            n_valid = int(n_frames_map.get(folder, tensor.shape[0]))
            n_valid = max(1, min(n_valid, tensor.shape[0]))
            metric_results_avg[folder] = tensor[:n_valid].mean(dim=0).cpu()
        # total_avg_results is a dict: {
        #    'metric1': float,
        #    'metric2': float
        # }
        import pandas as pd
        
        # df_dict = {'name': self.metric_all_dict['image_name']}
        for sub_img in self.metric_results:
            df_dict = {}
            # if isinstance(self.metric_results[sub_img], dict):
            for metric_idx, opt_ in enumerate(self.opt['val']['metrics'].values()):
                df_dict[f'{sub_img}_{metric_idx}'] = self.metric_results[sub_img][:, metric_idx].cpu()
            df = pd.DataFrame.from_dict(df_dict)
            csv_path = logger.handlers[1].baseFilename.replace(".log", f"{sub_img}.csv")
            df.to_csv(csv_path)
        
        total_avg_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
        for folder, tensor in metric_results_avg.items():
            for idx, metric in enumerate(total_avg_results.keys()):
                total_avg_results[metric] += metric_results_avg[folder][idx].item()
        # average among folders
        for metric in total_avg_results.keys():
            total_avg_results[metric] /= len(metric_results_avg)

        log_str = f'Validation {dataset_name}\n'
        for metric_idx, (metric, value) in enumerate(total_avg_results.items()):
            log_str += f'\t # {metric}: {value:.4f}'
            for folder, tensor in metric_results_avg.items():
                log_str += f'\t # {folder}: {tensor[metric_idx].item():.4f}'
            log_str += '\n'
        logger.info(log_str)
        if tb_logger:
            for metric_idx, (metric, value) in enumerate(total_avg_results.items()):
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)
                for folder, tensor in metric_results_avg.items():
                    tb_logger.add_scalar(f'metrics/{metric}/{folder}', tensor[metric_idx].item(), current_iter)
        return total_avg_results

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)

    def resume_training(self, resume_state):
        """Reload the optimizers and schedulers for resumed training.

        Args:
            resume_state (dict): Resume state.
        """
        resume_optimizers = resume_state['optimizers']
        # resume_schedulers = resume_state['schedulers']
        assert len(resume_optimizers) == len(self.optimizers), 'Wrong lengths of optimizers'
        # assert len(resume_schedulers) == len(self.schedulers), 'Wrong lengths of schedulers'
        for i, o in enumerate(resume_optimizers):
            self.optimizers[i].load_state_dict(o)
        # for i, s in enumerate(resume_schedulers):
            # self.schedulers[i].load_state_dict(s)
