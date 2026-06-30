import torch
from torch import nn
from basicsr.utils.registry import ARCH_REGISTRY

from .bsvd_arch import BSVD, BSVDRaw, extract_dict


def _expand_g_map_like_input(input_tensor, g_map):
    """Expand gain map to match input spatial (and temporal) shape."""
    if g_map is None:
        return None

    if len(input_tensor.shape) == 5:
        # input: [N, F, C, H, W]
        _, _, _, h, w = input_tensor.shape
        if len(g_map.shape) == 3:
            g_map = g_map.unsqueeze(-1).unsqueeze(-1)  # [N, F, Cg, 1, 1]
        elif len(g_map.shape) == 4:
            g_map = g_map.unsqueeze(-1)  # [N, F, Cg, H, 1] or [N, F, Cg, 1, W]
        if g_map.shape[-2:] == (1, 1):
            g_map = g_map.expand(-1, -1, -1, h, w)
        return g_map

    # input: [NF, C, H, W]
    _, _, h, w = input_tensor.shape
    if len(g_map.shape) == 2:
        g_map = g_map.unsqueeze(-1).unsqueeze(-1)  # [NF, Cg, 1, 1]
    if g_map.shape[-2:] == (1, 1):
        g_map = g_map.expand(-1, -1, h, w)
    return g_map


class NoiseVarPredictor(nn.Module):
    """Predict 4-channel noise variance map from input(4ch)+g(1ch)."""

    def __init__(self, in_ch=5, mid_ch=32, out_ch=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.Softplus(),  # keep variance non-negative
        )

    def forward(self, x):
        return self.net(x)


def _resolve_noise_predictor_mid_ch(noise_predictor_mid_ch=None, noise_mid_ch=None):
    """Resolve noise predictor hidden channels with backward compatibility."""
    if noise_predictor_mid_ch is not None:
        return noise_predictor_mid_ch
    if noise_mid_ch is not None:
        return noise_mid_ch
    return 32


def _extract_noise_predictor_state(ckpt_state):
    """Extract noise predictor submodule state dict from a loaded checkpoint state."""
    if ckpt_state is None:
        return None
    prefixes = [
        "noise_predictor.",
        "module.noise_predictor.",
    ]
    out = {}
    for k, v in ckpt_state.items():
        for p in prefixes:
            if k.startswith(p):
                out[k[len(p):]] = v
                break
    return out if len(out) > 0 else None


def _resolve_ckpt_state(ckpt):
    """Resolve checkpoint state dict with priority: params_ema > params > root."""
    if not isinstance(ckpt, dict):
        return ckpt
    if 'params_ema' in ckpt:
        return ckpt['params_ema']
    if 'params' in ckpt:
        return ckpt['params']
    return ckpt


def _load_bsvd_backbone_from_state(model, ckpt_state):
    """Load BSVD/BSVDRaw backbone (temp1/temp2) from a unified state dict."""
    if not isinstance(ckpt_state, dict) or len(ckpt_state) == 0:
        raise ValueError("Invalid checkpoint state for backbone loading.")
    if 'module' in list(ckpt_state.keys())[0]:
        base_name = 'module.base_model.'
    else:
        base_name = 'base_model.'
    ckpt_state_1 = extract_dict(ckpt_state, string_name=base_name + 'nets_list.0.')
    ckpt_state_2 = extract_dict(ckpt_state, string_name=base_name + 'nets_list.1.')
    model.temp1.load_from(ckpt_state_1)
    model.temp2.load_from(ckpt_state_2)


@ARCH_REGISTRY.register()
class BSVD_G(BSVD):
    """BSVD with gain-map concatenation input."""

    def feedin_one_element(self, x, g_map=None):
        if x is not None and g_map is not None:
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, x.shape[-2], x.shape[-1])
            x = torch.cat([x, g_map], dim=1)
        return super().feedin_one_element(x)

    def _streaming_forward_with_gain(self, input_seq, g_seq=None):
        """Streaming inference: feed one frame (+ one gain) each step."""
        out_seq = []
        if isinstance(input_seq, torch.Tensor):
            n, c, h, w = input_seq.shape
            input_seq = [input_seq[i:i + 1, ...] for i in range(n)]
        if isinstance(g_seq, torch.Tensor):
            g_seq = [g_seq[i:i + 1, ...] for i in range(g_seq.shape[0])]

        assert isinstance(input_seq, list), "convert the input into a sequence"

        with torch.no_grad():
            for i, x in enumerate(input_seq):
                g = g_seq[i] if g_seq is not None else None
                x_out = self.feedin_one_element(x, g)
                out_seq.append(x_out)

            end_out = self.feedin_one_element(None)
            out_seq.append(end_out)

            while 1:
                end_out = self.feedin_one_element(None)
                if len(out_seq) == (self.shift_num + len(input_seq)):
                    break
                out_seq.append(end_out)

            out_seq_clip = out_seq[self.shift_num:]
            self.reset()
            return torch.cat(out_seq_clip, dim=0)

    def forward(self, input, g_map=None):
        n, f, c, h, w = input.shape
        input = input.reshape(n * f, c, h, w)
        g_seq = None
        if g_map is not None:
            g_map = _expand_g_map_like_input(input.view(n, f, c, h, w), g_map)
            g_seq = g_map.reshape(n * f, g_map.shape[2], g_map.shape[3], g_map.shape[4])
        base_out = self._streaming_forward_with_gain(input, g_seq=g_seq)
        _, c, h, w = base_out.shape
        base_out = base_out.reshape(n, f, c, h, w)
        return base_out


@ARCH_REGISTRY.register()
class BSVDRaw_G(BSVDRaw):
    """BSVDRaw with gain-map concatenation input."""

    def feedin_one_element(self, x, g_map=None):
        if x is not None and g_map is not None:
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, x.shape[-2], x.shape[-1])
            x = torch.cat([x, g_map], dim=1)
        return super().feedin_one_element(x)

    def _streaming_forward_with_gain(self, input_seq, g_seq=None):
        """Streaming inference: feed one frame (+ one gain) each step."""
        out_seq = []
        if isinstance(input_seq, torch.Tensor):
            n, c, h, w = input_seq.shape
            input_seq = [input_seq[i:i + 1, ...] for i in range(n)]
        if isinstance(g_seq, torch.Tensor):
            g_seq = [g_seq[i:i + 1, ...] for i in range(g_seq.shape[0])]

        assert isinstance(input_seq, list), "convert the input into a sequence"

        with torch.no_grad():
            for i, x in enumerate(input_seq):
                g = g_seq[i] if g_seq is not None else None
                x_out = self.feedin_one_element(x, g)
                out_seq.append(x_out)

            end_out = self.feedin_one_element(None)
            out_seq.append(end_out)

            while 1:
                end_out = self.feedin_one_element(None)
                if len(out_seq) == (self.shift_num + len(input_seq)):
                    break
                out_seq.append(end_out)

            out_seq_clip = out_seq[self.shift_num:]
            self.reset()
            return torch.cat(out_seq_clip, dim=0)

    def forward(self, input, g_map=None):
        n, f, c, h, w = input.shape
        input = input.reshape(n * f, c, h, w)
        g_seq = None
        if g_map is not None:
            g_map = _expand_g_map_like_input(input.view(n, f, c, h, w), g_map)
            g_seq = g_map.reshape(n * f, g_map.shape[2], g_map.shape[3], g_map.shape[4])
        base_out = self._streaming_forward_with_gain(input, g_seq=g_seq)
        _, c, h, w = base_out.shape
        base_out = base_out.reshape(n, f, c, h, w)
        return base_out


@ARCH_REGISTRY.register()
class BSVD_GG(BSVD):
    """BSVD with g-conditioned predicted variance map input."""

    def __init__(self, *args, noise_predictor_mid_ch=None, noise_mid_ch=None, **kwargs):
        # BSVD.__init__ calls self.load(pretrain_ckpt). For GG variants we must
        # create noise_predictor first, so defer checkpoint loading to below.
        pretrain_ckpt = kwargs.pop('pretrain_ckpt', './experiments/pretrained_ckpt/bsvd-64.pth')
        super().__init__(*args, pretrain_ckpt=None, **kwargs)
        noise_mid_ch = _resolve_noise_predictor_mid_ch(
            noise_predictor_mid_ch=noise_predictor_mid_ch,
            noise_mid_ch=noise_mid_ch,
        )
        self.noise_predictor = NoiseVarPredictor(in_ch=5, mid_ch=noise_mid_ch, out_ch=4)
        if pretrain_ckpt is not None:
            self.load(pretrain_ckpt)

    def load(self, path):
        # 1) Resolve checkpoint state (supports params_ema / params / plain state_dict).
        ckpt = torch.load(path)
        ckpt_state = _resolve_ckpt_state(ckpt)
        print("load from %s" % path)
        # 2) Load BSVD backbone weights (temp1/temp2).
        _load_bsvd_backbone_from_state(self, ckpt_state)
        # 3) Load GG-specific noise predictor if present in checkpoint.
        np_state = _extract_noise_predictor_state(ckpt_state)
        if np_state is not None:
            self.noise_predictor.load_state_dict(np_state, strict=True)
            print("load noise_predictor from %s" % path)
        else:
            print("noise_predictor weights not found in %s, keep current initialization" % path)

    def feedin_one_element(self, x, g_map=None):
        if x is not None:
            if g_map is None:
                g_map = torch.zeros((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype)
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, x.shape[-2], x.shape[-1])
            noise_var = self.noise_predictor(torch.cat([x, g_map], dim=1))
            x = torch.cat([x, noise_var], dim=1)
        return super().feedin_one_element(x)

    def _streaming_forward_with_gain(self, input_seq, g_seq=None):
        out_seq = []
        if isinstance(input_seq, torch.Tensor):
            n, c, h, w = input_seq.shape
            input_seq = [input_seq[i:i + 1, ...] for i in range(n)]
        if isinstance(g_seq, torch.Tensor):
            g_seq = [g_seq[i:i + 1, ...] for i in range(g_seq.shape[0])]

        assert isinstance(input_seq, list), "convert the input into a sequence"

        with torch.no_grad():
            for i, x in enumerate(input_seq):
                g = g_seq[i] if g_seq is not None else None
                x_out = self.feedin_one_element(x, g)
                out_seq.append(x_out)

            end_out = self.feedin_one_element(None)
            out_seq.append(end_out)

            while 1:
                end_out = self.feedin_one_element(None)
                if len(out_seq) == (self.shift_num + len(input_seq)):
                    break
                out_seq.append(end_out)

            out_seq_clip = out_seq[self.shift_num:]
            self.reset()
            return torch.cat(out_seq_clip, dim=0)

    def forward(self, input, g_map=None):
        n, f, c, h, w = input.shape
        input = input.reshape(n * f, c, h, w)
        g_seq = None
        if g_map is not None:
            g_map = _expand_g_map_like_input(input.view(n, f, c, h, w), g_map)
            g_seq = g_map.reshape(n * f, g_map.shape[2], g_map.shape[3], g_map.shape[4])
        base_out = self._streaming_forward_with_gain(input, g_seq=g_seq)
        _, c, h, w = base_out.shape
        base_out = base_out.reshape(n, f, c, h, w)
        return base_out


@ARCH_REGISTRY.register()
class BSVDRaw_GG(BSVDRaw):
    """BSVDRaw with g-conditioned predicted variance map input."""

    def __init__(self, *args, noise_predictor_mid_ch=None, noise_mid_ch=None, **kwargs):
        # BSVDRaw.__init__ calls self.load(pretrain_ckpt). For GG variants we must
        # create noise_predictor first, so defer checkpoint loading to below.
        pretrain_ckpt = kwargs.pop('pretrain_ckpt', './experiments/pretrained_ckpt/bsvd_raw.pth')
        super().__init__(*args, pretrain_ckpt=None, **kwargs)
        noise_mid_ch = _resolve_noise_predictor_mid_ch(
            noise_predictor_mid_ch=noise_predictor_mid_ch,
            noise_mid_ch=noise_mid_ch,
        )
        self.noise_predictor = NoiseVarPredictor(in_ch=5, mid_ch=noise_mid_ch, out_ch=4)
        if pretrain_ckpt is not None:
            self.load(pretrain_ckpt)

    def load(self, path):
        # 1) Resolve checkpoint state (supports params_ema / params / plain state_dict).
        ckpt = torch.load(path)
        ckpt_state = _resolve_ckpt_state(ckpt)
        print("load from %s" % path)
        # 2) Load BSVDRaw backbone weights (temp1/temp2).
        _load_bsvd_backbone_from_state(self, ckpt_state)
        # 3) Load GG-specific noise predictor if present in checkpoint.
        np_state = _extract_noise_predictor_state(ckpt_state)
        if np_state is not None:
            self.noise_predictor.load_state_dict(np_state, strict=True)
            print("load noise_predictor from %s" % path)
        else:
            print("noise_predictor weights not found in %s, keep current initialization" % path)

    def feedin_one_element(self, x, g_map=None):
        if x is not None:
            if g_map is None:
                g_map = torch.zeros((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype)
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, x.shape[-2], x.shape[-1])
            noise_var = self.noise_predictor(torch.cat([x, g_map], dim=1))
            x = torch.cat([x, noise_var], dim=1)
        return super().feedin_one_element(x)

    def _streaming_forward_with_gain(self, input_seq, g_seq=None):
        out_seq = []
        if isinstance(input_seq, torch.Tensor):
            n, c, h, w = input_seq.shape
            input_seq = [input_seq[i:i + 1, ...] for i in range(n)]
        if isinstance(g_seq, torch.Tensor):
            g_seq = [g_seq[i:i + 1, ...] for i in range(g_seq.shape[0])]

        assert isinstance(input_seq, list), "convert the input into a sequence"

        with torch.no_grad():
            for i, x in enumerate(input_seq):
                g = g_seq[i] if g_seq is not None else None
                x_out = self.feedin_one_element(x, g)
                out_seq.append(x_out)

            end_out = self.feedin_one_element(None)
            out_seq.append(end_out)

            while 1:
                end_out = self.feedin_one_element(None)
                if len(out_seq) == (self.shift_num + len(input_seq)):
                    break
                out_seq.append(end_out)

            out_seq_clip = out_seq[self.shift_num:]
            self.reset()
            return torch.cat(out_seq_clip, dim=0)

    def forward(self, input, g_map=None):
        n, f, c, h, w = input.shape
        input = input.reshape(n * f, c, h, w)
        g_seq = None
        if g_map is not None:
            g_map = _expand_g_map_like_input(input.view(n, f, c, h, w), g_map)
            g_seq = g_map.reshape(n * f, g_map.shape[2], g_map.shape[3], g_map.shape[4])
        base_out = self._streaming_forward_with_gain(input, g_seq=g_seq)
        _, c, h, w = base_out.shape
        base_out = base_out.reshape(n, f, c, h, w)
        return base_out
