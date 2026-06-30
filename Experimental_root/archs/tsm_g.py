from torch import nn
import torch
from basicsr.utils.registry import ARCH_REGISTRY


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


@ARCH_REGISTRY.register()
class TSN_G(nn.Module):
    """
    Temporal-shift denoiser with gain-map concatenation.
    """

    def __init__(
        self,
        num_segments=11,
        base_model='WNet_multistage_raw',
        shift_type='TSM',
        shift_div=8,
        inplace=False,
        net2d_opt={},
        enable_past_buffer=True,
        **kwargs
    ):
        super(TSN_G, self).__init__()

        self.reshape = True
        self.num_segments = num_segments
        self.shift_type = shift_type
        self.shift_div = shift_div
        self.base_model_name = base_model
        self.net2d_opt = net2d_opt
        self.enable_past_buffer = enable_past_buffer
        self.inplace = inplace
        self._prepare_base_model(base_model)

    def _prepare_base_model(self, base_model):
        print('=> base model: {}'.format(base_model))
        ShiftOutputCvBlock = int

        if base_model == 'WNet_multistage':
            from .archs_2d.wnet_models import WNet, CvBlock
            self.base_model = WNet(**self.net2d_opt)
        elif base_model == 'WNet_multistage_raw':
            from .archs_2d.wnet_models import WNetRaw, CvBlock
            self.base_model = WNetRaw(**self.net2d_opt)
        else:
            print('No such model')
            raise NotImplementedError

        if self.shift_type != 'no_temporal_shift':
            from .temporal_shift_ops.temporal_shift import TemporalShift
            for m in self.base_model.modules():
                if isinstance(m, CvBlock) or isinstance(m, ShiftOutputCvBlock):
                    print('Adding temporal shift... {} {}'.format(m.c1, m.c2))
                    m.c1 = TemporalShift(
                        m.c1,
                        self.num_segments,
                        self.shift_div,
                        self.shift_type,
                        inplace=self.inplace,
                        enable_past_buffer=self.enable_past_buffer
                    )
                    m.c2 = TemporalShift(
                        m.c2,
                        self.num_segments,
                        self.shift_div,
                        self.shift_type,
                        inplace=self.inplace,
                        enable_past_buffer=self.enable_past_buffer
                    )

    def forward(self, input, g_map=None):
        if g_map is not None:
            if len(input.shape) == 5:
                _, _, _, H, W = input.shape
                if len(g_map.shape) == 3:
                    g_map = g_map.unsqueeze(-1).unsqueeze(-1)
                elif len(g_map.shape) == 4:
                    g_map = g_map.unsqueeze(-1)
                if g_map.shape[-2:] == (1, 1):
                    g_map = g_map.expand(-1, -1, -1, H, W)
                input = torch.cat([input, g_map], dim=2)
            else:
                _, _, H, W = input.shape
                if len(g_map.shape) == 2:
                    g_map = g_map.unsqueeze(-1).unsqueeze(-1)
                if g_map.shape[-2:] == (1, 1):
                    g_map = g_map.expand(-1, -1, H, W)
                input = torch.cat([input, g_map], dim=1)

        # N, F, C, H, W -> (N*F, C, H, W)
        if len(input.shape) == 5:
            N, F, C, H, W = input.shape
            # Training-time TSM shift() reshapes by n_segment and requires exact match.
            # Eval-time batch_shift() works on frame streams directly.
            if self.training and F != self.num_segments:
                raise ValueError(
                    f"TSN_G expects F == num_segments for temporal shift grouping, "
                    f"but got F={F}, num_segments={self.num_segments}."
                )
            model_input = input.reshape(N * F, C, H, W)
            base_out = self.base_model(model_input)
            _, Cout, Hout, Wout = base_out.shape
            base_out = base_out.reshape(N, F, Cout, Hout, Wout)
        else:
            base_out = self.base_model(input)

        return base_out


@ARCH_REGISTRY.register()
class TSN_GG(TSN_G):
    """
    Temporal-shift denoiser with g-conditioned predicted variance map input.
    """

    def __init__(self, *args, noise_predictor_mid_ch=None, noise_mid_ch=None, **kwargs):
        super().__init__(*args, **kwargs)
        noise_mid_ch = _resolve_noise_predictor_mid_ch(
            noise_predictor_mid_ch=noise_predictor_mid_ch,
            noise_mid_ch=noise_mid_ch,
        )
        self.noise_predictor = NoiseVarPredictor(in_ch=5, mid_ch=noise_mid_ch, out_ch=4)

    def forward(self, input, g_map=None):
        if len(input.shape) == 5:
            n, f, _, h, w = input.shape
            if g_map is None:
                g_map = torch.zeros((n, f, 1, 1, 1), device=input.device, dtype=input.dtype)
            elif len(g_map.shape) == 3:
                g_map = g_map.unsqueeze(-1).unsqueeze(-1)
            elif len(g_map.shape) == 4:
                g_map = g_map.unsqueeze(-1)
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, -1, h, w)

            model_input = input.reshape(n * f, input.shape[2], h, w)
            model_g = g_map.reshape(n * f, g_map.shape[2], h, w)
            noise_var = self.noise_predictor(torch.cat([model_input, model_g], dim=1))
            input = torch.cat([input, noise_var.reshape(n, f, noise_var.shape[1], h, w)], dim=2)
        else:
            _, _, h, w = input.shape
            if g_map is None:
                g_map = torch.zeros((input.shape[0], 1, 1, 1), device=input.device, dtype=input.dtype)
            elif len(g_map.shape) == 2:
                g_map = g_map.unsqueeze(-1).unsqueeze(-1)
            if g_map.shape[-2:] == (1, 1):
                g_map = g_map.expand(-1, -1, h, w)
            noise_var = self.noise_predictor(torch.cat([input, g_map], dim=1))
            input = torch.cat([input, noise_var], dim=1)

        # N, F, C, H, W -> (N*F, C, H, W)
        if len(input.shape) == 5:
            n, f, c, h, w = input.shape
            # Training-time TSM shift() reshapes by n_segment and requires exact match.
            # Eval-time batch_shift() works on frame streams directly.
            if self.training and f != self.num_segments:
                raise ValueError(
                    f"TSN_GG expects F == num_segments for temporal shift grouping, "
                    f"but got F={f}, num_segments={self.num_segments}."
                )
            model_input = input.reshape(n * f, c, h, w)
            base_out = self.base_model(model_input)
            _, cout, hout, wout = base_out.shape
            base_out = base_out.reshape(n, f, cout, hout, wout)
        else:
            base_out = self.base_model(input)

        return base_out
