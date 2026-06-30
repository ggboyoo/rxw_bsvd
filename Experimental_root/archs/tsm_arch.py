# Code for "TSM: Temporal Shift Module for Efficient Video Understanding"
# arXiv:1811.08383
# Ji Lin*, Chuang Gan, Song Han
# {jilin, songhan}@mit.edu, ganchuang@csail.mit.edu

from torch import nn
import torch
from basicsr.utils.registry import ARCH_REGISTRY

@ARCH_REGISTRY.register()
class TSN(nn.Module):
    """
        Temporal-shift denoiser during training
    """
    def __init__(self, 
                 num_segments=11,
                 base_model='WNet_multistage', 
                 shift_type='TSM', 
                 shift_div=8,
                 shift_num=None,
                 inplace=False,
                 net2d_opt={},
                 enable_past_buffer=True,
                 num_shift=None,
                 **kwargs):

        super(TSN, self).__init__()

        if shift_num is not None and num_shift is not None and shift_num != num_shift:
            raise ValueError(
                'shift_num and num_shift must match when both are provided, '
                'but got {} and {}.'.format(shift_num, num_shift)
            )

        self.reshape = True
        self.num_segments = num_segments
        self.shift_type = shift_type
        self.shift_div = shift_div
        self.shift_num_limit = shift_num if shift_num is not None else num_shift
        self.base_model_name = base_model
        self.net2d_opt = net2d_opt
        self.enable_past_buffer = enable_past_buffer        
        self.inplace = inplace
        self._prepare_base_model(base_model)

    def _wrap_blocks_with_temporal_shift(
            self, parent, block_type, temporal_shift_type, shift_budget):
        for name, child in list(parent.named_children()):
            max_shift = shift_budget['limit']
            if max_shift is not None and shift_budget['added'] >= max_shift:
                break

            if isinstance(child, block_type):
                print('Adding temporal shift before {} ({}/{})'.format(
                    child,
                    shift_budget['added'] + 1,
                    max_shift if max_shift is not None else 'all'))
                wrapped = temporal_shift_type(
                    child,
                    self.num_segments,
                    self.shift_div,
                    self.shift_type,
                    inplace=self.inplace,
                    enable_past_buffer=self.enable_past_buffer,
                )
                setattr(parent, name, wrapped)
                shift_budget['added'] += 1
                continue

            self._wrap_blocks_with_temporal_shift(
                child, block_type, temporal_shift_type, shift_budget)

    def _prepare_base_model(self, base_model):
        print('=> base model: {}'.format(base_model))
        ShiftOutputCvBlock = int
        RepViTBlock = None

        if base_model == 'WNet_multistage':
            from .archs_2d.wnet_models import WNet, CvBlock
            self.base_model = WNet(**self.net2d_opt)
        elif base_model == 'WNet_multistage_raw':
            from .archs_2d.wnet_models import WNetRaw, CvBlock
            self.base_model = WNetRaw(**self.net2d_opt)
        elif base_model in ('Unet_slim', 'UnetSlim', 'unet_slim', 'Unet_slim_raw'):
            from .archs_2d.slim_dn import Unet_slim
            CvBlock = type(None)
            unet_opt = dict(self.net2d_opt)
            if 'in_ch' in unet_opt and 'in_channel' not in unet_opt:
                unet_opt['in_channel'] = unet_opt.pop('in_ch')
            if 'out_ch' in unet_opt and 'out_channel' not in unet_opt:
                unet_opt['out_channel'] = unet_opt.pop('out_ch')
            if 'chns' in unet_opt and 'bc' not in unet_opt:
                chns = unet_opt.pop('chns')
                unet_opt['bc'] = chns[0] if isinstance(chns, (list, tuple)) else chns
            for key in ('mid_ch', 'shift_input', 'norm', 'interm_ch', 'act', 'blind'):
                unet_opt.pop(key, None)
            self.base_model = Unet_slim(**unet_opt)
        elif base_model in ('DarkIRRepViT', 'DarkIR'):
            from .archs_2d.repvit import DarkIRRepViT, RepViTBlock
            CvBlock = type(None)
            self.base_model = DarkIRRepViT(**self.net2d_opt)

        else:
            print('No such model')
            raise NotImplementedError

        if self.shift_type != 'no_temporal_shift':
            from .temporal_shift_ops.temporal_shift import TemporalShift
            max_shift = self.shift_num_limit
            if RepViTBlock is not None:
                shift_budget = {'limit': max_shift, 'added': 0}
                self._wrap_blocks_with_temporal_shift(
                    self.base_model, RepViTBlock, TemporalShift, shift_budget)
                added = shift_budget['added']
            else:
                added = 0
                for m in self.base_model.modules():
                    if isinstance(m, CvBlock) or isinstance(m, ShiftOutputCvBlock):
                        for attr in ('c1', 'c2'):
                            if max_shift is not None and added >= max_shift:
                                break
                            conv = getattr(m, attr)
                            print('Adding temporal shift... {} ({}/{})'.format(
                                conv, added + 1,
                                max_shift if max_shift is not None else 'all'))
                            wrapped = TemporalShift(
                                conv, self.num_segments, self.shift_div, self.shift_type,
                                inplace=self.inplace,
                                enable_past_buffer=self.enable_past_buffer)
                            setattr(m, attr, wrapped)
                            added += 1
                    if max_shift is not None and added >= max_shift:
                        break
            self.shift_num = added
            print('=> TemporalShift count: {}'.format(added))
        else:
            self.shift_num = 0



    def forward(self, input, noise_map=None):
        # N, F, C, H, W -> (N*F, C, H, W)
        if noise_map != None:
            input = torch.cat([input, noise_map], dim=2)
        if len(input.shape)==5:
            N, F, C, H, W = input.shape
            model_input = input.reshape(N*F, C, H, W)
        else:
            model_input = input
        base_out = self.base_model(model_input)
        if len(input.shape)==5:
            NF, C, H, W = base_out.shape
            base_out = base_out.reshape(N, F, C, H, W)
        return base_out
    
