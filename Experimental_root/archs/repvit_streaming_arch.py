"""Pipeline-style streaming inference for TSN with a DarkIRRepViT base model."""

from collections import deque

import torch
import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY

from .archs_2d.repvit import DarkIRRepViT, RepViTBlock


class StreamingTemporalShift(nn.Module):
    """Frame-wise equivalent of TemporalShift placed before a RepViTBlock."""

    def __init__(self, net, fold_div=8, shift_type='TSM'):
        super().__init__()
        self.net = net
        self.fold_div = int(fold_div)
        self.shift_type = shift_type
        self.center = None
        self.past = None

        if 'multiDelayCausal' in shift_type:
            raise NotImplementedError(
                'DarkIRRepViT streaming does not support multiDelayCausal shift.'
            )
        self.past_only = 'toFutureOnly' in shift_type

    @property
    def delay(self):
        return 0 if self.past_only else 1

    def reset(self):
        self.center = None
        self.past = None

    def _past_only_shift(self, x):
        if x is None:
            return None
        fold = x.shape[1] // self.fold_div
        if self.past is None:
            past = x.new_zeros(x.shape[0], 2 * fold, x.shape[2], x.shape[3])
        else:
            past = self.past
        shifted = torch.cat((past, x[:, 2 * fold:]), dim=1)
        self.past = x[:, :2 * fold].detach().clone()
        return shifted

    def _bidirectional_shift(self, input_right):
        if self.center is None:
            if input_right is not None:
                fold = input_right.shape[1] // self.fold_div
                self.center = input_right
                self.past = input_right.new_zeros(
                    input_right.shape[0], fold, input_right.shape[2], input_right.shape[3]
                )
            return None

        center = self.center
        fold = center.shape[1] // self.fold_div
        if input_right is None:
            future = center.new_zeros(
                center.shape[0], fold, center.shape[2], center.shape[3]
            )
        else:
            future = input_right[:, :fold]

        shifted = torch.cat((future, self.past, center[:, 2 * fold:]), dim=1)
        self.past = center[:, fold:2 * fold].detach().clone()
        self.center = input_right
        return shifted

    def forward(self, x):
        if self.past_only:
            shifted = self._past_only_shift(x)
        else:
            shifted = self._bidirectional_shift(x)
        if shifted is None:
            return None
        return self.net(shifted)


def _wrap_repvit_blocks(parent, shift_budget, fold_div, shift_type):
    for name, child in list(parent.named_children()):
        limit = shift_budget['limit']
        if limit is not None and shift_budget['added'] >= limit:
            break

        if isinstance(child, RepViTBlock):
            wrapped = StreamingTemporalShift(
                child, fold_div=fold_div, shift_type=shift_type)
            setattr(parent, name, wrapped)
            shift_budget['added'] += 1
            shift_budget['delay'] += wrapped.delay
            continue

        _wrap_repvit_blocks(child, shift_budget, fold_div, shift_type)


def _extract_checkpoint_state(checkpoint):
    state = checkpoint.get('params', checkpoint)
    if not isinstance(state, dict):
        raise TypeError('Checkpoint parameters must be a state_dict.')

    result = {}
    for key, value in state.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        result[key] = value
    return result


@ARCH_REGISTRY.register()
class BSVDDarkIRRepViT(nn.Module):
    """DarkIRRepViT with block-level temporal buffers and aligned U-Net skips."""

    def __init__(
            self,
            base_model='DarkIRRepViT',
            shift_type='TSM',
            shift_div=8,
            shift_num=None,
            num_shift=None,
            net2d_opt=None,
            pretrain_ckpt=None,
            **kwargs):
        super().__init__()
        del kwargs

        if base_model not in ('DarkIRRepViT', 'DarkIR'):
            raise NotImplementedError(
                'BSVDDarkIRRepViT only supports DarkIRRepViT, got {}.'.format(
                    base_model)
            )
        if shift_num is not None and num_shift is not None and shift_num != num_shift:
            raise ValueError(
                'shift_num and num_shift must match when both are provided.'
            )

        self.base_model_name = base_model
        self.shift_type = shift_type
        self.shift_div = int(shift_div)
        self.shift_num_limit = shift_num if shift_num is not None else num_shift
        self.net2d_opt = dict(net2d_opt or {})
        self.base_model = DarkIRRepViT(**self.net2d_opt)

        shift_budget = {
            'limit': self.shift_num_limit,
            'added': 0,
            'delay': 0,
        }
        if shift_type != 'no_temporal_shift':
            _wrap_repvit_blocks(
                self.base_model, shift_budget, self.shift_div, shift_type)

        self.buffer_shift_num = shift_budget['added']
        self.shift_num = shift_budget['delay']
        self._init_queues()
        print(
            '=> Streaming RepViTBlock count: {}, pipeline delay: {}'.format(
                self.buffer_shift_num, self.shift_num)
        )

        if pretrain_ckpt is not None:
            self.load_from_checkpoint(pretrain_ckpt)

    def _init_queues(self):
        self.input_queue = deque()
        self.middle_queue = deque()
        self.skip_queues = [
            deque() for _ in range(len(self.base_model.encoders))
        ]
        self.output_size_queue = deque()

    @staticmethod
    def _stage_forward(stage, x):
        for block in stage:
            if x is None and not isinstance(block, StreamingTemporalShift):
                continue
            x = block(x)
        return x

    def reset(self):
        for module in self.modules():
            if isinstance(module, StreamingTemporalShift):
                module.reset()
        self._init_queues()

    def feedin_one_element(self, x):
        if x is not None:
            if x.dim() != 4:
                raise ValueError('Each streaming frame must have shape [N,C,H,W].')
            h, w = x.shape[-2:]
            self.output_size_queue.append((h, w))
            x = self.base_model.check_image_size(x)
            self.input_queue.append(x)
            x = self.base_model.intro(x)

        for index, (encoder, down) in enumerate(
                zip(self.base_model.encoders, self.base_model.downs)):
            x = self._stage_forward(encoder, x)
            if x is not None:
                self.skip_queues[index].append(x)
                x = down(x)

        x_light = self._stage_forward(self.base_model.middle_blks_enc, x)
        if x_light is not None:
            self.middle_queue.append(x_light)

        x = self._stage_forward(self.base_model.middle_blks_dec, x_light)
        if x is not None:
            x = x + self.middle_queue.popleft()

        for index, (decoder, up) in enumerate(
                zip(self.base_model.decoders, self.base_model.ups)):
            if x is not None:
                x = up(x)
                skip_index = len(self.skip_queues) - 1 - index
                x = x + self.skip_queues[skip_index].popleft()
            x = self._stage_forward(decoder, x)

        if x is None:
            return None

        x = self.base_model.ending(x) + self.input_queue.popleft()
        h, w = self.output_size_queue.popleft()
        return x[:, :, :h, :w]

    def streaming_forward(self, input_seq):
        if isinstance(input_seq, torch.Tensor):
            if input_seq.dim() != 4:
                raise ValueError('streaming_forward expects [T,C,H,W].')
            input_seq = [input_seq[i:i + 1] for i in range(input_seq.shape[0])]
        elif not isinstance(input_seq, (list, tuple)):
            raise TypeError('input_seq must be a tensor, list, or tuple.')

        outputs = []
        with torch.no_grad():
            for frame in input_seq:
                output = self.feedin_one_element(frame)
                if output is not None:
                    outputs.append(output)

            for _ in range(self.shift_num):
                output = self.feedin_one_element(None)
                if output is not None:
                    outputs.append(output)

        expected = len(input_seq)
        if len(outputs) != expected:
            self.reset()
            raise RuntimeError(
                'Streaming pipeline produced {} frames for {} inputs.'.format(
                    len(outputs), expected)
            )

        result = torch.cat(outputs, dim=0)
        self.reset()
        return result

    def forward(self, input, noise_map=None):
        if noise_map is not None:
            input = torch.cat([input, noise_map], dim=2 if input.dim() == 5 else 1)

        if input.dim() == 4:
            return self.streaming_forward(input)
        if input.dim() != 5:
            raise ValueError('Expected input shape [N,F,C,H,W] or [F,C,H,W].')

        batch_outputs = []
        for batch_index in range(input.shape[0]):
            batch_outputs.append(self.streaming_forward(input[batch_index]))
        return torch.stack(batch_outputs, dim=0)

    def load_from_checkpoint(self, path, strict=True):
        checkpoint = torch.load(path, map_location='cpu')
        state = _extract_checkpoint_state(checkpoint)
        self.load_state_dict(state, strict=strict)
        print('load streaming weights from {}'.format(path))

    def count_shift(self):
        return self.buffer_shift_num


@ARCH_REGISTRY.register()
class DarkIRRepViTStreaming(BSVDDarkIRRepViT):
    """Readable config alias for BSVDDarkIRRepViT."""

