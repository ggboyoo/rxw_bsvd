"""Unit tests for MultiDelayCausalShift / TemporalBankFusion."""

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "multi_delay_causal_shift",
    ROOT / "Experimental_root/archs/temporal_shift_ops/multi_delay_causal_shift.py",
)
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
MultiDelayCausalShift = _m.MultiDelayCausalShift
TemporalBankFusion = _m.TemporalBankFusion
crop_warmup_frames = _m.crop_warmup_frames
split_channel_groups = _m.split_channel_groups


def test_channel_groups_remainder_to_last():
    groups = split_channel_groups(10, 4)
    assert groups == [(0, 2), (2, 4), (4, 6), (6, 10)]


def test_multi_delay_shift_values():
    delays = [0, 1, 2, 3]
    mod = MultiDelayCausalShift(delays=delays)
    # B=1, T=5, C=4, H=W=1 — channel i uses delay i, fill constant = frame index
    feat = torch.zeros(1, 5, 4, 1, 1)
    for ch in range(4):
        feat[:, :, ch, :, :] = float(ch)
    out = mod(feat)
    assert out.shape == feat.shape
    # delay 0: same frame
    assert torch.allclose(out[0, :, 0], feat[0, :, 0])
    # delay 1: t=0 padded; t=1 copies t=0 (channel value = 1.0)
    assert out[0, 0, 1].item() == 0.0
    assert out[0, 1, 1].item() == 1.0
    assert out[0, 2, 1].item() == 1.0
    # delay 2/3: zero while t < delay
    assert out[0, 0, 2].item() == 0.0
    assert out[0, 1, 2].item() == 0.0
    assert out[0, 2, 2].item() == 2.0
    assert out[0, 0, 3].item() == 0.0
    assert out[0, 2, 3].item() == 0.0
    assert out[0, 3, 3].item() == 3.0


def test_output_shape_and_delay_zero():
    feat = torch.randn(2, 7, 16, 8, 8)
    mod = MultiDelayCausalShift(delays=[0, 1, 2, 3])
    out = mod(feat)
    assert out.shape == feat.shape
    groups = split_channel_groups(16, 4)
    c0, c1 = groups[0]
    assert torch.allclose(out[:, :, c0:c1], feat[:, :, c0:c1])


def test_crop_warmup_frames():
    pred = torch.randn(2, 10, 4, 8, 8)
    target = torch.randn_like(pred)
    p2, t2 = crop_warmup_frames(pred, target, 3)
    assert p2.shape == (2, 7, 4, 8, 8)
    assert t2.shape == p2.shape


def test_crop_warmup_raises():
    pred = torch.randn(1, 3, 4, 1, 1)
    target = pred.clone()
    try:
        crop_warmup_frames(pred, target, 3)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_fusion_residual():
    fusion = TemporalBankFusion(8, fusion_type="conv1x1", residual=True)
    feat = torch.randn(1, 4, 8, 4, 4)
    shifted = torch.randn_like(feat)
    out = fusion(feat, shifted)
    assert out.shape == feat.shape


def test_fp16_cuda_if_available():
    if not torch.cuda.is_available():
        return
    mod = MultiDelayCausalShift(delays=[0, 1, 2, 3]).cuda().half()
    feat = torch.randn(1, 5, 8, 4, 4, device="cuda", dtype=torch.float16)
    out = mod(feat)
    assert out.dtype == torch.float16
    assert out.shape == feat.shape


if __name__ == "__main__":
    test_channel_groups_remainder_to_last()
    test_multi_delay_shift_values()
    test_output_shape_and_delay_zero()
    test_crop_warmup_frames()
    test_crop_warmup_raises()
    test_fusion_residual()
    test_fp16_cuda_if_available()
    print("All temporal bank tests passed.")
