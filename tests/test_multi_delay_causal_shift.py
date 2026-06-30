"""Tests for partial-channel multi_delay_causal_shift (TSM style)."""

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
_md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_md)

_split_shift_channels = _md._split_shift_channels
multi_delay_causal_shift = _md.multi_delay_causal_shift


def _make_seq_values(b, t, c, h=1, w=1):
    """All channels at frame t equal float(t). Returns [B*T, C, H, W]."""
    x = torch.zeros(b * t, c, h, w)
    for ti in range(t):
        x[ti * b : (ti + 1) * b] = float(ti)
    return x


def test_split_shift_channels():
    assert _split_shift_channels(4, 4) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert _split_shift_channels(8, 4) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert _split_shift_channels(10, 4) == [(0, 2), (2, 4), (4, 6), (6, 10)]


def test_multi_delay_example_t6_c8():
    b, t, c = 1, 6, 8
    x = _make_seq_values(b, t, c)
    y = multi_delay_causal_shift(x, n_segment=t, max_delay=4, fold_div=2)

    assert y.shape == x.shape
  # channel 0 delay 1
    assert y[:, 0].flatten().tolist() == [0, 0, 1, 2, 3, 4]
    assert y[:, 1].flatten().tolist() == [0, 0, 0, 1, 2, 3]
    assert y[:, 2].flatten().tolist() == [0, 0, 0, 0, 1, 2]
    assert y[:, 3].flatten().tolist() == [0, 0, 0, 0, 0, 1]
    for ch in range(4, 8):
        assert y[:, ch, 0, 0].tolist() == [0, 1, 2, 3, 4, 5]


def test_c32_fold8():
    b, t, c = 1, 5, 32
    x = _make_seq_values(b, t, c)
    y = multi_delay_causal_shift(x, n_segment=t, max_delay=4, fold_div=8)
    assert y.shape == (b * t, c, 1, 1)
    assert torch.allclose(y[:, 4:], x[:, 4:])
    assert not torch.allclose(y[:, :4], x[:, :4])


def test_c64_fold8_split():
    assert _split_shift_channels(8, 4) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    b, t, c = 1, 6, 64
    x = _make_seq_values(b, t, c)
    y = multi_delay_causal_shift(x, n_segment=t, max_delay=4, fold_div=8)
    assert y.shape == x.shape
    assert torch.allclose(y[:, 8:], x[:, 8:])


def test_causal_no_future_leak():
    """Output at t must not depend on input frames after t."""
    b, t, c = 1, 5, 16
    x = torch.randn(b * t, c, 1, 1)
    y1 = multi_delay_causal_shift(x, n_segment=t, max_delay=2, fold_div=4)
    x2 = x.clone()
    x2[3:] = 999.0
    y2 = multi_delay_causal_shift(x2, n_segment=t, max_delay=2, fold_div=4)
    assert torch.allclose(y1[:3], y2[:3])


def test_shift_channels_lt_max_delay_raises():
    try:
        _split_shift_channels(3, 4)
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    test_split_shift_channels()
    test_multi_delay_example_t6_c8()
    test_c32_fold8()
    test_c64_fold8_split()
    test_causal_no_future_leak()
    test_shift_channels_lt_max_delay_raises()
    print("All multi_delay_causal_shift tests passed.")
