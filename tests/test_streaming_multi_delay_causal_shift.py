"""Streaming vs batch multi-delay causal shift consistency."""

from __future__ import annotations

import unittest

import torch

from Experimental_root.archs.temporal_shift_ops.multi_delay_causal_shift import (
    multi_delay_causal_shift,
)
from Experimental_root.archs.temporal_shift_ops.streaming_multi_delay_causal_shift import (
    StreamingMultiDelayCausalShift,
)


class TestStreamingMultiDelayShift(unittest.TestCase):
    def test_matches_batch_on_short_clip(self):
        t, c, h, w = 12, 64, 8, 8
        x = torch.randn(t, c, h, w)
        batch_out = multi_delay_causal_shift(
            x, n_segment=t, max_delay=4, fold_div=8
        )

        stream = StreamingMultiDelayCausalShift(max_delay=4, fold_div=8)
        outs = []
        for i in range(t):
            outs.append(stream.step(x[i : i + 1]))
        stream_out = torch.cat(outs, dim=0)
        torch.testing.assert_close(stream_out, batch_out, rtol=0, atol=0)

    def test_history_stores_shift_channels_only(self):
        t, c, h, w = 4, 64, 8, 8
        shift_ch = c // 8
        x = torch.randn(t, c, h, w)
        stream = StreamingMultiDelayCausalShift(max_delay=4, fold_div=8)
        stream.step(x[0:1])
        self.assertEqual(len(stream._history), 1)
        self.assertEqual(stream._history[0].shape, (1, shift_ch, h, w))

    def test_reset_clears_history(self):
        t, c, h, w = 6, 32, 4, 4
        x = torch.randn(t, c, h, w)
        stream = StreamingMultiDelayCausalShift(max_delay=2, fold_div=8)
        stream.step(x[0:1])
        stream.reset()
        out0 = stream.step(x[0:1])
        batch0 = multi_delay_causal_shift(x[0:1], n_segment=1, max_delay=2, fold_div=8)
        torch.testing.assert_close(out0, batch0)


if __name__ == "__main__":
    unittest.main()
