"""
Temporal warm-up inference for long sequences.

past_only (K past, core output):
  - Chunk 0: no history -> forward first ``core`` frames (pad to num_segments if needed).
  - Chunk i>0: input seq[out_start-K : out_start+core_len], keep outputs [K : K+core_len].

symmetric (head+tail warm for bidirectional TSM, K=head+tail):
  - Each chunk: input seq[max(0,out_start-head) : min(T,out_start+core+tail)], pad to num_segments.
  - Keep outputs aligned to seq[out_start : out_start+core_len] (includes boundary frames).

``seq`` is the full eval sequence (e.g. 85 frames); warm context comes from inside ``seq``.
"""

from __future__ import annotations

import torch

from Experimental_root.models import global_queue_buffer
from Experimental_root.models.validation_seq_infer import temp_denoise


def _pad_frames_to_length(frames: torch.Tensor, target_len: int) -> torch.Tensor:
    """Replicate last frame so temporal length == target_len (for fixed num_segments)."""
    n = frames.shape[0]
    if n == target_len:
        return frames
    if n > target_len:
        return frames[:target_len]
    pad = frames[-1:].expand(target_len - n, -1, -1, -1)
    return torch.cat([frames, pad], dim=0)


def _denoise_seq_past_only(
    seq: torch.Tensor,
    noise_map,
    temp_psz: int,
    model_temporal,
    k: int,
    core: int,
    num_seg: int,
    device,
    future_buffer_len: int,
    args=None,
    coeff_a=None,
    coeff_b=None,
) -> torch.Tensor:
    numframes, c, h, w = seq.shape
    denframes = torch.empty((numframes, c, h, w), device=seq.device, dtype=seq.dtype)

    global_queue_buffer._init(future_buffer_len)

    out_start = 0
    chunk_idx = 0
    while out_start < numframes:
        core_len = min(core, numframes - out_start)

        if out_start == 0:
            inframes = seq[0:core_len]
            inframes = _pad_frames_to_length(inframes, num_seg)
            global_queue_buffer.set_batch_index(chunk_idx)
            chunk_out = temp_denoise(
                model_temporal,
                inframes.to(device),
                noise_map,
                seq.device,
                args=args,
                coeff_a=coeff_a,
                coeff_b=coeff_b,
            )
            denframes[out_start : out_start + core_len] = chunk_out[:core_len]
        else:
            warm_start = out_start - k
            in_end = out_start + core_len
            inframes = seq[warm_start:in_end]
            inframes = _pad_frames_to_length(inframes, num_seg)
            global_queue_buffer.set_batch_index(chunk_idx)
            chunk_out = temp_denoise(
                model_temporal,
                inframes.to(device),
                noise_map,
                seq.device,
                args=args,
                coeff_a=coeff_a,
                coeff_b=coeff_b,
            )
            denframes[out_start : out_start + core_len] = chunk_out[k : k + core_len]

        out_start += core_len
        chunk_idx += 1

    global_queue_buffer.set_future_buffer_length(0)
    global_queue_buffer._clean()
    return denframes


def _denoise_seq_symmetric(
    seq: torch.Tensor,
    noise_map,
    model_temporal,
    head: int,
    tail: int,
    core: int,
    num_seg: int,
    device,
    future_buffer_len: int,
    args=None,
    coeff_a=None,
    coeff_b=None,
) -> torch.Tensor:
    numframes, c, h, w = seq.shape
    denframes = torch.empty((numframes, c, h, w), device=seq.device, dtype=seq.dtype)

    global_queue_buffer._init(future_buffer_len)

    out_start = 0
    chunk_idx = 0
    while out_start < numframes:
        core_len = min(core, numframes - out_start)
        in_start = max(0, out_start - head)
        in_end = min(numframes, out_start + core_len + tail)
        inframes = seq[in_start:in_end]
        inframes = _pad_frames_to_length(inframes, num_seg)
        global_queue_buffer.set_batch_index(chunk_idx)
        chunk_out = temp_denoise(
            model_temporal,
            inframes.to(device),
            noise_map,
            seq.device,
            args=args,
            coeff_a=coeff_a,
            coeff_b=coeff_b,
        )
        out_off = out_start - in_start
        denframes[out_start : out_start + core_len] = chunk_out[out_off : out_off + core_len]
        out_start += core_len
        chunk_idx += 1

    global_queue_buffer.set_future_buffer_length(0)
    global_queue_buffer._clean()
    return denframes


def denoise_seq_temporal_warm(
    seq: torch.Tensor,
    noise_map,
    temp_psz: int,
    model_temporal,
    temporal_warm_k: int = 0,
    core_frames: int = 0,
    temporal_warm_mode: str = "past_only",
    warm_head: int = 0,
    warm_tail: int = 0,
    future_buffer_len: int = 0,
    args=None,
    coeff_a=None,
    coeff_b=None,
) -> torch.Tensor:
    """
    Args:
        seq: [T, C, H, W] full eval sequence (e.g. T=85).
        temporal_warm_k: total warm padding K (past-only: all prefix; symmetric: head+tail).
        core_frames: supervised / output frames per chunk step.
        temporal_warm_mode: ``past_only`` | ``symmetric``.
        warm_head / warm_tail: loss crop borders (symmetric); default K//2 each.

    Returns:
        [T, C, H, W]
    """
    k = int(temporal_warm_k)
    if k < 0:
        raise ValueError(f"temporal_warm_k must be >= 0, got {k}")

    device = next(model_temporal.parameters()).device
    numframes, c, h, w = seq.shape
    if k == 0:
        from Experimental_root.models.validation_seq_infer import denoise_seq

        return denoise_seq(
            seq,
            noise_map,
            temp_psz,
            model_temporal,
            future_buffer_len=future_buffer_len,
            args=args,
            coeff_a=coeff_a,
            coeff_b=coeff_b,
        )

    num_seg = int(getattr(model_temporal, "num_segments", temp_psz))
    if temp_psz <= 0:
        temp_psz = num_seg
    core = int(core_frames) if core_frames > 0 else max(temp_psz - k, 1)
    if temp_psz > 0 and temp_psz != k + core and core_frames <= 0:
        core = max(temp_psz - k, 1)

    if num_seg < k + 1:
        raise ValueError(
            f"network num_segments ({num_seg}) must be >= temporal_warm_k + 1 ({k + 1})"
        )

    mode = str(temporal_warm_mode)
    if mode == "symmetric":
        head = int(warm_head) if warm_head else k // 2
        tail = int(warm_tail) if warm_tail else k - head
        out = _denoise_seq_symmetric(
            seq,
            noise_map,
            model_temporal,
            head,
            tail,
            core,
            num_seg,
            device,
            future_buffer_len,
            args=args,
            coeff_a=coeff_a,
            coeff_b=coeff_b,
        )
    else:
        out = _denoise_seq_past_only(
            seq,
            noise_map,
            temp_psz,
            model_temporal,
            k,
            core,
            num_seg,
            device,
            future_buffer_len,
            args=args,
            coeff_a=coeff_a,
            coeff_b=coeff_b,
        )

    torch.cuda.empty_cache()
    return out
