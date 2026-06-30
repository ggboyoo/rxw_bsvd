#!/usr/bin/env python3
"""
Train BSVD with single multi-delay causal temporal shift (TSN_SingleShift).

- One temporal shift bank after shared inc features; no per-layer TSM.
- Loss warm-up: skip first warmup_frames (>= max(temporal_delays)).
- Original multi-TSM BSVD: use run_bsvd_onlypast_warm.py instead.

Usage:
  python run_bsvd_single_shift_warm.py
  CUDA_VISIBLE_DEVICES=0 python run_bsvd_single_shift_warm.py

  python Experimental_root/scripts/train.py \\
      -opt options/train/bsvd_c64_single_shift_warm.yml --launcher none
"""

import os
import sys

# Default GPU; override: CUDA_VISIBLE_DEVICES=0 python run_bsvd_single_shift_warm.py
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

# Auto-resume: latest experiments/<yaml name>/training_states/*.state
USE_AUTO_RESUME = True
# Manual: set path.resume_state in yaml and USE_AUTO_RESUME = False

OPT_PATH = "./options/train/bsvd_c64_single_shift_warm.yml"

argv = [
    "run_bsvd_single_shift_warm.py",
    "-opt",
    OPT_PATH,
    "--launcher",
    "none",
]
if USE_AUTO_RESUME:
    argv.append("--auto_resume")

sys.argv = argv

if __name__ == "__main__":
    import Experimental_root.archs  # noqa: F401 — TSN_SingleShift
    import Experimental_root.models  # noqa: F401 — DenoisingModelTemporalWarm
    from Experimental_root.scripts.train import train

    train(runtime_root=os.path.abspath(os.path.dirname(__file__)))
