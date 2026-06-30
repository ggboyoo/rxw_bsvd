#!/usr/bin/env python3
"""Train BSVD/TSN one-way temporal shift with K-frame warm-up (loss skips prefix frames)."""

import os
import sys

# Default GPU; override: CUDA_VISIBLE_DEVICES=0 python run_bsvd_onlypast_warm.py
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

# Auto-resume: latest experiments/<yaml name>/training_states/*.state
USE_AUTO_RESUME = True
# Manual: set path.resume_state in yaml and USE_AUTO_RESUME = False

argv = [
    "run_bsvd_onlypast_warm.py",
    "-opt",
    "./options/train/bsvd_c64_onlypast_warm.yml",
    "--launcher",
    "none",
]
if USE_AUTO_RESUME:
    argv.append("--auto_resume")

sys.argv = argv

if __name__ == "__main__":
    import Experimental_root.models  # noqa: F401 — register DenoisingModelTemporalWarm
    from Experimental_root.scripts.train import train

    train(runtime_root=os.path.abspath(os.path.dirname(__file__)))
