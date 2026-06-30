"""Precompute SEA-RAFT flow GT cache before flow-only training."""

import os
import sys

# ---------- edit here ----------
CUDA_DEVICE = "1"
PAIR_BATCH_SIZE = 1  # SEA-RAFT frame-pairs per GPU forward (larger -> faster, more VRAM)
OPT_PATH = "./options/train/fwts_flow_only_c64_raw.yml"
# -------------------------------

os.environ.setdefault("CUDA_VISIBLE_DEVICES", CUDA_DEVICE)

if __name__ == "__main__":
    repo = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, repo)
    from Experimental_root.scripts.precompute_teacher_flow_gt import main

    extra = list(sys.argv[1:])
    if not any(a.startswith("--pair_batch_size") for a in extra):
        extra = ["--pair_batch_size", str(PAIR_BATCH_SIZE), *extra]

    sys.argv = [sys.argv[0], "-opt", OPT_PATH, *extra]
    main()
