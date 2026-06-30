"""Backfill raw_packed_fp16.npy for existing flow_gt caches (no teacher recompute)."""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

if __name__ == "__main__":
    repo = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, repo)
    from Experimental_root.scripts.backfill_flow_raw_cache import main

    sys.argv = [sys.argv[0], "-opt", "./options/train/fwts_flow_only_c64_raw.yml", *sys.argv[1:]]
    main()
