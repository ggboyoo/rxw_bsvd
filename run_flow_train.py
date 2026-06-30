"""Train FWTSFlow only (L1 warp + flow TV)."""

from Experimental_root.scripts import *
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

sys.argv = [
    "run.py",
    "-opt",
    "./options/train/fwts_flow_only_c64_raw.yml",
    "--launcher",
    "none",
    "--auto_resume",
]

if __name__ == "__main__":
    train(".")
