"""BSVD c16 dynamic (partial shift_num) training.

Default: auto-resume from latest .state under experiments/bsvd_dynamic/.
"""

from Experimental_root.scripts import *
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

USE_AUTO_RESUME = True

argv = [
    "run.py",
    "-opt",
    "options/train/bsvd_darkvit_onestage.yml",
    "--launcher",
    "none",
]
if USE_AUTO_RESUME:
    argv.append("--auto_resume")

sys.argv = argv

if __name__ == "__main__":
    train(".")
