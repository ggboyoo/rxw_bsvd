"""BSVD c16 redesign training. Default: auto-resume from latest .state under experiments/<name>/.

Validation (ValFolderRawDataset): valsetdir may contain mp4 and image-sequence subfolders;
mp4 clips are validated first, then image folders (see video_dali_dataset.ValFolderRawDataset).
"""

from Experimental_root.scripts import *
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# ---------- resume (pick one) ----------
# A) Auto: latest experiments/<yaml name>/training_states/*.state
USE_AUTO_RESUME = True
# B) Manual: set path in yaml path.resume_state, and USE_AUTO_RESUME = False
# RESUME_STATE = "experiments/bsvd_c64_onlypast_toFutureOnly_resume_night/training_states/50000.state"
# ---------------------------------------

argv = [
    "run.py",
    "-opt",
    "./options/train/bsvd_dynamic_onestage.yml",
    "--launcher",
    "none",
]
if USE_AUTO_RESUME:
    argv.append("--auto_resume")

sys.argv = argv

if __name__ == "__main__":
    train(".")