from Experimental_root.scripts import *
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

sys.argv = [
    "run.py",
    # "-opt", "./options/train/bsvd_c64_blind_raw.yml",
    "-opt", "./options/train/bsvd_c64_blind_raw_gg_rxw_onlyscu.yml",
    "--launcher", "none",
]

if __name__ == '__main__':
    runtime_path = '.'
    train(runtime_path)