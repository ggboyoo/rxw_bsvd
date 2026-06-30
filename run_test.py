from Experimental_root.scripts import *
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


sys.argv = [
    "run.py",
    # "-opt", "./options/train/bsvd_c64_blind_raw.yml",
    "-opt", "./options/test/msvd_c64_raw.yml",
    "--launcher", "none",
]


if __name__ == '__main__':
    runtime_path = '.'
    test(runtime_path)



