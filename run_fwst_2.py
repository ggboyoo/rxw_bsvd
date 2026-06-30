from Experimental_root.scripts import *
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

sys.argv = [
    "run.py",
    "-opt", "./options/train/fwts_c64_raw_spynet.yml",
    "--launcher", "none",
    "--auto_resume",
]

if __name__ == '__main__':
    runtime_path = '.'
    train(runtime_path)
