import importlib
import logging
from os import path as osp
from basicsr.utils import scandir

# automatically scan and import dataset modules for registry
# scan all the files under the data folder with '_dataset' in file names
data_folder = osp.dirname(osp.abspath(__file__))
dataset_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(data_folder) if v.endswith('_dataset.py')]
# import all the dataset modules
_dataset_modules = []
for file_name in dataset_filenames:
    try:
        _dataset_modules.append(importlib.import_module(f'Experimental_root.data.{file_name}'))
    except ModuleNotFoundError as exc:
        missing_name = getattr(exc, "name", "")
        if missing_name.startswith("nvidia.dali") or missing_name == "nvidia":
            logging.getLogger(__name__).warning(
                "Skip dataset module Experimental_root.data.%s because optional dependency %s is not installed.",
                file_name,
                missing_name,
            )
            continue
        raise
# flow_gt mmap loader (filename does not match *_dataset.py)
importlib.import_module('Experimental_root.data.flow_cached_dataset')
