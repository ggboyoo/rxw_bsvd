"""
Validation dataset for temporal warm-up: load full eval sequence only.

Warm context for chunk i>0 is taken from earlier frames inside the same sequence
(inference), not from extra prefix frames at load time.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

from basicsr.utils.registry import DATASET_REGISTRY

from Experimental_root.data.video_dali_dataset import ValFolderRawDataset


def _warm_k_from_opt(opt: Dict[str, Any]) -> int:
    return int(opt.get("temporal_warm_k", opt.get("temporal_warmup_frames", 0)))


@DATASET_REGISTRY.register()
class ValFolderRawDatasetTemporalWarm(ValFolderRawDataset):
    """
    Loads ``num_validation_frames`` eval frames (e.g. 85 for full clip).
    ``num_frames`` in the batch is the same eval length for metrics / logging.
    """

    def __init__(self, opt: Dict[str, Any]):
        opt = copy.deepcopy(opt)
        self.temporal_warm_k = _warm_k_from_opt(opt)
        self.num_eval_frames = int(opt["num_validation_frames"])
        super().__init__(opt)
        self.num_frames = [self.num_eval_frames for _ in self.num_frames]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.num_input_frames = self.num_eval_frames
        return_dict = super().__getitem__(index)
        return_dict["num_frames"] = self.num_eval_frames
        return_dict["temporal_warm_k"] = self.temporal_warm_k
        return return_dict
