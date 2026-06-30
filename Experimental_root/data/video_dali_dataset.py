'''Implements a sequence dataloader using NVIDIA's DALI library.

The dataloader is based on the VideoReader DALI's module, which is a 'GPU' operator that loads
and decodes H264 video codec with FFmpeg.

Based on
https://github.com/NVIDIA/DALI/blob/master/docs/examples/video/superres_pytorch/dataloading/dataloaders.py
'''
import os
from nvidia.dali.pipeline import Pipeline
from nvidia.dali.plugin import pytorch
import nvidia.dali.ops as ops
import nvidia.dali.types as types

import glob

import cv2
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from Experimental_root.data.utils_common import open_sequence, get_imagenames
from Experimental_root.data.utils_common import normalize_augment
from Experimental_root.data.isp import InvISP, simulate_noise_map
from basicsr.utils.registry import DATASET_REGISTRY
import os


def _collect_mp4_files_two_levels(root_dir: str):
    """Collect .mp4 files under root_dir with max depth=2.

    Includes:
      - root_dir/*.mp4
      - root_dir/*/*.mp4
      - root_dir/*/*/*.mp4
    Returns a sorted list of file paths.
    """
    patterns = [
        os.path.join(root_dir, "*.mp4"),
        os.path.join(root_dir, "*", "*.mp4"),
        os.path.join(root_dir, "*", "*", "*.mp4"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = [p for p in files if os.path.isfile(p)]
    files = sorted(set(files))
    return files


def _count_mp4_frames(mp4_path: str, max_frames: int) -> int:
    """Actual readable frame count (capped by ``max_frames``)."""
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        return 0
    n = 0
    while n < max_frames:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def _read_mp4_rgb_sequence(mp4_path: str, max_frames: int) -> np.ndarray:
    """Read up to ``max_frames`` RGB frames from mp4 -> [F, 3, H, W] float32 in [0, 1]."""
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open mp4: {mp4_path}")
    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frames.append(rgb.transpose(2, 0, 1))
    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from mp4: {mp4_path}")
    return np.stack(frames, axis=0)


def pack_raw_to_4ch(raw_data):
    """Pack Bayer RAW [B,1,H,W] to [B,4,H/2,W/2] in RGGB order."""
    return torch.cat([
        raw_data[..., 0::2, 0::2],  # R
        raw_data[..., 0::2, 1::2],  # Gr
        raw_data[..., 1::2, 0::2],  # Gb
        raw_data[..., 1::2, 1::2]   # B
    ], dim=1)


def variance_to_std_map(var_map, eps=1e-12):
    """Convert variance map to standard-deviation map safely."""
    return torch.sqrt(torch.clamp(var_map, min=eps))

class VideoReaderPipeline(Pipeline):
    ''' Pipeline for reading H264 videos based on NVIDIA DALI.
    Returns a batch of sequences of `sequence_length` frames of shape [N, F, C, H, W]
    (N being the batch size and F the number of frames). Frames are RGB uint8.
    Args:
        batch_size: (int)
                Size of the batches
        sequence_length: (int)
                Frames to load per sequence.
        num_threads: (int)
                Number of threads.
        device_id: (int)
                GPU device ID where to load the sequences.
        files: (str or list of str)
                File names of the video files to load.
        crop_size: (int)
                Size of the crops. The crops are in the same location in all frames in the sequence
        random_shuffle: (bool, optional, default=True)
                Whether to randomly shuffle data.
        step: (int, optional, default=-1)
                Frame interval between each sequence (if `step` < 0, `step` is set to `sequence_length`).
    '''
    def __init__(self, batch_size, sequence_length, num_threads, device_id, files, \
                 crop_size, random_shuffle=True, step=-1, prefetch_size = 16):
        super(VideoReaderPipeline, self).__init__(batch_size, num_threads, device_id, seed=12,
                                                  prefetch_queue_depth =prefetch_size,
                                                  py_num_workers=32)
        #Define VideoReader
        self.reader = ops.VideoReader(device="gpu", \
                                        filenames=files, \
                                        sequence_length=sequence_length, \
                                        normalized=False, \
                                        random_shuffle=random_shuffle, \
                                        image_type=types.RGB, \
                                        dtype=types.UINT8, \
                                        step=step, \
                                        initial_fill=prefetch_size)

        # Define crop and permute operations to apply to every sequence
        self.crop = ops.CropMirrorNormalize(device="gpu",
                                      crop=crop_size,
                                      output_layout='FCHW')
        self.uniform = ops.random.Uniform(range=(0.0, 1.0))  # used for random crop
# 		self.transpose = ops.Transpose(device="gpu", perm=[3, 0, 1, 2])

    def define_graph(self):
        '''Definition of the graph--events that will take place at every sampling of the dataloader.
        The random crop and permute operations will be applied to the sampled sequence.
        '''
        input = self.reader(name="Reader")
        cropped = self.crop(input, crop_pos_x=self.uniform(), crop_pos_y=self.uniform())
        return cropped

@DATASET_REGISTRY.register()
class train_dali_loader():
    '''Sequence dataloader.
    Args:
        batch_size: (int)
            Size of the batches
        file_root: (str)
            Path to directory with video sequences
        sequence_length: (int)
            Frames to load per sequence
        crop_size: (int)
            Size of the crops. The crops are in the same location in all frames in the sequence
        epoch_size: (int, optional, default=-1)
            Size of the epoch. If epoch_size <= 0, epoch_size will default to the size of VideoReaderPipeline
        random_shuffle (bool, optional, default=True)
            Whether to randomly shuffle data.
        temp_stride: (int, optional, default=-1)
            Frame interval between each sequence
            (if `temp_stride` < 0, `temp_stride` is set to `sequence_length`).
    '''
    # def __init__(self, batch_size, file_root, sequence_length, \
    #              crop_size, epoch_size=-1, random_shuffle=True, temp_stride=-1):
    def __init__(self, opt):
        # Builds list of sequence filenames
        # batch_size
        # file_root
        # sequence_length,
        # crop_size
        # epoch_size=-1
        # random_shuffle=True
        # temp_stride=
        self.opt = opt
        batch_size=     opt['batch_size_per_gpu']
        file_root=      opt['trainset_dir']
        sequence_length=opt['temp_patch_size']
        crop_size=      opt['patch_size']
        epoch_size=     opt['max_number_patches']
        # blind =         opt['blind']
        random_shuffle= opt.get('use_shuffle', True)
        prefetch_size= opt.get('prefetch_size', 16)
        if 'noise_shape' not in self.opt:
            self.opt['noise_shape'] = 'NF'
        if self.opt['noise_shape'] == 'N':
            pass
        temp_stride=-1

        # Collect mp4s up to two subdirectory levels, so users can organize videos by folders.
        container_files = _collect_mp4_files_two_levels(file_root)
        if len(container_files) == 0:
            raise FileNotFoundError(
                f"No .mp4 files found under {file_root} (searched depth<=2). "
                f"Expected patterns: *.mp4, */*.mp4, */*/*.mp4"
            )
        # Define and build pipeline
        self.pipeline = VideoReaderPipeline(batch_size=batch_size, \
                                            sequence_length=sequence_length, \
                                            num_threads=32, \
                                            device_id=0, \
                                            files=container_files, \
                                            crop_size=crop_size, \
                                            random_shuffle=random_shuffle,\
                                            step=temp_stride,
                                            prefetch_size=prefetch_size)
        self.pipeline.build()

        # Define size of epoch
        if epoch_size <= 0:
            self.epoch_size = self.pipeline.epoch_size("Reader")
        else:
            self.epoch_size = epoch_size
        self.dali_iterator = pytorch.DALIGenericIterator(pipelines=self.pipeline, \
                                                        output_map=["data"], \
                                                        size=self.epoch_size, \
                                                        auto_reset=True)

    def __len__(self):
        return self.epoch_size

    def __iter__(self):
        return self
        # return self.dali_iterator.__iter__() # [0]['data']
        # put training time data augmentation and preprocessing here
        # gt = self.dali_iterator.__iter__()[0]['data']
        # return gt
    def __next__(self):
        # TODO: validate it can run over whole dataset
        next_item =  self.dali_iterator.__next__() # [0]['data']
        data = next_item[0]['data'] # 
        img_train, gt_train = normalize_augment(data)
        N, F, C, H, W = img_train.size()
        # F = int(FC / 3)
        # img_train = img_train.view(-1, 3, H, W)
        # gt_train = gt_train.view(-1, 3, H, W)
        # FIXME different from fastdvd the noise can be assumed to be identical
        # https://github.com/m-tassano/fastdvdnet/blob/master/train_fastdvdnet.py
        if self.opt['noise_shape'] == 'NF':
            stdn = torch.empty((N, F, 1, 1, 1)).cuda().uniform_(self.opt['noise_ival'][0]/255.0, to=self.opt['noise_ival'][1]/255.0)
        elif self.opt['noise_shape'] == 'N':
            stdn = torch.empty((N, 1, 1, 1, 1)).cuda().uniform_(self.opt['noise_ival'][0]/255.0, to=self.opt['noise_ival'][1]/255.0)
        # stdn = torch.empty((N, 1, 1, 1, 1)).cuda().uniform_(self.opt['noise_ival'][0]/255.0, to=self.opt['noise_ival'][1]/255.0)
        # draw noise samples from std dev tensor
        noise = torch.zeros_like(img_train)
        noise = torch.normal(mean=noise, std=stdn.expand_as(noise))

        # define noisy input
        imgn_train = img_train + noise
        noise_map = stdn.expand((N, F, 1, H, W))

        gt_train = gt_train.cuda(non_blocking=True)
        imgn_train = imgn_train.cuda(non_blocking=True)
        noise = noise.cuda(non_blocking=True)
        noise_map = stdn.expand((N, F, 1, H, W)).cuda(non_blocking=True) # one channel per image

        # Evaluate model and optimize it
        # imgn_train = torch.cat((imgn_train, noise_map), dim=1) #(N*F, 4, H, W)
        return_dict = {}
        return_dict['gt'] = gt_train
        return_dict['lq'] = imgn_train
        return_dict['noise_map'] = noise_map

        if self.opt.get('blind', False):
            return_dict.pop('noise_map')
        return return_dict

@DATASET_REGISTRY.register()
class train_dali_raw_loader():
    """RAW sequence dataloader with InvISP + sensor noise + 4-channel packing."""
    def __init__(self, opt):
        self.opt = opt
        batch_size = opt['batch_size_per_gpu']
        file_root = opt['trainset_dir']
        sequence_length = opt['temp_patch_size']
        crop_size = opt['patch_size']
        epoch_size = opt['max_number_patches']
        random_shuffle = opt.get('use_shuffle', True)
        prefetch_size = opt.get('prefetch_size', 16)
        temp_stride = -1

        # Collect mp4s up to two subdirectory levels, so users can organize videos by folders.
        container_files = _collect_mp4_files_two_levels(file_root)
        if len(container_files) == 0:
            raise FileNotFoundError(
                f"No .mp4 files found under {file_root} (searched depth<=2). "
                f"Expected patterns: *.mp4, */*.mp4, */*/*.mp4"
            )
        self.pipeline = VideoReaderPipeline(batch_size=batch_size, \
                                            sequence_length=sequence_length, \
                                            num_threads=32, \
                                            device_id=0, \
                                            files=container_files, \
                                            crop_size=crop_size, \
                                            random_shuffle=random_shuffle, \
                                            step=temp_stride, \
                                            prefetch_size=prefetch_size)
        self.pipeline.build()

        if epoch_size <= 0:
            self.epoch_size = self.pipeline.epoch_size("Reader")
        else:
            self.epoch_size = epoch_size

        self.dali_iterator = pytorch.DALIGenericIterator(pipelines=self.pipeline, \
                                                          output_map=["data"], \
                                                          size=self.epoch_size, \
                                                          auto_reset=True)

        self.inv_isp_random_wb = opt.get('inv_isp_random_wb', True)
        self.inv_isp_r_gain_range = tuple(opt.get('inv_isp_r_gain_range', [1.5, 2.5]))
        self.inv_isp_b_gain_range = tuple(opt.get('inv_isp_b_gain_range', [1.5, 3.0]))
        self.inv_isp = InvISP(
            r_gain=opt.get('inv_isp_r_gain', 2.0),
            b_gain=opt.get('inv_isp_b_gain', 1.5),
            gamma=opt.get('inv_isp_gamma', 2.2)
        ).cuda()
        self.enable_random_darken = opt.get('enable_random_darken', False)
        self.darken_range = tuple(opt.get('darken_range', [0.5, 1.0]))
        # Flow pretrain: InvISP pseudo-RAW only, skip sensor noise (lq == gt).
        self.flow_clean_raw_only = bool(opt.get('flow_clean_raw_only', False))

    def __len__(self):
        return self.epoch_size

    def __iter__(self):
        return self

    def __next__(self):
        next_item = self.dali_iterator.__next__()
        data = next_item[0]['data']
        img_train, _ = normalize_augment(data)  # [N, F, 3, H, W], in [0,1]
        N, F, C, H, W = img_train.size()

        rgb = img_train.view(N * F, C, H, W).cuda(non_blocking=True)
        if self.inv_isp_random_wb:
            self.inv_isp.r_gain = torch.empty(1, device=rgb.device).uniform_(
                float(self.inv_isp_r_gain_range[0]), float(self.inv_isp_r_gain_range[1])
            ).item()
            self.inv_isp.b_gain = torch.empty(1, device=rgb.device).uniform_(
                float(self.inv_isp_b_gain_range[0]), float(self.inv_isp_b_gain_range[1])
            ).item()
        with torch.no_grad():
            raw_clean = self.inv_isp(rgb)  # [N*F,1,H,W]

        # Optional RAW-domain darkening augmentation for low-light robustness.
        # Applied after inverse ISP and before noise simulation.
        if self.enable_random_darken:
            dark_min, dark_max = float(self.darken_range[0]), float(self.darken_range[1])
            dark_factor = torch.empty(1, device=raw_clean.device).uniform_(dark_min, dark_max).item()
            raw_clean = torch.clamp(raw_clean * dark_factor, 0.0, 1.0)

        gt_raw = pack_raw_to_4ch(raw_clean).view(N, F, 4, H // 2, W // 2)

        if self.flow_clean_raw_only:
            lq_raw = gt_raw
            return_dict = {
                'gt': gt_raw,
                'lq': lq_raw,
                'inv_isp_r_gain': torch.tensor(
                    float(self.inv_isp.r_gain), device=raw_clean.device, dtype=raw_clean.dtype
                ),
                'inv_isp_b_gain': torch.tensor(
                    float(self.inv_isp.b_gain), device=raw_clean.device, dtype=raw_clean.dtype
                ),
            }
        else:
            if 'noise_ival' in self.opt:
                gain = torch.empty(1, device=raw_clean.device).uniform_(
                    float(self.opt['noise_ival'][0]),
                    float(self.opt['noise_ival'][1])
                ).item()
            else:
                gain = float(self.opt.get('raw_gain', 64.0))

            raw_noisy, raw_noise_var, k, gaussian_var = simulate_noise_map(raw_clean, gain)
            raw_noise_map = variance_to_std_map(raw_noise_var)
            lq_raw = pack_raw_to_4ch(raw_noisy).view(N, F, 4, H // 2, W // 2)
            noise_map = pack_raw_to_4ch(raw_noise_map).view(N, F, 4, H // 2, W // 2)
            return_dict = {
                'gt': gt_raw,
                'lq': lq_raw,
                'noise_map': noise_map,
                'g_value': torch.tensor(gain, device=raw_clean.device, dtype=raw_clean.dtype),
                'inv_isp_r_gain': torch.tensor(
                    float(self.inv_isp.r_gain), device=raw_clean.device, dtype=raw_clean.dtype
                ),
                'inv_isp_b_gain': torch.tensor(
                    float(self.inv_isp.b_gain), device=raw_clean.device, dtype=raw_clean.dtype
                ),
                'coeff_a': k,
                'coeff_b': gaussian_var,
            }
        if self.opt.get('blind', False):
            return_dict.pop('noise_map')
        return return_dict


# NUMFRXSEQ_VAL = 85	# number of frames of each sequence to include in validation dataset
# VALSEQPATT = '*' # pattern for name of validation sequence

@DATASET_REGISTRY.register()
class ValFolderDataset(Dataset):
    """Validation dataset. Loads all the images in the video folder on memory.
       output range [0,1]
       
    """
    def __init__(self, opt):
        super(ValFolderDataset, self).__init__()
        self.opt = opt
        self.valsetdir=opt['valsetdir']
        self.gray_mode=opt.get('gray_mode', False)
        self.num_input_frames=opt['num_validation_frames']
        self.valnoisestd = opt['valnoisestd']
        self.scene_name = opt.get('scene_name', None)
        # Look for subdirs with individual sequences
        self.seqs_dirs = sorted([pth for pth in glob.glob(os.path.join(self.valsetdir, '*'))
                                 if os.path.isdir(pth)])
        self.base_folder = sorted([os.path.basename(pth) for pth in glob.glob(os.path.join(self.valsetdir, '*'))
                                 if os.path.isdir(pth)])
        if self.scene_name is not None:
            self.seqs_dirs = [d for d in self.seqs_dirs if self.scene_name in d]
            self.base_folder = [d for d in self.base_folder if self.scene_name in d]
        self.num_frames  = [ min(len(get_imagenames(seqs_dir)), self.num_input_frames) for seqs_dir in self.seqs_dirs]
    def __getitem__(self, index):
        # return shape is in [0, 1]
        seq, _, _ = open_sequence(self.seqs_dirs[index], self.gray_mode, expand_if_needed=False, \
                    max_num_fr=self.num_input_frames)
        gt = torch.from_numpy(seq)[None, ...]
        N, F, C, H, W = gt.size()
        
        
        # TODO gaussian noise generator can be merged with DAVIS daliloader
        noise = torch.FloatTensor(gt.size()).normal_(mean=0, std=self.opt['valnoisestd']/255.0)
        seqn_val = gt + noise
        seqn_val = seqn_val.cuda()
        sigma_noise = torch.cuda.FloatTensor([self.opt['valnoisestd']/255.0])
        noise_map = sigma_noise.expand((N, F, 1, H, W)).cuda()

        return_dict =  {
            'gt': gt, # shape 1, N, C, H, W
            'lq': seqn_val, # shape 1, N, C, H, W
            'noise_map': noise_map, # shape 1, N, 1, H, W
            'folder': self.base_folder[index],
            "index": index
        }
        if self.opt.get('blind', False):
            return_dict.pop('noise_map')
        return return_dict

    def __len__(self):
        return len(self.seqs_dirs)

@DATASET_REGISTRY.register()
class ValFolderRawDataset(Dataset):
    """Validation dataset in RAW domain with 4-channel packed Bayer format."""
    def __init__(self, opt):
        super(ValFolderRawDataset, self).__init__()
        self.opt = opt
        self.valsetdir = opt['valsetdir']
        self.gray_mode = opt.get('gray_mode', False)
        self.num_input_frames = opt['num_validation_frames']
        self.scene_name = opt.get('scene_name', None)

        seqs_dirs = sorted([pth for pth in glob.glob(os.path.join(self.valsetdir, '*'))
                            if os.path.isdir(pth)])
        base_folders = [os.path.basename(pth) for pth in seqs_dirs]
        # Compatibility: allow a "flat" folder that directly contains frames.
        if len(seqs_dirs) == 0:
            try:
                nframes_flat = len(get_imagenames(self.valsetdir))
            except Exception:
                nframes_flat = 0
            if nframes_flat > 0:
                seqs_dirs = [self.valsetdir]
                base_folders = [os.path.basename(os.path.normpath(self.valsetdir))]
        if self.scene_name is not None:
            filtered = [(d, b) for d, b in zip(seqs_dirs, base_folders) if self.scene_name in d]
            if filtered:
                seqs_dirs, base_folders = map(list, zip(*filtered))
            else:
                seqs_dirs, base_folders = [], []

        # Unified validation items: mp4 first, then image sequence folders.
        self.items = []
        mp4s = _collect_mp4_files_two_levels(self.valsetdir)
        if self.scene_name is not None:
            mp4s = [p for p in mp4s if self.scene_name in p]
        for mp4_path in mp4s:
            self.items.append({
                'type': 'mp4',
                'path': mp4_path,
                'name': os.path.splitext(os.path.relpath(mp4_path, self.valsetdir))[0].replace(os.sep, "_"),
                'num_frames': min(_count_mp4_frames(mp4_path, self.num_input_frames), self.num_input_frames),
            })

        for seq_dir, base in zip(seqs_dirs, base_folders):
            nframes = len(get_imagenames(seq_dir))
            if nframes <= 0:
                continue
            self.items.append({
                'type': 'folder',
                'path': seq_dir,
                'name': base,
                'num_frames': min(nframes, self.num_input_frames),
            })

        if len(self.items) == 0:
            raise FileNotFoundError(
                f"No validation data under {self.valsetdir}. "
                f"Expected image folders (png/jpg/...) or mp4 (depth<=2)."
            )

        self.base_folder = [item['name'] for item in self.items]
        self.num_frames = [item['num_frames'] for item in self.items]
        self.seqs_dirs = [item['path'] for item in self.items if item['type'] == 'folder']
        self.mp4_files = [item['path'] for item in self.items if item['type'] == 'mp4']
        self.num_mp4 = len(self.mp4_files)
        self.use_mp4 = self.num_mp4 > 0 and self.num_mp4 == len(self.items)

        n_mp4 = self.num_mp4
        n_folder = len(self.items) - n_mp4
        if n_mp4 > 0 and n_folder > 0:
            print(
                f"ValFolderRawDataset: {n_mp4} mp4 + {n_folder} image folders under {self.valsetdir} "
                f"(mp4 first, then folders; frames per clip: {self.num_frames})"
            )
        elif n_mp4 > 0:
            print(
                f"ValFolderRawDataset: {n_mp4} mp4 under {self.valsetdir} "
                f"(frames per clip: {self.num_frames})"
            )
        else:
            print(
                f"ValFolderRawDataset: {n_folder} image folders under {self.valsetdir} "
                f"(frames per clip: {self.num_frames})"
            )

        self.inv_isp_random_wb = opt.get('inv_isp_random_wb', True)
        self.inv_isp_r_gain_range = tuple(opt.get('inv_isp_r_gain_range', [1.5, 2.5]))
        self.inv_isp_b_gain_range = tuple(opt.get('inv_isp_b_gain_range', [1.5, 3.0]))
        self.inv_isp = InvISP(
            r_gain=opt.get('inv_isp_r_gain', 2.0),
            b_gain=opt.get('inv_isp_b_gain', 2.0),
            gamma=opt.get('inv_isp_gamma', 2.2)
        ).cuda()
        self.flow_clean_raw_only = bool(opt.get('flow_clean_raw_only', False))

    def __getitem__(self, index):
        item = self.items[index]
        if item['type'] == 'mp4':
            seq = _read_mp4_rgb_sequence(
                item['path'],
                min(self.num_input_frames, self.num_frames[index]),
            )
        else:
            seq, _, _ = open_sequence(
                item['path'],
                self.gray_mode,
                expand_if_needed=False,
                max_num_fr=self.num_input_frames,
            )
        rgb = torch.from_numpy(seq)  # [F, 3, H, W], range [0, 1]
        F, C, H, W = rgb.size()
        rgb = rgb.cuda(non_blocking=True)
        if self.inv_isp_random_wb:
            self.inv_isp.r_gain = torch.empty(1, device=rgb.device).uniform_(
                float(self.inv_isp_r_gain_range[0]), float(self.inv_isp_r_gain_range[1])
            ).item()
            self.inv_isp.b_gain = torch.empty(1, device=rgb.device).uniform_(
                float(self.inv_isp_b_gain_range[0]), float(self.inv_isp_b_gain_range[1])
            ).item()

        with torch.no_grad():
            raw_clean = self.inv_isp(rgb)  # [F,1,H,W]

        gt_raw = pack_raw_to_4ch(raw_clean).unsqueeze(0)  # [1,F,4,H/2,W/2]

        n_frames = int(gt_raw.size(1))
        if item['type'] == 'mp4':
            self.num_frames[index] = n_frames

        if self.flow_clean_raw_only:
            return_dict = {
                'gt': gt_raw,
                'lq': gt_raw,
                'folder': self.base_folder[index],
                'index': index,
                'num_frames': n_frames,
            }
        else:
            val_gain = float(self.opt.get('valrawgain', self.opt.get('raw_gain', 64.0)))
            raw_noisy, raw_noise_var, k, gaussian_var = simulate_noise_map(raw_clean, val_gain)
            raw_noise_map = variance_to_std_map(raw_noise_var)
            lq_raw = pack_raw_to_4ch(raw_noisy).unsqueeze(0)
            noise_map = pack_raw_to_4ch(raw_noise_map).unsqueeze(0)
            return_dict = {
                'gt': gt_raw,
                'lq': lq_raw,
                'noise_map': noise_map,
                'g_value': torch.tensor(val_gain, device=raw_clean.device, dtype=raw_clean.dtype),
                'coeff_a': k,
                'coeff_b': gaussian_var,
                'folder': self.base_folder[index],
                'index': index,
                'num_frames': n_frames,
            }
        if self.opt.get('blind', False):
            return_dict.pop('noise_map')
        return return_dict

    def __len__(self):
        return len(self.items)
