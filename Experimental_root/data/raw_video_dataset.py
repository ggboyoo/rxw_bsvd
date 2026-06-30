import os
import glob
import re
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset

from basicsr.utils.registry import DATASET_REGISTRY

from Experimental_root.data.isp import ISP, InvISP, simulate_noise_map
from Experimental_root.data.utils_common import normalize_augment


def _sorted_by_number(file_paths):
    def key_fn(p):
        name = os.path.basename(p)
        digits = re.findall(r"\d+", name)
        if not digits:
            return (1, name)
        return (0, int("".join(digits)))

    return sorted(file_paths, key=key_fn)


def _read_mosaic_raw(path: str, height: int, width: int, dtype: np.dtype) -> np.ndarray:
    """
    Read a Bayer mosaic RAW file as a flat binary dump.
    Assumptions (please ensure they match your data):
      - file contains exactly height*width values
      - stored as little-endian for uint16 (numpy will treat dtype accordingly)
    Returns:
      raw: float32 numpy array in shape [H, W]
    """
    arr = np.fromfile(path, dtype=dtype)
    expected = height * width
    if arr.size != expected:
        raise ValueError(
            f"Unexpected RAW size for {path}: got {arr.size}, expected {expected} "
            f"(height={height}, width={width})."
        )
    arr = arr.reshape(height, width)
    return arr.astype(np.float32)


def _normalize_raw(raw: np.ndarray, black_level: float, white_level: float) -> np.ndarray:
    """
    Normalize RAW mosaic to [0,1].

    Typical sensor model:
      raw_normalized = (raw - black_level) / (white_level - black_level)
    """
    denom = float(white_level - black_level)
    if denom <= 0:
        raise ValueError(f"Invalid black/white levels: white_level={white_level}, black_level={black_level}")
    raw = (raw.astype(np.float32) - float(black_level)) / denom
    return np.clip(raw, 0.0, 1.0)


def pack_rggb_to_4ch(raw_mosaic: torch.Tensor) -> torch.Tensor:
    """
    Pack RGGB Bayer mosaic to 4-channel representation.

    Args:
      raw_mosaic: torch.Tensor, shape [F, 1, H, W] or [1, H, W]
    Returns:
      packed: torch.Tensor, shape [F, 4, H/2, W/2] (channel order: R, Gr, Gb, B)
    """
    if raw_mosaic.dim() == 3:
        # [1,H,W] -> [1,1,H,W]
        raw_mosaic = raw_mosaic.unsqueeze(0)
    if raw_mosaic.dim() != 4:
        raise ValueError(f"Expected raw mosaic dim 3/4, got {raw_mosaic.dim()}.")
    F, C, H, W = raw_mosaic.shape
    assert C == 1, "Packed expects single-channel Bayer mosaic."
    if H % 2 != 0 or W % 2 != 0:
        raise ValueError(f"H/W must be even for Bayer packing. Got H={H}, W={W}.")

    # Channel order must match Experimental_root.data.video_dali_dataset.pack_raw_to_4ch
    R = raw_mosaic[:, 0, 0::2, 0::2]
    Gr = raw_mosaic[:, 0, 0::2, 1::2]
    Gb = raw_mosaic[:, 0, 1::2, 0::2]
    B = raw_mosaic[:, 0, 1::2, 1::2]
    packed = torch.stack([R, Gr, Gb, B], dim=1)  # [F,4,H/2,W/2]
    return packed


@DATASET_REGISTRY.register()
class RawVideoDataset(Dataset):
    """
    Read a RAW video sequence from folder structure:
      <valsetdir>/<scene_name>/<raw_subdir>/*.raw

    It outputs packed Bayer RAW (4ch) for the denoiser, optionally also GT.

    Expected RAW format:
      - Each *.raw is a flat binary dump of uint16 mosaic with size H*W
      - RGGB pattern (R,Gr,Gb,B packing order is enforced)

    Notes:
      - This dataset does NOT add synthetic noise; it assumes your RAW frames are already noisy.
      - It is aligned with Raw-domain models (in_ch/out_ch=4) used in this repo.
    """

    def __init__(self, opt: Dict[str, Any]):
        super().__init__()
        self.opt = opt
        self.valsetdir = opt["valsetdir"]
        self.raw_subdir = opt.get("raw_subdir", ".raw")
        self.gt_raw_subdir = opt.get("gt_raw_subdir", None)  # if None -> gt=lq

        self.raw_dtype = np.dtype(opt.get("raw_dtype", "uint16"))
        self.height = int(opt["height"])
        self.width = int(opt["width"])
        self.white_level = float(opt.get("white_level", 1023.0))
        self.black_level = float(opt.get("blacklevel", opt.get("black_level", 64)))

        self.num_input_frames = int(opt.get("num_validation_frames", opt.get("num_frames", 85)))
        self.scene_name = opt.get("scene_name", None)

        # ISP (optional helper): can be used by your inference script after denoise.
        self.isp_r_gain = float(opt.get("isp_r_gain", 2.0))
        self.isp_b_gain = float(opt.get("isp_b_gain", 2.0))
        self.isp_gamma = float(opt.get("isp_gamma", 2.2))
        self._isp = ISP(r_gain=self.isp_r_gain, b_gain=self.isp_b_gain, gamma=self.isp_gamma)

        self.seqs_dirs = sorted([p for p in glob.glob(os.path.join(self.valsetdir, "*")) if os.path.isdir(p)])
        if self.scene_name is not None:
            self.seqs_dirs = [d for d in self.seqs_dirs if self.scene_name in os.path.basename(d)]

        self.base_folder = [os.path.basename(p) for p in self.seqs_dirs]

    def __len__(self) -> int:
        return len(self.seqs_dirs)

    def _load_raw_frames(self, frame_dir: str) -> Tuple[torch.Tensor, int]:
        files = _sorted_by_number(glob.glob(os.path.join(frame_dir, "*.raw")))
        if len(files) == 0:
            raise FileNotFoundError(f"No .raw files found under: {frame_dir}")
        files = files[: self.num_input_frames]
        F = len(files)

        raw_list = []
        for fpath in files:
            mosaic = _read_mosaic_raw(fpath, self.height, self.width, dtype=self.raw_dtype)  # [H,W]
            mosaic = _normalize_raw(mosaic, self.black_level, self.white_level)  # [H,W] in [0,1]
            raw_list.append(mosaic)

        # [F,H,W] -> [F,1,H,W]
        raw_np = np.stack(raw_list, axis=0).astype(np.float32)
        raw_t = torch.from_numpy(raw_np).unsqueeze(1)
        return raw_t, F

    def __getitem__(self, index: int) -> Dict[str, Any]:
        scene_dir = self.seqs_dirs[index]
        folder_name = self.base_folder[index]

        lq_dir = os.path.join(scene_dir, self.raw_subdir)
        raw_lq_mosaic, F = self._load_raw_frames(lq_dir)

        lq_packed = pack_rggb_to_4ch(raw_lq_mosaic)  # [F,4,H/2,W/2]
        lq_packed = lq_packed.unsqueeze(0)  # [1,F,4,H/2,W/2]

        if self.gt_raw_subdir is None:
            gt_packed = lq_packed.clone()
        else:
            gt_dir = os.path.join(scene_dir, self.gt_raw_subdir)
            raw_gt_mosaic, _ = self._load_raw_frames(gt_dir)
            gt_packed = pack_rggb_to_4ch(raw_gt_mosaic).unsqueeze(0)

        return {
            "gt": gt_packed,
            "lq": lq_packed,
            "folder": folder_name,
            "index": index,
        }

    @torch.no_grad()
    def packed_raw_to_rgb(self, packed_raw: torch.Tensor) -> torch.Tensor:
        """
        Helper: convert packed Bayer(4ch) -> RGB using the forward ISP in this repo.

        Args:
          packed_raw: [F,4,H/2,W/2] or [1,F,4,H/2,W/2]
        Returns:
          rgb: [F,3,H,W] or [1,F,3,H,W]
        """
        if packed_raw.dim() == 5:
            # [1,F,4,hp,wp]
            packed_raw = packed_raw.squeeze(0)
            squeeze_batch = True
        elif packed_raw.dim() == 4:
            squeeze_batch = False
        else:
            raise ValueError(f"Expected packed_raw dim 4/5, got {packed_raw.dim()}")

        F, C, hp, wp = packed_raw.shape
        if C != 4:
            raise ValueError(f"Expected 4ch packed raw, got C={C}")

        # Reconstruct Bayer mosaic [F,1,H,W]
        H, W = hp * 2, wp * 2
        raw = torch.zeros((F, 1, H, W), dtype=packed_raw.dtype, device=packed_raw.device)
        raw[:, 0, 0::2, 0::2] = packed_raw[:, 0, :, :]  # R
        raw[:, 0, 0::2, 1::2] = packed_raw[:, 1, :, :]  # Gr
        raw[:, 0, 1::2, 0::2] = packed_raw[:, 2, :, :]  # Gb
        raw[:, 0, 1::2, 1::2] = packed_raw[:, 3, :, :]  # B

        isp = self._isp.to(packed_raw.device).eval()
        rgb = isp(raw)  # [F,3,H,W] in [0,1]
        if squeeze_batch:
            rgb = rgb.unsqueeze(0)  # [1,F,3,H,W]
        return rgb


@DATASET_REGISTRY.register()
class ValFolderRawNpyDataset(Dataset):
    """
    Validation dataset in RAW domain using `.npy` sequences.

    Directory structure (flexible):
      - valsetdir/<...>/**/*.npy
    Any directory that directly contains *.npy files is treated as one sequence.

    It outputs packed Bayer RAW (4ch):
      - lq: [1, F, 4, Hp, Wp]
      - gt: [1, F, 4, Hp, Wp]
      - coeff_a / coeff_b: scalars (python float)
      - noise_map: [1, F, 4, Hp, Wp] only when blind == False
    """

    def __init__(self, opt: Dict[str, Any]):
        super().__init__()
        self.opt = opt
        self.valsetdir = opt["valsetdir"]
        self.num_input_frames = int(opt["num_validation_frames"])
        self.scene_name = opt.get("scene_name", None)

        # RAW domain input
        self.npy_type = str(opt.get("npy_type", "raw_mosaic"))  # 'raw_mosaic' | 'rgb'
        self.raw_is_normalized = bool(opt.get("raw_is_normalized", False))
        self.black_level = float(opt.get("blacklevel", opt.get("black_level", 0.0)))
        self.white_level = float(opt.get("white_level", 65535.0))

        # Noise strength for validation
        self.valrawgain = float(opt.get("valrawgain", opt.get("raw_gain", 64.0)))

        self.blind = bool(opt.get("blind", True))

        # Optional patch crop (dataset-level, not model-level)
        # If set, we crop raw_clean to patch_size before packing to 4ch.
        # This is useful when full-resolution validation is too slow.
        patch_size = opt.get("patch_size", None)
        self.center_crop = bool(opt.get("center_crop", True))
        self.patch_h = None
        self.patch_w = None
        if patch_size is not None:
            if isinstance(patch_size, (list, tuple)) and len(patch_size) == 2:
                self.patch_h = int(patch_size[0])
                self.patch_w = int(patch_size[1])
            else:
                raise ValueError(f"ValFolderRawNpyDataset patch_size must be [H,W], got: {patch_size}")
            # RGGB packing requires even-even alignment.
            if self.patch_h % 2 != 0 or self.patch_w % 2 != 0:
                raise ValueError(
                    f"ValFolderRawNpyDataset patch_size must be even for RGGB packing. "
                    f"Got patch_h={self.patch_h}, patch_w={self.patch_w}"
                )

        # Optional WB randomness only for rgb->InvISP path
        self.inv_isp_random_wb = bool(opt.get("inv_isp_random_wb", True))
        self.inv_isp_r_gain_range = tuple(opt.get("inv_isp_r_gain_range", [1.5, 2.5]))
        self.inv_isp_b_gain_range = tuple(opt.get("inv_isp_b_gain_range", [1.5, 3.0]))
        self.inv_isp = InvISP(
            r_gain=float(opt.get("inv_isp_r_gain", 2.0)),
            b_gain=float(opt.get("inv_isp_b_gain", 2.0)),
            gamma=float(opt.get("inv_isp_gamma", 2.2)),
        )
        self.inv_isp.eval()

        # Discover sequences: directories that contain *.npy files
        seq_infos = []
        for root, _, files in os.walk(self.valsetdir):
            if self.scene_name is not None and self.scene_name not in root:
                continue
            npy_files = [os.path.join(root, f) for f in files if f.endswith(".npy")]
            if len(npy_files) == 0:
                continue
            npy_files = _sorted_by_number(npy_files)
            seq_infos.append({"dir": root, "files": npy_files})

        # Filter out too-short sequences
        self.seqs_dirs = []
        self.seqs_files = []
        self.num_frames = []
        self.base_folder = []

        for s in seq_infos:
            files = s["files"]
            F = min(len(files), self.num_input_frames)
            if F <= 0:
                continue
            self.seqs_dirs.append(s["dir"])
            self.seqs_files.append(files[:F])

            # Make folder name unique and deterministic.
            rel = os.path.relpath(s["dir"], self.valsetdir)
            folder_name = rel.replace(os.sep, "_")
            self.base_folder.append(folder_name)
            self.num_frames.append(F)

        if len(self.seqs_dirs) == 0:
            raise FileNotFoundError(
                f"No usable npy sequences found under: {self.valsetdir}. "
                f"Need at least 1 frame per sequence."
            )

    def __len__(self):
        return len(self.seqs_dirs)

    def _normalize_raw_mosaic(self, raw: np.ndarray) -> np.ndarray:
        raw_f = raw.astype(np.float32)
        if not self.raw_is_normalized:
            # Normalize to [0,1] via black/white levels.
            denom = float(self.white_level - self.black_level)
            if denom <= 0:
                raise ValueError(
                    f"Invalid black/white levels: white_level={self.white_level}, black_level={self.black_level}"
                )
            raw_f = (raw_f - self.black_level) / denom
        raw_f = np.clip(raw_f, 0.0, 1.0)
        # Ensure even H/W for RGGB packing.
        h, w = raw_f.shape[:2]
        h_even = h - (h % 2)
        w_even = w - (w % 2)
        raw_f = raw_f[:h_even, :w_even]
        return raw_f

    def _load_rgb_frame(self, npy_path: str) -> np.ndarray:
        arr = np.load(npy_path)
        if arr.ndim == 3 and arr.shape[0] == 3:
            rgb = arr
        elif arr.ndim == 3 and arr.shape[-1] == 3:
            rgb = arr.transpose(2, 0, 1)
        else:
            raise ValueError(f"Unsupported rgb npy shape in {npy_path}: {arr.shape}")

        rgb_f = rgb.astype(np.float32)
        vmax, vmin = float(rgb_f.max()), float(rgb_f.min())
        # Normalize to [0,1] for InvISP
        if vmax <= 1.5 and vmin >= -0.5:
            rgb_f = np.clip(rgb_f, 0.0, 1.0)
        else:
            rgb_f = np.clip(rgb_f / 255.0, 0.0, 1.0)
        return rgb_f

    def __getitem__(self, index: int) -> Dict[str, Any]:
        files = self.seqs_files[index]
        F = len(files)

        if self.npy_type == "raw_mosaic":
            raw_list = []
            for p in files:
                arr = np.load(p)
                if arr.ndim != 2:
                    raise ValueError(f"Expected raw_mosaic npy with shape [H,W], got {p}: {arr.shape}")
                raw_list.append(self._normalize_raw_mosaic(arr))
            raw_clean = torch.from_numpy(np.stack(raw_list, axis=0)).unsqueeze(1)  # [F,1,H,W]

        elif self.npy_type == "rgb":
            rgb_list = [self._load_rgb_frame(p) for p in files]  # each [3,H,W] in [0,1]
            rgb = torch.from_numpy(np.stack(rgb_list, axis=0))  # [F,3,H,W]

            if self.inv_isp_random_wb:
                r_gain = float(
                    torch.empty(1).uniform_(float(self.inv_isp_r_gain_range[0]), float(self.inv_isp_r_gain_range[1])).item()
                )
                b_gain = float(
                    torch.empty(1).uniform_(float(self.inv_isp_b_gain_range[0]), float(self.inv_isp_b_gain_range[1])).item()
                )
                self.inv_isp.r_gain = r_gain
                self.inv_isp.b_gain = b_gain

            with torch.no_grad():
                raw_clean = self.inv_isp(rgb)  # [F,1,H,W]
        else:
            raise ValueError(f"Unknown npy_type: {self.npy_type} (expected 'raw_mosaic' or 'rgb')")

        # Noise simulation on GPU to match training code behavior.
        # Optional spatial patch crop (keep even-even alignment)
        if self.patch_h is not None and self.patch_w is not None:
            _, _, H, W = raw_clean.shape
            if self.patch_h > H or self.patch_w > W:
                raise ValueError(
                    f"patch_size {(self.patch_h, self.patch_w)} exceeds frame size {(H, W)} in val."
                )
            if self.center_crop:
                y0 = (H - self.patch_h) // 2
                x0 = (W - self.patch_w) // 2
                y0 -= y0 % 2
                x0 -= x0 % 2
            else:
                max_y = (H - self.patch_h) // 2
                max_x = (W - self.patch_w) // 2
                y0 = torch.randint(0, max_y + 1, (1,)).item() * 2
                x0 = torch.randint(0, max_x + 1, (1,)).item() * 2
            raw_clean = raw_clean[:, :, y0 : y0 + self.patch_h, x0 : x0 + self.patch_w]

        raw_clean = raw_clean.cuda(non_blocking=True)
        with torch.no_grad():
            raw_noisy, raw_noise_map, k, gaussian_var = simulate_noise_map(raw_clean, self.valrawgain)

        # Pack Bayer -> 4ch
        gt_raw = pack_rggb_to_4ch(raw_clean).unsqueeze(0)  # [1,F,4,Hp,Wp]
        lq_raw = pack_rggb_to_4ch(raw_noisy).unsqueeze(0)  # [1,F,4,Hp,Wp]

        return_dict: Dict[str, Any] = {
            "gt": gt_raw,
            "lq": lq_raw,
            "coeff_a": k,
            "coeff_b": gaussian_var,
            "folder": self.base_folder[index],
            "index": index,
        }

        if not self.blind:
            noise_map_raw = pack_rggb_to_4ch(raw_noise_map).unsqueeze(0)  # [1,F,4,Hp,Wp]
            return_dict["noise_map"] = noise_map_raw

        return return_dict


@DATASET_REGISTRY.register()
class train_raw_loader(Dataset):
    """
    Train RAW loader that reads consecutive frames from a directory of `.npy` files.

    Expected dataset output (per sample, no batch dimension yet):
      - 'gt': [F, 4, H/2, W/2] in (roughly) [0,1]
      - 'lq': [F, 4, H/2, W/2] in (roughly) [0,1]
      - 'coeff_a': scalar (python float) for EMVD
      - 'coeff_b': scalar (python float) for EMVD
      - optionally 'noise_map': [F, 4, H/2, W/2] (if blind == False)

    Input modes:
      1) npy_type == 'raw_mosaic' (default):
           each .npy is a Bayer mosaic frame with shape [H, W]
           values can be:
             - already normalized to [0,1], or
             - stored as uint16-ish values (will be normalized using black/white level)

      2) npy_type == 'rgb':
           each .npy is an RGB image with shape [H, W, 3] or [3, H, W]
           values can be uint8 [0,255] or float [0,1]; it will be normalized for InvISP.
           (This matches the concept of train_dali_raw_loader: RGB -> InvISP -> pseudo RAW)
    """

    def __init__(self, opt: Dict[str, Any]):
        super().__init__()
        self.opt = opt
        self.trainset_dir = opt["trainset_dir"]
        self.batch_size_per_gpu = int(opt.get("batch_size_per_gpu", 1))

        # Sequence length (number of frames)
        self.sequence_length = int(opt.get("temp_patch_size", opt.get("sequence_length", 11)))
        self.stride = int(opt.get("temp_stride", opt.get("sequence_stride", 1)))

        # Spatial patch size on input domain
        patch_size = opt.get("patch_size", None)
        if patch_size is None:
            raise ValueError("train_raw_loader requires `patch_size` (e.g. [96,96]).")
        if isinstance(patch_size, (list, tuple)) and len(patch_size) == 2:
            self.patch_h = int(patch_size[0])
            self.patch_w = int(patch_size[1])
        else:
            raise ValueError(f"patch_size must be [H,W], got: {patch_size}")
        if self.patch_h % 2 != 0 or self.patch_w % 2 != 0:
            raise ValueError(f"patch_size must be even for RGGB packing. Got patch_h={self.patch_h}, patch_w={self.patch_w}")

        self.blind = bool(opt.get("blind", True))
        self.npy_type = str(opt.get("npy_type", "raw_mosaic"))  # 'raw_mosaic' | 'rgb'
        self.data_backend = str(opt.get("data_backend", "npy")).lower()  # 'npy' | 'memmap'
        if self.data_backend not in {"npy", "memmap"}:
            raise ValueError(f"Unsupported data_backend={self.data_backend}. Expected one of: npy, memmap.")
        self.memmap_data_name = str(opt.get("memmap_data_name", "frames.mmap"))
        self.memmap_meta_name = str(opt.get("memmap_meta_name", "frames_meta.npy"))
        self._memmap_cache: Dict[str, np.memmap] = {}

        # Noise parameters
        self.noise_ival = opt.get("noise_ival", None)
        self.raw_gain = float(opt.get("raw_gain", 64.0))

        # RAW normalization (only used when npy_type == 'raw_mosaic' and values are not in [0,1])
        self.black_level = float(opt.get("blacklevel", opt.get("black_level", 0.0)))
        self.white_level = float(opt.get("white_level", 65535.0))
        self.raw_is_normalized = bool(opt.get("raw_is_normalized", False))

        # Optional WB randomness for rgb->InvISP
        self.inv_isp_random_wb = bool(opt.get("inv_isp_random_wb", True))
        self.inv_isp_r_gain_range = tuple(opt.get("inv_isp_r_gain_range", [1.5, 2.5]))
        self.inv_isp_b_gain_range = tuple(opt.get("inv_isp_b_gain_range", [1.5, 3.0]))
        self.inv_isp = InvISP(
            r_gain=float(opt.get("inv_isp_r_gain", 2.0)),
            b_gain=float(opt.get("inv_isp_b_gain", 1.5)),
            gamma=float(opt.get("inv_isp_gamma", 2.2)),
        ).eval()

        # Deterministic epoch size similar to train_dali_raw_loader
        epoch_size = int(opt.get("max_number_patches", 0))
        if epoch_size <= 0:
            epoch_size = 0  # set below after discovering sequences
        self.epoch_size = epoch_size

        # Discover sequence directories.
        # npy backend:
        #   each directory that directly contains *.npy files is treated as one sequence.
        # memmap backend:
        #   each directory that contains both frames.mmap and frames_meta.npy is treated as one sequence.
        seq_infos = []
        for root, _, files in os.walk(self.trainset_dir):
            if self.data_backend == "npy":
                npy_files = [
                    os.path.join(root, f)
                    for f in files
                    if f.endswith(".npy") and f != self.memmap_meta_name
                ]
                if len(npy_files) == 0:
                    continue
                npy_files = _sorted_by_number(npy_files)
                if len(npy_files) < self.sequence_length:
                    continue
                seq_infos.append({"dir": root, "files": npy_files, "n": len(npy_files), "backend": "npy"})
            else:
                if self.memmap_data_name not in files or self.memmap_meta_name not in files:
                    continue
                meta_path = os.path.join(root, self.memmap_meta_name)
                meta = np.load(meta_path, allow_pickle=True).item()
                shape = tuple(meta.get("shape", ()))
                if len(shape) < 3:
                    raise ValueError(f"Invalid memmap shape in {meta_path}: {shape}")
                nframes = int(shape[0])
                if nframes < self.sequence_length:
                    continue
                seq_infos.append({
                    "dir": root,
                    "backend": "memmap",
                    "memmap_path": os.path.join(root, self.memmap_data_name),
                    "meta_path": meta_path,
                    "shape": shape,
                    "dtype": str(meta.get("dtype", "float32")),
                    "layout": str(meta.get("layout", "FHW")),
                    "n": nframes,
                })

        if len(seq_infos) == 0:
            raise FileNotFoundError(
                f"No usable sequences found under: {self.trainset_dir}. "
                f"Need directories containing at least sequence_length={self.sequence_length} samples."
            )

        self.seq_infos = seq_infos

        if self.epoch_size <= 0:
            # If max_number_patches is not set, approximate epoch size by total possible starts.
            total_starts = 0
            for s in self.seq_infos:
                max_start = s["n"] - self.sequence_length
                total_starts += (max_start // self.stride) + 1
            self.epoch_size = max(1, total_starts)

        use_shuffle = bool(opt.get("use_shuffle", True))
        self.use_shuffle = use_shuffle
        self._sequences_emitted = 0  # used when this dataset is treated as a "loader"

    def __iter__(self):
        # When train_pipeline special-cases this loader (skipping build_dataloader),
        # it will be iterated directly. We therefore implement an epoch-sized iterator.
        self._sequences_emitted = 0
        return self

    def _sample_one_sequence(self, seq_info: Dict[str, Any], global_seq_index: int) -> torch.Tensor:
        """
        Sample one temporal patch (F frames) from a given sequence directory.

        Returns:
          raw_clean: [F,1,patch_h,patch_w] in float32.
        """
        n = seq_info["n"]
        max_start = n - self.sequence_length
        if max_start < 0:
            raise ValueError(
                f"Invalid sequence length: have n={n} < sequence_length={self.sequence_length} in {seq_info['dir']}"
            )

        num_starts = (max_start // self.stride) + 1
        if self.use_shuffle:
            start = torch.randint(0, num_starts, (1,)).item() * self.stride
        else:
            # deterministic fallback: map global_seq_index onto the start bins for this sequence
            start_idx = global_seq_index % num_starts
            start = start_idx * self.stride

        return self._load_raw_clean_with_start(seq_info, start)

    def __next__(self):
        # Treat this dataset as an iterable that yields batched data dicts.
        if self._sequences_emitted >= self.epoch_size:
            raise StopIteration

        remaining = self.epoch_size - self._sequences_emitted
        B = min(self.batch_size_per_gpu, remaining)
        F = self.sequence_length

        # Batch-level random WB (only applies to rgb->InvISP path)
        if self.npy_type == "rgb" and self.inv_isp_random_wb:
            r_gain = float(
                torch.empty(1).uniform_(float(self.inv_isp_r_gain_range[0]), float(self.inv_isp_r_gain_range[1])).item()
            )
            b_gain = float(
                torch.empty(1).uniform_(float(self.inv_isp_b_gain_range[0]), float(self.inv_isp_b_gain_range[1])).item()
            )
            self.inv_isp.r_gain = r_gain
            self.inv_isp.b_gain = b_gain

        # Batch-level noise gain (match train_dali_raw_loader behavior)
        if self.noise_ival is not None:
            gain = float(torch.empty(1).uniform_(float(self.noise_ival[0]), float(self.noise_ival[1])).item())
        else:
            gain = float(self.raw_gain)

        raw_clean_list = []
        for bi in range(B):
            global_seq_index = self._sequences_emitted + bi
            if self.use_shuffle:
                seq_idx = torch.randint(0, len(self.seq_infos), (1,)).item()
            else:
                seq_idx = global_seq_index % len(self.seq_infos)
            seq_info = self.seq_infos[seq_idx]
            raw_clean = self._sample_one_sequence(seq_info, global_seq_index)
            raw_clean_list.append(raw_clean)

        # [B,F,1,ph,pw]
        raw_clean_batch = torch.stack(raw_clean_list, dim=0)
        raw_clean_flat = raw_clean_batch.view(B * F, 1, self.patch_h, self.patch_w)

        # Simulate noisy RAW (and optionally noise variance map)
        with torch.no_grad():
            raw_noisy_flat, raw_noise_map_flat, k, gaussian_var = simulate_noise_map(raw_clean_flat, gain)

        # Pack to RGGB 4ch
        gt_flat = pack_rggb_to_4ch(raw_clean_flat)        # [B*F,4,Hp,Wp]
        lq_flat = pack_rggb_to_4ch(raw_noisy_flat)       # [B*F,4,Hp,Wp]
        Hp = gt_flat.size(-2)
        Wp = gt_flat.size(-1)
        gt = gt_flat.view(B, F, 4, Hp, Wp)
        lq = lq_flat.view(B, F, 4, Hp, Wp)

        out: Dict[str, Any] = {
            "gt": gt,
            "lq": lq,
            "coeff_a": k,
            "coeff_b": gaussian_var,
        }

        if not self.blind:
            noise_map_flat = pack_rggb_to_4ch(raw_noise_map_flat)  # [B*F,4,Hp,Wp]
            out["noise_map"] = noise_map_flat.view(B, F, 4, Hp, Wp)

        self._sequences_emitted += B
        return out

    def __len__(self) -> int:
        return self.epoch_size

    def _normalize_raw_mosaic(self, raw: np.ndarray) -> torch.Tensor:
        """
        Convert Bayer mosaic np array to float32 torch tensor in [0,1].
        """
        raw_f = raw.astype(np.float32)

        if self.raw_is_normalized:
            raw_f = np.clip(raw_f, 0.0, 1.0)
            return torch.from_numpy(raw_f)

        # Heuristic: if already in [0,1], just clip.
        vmin, vmax = float(raw_f.min()), float(raw_f.max())
        if vmax <= 1.5 and vmin >= -0.5:
            raw_f = np.clip(raw_f, 0.0, 1.0)
            return torch.from_numpy(raw_f)

        denom = float(self.white_level - self.black_level)
        if denom <= 0:
            raise ValueError(f"Invalid normalization levels: white_level={self.white_level}, black_level={self.black_level}")
        raw_f = (raw_f - float(self.black_level)) / denom
        raw_f = np.clip(raw_f, 0.0, 1.0)
        return torch.from_numpy(raw_f)

    def _load_rgb_frame(self, npy_path: str) -> torch.Tensor:
        """
        Load RGB frame from .npy and return torch float32 in [0,255] with shape [3,H,W].
        """
        arr = np.load(npy_path, allow_pickle=False)
        if arr.ndim == 2:
            raise ValueError(f"Expected RGB .npy but got 2D array: {npy_path} shape={arr.shape}")
        if arr.ndim == 3 and arr.shape[0] == 3:
            # [3,H,W]
            rgb = arr
        elif arr.ndim == 3 and arr.shape[-1] == 3:
            # [H,W,3] -> [3,H,W]
            rgb = arr.transpose(2, 0, 1)
        else:
            raise ValueError(f"Unsupported RGB shape in {npy_path}: {arr.shape}")

        rgb_f = rgb.astype(np.float32)
        vmax = float(rgb_f.max())
        vmin = float(rgb_f.min())
        # Convert [0,1] -> [0,255] if necessary.
        if vmax <= 1.5 and vmin >= -0.5:
            rgb_f = rgb_f * 255.0
        return torch.from_numpy(rgb_f)

    def _get_memmap(self, seq_info: Dict[str, Any]) -> np.memmap:
        mm_path = seq_info["memmap_path"]
        mmap_obj = self._memmap_cache.get(mm_path, None)
        if mmap_obj is None:
            mmap_obj = np.memmap(
                mm_path,
                dtype=np.dtype(seq_info["dtype"]),
                mode="r",
                shape=tuple(seq_info["shape"]),
            )
            self._memmap_cache[mm_path] = mmap_obj
        return mmap_obj

    def _load_raw_sequence_frames(self, seq_info: Dict[str, Any], start: int, F: int) -> torch.Tensor:
        if seq_info["backend"] == "npy":
            frame_paths = seq_info["files"][start : start + F]
            raw_list: List[torch.Tensor] = []
            for p in frame_paths:
                try:
                    arr = np.load(p, allow_pickle=False)
                except ValueError as e:
                    raise ValueError(
                        f"Failed to load frame npy as numeric array: {p}. "
                        f"If this is metadata (e.g. {self.memmap_meta_name}), keep it out of frame list."
                    ) from e
                if arr.ndim != 2:
                    raise ValueError(f"Expected raw mosaic npy with shape [H,W], got {p} shape={arr.shape}")
                raw_list.append(self._normalize_raw_mosaic(arr))
            return torch.stack(raw_list, dim=0).unsqueeze(1)  # [F,1,H,W]

        # memmap backend
        mmap_arr = self._get_memmap(seq_info)
        raw_chunk = np.asarray(mmap_arr[start : start + F])
        if seq_info.get("layout", "FHW") != "FHW":
            raise ValueError(
                f"raw_mosaic memmap currently expects layout='FHW'. "
                f"Got layout={seq_info.get('layout')} in {seq_info['meta_path']}"
            )
        if raw_chunk.ndim != 3:
            raise ValueError(f"Expected raw mosaic memmap chunk [F,H,W], got shape={raw_chunk.shape}")
        # memmap slices are often read-only; force a writable buffer before torch conversion.
        raw_f = np.array(raw_chunk, dtype=np.float32, copy=True)
        raw_t = torch.from_numpy(raw_f).unsqueeze(1)  # [F,1,H,W]
        if self.raw_is_normalized:
            return raw_t.clamp(0.0, 1.0)
        denom = float(self.white_level - self.black_level)
        if denom <= 0:
            raise ValueError(f"Invalid normalization levels: white_level={self.white_level}, black_level={self.black_level}")
        raw_t = ((raw_t - float(self.black_level)) / denom).clamp(0.0, 1.0)
        return raw_t

    def _load_rgb_sequence_frames(self, seq_info: Dict[str, Any], start: int, F: int) -> torch.Tensor:
        if seq_info["backend"] == "npy":
            frame_paths = seq_info["files"][start : start + F]
            rgb_list = [self._load_rgb_frame(p) for p in frame_paths]
            return torch.stack(rgb_list, dim=0)  # [F,3,H,W], [0,255]

        mmap_arr = self._get_memmap(seq_info)
        rgb_chunk = np.asarray(mmap_arr[start : start + F])
        layout = seq_info.get("layout", "FCHW")
        if layout == "FCHW":
            if rgb_chunk.ndim != 4 or rgb_chunk.shape[1] != 3:
                raise ValueError(f"Expected rgb memmap [F,3,H,W], got shape={rgb_chunk.shape}")
            rgb = rgb_chunk
        elif layout == "FHWC":
            if rgb_chunk.ndim != 4 or rgb_chunk.shape[-1] != 3:
                raise ValueError(f"Expected rgb memmap [F,H,W,3], got shape={rgb_chunk.shape}")
            rgb = np.transpose(rgb_chunk, (0, 3, 1, 2))
        else:
            raise ValueError(f"Unsupported rgb memmap layout={layout}, expected FCHW/FHWC")

        # Keep writable and contiguous to avoid worker-side undefined behavior.
        rgb_f = np.array(rgb, dtype=np.float32, copy=True)
        vmax = float(rgb_f.max())
        vmin = float(rgb_f.min())
        if vmax <= 1.5 and vmin >= -0.5:
            rgb_f = rgb_f * 255.0
        return torch.from_numpy(rgb_f)

    def _load_raw_clean_with_start(self, seq_info: Dict[str, Any], start: int) -> torch.Tensor:
        F = self.sequence_length
        if self.npy_type == "raw_mosaic":
            raw_clean = self._load_raw_sequence_frames(seq_info, start, F)
            raw_clean = self._random_crop_raw_mosaic(raw_clean)  # [F,1,ph,pw]
            data = (raw_clean * 255.0).unsqueeze(0)  # [1,F,1,ph,pw]
            img_train, _ = normalize_augment(data)
            return img_train.squeeze(0)  # [F,1,ph,pw]

        if self.npy_type == "rgb":
            rgb = self._load_rgb_sequence_frames(seq_info, start, F)  # [F,3,H,W], [0,255]
            rgb = self._random_crop_rgb(rgb)  # [F,3,ph,pw]
            data = rgb.unsqueeze(0)  # [1,F,3,ph,pw]
            img_train, _ = normalize_augment(data)  # [1,F,3,ph,pw] in [0,1]
            rgb_clean = img_train.view(F, 3, self.patch_h, self.patch_w)
            with torch.no_grad():
                return self.inv_isp(rgb_clean)  # [F,1,ph,pw]

        raise ValueError(f"Unknown npy_type: {self.npy_type} (expected 'raw_mosaic' or 'rgb')")

    def _random_crop_raw_mosaic(self, raw: torch.Tensor) -> torch.Tensor:
        """
        raw: [F,1,H,W] -> crop to [F,1,patch_h,patch_w]
        Enforces even-even crop top-left to preserve RGGB packing correctness.
        """
        _, _, H, W = raw.shape
        if self.patch_h > H or self.patch_w > W:
            raise ValueError(f"patch_size {(self.patch_h,self.patch_w)} exceeds raw size {(H,W)}")
        if self.patch_h % 2 != 0 or self.patch_w % 2 != 0:
            raise ValueError(f"patch_size must be even for RGGB packing. Got {(self.patch_h,self.patch_w)}")

        # even-even top-left
        max_y = (H - self.patch_h) // 2
        max_x = (W - self.patch_w) // 2
        y0 = torch.randint(0, max_y + 1, (1,)).item() * 2
        x0 = torch.randint(0, max_x + 1, (1,)).item() * 2
        return raw[:, :, y0 : y0 + self.patch_h, x0 : x0 + self.patch_w]

    def _random_crop_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        rgb: [F,3,H,W] -> [F,3,patch_h,patch_w]
        """
        _, _, H, W = rgb.shape
        if self.patch_h > H or self.patch_w > W:
            raise ValueError(f"patch_size {(self.patch_h,self.patch_w)} exceeds RGB size {(H,W)}")
        # DALI's random crop does not enforce even-even; InvISP+packing remain consistent.
        y0 = torch.randint(0, H - self.patch_h + 1, (1,)).item()
        x0 = torch.randint(0, W - self.patch_w + 1, (1,)).item()
        return rgb[:, :, y0 : y0 + self.patch_h, x0 : x0 + self.patch_w]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        # Randomly sample a sequence and a temporal start.
        # We avoid precomputing all possible (seq,start) pairs across nested folders.
        if self.use_shuffle:
            seq_idx = torch.randint(0, len(self.seq_infos), (1,)).item()
        else:
            seq_idx = index % len(self.seq_infos)

        seq_info = self.seq_infos[seq_idx]
        n = seq_info["n"]
        max_start = n - self.sequence_length
        if max_start < 0:
            raise ValueError(
                f"Invalid sequence length: have n={n} < sequence_length={self.sequence_length} in {seq_info['dir']}"
            )

        # number of valid starts is: floor(max_start/stride)+1
        num_starts = (max_start // self.stride) + 1
        if self.use_shuffle:
            start = torch.randint(0, num_starts, (1,)).item() * self.stride
        else:
            # Deterministic fallback: map index onto (seq_idx, start_idx)
            start_idx = (index // len(self.seq_infos)) % num_starts
            start = start_idx * self.stride

        if self.npy_type == "rgb" and self.inv_isp_random_wb:
            r_gain = float(
                torch.empty(1).uniform_(float(self.inv_isp_r_gain_range[0]), float(self.inv_isp_r_gain_range[1])).item()
            )
            b_gain = float(
                torch.empty(1).uniform_(float(self.inv_isp_b_gain_range[0]), float(self.inv_isp_b_gain_range[1])).item()
            )
            self.inv_isp.r_gain = r_gain
            self.inv_isp.b_gain = b_gain

        raw_clean = self._load_raw_clean_with_start(seq_info, start)

        # Sample noise gain
        if self.noise_ival is not None:
            gain = float(
                torch.empty(1).uniform_(float(self.noise_ival[0]), float(self.noise_ival[1])).item()
            )
        else:
            gain = float(self.raw_gain)

        # Simulate noisy RAW (and optionally noise variance map)
        # raw_clean is [F,1,H,W]; simulate_noise_map supports arbitrary batch dim.
        with torch.no_grad():
            raw_noisy, raw_noise_map, k, gaussian_var = simulate_noise_map(raw_clean, gain)

        # Pack Bayer -> 4ch
        gt_raw = pack_rggb_to_4ch(raw_clean)  # [F,4,ph/2,pw/2]
        lq_raw = pack_rggb_to_4ch(raw_noisy)  # [F,4,ph/2,pw/2]

        return_dict: Dict[str, Any] = {
            "gt": gt_raw,
            "lq": lq_raw,
            "coeff_a": k,
            "coeff_b": gaussian_var,
        }

        if not self.blind:
            noise_map_raw = pack_rggb_to_4ch(raw_noise_map)
            return_dict["noise_map"] = noise_map_raw

        return return_dict

