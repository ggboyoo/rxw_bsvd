"""
Verify that a single MP4 can be decoded by NVIDIA DALI (same stack as train_dali_raw_loader).

Usage:
    python test_dali.py --video 3.mp4
    python test_dali.py --video /path/to/video.mp4 --sequence_length 11
"""

from __future__ import annotations

import argparse
import os
import traceback

from nvidia.dali import pipeline_def
import nvidia.dali.fn as fn
import nvidia.dali.types as types


@pipeline_def
def video_pipe(filenames, sequence_length: int):
    """Decode one or more videos by explicit file list (recommended for tests)."""
    videos = fn.readers.video(
        device="gpu",
        filenames=filenames,
        sequence_length=sequence_length,
        random_shuffle=False,
        normalized=False,
        dtype=types.UINT8,
        image_type=types.RGB,
        initial_fill=1,
    )
    # fn.readers.video may return a single DataNode or a list/tuple of outputs
    # depending on DALI version / arguments. Normalize to one tensor output.
    if isinstance(videos, (list, tuple)):
        if len(videos) == 1:
            return videos[0]
        # video + label: keep frames only
        return videos[0]
    return videos


def test_dali_video(video_path: str, sequence_length: int = 8, batch_size: int = 1) -> bool:
    video_path = os.path.abspath(video_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    video_name = os.path.basename(video_path)

    print("=" * 80)
    print("DALI MP4 compatibility test")
    print(f"Video file       : {video_path}")
    print(f"Sequence length  : {sequence_length}")
    print(f"Batch size       : {batch_size}")
    print("=" * 80)
    print(
        "Note: this script uses `filenames=[<single mp4>]` so only the target file "
        "is decoded (not every file under the parent directory).\n"
    )

    try:
        pipe = video_pipe(
            batch_size=batch_size,
            num_threads=2,
            device_id=0,
            filenames=[video_path],
            sequence_length=sequence_length,
            seed=1234,
        )

        print("[1/3] Building DALI pipeline...")
        pipe.build()

        print("[2/3] Running one decode iteration...")
        outputs = pipe.run()
        video_batch = outputs[0]

        print("[3/3] Reading output metadata...")
        shapes = video_batch.shape()

        print("\n[SUCCESS] DALI successfully decoded the video.")
        print(f"File             : {video_name}")
        print(f"Output batch shape(s): {shapes}")
        print("Expected per-sample layout: [F, H, W, C]")

        if len(shapes) > 0:
            sample_shape = shapes[0]
            if len(sample_shape) == 4:
                f, h, w, c = sample_shape
                print(f"Decoded sequence   : F={f}, H={h}, W={w}, C={c}")

        return True

    except Exception as e:
        print("\n[FAILED] DALI could not decode this MP4.")
        print("Error message:")
        print("-" * 80)
        print(str(e))
        print("-" * 80)
        print("\nFull traceback:")
        traceback.print_exc()
        return False


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_video = os.path.join(script_dir, "3.mp4")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=str,
        default=default_video,
        help="Path to the MP4 file to test.",
    )
    parser.add_argument(
        "--sequence_length",
        type=int,
        default=8,
        help="Number of consecutive frames DALI should decode.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for DALI reader.",
    )
    args = parser.parse_args()

    ok = test_dali_video(
        video_path=args.video,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
