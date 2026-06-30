#!/usr/bin/env python3
"""Read a .npy file and print shape, dtype, and value range."""

import argparse
import sys

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Print min/max (and basic stats) of a NumPy .npy file.")
    p.add_argument("path", type=str, help="Path to .npy file")
    p.add_argument("--finite-only", action="store_true", help="Use nanmin/nanmax (ignore NaN)")
    args = p.parse_args()

    try:
        arr = np.load(args.path, mmap_mode="r")
    except Exception as e:
        print(f"Failed to load: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"path:     {args.path}")
    print(f"shape:    {arr.shape}")
    print(f"dtype:    {arr.dtype}")
    print(f"size:     {arr.size}  nbytes~ {arr.nbytes}")

    if arr.size == 0:
        print("range:    (empty array)")
        return

    a = np.asarray(arr)
    n_nan = int(np.isnan(a).sum()) if np.issubdtype(a.dtype, np.floating) else 0
    n_inf = int(np.isinf(a).sum()) if np.issubdtype(a.dtype, np.floating) else 0
    if n_nan or n_inf:
        print(f"nan:      {n_nan}  inf: {n_inf}")

    if args.finite_only and np.issubdtype(a.dtype, np.floating):
        lo, hi = np.nanmin(a), np.nanmax(a)
    else:
        lo, hi = a.min(), a.max()
    print(f"min:      {lo}")
    print(f"max:      {hi}")

    if np.issubdtype(a.dtype, np.number) and not np.issubdtype(a.dtype, np.complexfloating):
        mean = float(np.mean(a)) if a.size < 5_000_000 else float(np.mean(a.reshape(-1)[:1_000_000]))
        print(f"mean:     {mean}")


if __name__ == "__main__":
    main()
