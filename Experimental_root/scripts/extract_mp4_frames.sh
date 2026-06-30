#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
extract_mp4_frames.sh

Extract every frame from an mp4 into a folder.

Usage:
  bash Experimental_root/scripts/extract_mp4_frames.sh --in INPUT.mp4 --outdir OUTPUT_DIR [--ext png|jpg] [--fps FPS]

Examples:
  # Extract all frames as PNG (lossless)
  bash Experimental_root/scripts/extract_mp4_frames.sh --in "./datasets/rxw-mp4/011.mp4" --outdir "./datasets/rxw-mp4/011_frames"

  # Extract as JPG (smaller)
  bash Experimental_root/scripts/extract_mp4_frames.sh --in "./datasets/rxw-mp4/011.mp4" --outdir "./datasets/rxw-mp4/011_frames" --ext jpg

  # Force output fps sampling (e.g. 30). If omitted, extracts all decoded frames as-is.
  bash Experimental_root/scripts/extract_mp4_frames.sh --in "./datasets/rxw-mp4/011.mp4" --outdir "./datasets/rxw-mp4/011_frames" --fps 30

Notes:
  - Output filenames are zero-padded: frame_000000.png
  - This script requires ffmpeg.
EOF
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 2; }
}

IN=""
OUTDIR=""
EXT="png"
FPS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --in) IN="${2:-}"; shift 2 ;;
    --outdir) OUTDIR="${2:-}"; shift 2 ;;
    --ext) EXT="${2:-}"; shift 2 ;;
    --fps) FPS="${2:-}"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$IN" || -z "$OUTDIR" ]]; then
  echo "Error: --in and --outdir are required." >&2
  usage
  exit 2
fi

need_cmd ffmpeg

mkdir -p "$OUTDIR"

case "$EXT" in
  png|jpg|jpeg) ;;
  *) echo "Error: --ext must be png or jpg (jpeg)." >&2; exit 2 ;;
esac

VF=""
if [[ -n "$FPS" ]]; then
  VF="-vf fps=${FPS}"
fi

ffmpeg -hide_banner -loglevel error -y -i "$IN" \
  $VF \
  "${OUTDIR}/frame_%06d.${EXT}"

echo "Done: ${OUTDIR}"

