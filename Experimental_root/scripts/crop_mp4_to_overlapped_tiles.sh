#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
crop_mp4_to_overlapped_tiles.sh

Create overlapped 1000x750 (or custom) cropped tile videos that cover the full frame,
while dropping the first N and last N frames (default: 5 each).

Example (your case: 4000x3000, 90 frames, drop 5+5, tiles 1000x750, overlap 250x250):
  bash Experimental_root/scripts/crop_mp4_to_overlapped_tiles.sh \
    --in "./datasets/rxw-mp4/011.mp4" \
    --outdir "./datasets/rxw-mp4/011_tiles_1000x750" \
    --total_frames 90 \
    --tile_w 1000 --tile_h 750 \
    --overlap_x 250 --overlap_y 250

Notes:
  - If --width/--height are not provided, the script will probe them via ffprobe.
  - If --total_frames is not provided, the script will try to probe it; otherwise
    you can pass it explicitly (recommended for VFR videos).
EOF
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 2; }
}

IN=""
OUTDIR=""
WIDTH=""
HEIGHT=""
TOTAL_FRAMES=""

TILE_W=1000
TILE_H=750
OVERLAP_X=250
OVERLAP_Y=250

DROP_HEAD=5
DROP_TAIL=5

CRF=18
PRESET="veryfast"
FPS="" # empty means keep original timing; set with --fps 30 if desired.

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --in) IN="${2:-}"; shift 2 ;;
    --outdir) OUTDIR="${2:-}"; shift 2 ;;
    --width) WIDTH="${2:-}"; shift 2 ;;
    --height) HEIGHT="${2:-}"; shift 2 ;;
    --total_frames) TOTAL_FRAMES="${2:-}"; shift 2 ;;
    --tile_w) TILE_W="${2:-}"; shift 2 ;;
    --tile_h) TILE_H="${2:-}"; shift 2 ;;
    --overlap_x) OVERLAP_X="${2:-}"; shift 2 ;;
    --overlap_y) OVERLAP_Y="${2:-}"; shift 2 ;;
    --drop_head) DROP_HEAD="${2:-}"; shift 2 ;;
    --drop_tail) DROP_TAIL="${2:-}"; shift 2 ;;
    --crf) CRF="${2:-}"; shift 2 ;;
    --preset) PRESET="${2:-}"; shift 2 ;;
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
need_cmd ffprobe

mkdir -p "$OUTDIR"

if [[ -z "$WIDTH" ]]; then
  WIDTH="$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of default=nokey=1:noprint_wrappers=1 "$IN" | head -n 1)"
fi
if [[ -z "$HEIGHT" ]]; then
  HEIGHT="$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of default=nokey=1:noprint_wrappers=1 "$IN" | head -n 1)"
fi

if [[ -z "$TOTAL_FRAMES" ]]; then
  # Prefer frame counting; might be empty on some files. In that case, ask user to pass --total_frames.
  TOTAL_FRAMES="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 "$IN" | head -n 1 || true)"
fi
if [[ -z "$TOTAL_FRAMES" ]]; then
  echo "Error: could not probe total frames. Please pass --total_frames (e.g. 90)." >&2
  exit 2
fi

W="$WIDTH"
H="$HEIGHT"
TW="$TILE_W"
TH="$TILE_H"
OX="$OVERLAP_X"
OY="$OVERLAP_Y"

if (( TW <= 0 || TH <= 0 )); then
  echo "Error: tile_w/tile_h must be positive." >&2
  exit 2
fi
if (( OX < 0 || OY < 0 || OX >= TW || OY >= TH )); then
  echo "Error: overlap_x/overlap_y must satisfy 0 <= overlap < tile_size." >&2
  exit 2
fi
if (( TW > W || TH > H )); then
  echo "Error: tile size ${TW}x${TH} exceeds frame size ${W}x${H}." >&2
  exit 2
fi

START_FRAME="$DROP_HEAD"
END_FRAME="$((TOTAL_FRAMES - DROP_TAIL))" # end_frame is exclusive in ffmpeg trim
if (( END_FRAME <= START_FRAME )); then
  echo "Error: invalid trim range after dropping head/tail: start=${START_FRAME}, end=${END_FRAME}, total=${TOTAL_FRAMES}" >&2
  exit 2
fi

SX="$((TW - OX))"
SY="$((TH - OY))"

# number of tiles along x/y to guarantee coverage (last tile snaps to right/bottom edge)
NX="$(( (W - TW + SX - 1) / SX + 1 ))"
NY="$(( (H - TH + SY - 1) / SY + 1 ))"

echo "Input: $IN"
echo "Frame: ${W}x${H}, total_frames=${TOTAL_FRAMES}"
echo "Trim: keep frames [${START_FRAME}, ${END_FRAME}) (drop head=${DROP_HEAD}, tail=${DROP_TAIL})"
echo "Tile: ${TW}x${TH}, overlap=${OX}x${OY}, step=${SX}x${SY}, grid=${NX}x${NY} -> ${OUTDIR}"

FPS_FILTER=""
if [[ -n "$FPS" ]]; then
  FPS_FILTER=",fps=${FPS}"
fi

for ((iy=0; iy<NY; iy++)); do
  y="$((iy * SY))"
  if (( y > H - TH )); then y="$((H - TH))"; fi

  for ((ix=0; ix<NX; ix++)); do
    x="$((ix * SX))"
    if (( x > W - TW )); then x="$((W - TW))"; fi

    out="${OUTDIR}/tile_y${y}_x${x}.mp4"
    ffmpeg -hide_banner -loglevel error -y -i "$IN" \
      -vf "trim=start_frame=${START_FRAME}:end_frame=${END_FRAME},setpts=PTS-STARTPTS,crop=${TW}:${TH}:${x}:${y}${FPS_FILTER}" \
      -an -c:v libx264 -pix_fmt yuv420p -crf "$CRF" -preset "$PRESET" \
      "$out"
  done
done

echo "Done."

