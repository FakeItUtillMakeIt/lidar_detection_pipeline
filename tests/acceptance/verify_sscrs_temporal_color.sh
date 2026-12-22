#!/usr/bin/env bash
# Verifies camera-colored temporal occupancy map pipeline (PNG + MP4) on data/test_1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
CONFIG="${1:-../config/occupancy/pipeline_sscrs_temporal_color.json}"
LOG_DIR="/tmp/opencode"
LOG_FILE="$LOG_DIR/verify_sscrs_temporal_color.log"
STATS_FILE="$LOG_DIR/verify_sscrs_temporal_color_stats.log"

mkdir -p "$LOG_DIR"
cd "$BUILD_DIR"

rm -rf out/temporal_map_color
rm -f out/temporal_map_color.mp4 "$STATS_FILE"

start_ns=$(date +%s%N)
set +e
timeout 300 ./lidar_app --config "$CONFIG" >"$LOG_FILE" 2>&1
app_rc=$?
set -e
end_ns=$(date +%s%N)

fail=0
fail_msg() {
    echo "FAIL: $*" >&2
    fail=1
}

if [[ "$app_rc" -ne 0 ]]; then
    fail_msg "lidar_app exited with code $app_rc"
fi

png_count=0
if [[ -d out/temporal_map_color ]]; then
    png_count=$(find out/temporal_map_color -maxdepth 1 -type f -name 'temporal_map_*.png' | wc -l | tr -d ' ')
fi
if [[ "$png_count" -ne 108 ]]; then
    fail_msg "expected 108 colored PNGs, got $png_count"
fi

video="out/temporal_map_color.mp4"
video_bytes=0
if [[ -f "$video" ]]; then
    video_bytes=$(stat -c %s "$video")
fi
if [[ "$video_bytes" -le 0 ]]; then
    fail_msg "missing or empty MP4: $video"
fi

grep -F '[TemporalOccupancyMapNode] frame_id=' "$LOG_FILE" >"$STATS_FILE" || true
stats_count=$(wc -l <"$STATS_FILE" | tr -d ' ')
color_zero_frames=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); if(a[2]+0==0) z++}}} END{print z+0}' "$STATS_FILE")
color_total=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); sum+=a[2]}}} END{print sum+0}' "$STATS_FILE")
camera_failures=$(grep -cE 'Missing camera image|Camera calibration failed|CameraColorProjector.*(Cannot|Failed)|Failed to open video writer' "$LOG_FILE" || true)

if [[ "$stats_count" -ne 108 ]]; then
    fail_msg "expected 108 temporal map stats lines, got $stats_count"
fi
if [[ "$color_zero_frames" -gt 0 ]]; then
    fail_msg "$color_zero_frames frame(s) had zero camera-colored voxels"
fi
if [[ "$color_total" -le 0 ]]; then
    fail_msg "no camera-colored voxels recorded"
fi
if [[ "$camera_failures" -gt 0 ]]; then
    fail_msg "camera/video failure log lines detected: $camera_failures"
fi

video_frames=""
if command -v ffprobe >/dev/null 2>&1 && [[ -f "$video" ]]; then
    video_frames=$(ffprobe -v error -select_streams v:0 -count_frames \
        -show_entries stream=nb_read_frames,width,height -of csv=p=0 "$video" | tr -d '\r')
    if [[ "$video_frames" != "108,640,640" && "$video_frames" != "640,640,108" ]]; then
        fail_msg "unexpected ffprobe video info: '$video_frames' (expected 640x640, 108 frames)"
    fi
fi

# Verify camera RGB colors (not only the 20 semantic palette colors) are present.
if command -v python3 >/dev/null 2>&1 && [[ -f out/temporal_map_color/temporal_map_000050.png ]]; then
    python3 - <<'PY' || exit 1
import cv2, numpy as np, sys
palette = np.array([
    [0,0,0],[245,150,100],[245,230,100],[150,60,30],[180,30,80],[255,0,0],
    [30,30,255],[200,40,255],[90,30,150],[255,0,255],[255,150,255],[75,0,75],
    [75,0,175],[0,200,255],[50,120,255],[0,175,0],[0,60,135],[80,240,150],
    [150,240,255],[0,0,255],[255,255,0]], dtype=np.uint8)
img = cv2.imread('out/temporal_map_color/temporal_map_000050.png')
if img is None:
    print('FAIL: cannot read colored frame 50', file=sys.stderr)
    sys.exit(1)
flat = img.reshape(-1, 3)
mask = np.zeros(len(flat), dtype=bool)
for c in palette:
    mask |= np.all(flat == c, axis=1)
non_palette = int((~mask).sum())
if non_palette < 1000:
    print(f'FAIL: colored frame 50 has only {non_palette} non-palette pixels', file=sys.stderr)
    sys.exit(1)
print(f'colored frame 50 non-palette pixels: {non_palette}')
PY
fi

elapsed_s=$(awk -v s="$start_ns" -v e="$end_ns" 'BEGIN{printf "%.3f", (e-s)/1e9}')
fps=$(awk -v n="$stats_count" -v t="$elapsed_s" 'BEGIN{if(t>0) printf "%.2f", n/t; else print "0"}')
echo "colored temporal pipeline stats: frames=$stats_count pngs=$png_count video_bytes=$video_bytes color_total=$color_total color_zero_frames=$color_zero_frames camera_failures=$camera_failures video_probe='$video_frames' elapsed=${elapsed_s}s fps=$fps"

if [[ "$fail" -ne 0 ]]; then
    echo "App log tail (full log: $LOG_FILE):" >&2
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
fi

echo "PASS: sscrs_temporal_color (frames=$stats_count, pngs=$png_count, video_bytes=$video_bytes, color_total=$color_total, fps=$fps)"
