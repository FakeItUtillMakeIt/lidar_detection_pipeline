#!/usr/bin/env bash
# Verifies nuScenes LiDAR + 6-camera colored temporal occupancy map pipeline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
CONFIG="${1:-../config/occupancy/pipeline_sscrs_nuscenes_color.json}"
SCENE_DIR="${NUSCENES_SCENE_DIR:-$HOME/dataset/nuscenes/prepared/scene-0103}"
LOG_DIR="/tmp/opencode"
LOG_FILE="$LOG_DIR/verify_sscrs_nuscenes_color.log"

mkdir -p "$LOG_DIR"
if [[ ! -f "$SCENE_DIR/poses.csv" || ! -f "$SCENE_DIR/cameras.json" ]]; then
    echo "FAIL: prepared nuScenes scene not found at $SCENE_DIR (run tools/nuscenes/prepare_nuscenes_mini.py first)" >&2
    exit 1
fi
expected_frames=$(grep -cv '^#' "$SCENE_DIR/poses.csv" || true)
if [[ "$expected_frames" -le 0 ]]; then
    echo "FAIL: scene has no pose frames: $SCENE_DIR/poses.csv" >&2
    exit 1
fi

cd "$BUILD_DIR"
rm -rf out/nuscenes_multicam out/nuscenes_multicam.mp4

set +e
timeout 300 ./lidar_app --config "$CONFIG" >"$LOG_FILE" 2>&1
app_rc=$?
set -e

fail=0
fail_msg() { echo "FAIL: $*" >&2; fail=1; }
[[ "$app_rc" -eq 0 ]] || fail_msg "lidar_app exited with $app_rc"

png_count=0
if [[ -d out/nuscenes_multicam ]]; then
    png_count=$(find out/nuscenes_multicam -maxdepth 1 -type f -name 'temporal_map_*.png' | wc -l | tr -d ' ')
fi
[[ "$png_count" -eq "$expected_frames" ]] || fail_msg "expected $expected_frames PNGs, got $png_count"

video_bytes=0
if [[ -f out/nuscenes_multicam.mp4 ]]; then
    video_bytes=$(stat -c %s out/nuscenes_multicam.mp4)
fi
[[ "$video_bytes" -gt 0 ]] || fail_msg "missing or empty out/nuscenes_multicam.mp4"

grep -F '[TemporalOccupancyMapNode] frame_id=' "$LOG_FILE" > "$LOG_DIR/verify_sscrs_nuscenes_color_stats.log" || true
stats_count=$(wc -l < "$LOG_DIR/verify_sscrs_nuscenes_color_stats.log" | tr -d ' ')
[[ "$stats_count" -eq "$expected_frames" ]] || fail_msg "expected $expected_frames stats lines, got $stats_count"
color_zero=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); if(a[2]+0==0) z++}}} END{print z+0}' "$LOG_DIR/verify_sscrs_nuscenes_color_stats.log")
color_total=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); s+=a[2]}}} END{print s+0}' "$LOG_DIR/verify_sscrs_nuscenes_color_stats.log")
views_min=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_views=/){split($i,a,"="); v=a[2]+0; if(mn==""||v<mn) mn=v}}} END{print (mn==""?0:mn)}' "$LOG_DIR/verify_sscrs_nuscenes_color_stats.log")
[[ "$color_zero" -eq 0 ]] || fail_msg "$color_zero frame(s) had zero colored voxels"
[[ "$color_total" -gt 0 ]] || fail_msg "color_total is zero"
[[ "$views_min" -ge 6 ]] || fail_msg "minimum loaded camera views per frame is $views_min (<6)"
camera_fail=$(grep -cE 'Failed to read frame|Mixed manifest failed|Multi-camera manifest failed|Failed to open video writer' "$LOG_FILE" || true)
[[ "$camera_fail" -eq 0 ]] || fail_msg "camera/video failure log lines: $camera_fail"

video_probe=""
if command -v ffprobe >/dev/null 2>&1 && [[ -f out/nuscenes_multicam.mp4 ]]; then
    video_probe=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 out/nuscenes_multicam.mp4 | tr -d '\r')
    [[ "$video_probe" -eq "$expected_frames" ]] || fail_msg "MP4 frames $video_probe != $expected_frames"
fi

echo "nuscenes multicam stats: frames=$stats_count pngs=$png_count video_bytes=$video_bytes color_total=$color_total color_zero=$color_zero min_views=$views_min video_frames='$video_probe'"
if [[ "$fail" -ne 0 ]]; then
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
fi
echo "PASS: sscrs_nuscenes_multicam (frames=$stats_count, pngs=$png_count, video_bytes=$video_bytes, color_total=$color_total, min_views=$views_min)"
