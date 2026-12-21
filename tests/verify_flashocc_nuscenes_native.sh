#!/usr/bin/env bash
# Verifies native FlashOCC 0.4m/200x200x16 occupancy grid + 3D colored visualization.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
PACKET_DIR="$BUILD_DIR/out/flashocc_packets_native"
LOG_DIR="/tmp/opencode"
COLOR_LOG="$LOG_DIR/verify_flashocc_native_color.log"
SEM_LOG="$LOG_DIR/verify_flashocc_native_semantic.log"

mkdir -p "$LOG_DIR"
if [[ ! -f "$PACKET_DIR/grid.json" || ! -f "$PACKET_DIR/000000.bin" ]]; then
    echo "FAIL: native FlashOCC packets not found at $PACKET_DIR (run: /home/sevnce/project/Occ/.venv_flashocc/bin/python tools/flashocc/convert_flashocc_to_packets.py --out-dir build/out/flashocc_packets_native)" >&2
    exit 1
fi
packet_count=$(find "$PACKET_DIR" -maxdepth 1 -type f -name '*.bin' | wc -l | tr -d ' ')
[[ "$packet_count" -eq 40 ]] || { echo "FAIL: expected 40 native packet files, got $packet_count" >&2; exit 1; }

cd "$BUILD_DIR"
rm -rf out/flashocc_nuscenes_native out/flashocc_nuscenes_native_3d \
       out/flashocc_nuscenes_native.mp4 out/flashocc_nuscenes_native_3d.mp4 \
       out/flashocc_nuscenes_native_semantic out/flashocc_nuscenes_native_semantic.mp4

set +e
timeout 300 ./lidar_app --config ../config/pipeline_flashocc_nuscenes_color.json >"$COLOR_LOG" 2>&1
color_rc=$?
timeout 200 ./lidar_app --config ../config/pipeline_flashocc_nuscenes_semantic.json >"$SEM_LOG" 2>&1
sem_rc=$?
set -e

fail=0
fail_msg() { echo "FAIL: $*" >&2; fail=1; }

[[ "$color_rc" -eq 0 ]] || fail_msg "color pipeline exited with $color_rc"
[[ "$sem_rc" -eq 0 ]] || fail_msg "semantic pipeline exited with $sem_rc"

bev_pngs=$(find out/flashocc_nuscenes_native -maxdepth 1 -type f -name 'temporal_map_*.png' 2>/dev/null | wc -l | tr -d ' ')
[[ "$bev_pngs" -eq 40 ]] || fail_msg "expected 40 native BEV PNGs, got $bev_pngs"
png_3d=$(find out/flashocc_nuscenes_native_3d -maxdepth 1 -type f -name 'temporal_map_3d_*.png' 2>/dev/null | wc -l | tr -d ' ')
[[ "$png_3d" -eq 40 ]] || fail_msg "expected 40 3D PNGs, got $png_3d"
nonempty_3d=$(find out/flashocc_nuscenes_native_3d -maxdepth 1 -type f -name 'temporal_map_3d_*.png' -size +1k 2>/dev/null | wc -l | tr -d ' ')
[[ "$nonempty_3d" -eq 40 ]] || fail_msg "expected 40 non-empty 3D PNGs, got $nonempty_3d"
sem_pngs=$(find out/flashocc_nuscenes_native_semantic -maxdepth 1 -type f -name 'temporal_map_*.png' 2>/dev/null | wc -l | tr -d ' ')
[[ "$sem_pngs" -eq 40 ]] || fail_msg "expected 40 native semantic PNGs, got $sem_pngs"

for video in out/flashocc_nuscenes_native.mp4 out/flashocc_nuscenes_native_3d.mp4 out/flashocc_nuscenes_native_semantic.mp4; do
    [[ -s "$video" ]] || { fail_msg "missing or empty video $video"; continue; }
done
if command -v ffprobe >/dev/null 2>&1; then
    for video in out/flashocc_nuscenes_native.mp4 out/flashocc_nuscenes_native_3d.mp4 out/flashocc_nuscenes_native_semantic.mp4; do
        [[ -f "$video" ]] || continue
        frames=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$video" | tr -d '\r')
        codec=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt -of csv=p=0 "$video" | tr -d '\r')
        [[ "$frames" -eq 40 ]] || fail_msg "$video frames=$frames (expected 40)"
        [[ "$codec" == h264,yuv420p* ]] || fail_msg "$video codec/pix_fmt=$codec (expected h264,yuv420p)"
    done
fi

grep -F "grid=200x200x16" "$COLOR_LOG" >/dev/null || fail_msg "color log missing native grid 200x200x16 load line"
grep -F "Temporal map config: 400x400x16 res=0.4" "$COLOR_LOG" >/dev/null || fail_msg "color log missing 400x400x16@0.4 map config"
grep -F "Temporal map config: 400x400x16 res=0.4" "$SEM_LOG" >/dev/null || fail_msg "semantic log missing 400x400x16@0.4 map config"
grep -F "enable_3d=true" "$COLOR_LOG" >/dev/null || fail_msg "color log missing enable_3d=true"
grep -F "grid=200x200x16" "$SEM_LOG" >/dev/null || fail_msg "semantic log missing native grid load line"

grep -F '[TemporalOccupancyMapNode] frame_id=' "$COLOR_LOG" > "$LOG_DIR/verify_flashocc_native_stats.log" || true
stats_count=$(wc -l < "$LOG_DIR/verify_flashocc_native_stats.log" | tr -d ' ')
[[ "$stats_count" -eq 40 ]] || fail_msg "expected 40 temporal map stats lines, got $stats_count"
color_zero=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); if(a[2]+0==0) z++}}} END{print z+0}' "$LOG_DIR/verify_flashocc_native_stats.log")
color_total=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_updated=/){split($i,a,"="); s+=a[2]}}} END{print s+0}' "$LOG_DIR/verify_flashocc_native_stats.log")
views_min=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^color_views=/){split($i,a,"="); v=a[2]+0; if(mn==""||v<mn) mn=v}}} END{print (mn==""?0:mn)}' "$LOG_DIR/verify_flashocc_native_stats.log")
[[ "$color_zero" -eq 0 ]] || fail_msg "$color_zero frame(s) had zero color updates"
[[ "$color_total" -gt 0 ]] || fail_msg "color_total is zero"
[[ "$views_min" -ge 6 ]] || fail_msg "minimum color views per frame is $views_min (<6)"

errors=$( (grep -hE 'Failed to read frame|Failed to open video writer|Failed to open 3D video writer|Bad occupancy file|Invalid grid metadata|Cannot open occupancy|Non-finite' "$COLOR_LOG" "$SEM_LOG" || true) | wc -l | tr -d ' ' )
[[ "$errors" -eq 0 ]] || fail_msg "error log lines found: $errors"

echo "flashocc native stats: frames=$stats_count bev_pngs=$bev_pngs 3d_pngs=$png_3d sem_pngs=$sem_pngs color_total=$color_total min_views=$views_min"
if [[ "$fail" -ne 0 ]]; then
    echo "--- color log tail ---" >&2
    tail -n 60 "$COLOR_LOG" >&2 || true
    echo "--- semantic log tail ---" >&2
    tail -n 40 "$SEM_LOG" >&2 || true
    exit 1
fi
echo "PASS: flashocc_nuscenes_native (40 BEV PNG + 40 3D PNG + 3 MP4s, native 200x200x16@0.4m -> 400x400x16@0.4m)"
