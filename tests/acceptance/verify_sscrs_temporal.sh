#!/usr/bin/env bash
# Verifies the SSC-RS temporal occupancy map pipeline on data/test_1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
CONFIG="${1:-../config/occupancy/pipeline_sscrs_temporal.json}"
LOG_DIR="/tmp/opencode"
LOG_FILE="$LOG_DIR/verify_sscrs_temporal.log"
STATS_FILE="$LOG_DIR/verify_sscrs_temporal_stats.log"

mkdir -p "$LOG_DIR"
cd "$BUILD_DIR"

rm -rf out/temporal_map
rm -f "$STATS_FILE"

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
if [[ -d out/temporal_map ]]; then
    png_count=$(find out/temporal_map -maxdepth 1 -type f -name 'temporal_map_*.png' | wc -l | tr -d ' ')
fi
if [[ "$png_count" -ne 108 ]]; then
    fail_msg "expected 108 temporal_map PNGs, got $png_count"
fi
for f in out/temporal_map/temporal_map_000000.png out/temporal_map/temporal_map_000050.png out/temporal_map/temporal_map_000107.png; do
    if [[ ! -f "$f" ]]; then
        fail_msg "missing representative frame PNG: $f"
    fi
done

grep -F '[TemporalOccupancyMapNode] frame_id=' "$LOG_FILE" >"$STATS_FILE" || true
stats_count=$(wc -l <"$STATS_FILE" | tr -d ' ')
degraded_count=$(grep -c 'degraded=1' "$STATS_FILE" || true)
retained_frames=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^retained_occupied=/){split($i,a,"="); if(a[2]+0>0) c++}}} END{print c+0}' "$STATS_FILE")

first_xy=$(awk 'NR==1{for(i=1;i<=NF;i++){if($i ~ /^ego_x=/){x=substr($i,7)} if($i ~ /^ego_y=/){y=substr($i,7)}} print x, y}' "$STATS_FILE")
last_xy=$(awk 'END{for(i=1;i<=NF;i++){if($i ~ /^ego_x=/){x=substr($i,7)} if($i ~ /^ego_y=/){y=substr($i,7)}} print x, y}' "$STATS_FILE")
displacement=$(awk -v f="$first_xy" -v l="$last_xy" 'BEGIN{split(f,a," "); split(l,b," "); if(a[1]=="" || b[1]==""){print "0"; exit} dx=b[1]-a[1]; dy=b[2]-a[2]; printf "%.3f", sqrt(dx*dx+dy*dy)}')
elapsed_s=$(awk -v s="$start_ns" -v e="$end_ns" 'BEGIN{printf "%.3f", (e-s)/1e9}')
fps=$(awk -v n="$stats_count" -v t="$elapsed_s" 'BEGIN{if(t>0) printf "%.2f", n/t; else print "0"}')
mean_update_ms=$(awk '{for(i=1;i<=NF;i++){if($i ~ /^update_ms=/){split($i,a,"="); sum+=a[2]; c++}}} END{if(c>0) printf "%.2f", sum/c; else print "0"}' "$STATS_FILE")

if [[ "$stats_count" -ne 108 ]]; then
    fail_msg "expected 108 temporal map stats lines, got $stats_count"
fi
if [[ "$degraded_count" -gt 10 ]]; then
    fail_msg "degraded pose frames $degraded_count > 10 (<=10%)"
fi
if ! awk -v d="$displacement" 'BEGIN{exit !(d >= 1.0)}'; then
    fail_msg "ego displacement $displacement m < 1.0 m"
fi
if [[ "$retained_frames" -lt 50 ]]; then
    fail_msg "frames with retained_occupied > 0: $retained_frames < 50"
fi
if ! awk -v f="$fps" 'BEGIN{exit !(f >= 5.0)}'; then
    fail_msg "end-to-end FPS $fps < 5.0"
fi

unique_hashes=0
if [[ -f out/temporal_map/temporal_map_000000.png && -f out/temporal_map/temporal_map_000050.png && -f out/temporal_map/temporal_map_000107.png ]]; then
    unique_hashes=$(md5sum out/temporal_map/temporal_map_000000.png out/temporal_map/temporal_map_000050.png out/temporal_map/temporal_map_000107.png | awk '{print $1}' | sort -u | wc -l | tr -d ' ')
    if [[ "$unique_hashes" -ne 3 ]]; then
        fail_msg "representative frame PNG hashes are not distinct (unique=$unique_hashes)"
    fi
else
    fail_msg "representative frame PNGs missing for hash check"
fi

echo "temporal pipeline stats: frames=$stats_count pngs=$png_count degraded=$degraded_count displacement=${displacement}m retained_frames=$retained_frames mean_update_ms=$mean_update_ms elapsed=${elapsed_s}s fps=$fps unique_png_hashes=$unique_hashes"

if [[ "$fail" -ne 0 ]]; then
    echo "App log tail (full log: $LOG_FILE):" >&2
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
fi

echo "PASS: sscrs_temporal (frames=$stats_count, pngs=$png_count, degraded=$degraded_count, displacement=${displacement}m, retained_frames=$retained_frames, mean_update_ms=$mean_update_ms, fps=$fps)"
