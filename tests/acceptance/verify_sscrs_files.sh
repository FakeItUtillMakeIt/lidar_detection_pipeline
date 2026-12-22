#!/usr/bin/env bash
# Verifies that the SSC-RS pipeline writes occupancy PNG files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
CONFIG="${1:-../config/occupancy/pipeline_sscrs.json}"
LOG_DIR="/tmp/opencode"
LOG_FILE="$LOG_DIR/verify_sscrs_files.log"

mkdir -p "$LOG_DIR"
cd "$BUILD_DIR"

rm -rf out/occupancy

set +e
timeout 120 ./lidar_app --config "$CONFIG" >"$LOG_FILE" 2>&1
app_rc=$?
set -e

png_count=0
if [[ -d out/occupancy ]]; then
    png_count=$(find out/occupancy -maxdepth 1 -type f -name 'occupancy_*.png' | wc -l | tr -d ' ')
fi
echo "out/occupancy/occupancy_*.png count: $png_count"
if [[ -d out/occupancy ]]; then
    find out/occupancy -maxdepth 1 -type f -name 'occupancy_*.png' | sort || true
fi

if [[ "$app_rc" -ne 0 || "$png_count" -eq 0 || ! -f out/occupancy/occupancy_000000.png ]]; then
    echo "FAIL: SSC-RS pipeline did not produce expected occupancy PNG files (app exit code: $app_rc, count: $png_count)" >&2
    echo "App log tail (full log: $LOG_FILE):" >&2
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
fi

echo "PASS: SSC-RS pipeline wrote $png_count occupancy PNG file(s) to build/out/occupancy"
