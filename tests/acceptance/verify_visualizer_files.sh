#!/usr/bin/env bash
# Verifies that BEV/trajectory visualizer nodes write PNG files even when
# DISPLAY is set (i.e. when a GUI window could be shown).
set -euo pipefail

CONFIG="${1:-../config/planning/pipeline_astar.json}"
BUILD_DIR="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)/build"
cd "$BUILD_DIR"

rm -rf out/bev_astar out/trajectory_astar

./lidar_app --config "$CONFIG" >/tmp/opencode/visualizer_check.log 2>&1

bev_count=$(find out/bev_astar -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)
traj_count=$(find out/trajectory_astar -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)

echo "bev_astar pngs:        $bev_count"
echo "trajectory_astar pngs: $traj_count"

if [[ "$bev_count" -eq 0 || "$traj_count" -eq 0 ]]; then
    echo "FAIL: visualizer image files were not written" >&2
    exit 1
fi

echo "PASS: visualizer image files were written"
