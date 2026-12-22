#!/usr/bin/env bash
# Verifies the combined SSC-RS occupancy costmap + planner pipelines:
# pipeline_sscrs_astar.json and pipeline_sscrs_pf.json.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
LOG_DIR="/tmp/opencode"

mkdir -p "$LOG_DIR"
cd "$BUILD_DIR"

rm -rf out/sscrs_astar out/sscrs_pf

run_case() {
    local name="$1"
    local config="$2"
    local log_file="$3"
    local planner_pattern="$4"
    local out_dir="$5"

    set +e
    timeout 180 ./lidar_app --config "$config" >"$log_file" 2>&1
    local app_rc=$?
    set -e

    local png_count=0
    if [[ -d "$out_dir/trajectory" ]]; then
        png_count=$(find "$out_dir/trajectory" -maxdepth 1 -type f -name 'trajectory_*.png' | wc -l | tr -d ' ')
    fi
    local costmap_png_count=0
    if [[ -d "$out_dir/costmap" ]]; then
        costmap_png_count=$(find "$out_dir/costmap" -maxdepth 1 -type f -name 'costmap_*.png' | wc -l | tr -d ' ')
    fi

    local plan_count=0
    if [[ -f "$log_file" ]]; then
        plan_count=$(grep -c "$planner_pattern" "$log_file" || true)
    fi

    local err_count=0
    if [[ -f "$log_file" ]]; then
        err_count=$(grep -ci "\[error\]" "$log_file" || true)
    fi

    if [[ "$app_rc" -ne 0 ]]; then
        echo "FAIL: $name lidar_app exited with $app_rc (log: $log_file)" >&2
        tail -n 80 "$log_file" >&2 || true
        return 1
    fi
    if [[ "$plan_count" -eq 0 ]]; then
        echo "FAIL: $name log missing planner generated trajectory (pattern: $planner_pattern)" >&2
        tail -n 80 "$log_file" >&2 || true
        return 1
    fi
    if [[ "$png_count" -eq 0 ]]; then
        echo "FAIL: $name did not produce trajectory PNG files under $out_dir/trajectory" >&2
        tail -n 80 "$log_file" >&2 || true
        return 1
    fi
    if [[ "$costmap_png_count" -eq 0 ]]; then
        echo "FAIL: $name did not produce costmap PNG files under $out_dir/costmap" >&2
        tail -n 80 "$log_file" >&2 || true
        return 1
    fi
    if [[ "$err_count" -ne 0 ]]; then
        echo "FAIL: $name log contains $err_count error line(s)" >&2
        grep -i "\[error\]" "$log_file" | head -n 20 >&2 || true
        return 1
    fi

    echo "PASS: $name (exit=$app_rc, plan_logs=$plan_count, costmap_pngs=$costmap_png_count, trajectory_pngs=$png_count)"
}

echo "==> SSC-RS A* + costmap pipeline"
run_case "sscrs_astar" "../config/planning/pipeline_sscrs_astar.json" \
    "$LOG_DIR/verify_sscrs_astar.log" \
    "\[AStarPlanner\] Generated trajectory" \
    "out/sscrs_astar"

echo "==> SSC-RS PotentialField + costmap pipeline"
run_case "sscrs_pf" "../config/planning/pipeline_sscrs_pf.json" \
    "$LOG_DIR/verify_sscrs_pf.log" \
    "\[Planner\] Generated trajectory" \
    "out/sscrs_pf"

echo "PASS: SSC-RS planning verification completed"
