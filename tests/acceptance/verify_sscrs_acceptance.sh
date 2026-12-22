#!/usr/bin/env bash
# Final acceptance verification for SSC-RS: unit tests, benchmark FPS, and
# pipeline/visualizer PNG generation regression checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
MIN_FPS="${SSCRS_MIN_FPS:-10}"
BENCH_LOG="/tmp/opencode/sscrs_benchmark.log"

mkdir -p /tmp/opencode

# 1. Unit/integration tests (existing SSC-RS + temporal map test suite).
echo "==> ctest SSC-RS + temporal suite"
ctest --test-dir "$BUILD_DIR" \
    -R "sscrs|occupancy|preprocess|sparse|weights|semantic|dense|planner|temporal|lidar_odometry|pose_estimator|camera_color" \
    --output-on-failure

# 2. Benchmark stage timings and FPS threshold.
echo "==> sscrs_benchmark"
if [[ ! -x "$BUILD_DIR/sscrs_benchmark" ]]; then
    echo "FAIL: $BUILD_DIR/sscrs_benchmark not found or not executable" >&2
    exit 1
fi

(
    cd "$BUILD_DIR"
    ./sscrs_benchmark
) 2>&1 | tee "$BENCH_LOG"

fps="$(awk -F': *' '/^FPS:[[:space:]]/ { print $2; exit }' "$BENCH_LOG")"
if [[ -z "$fps" ]]; then
    echo "FAIL: could not parse FPS from benchmark output" >&2
    exit 1
fi

if ! awk -v fps="$fps" -v min="$MIN_FPS" 'BEGIN { exit !(fps + 0 >= min + 0) }'; then
    echo "FAIL: benchmark FPS $fps < required $MIN_FPS" >&2
    exit 1
fi
echo "PASS: benchmark FPS $fps >= $MIN_FPS"

# 3. SSC-RS pipeline writes occupancy PNGs.
echo "==> verify_sscrs_files"
(
    cd "$REPO_ROOT"
    bash tests/acceptance/verify_sscrs_files.sh
)
echo "PASS: verify_sscrs_files"

# 4. Existing detection/visualizer pipeline regression.
echo "==> verify_visualizer_files"
(
    cd "$REPO_ROOT"
    bash tests/acceptance/verify_visualizer_files.sh
)
echo "PASS: verify_visualizer_files"

# 5. Temporal occupancy map integration check.
echo "==> verify_sscrs_temporal"
(
    cd "$REPO_ROOT"
    bash tests/acceptance/verify_sscrs_temporal.sh
)
echo "PASS: verify_sscrs_temporal"

# 6. Camera-colored temporal occupancy map + MP4 check.
echo "==> verify_sscrs_temporal_color"
(
    cd "$REPO_ROOT"
    bash tests/acceptance/verify_sscrs_temporal_color.sh
)
echo "PASS: verify_sscrs_temporal_color"

echo "PASS: all SSC-RS acceptance checks passed"
