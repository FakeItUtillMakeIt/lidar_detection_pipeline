#!/usr/bin/env bash
# Build the SSC-RS DenseHead TensorRT engine from the exported ONNX model.
#
# Usage (from any directory):
#   tools/export/build_sscrs_dense_engine.sh
#
# Environment:
#   TRTEXEC  trtexec binary (default: /usr/src/tensorrt/bin/trtexec)
#
# The engine is FP32 with fixed batch/shape graphs and no custom plugins.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

ONNX_REL="assets/sscrs_assets/export/dense_head.onnx"
ENGINE_REL="assets/sscrs_assets/export/dense_head.engine"

if [[ ! -x "${TRTEXEC}" ]]; then
    echo "ERROR: trtexec not found or not executable: ${TRTEXEC}" >&2
    exit 1
fi

cd "${REPO_ROOT}"

if [[ ! -f "${ONNX_REL}" ]]; then
    echo "ERROR: ONNX model not found: ${REPO_ROOT}/${ONNX_REL}" >&2
    echo "Run tools/export/sscrs_export.py --weights <ckpt> --onnx ${ONNX_REL} first." >&2
    exit 1
fi

mkdir -p "$(dirname "${ENGINE_REL}")"
rm -f "${ENGINE_REL}"

"${TRTEXEC}" \
    --onnx="${ONNX_REL}" \
    --saveEngine="${ENGINE_REL}" \
    "$@"

if [[ ! -s "${ENGINE_REL}" ]]; then
    echo "ERROR: engine was not written: ${REPO_ROOT}/${ENGINE_REL}" >&2
    exit 1
fi

echo "Built TensorRT engine: ${REPO_ROOT}/${ENGINE_REL} ($(stat -c%s "${ENGINE_REL}") bytes)"
