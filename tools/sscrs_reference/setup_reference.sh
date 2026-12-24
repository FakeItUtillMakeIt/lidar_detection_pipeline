#!/usr/bin/env bash
# Prepare the SSC-RS reference PyTorch environment, pinned upstream repo,
# official checkpoint and a small SemanticKITTI seq 08 validation subset
# (frames 000000-000002).
#
# Assets live under external/ and assets/ (gitignored):
#   external/sscrs_ref/SSC-RS/                              upstream checkout at pinned commit
#   external/sscrs_ref/venv/                                dev-only reference Python env (symlink or venv)
#   external/sscrs_ref/env_versions.txt                     recorded versions/patch
#   assets/sscrs_assets/weights/weights_epoch_035.pth     official checkpoint
#   assets/sscrs_assets/SemanticKITTI/dataset/sequences/08/{velodyne,voxels,labels}/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

REF_DIR="${REPO_ROOT}/external/sscrs_ref"
SSCRS_ROOT="${REF_DIR}/SSC-RS"
VENV_DIR="${REF_DIR}/venv"
ENV_VERSIONS="${REF_DIR}/env_versions.txt"

OCCRWKV_VENV="${REPO_ROOT}/external/occrwkv_ref/venv"
OCCRWKV_SEQ08="${REPO_ROOT}/assets/occrwkv_assets/SemanticKITTI/dataset/sequences/08"

ASSET_DIR="${REPO_ROOT}/assets/sscrs_assets"
WEIGHTS_DIR="${ASSET_DIR}/weights"
WEIGHTS_FILE="${WEIGHTS_DIR}/weights_epoch_035.pth"
KITTI_ROOT="${ASSET_DIR}/SemanticKITTI"
SEQ08_DIR="${KITTI_ROOT}/dataset/sequences/08"

SSCRS_URL="https://github.com/Jieqianyu/SSC-RS.git"
SSCRS_COMMIT="d60d5c4d938a128260a60865291faf82f8fb7c74"
WEIGHTS_URL="https://drive.usercontent.google.com/download?id=1-b3O7QS6hBQIGFTO-7qSG7Zb9kbQuxdO&export=download&confirm=t"
WEIGHTS_SIZE=276831505

VOXELS_ZIP_URL="https://www.semantic-kitti.org/assets/data_odometry_voxels_all.zip"
LABELS_ZIP_URL="https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
VELODYNE_ZIP_URL="https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"

log() { echo "[sscrs-setup] $*"; }
warn() { echo "[sscrs-setup] WARNING: $*" >&2; }
die() { echo "[sscrs-setup] ERROR: $*" >&2; exit 1; }

mkdir -p "${REF_DIR}" "${WEIGHTS_DIR}" "${KITTI_ROOT}"

# ---------------------------------------------------------------------------
# 1. Upstream SSC-RS checkout pinned to exact commit + spconv2 import patch
# ---------------------------------------------------------------------------
log "Step 1/5: preparing SSC-RS checkout at ${SSCRS_COMMIT}"
if [[ ! -d "${SSCRS_ROOT}/.git" ]]; then
    if [[ -e "${SSCRS_ROOT}" && -n "$(ls -A "${SSCRS_ROOT}" 2>/dev/null)" ]]; then
        die "${SSCRS_ROOT} exists but is not a git checkout; remove it or fix the directory"
    fi
    git clone "${SSCRS_URL}" "${SSCRS_ROOT}"
fi
CURRENT_HEAD="$(git -C "${SSCRS_ROOT}" rev-parse HEAD)"
if [[ "${CURRENT_HEAD}" != "${SSCRS_COMMIT}" ]]; then
    log "SSC-RS HEAD is ${CURRENT_HEAD}, checking out ${SSCRS_COMMIT}"
    git -C "${SSCRS_ROOT}" checkout -f --detach "${SSCRS_COMMIT}"
fi
CURRENT_HEAD="$(git -C "${SSCRS_ROOT}" rev-parse HEAD)"
[[ "${CURRENT_HEAD}" == "${SSCRS_COMMIT}" ]] || \
    die "SSC-RS HEAD mismatch: got ${CURRENT_HEAD}, expected ${SSCRS_COMMIT}"
log "SSC-RS HEAD verified: ${CURRENT_HEAD}"

log "patching networks/semantic_segmentation.py to use spconv.pytorch"
python3 - "${SSCRS_ROOT}/networks/semantic_segmentation.py" <<'PYEOF'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
new_import = "import spconv.pytorch as spconv"
if new_import in text:
    print("networks/semantic_segmentation.py already uses spconv.pytorch")
elif re.search(r"(?m)^import spconv[ \t]*$", text):
    patched = re.sub(
        r"(?m)^import spconv[ \t]*$", new_import, text, count=1
    )
    path.write_text(patched)
    print("patched 'import spconv' -> 'import spconv.pytorch as spconv'")
else:
    raise SystemExit(
        "unexpected networks/semantic_segmentation.py contents: "
        "neither 'import spconv' nor patched import found"
    )
PYEOF

# ---------------------------------------------------------------------------
# 2. Python reference venv (reuse OccRWKV reference venv when available)
# ---------------------------------------------------------------------------
log "Step 2/5: preparing reference venv at ${VENV_DIR}"
if [[ -x "${VENV_DIR}/bin/python" ]]; then
    log "reference venv already available: ${VENV_DIR}"
elif [[ -x "${OCCRWKV_VENV}/bin/python" ]]; then
    if [[ -d "${VENV_DIR}" && ! -L "${VENV_DIR}" ]]; then
        rmdir "${VENV_DIR}" 2>/dev/null || \
            die "${VENV_DIR} exists as a non-empty directory without bin/python"
    fi
    ln -sfn "${OCCRWKV_VENV}" "${VENV_DIR}"
    log "symlinked ${VENV_DIR} -> ${OCCRWKV_VENV}"
else
    if [[ -L "${VENV_DIR}" ]]; then
        rm -f "${VENV_DIR}"
    fi
    python3 -m venv --system-site-packages "${VENV_DIR}"
    VENV_PIP="${VENV_DIR}/bin/pip"
    "${VENV_DIR}/bin/python" -c "import torch" >/dev/null 2>&1 || \
        die "torch is not importable in the venv; expected host PyTorch via --system-site-packages"
    if ! "${VENV_DIR}/bin/python" -c "import spconv.pytorch" >/dev/null 2>&1; then
        "${VENV_PIP}" install "spconv-cu126==2.3.8"
    fi
    if ! "${VENV_DIR}/bin/python" -c "import torch_scatter" >/dev/null 2>&1; then
        TORCH_VER="$("${VENV_DIR}/bin/python" -c 'import torch; print(torch.__version__)')"
        "${VENV_PIP}" install "torch-scatter==2.1.2" \
            -f "https://data.pyg.org/whl/torch-${TORCH_VER}.html"
    fi
    if ! "${VENV_DIR}/bin/python" \
        -c "import yaml, dropblock, tensorboardX, imageio, tqdm, thop" >/dev/null 2>&1; then
        "${VENV_PIP}" install "pyyaml" "dropblock==0.3.0" "tensorboardX==2.6.5" \
            "imageio" "tqdm" "thop"
    fi
fi

VENV_PY="${VENV_DIR}/bin/python"
[[ -x "${VENV_PY}" ]] || die "reference venv python missing: ${VENV_PY}"

{
    echo "# SSC-RS reference environment (generated $(date -u +%Y-%m-%dT%H:%M:%SZ))"
    echo "sscrs_commit: ${SSCRS_COMMIT}"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null || echo unavailable)"
    echo "base_python3: $(command -v python3)"
    echo "venv_dir: ${VENV_DIR}"
    echo "venv_target: $(readlink -f "${VENV_DIR}" 2>/dev/null || echo "${VENV_DIR}")"
    echo "venv_python: ${VENV_PY}"
    echo "python_version: $("${VENV_PY}" --version 2>&1)"
    echo "torch: $("${VENV_PY}" -c 'import torch; print(torch.__version__)' 2>&1 || echo missing)"
    echo "spconv: $("${VENV_PY}" -c 'import spconv; print(getattr(spconv, "__version__", "unknown"))' 2>&1 || echo missing)"
    echo "torch_scatter: $("${VENV_PY}" -c 'import torch_scatter; print(torch_scatter.__version__)' 2>&1 || echo missing)"
    echo "yaml: $("${VENV_PY}" -c 'import yaml; print(yaml.__version__)' 2>&1 || echo missing)"
    echo "dropblock: $("${VENV_PY}" -c 'import dropblock; print(getattr(dropblock, "__version__", "unknown"))' 2>&1 || echo missing)"
    echo "tensorboardX: $("${VENV_PY}" -c 'import tensorboardX; print(tensorboardX.__version__)' 2>&1 || echo missing)"
    echo "imageio: $("${VENV_PY}" -c 'import imageio; print(imageio.__version__)' 2>&1 || echo missing)"
    echo ""
    echo "## networks/semantic_segmentation.py patch (git diff)"
    git -C "${SSCRS_ROOT}" diff -- networks/semantic_segmentation.py
} > "${ENV_VERSIONS}"
log "recorded environment details in ${ENV_VERSIONS}"

# ---------------------------------------------------------------------------
# 3. SemanticKITTI seq 08 subset (frames 000000-000002)
# ---------------------------------------------------------------------------
log "Step 3/5: preparing SemanticKITTI seq 08 frames 000000-000002"
seq08_complete() {
    local frame suffix
    for frame in 000000 000001 000002; do
        [[ -s "${SEQ08_DIR}/velodyne/${frame}.bin" ]] || return 1
        for suffix in bin label invalid label_1_2 invalid_1_2 label_1_4 invalid_1_4 label_1_8 invalid_1_8; do
            [[ -s "${SEQ08_DIR}/voxels/${frame}.${suffix}" ]] || return 1
        done
        [[ -s "${SEQ08_DIR}/labels/${frame}.label" ]] || return 1
    done
    return 0
}

if seq08_complete; then
    log "SemanticKITTI seq 08 subset already present; keeping existing files"
elif [[ -d "${OCCRWKV_SEQ08}" ]]; then
    mkdir -p "$(dirname "${SEQ08_DIR}")"
    if [[ -d "${SEQ08_DIR}" ]]; then
        cp -a --reflink=auto "${OCCRWKV_SEQ08}/." "${SEQ08_DIR}/"
    else
        cp -a --reflink=auto "${OCCRWKV_SEQ08}" "${SEQ08_DIR}"
    fi
    log "copied prepared seq 08 subset from ${OCCRWKV_SEQ08}"
else
    log "prepared subset not found; extracting official SemanticKITTI zips (frames 000000-000002)"
    "${VENV_PY}" - "${KITTI_ROOT}" "${VOXELS_ZIP_URL}" "${LABELS_ZIP_URL}" "${VELODYNE_ZIP_URL}" <<'PYEOF'
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

asset_root = Path(sys.argv[1])
voxels_url, labels_url, velodyne_url = sys.argv[2:5]
frames = ("000000", "000001", "000002")
jobs = [
    (
        voxels_url,
        [
            f"dataset/sequences/08/voxels/{frame}.{suffix}"
            for frame in frames
            for suffix in ("bin", "label", "invalid", "occluded")
        ],
    ),
    (
        labels_url,
        [f"dataset/sequences/08/labels/{frame}.label" for frame in frames],
    ),
    (
        velodyne_url,
        [f"dataset/sequences/08/velodyne/{frame}.bin" for frame in frames],
    ),
]


class HttpRangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        if size <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + size, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={
                        "Range": f"bytes={self.pos}-{end}",
                        "User-Agent": "Mozilla/5.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data = resp.read()
                if len(data) != end - self.pos + 1:
                    raise IOError(
                        f"short range read: {len(data)} != {end - self.pos + 1}"
                    )
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  range read retry {attempt + 1}/5: {exc}", flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f"failed range read from {self.url}")
        self.pos += len(data)
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


for url, entry_names in jobs:
    pending = [
        name
        for name in entry_names
        if not (asset_root / name).is_file()
        or (asset_root / name).stat().st_size == 0
    ]
    print(f"  {url}: extracting {len(pending)}/{len(entry_names)} entries", flush=True)
    if not pending:
        continue
    reader = io.BufferedReader(HttpRangeReader(url), buffer_size=1048576)
    archive = zipfile.ZipFile(reader)
    for name in pending:
        out_path = asset_root / name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(archive.read(name))
        print(f"    wrote {out_path} ({out_path.stat().st_size} bytes)", flush=True)
PYEOF
fi

# Generate multi-scale voxel labels/invalid masks with upstream helper if any
# derived file is missing.
DERIVED_MISSING=0
for frame in 000000 000001 000002; do
    for suffix in label_1_2 invalid_1_2 label_1_4 invalid_1_4 label_1_8 invalid_1_8; do
        if [[ ! -s "${SEQ08_DIR}/voxels/${frame}.${suffix}" ]]; then
            DERIVED_MISSING=1
        fi
    done
done
if [[ "${DERIVED_MISSING}" -eq 1 ]]; then
    log "generating multi-scale voxel labels via datasets/label_downsample.py"
    (cd "${SSCRS_ROOT}" && PYTHONPATH="${SSCRS_ROOT}" "${VENV_PY}" \
        datasets/label_downsample.py --dset_root "${KITTI_ROOT}")
fi

# ---------------------------------------------------------------------------
# 4. Official pretrained weights
# ---------------------------------------------------------------------------
log "Step 4/5: preparing pretrained weights at ${WEIGHTS_FILE}"
validate_weights() {
    local ckpt="$1"
    "${VENV_PY}" - "${ckpt}" "${WEIGHTS_SIZE}" <<'PYEOF'
import os
import sys
import torch

path = sys.argv[1]
expected_size = int(sys.argv[2])
actual_size = os.path.getsize(path)
if actual_size != expected_size:
    raise SystemExit(
        f"weights size mismatch: got {actual_size}, expected {expected_size}"
    )
obj = torch.load(path, map_location="cpu", weights_only=False)
if not isinstance(obj, dict) or not obj:
    raise SystemExit("checkpoint is not a non-empty dict")
if "model" not in obj or "config_dict" not in obj:
    raise SystemExit(
        f"checkpoint missing model/config_dict keys: {list(obj.keys())[:10]}"
    )
print("checkpoint validated:", path)
PYEOF
}

if [[ -s "${WEIGHTS_FILE}" ]] && validate_weights "${WEIGHTS_FILE}"; then
    log "official weights already present and valid; skipping download"
else
    TMP_WEIGHTS="${WEIGHTS_FILE}.part"
    rm -f "${TMP_WEIGHTS}"
    log "downloading official weights: ${WEIGHTS_URL}"
    curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 \
        -o "${TMP_WEIGHTS}" "${WEIGHTS_URL}" || {
        rm -f "${TMP_WEIGHTS}"
        die "failed to download weights from ${WEIGHTS_URL}"
    }
    validate_weights "${TMP_WEIGHTS}" || {
        rm -f "${TMP_WEIGHTS}"
        die "downloaded weights failed validation"
    }
    mv -f "${TMP_WEIGHTS}" "${WEIGHTS_FILE}"
    log "downloaded and validated ${WEIGHTS_FILE}"
fi

# ---------------------------------------------------------------------------
# 5. Final asset verification
# ---------------------------------------------------------------------------
log "Step 5/5: running asset verification"
python3 "${REPO_ROOT}/tools/sscrs_reference/verify_assets.py"
