#!/usr/bin/env bash
# Prepare the OccRWKV reference PyTorch environment, repo, weights and a small
# SemanticKITTI seq 08 validation subset (frames 000000-000002).
#
# Assets live under build/ (gitignored):
#   build/occrwkv_ref/OccRWKV/                 upstream checkout at pinned commit
#   build/occrwkv_ref/venv/                    dev-only reference Python env
#   build/occrwkv_ref/env_versions.txt         recorded versions/patch
#   build/occrwkv_assets/weights/occrwkv.pth   official pretrained checkpoint
#   build/occrwkv_assets/SemanticKITTI/dataset/sequences/08/{velodyne,voxels,labels}/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

REF_DIR="${REPO_ROOT}/build/occrwkv_ref"
OCCRWKV_ROOT="${REF_DIR}/OccRWKV"
VENV_DIR="${REF_DIR}/venv"
ENV_VERSIONS="${REF_DIR}/env_versions.txt"

ASSET_DIR="${REPO_ROOT}/build/occrwkv_assets"
WEIGHTS_DIR="${ASSET_DIR}/weights"
WEIGHTS_FILE="${WEIGHTS_DIR}/occrwkv.pth"
KITTI_ROOT="${ASSET_DIR}/SemanticKITTI"
SEQ08_DIR="${KITTI_ROOT}/dataset/sequences/08"

OCCRWKV_URL="https://github.com/jmwang0117/OccRWKV.git"
OCCRWKV_COMMIT="dc769eec3157dffdffe278a1f66527fac3a321c9"
# Official README OneDrive link (may require manual access / may be expired).
WEIGHTS_URL="https://connecthkuhk-my.sharepoint.com/:u:/g/personal/u3009632_connect_hku_hk/ETCUIJ7rPnFJniQYMsDsPyIBHkzirRP4c3n-eU9fcBZTaA?e=P8AkQ2"

VOXELS_ZIP_URL="https://www.semantic-kitti.org/assets/data_odometry_voxels_all.zip"
LABELS_ZIP_URL="https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
VELODYNE_ZIP_URL="https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"

log() { echo "[occrwkv-setup] $*"; }
warn() { echo "[occrwkv-setup] WARNING: $*" >&2; }
die() { echo "[occrwkv-setup] ERROR: $*" >&2; exit 1; }

mkdir -p "${REF_DIR}" "${WEIGHTS_DIR}" "${KITTI_ROOT}"

# ---------------------------------------------------------------------------
# 1. Upstream OccRWKV checkout pinned to exact commit
# ---------------------------------------------------------------------------
log "Step 1/5: preparing OccRWKV checkout at ${OCCRWKV_COMMIT}"
if [[ ! -d "${OCCRWKV_ROOT}/.git" ]]; then
    git clone "${OCCRWKV_URL}" "${OCCRWKV_ROOT}"
fi
CURRENT_HEAD="$(git -C "${OCCRWKV_ROOT}" rev-parse HEAD)"
if [[ "${CURRENT_HEAD}" != "${OCCRWKV_COMMIT}" ]]; then
    log "OccRWKV HEAD is ${CURRENT_HEAD}, checking out ${OCCRWKV_COMMIT}"
    git -C "${OCCRWKV_ROOT}" checkout --detach "${OCCRWKV_COMMIT}"
fi
CURRENT_HEAD="$(git -C "${OCCRWKV_ROOT}" rev-parse HEAD)"
[[ "${CURRENT_HEAD}" == "${OCCRWKV_COMMIT}" ]] || \
    die "OccRWKV HEAD mismatch: got ${CURRENT_HEAD}, expected ${OCCRWKV_COMMIT}"
log "OccRWKV HEAD verified: ${CURRENT_HEAD}"

# ---------------------------------------------------------------------------
# 2. Python reference venv
#    Upstream PyTorch 2.1 + spconv cu120 cannot run on RTX 5060 (sm_120).
#    Use the host's torch 2.11+cu128 via --system-site-packages, with
#    spconv-cu126 wheel + torch-scatter cu128 wheel built for torch 2.11.
# ---------------------------------------------------------------------------
log "Step 2/5: preparing reference venv at ${VENV_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi
VENV_PY="${VENV_DIR}/bin/python"
VENV_PIP="${VENV_DIR}/bin/pip"

"${VENV_PY}" -c "import torch" >/dev/null 2>&1 || \
    die "torch is not importable in the venv; expected host PyTorch cu128 via --system-site-packages"

if ! "${VENV_PY}" -c "import spconv.pytorch" >/dev/null 2>&1; then
    "${VENV_PIP}" install "spconv-cu126==2.3.8"
fi

if ! "${VENV_PY}" -c "import torch_scatter" >/dev/null 2>&1; then
    TORCH_VER="$("${VENV_PY}" -c 'import torch; print(torch.__version__)')"
    "${VENV_PIP}" install "torch-scatter==2.1.2" \
        -f "https://data.pyg.org/whl/torch-${TORCH_VER}.html"
fi

if ! "${VENV_PY}" -c "import dropblock, tensorboardX, imageio" >/dev/null 2>&1; then
    "${VENV_PIP}" install "dropblock==0.3.0" "tensorboardX==2.6.5" "imageio"
fi

if ! "${VENV_PY}" -c "import yaml, numpy, tqdm, thop" >/dev/null 2>&1; then
    "${VENV_PIP}" install "pyyaml" "numpy" "tqdm" "thop"
fi

# CUDA 12.6 nvcc cannot emit sm_120 code. Build the WKV extension as compute_90
# PTX and let the NVIDIA driver JIT it for sm_120. sitecustomize makes sure the
# venv always uses the same arch list so torch.utils.cpp_extension reuses the
# compiled extension cache even when called without extra environment vars.
SITE_DIR="$("${VENV_PY}" -c 'import site; print(site.getsitepackages()[0])')"
cat > "${SITE_DIR}/sitecustomize.py" <<'PYEOF'
import os
# CUDA 12.6 nvcc cannot target sm_120; emit compute_90 PTX for driver JIT.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0+PTX")
PYEOF

# ---------------------------------------------------------------------------
# 3. Adapt hardcoded CUDA extension paths in networks/vrwkv.py (path only)
# ---------------------------------------------------------------------------
log "Step 3/5: patching networks/vrwkv.py CUDA source paths"
"${VENV_PY}" - "${OCCRWKV_ROOT}/networks/vrwkv.py" <<'PYEOF'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = (
    'wkv_cuda = load(name="wkv", sources='
    '["/home/jmwang/OccRWKV/networks/cuda/wkv_op.cpp", '
    '"/home/jmwang/OccRWKV/networks/cuda/wkv_cuda.cu"],'
)
new = (
    '_OCCRWKV_ROOT = os.environ.get("OCCRWKV_ROOT", '
    'os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n'
    'wkv_cuda = load(name="wkv", sources=[os.path.join(_OCCRWKV_ROOT, '
    '"networks/cuda/wkv_op.cpp"), os.path.join(_OCCRWKV_ROOT, '
    '"networks/cuda/wkv_cuda.cu")],'
)
if old in text:
    path.write_text(text.replace(old, new, 1))
    print("patched vrwkv.py CUDA paths to $OCCRWKV_ROOT/networks/cuda/...")
elif new in text:
    print("vrwkv.py CUDA paths already patched")
else:
    raise SystemExit("unexpected vrwkv.py contents: CUDA source path pattern not found")
PYEOF

# ---------------------------------------------------------------------------
# 4. Pretrained weights (official README OneDrive link)
# ---------------------------------------------------------------------------
log "Step 4/5: preparing pretrained weights at ${WEIGHTS_FILE}"
validate_checkpoint() {
    local ckpt="$1"
    "${VENV_PY}" - "${ckpt}" <<'PYEOF'
import sys
import torch
path = sys.argv[1]
try:
    obj = torch.load(path, map_location="cpu", weights_only=False)
except TypeError:
    obj = torch.load(path, map_location="cpu")
if not isinstance(obj, dict) or not obj:
    raise SystemExit("checkpoint is not a non-empty dict")
print("checkpoint loaded successfully; top-level keys:", list(obj.keys())[:10])
PYEOF
}

if [[ -s "${WEIGHTS_FILE}" ]]; then
    log "pretrained weights already present; validating"
    validate_checkpoint "${WEIGHTS_FILE}" || \
        die "existing weights file is not a valid torch checkpoint: ${WEIGHTS_FILE}"
else
    TMP_WEIGHTS="${WEIGHTS_FILE}.part"
    rm -f "${TMP_WEIGHTS}"
    log "attempting official OneDrive download: ${WEIGHTS_URL}"
    if curl -fsSL --retry 2 --retry-delay 2 --connect-timeout 20 --max-time 300 \
        -A "Mozilla/5.0" -o "${TMP_WEIGHTS}" "${WEIGHTS_URL}"; then
        if validate_checkpoint "${TMP_WEIGHTS}"; then
            mv "${TMP_WEIGHTS}" "${WEIGHTS_FILE}"
            log "downloaded and validated ${WEIGHTS_FILE}"
        else
            rm -f "${TMP_WEIGHTS}"
            warn "downloaded file is not a valid torch checkpoint; removed it"
        fi
    else
        rm -f "${TMP_WEIGHTS}"
        warn "automatic weights download failed (official OneDrive link may be expired or require manual access)"
        warn "place official occrwkv.pth at ${WEIGHTS_FILE} manually, then re-run this script"
    fi
fi

# ---------------------------------------------------------------------------
# 5. SemanticKITTI seq 08 subset (frames 000000-000002)
#    Uses HTTP range reads of the official ZIP central directories so only the
#    needed entries are downloaded instead of multi-GB archives.
# ---------------------------------------------------------------------------
log "Step 5/5: extracting SemanticKITTI seq 08 frames 000000-000002"
"${VENV_PY}" - "${KITTI_ROOT}" <<'PYEOF'
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

asset_root = Path(sys.argv[1])
frames = ("000000", "000001", "000002")
jobs = [
    (
        "https://www.semantic-kitti.org/assets/data_odometry_voxels_all.zip",
        [
            f"dataset/sequences/08/voxels/{frame}.{suffix}"
            for frame in frames
            for suffix in ("bin", "label", "invalid", "occluded")
        ],
    ),
    (
        "https://www.semantic-kitti.org/assets/data_odometry_labels.zip",
        [f"dataset/sequences/08/labels/{frame}.label" for frame in frames],
    ),
    (
        "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip",
        [f"dataset/sequences/08/velodyne/{frame}.bin" for frame in frames],
    ),
]


class HttpRangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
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
                    raise IOError(f"short range read: {len(data)} != {end - self.pos + 1}")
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
        buf[:len(data)] = data
        return len(data)


for url, entry_names in jobs:
    pending = [
        name
        for name in entry_names
        if not (asset_root / name).is_file() or (asset_root / name).stat().st_size == 0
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

# Upstream validation loader also expects labels/{frame}.label and multi-scale
# voxel label/invalid files. Generate them with the upstream helper if missing.
DERIVED_MISSING=0
for frame in 000000 000001 000002; do
    for suffix in label_1_2 invalid_1_2 label_1_4 invalid_1_4 label_1_8 invalid_1_8; do
        if [[ ! -s "${SEQ08_DIR}/voxels/${frame}.${suffix}" ]]; then
            DERIVED_MISSING=1
        fi
    done
done
if [[ "${DERIVED_MISSING}" -eq 1 ]]; then
    log "generating upstream multi-scale voxel labels (label_downsample.py)"
    (cd "${OCCRWKV_ROOT}" && PYTHONPATH="${OCCRWKV_ROOT}" "${VENV_PY}" \
        datasets/label_downsample.py --dset_root "${KITTI_ROOT}")
fi

# ---------------------------------------------------------------------------
# 6. Smoke test reference model dependencies / custom CUDA WKV extension
# ---------------------------------------------------------------------------
log "running reference CUDA smoke test (spconv + WKV extension)"
(cd "${OCCRWKV_ROOT}" && OCCRWKV_ROOT="${OCCRWKV_ROOT}" "${VENV_PY}" - <<'PYEOF'
import torch
import spconv.pytorch as spconv
import networks.vrwkv as vrwkv

assert torch.cuda.is_available(), "CUDA is required for the reference environment"
coords = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.int32, device="cuda")
feats = torch.randn(2, 8, device="cuda")
conv = spconv.SubMConv3d(8, 8, 3, bias=False, indice_key="smoke").cuda()
out = conv(spconv.SparseConvTensor(feats, coords, [8, 8, 8], 1))
assert out.features.shape == (2, 8), out.features.shape

B, T, C = 1, 16, 64
torch.manual_seed(0)
w = torch.randn(C, device="cuda") * 0.1
u = torch.randn(C, device="cuda") * 0.1
k = torch.randn(B, T, C, device="cuda")
v = torch.randn(B, T, C, device="cuda")
y = vrwkv.WKV.apply(B, T, C, w, u, k, v)
torch.cuda.synchronize()
assert y.shape == (B, T, C) and torch.isfinite(y).all()
print("smoke test PASSED: spconv + WKV CUDA extension executable on this GPU")
PYEOF
)

# ---------------------------------------------------------------------------
# 7. Record environment versions + vrwkv patch
# ---------------------------------------------------------------------------
{
    echo "# OccRWKV reference environment (generated $(date -u +%Y-%m-%dT%H:%M:%SZ))"
    echo "occrwkv_commit: ${OCCRWKV_COMMIT}"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null || echo unavailable)"
    echo "base_python3: $(command -v python3)"
    echo "venv_python: ${VENV_PY}"
    echo "python_version: $("${VENV_PY}" --version 2>&1)"
    echo "torch: $("${VENV_PY}" -c 'import torch; print(torch.__version__)' 2>&1 || echo missing)"
    echo "torch_cuda_build: $("${VENV_PY}" -c 'import torch; print(torch.version.cuda)' 2>&1 || echo missing)"
    echo "torch_cuda_available: $("${VENV_PY}" -c 'import torch; print(torch.cuda.is_available())' 2>&1 || echo missing)"
    echo "torch_device_capability: $("${VENV_PY}" -c 'import torch; print(torch.cuda.get_device_capability())' 2>&1 || echo missing)"
    echo "nvcc: $(/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1 || echo unavailable)"
    echo "spconv: $("${VENV_PY}" -c 'import spconv; print(getattr(spconv, "__version__", "unknown"))' 2>&1 || echo missing)"
    echo "torch_scatter: $("${VENV_PY}" -c 'import torch_scatter; print(torch_scatter.__version__)' 2>&1 || echo missing)"
    echo "dropblock: $("${VENV_PY}" -c 'import dropblock; print(getattr(dropblock, "__version__", "unknown"))' 2>&1 || echo missing)"
    echo "tensorboardX: $("${VENV_PY}" -c 'import tensorboardX; print(tensorboardX.__version__)' 2>&1 || echo missing)"
    echo "numpy: $("${VENV_PY}" -c 'import numpy; print(numpy.__version__)' 2>&1 || echo missing)"
    if [[ -s "${WEIGHTS_FILE}" ]]; then
        echo "weights_status: present (${WEIGHTS_FILE})"
    else
        echo "weights_status: MISSING (${WEIGHTS_FILE})"
    fi
    echo "env_notes:"
    echo "  - Upstream PyTorch 2.1 + spconv cu120 was not used because RTX 5060 is sm_120."
    echo "  - Reference venv uses --system-site-packages torch 2.11.0+cu128, spconv-cu126 2.3.8, torch-scatter 2.1.2+pt211cu128."
    echo "  - System nvcc is CUDA 12.6 (supports up to compute_90, not compute_120). Venv sitecustomize.py sets TORCH_CUDA_ARCH_LIST=9.0+PTX so the WKV CUDA extension is built with compute_90 PTX and driver-JITed on sm_120."
    echo "  - Existing build/CMakeCache.txt uses /usr/local/cuda-12.6/bin/nvcc and CMAKE_CUDA_ARCHITECTURES=86; CMake 3.22 emits compute_86 PTX alongside sm_86, so a minimal CUDA target JIT-runs on sm_120 (verified). Fresh CMakeLists configure defaults to missing /usr/local/cuda-13.1/bin/nvcc; Task 4 must unify CUDA compiler/target arch."
    echo "  - mmcv-full/mmcls from upstream README are not installed because code at the pinned commit does not import them."
    echo "  - Weights source: official README OneDrive link (${WEIGHTS_URL}); download returned HTTP 404 / access denied at setup time."
    echo ""
    echo "## vrwkv.py path patch (git diff, path adaptation only)"
    git -C "${OCCRWKV_ROOT}" diff -- networks/vrwkv.py
} > "${ENV_VERSIONS}"
log "recorded environment details in ${ENV_VERSIONS}"

# ---------------------------------------------------------------------------
# 8. Final asset verification
# ---------------------------------------------------------------------------
log "running asset verification"
python3 "${REPO_ROOT}/tools/occrwkv_reference/verify_assets.py"
