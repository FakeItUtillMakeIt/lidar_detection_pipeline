#!/usr/bin/env python3
"""Verify SSC-RS reference environment and external assets.

Returns 0 if every required asset/tool is present and usable, otherwise prints
each failing item and returns 1.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REPO_ROOT / "external" / "sscrs_ref"
ASSET_DIR = REPO_ROOT / "assets" / "sscrs_assets"
SSCRS_ROOT = REF_DIR / "SSC-RS"
VENV_PYTHON = REF_DIR / "venv" / "bin" / "python"
ENV_VERSIONS = REF_DIR / "env_versions.txt"
WEIGHTS = ASSET_DIR / "weights" / "weights_epoch_035.pth"
SEQ08 = ASSET_DIR / "SemanticKITTI" / "dataset" / "sequences" / "08"
FRAMES = ("000000", "000001", "000002")
PINNED_COMMIT = "d60d5c4d938a128260a60865291faf82f8fb7c74"
WEIGHTS_SIZE = 276831505
IMPORT_MODULES = (
    "torch",
    "spconv.pytorch",
    "torch_scatter",
    "yaml",
    "dropblock",
    "tensorboardX",
    "imageio",
)
EXPECTED_DATASET_CONFIG = {
    "NCLASS": 20,
    "SIZES": [256, 256, 32],
    "GRID_METERS": [0.2, 0.2, 0.2],
    "LIMS": [[0, 51.2], [-25.6, 25.6], [-2, 4.4]],
}


class Checker:
    def __init__(self):
        self.failures = []

    def check(self, name, ok, detail=""):
        if ok:
            print(f"PASS: {name}")
        else:
            self.failures.append(name if not detail else f"{name}: {detail}")
            print(f"FAIL: {name}" + (f" ({detail})" if detail else ""))


def check_repo(checker):
    if not SSCRS_ROOT.is_dir():
        checker.check("SSC-RS checkout exists", False, f"missing {SSCRS_ROOT}")
        checker.check("SSC-RS HEAD is pinned commit", False, "checkout missing")
        checker.check(
            "networks/semantic_segmentation.py uses spconv.pytorch",
            False,
            "checkout missing",
        )
    else:
        checker.check("SSC-RS checkout exists", True)
        try:
            inside = subprocess.check_output(
                ["git", "-C", str(SSCRS_ROOT), "rev-parse", "--is-inside-work-tree"],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            head = subprocess.check_output(
                ["git", "-C", str(SSCRS_ROOT), "rev-parse", "HEAD"],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            checker.check("SSC-RS is a git checkout", inside == "true", f"got {inside!r}")
            checker.check(
                "SSC-RS HEAD is pinned commit",
                head == PINNED_COMMIT,
                f"got {head}, expected {PINNED_COMMIT}",
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            checker.check("SSC-RS is a git checkout", False, str(exc))
            checker.check("SSC-RS HEAD is pinned commit", False, "cannot read git HEAD")

        seg_py = SSCRS_ROOT / "networks" / "semantic_segmentation.py"
        if not seg_py.is_file():
            checker.check(
                "networks/semantic_segmentation.py uses spconv.pytorch",
                False,
                f"missing {seg_py}",
            )
        else:
            text = seg_py.read_text(errors="replace")
            checker.check(
                "networks/semantic_segmentation.py uses spconv.pytorch",
                "import spconv.pytorch as spconv" in text,
                "missing 'import spconv.pytorch as spconv'",
            )

    checker.check(
        "env_versions.txt exists and is non-empty",
        ENV_VERSIONS.is_file() and ENV_VERSIONS.stat().st_size > 0,
        f"missing or empty {ENV_VERSIONS}",
    )


def run_venv_python(code, *args):
    return subprocess.run(
        [str(VENV_PYTHON), "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def check_venv(checker):
    if not (VENV_PYTHON.exists() and os.access(VENV_PYTHON, os.X_OK)):
        checker.check(
            "reference venv python exists and is executable",
            False,
            f"missing {VENV_PYTHON}",
        )
        for module in IMPORT_MODULES:
            checker.check(f"venv imports {module}", False, "venv python missing")
        return

    checker.check("reference venv python exists and is executable", True)

    code = r"""
import importlib, json, sys
results = {}
for name in json.loads(sys.argv[1]):
    try:
        mod = importlib.import_module(name)
        results[name] = {"ok": True, "version": str(getattr(mod, "__version__", ""))}
    except Exception as exc:  # noqa: BLE001
        results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(results))
"""
    try:
        proc = run_venv_python(code, json.dumps(list(IMPORT_MODULES)))
    except Exception as exc:  # noqa: BLE001
        for module in IMPORT_MODULES:
            checker.check(f"venv imports {module}", False, str(exc))
        return

    try:
        results = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        for module in IMPORT_MODULES:
            checker.check(f"venv imports {module}", False, detail)
        return

    for module in IMPORT_MODULES:
        entry = results.get(module, {"ok": False, "error": "no result"})
        checker.check(
            f"venv imports {module}",
            bool(entry.get("ok")),
            entry.get("error", ""),
        )


def check_weights(checker):
    if not WEIGHTS.is_file():
        checker.check("weights file exists", False, f"missing {WEIGHTS}")
        checker.check("weights file size", False, "file missing")
        checker.check("weights checkpoint loads with model/config_dict", False, "file missing")
    else:
        checker.check("weights file exists", True)
        size = WEIGHTS.stat().st_size
        checker.check(
            "weights file size",
            size == WEIGHTS_SIZE,
            f"got {size}, expected {WEIGHTS_SIZE}",
        )

        if not (VENV_PYTHON.exists() and os.access(VENV_PYTHON, os.X_OK)):
            checker.check(
                "weights checkpoint loads with model/config_dict",
                False,
                "venv python missing",
            )
            return

        code = r"""
import json, sys
import torch

path = sys.argv[1]
expected = json.loads(sys.argv[2])
failures = []
try:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
except Exception as exc:  # noqa: BLE001
    print(json.dumps({"failures": [f"torch.load failed: {type(exc).__name__}: {exc}"]}))
    sys.exit(0)

if not isinstance(ckpt, dict):
    failures.append(f"checkpoint is not a dict: {type(ckpt).__name__}")
    print(json.dumps({"failures": failures}))
    sys.exit(0)

for key in ("model", "config_dict"):
    if key not in ckpt:
        failures.append(f"checkpoint missing top-level key '{key}'")

cfg = ckpt.get("config_dict")
if not isinstance(cfg, dict):
    failures.append("config_dict is not a dict")
    print(json.dumps({"failures": failures}))
    sys.exit(0)

dataset = cfg.get("DATASET")
if not isinstance(dataset, dict):
    failures.append("config_dict['DATASET'] is missing or not a dict")
    print(json.dumps({"failures": failures}))
    sys.exit(0)

def normalize(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value

for key, want in expected.items():
    if key not in dataset:
        failures.append(f"config_dict['DATASET'] missing '{key}'")
        continue
    got = normalize(dataset[key])
    if got != want:
        failures.append(
            f"config_dict['DATASET']['{key}']={got!r}, expected {want!r}"
        )

print(json.dumps({"failures": failures}))
"""
        try:
            proc = run_venv_python(
                code,
                str(WEIGHTS),
                json.dumps(EXPECTED_DATASET_CONFIG),
            )
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            failures = result.get("failures", [])
            if not failures and proc.returncode != 0:
                failures = [f"checkpoint subprocess exit {proc.returncode}"]
        except Exception as exc:  # noqa: BLE001
            failures = [f"checkpoint check failed: {exc}"]

        checker.check(
            "weights checkpoint loads with model/config_dict and expected DATASET config",
            not failures,
            "; ".join(failures),
        )


def check_dataset(checker):
    for frame in FRAMES:
        relative_paths = [
            f"velodyne/{frame}.bin",
            f"voxels/{frame}.bin",
            f"voxels/{frame}.label",
            f"voxels/{frame}.invalid",
            f"labels/{frame}.label",
        ]
        for scale in (2, 4, 8):
            relative_paths.append(f"voxels/{frame}.label_1_{scale}")
            relative_paths.append(f"voxels/{frame}.invalid_1_{scale}")
        for rel in relative_paths:
            path = SEQ08 / rel
            if not path.is_file():
                checker.check(f"dataset {rel} exists and is non-empty", False, "missing")
            elif path.stat().st_size == 0:
                checker.check(f"dataset {rel} exists and is non-empty", False, "empty")
            else:
                checker.check(f"dataset {rel} exists and is non-empty", True)


def check_toolchain(checker):
    trtexec = os.environ.get("TRTEXEC") or "/usr/src/tensorrt/bin/trtexec"
    trtexec_path = Path(trtexec)
    checker.check(
        f"trtexec executable ({trtexec})",
        trtexec_path.is_file() and os.access(trtexec_path, os.X_OK),
        "not found or not executable",
    )

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        checker.check("nvidia-smi runs", False, "not found on PATH")
        return
    try:
        subprocess.run(
            [nvidia_smi],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=60,
        )
        checker.check("nvidia-smi runs", True)
    except Exception as exc:  # noqa: BLE001
        checker.check("nvidia-smi runs", False, str(exc))


def main():
    checker = Checker()
    check_repo(checker)
    check_venv(checker)
    check_weights(checker)
    check_dataset(checker)
    check_toolchain(checker)

    if checker.failures:
        print(f"\nSSC-RS reference assets check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1

    print("\nSSC-RS reference assets check PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
