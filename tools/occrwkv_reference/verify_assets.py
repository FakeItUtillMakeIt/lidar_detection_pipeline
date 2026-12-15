#!/usr/bin/env python3
"""Verify OccRWKV reference environment and external assets.

Returns 0 if every required asset/tool is present and usable, otherwise prints
the missing/invalid items and returns 1.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REPO_ROOT / "build" / "occrwkv_ref"
ASSET_DIR = REPO_ROOT / "build" / "occrwkv_assets"
OCCRWKV_ROOT = REF_DIR / "OccRWKV"
VENV_PYTHON = REF_DIR / "venv" / "bin" / "python"
WEIGHTS = ASSET_DIR / "weights" / "occrwkv.pth"
SEQ08 = ASSET_DIR / "SemanticKITTI" / "dataset" / "sequences" / "08"
FRAMES = ("000000", "000001", "000002")
PINNED_COMMIT = "dc769eec3157dffdffe278a1f66527fac3a321c9"


def check_occrwkv_repo(errors):
    if not OCCRWKV_ROOT.is_dir():
        errors.append(f"missing OccRWKV checkout: {OCCRWKV_ROOT}")
        return
    try:
        head = subprocess.check_output(
            ["git", "-C", str(OCCRWKV_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(f"cannot read OccRWKV git HEAD: {exc}")
        return
    if head != PINNED_COMMIT:
        errors.append(
            f"OccRWKV HEAD mismatch: got {head}, expected {PINNED_COMMIT}"
        )


def check_venv(errors):
    if not VENV_PYTHON.exists():
        errors.append(f"missing reference venv python: {VENV_PYTHON}")


def check_weights(errors):
    if not WEIGHTS.is_file():
        errors.append(f"missing pretrained weights: {WEIGHTS}")
        return
    if WEIGHTS.stat().st_size == 0:
        errors.append(f"empty pretrained weights: {WEIGHTS}")
        return
    try:
        import torch
    except ImportError as exc:
        errors.append(f"cannot import torch to load weights: {exc}")
        return
    try:
        try:
            torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
        except TypeError:
            torch.load(str(WEIGHTS), map_location="cpu")
    except Exception as exc:  # noqa: BLE001 - report any load failure
        errors.append(f"torch.load failed for {WEIGHTS}: {exc}")


def check_dataset(errors):
    for frame in FRAMES:
        required = [
            SEQ08 / "velodyne" / f"{frame}.bin",
            SEQ08 / "voxels" / f"{frame}.bin",
            SEQ08 / "voxels" / f"{frame}.label",
            SEQ08 / "voxels" / f"{frame}.invalid",
        ]
        for path in required:
            if not path.is_file():
                errors.append(f"missing dataset file: {path}")
            elif path.stat().st_size == 0:
                errors.append(f"empty dataset file: {path}")


def check_toolchain(errors):
    trtexec = os.environ.get("TRTEXEC") or "/usr/src/tensorrt/bin/trtexec"
    trtexec_path = Path(trtexec)
    if not (trtexec_path.is_file() and os.access(trtexec_path, os.X_OK)):
        errors.append(f"trtexec is not executable: {trtexec}")

    if shutil.which("nvidia-smi") is None:
        errors.append("nvidia-smi not found on PATH")
        return
    try:
        subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(f"nvidia-smi failed to run: {exc}")


def main():
    errors = []
    check_occrwkv_repo(errors)
    check_venv(errors)
    check_weights(errors)
    check_dataset(errors)
    check_toolchain(errors)

    if errors:
        print("OccRWKV reference assets check FAILED:")
        for item in errors:
            print(f"  - {item}")
        return 1

    print("OccRWKV reference assets check PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
