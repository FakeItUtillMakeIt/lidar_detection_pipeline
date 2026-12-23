#!/usr/bin/env python3
"""Export FlashOCC R50 image and BEV networks. Runtime pooling is implemented in CUDA."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

MODEL_DIR = Path(__file__).resolve().parents[2] / 'model/flashocc'
CHECKPOINT = 'flashocc-r50-256x704.pth'
CHECKPOINT_SHA256 = '99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b'
CHECKPOINT_URL = 'https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view'
NAMES = ('camera', 'occupancy')


def verify_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f'Download {CHECKPOINT_URL} to {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f'Unexpected FlashOCC M1 checkpoint at {path}, expected {CHECKPOINT_SHA256}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flashocc-root', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'Occ/FlashOCC')
    parser.add_argument('--out', type=Path, default=MODEL_DIR)
    parser.add_argument('--trtexec', default=shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--onnx-only', action='store_true')
    mode.add_argument('--from-onnx', action='store_true', help='Reuse model/flashocc ONNX without PyTorch')
    args = parser.parse_args()
    if not args.onnx_only:
        executable = shutil.which(args.trtexec)
        if not executable:
            parser.error('Install TensorRT 10 and pass --trtexec /path/to/trtexec')
        args.trtexec = str(Path(executable).resolve())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        if not args.from_onnx:
            root = args.flashocc_root.resolve()
            checkpoint = root/'ckpts'/CHECKPOINT
            verify_checkpoint(checkpoint)
            from export_onnx import export_onnx
            export_onnx(root, stage, checkpoint)
        if not args.onnx_only:
            for name in NAMES:
                graph = (MODEL_DIR if args.from_onnx else stage)/f'{name}.onnx'
                if not graph.is_file() or graph.stat().st_size < 1024:
                    parser.error(f'Missing ONNX or Git LFS pointer at {graph}, run git lfs pull')
                subprocess.run([args.trtexec, f'--onnx={graph}', '--fp16',
                                f'--saveEngine={stage}/{name}.plan',
                                f'--timingCacheFile={out}/flashocc.timing', '--skipInference'], check=True)
        for path in stage.iterdir():
            path.replace(out/path.name)
            print(f'Installed {out/path.name}')


if __name__ == '__main__':
    main()
