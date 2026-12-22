"""Export or rebuild fixed-batch Depth Anything V2 Small models for Gaussian free view."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

MODEL_DIR = Path(__file__).resolve().parents[2] / 'model/depth_anything_v2'
MODEL_ID = 'depth-anything/Depth-Anything-V2-Small-hf'
REVISION = '5426e4f0f36572d16453bbda7a8389317b1bef99'
WIDTHS = {518: 924, 294: 518}


def export_onnx(out, sizes, local_only):
    import torch
    from transformers import AutoModelForDepthEstimation

    class Depth(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = AutoModelForDepthEstimation.from_pretrained(
                MODEL_ID, revision=REVISION, local_files_only=local_only)

        def forward(self, images):
            return self.model(pixel_values=images).predicted_depth

    with torch.no_grad(), tempfile.TemporaryDirectory(dir=out) as tmp:
        model = Depth().eval()
        for height in sizes:
            inputs = torch.zeros((6, 3, height, WIDTHS[height]), dtype=torch.float32)
            graph = Path(tmp)/f'depth_v2_small_{height}.onnx'
            torch.onnx.export(model, inputs, str(graph), opset_version=17, dynamo=False,
                              input_names=['images'], output_names=['depth'])
            target = out/graph.name
            graph.replace(target)
            print(f'Exported {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=MODEL_DIR)
    parser.add_argument('--sizes', nargs='+', type=int, choices=WIDTHS, default=list(WIDTHS))
    parser.add_argument('--local-only', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--onnx-only', action='store_true')
    mode.add_argument('--from-onnx', action='store_true', help='Use the repository ONNX without PyTorch')
    parser.add_argument('--trtexec', default=shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec')
    args = parser.parse_args()
    if not args.onnx_only and not shutil.which(args.trtexec):
        parser.error('Install TensorRT 10 and pass --trtexec /path/to/trtexec')
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.from_onnx:
        export_onnx(args.out, args.sizes, args.local_only)
    if args.onnx_only:
        return
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        for height in args.sizes:
            name = f'depth_v2_small_{height}'
            graph = (MODEL_DIR if args.from_onnx else args.out)/f'{name}.onnx'
            if not graph.is_file() or graph.stat().st_size < 1024:
                parser.error(f'Missing ONNX or Git LFS pointer at {graph}, run git lfs pull')
            plan = Path(tmp)/f'{name}.plan'
            subprocess.run([args.trtexec, f'--onnx={graph}', '--fp16', f'--saveEngine={plan}',
                            f'--timingCacheFile={args.out}/depth.timing', '--skipInference'],
                           check=True)
            target = args.out/plan.name
            plan.replace(target)
            print(f'Built {target}', flush=True)


if __name__ == '__main__':
    main()
