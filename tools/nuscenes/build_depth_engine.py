"""Build fixed-batch Depth Anything V2 Small engines for Gaussian free view."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from transformers import AutoModelForDepthEstimation


class Depth(torch.nn.Module):
    def __init__(self, local_only):
        super().__init__()
        self.model = AutoModelForDepthEstimation.from_pretrained(
            'depth-anything/Depth-Anything-V2-Small-hf', local_files_only=local_only)

    def forward(self, images):
        return self.model(pixel_values=images).predicted_depth


@torch.no_grad()
def main():
    widths = {518: 924, 294: 518}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('build/out/free_view/engines'))
    parser.add_argument('--sizes', nargs='+', type=int, choices=widths, default=[518, 294])
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--trtexec', default=shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec')
    args = parser.parse_args()
    if not shutil.which(args.trtexec):
        parser.error('Install TensorRT 10 and pass --trtexec /path/to/trtexec')
    args.out.mkdir(parents=True, exist_ok=True)
    model = Depth(args.local_only).eval()
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        onnx = Path(tmp)/'depth.onnx'
        plan = Path(tmp)/'depth.plan'
        for height in args.sizes:
            inputs = torch.zeros((6, 3, height, widths[height]), dtype=torch.float32)
            torch.onnx.export(model, inputs, str(onnx), opset_version=17, dynamo=False,
                              input_names=['images'], output_names=['depth'])
            subprocess.run([args.trtexec, f'--onnx={onnx}', '--fp16', f'--saveEngine={plan}',
                            f'--timingCacheFile={args.out}/depth.timing', '--skipInference'],
                           check=True)
            target = args.out/f'depth_v2_small_{height}.plan'
            plan.replace(target)
            print(f'Built {target}', flush=True)


if __name__ == '__main__':
    main()
