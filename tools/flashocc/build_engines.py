#!/usr/bin/env python3
"""Export FlashOCC R50 image and BEV networks. Runtime pooling is implemented in CUDA."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from torch import nn


class CameraEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.img_backbone
        self.neck = model.img_neck
        self.depth_net = model.img_view_transformer.depth_net

    def forward(self, images):
        feature = self.neck(self.backbone(images))[0]
        encoded = self.depth_net(feature)
        return encoded[:, :88].softmax(dim=1), encoded[:, 88:].permute(0, 2, 3, 1)


class StableSoftplus(nn.Module):
    def forward(self, x):
        # TensorRT can overflow exp(x) in FP16 even on normal camera frames.
        return torch.relu(x) + torch.log1p(torch.exp(-torch.abs(x)))


class OccupancyHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.img_bev_encoder_backbone
        self.neck = model.img_bev_encoder_neck
        self.head = model.occ_head
        activation = self.head.predicter[1]
        if not isinstance(activation, nn.Softplus) or activation.beta != 1:
            raise ValueError('Expected the R50 Softplus activation')
        self.head.predicter[1] = StableSoftplus()

    def forward(self, bev):
        x = self.backbone(bev.permute(0, 3, 1, 2))
        return self.head(self.neck(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flashocc-root', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'Occ/FlashOCC')
    parser.add_argument('--out', type=Path, default=Path('build/out/flashocc/engines'))
    parser.add_argument('--trtexec', default=shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec')
    parser.add_argument('--onnx-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.flashocc_root.resolve()
    # The upstream registry imports extensions with paths relative to its checkout.
    os.chdir(root)
    sys.path.insert(0, str(root))
    from mmcv import Config
    from mmdet3d.models import build_model
    import projects.mmdet3d_plugin  # noqa: F401

    cfg = Config.fromfile('projects/configs/flashocc/flashocc-r50.py')
    cfg.model.img_backbone.pretrained = None
    model = build_model(cfg.model)
    checkpoint = torch.load('ckpts/flashocc-r50-256x704.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    torch.set_num_threads(4)
    graphs = [
        ('camera', CameraEncoder(model), 'images', (6, 3, 256, 704),
         {'depth': (6, 88, 16, 44), 'features': (6, 16, 44, 64)}),
        ('occupancy', OccupancyHead(model), 'bev', (1, 200, 200, 64),
         {'logits': (1, 200, 200, 16, 18)}),
    ]
    with torch.no_grad():
        for name, network, input_name, shape, outputs in graphs:
            example = torch.zeros(shape)
            network.eval()
            result = network(example)
            actual = result if isinstance(result, tuple) else (result,)
            if [tuple(x.shape) for x in actual] != list(outputs.values()):
                raise ValueError(f'Unexpected {name} outputs: {[x.shape for x in actual]}')
            torch.onnx.export(network, example, str(out / f'{name}.onnx'), dynamo=False,
                              input_names=[input_name], output_names=list(outputs), opset_version=17)
    if not args.onnx_only:
        for name, *_ in graphs:
            tmp = out / f'{name}.plan.tmp'
            subprocess.run([args.trtexec, f'--onnx={out}/{name}.onnx', '--fp16',
                            f'--saveEngine={tmp}', f'--timingCacheFile={out}/flashocc.timing',
                            '--skipInference'], check=True)
            tmp.replace(out / f'{name}.plan')


if __name__ == '__main__':
    main()
