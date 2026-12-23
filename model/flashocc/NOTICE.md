# FlashOCC R50 M1

This directory contains converted models for six-camera semantic occupancy inference.
The [upstream license](LICENSE) is reproduced verbatim from [FlashOCC revision 449dc79](https://github.com/Yzichen/FlashOCC/blob/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd/LICENSE).

## Upstream notices

Copyright (c) 2024 Institute of Intelligent Control, Dalian University of Technology. All rights reserved.

The upstream [model implementation](https://github.com/Yzichen/FlashOCC/tree/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd/projects/mmdet3d_plugin/models) also carries the following notices.

Copyright (c) Phigent Robotics. All rights reserved.

Copyright (c) OpenMMLab. All rights reserved.

## Source and modifications

The pipeline uses the [FlashOCC M1 R50 configuration](https://github.com/Yzichen/FlashOCC/blob/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd/projects/configs/flashocc/flashocc-r50.py) and the [upstream checkpoint](https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view) named `flashocc-r50-256x704.pth` (SHA-256 `99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b`).

This project made the following conversions without retraining.

- `camera.onnx` exports the image encoder for six 256 × 704 inputs, with separate depth probabilities and image features.
- `occupancy.onnx` exports the network operating on pooled bird's-eye-view features. The head uses a numerically stable Softplus expression. The pipeline performs camera projection and pooling separately in CUDA.
- `camera.plan` and `occupancy.plan` are TensorRT 10.8 builds of these ONNX graphs with FP16 enabled on a GeForce RTX 5060.

The [export code](../../tools/flashocc/export_onnx.py) and [build instructions](../../assets/README.md#flashocc-r50) describe the conversion. The license file records the upstream project's terms. The linked checkpoint page does not separately specify redistribution terms for the weights.
