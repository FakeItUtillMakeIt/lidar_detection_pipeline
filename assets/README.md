# 模型资产

从仓库根目录执行以下命令。运行管线时使用 `build/` 或同级构建目录作为工作目录，配置中的 `../model/` 指向仓库模型目录。场景数据、轨迹、离线预测、临时缓存和视频仍在构建目录下。

```bash
git lfs install
git lfs pull
sha256sum -c assets/models.sha256
python3 tools/validation/check_configs.py --models-only config/occupancy/pipeline_perception.json
```

`assets/models.sha256` 覆盖 Git LFS 中的 15 个文件。FlashOCC 模型需另行准备。完成后用 `python3 tools/validation/check_configs.py --models-only` 检查全部配置。此命令检查运行时模型存在、非空，且已下载实际内容。加上场景、位姿等输入的完整检查请使用 `--assets`。

| 目录 | 获取方式和用途 | 导出入口 |
|---|---|---|
| `model/pointpillar/` | Git LFS。检测默认读取 `pointpillar_7728.engine`，另有 ONNX 和旧引擎 | [PointPillars 导出](../tools/export/export_pointpillar_trt.py) |
| `model/SECOND/` | Git LFS。3D 稀疏骨干权重、2D 骨干 ONNX 和计划文件、原始检查点 | [3D 权重](../tools/export/export_second_backbone_weights.py)、[2D 骨干](../tools/export/export_second_2d_backbone.py) |
| `model/sscrs/` | Git LFS。语义分支权重、DenseHead ONNX 和引擎、训练检查点 | [SSC-RS 导出](../tools/export/sscrs_export.py)、[DenseHead 构建](../tools/export/build_sscrs_dense_engine.sh) |
| `model/depth_anything_v2/` | Git LFS。Small 模型的 294、518 两档 ONNX 和 FP16 引擎 | [深度模型脚本](../tools/nuscenes/build_depth_engine.py) |
| `model/flashocc/` | 本地导出。六相机编码器 `camera` 和占用网络 `occupancy` 的 ONNX 与 FP16 引擎 | [FlashOCC 脚本](../tools/flashocc/build_engines.py) |

## Depth Anything V2 Small

上游为 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) 的 [Small HF 权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99)，使用 [Apache License 2.0](licenses/Apache-2.0.txt)。原始 `model.safetensors` 的 SHA-256 为 `3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70`。

本项目将原模型封装为仅输出相对深度的网络，固定六路相机输入，导出 ONNX opset 17 并以 TensorRT FP16 编译。未重新训练权重。上述许可及修改说明适用于下列四个文件。

| ONNX 与引擎的文件名前缀 | 输入 NCHW | 使用场景 |
|---|---|---|
| `depth_v2_small_294` | 6 × 3 × 294 × 518 | 纯视觉、融合与高斯规划 |
| `depth_v2_small_518` | 6 × 3 × 518 × 924 | 独立在线深度展示 |

兼容环境直接使用下载的 `.plan`。若需重新导出 ONNX，运行 `python3 tools/nuscenes/build_depth_engine.py --onnx-only --out build/local/depth`，已有 Hugging Face 缓存时可加 `--local-only`。脚本固定上游版本，验证环境为 PyTorch 2.11、Transformers 5.17 和 ONNX 1.22。

## FlashOCC R50

[上游代码](https://github.com/Yzichen/FlashOCC/tree/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd)采用 Apache-2.0。[M1 权重](https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view)在外部单独提供，未确认权重及转换产物的再分发授权。本仓库保留构建工具和参考校验值。按 [FlashOCC 准备步骤](../README.md#flashocc-原生占用与三维可视化)将检查点放入上游目录的 `ckpts/`，执行导出。

```bash
# 在已安装 FlashOCC 依赖的 Python 环境内执行
python3 tools/flashocc/build_engines.py --flashocc-root ../Occ/FlashOCC
sha256sum -c assets/flashocc-onnx.sha256
python3 tools/validation/check_configs.py --models-only
```

脚本在加载前检查 M1 权重的 SHA-256。单独的 `flashocc-onnx.sha256` 记录本机 PyTorch 2.11 导出的两个 ONNX，不包含依赖 GPU 的计划文件。其他导出版本可能产生不同的字节序列。准备好场景后通过 `python3 tests/acceptance/verify_flashocc_trt.py` 验证推理。旧版已在本机导出过模型的用户可直接迁移。

```bash
mkdir -p model/flashocc
cp -n build/out/flashocc/engines/{camera,occupancy}.{onnx,plan} model/flashocc/
sha256sum -c assets/flashocc-onnx.sha256
```

## 在目标 GPU 上重建

新增引擎在 Linux x86-64、GeForce RTX 5060（SM 12.0）、CUDA Toolkit 12.6、TensorRT 10.8 环境下验证。请参考 [TensorRT 兼容性说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)。引擎无法加载时，可以直接从 `model/` 下的 ONNX 重建，只需 Python 标准库和 TensorRT 10 的 `trtexec`。可用 `--trtexec` 指定路径。

```bash
python3 tools/nuscenes/build_depth_engine.py --from-onnx --out build/local/depth
python3 tools/flashocc/build_engines.py --from-onnx --out build/local/flashocc
```

上面的命令将引擎写到独立目录。将本地配置副本中的 `depth_engine`、`camera_engine`、`model_path` 分别指向 `./local/depth/` 和 `./local/flashocc/` 下的对应文件。省略 `--out` 会写回 `model/` 对应子目录，重新生成的引擎可能与 Git LFS 校验清单不一致。深度脚本可用 `--sizes 294` 或 `--sizes 518` 仅构建一个尺寸。

SSC-RS 参考工具写入 `build/sscrs_assets/export/`，运行配置使用 `model/sscrs/`。导出前检查本地路径是否为符号链接，避免覆盖已跟踪模型。

## 发布校验

新增模型默认受 `.gitignore` 保护。仅显式暂存已确认可分发的文件，检查 `git lfs ls-files`。先验证已有模型均已下载，再更新清单，避免把 LFS 指针当作模型计算校验值。

```bash
git ls-files -z model | xargs -0 sha256sum > assets/models.sha256
sha256sum -c assets/models.sha256
git lfs fsck
```
