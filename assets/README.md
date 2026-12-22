# 模型资产

仓库在 `model/` 下用 Git LFS 管理 11 个模型文件。`assets/models.sha256` 记录文件内容的 SHA-256，可在仓库根目录校验。

```bash
git lfs install
git lfs pull
sha256sum -c assets/models.sha256
```

| 目录 | 内容与用途 | 导出入口 |
|---|---|---|
| `model/pointpillar/` | 检测默认读取 `pointpillar_7728.engine`。另有对应的 ONNX 和旧引擎 | [PointPillars 导出](../tools/export/export_pointpillar_trt.py) |
| `model/SECOND/` | 3D 稀疏骨干权重、2D 骨干 ONNX 和计划文件、原始检查点 | [3D 权重](../tools/export/export_second_backbone_weights.py)、[2D 骨干](../tools/export/export_second_2d_backbone.py) |
| `model/sscrs/` | SSC-RS 语义分支权重、DenseHead ONNX 和引擎、训练检查点 | [SSC-RS 导出](../tools/export/sscrs_export.py)、[DenseHead 构建](../tools/export/build_sscrs_dense_engine.sh) |

TensorRT 引擎可能受 GPU 架构和 TensorRT 版本限制。若反序列化失败，使用本机环境重新构建，并在本地配置中指向新文件。SSC-RS 参考工具写入 `build/sscrs_assets/export/`。运行配置使用 `model/sscrs/`。导出前检查本地路径是否为符号链接，避免覆盖已跟踪模型。

[六相机在线深度引擎](../docs/visualization/free_view.md#在线深度估计)、场景数据、轨迹和离线 FlashOCC 预测需单独准备。它们不在上述校验清单内。

新增本地模型默认受 `.gitignore` 保护。发布新版本时只显式暂存需要分发的文件，检查 `git lfs ls-files`，再用 `git ls-files -z model | xargs -0 sha256sum > assets/models.sha256` 更新清单。提交前确认文件已实际下载，避免把 LFS 指针当作模型计算校验值。
