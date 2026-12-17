# SSC-RS TensorRT 实时部署设计

- 日期：2026-12-16
- 分支：`feat/ssc-rs-trt`
- 范围：在现有 C++/CUDA/TensorRT 管线中新增纯 LiDAR 语义场景补全（SSC-RS）推理节点
- 替代关系：替换此前暂停的 OccRWKV 方案（`feat/occrwkv-trt` 保留，不合并）

## 1. 意图与原因

当前项目的感知只有 3D 目标检测（PointPillars / SECOND），输出稀疏检测框（Car / Pedestrian / Cyclist），下游跟踪、属性、规划基于这些框；不建模道路、路沿、建筑、植被、地形等静态环境，也不表达空闲空间。

此前选定的 OccRWKV 因官方权重 OneDrive 链接失效（HTTP 404，上游 issue #16 未解决）而暂停。重新筛选后选择 **SSC-RS**（IROS 2023，`Jieqianyu/SSC-RS`）：

- 纯 LiDAR 输入，与当前项目的 KITTI `.bin` 点云和节点管线同模态；
- MIT 许可，官方预训练权重可从 Google Drive 直接下载（已实测完整下载 276,831,505 字节，文件名 `weights_epoch_035.pth`）；
- 输出与 SemanticKITTI SSC 一致：`[256,256,32]`、20 类、0.2 m 栅格，x∈[0,51.2]、y∈[-25.6,25.6]、z∈[-2,4.4]；与项目已准备的 seq 08 三帧和既有设计中的 `OccupancyPacket` 完全一致；
- 预训练权重已在本机参考环境（torch 2.11+cu128 / spconv 2.3.8）验证可加载并前向：输出 `[1,20,256,256,32]`，argmax 类别合理；预热后前向约 0.08 s/帧（RTX 5060，约 12.5 FPS，纯 PyTorch 未优化）；
- 架构与 OccRWKV 同源但**没有 RWKV/WKV 自定义算子**：预处理 `PcPreprocessor` + 稀疏 `SemanticBranch`（spconv SubMConv3d、SGFE、BEV 投影）+ 纯标准卷积/池化/插值的 `CompletionBranch` 与 `BEVUNetv1`。TensorRT 部署不需要自定义 WKV/插件，难度与数值风险显著低于 OccRWKV。

### 使用 SSC-RS 能得到什么 / 与当前状态的区别

| 维度 | 当前检测链 | 接入 SSC-RS 后 |
|---|---|---|
| 感知输出 | 稀疏 3D 检测框 + 类别/分数 | 稠密语义占用栅格 `[256,256,32]`（几何 + 语义） |
| 场景覆盖 | 只关注目标物体 | 同时覆盖道路、人行道、建筑、植被、地形、杆、交通标志等静态环境 |
| 未知/空闲空间 | 不表达 | 区分 empty / occupied / 语义类别，可用于碰撞检测与可行驶区域约束 |
| 规划输入 | 依赖检测框膨胀为障碍 | 可直接基于占用体素做碰撞检测、安全走廊、边界约束（首版先输出/可视化，规划接入为后续） |
| 跟踪/速度 | OCSORT 提供 track_id、速度、属性 | 单帧占用无实例 ID/速度；需要这些信息时保留检测+跟踪链 |
| 输出规模/后处理 | 少量框 | 约 210 万体素 × 20 类 logits，argmax/可视化开销更大 |
| 精度特征 | 目标框精度为主 | 论文/榜单报告 SemanticKITTI SSC **mIoU 24.2 / Completion 59.7**；语义精度有限，几何占用更有价值 |
| 模型规模 | PointPillars/SECOND TensorRT | 23.08M 参数；预处理/语义分支需 CUDA 移植，稠密头为纯标准算子可直接 ONNX→TRT |
| 定位 | 目标感知 | 作为检测的补充：提供稠密环境理解与规划安全约束，不直接替代检测/跟踪 |

## 2. 目标、非目标、反目标

### 目标

- G1：在 `feat/ssc-rs-trt` 上实现纯 C++/CUDA + TensorRT 的 `occupancy_infer` 节点，运行时**不依赖 Python 进程/服务**。
- G2：输入复用现有 `PointCloudPacket`（N×4 float32：x, y, z, intensity）；输出新增 `OccupancyPacket`，尺寸 `256×256×32`（x,y,z），类别栅格索引 `(x*256 + y)*32 + z`，值 0..19（0=empty，1..19 对应上游 `learning_map_inv` 顺序的 SemanticKITTI 语义类）。
- G3：数值一致性以 SSC-RS 官方 PyTorch 实现 + `weights_epoch_035.pth` 为基准：固定 3 帧上最终 argmax 逐体素一致率 ≥ 99%，mIoU 绝对差 ≤ 0.002（0.2 个百分点，断言 `ours_miou >= reference_miou - 0.002`）。mIoU 协议与上游 `utils/metrics.py` 一致（target!=255 掩码，20 类混淆矩阵，语义 mIoU 取类 1..19 平均，分母 +1e-15）。
- G4：在 RTX 5060 8GB 上给出分阶段耗时与端到端 FPS 实测；首版目标端到端推理路径 ≥ 10 FPS。
- G5：新增占用可视化输出（BEV 语义图 PNG），遵循现有 visualizer 落盘行为（`output_dir` 非空即保存，不受 `DISPLAY` 影响）。
- G6：不破坏现有检测/跟踪/规划链路，现有测试继续通过。

### 非目标

- 不训练、不微调、不修改 SSC-RS 网络结构与权重。
- 不替换现有检测/跟踪节点。
- 不做相机/RADAR/时序 occupancy（OccFlow）。
- 不建设完整训练/标注流水线；只为一致性验证准备 3 个固定帧与参考输出。
- 首版不包含规划器消费占用体素的改造；规划器接入作为后续增量。
- 首版不要求与现有检测/跟踪链路同卡并发：验收目标为独立运行 `pipeline_sscrs.json`。

### 反目标

- 最终运行时引入 Python 侧车/子进程。
- 为跑通而静默改变输入/输出语义、栅格/类别映射或使用随机权重。
- 用整幅稠密 3D 卷积替代稀疏卷积导致显存或延迟不可接受。

## 3. 约束与已验证事实

- 上游代码：`https://github.com/Jieqianyu/SSC-RS`，固定 commit `d60d5c4d938a128260a60865291faf82f8fb7c74`（MIT License）。
- 权重：Google Drive 文件 id `1-b3O7QS6hBQIGFTO-7qSG7Zb9kbQuxdO`（README 链接），下载 `https://drive.usercontent.google.com/download?id=1-b3O7QS6hBQIGFTO-7qSG7Zb9kbQuxdO&export=download&confirm=t`；文件 `weights_epoch_035.pth`（276,831,505 bytes）；checkpoint dict 含 `startEpoch/model/optimizer/scheduler/config_dict`，`model` 中 331 个浮点张量、23,081,358 参数；其中 `sem_branch.out2/out4/out8.*` 为训练期辅助头，推理 `phase='test'` 不使用。
- 权重配置（checkpoint `config_dict`）已验证：`MODEL.TYPE=DSC-AFC`、`NCLASS=20`、`SIZES=[256,256,32]`、`GRID_METERS=[0.2,0.2,0.2]`、`LIMS=[[0,51.2],[-25.6,25.6],[-2,4.4]]`。
- 参考环境适配（已实测）：上游代码基于旧版 spconv 1.1 API 编写；在参考环境使用 `import spconv.pytorch as spconv`（spconv 2.3.8）。加载权重时仅对 `sem_branch.*.spconv_layers.*` 的 5D SubMConv3d 权重做布局转换：k=3 权重按 `permute(4,0,1,2,3)`（A）从 spconv1 `[kD,kH,kW,Cin,Cout]` 转成 canonical KRSC `[Cout,kD,kH,kW,Cin]`；k=1 权重因 spconv 2.3.8 conv1x1 fast path 计算 `features @ weight.view(Cin, Cout)`（对平方通道并非标准 `x @ W^T`）的怪癖，参考模型加载时按 `permute(3,0,1,2,4)`（B）存放以补偿该 fast path，使 PyTorch 参考输出等价于标准 1×1×1 cross-correlation `x @ W^T`。除 36 个训练辅助头外全部权重严格匹配，前向成功。其余数值/网络逻辑不改。
- 参考环境：复用已准备的隔离 venv（`build/occrwkv_ref/venv`：Python 3.11、torch 2.11.0+cu128、spconv-cu126 2.3.8、torch-scatter 2.1.2+pt211cu128）；新分支资产目录统一为 `build/sscrs_ref/` 与 `build/sscrs_assets/`。
- 数据：复用已下载的 SemanticKITTI seq 08 帧 `000000`–`000002`（`velodyne/*.bin`、`voxels/*.{bin,label,invalid}` 及多尺度派生文件），位于 `build/occrwkv_assets/SemanticKITTI/dataset/sequences/08`；如缺失可按 SemanticKITTI 官方 zip 提取同帧。上游测试时 `occupancy` 输入来自 `voxels/*.bin` 经 `unpack()` 为二值 0/1 float32，并由 `DSC.forward` 直接送入 `com_branch`（不做 completion remap，无 ×255 缩放）。**注意**：官方 `voxels/*.bin` 与直接对原始点云做栅格化存在细微差异（实测 frame 000000：官方 12866 个占用体素 vs 原始点栅格化 12940，差异主要来自未标注点的过滤）；运行时无标签，无法也不应依赖该过滤。因此部署实现与参考导出一致采用“过滤后点云的原始栅格化占用”（0/1，索引公式与 `PcPreprocessor.quantitize` 相同），并直接以同一 0/1 输入跑 PyTorch 生成 `pred_argmax`/`reference_miou`；mIoU 仍对照官方 `target_labels` 计算。
- 目标硬件：RTX 5060 8GB（sm_120），TensorRT 10.8，`/usr/src/tensorrt/bin/trtexec`；系统 nvcc CUDA 12.6 仅支持到 compute_90（sm_120 需 PTX JIT；现有 CMakeCache 的 arch 86 会同时生成 compute_86 PTX，已验证可在 sm_120 JIT 运行）；新 CUDA 源码需确保 PTX 可 JIT。
- 现有工程模式：节点通过 `REGISTER_NODE` 注册，由 `PipelineManager` 按 type 分发参数；TensorRT 加载可复用 `src/nodes/infer/common/tensorrt.cpp`；构建/测试使用 CMake + GTest；OpenCV 可视化。

## 4. 方案选择

整体采用路线 3（TensorRT / C++ 实时部署）下的**混合方案**：

1. **原生 CUDA/C++ 部分**：预处理（过滤、占用体素化、多尺度 VFE，含 `PcPreprocessor` 的线性层权重）、`SemanticBranch`（SubMConv3d 稀疏卷积、SFE、SGFE、BEV 投影）。该部分含动态稀疏坐标/unique/scatter/稀疏卷积，直接 TensorRT 化需要复杂插件；原生 CUDA 与已有验证手段（逐阶段 parity）更可控。
2. **TensorRT 部分**：`CompletionBranch + BEVUNetv1` 组成固定形状输入/输出的 `DenseHead`，全部是标准 3D/2D Conv、BN、ReLU/Sigmoid、池化、上采样、AdaptiveAvgPool、逐元素 add/mul/concat，可直接从 PyTorch 导出 ONNX（opset 17、固定 batch=1、无动态轴）→ `trtexec` 生成 FP32 engine，**不需要任何自定义插件**。
3. **引擎编排**：`SscRsEngine` 串联 `preprocess -> semanticBranch -> DenseHead engine -> argmax`。

未选方案：

- 全网络 ONNX/TRT + spconv 插件：需要为稀疏卷积/unique/scatter 写多个插件，工作量大且收益低；已由原生混合方案覆盖。
- Python 侧车 + 部分 TRT：违反无 Python 运行时目标（属于路线 2）。
- 纯 PyTorch 部署：不满足 TensorRT/C++ 路线目标。

## 5. 架构与组件

### 5.1 数据包

`include/lidar_core/core/packet.h` 新增 `OccupancyPacket`：

- 常量：`kWidth=256`（x）、`kHeight=256`（y）、`kDepth=32`（z）、`kVoxelSize=0.2f`、`kOriginX=0.0f`、`kOriginY=-25.6f`、`kOriginZ=-2.0f`；
- `std::vector<uint8_t> classes`，长度 `256*256*32`，索引 `index(x,y,z) = (x*256 + y)*32 + z`，值 0..19；
- `frame_id`/`timestamp_ns` 继承自 `BasePacket`；`clone()` 深拷贝。

### 5.2 权重文件与 `WeightStore`

- 开发期 Python 工具 `tools/sscrs_export.py` 从 checkpoint 提取 `model` 中全部浮点张量（转 float32），生成二进制 `build/sscrs_assets/export/sscrs_weights.bin`：
  - 格式（小端紧密排列）：magic `"SSCR"`（4B）+ `uint32 version=1` + `uint32 num_tensors`；每个 tensor：`uint32 name_len` + UTF-8 name + `uint32 ndim` + `ndim × uint32 dims` + `uint64 numel` + `numel × float32`；
  - spconv 5D 权重（`sem_branch.*.spconv_layers.*` 中的 `SubMConv3d.weight`）统一按 canonical KRSC 布局 `[Cout,kD,kH,kW,Cin]` 导出：对上游 checkpoint `[kD,kH,kW,Cin,Cout]` 的全部 5D 权重（含 k=1 与 k=3）做 `permute(4,0,1,2,3)`（A）后写入，不因 spconv2 conv1x1 fast-path 怪癖改变导出权重；其他权重原样；
  - key 保持 PyTorch state_dict 名称（如 `preprocess.multi_scale_top_layers.5.linear.weight`、`preprocess.aggfusion.weight`、`sem_branch.conv1_block.spconv_layers.0.layers_in.0.weight`、`com_branch.in_layer.weight`、`bev_model.inc.conv.0.weight`）。
- `WeightStore`（`src/nodes/infer/sscrs/weights.{hpp,cpp}`）：加载/校验上述文件，按名称提供 device 指针、shape、numel；坏文件/重复名/截断返回失败。

### 5.3 预处理与占用体素化

`src/nodes/infer/sscrs/preprocess.{hpp,cu}`：

```cpp
struct PreprocessOutput {
  DeviceBuffer<float> occupancy; // 256*256*32 展平，x,y,z C-order, 值 0/1
  SparseFeaturesGpu vfe;         // channels=32，coords 字典序 (x,y,z)
  int num_filtered = 0;
  DeviceBuffer<int> full_coord;      // size num_filtered: point -> vfe row (sorted coord_ind)
  DeviceBuffer<int> scale_bxyz[3];   // scales 2,4,8: size num_filtered*4, columns [b,x,y,z]
};
bool preprocessPointCloud(const core::PointXYZI* points, int num_points,
                          const WeightStore& weights,
                          PreprocessOutput& out, cudaStream_t stream = 0);
```

严格对齐上游 `networks/preprocess.py` 与 `datasets/semantic_kitti.py`：过滤非有限/超出 `LIMS` 的点；按 `quantitize` 生成多尺度体素索引；生成二值 occupancy；在 scale 0.5/1.0 上构建 10 维特征并经 `preprocess.multi_scale_top_layers.{5,1}`（Linear + weight_linear，`activate=False` 无 ReLU + scatter_max + concat）、`aggtopmeanproj`/`aggtopproj`/`aggfusion` 聚合输出 32 维目标尺度特征与字典序坐标。`num_points<=0` 返回空输出。

### 5.4 原生 SemanticBranch

`src/nodes/infer/sscrs/semantic_branch.{hpp,cpp,cu}` + `sparse_ops.cu` + `sparse_conv.cu`：

```cpp
struct SemanticInputs {
  const SparseFeaturesGpu* vfe = nullptr;
  const int* d_full_coord = nullptr;  // [num_filtered] point -> vfe row
  // scales 2,4,8: [num_filtered * 4] int32 raw [b, x, y, z] per point
  const int* d_scale_bxyz[3] = {nullptr, nullptr, nullptr};
  int num_points = 0;
};
struct SemanticOutputs {
  DeviceBuffer<float> bev_dense;       // [1,32,256,256] contiguous（上游 dsc.py 的 bev_dense）
  DeviceBuffer<float> sem_bev[3];      // [1,64,128,128], [1,128,64,64], [1,256,32,32]
};
bool semanticBranchForward(const SemanticInputs& in,
                           const WeightStore& weights,
                           SemanticOutputs& out, cudaStream_t stream = 0);
```

语义对齐上游 `networks/semantic_segmentation.py` 与 `networks/dsc.py` 中 `sem_branch` 部分：初始 `bev_projection(vw_feature, coord, sizes, batch)`；`SFE`/`BasicBlock`（1×1 与 3×3 SubMConv3d + BatchNorm1d + LeakyReLU(0.1) + residual sum）；`SGFE`（feature_reduce、4 尺度 coord 下采样 scatter_mean、fc_list/fcs/scale_selection/fc/out_fc/linear_output、按 output_scale 的 unique/scatter_max）；3 个尺度投影的 `bev_projection`。**无 RWKV 模块**。权重 key 使用上游原名 `sem_branch.*`。`submanifoldConv3d` 权重统一为 canonical KRSC `[Cout,kD,kH,kW,Cin]`；k=1 执行标准 1×1×1 cross-correlation `x @ W^T`（`out[m,o] = sum_c x[m,c] * weight[o*Cin+c] + bias[o]`），不复制 spconv 2.3.8 conv1x1 fast-path 的计算怪癖；k=3 按 27 邻域求和。

### 5.5 DenseHead ONNX → TensorRT

- 导出工具 `tools/sscrs_export.py --onnx <out.onnx>` 构建 `DenseHeadWrapper`（复用加载后的 `model.com_branch` 与 `model.bev_model`，`phase='test'`）：
  - 输入 float32 固定 batch=1：`occupancy` `[1,1,32,256,256]`（z,y,x 布局，值 0/1）、`bev_dense` `[1,32,256,256]`、`sem_bev_0` `[1,64,128,128]`、`sem_bev_1` `[1,128,64,64]`、`sem_bev_2` `[1,256,32,32]`；
  - 输出 float32：`logits` `[1,20,256,256,32]`；
  - 节点全部为标准 ONNX 算子（opset 17），无自定义节点；非推理辅助头不参与计算。
- 构建脚本 `tools/build_sscrs_dense_engine.sh`：`trtexec --onnx=dense_head.onnx --saveEngine=dense_head.engine`（FP32，输入固定形状；不传 `--plugins`）。
- 复用 `TensorRT::load`/`src/nodes/infer/common/tensorrt.cpp` 加载 engine。

### 5.6 引擎与节点

- `SscRsEngine` 高层引擎（`src/nodes/infer/sscrs/sscrs_engine.{hpp,cpp}` + argmax kernel）：
  - `SscRsConfig{dense_engine_path, weights_path}`；
  - `init()`：`WeightStore` 加载、engine 加载、绑定校验（使用 `TensorRT::Engine::findIndex`，缺失绑定记录日志并返回 false，不 abort）、缓冲分配；
  - `infer(points, num_points, frame_id, timestamp_ns, OccupancyPacket& out, SscRsProfile* profile=nullptr)`：预处理 → `semanticBranchForward` → 将 occupancy（x,y,z 0/1）转换为 DenseHead 的 `[1,1,32,256,256]` z,y,x 布局（值保持 0/1，不做 ×255 缩放）→ 将 `bev_dense/mss_bev` 填入 DenseHead 输入 → engine 前向 → CUDA argmax 为 uint8（0..19）→ 拷贝到 `OccupancyPacket::classes`（x,y,z C-order）；
  - `shutdown()` 释放缓冲。
- `OccupancyInferNode`（`src/nodes/infer/occupancy_infer_node.{h,cpp}`）：实现 `IInferNode`，注册名 `occupancy_infer`；通过新增的 `IInferNode::setParams(json)` 接收 `weights_path`；`setModelParams` 的 `model_path` 为 engine 路径；`pushData` 接收 `PointCloudPacket`，输出并广播 `OccupancyPacket`；`PipelineManager` 在 infer 分支调用 `setParams`。
- `OccupancyVisualizerNode`（`src/nodes/output/occupancy_visualizer_node.{h,cpp}`）：注册名 `occupancy_visualizer`，BEV 取每 (x,y) 最高 z 的非空类别着色，输出 512×512 PNG `occupancy_<frame_id:06>.png` 到 `output_dir`；遵循 `setOutputType` 语义（`file`/`window`/`display`/`both`，默认按 `DISPLAY`，但始终写文件）。
- `config/pipeline_sscrs.json`：`bin_source`（seq 08 velodyne 目录）→ `occupancy_infer`（engine+weights 路径）→ `occupancy_vis`（`output_dir: "./out/occupancy"`）。

## 6. 验证策略

1. **参考基准**：参考环境运行适配后的 SSC-RS（spconv2 导入；k=3 权重 A 转置成 canonical KRSC，k=1 权重 B 转置补偿 spconv2 conv1x1 fast path 使输出为标准 1×1×1 卷积），固定 3 帧以“原始点云栅格化占用”作为 completion 输入保存 golden 夹具与参考 mIoU（与运行时输入一致）；op_sparseconv k=1 夹具同样使用 canonical KRSC 权重与标准 `x @ W^T` 输出；参考夹具生成与验证脚本。
2. **逐组件 parity**：稀疏原语、预处理、SubMConv3d、SemanticBranch 输出逐级对比 golden；最终 3 帧 argmax 一致率 ≥ 99%，mIoU 绝对差 ≤ 0.002（0.2 个百分点）。
3. **集成测试**：`pipeline_sscrs.json` 运行生成 `OccupancyPacket` 并输出 PNG；空点云/越界/NaN 安全；缺失权重/engine 明确失败。
4. **性能测试**：分阶段计时（preprocess/semantic/dense/argmax），记录 RTX 5060 8GB 端到端 FPS（目标 ≥10）与显存峰值；如未达标分析瓶颈后再优化（可试 FP16 engine 并重新验证 parity）。
5. **回归**：现有 `tests/verify_visualizer_files.sh` 及检测配置保持通过。

## 7. 里程碑

1. 参考资产/环境与权重下载（MIT 权重 + seq08 三帧 + 权重校验）。
2. Golden fixtures 导出（帧级中间输出 + 稀疏算子/稀疏卷积夹具）。
3. `OccupancyPacket` 与 GTest/CMake 测试基础设施。
4. 权重格式与 `WeightStore`（含 spconv1→canonical KRSC 转置，A 规则适用于全部 5D 权重）。
5. CUDA 设备缓冲与稀疏原语（unique/scatter/gather）。
6. CUDA 预处理（过滤/占用体素化/VFE）。
7. 稀疏 SubMConv3d CUDA 算子。
8. 原生 SemanticBranch（SFE/SGFE/BEV 投影）。
9. DenseHead ONNX 导出 + engine 构建与稠密头 parity。
10. 高层引擎（无 WKV/RWKV 任务；全链路 3 帧 parity + 空/重复帧测试）。
11. `occupancy_infer` 节点与参数分发。
12. `occupancy_visualizer` 节点、pipeline 配置与集成脚本。
13. 性能基准与最终验收脚本。

## 8. 已确认的范围决定

- 模型：SSC-RS（MIT，纯 LiDAR，预训练权重可下载并已在本机实测前向）。
- 权重与数据：本地无官方权重，计划下载 Google Drive 权重；接受复用/下载 SemanticKITTI seq 08 三帧子集做验证。
- 首版独立运行 `pipeline_sscrs.json`，不做同卡并发；规划器消费占用体素作为后续增量。
- 验收：独立运行；argmax 一致率 ≥99%、mIoU 绝对差 ≤0.002（0.2 个百分点）；RTX 5060 8GB 推理路径 ≥10 FPS（不含可视化 PNG I/O）。
- 编译架构：实际编译前统一 CUDA/nvcc 与目标架构（当前 nvcc 12.6 + PTX JIT 到 sm_120；不沿用失效缓存假设）。
