# OccRWKV TensorRT 实时部署设计（路线 3）

- 日期：2026-12-15
- 分支：`feat/occrwkv-trt`
- 范围：在现有 C++/CUDA/TensorRT 管线中新增纯原生 OccRWKV 语义占用推理节点

## 1. 意图与原因

当前项目的感知只有 3D 目标检测（PointPillars / SECOND），输出稀疏的 3D 检测框（Car / Pedestrian / Cyclist），下游跟踪、属性、规划均基于这些框。它不建模道路、路沿、建筑、植被、地形等静态环境，也不提供可行驶区域与空闲空间信息。

OccRWKV（ICRA 2025，LiDAR-only 语义场景补全）基于点云输入输出 `[256, 256, 32]` 的稠密语义占用栅格（网格 0.2 m，范围 x∈[0,51.2]、y∈[-25.6,25.6]、z∈[-2,4.4]，共 20 类：empty + 19 类 SemanticKITTI 语义）。论文在 SemanticKITTI SSC 上报告 mIoU 25.1、22.2 FPS（线性复杂度）。

### 使用 OccRWKV 能得到什么 / 与当前状态的区别

| 维度 | 当前检测链 | 接入 OccRWKV 后 |
|---|---|---|
| 感知输出 | 稀疏 3D 检测框 + 类别/分数 | 稠密语义占用栅格 `[256,256,32]`（几何 + 语义） |
| 场景覆盖 | 只关注目标物体 | 同时覆盖道路、人行道、建筑、植被、地形、杆、交通标志等静态环境 |
| 未知/空闲空间 | 不表达 | 可区分 empty / occupied / 语义类别，可供碰撞检测和可行驶区域约束 |
| 规划输入 | 依赖检测框膨胀为障碍 | 可直接基于占用体素做碰撞检测、安全走廊、边界约束 |
| 跟踪/速度 | OCSORT 提供 track_id、速度、属性 | 单帧占用无实例 ID/速度；需要实例信息时仍需保留检测+跟踪链 |
| 输出规模/后处理 | 少量框 | 2,097,152 个体素 × 20 类 logits，后处理与可视化开销显著更大 |
| 精度特征 | 目标框精度为主 | mIoU 25.1 属于 SemanticKITTI SSC 实时方法水平，语义精度有限，几何占用更有价值 |
| 运行时依赖 | TensorRT 10.8 + 现有 CUDA 算子 | 新增自定义 WKV 算子、稀疏卷积、稀疏预处理，部署复杂度高 |
| 定位 | 目标感知 | 作为检测的补充：提供稠密环境理解与规划安全约束，不直接替代检测/跟踪 |

## 2. 目标、非目标、反目标

### 目标

- G1：在 `feat/occrwkv-trt` 上实现纯 C++/CUDA + TensorRT 的 `occupancy_infer` 节点，运行时**不依赖 Python 进程/服务**。
- G2：输入复用现有 `PointCloudPacket`（N×4 float32：x, y, z, intensity）；输出新增 `OccupancyPacket`，包含栅格尺寸、分辨率、原点、frame_id/timestamp、`uint8` 类别栅格（0=empty，1..19 对应 learning_map_inv 后的 SemanticKITTI 类别）。
- G3：数值一致性以官方 PyTorch 模型为基准：固定验证帧上最终 argmax 占用结果逐体素一致率 ≥ 99%，mIoU 下降 ≤ 0.2。mIoU 协议与上游 `validate.py` / `utils/metrics.py` 一致：SemanticKITTI val split、scale 1_1 全栅格、`learning_map` 的 20 类（invalid=255 忽略），语义 mIoU 取类别 1..19（排除 free 类 0）。
- G4：在目标机 RTX 5060 8GB 上给出分阶段耗时与端到端 FPS 实测；首版目标端到端 ≥ 10 FPS，若未达标先定位瓶颈再决定优化或调整目标。
- G5：新增占用可视化输出（BEV 语义图 / 3D 投影 PNG），遵循现有 visualizer 的落盘行为（`output_dir` 非空即保存）。
- G6：不破坏现有检测/跟踪/规划链路，现有测试继续通过。

### 非目标

- 不训练、不微调、不修改 OccRWKV 网络结构与权重。
- 不替换现有检测/跟踪节点。
- 不做相机融合、时序 occupancy、动态物体实例预测。
- 不建设完整训练/数据标注流水线；只为一致性验证下载并准备少量固定帧与参考输出。
- 首版不包含规划器占用避障的完整改造；仅交付 `OccupancyPacket`、可视化与可配置 pipeline，规划消费作为后续增量。
- 首版不要求与现有检测/跟踪链路并发运行：验收目标是独立运行 `pipeline_occrwkv.json`；同卡并发作为后续工作。

### 反目标

- 最终运行时引入 Python 侧车/子进程（那属于路线 2，不是本设计）。
- 为跑通而静默改网络语义或降低精度（如跳过稀疏分支、随机初始化权重）。
- 用整幅稠密 3D 卷积替代稀疏卷积，导致显存或延迟不可接受。

## 3. 约束

- 目标硬件：RTX 5060 8GB（Blackwell / sm_120），驱动 610.60；系统有 TensorRT 10.8、CUDA 12.8/13.1。当前 `build/CMakeCache.txt` 记录的是 CUDA 12.6 + arch 86，需要先确认并统一实际编译/目标架构。
- 外部资源：本地无官方权重，里程碑 1 从官方 README 的 OneDrive 链接下载预训练 checkpoint；本地无 SemanticKITTI 数据，里程碑 1 下载一个固定小子集（含 `velodyne/*.bin`、`voxels/*.bin`、`voxels/*.label`、`voxels/*.invalid`）用于一致性验收。
- 参考实现：OccRWKV 官方仓库，固定到 commit `dc769eec3157dffdffe278a1f66527fac3a321c9`（2026-12-15 main）；依赖 PyTorch 2.1 + spconv + mmcv + 自定义 CUDA WKV 扩展，`networks/vrwkv.py` 中扩展路径硬编码，需适配本地。
- 权重：官方 README 链接的预训练 checkpoint（仓库内不含权重），其内嵌 `config_dict` 决定实际网络配置。
- 输入数据：KITTI 风格 `.bin`，`x` 前向、`y` 左向、`z` 上向；OccRWKV 只保留配置范围内的点（x≥0）。
- 现有工程模式：`src/nodes/infer/` 下 PointPillars 采用“自定义 CUDA 前/后处理 + TensorRT engine（加载 `.engine`）”模式；节点通过 `REGISTER_NODE` 注册，由 `PipelineManager` 按 `type` 分发参数。

## 4. 方案选择

整体采用用户选定的**路线 3：TensorRT / C++ 实时部署**。其内部有两条可选实现路径：

- **A. ONNX 导出 + TensorRT + 自定义插件（推荐）**
  - 标准算子（Conv2d/Conv3d、Linear、LayerNorm、Sigmoid、ReLU、pooling、concat 等）走 ONNX → TensorRT；
  - 不可导出的算子做成 TensorRT 插件/自定义 CUDA：RWKV 的 `WKV`（可复用 `networks/cuda/wkv_cuda.cu` 的 forward 逻辑）、稀疏 SubMConv3d、稀疏 BEV scatter/densify、以及 `PcPreprocessor` 中的 `unique/scatter`（更可能放在 engine 外的 CUDA 前处理）；
  - 预处理/后处理用 CUDA 原生实现，仿照现有 PointPillars voxelization 的结构。
  - 优点：复用 TensorRT 对卷积/BN/激活的优化，插件边界清晰，和现有 `.engine` 加载模式一致。
  - 风险：spconv 的 sparse tensor 语义与 ONNX 不兼容，需要自定义导出替身 + 插件；dense 3D 卷积分支显存开销需实测。
- **B. 纯原生 C++/CUDA 逐层重写（cuBLAS/cuDNN 或手写 kernel）**
  - 不经过 ONNX，直接加载权重并实现所有层。
  - 优点：控制力最强，不依赖导出器。
  - 缺点：实现与优化量远大于 A，等于重写推理框架。
- **C. Python spconv 侧车 + 部分 TensorRT**
  - 违背“无 Python 运行时”目标，属于路线 2，拒绝。

选择 **A**。若 spconv 导出/插件路径在实现中成本过高，退回“混合 A+局部 B”：标准子图仍用 TensorRT，稀疏卷积与 WKV 用自定义 CUDA kernel/插件实现，不改变对外接口与验收标准。

## 5. 架构与组件

### 5.1 数据包

`include/lidar_core/core/packet.h` 新增 `OccupancyPacket`：

- 栅格：`width=256`（x）、`height=256`（y）、`depth=32`（z），`voxel_size=0.2`，`origin=(0,-25.6,-2)`；
- `std::vector<uint8_t> classes`，长度 `width*height*depth`，索引顺序与实现中张量布局一致并在代码中明确；
- `frame_id`、`timestamp_ns`；可选携带 `cloud_points` 供可视化叠加。

### 5.2 `occupancy_infer` 节点与 `OccRWKVEngine`

- 位置：`src/nodes/infer/occrwkv/`（engine、CUDA 预处理、插件、后处理）+ `src/nodes/infer/occupancy_infer_node.{h,cpp}`。
- 接口：实现 `IInferNode`（`loadModel`/`setModelParams`/`getModelPath`）和 `Node` 生命周期；`pushData` 接收 `PointCloudPacket`，输出 `OccupancyPacket`。
- 配置参数（JSON `params`）：`model_path`（`.engine`）、输入范围/体素尺寸/栅格尺寸、`max_points`、可选 `output_scale` 等；`pipeline_manager.cpp` 增加 `occupancy_infer` 参数分发。
- 推理步骤：
  1. 过滤点云到 `LIMS`，保留 x/y/z/intensity；
  2. CUDA 生成 `occupancy` 二值稠密体素 `[1,1,32,256,256]`（供 CompletionBranch 输入）及多尺度 VFE 稀疏特征/坐标（与 `PcPreprocessor` 对齐）；
  3. TensorRT engine 前向得到 `[1,20,256,256,32]` logits；
  4. CUDA argmax + 映射到输出类别，拷贝到 `OccupancyPacket`。

### 5.3 自定义算子清单

| 模块 | 来源 | 处理方式 |
|---|---|---|
| `PcPreprocessor`（quantize、mean、VFE Linear、scatter max、unique、聚合） | PyTorch + torch_scatter | CUDA/C++ 预处理，逐阶段对齐参考输出 |
| 二值占用体素化 | SemanticKITTI `voxels/*.bin` | CUDA 体素化（参考现有 PointPillars voxelization） |
| `spconv.SubMConv3d` / `SparseConvTensor` | spconv | 自定义 CUDA/TRT 插件（implicit GEMM 或等价稀疏卷积） |
| `bev_projection`（unique + scatter max + densify） | torch_scatter + spconv | 自定义 CUDA kernel 或插件 |
| `VRWKV_SpatialMix` 的 `RUN_CUDA`（WKV） | 自定义 CUDA `wkv_cuda.cu` | forward-only TRT 插件/CUDA 算子，支持推理所需固定/动态 token 长度 |
| `q_shift`、LayerNorm、Linear、sigmoid、Conv2d、Conv3d、pooling 等 | PyTorch | 标准导入/导出；必要时局部自定义 |

### 5.4 可视化与配置

- 新增 `occupancy_visualizer` 节点（或扩展现有 visualizer）：在 BEV 上按高度/类别着色，支持 PNG 输出到 `output_dir`。
- 新增 `config/pipeline_occrwkv.json`：`bin_source -> occupancy_infer -> occupancy_visualizer`（可选 `file_output`）；现有 `pipeline_astar.json` 不动。

### 5.5 构建与导出

- 新增开发期工具 `tools/export_occrwkv_trt.py`（仅构建 engine / 生成参考输出用，运行时不需要 Python）；插件库随 C++ 工程编译/加载。
- 修改 `CMakeLists.txt` 接入新 CUDA 源文件与新节点；不破坏现有 target。

## 6. 验证策略

1. **PyTorch 基准**：在独立环境跑通官方模型，用固定验证帧保存中间张量（预处理输出、稀疏特征/坐标、BEV 特征、最终 logits/argmax）。
2. **逐层 parity**：每个 CUDA/插件算子对比 PyTorch 输出（误差容限按 dtype 设定）；最终检查 argmax 一致率 ≥ 99%、mIoU 下降 ≤ 0.2。
3. **集成测试**：运行 `pipeline_occrwkv.json`，断言生成 `OccupancyPacket` 且可视化 PNG 落盘；检查非空体素比例/类别分布合理。
4. **性能测试**：分阶段计时（预处理、每个/整体 engine、argmax、拷贝），记录 RTX 5060 8GB 端到端 FPS 与显存峰值。
5. **回归**：现有 `tests/verify_visualizer_files.sh` 及检测链路配置保持通过。

## 7. 里程碑

1. 基准复现：环境、权重、固定帧、参考输出与 PyTorch 实测延迟/显存。
2. CUDA 预处理 + 占用体素化 parity。
3. WKV 插件 + 稀疏卷积 + 完整网络 engine parity。
4. `OccupancyPacket`、`occupancy_infer`、可视化、配置集成。
5. 性能优化与最终验收（FPS/显存/精度）。

## 8. 已由实现者确定的调用

- C1 参考环境：建独立隔离环境运行官方 PyTorch 参考栈；为适配 RTX 5060 / sm_120，允许使用较新的 PyTorch/spconv/CUDA（或 CPU/fp32 回退），仅做环境兼容性最小修改并记录。参考基线固定为上游 commit `dc769eec3157dffdffe278a1f66527fac3a321c9` 的官方代码 + 官方预训练权重。
- C2 性能边界：≥10 FPS 目标按 `bin_source -> occupancy_infer` 推理路径测量，不含可视化 PNG 渲染/文件 I/O；可视化单独计时，且可配置关闭或异步。
- C3 一致性测试集：固定少量 SemanticKITTI val 帧（含 `velodyne`、`voxels/*.bin`、`voxels/*.label` 与 `*.invalid`），mIoU 按上游 1_1 全栅格协议；参考中间张量由 C1 环境导出。
- C4 架构/构建：实际编译前确认并统一 CUDA/nvcc 与目标 arch（sm_120），不沿用失效缓存。

## 9. 用户已确认的范围决定

- Q1 预训练权重：本地没有；计划包含从官方 README 的 OneDrive 链接下载官方预训练 checkpoint。
- Q2 验证数据：接受计划包含下载一个固定 SemanticKITTI val 小子集（velodyne、voxels 的 bin/label/invalid）用于一致性验收。
- Q3 并发范围：首版独立运行 `pipeline_occrwkv.json` 验收；不与现有检测/跟踪链路同卡并发；后续再扩展。
- 规划器消费占用体素属于后续增量，接口设计在首版之后进行。
