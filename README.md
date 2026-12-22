# Lidar Detection Pipeline

基于 TensorRT 的 PointPillars 3D 目标检测部署管线，支持 x86 (RTX 3090)。

## 项目结构

```
lidar_detection_pipeline/
├── CMakeLists.txt
├── include/lidar_core/
│   ├── core/                    # Packet/Pipeline/代价地图/时序地图类型与变换辅助
│   └── nodes/                   # 源/推理/输出/跟踪/规划/控制节点接口
├── src/
│   ├── core/                    # Pipeline、PipelineManager、AsyncPipeline
│   └── nodes/
│       ├── source/              # bin_source、cloud_fanout、点云 reader
│       ├── infer/               # PointPillar / SECOND / SSC-RS 推理与 TensorRT
│       ├── mapping/             # LiDAR 里程计、位姿融合、时序占用地图、相机投影
│       ├── output/              # BEV / occupancy / trajectory 可视化与 PNG/MP4 输出
│       ├── planner/             # occupancy_costmap、A*、势场规划
│       ├── track/ attribute/ control/ registry/
├── example/main.cpp             # lidar_app 入口
├── config/                      # JSON 管线配置（检测/SSC-RS/规划/时序地图/相机着色）
├── model/                       # 模型引擎与权重（model/sscrs 大文件由 Git LFS 跟踪）
├── data/test_1/                 # 108 帧点云、彩色图像、KITTI 标定
├── tools/                       # 模型导出、PLY、参考验证与辅助脚本（开发期）
├── tests/                       # GTest 单元测试与 shell 集成/验收脚本
├── docs/superpowers/            # 设计文档（specs）与实现计划（plans）
└── build/                       # 构建与运行输出（被 .gitignore 忽略）
```

## 文档

- [自由视角三维回放](docs/free_view.md) 支持鼠标交互、自动环绕、六相机纹理重投影、历史路面融合、高斯渲染、深度补点与轨迹回放。在 `build/` 中运行 `./lidar_app --config ../config/pipeline_gaussian_view.json --interactive`。准备轨迹后可选择 [在线 TensorRT 六路深度估计](config/pipeline_gaussian_online.json) 或 [离线深度缓存](config/pipeline_gaussian_realtime.json)，两者都按 10 Hz 建图、30 Hz 独立渲染。引擎构建与验证步骤见[在线深度估计](docs/free_view.md#在线深度估计)。[规划叠加示例](docs/free_view.md#占用与规划路径叠加)在同一画面显示 OCC、目标框、运动轨迹和 A* 路径。

- SSC-RS TensorRT 部署：[设计](docs/superpowers/specs/2026-12-16-ssc-rs-trt-design.md) / [计划](docs/superpowers/plans/2026-12-16-ssc-rs-trt.md)
- 时序局部占用地图（跨帧融合/位姿/滚动窗口）：[设计](docs/superpowers/specs/2026-12-21-occupancy-temporal-map-design.md) / [计划](docs/superpowers/plans/2026-12-21-occupancy-temporal-map.md)
- 相机着色时序占用地图与 MP4：[设计](docs/superpowers/specs/2026-12-21-occupancy-camera-color-design.md) / [计划](docs/superpowers/plans/2026-12-21-occupancy-camera-color.md)
- nuScenes 真实 LiDAR + 6 相机占用着色：[设计](docs/superpowers/specs/2026-12-21-nuscenes-multicam-color-design.md) / [计划](docs/superpowers/plans/2026-12-21-nuscenes-multicam-color.md)

## 架构

### 管线（Pipeline）模式

基于配置文件驱动，JSON 定义节点（nodes）和数据流（edges）。支持两种执行模式：

- **同步模式**：主线程逐帧读取→推理→输出
- **异步模式**：读取/推理/输出分线程并行

启动入口：

```bash
./lidar_app --config ../config/pipeline.json       # 同步
./lidar_app --config ../config/pipeline.json --async  # 异步
```

### 数据流

```
.bin (KITTI 格式: x,y,z,intensity)
  ↓ BinSourceNode (CPU)
PointCloudPacket
  ↓ DetectionInferNode (GPU)
    ├── Voxelization (CUDA):  xyz→10 特征（含偏移量）
    ├── TRT Engine (FP32):    PFN→Scatter→2D Backbone→Head
    └── PostProcess (CUDA):   Anchor 解码 + NMS
Detection[]
  ↓ FileOutputNode / BEVVisualizerNode
.txt / bev_*.png
```

### 管线配置示例

`pipeline_simple.json`:
```json
{
    "pipeline": {"id": "lidar_detection_simple"},
    "nodes": [
        {"id": "source", "type": "bin_source",
         "params": {"input_path": "../data", "input_type": "bin"}},
        {"id": "infer", "type": "detection_infer",
         "params": {"model_path": "../model/pointpillar.plan",
                    "score_thresh": 0.3, "nms_thresh": 0.01}},
        {"id": "file_output", "type": "file_output",
         "params": {"output_dir": "./out/simple", "output_type": "file"}}
    ],
    "edges": [
        {"from": "source", "to": "infer"},
        {"from": "infer", "to": "file_output"}
    ]
}
```

### 支持的节点类型

| 类型 | 功能 | 配置参数 |
|------|------|----------|
| `bin_source` | 读取 KITTI .bin 文件/目录 | `input_path`, `input_type` |
| `detection_infer` | PointPillar 推理 | `model_path`, `score_thresh`, `nms_thresh` |
| `file_output` | 输出检测结果的 .txt 文件 | `output_dir`, `output_type` |
| `bev_visualizer` | BEV 俯视图可视化 | `output_dir` |
| `occupancy_infer` | SSC-RS 纯 LiDAR 语义占用推理 | `model_path`（DenseHead `.engine`）, `weights_path`（`sscrs_weights.bin`） |
| `occupancy_file_infer` | 离线回放预生成占用栅格（支持 `grid.json` 原生网格元数据） | `input_dir`, `file_pattern`（默认 `%06llu.bin`）, `grid_file`（默认 `grid.json`） |
| `occupancy_visualizer` | 语义占用 BEV PNG 可视化 | `output_dir`, `output_type` |
| `cloud_fanout` | 点云广播扇出，同时驱动检测与占用分支 | 无 |
| `occupancy_costmap` | 语义占用栅格生成 2D/3D 代价地图，可选保存 2D 代价图 PNG | `resolution`, `inflation_radius`, `influence_dist`, `min_obstacle_z`, `max_obstacle_z`, `lethal_cost`, `lethal_threshold`, `class_costs`, `output_dir` |
| `pose_estimator` | 外部位姿优先 + LiDAR 点云 ICP 里程计兜底，输出 `EgoPosePacket` | `pose_source`, `pose_file`, `pose_format`, `odom_*`, `pose_reset_translation`, `pose_reset_rotation_deg` |
| `temporal_occupancy_map` | 跨帧滚动局部占用地图（融合/空闲清除/衰减/回中/相机着色） | `resolution`, `map_width`, `map_height`, `map_depth`, `recenter_threshold_cells`, `z_recenter_threshold_cells`, `hit_alpha`, `conflict_alpha`, `miss_alpha`, `occupied_threshold`, `min_confidence`, `decay_half_life_s`, `decay_sweep_interval_frames`, `nominal_frame_dt_s`, `use_free_space_clearing`, `max_pending_frames`, `enable_color`, `color_surface_only`, `reject_sky_colors`, `camera_image_dir`, `calib_velo_to_cam`, `calib_cam_to_cam`, `camera_index`, `camera_image_digits`, `camera_min_depth`, `camera_manifest` |
| `temporal_map_visualizer` | 时序局部占用地图 BEV PNG/MP4 可视化（可选 3D 彩色光线投射 PNG/MP4） | `output_dir`, `output_type`, `scale`, `video_path`, `video_fps`, `enable_3d`, `output_dir_3d`, `video_path_3d`, `render3d_width`, `render3d_height`, `view3d_pos`, `view3d_target`, `view3d_fov`, `view3d_max_distance` |
| `tracker` | OC-SORT 跟踪 | `det_thresh`, `max_age`, `iou_threshold` |
| `attribute` | 属性计算 | `dt` |

## 环境依赖

- CUDA + cuDNN（按本机环境设置 `CUDA_Inc` / `CUDA_Lib`）
- TensorRT（按本机环境设置 `TensorRT_Inc` / `TensorRT_Lib`）
- C++17 编译器（g++）
- Eigen3（位姿/ICP 与时序地图必需，如 `libeigen3-dev`）
- OpenCV 4.x（BEV/占用/代价图/时序地图可视化及 MP4 输出，需包含 `core`/`imgproc`/`highgui`/`videoio`）
- CMake ≥ 3.18
- nlohmann-json、spdlog、GTest（随工程/系统提供）
- Python 仅用于离线模型导出/参考/工具脚本，运行时 C++/CUDA/TensorRT 不依赖 Python

## 编译

```bash
# 设置环境变量
export CUDA_Inc=/usr/local/cuda-13.1/include/
export CUDA_Lib=/usr/local/cuda-13.1/lib64/
export TensorRT_Inc=/usr/include/x86_64-linux-gnu/
export TensorRT_Lib=/usr/lib/x86_64-linux-gnu/

# 编译
cd build
cmake -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-9 \
      -DCMAKE_CUDA_ARCHITECTURES=86 ..
make -j$(nproc)
```

可选选项：
```bash
cmake .. -DWITH_ROS2=ON     # ROS2 输出
cmake .. -DWITH_OPENCV=OFF  # 禁用 BEV 可视化
```

## 运行

```bash
cd build
export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# 简单检测（同步）
./lidar_app --config ../config/pipeline_simple.json

# 含可视化 + 跟踪
./lidar_app --config ../config/pipeline_final.json

# 异步模式
./lidar_app --config ../config/pipeline.json --async
```

## 模型转换

当前模型使用 OpenPCDet 官方权重 `pointpillar_7728.pth`，导出为端到端 ONNX 后构建 TRT 引擎。

### 导出流程

```bash
# 1. 导出 ONNX（PFN + Scatter + 2D Backbone + Head）
cd /home/sevnce/lj/project/OpenPCDet/tools
python3 ../path/to/lidar_detection_pipeline/tools/export_pointpillar_trt.py

# 2. 构建 TRT 引擎
trtexec \
    --onnx=pointpillar_7728.onnx \
    --saveEngine=pointpillar_7728.engine \
    --memPoolSize=workspace:4096

# 3. 替换引擎
cp pointpillar_7728.engine pointpillar.engine
cp pointpillar_7728.engine pointpillar.plan
```

### ONNX 模型规格

| 项目 | 说明 |
|------|------|
| 输入 | `voxels[40000,32,10]`, `voxel_idxs[40000,4]` |
| 输出 | `cls_preds[1,248,216,18]`, `box_preds[1,248,216,42]`, `dir_cls_preds[1,248,216,12]` |
| 节点数 | 173（全部标准 ONNX op，无自定义插件） |
| 大小 | 71MB（FP32） |

10 个特征构造（匹配 OpenPCDet `USE_ABSLOTE_XYZ=True`）：
```
x, y, z, intensity,
x-μ_x, y-μ_y, z-μ_z,        # f_cluster
x-cx, y-cy, z-cz             # f_center
```

### 历史说明

旧版模型曾使用 `onnx_graphsurgeon` 图修改 + `PPScatter` 自定义 TRT 插件（`pointpillar-scatter.cu`），并在 C++ 中用 SECOND 3D 稀疏卷积作为 Backbone。当前架构已改为**单一 PointPillar TRT 引擎**，包含完整的 PFN→Scatter→2D Backbone→Head，无需插件和图手术。

## 检测参数

### 点云参数

| 参数 | 值 |
|------|-----|
| 点云范围 X | [0, 69.12] m |
| 点云范围 Y | [-39.68, 39.68] m |
| 点云范围 Z | [-3, 1] m |
| 体素大小 XY | 0.16 m |
| 体素大小 Z | 4 m |
| 最大体素数 | 40000 |
| 每体素最多点数 | 32 |

### 类别与锚框

| 类别 ID | 名称 | 锚框 (w,l,h) | 锚框朝向 |
|---------|------|--------------|----------|
| 0 | Car | 3.9, 1.6, 1.56 | 0.0, π/2 |
| 1 | Pedestrian | 0.8, 0.6, 1.73 | 0.0, π/2 |
| 2 | Cyclist | 1.76, 0.6, 1.73 | 0.0, π/2 |

- 共 6 个锚框（2 朝向 × 3 类别）
- 锚框底部高度偏移：[-1.78, -0.6, -0.6]

## 输出格式

检测结果写入 `.txt` 文件，每行格式：
```
x y z w l h rt id score -1 0 0 0 0
```
其中 `(x,y,z)` 为中心坐标，`(w,l,h)` 为尺寸，`rt` 为朝向角（弧度），`id` 为类别 ID，`score` 为置信度。

## BEV 可视化

`bev_visualizer_node` 生成俯视 BEV 图像（PNG），显示点云（灰度）和检测框（彩色），z > -1.5m 的框高亮显示；在 LiDAR 世界原点绘制青色三角形自车（Ego）标记。

## SSC-RS 语义占用预测（纯 LiDAR）

在现有检测管线之外，新增了基于 **SSC-RS**（`Jieqianyu/SSC-RS`，MIT）的纯 LiDAR 3D 语义占用预测链路：

- 输入：KITTI 风格 `.bin` 点云（`x, y, z, intensity`）
- 输出栅格：`256 × 256 × 32`（x, y, z，单位体素 0.2 m）
  - x：`[0, 51.2]` m，y：`[-25.6, 25.6]` m，z：`[-2.0, 4.4]` m
- 20 类（0 = empty，1..19 = SemanticKITTI 语义类，按上游 `learning_map_inv` 顺序）
- 输出 `OccupancyPacket.classes`：长度 `256*256*32` 的 `uint8` 数组，索引 `(x*256 + y)*32 + z`

### 运行

```bash
cd build
./lidar_app --config ../config/pipeline_sscrs.json
```

配置 `config/pipeline_sscrs.json` 使用 `bin_source → occupancy_infer → occupancy_visualizer`：

- 输入：`./sscrs_assets/SemanticKITTI/dataset/sequences/08/velodyne`（相对于 `build/`）
- 引擎：`./sscrs_assets/export/dense_head.engine`
- 权重：`./sscrs_assets/export/sscrs_weights.bin`
- 输出 PNG：`build/out/occupancy/occupancy_000000.png` …

每个非空 `(x,y)` 取 z 方向最高的非空语义类别，按 SemanticKITTI 颜色表着色，输出 `512×512` PNG；并在世界原点 `(0,0)` 绘制青色三角形自车（Ego）标记。

### 占用代价地图与规划融合

`occupancy_infer → occupancy_costmap` 将语义占用栅格转换为 `CostmapPacket`，再与检测分支共用规划器：

- 2D BEV 代价图：把 `min_obstacle_z..max_obstacle_z` z 带内的非空语义体素按类别代价投影到 BEV 网格，障碍单元做硬膨胀（`inflation_radius`）并在 `influence_dist` 内按距离线性衰减软代价。
- 3D 代价图：`cost_3d` 逐体素保存类别代价（布局与 `OccupancyPacket` 相同，供 3D 规划扩展使用）。
- 规划器默认使用 2D 代价图；A* 将非 lethal 代价作为加权通行代价，势场法将 local cost 梯度作为斥力，并检测 lethal 碰撞。

`occupancy_costmap` 配置参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `resolution` | `0.2` | 2D BEV 栅格分辨率（m） |
| `inflation_radius` | `0.5` | 障碍物硬膨胀半径（m），膨胀区内为 `lethal_cost` |
| `influence_dist` | `2.0` | 软代价衰减影响距离（m） |
| `min_obstacle_z` | `-2.0` | 2D 投影最小 z（m，含） |
| `max_obstacle_z` | `1.0` | 2D 投影最大 z（m，含） |
| `lethal_cost` | `1.0` | lethal 单元代价 |
| `lethal_threshold` | `0.5` | 判定 lethal / 碰撞的阈值 |
| `class_costs` | 20 项数组 | 语义类别 0..19 的代价（默认道路/空闲 0，人行道 0.25，其他地面/地形 0.15，其余障碍 1.0） |
| `output_dir` | `""`（不保存） | 非空时每帧保存 2D 代价图 `costmap_<frame_id:06>.png`（2× 缩放），需要 OpenCV 编译 |

2D 代价图 PNG 颜色约定：黑色 = 空闲/零代价，黄色→绿色渐变 = 软代价（代价越高越接近绿色），红色 = lethal/膨胀障碍区；世界原点 `(0,0)` 处叠加青色三角形自车（Ego）标记。`cost_3d` 保存在 `CostmapPacket` 中供下游使用，不写 PNG。

联合管线配置 `config/pipeline_sscrs_astar.json`（A*）与 `config/pipeline_sscrs_pf.json`（势场法）通过节点 `infer`（类型 `cloud_fanout`）扇出点云，并行执行：

```
infer(cloud_fanout) -> occ_infer(occupancy_infer) -> costmap(occupancy_costmap) -> planner
infer(cloud_fanout) -> det_infer(detection_infer) -> tracker -> attribute -> planner
```

- 边顺序很重要：配置中 `infer -> occ_infer -> costmap -> planner` 必须排在检测分支边之前，确保规划器在同一帧先收到当前帧 `CostmapPacket` 再收到 `DetectionPacket`。
- 规划器参数 `costmap_cost_weight`：A* 的 costmap 通行代价权重（默认 `2.0`，`new_g = g + step * (1 + weight * cost)`；势场法使用 `repulsive_gain` 缩放 costmap 梯度斥力）。
- 规划器参数 `costmap_only`：为 `true` 时收到 `CostmapPacket` 即刻以空检测结果触发规划（occupancy-only 模式）；为 `false` 时缓存 costmap，由同帧 `DetectionPacket` 触发规划，帧号不匹配或无 costmap 时回退为纯检测规划。

运行：

```bash
cd build
./lidar_app --config ../config/pipeline_sscrs_astar.json
./lidar_app --config ../config/pipeline_sscrs_pf.json

# 在仓库根目录运行联合管线与规划 PNG 自动验证
bash tests/verify_sscrs_planning.sh
```

输出位于 `build/out/sscrs_astar/` 与 `build/out/sscrs_pf/`：检测 `.txt`、2D 代价图 `costmap/costmap_*.png`、BEV 图 `bev/bev_*.png`、规划轨迹图 `trajectory/trajectory_*.png`。单元测试 `planner_costmap`（`tests/sscrs/test_planner_costmap.cpp`）覆盖 A*/势场法的 costmap 避障、`costmap_only` 触发与纯检测向后兼容；`tests/verify_sscrs_planning.sh` 会检查两条管线的轨迹图与代价图落盘数量。

### 时序局部占用地图（跨帧）

`config/pipeline_sscrs_temporal.json` 在每帧 SSC-RS 推理后，通过自车位姿把单帧占用融合到 odom/world 坐标系下的滚动局部地图（默认 `640×640×32`、0.2m，约 128m×128m×6.4m），实现跨帧历史保留、空闲清除、动态目标衰减与窗口回中：

```
source(bin_source) -> infer(cloud_fanout)
infer(cloud_fanout) -> occ_infer(occupancy_infer) -> temporal_map(temporal_occupancy_map)
infer(cloud_fanout) -> pose_estimator(pose_estimator) -> temporal_map
temporal_map -> map_vis(temporal_map_visualizer)
```

运行（输入为 `data/test_1` 的 108 帧点云，输出到 `build/out/temporal_map/`）：

```bash
cd build
./lidar_app --config ../config/pipeline_sscrs_temporal.json
# 自动验证 108 帧、PNG 数量/差异、位姿降级率、历史保留与 FPS
cd ..
bash tests/verify_sscrs_temporal.sh
```

位姿来源（`pose_estimator`）：

- `pose_source: "auto"`（默认）：优先使用外部位姿文件；外部位姿文件只有在首个处理帧存在对应位姿时才启用，否则整段忽略外部文件并改用 LiDAR 里程计，避免中途切换世界系。
- `pose_source: "external"`：仅使用外部位姿，缺帧输出 `valid=false` 并被地图跳过；`pose_source: "lidar_odometry"`：忽略外部位姿文件，仅用 Eigen 点云 ICP 里程计。
- 外部位姿格式：`kitti` 每行 12 个浮点数（行主序 3×4 的 `T_world_lidar`，数据行索引=frame_id，支持 `#` 注释）；`csv` 支持 `frame_id tx ty tz qx qy qz qw` 或 `frame_id` + 12 个矩阵元素；`pose_format: "auto"` 按 `.csv` 扩展名选择 csv，否则 kitti。
- 外部位姿在序列中途缺失时用相对 LiDAR 里程计从上次外部世界位姿继续累计；外部恢复时若与里程计预测差异超过 `pose_reset_translation=1.0m` 或 `pose_reset_rotation_deg=10°`，设置 `reset_map=true` 清空历史后从外部世界位姿重新开始。
- 纯 LiDAR 里程计时首帧 `T_world_lidar = I`；ICP 失败/降级会标记 `degraded=true` 并沿用预测位姿，不崩溃。当前示例配置为满足实时性将 `odom_max_points=2000`、`odom_max_iterations=12`（类默认值仍为 8000/20）。

地图与可视化：

- 每帧遍历 `256×256×32` 占用体素，变换到世界坐标系后与地图体素融合：占用累积置信度、冲突类别衰减不立即翻转、空闲观测衰减清除、时间半衰期衰减；自车偏离窗口中心超过阈值时按整格滚动回中。
- 输出 `build/out/temporal_map/temporal_map_<frame_id:06>.png`：world 坐标系俯视 BEV、20 类 SemanticKITTI 配色，青色三角形为朝向 `ego_yaw` 的 Ego 标记；`scale` 控制像素放大倍数。
- Phase 2 已支持相机着色：`TemporalOccupancySnapshot` 的 `rgb` / `color_valid` / `hasColor()` 由 `enable_color` 与相机标定/图像路径启用，前视相机 RGB 经像素深度缓冲投影到占用体素（详见下方“相机着色与时序 MP4”）；未着色、视野外或被遮挡体素回退 SemanticKITTI 语义色。
- 已知限制：SSC-RS 只覆盖自车前方 51.2m；`data/test_1` 没有真值位姿，集成验收以合成单测精度 + 真实序列的位姿健康度/位移/历史保留/PNG 差异指标为准；时序局部地图尚未直接接入 costmap/规划器，也未实现 3D 实时渲染（当前输出 BEV PNG/MP4）。

#### 相机着色与时序 MP4

`config/pipeline_sscrs_temporal_color.json` 在时序模式基础上开启相机彩色投影（Phase 2）：

```bash
cd build
./lidar_app --config ../config/pipeline_sscrs_temporal_color.json
cd ..
bash tests/verify_sscrs_temporal_color.sh
```

- 相机参数：`enable_color: true`、`camera_image_dir: "../data/test_1/image"`、`calib_velo_to_cam: "../data/test_1/calib_velo_to_cam.txt"`、`calib_cam_to_cam: "../data/test_1/calib_cam_to_cam.txt"`、`camera_index: 2`、`camera_image_digits: 10`、`camera_min_depth: 0.5`。
- 标定与投影：C++ `CameraColorProjector` 解析 KITTI 标定并预合成 3×4 `P = P_rect_02 * R_rect_00 * [R|T]_velo_cam`；按 `frame_id` 读取 `%010llu.png` 彩色图像；对当前帧非空占用体素投影并按像素深度缓冲仅保留最近可见表面，遮挡/视野外/无效深度体素不写入颜色。颜色只保存于地图 `rgb/color_valid` 用于可视化，不改变语义类别、costmap 或规划器；被空闲清除/衰减的体素同步清除颜色。
- 可视化与视频：`temporal_map_visualizer` 支持可选 `video_path`（如 `./out/temporal_map_color.mp4`）与 `video_fps`（默认 10.0），使用 OpenCV `VideoWriter` 写 H.264（`avc1`，不可用时回退 `mp4v`）；未配置 `video_path` 时行为与原 PNG 输出一致。有效相机颜色优先显示，无相机颜色的体素回退 SemanticKITTI 语义色；Ego 标记保持青色。
- 输出：`build/out/temporal_map_color/temporal_map_*.png`（108 帧彩色 BEV）与 `build/out/temporal_map_color.mp4`（108 帧、640×640、10 FPS、H.264/yuv420p）。
- 限制：`data/test_1` 只有前视相机 02，后向/侧向/视野外/被遮挡表面无真实 RGB；相机与 LiDAR 为离线帧对齐；当前参考性能约 4.5–4.8 FPS（含图像读取、投影与 MP4 编码）。

```bash
# 彩色验收会检查 108 张 PNG、MP4 帧数/尺寸、color_updated 统计与非语义调色板像素
bash tests/verify_sscrs_temporal_color.sh
```

#### nuScenes 真实 LiDAR + 6 相机着色（Phase 3）

本机已下载官方 nuScenes `v1.0-mini` 到 `/home/sevnce/dataset/nuscenes`（`samples/LIDAR_TOP` 404 帧、6 路 `samples/CAM_*` 各 404 张、`v1.0-mini/*.json` 标定/位姿/采样元数据、`sweeps/LIDAR_TOP` 3531 帧）。开发期转换工具把原始 nuScenes 转成运行时友好格式（C++ 运行时仍不依赖 Python）：

```bash
python3 tools/nuscenes/prepare_nuscenes_mini.py \
  --nuscenes-root /home/sevnce/dataset/nuscenes \
  --output-dir /home/sevnce/dataset/nuscenes/prepared \
  --scene scene-0103

cd build
./lidar_app --config ../config/pipeline_sscrs_nuscenes_color.json
cd ..
bash tests/verify_sscrs_nuscenes_color.sh
```

转换输出每个场景 `prepared/<scene>/`：

- `pointcloud/%06d.bin`：LiDAR_TOP 原始点云按标定旋转到 ego 朝向（x 前、y 左、z 上、保留 LiDAR 原点），N×4 float32（x,y,z,intensity），供 SSC-RS 输入；
- `images/CAM_FRONT|CAM_FRONT_LEFT|CAM_FRONT_RIGHT|CAM_BACK|CAM_BACK_LEFT|CAM_BACK_RIGHT/%06d.jpg`：6 路相机图像软链接；
- `poses.csv`：按 LiDAR 关键帧 ego_pose 计算的 `T_world_lidar`（首帧 LiDAR 系为世界原点），供 `pose_estimator` 外部位姿模式；
- `cameras.json`：每帧 6 相机 3×4 投影矩阵 `P = K [R|t]_{cam<-proc}`，使用各相机自身时间戳的 ego_pose 做运动补偿，可直接把当前 LiDAR 坐标系点投影到对应相机像素。

运行时：
- `temporal_occupancy_map` 配置 `camera_manifest` 进入多相机模式；颜色投影对象为**地图当前可见占用体素**（包括历史保留表面），逐相机独立像素深度缓冲，6 相机按 `cameras.json` 顺序优先，缺图/坏相机跳过，单相机 KITTI 模式行为不变。
- `nuscenes_color` 配置输出 `build/out/nuscenes_multicam/temporal_map_*.png` 与 `build/out/nuscenes_multicam.mp4`（`scene-0103` 40 帧、640×640、H.264/yuv420p、4 FPS 回放 2 Hz 关键帧、10s、约 1.9MB）。
- 实测 `scene-0103`：40 帧全部 `color_views=6`、每帧 `color_updated>0`、总计约 1897 万次着色；耗时约 16.5s（~2.4 FPS，32 线 LiDAR + SSC-RS 推理 + 6 相机投影/PNG/MP4 编码）。
- 已知限制：SSC-RS 使用 SemanticKITTI 64 线预训练权重，直接用于 nuScenes 32 线存在域差异；SSC-RS 仍只输出前方 `51.2m×51.2m×6.4m` 占用，6 相机可利用历史地图表面着色，但无法生成网络从未观测到的侧后方新几何。

#### FlashOCC 原生占用网格 + 3D 彩色可视化（第二步 A）

`config/pipeline_flashocc_nuscenes_color.json` 通过 `occupancy_file_infer` 回放离线 FlashOCC 的原生 `200×200×16 @ 0.4m` 占用（`grid.json` 提供尺寸/原点元数据），完整保留 80m×80m 覆盖；`temporal_occupancy_map` 使用 `400×400×16 @ 0.4m` 滚动地图（160m 窗口，z 原点由输入占用包 `origin_z` 自动对齐），开启 `color_surface_only` + `reject_sky_colors`；`temporal_map_visualizer` 同时输出 BEV 与 C++ 3D 光线投射彩色占用（未着色/天空遮挡体素为中性灰，无颜色快照回退语义色）。暂不做 FlashOCC TensorRT/MMDeploy 推理生产化：

```bash
# 1. FlashOCC 离线结果 -> 原生 200x200x16@0.4m 占用文件 + grid.json（需 FlashOCC 环境与 prepared/scene-0103）
/home/sevnce/project/Occ/.venv_flashocc/bin/python tools/flashocc/convert_flashocc_to_packets.py \
  --out-dir build/out/flashocc_packets_native

# 2. C++ 管线输出原生 BEV/3D 彩色与语义时序 BEV
cd build
./lidar_app --config ../config/pipeline_flashocc_nuscenes_color.json
./lidar_app --config ../config/pipeline_flashocc_nuscenes_semantic.json
cd ..

# 3. 验收原生网格管线
bash tests/verify_flashocc_nuscenes_native.sh
```

产物：`build/out/flashocc_nuscenes_native/temporal_map_*.png` + `.mp4`（BEV）、`build/out/flashocc_nuscenes_native_3d/temporal_map_3d_*.png` + `.mp4`（3D 彩色占用），语义输出 `build/out/flashocc_nuscenes_native_semantic*`。设计文档见 [FlashOCC 原生网格与 3D 可视化设计](docs/superpowers/specs/2026-12-21-flashocc-native-grid-3d-viz-design.md)；第一步离线对比评估流程与结论保留在 `tools/flashocc/render_flashocc_eval.py` 与 [FlashOCC 离线评估](docs/superpowers/specs/2026-12-21-flashocc-offline-eval.md)。

### 资产与模型准备（首次）

以下资产位于 `build/` 下，默认被 `.gitignore` 忽略：

```bash
# 1. 准备参考环境、SSC-RS 源码、官方权重与 SemanticKITTI 子集
bash tools/sscrs_reference/setup_reference.sh

# 2. 导出运行时权重（SSCR 格式，供 C++/CUDA 读取）
build/sscrs_ref/venv/bin/python tools/sscrs_export.py \
  --weights build/sscrs_assets/weights/weights_epoch_035.pth \
  --out build/sscrs_assets/export/sscrs_weights.bin

# 3. 导出 DenseHead ONNX（纯标准算子，无自定义插件）
build/sscrs_ref/venv/bin/python tools/sscrs_export.py \
  --weights build/sscrs_assets/weights/weights_epoch_035.pth \
  --onnx build/sscrs_assets/export/dense_head.onnx

# 4. 构建 TensorRT DenseHead 引擎
bash tools/build_sscrs_dense_engine.sh

# 5. （可选）生成 Golden fixtures，供单元测试与 parity 验证
build/sscrs_ref/venv/bin/python tools/sscrs_reference/export_fixtures.py
```

### 测试与验收

```bash
# 评估/可视化集成测试（需要先编译 lidar_app）
bash tests/verify_sscrs_files.sh

# 时序局部占用地图集成验收（108 帧 test_1，含可选 MP4）
bash tests/verify_sscrs_temporal.sh

# 相机着色时序地图验收（彩色 PNG + MP4）
bash tests/verify_sscrs_temporal_color.sh

# nuScenes 真实 LiDAR + 6 相机时序着色验收（需先准备 scene-0103）
bash tests/verify_sscrs_nuscenes_color.sh

# FlashOCC 原生 0.4m 占用 + 3D 彩色可视化验收（需先生成 build/out/flashocc_packets_native）
bash tests/verify_flashocc_nuscenes_native.sh

# 全量验收：全部 CTest（开启 OpenCV 时当前 20 项）+ benchmark FPS + SSC-RS/现有检测可视化/时序地图/相机着色回归
bash tests/verify_sscrs_acceptance.sh
```

当前机器（RTX 5060 8GB）参考结果：推理路径 benchmark 约 **18 FPS**（3 帧固定夹具的 argmax 一致率 ≥ 0.9999，参考 mIoU 见 `build/sscrs_assets/fixtures/frame_*/meta.json`）；时序地图管线 108 帧（含 PNG 写盘）参考约 **6.4 FPS**，pose 降级 0 帧，历史保留帧 107/108。

## PLY 体素图导出（tools/to_ply）

`tools/to_ply/sscrs_to_ply.py` 将占用类别栅格（`uint8 [256,256,32]`，x,y,z C-order）转换为彩色 PLY 点云，每个非空体素对应一个顶点：

- 顶点坐标：体素中心 `x = (ix + 0.5)*0.2`，`y = -25.6 + (iy + 0.5)*0.2`，`z = -2.0 + (iz + 0.5)*0.2`
- 顶点属性：`float x, y, z` + `uchar red, green, blue, label`
- 类别 0（empty）和 255（GT invalid）跳过；颜色使用内置 SemanticKITTI 语义 RGB 表
- 默认在世界原点附近附加一个青色自车线框盒（x[-2.0,2.0]、y[-0.9,0.9]、z[-1.6,-0.4]m，`label=255`）；可用 `--no-ego` 关闭
- 依赖：Python 3 + numpy（不依赖 PyYAML/OpenCV）
- 支持 `binary_little_endian`（默认，体积小）与 `ascii` 两种 PLY 格式

### 从 golden fixtures 导出预测图 / GT

```bash
python3 tools/to_ply/sscrs_to_ply.py \
  --fixtures-root build/sscrs_assets/fixtures \
  --out-dir build/out/ply \
  --kinds pred gt \
  --format binary
```

输出：

- `build/out/ply/pred_000000.ply` …（来自 `frame_*/pred_argmax.bin`）
- `build/out/ply/gt_000000.ply` …（来自 `frame_*/target_labels.bin`）

每个 PLY 默认包含青色自车线框标记；如只需语义体素可加 `--no-ego`。

可用 `--frames 0 1 2` 只导出指定帧，或 `--kinds pred` / `--kinds gt` 只导出其中一类。

### 从原始占用栅格 `.bin` 导出

输入文件为 `uint8` 原始数组，长度 `256*256*32 = 2,097,152`，x,y,z C-order（0..19 为类别，0 视为空；255 忽略）。

```bash
# 单个文件
python3 tools/to_ply/sscrs_to_ply.py \
  --input path/to/classes.bin \
  --output build/out/ply/classes.ply \
  --format binary

# 目录批量转换（输出 <stem>.ply）
python3 tools/to_ply/sscrs_to_ply.py \
  --input-dir path/to/raw_grids \
  --out-dir build/out/ply \
  --pattern '*.bin'
```

生成的点云/体素图可直接用 MeshLab、CloudCompare 或 Open3D 打开。例如，当前工作机已将 `data/test_1/pointcloud` 的 108 帧预测结果导出到：

```text
build/out/ply_test1/pred_000000.ply … pred_000107.ply
```

## 性能

| 阶段 | 延迟 | 说明 |
|------|------|------|
| Voxelization + Copy | ~1ms | GPU FP16→FP32 转换 |
| TRT Inference | ~4.5ms | FP32，RTX 3090 |
| PostProcess | <1ms | Anchor 解码 + NMS |
| **合计** | **~6ms/帧** | ~170 FPS |
