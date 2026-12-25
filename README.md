# LiDAR Detection Pipeline

这套 C++17 流水线通过 JSON 配置组合感知、跟踪、建图、规划和控制节点，支持纯 LiDAR、六相机纯视觉和激光与视觉融合。可单独运行感知，也可在高斯自由视角中查看语义占用、目标轨迹和 A* 路径。

[系统架构](#架构) · [快速开始](#快速开始) · [选择运行场景](#选择运行场景) · [管线实现](#管线实现) · [编译与验证](#编译与验证) · [性能](#性能)

[![nuScenes scene-0103 自由视角回放，蓝色 A* 路径绕开前方车辆，红色标出占用区域，紫色框标出跟踪目标](resource/planning.png)](resource/planning.mp4)

[查看规划演示视频](resource/planning.mp4) · [查看原图](resource/planning.png) · [运行配置](config/integrated/pipeline_gaussian_planning.json) · [复现步骤](#自由视角与规划叠加)

画面截自 nuScenes `scene-0103` 回放的第 1.60 秒。红色占用区域由 FlashOCC 在线推理生成，蓝色路径由 A* 在线计算，紫色目标轨迹来自 nuScenes 标注回放。视频为 960 × 540、30 FPS，时长约 4 秒。

## 架构

[动态规划示例](config/integrated/pipeline_dynamic_planning.json)把六路相机和同一帧点云融合为统一语义占用。跟踪器估计运动状态，确认移动的目标进入预测分支。规划器同时检查静态环境和未来各时段的目标位置。

```text
六路相机 ──→ FlashOCC 视觉占用 ──┐
激光雷达 ──→ SSC-RS 语义补全 ────┼──→ 统一语义占用
激光雷达 ──→ 实测障碍与空闲空间 ─┘          │
             ┌──────────────────────────────┴───────────┐
             ↓                                          ↓
        当前帧占用栅格                              语义目标提取
             │                                          ↓
             │                                    3D 目标框拟合
             │                                          ↓
             │       激光雷达 → PointPillars →  目标框匹配与去重（可选）
             │                                          ↓
             │                                    OC-SORT 跟踪
             │                                          ↓
             │                                  速度与运动方向估计
             │                                          ↓
        动静态占用分离 ←────── 已确认的移动目标 ──── 运动状态判定
             ↓                                          ↓
       静态地图时序融合                           未来 3 秒轨迹预测
             ↓                                          │
       BEV 静态代价地图                                 │
             └────────────────→ 时空代价地图 ←──────────┘
                                     ↓
                           路径与速度联合规划
                                     ↓
                     高斯可视化（占用、目标、预测、自车路径）
```

- **检测融合**可选[轻量版](config/integrated/pipeline_dynamic_detection_fast.json)或[完整版](config/integrated/pipeline_dynamic_detection.json)。前者用前向 PointPillars 补充占用聚类，关闭 SSC-RS。后者同时使用 SSC-RS 和前后两次 PointPillars 推理。两者都把融合框送到跟踪、预测和高斯显示，未确认运动的检测框也会约束规划。
- **动态规划**按 0.2 秒间隔预测未来 3 秒，在 15 个时间区间内检查车辆轮廓、转弯半径和加速度约束。无可行候选时输出空轨迹。当前用于离线回放，未连接车辆执行器。
- **原有配置**中的 A* 仍按当前帧规划，在线聚类轨迹只用于显示。首页视频使用另一份标注回放配置。各模式的输入见[管线对照表](#视觉与融合规划)。
- **高斯可视化**以 10 Hz 建图、30 Hz 独立渲染为目标。动态示例用黄色线表示历史轨迹，用橙色虚线和半透明区域表示预测，用蓝色表示自车路径。高斯补点不参与规划。

[查看各配置的输入与输出](#视觉与融合规划) · [查看纯 LiDAR 管线](#纯-lidar-检测与规划) · [运行动态规划](#动态规划与预测回放)

## 快速开始

从仓库根目录运行以下命令，用自带的 10 帧 KITTI 格式点云同时验证检测和占用。需要 Git LFS、Python 3、CMake 3.21 以上、C++17 编译器、Eigen3、CUDA 和 TensorRT。构建选项见[编译与验证](#编译与验证)。若引擎与本机 GPU 或 TensorRT 不兼容，见[模型说明](assets/README.md)。

```bash
git lfs pull
sha256sum -c assets/models.sha256
cmake --preset perception
cmake --build --preset perception -j4
python3 tools/validation/check_configs.py --assets --work-dir build-perception config/occupancy/pipeline_perception.json
(cd build-perception && ./lidar_app --config ../config/occupancy/pipeline_perception.json --async)
```

运行结束时应看到 `Processed 10 frames`。检测结果写入 `output/perception/detections/000000.txt` 至 `000009.txt`。占用分支在内存中生成 `OccupancyPacket`，每帧日志包含 `Inferred frame_id` 和 `voxels=2097152`。这个示例没有规划、控制或显示节点。

FlashOCC 双引擎、两档在线深度引擎及各自的 ONNX 随 Git LFS 分发。FlashOCC 模型目录中保留了[上游许可证](model/flashocc/LICENSE)和[版权及转换说明](model/flashocc/NOTICE.md)。准备场景数据前可用 `python3 tools/validation/check_configs.py --models-only` 检查全部配置引用的运行时模型。

### 选择运行场景

| 目标 | 构建预设 | 配置 | 输入 |
|---|---|---|---|
| 无界面检测与占用 | `perception` | [双分支感知](config/occupancy/pipeline_perception.json) | 自带点云 |
| 查看检测框和轨迹图 | `full` | [SSC-RS 与 A*](config/planning/pipeline_sscrs_astar.json) | 自带点云 |
| 接收实时点云 | `full` | [默认 UDP 管线](config/integrated/pipeline.json) | UDP 2368 端口的原始 XYZI 点云包 |
| 体验自由视角 | `offline-view` 或 `full` | [高斯地图](config/visualization/pipeline_gaussian_view.json) | nuScenes 点云、六路图像、标定和位姿 |
| 纯视觉占用与规划 | `full` | [仅规划](config/planning/pipeline_vision_planning.json) · [规划与高斯显示](config/integrated/pipeline_vision_gaussian_planning.json) | 六相机图像和标定、FlashOCC 双引擎。显示另需位姿和深度引擎 |
| 激光与视觉融合占用 | `full` | [基础融合](config/integrated/pipeline_fusion_gaussian_planning.json) · [加入 SSC-RS](config/integrated/pipeline_fusion_sscrs_gaussian_planning.json) | nuScenes 六相机、点云、位姿、FlashOCC 双引擎和深度引擎，后者另需 SSC-RS |
| 动态避障与速度规划 | `full` | [动态规划](config/integrated/pipeline_dynamic_planning.json) | 与 SSC-RS 融合共用场景、位姿和模型 |
| 检测与占用联合规划 | `full` | [轻量版](config/integrated/pipeline_dynamic_detection_fast.json) · [完整版](config/integrated/pipeline_dynamic_detection.json) | 基础融合加 PointPillars，完整版另需 SSC-RS |
| 在线导航与安全控制 | `full` | [控制链路](config/integrated/pipeline_online_navigation.json) · [3DGS 可视化](config/integrated/pipeline_online_navigation_view.json) | 点云、六相机、全局地图、历史点云与全局路线 |
| 随车滚动建图 | `full` | [轻量版](config/mapping/pipeline_local_mapping_fast.json) · [完整版](config/mapping/pipeline_local_mapping.json) | 与对应的检测融合配置共用输入和模型 |
| 全局增量建图 | `full` | [分块持久化](config/mapping/pipeline_global_mapping.json) | 轻量版输入、固定坐标系外部位姿、SQLite3 开发库 |
| 激光自主定位建图 | `full` | [局部点云配准](config/mapping/pipeline_lidar_mapping.json) | 六路图像、激光点云、SQLite3 开发库，无需外部位姿 |
| 激光辅助建图与规划叠加 | `full` | [高斯地图与 A*](config/integrated/pipeline_gaussian_planning.json) | nuScenes 场景、深度引擎、FlashOCC 双引擎和标注轨迹 |

下文的命令均从仓库根目录开始执行。`lidar_app` 按**进程工作目录**解析配置内的相对路径。命令中的 `(cd build && …)` 只在括号内切换目录，执行完会自动回到仓库根目录。

## 项目结构

| 目录 | 内容 |
|---|---|
| `apps/lidar_app/` | 同步、异步和交互模式入口 |
| `include/lidar_core/` | `core/` 管线、队列和工厂，`messages/` 数据包，`interfaces/` 节点接口 |
| `src/core/` | 节点调度、工厂和管线实现 |
| `src/common/` | CUDA 和 TensorRT 公共代码 |
| `src/nodes/` | 输入、感知、定位、建图、规划、控制、可视化、文件输出和节点注册 |
| `config/` | `detection/` 检测、`occupancy/` 占用、`mapping/` 建图、`planning/` 规划、`visualization/` 回放、`integrated/` 联合示例 |
| `model/`、`assets/` | 模型和引擎、来源与许可说明、Git LFS 文件校验清单 |
| `resource/` | 规划演示视频和参考图 |
| `data/` | 仓库示例点云、本地 `test_1/` 序列和 `replay/` 下的回放输入、位姿、轨迹与深度缓存 |
| `output/` | 运行日志、视频、评估结果、全局地图与定位数据库 |
| `assets/*_assets/`、`external/` | 本地测试资源、参考源码和 Python 环境 |
| `build/`、`build-*/` | CMake 生成文件、程序和库，配置时创建指向运行目录的符号链接 |
| `tests/` | `unit/` 按模块组织的 GTest、`integration/` 诊断程序、`acceptance/` 验收脚本 |
| `tools/` | 导出、回放、验证、基准测试、数据集转换和参考实现 |
| `cmake/`、`3rd_party/` | 依赖查找与第三方库 |
| `docs/` | 算法对比、可视化指南和历史设计记录 |

核心库只负责调度和工厂。节点库在加载时注册类型，并根据接口或具体节点解析参数。新增节点时在所属目录的 CMake 目标中列出源码。旧的公共头文件路径提供转发，新数据源实现 `IPacketSource::readPacket`，原有点云源继续实现 `ISourceNode::readNext`。旧版 `--config ../config/pipeline_*.json` 命令仍可用，直接读取 JSON 的程序请使用分类后的路径。

## 文档

- [模型下载与校验](assets/README.md)
- [自由视角操作和回放](docs/visualization/free_view.md) · [在线深度引擎](docs/visualization/free_view.md#在线深度估计) · [规划路径叠加](docs/visualization/free_view.md#占用与规划路径叠加)
- [在线导航运行链路](docs/algorithms/online_runtime.md)
- [势场法和 A* 的比较](docs/algorithms/compare.md)
- [历史设计](docs/superpowers/specs/) · [实现计划](docs/superpowers/plans/)

## 管线实现

[`lidar_app`](apps/lidar_app/main.cpp) 读取 [JSON 配置](config/)，由 [`Pipeline::buildFromJson`](src/core/pipeline_manager.cpp) 按 `nodes` 中的类型创建节点，再按 `edges` 连线。应用从 `source` 读取点云包或相机帧包，交给 `infer`。单路推理可直接使用模型节点，多路点云处理由 `cloud_fanout` 分发同一帧。

### 视觉与融合规划

以下示例从 nuScenes 文件回放传感器数据，运行时用 TensorRT 从六路图像计算 FlashOCC 占用。各配置的区别在于点云是否参与占用融合、目标轨迹的来源，以及规划器使用哪些输入。

| 配置 | 占用来源 | 规划输入 | 建图几何参考 | 目标轨迹 |
|---|---|---|---|---|
| [纯视觉仅规划](config/planning/pipeline_vision_planning.json) | FlashOCC | 代价地图 | 关闭建图 | 无 |
| [纯视觉与显示](config/integrated/pipeline_vision_gaussian_planning.json) | FlashOCC | 代价地图 | 占用表面 | 占用聚类与跟踪 |
| [基础融合](config/integrated/pipeline_fusion_gaussian_planning.json) | FlashOCC + 点云命中与空闲射线 | 代价地图 | 点云 | 占用聚类与跟踪 |
| [SSC-RS 融合](config/integrated/pipeline_fusion_sscrs_gaussian_planning.json) | 基础融合 + 激光语义补全 | 代价地图 | 点云 | 占用聚类与跟踪 |
| [动态规划](config/integrated/pipeline_dynamic_planning.json) | SSC-RS 融合 | 静态代价地图和分时段预测占用 | 点云和在线跟踪框 | 在线跟踪与运动预测 |
| [轻量检测融合](config/integrated/pipeline_dynamic_detection_fast.json) | 基础融合 | 静态代价地图、检测框与预测占用 | 点云和在线跟踪框 | 占用聚类 + 前向 PointPillars |
| [完整检测融合](config/integrated/pipeline_dynamic_detection.json) | SSC-RS 融合 | 静态代价地图、检测框与预测占用 | 点云和在线跟踪框 | 占用聚类 + 前后向 PointPillars |
| [首页视频](config/integrated/pipeline_gaussian_planning.json) | FlashOCC | 代价地图和标注目标 | 点云 | `track_replay` 回放标注 |

<details>
<summary>展开 SSC-RS 融合配置的节点连线图</summary>

实线对应 JSON 中的节点连线，虚线表示节点从文件读取的额外输入。基础融合省去 SSC-RS 分支。

```mermaid
flowchart TB
    source["LiDAR 点云"] --> infer["同帧分发 cloud_fanout"]
    infer --> sscrs["SSC-RS 激光占用"]
    sscrs --> fusion["占用融合 occupancy_fusion"]
    infer -->|帧号与时间戳| occ_infer["FlashOCC 视觉占用"]
    cameras["六路图像与标定"] -.-> occ_infer
    occ_infer --> fusion
    infer -->|实测点云| fusion
    fusion --> costmap["BEV 代价地图"]
    costmap --> planner["A* 路径规划"]
    fusion -->|语义占用| map_vis["自由视角渲染 30 Hz"]
    planner -->|路径| map_vis
    fusion --> instances["语义聚类与三维框拟合"]
    instances --> instance_tracks["分类别 OC-SORT 跟踪"]
    pose_estimator["外部位姿 poses.csv"] --> instance_tracks
    instance_tracks -->|目标框、速度与轨迹| map_vis
    fusion -->|帧号| pose_estimator
    pose_estimator --> map["高斯建图 10 Hz"]
    infer -->|几何参考| map
    cameras -.->|纹理与在线深度估计| map
    map -->|场景快照| map_vis
```

</details>

[纯视觉模式](#纯视觉占用与规划)由 `flashocc_camera_source` 直接触发 FlashOCC，跳过点云分发和融合。[融合模式](#激光与视觉融合占用)以激光采集时刻为基准，先取得同帧模型预测，再由点云触发 `occupancy_fusion`，在 FlashOCC 的 0.4 米网格中合并证据。两种模式都用 [`OccupancyPacket`](include/lidar_core/messages/packet.h) 向下游传递占用。

在三份使用在线跟踪的 A* 高斯显示配置中，A* **只读取占用代价地图**。这三份配置都关闭了控制输出，跟踪和建图共用 `pose_estimator` 按帧号从 `poses.csv` 读取的外部位姿。

- **规划分支**使用 `occupancy_costmap` 将三维占用投影到鸟瞰代价地图。A* 收到 `CostmapPacket` 就开始规划（`costmap_only=true`），目标点在车前 24 米。规划器通过 `PlanningPacket` 输出路径及其可行性。车辆和行人通过占用影响路径。
- **在线跟踪分支**先用 `occupancy_instance_extractor` 从语义占用拟合三维框，再由 `occupancy_instance_tracker` 结合外部位姿补偿自车运动。跟踪结果只送到 `free_view_visualizer`，不参与规划或高斯建图。详见[占用目标框与跟踪](#占用目标框与跟踪)。
- **建图分支**通过 `gaussian_map` 融合外部位姿、六路图像和几何参考。Depth Anything V2 在线估计的深度仅用于补充场景表面。渲染器将场景快照与同帧占用、目标和路径叠加，深度补点不写回代价地图。

首页视频使用独立的[标注回放配置](#自由视角与规划叠加)。点云触发视觉推理并提供建图几何，`tracks.json` 中的标注目标同时送给 A* 和高斯地图。该配置未启用 `occupancy_fusion` 或在线跟踪。

动态规划配置将跟踪结果同时送入运动预测、高斯建图和渲染。预测结果用于分离静态占用、构建时空代价地图和显示预测轨迹。详见[动态规划与回放评估](docs/algorithms/dynamic_planning.md)。

### 纯 LiDAR 检测与规划

[默认 UDP 管线](config/integrated/pipeline.json)使用 PointPillars 检测、OC-SORT 跟踪和速度估计，将目标送入势场规划器。[SSC-RS 与 A*](config/planning/pipeline_sscrs_astar.json) 和 [SSC-RS 与势场法](config/planning/pipeline_sscrs_pf.json) 额外加入占用分支。

<details>
<summary>展开纯 LiDAR 联合规划配置的节点连线图（A*）</summary>

```mermaid
flowchart TB
    source["LiDAR 点云"] --> infer["同帧分发 cloud_fanout"]
    infer --> occ_infer["SSC-RS 激光占用"]
    occ_infer --> costmap["BEV 代价地图"]
    costmap --> planner["A* 路径规划"]
    infer --> det_infer["PointPillars 检测"]
    det_infer --> tracker["OC-SORT 跟踪"]
    tracker --> attribute["速度估计"]
    attribute --> planner
    attribute --> file_output["检测结果文件"]
    attribute --> bev_vis["检测俯视图"]
    planner --> traj_vis["规划轨迹图"]
    planner --> controller["PID 控制器"]
```

</details>

联合规划器先缓存同帧代价地图，再由跟踪和速度估计后的 `DetectionPacket` 触发规划。快速开始的[双分支感知](config/occupancy/pipeline_perception.json)仅执行占用和检测。[时序局部占用地图](#时序局部占用地图跨帧)是另一组配置，使用位姿对齐多帧占用，维护滚动体素地图。

### 调度与渲染频率

- 默认由主线程读取并处理每帧数据。[`--async`](src/core/async_pipeline.cpp) 将读取和推理分到两个线程，`--queue` 设置有界队列容量，默认 3 帧。[`Node::broadcast`](src/core/node.cpp) 仍按连线顺序依次调用下游节点，因此图中的多个模型按顺序执行。
- 上述高斯规划配置以 **10 Hz 建图、30 Hz 独立渲染** 为目标。融合与动态规划配置还启用 `depth_in_map_worker`，把深度估计放入建图任务。两份 PointPillars 检测融合配置使用 175 ms 显示缓冲，其余上述规划配置使用 250 ms。渲染线程在相邻快照间插值自车位姿。插值不会增加感知或规划的更新次数。详见[调度参数](docs/visualization/free_view.md#10-hz-建图与-30-hz-渲染)和[回放实测](#自由视角与规划)。

### PointPillars 检测数据流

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

最小检测示例对应 [pipeline_simple.json](config/detection/pipeline_simple.json)。

```json
{
    "pipeline": {"id": "lidar_detection_simple"},
    "nodes": [
        {"id": "source", "type": "bin_source",
         "params": {"input_path": "../data", "input_type": "bin"}},
        {"id": "infer", "type": "detection_infer",
         "params": {"model_path": "../model/pointpillar/pointpillar_7728.engine",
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
| `bin_source` | 读取 KITTI 点云文件或接收 UDP 包 | `input_path`、`input_type`（`bin`、`raw_udp` 或 `velodyne`） |
| `detection_infer` | PointPillars 推理 | `model_path`、`score_thresh`、`nms_thresh`、`intensity_divisor`、`rear_pass` |
| `file_output` | 输出检测结果的 .txt 文件 | `output_dir`, `output_type` |
| `bev_visualizer` | BEV 俯视图可视化 | `output_dir` |
| `occupancy_infer` | SSC-RS 纯 LiDAR 语义占用推理 | `model_path`（DenseHead `.engine`）, `weights_path`（`sscrs_weights.bin`） |
| `flashocc_camera_source` | 按帧号和曝光时间回放六相机关键帧及标定 | `camera_manifest` |
| `flashocc_trt_infer` | 六相机 FlashOCC R50 在线预测原生 3D 语义占用 | `camera_engine`、`model_path`、`input_type`（`camera` 或默认 `cloud`，后者需 `camera_manifest`）、可选 `dump_dir`、`max_camera_skew_ms`、`prefetch_images`、`share_images` |
| `occupancy_file_infer` | 离线回放预生成占用栅格（支持 `grid.json` 原生网格元数据） | `input_dir`, `file_pattern`（默认 `%06llu.bin`）, `grid_file`（默认 `grid.json`） |
| `occupancy_visualizer` | 语义占用 BEV PNG 可视化 | `output_dir`, `output_type` |
| `cloud_fanout` | 按连线顺序分发同帧点云 | 可选 `timestamp_manifest` |
| `closed_loop_source` | 为闭环仿真循环读取录制点云，生成单调仿真帧号和时间，并保留原始帧号供相机清单查询 | `input_path`、`loop`、`max_frames`、`start_frame_index`、`frame_period_s`、`start_timestamp_ns` |
| `occupancy_fusion` | 融合点云、激光时刻的 FlashOCC 和可选 SSC-RS | `require_sscrs`、`overlap_sscrs`、`sensor_height_m`、`ground_clearance_m`、`min_free_rays`、`vision_threshold` |
| `occupancy_instance_extractor` | 从语义占用的连通区域拟合三维框，并吸收与已确认聚类连通的单层薄边缘 | `range_m`、`max_instances`、`adaptive` |
| `instance_fusion` | 匹配占用聚类框与 PointPillars 检测框，去重并补框 | `range_m`、`max_instances`、`min_scores` |
| `occupancy_instance_tracker` | 结合外部位姿，分三类运行 OC-SORT 并估算速度 | `iou_threshold`、`max_missed`、`motion_association` |
| `motion_predictor` | 结合位姿和目标速度预测未来位置 | `steps`、`dt`、`coast_seconds`、`confirm_motion`、`stable_motion`、可选 `evaluation_file` |
| `frame_rebase` | 用录制参考位姿和仿真位姿，把三维占用或检测框换算到仿真车当前 LiDAR 坐标系 | `reference_pose_file`、`reference_frame_count`、`reference_start_frame` |
| `vehicle_simulator` | 接收控制器油门、制动和转向，以自行车运动学积分位姿并反馈给在线规划与控制链路 | 初始位姿、初始速度、轴距、速度与加速度限制、前轮转角、转向速率、路线和遥测路径 |
| `static_occupancy` | 分离已确认的移动目标，保留短期静态观测 | `history_seconds`、`clear_all_classes`、`moving_clear_margin_m` |
| `spacetime_planner` | 按时间区间检查预测占用，支持跟驰、减速和换道 | `vehicle_length`、`vehicle_width`、`min_turn_radius`、`half_corridor`、`cruise_speed`、`max_accel`、`max_decel`、`max_lateral_accel`、`standstill_gap`、`desired_headway`、`comfort_decel`、`static_stop_margin` |
| `occupancy_costmap` | 语义占用栅格生成 2D/3D 代价地图，可选保存 2D 代价图 PNG | `resolution`, `inflation_radius`, `influence_dist`, `min_obstacle_z`, `max_obstacle_z`, `lethal_cost`, `lethal_threshold`, `class_costs`, `output_dir` |
| `pose_estimator` | 外部位姿优先 + LiDAR 点云 ICP 里程计兜底，输出 `EgoPosePacket` | `pose_source`, `pose_file`, `pose_format`, `odom_*`, `pose_reset_translation`, `pose_reset_rotation_deg` |
| `temporal_occupancy_map` | 跨帧滚动局部占用地图（融合/空闲清除/衰减/回中/相机着色） | `resolution`, `map_width`, `map_height`, `map_depth`, `recenter_threshold_cells`, `z_recenter_threshold_cells`, `hit_alpha`, `conflict_alpha`, `miss_alpha`, `occupied_threshold`, `min_confidence`, `decay_half_life_s`, `decay_sweep_interval_frames`, `nominal_frame_dt_s`, `use_free_space_clearing`, `max_pending_frames`, `enable_color`, `color_surface_only`, `reject_sky_colors`, `camera_image_dir`, `calib_velo_to_cam`, `calib_cam_to_cam`, `camera_index`, `camera_image_digits`, `camera_min_depth`, `camera_manifest` |
| `temporal_map_visualizer` | 时序局部占用地图 BEV PNG/MP4 可视化（可选 3D 彩色光线投射 PNG/MP4） | `output_dir`, `output_type`, `scale`, `video_path`, `video_fps`, `enable_3d`, `output_dir_3d`, `video_path_3d`, `render3d_width`, `render3d_height`, `view3d_pos`, `view3d_target`, `view3d_fov`, `view3d_max_distance` |
| `tracker` | OC-SORT 跟踪 | `tracker_type`，阈值与寿命参数放在 [`ocsort_config`](config/detection/pipeline_tracked.json) 内 |
| `attribute` | 属性计算 | `dt` |
| `track_replay` | 按帧回放目标框和轨迹 ID | `tracks_file` |
| `astar_planner` | A* 路径规划 | `goal_x`、`goal_y`、`costmap_only`、`costmap_cost_weight` |
| `potential_field_planner` | 人工势场规划 | `attractive_gain`、`repulsive_gain`、`obstacle_influence_dist` |
| `pid_controller` | 配对规划与同帧位姿，输出控制指令并执行超时制动 | `controller_type`、PID 增益、`preview_seconds`、`require_pose`、`max_speed_mps`、`max_plan_latency_ms`、`watchdog_timeout_ms`、`watchdog_interval_ms` |
| `control_output` | 写入控制指令 JSONL 和延迟汇总 | `output_path`、可选的 `summary_path`、`append`、`flush_each` |
| `trajectory_visualizer` | 输出规划轨迹图 | `output_dir` |
| `gaussian_map` | 融合点云或占用表面、位姿、相机纹理与深度补点 | `geometry_source`（`lidar` 或 `occupancy`）、`camera_manifest`、`depth_engine`、`depth_dir`、`surface_dir`、`map_hz`、`depth_in_map_worker` |
| `free_view_visualizer` | 独立渲染与交互，叠加占用、目标轨迹和路径 | `view3d_renderer`、`view3d_render_hz`、`view3d_perception`、`video_path_3d` |

## 编译与验证

基础依赖为 CMake 3.18 以上、C++17 编译器、Eigen3 和 spdlog。仓库包含 nlohmann-json，找不到系统 spdlog 时会尝试下载。使用预设需 CMake 3.21 以上。GPU 模块需 CUDA，推理还需 TensorRT。完整构建需要 OpenCV 及 GTest。Python 3 用于工具与配置检查。

| 预设 | 目录 | 用途 |
|---|---|---|
| `full` | `build/` | 完整流水线、测试与基准程序 |
| `perception` | `build-perception/` | 无界面检测、跟踪、属性和占用，无 OpenCV、规划及控制 |
| `offline-view` | `build-offline-view/` | 使用 CUDA、OpenCV 和原始点云或缓存数据渲染，无 TensorRT。选择 `pipeline_gaussian_view.json` |

### 运行数据与构建目录

首次配置时，CMake 将构建目录中的 `out`、`logs` 分别链接到仓库的 `output/`、`output/logs/`。各预设共享输出目录，同名视频可能被覆盖。配置从 `../data/replay/` 读取已准备的场景，模型继续使用 `../model/`。运行命令的工作目录保持不变。

从旧版本升级时，先停止正在写入地图和日志的进程。若原构建目录内有实际数据，先预览并迁移，再重新配置所用的预设。

```bash
python3 tools/migrate_runtime.py
python3 tools/migrate_runtime.py --apply
cmake --preset full
python3 tools/validation/check_configs.py --assets
```

迁移脚本处理三个标准构建目录，遇到同名数据会停止，保留已有文件。旧回放路径保留兼容链接。自定义构建目录或单独放入构建目录的文件需另行检查。确认迁移后可以清理整个构建目录并重新编译。**不要通过 `build/out/` 或 `build/logs/` 清空内容**，这些路径会直接操作持久化数据。运行数据由本机保存，Git 不会备份它们。

### 完整构建与基础测试

基础测试无需下载数据集或生成参考张量。`-E` 跳过 8 个需要 SSC-RS 参考数据的测试。

```bash
cmake --preset full
cmake --build --preset full -j4
python3 tools/validation/check_configs.py
ctest --preset full -E '^(weights|sparse_ops|preprocess|sparse_conv|semantic_branch|dense_engine|sscrs_engine|occupancy_infer_node)$'
```

要运行包括参考张量校验在内的全部测试，请先[准备 SSC-RS 测试资源](#ssc-rs-测试资源)，再执行 `ctest --preset full`。仅下载 Git LFS 模型不会生成参考张量。

未使用预设时可运行 `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`。编译器由 CMake 自动查找，首次配置可通过 `CXX`、`CUDACXX` 或对应的 CMake 变量指定。默认 CUDA 架构为 86，可传 `-DCMAKE_CUDA_ARCHITECTURES=89` 等参数。非标准 TensorRT 安装可设置 `TensorRT_Inc` 和 `TensorRT_Lib`。若旧缓存中的 Release 优化参数为空，运行 `cmake --preset full -U CMAKE_CXX_FLAGS_RELEASE` 后重新构建。

可用 `WITH_DETECTION`、`WITH_OCCUPANCY`、`WITH_TRACK`、`WITH_ATTRIBUTE`、`WITH_PLANNER`、`WITH_CONTROL` 选择业务模块。关闭 `WITH_VISUALIZATION` 可保留 OpenCV 的相机投影，关闭 `WITH_OPENCV` 会同时关闭可视化。自由视角和在线深度由 `WITH_FREE_VIEW`、`WITH_DEPTH_TRT` 控制。关闭 `BUILD_TESTING` 可免去 GTest，关闭 `BUILD_BENCHMARKS` 可跳过基准程序。

`check_configs.py` 检查节点 ID、连线、可达性和必要参数。加 `--assets` 检查输入文件及目录，默认工作目录为 `build/`。可指定单个或多个 JSON。完整验收需要按各章节准备数据集和缓存，结构检查不要求这些文件存在。

## 运行

### 文件回放

使用 `full` 预设编译后，以下两条命令分别输出检测文本和带跟踪的俯视图。

```bash
(cd build && ./lidar_app --config ../config/detection/pipeline_simple.json)
(cd build && ./lidar_app --config ../config/detection/pipeline_final.json)
```

### UDP 输入

直接运行 `lidar_app` 会加载 [默认配置](config/integrated/pipeline.json)，监听 UDP 2368 端口。使用仓库中的发送脚本做本机回环测试时，先在一个终端启动循环发送。脚本依赖 NumPy。

```bash
python3 tools/replay/send_bin_raw_udp.py data/ --loop --fps 10
```

再在另一个终端启动接收端。去掉 `--async` 即可同步运行。停止发送后，异步接收端在约 5 秒内没有新帧时退出。

```bash
(cd build && ./lidar_app --async)
```

`raw_udp` 读取项目自定义的 XYZI 包。接收 Velodyne 数据包时选择 [Velodyne 配置](config/detection/pipeline_velodyne.json)。

### 纯视觉占用与规划

使用 `full` 构建和 [FlashOCC 双引擎](#flashocc-原生占用与三维可视化)。只需准备 nuScenes mini 六路相机图像、标定和位姿元数据。纯视觉模式跳过点云转换和标注轨迹导出。相机清单以左前相机曝光时间为准，按相机各自的位姿补偿曝光时差。回放用的虚拟参考点在车体坐标系中为 `(1.0, 0, 1.84)` 米。

```bash
python3 tools/nuscenes/prepare_nuscenes_mini.py --camera-only --scene scene-0103
(cd build && ./lidar_app --config ../config/planning/pipeline_vision_planning.json)
```

[仅规划配置](config/planning/pipeline_vision_planning.json)由相机帧直接触发 FlashOCC。A* 设置 `costmap_only=true`，逐帧根据占用代价地图规划，在日志中输出路径点数和可行性。运行时无需 `poses.csv`、深度引擎、激光点云或目标框。此示例没有在线目标跟踪，未接入控制器。

[高斯显示配置](config/integrated/pipeline_vision_gaussian_planning.json)另外使用 294 档[在线深度引擎](docs/visualization/free_view.md#在线深度估计)，根据 FlashOCC 预测表面估计单目深度的米制尺度。建图使用相机曝光时刻的外部位姿 `poses.csv`，尚未实现视觉里程计。可视化深度误差不会写入 A* 代价地图。

```bash
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_vision_gaussian_planning.json)
bash tests/acceptance/verify_free_view_realtime.sh --vision
```

录制结果写入 `output/vision/planning.mp4`。加 `--interactive` 可在桌面查看。验收脚本在不含激光点云和轨迹文件的临时目录内运行两份配置，核对六路深度、占用、规划和渲染结果。

### 占用目标框与跟踪

[纯视觉和两种融合显示配置](#视觉与融合规划)均启用在线目标框。紫色框显示车辆、行人和两轮目标，标签包含类别、ID 和估计速度。这条分支从语义占用提取目标，独立于 PointPillars 检测。

聚类范围默认为 40 米，最多保留最近的 96 个目标。相邻车辆可能合并，远处稀疏目标可能漏检。速度由同一目标的世界坐标位移和采集时间估算。详见[显示规则与限制](docs/visualization/free_view.md#在线目标框与轨迹)。

### 激光与视觉融合占用

[基础融合](config/integrated/pipeline_fusion_gaussian_planning.json)将激光实测障碍和射线经过的空间用于修正 FlashOCC。[SSC-RS 融合](config/integrated/pipeline_fusion_sscrs_gaussian_planning.json)额外使用同一帧点云做三维语义补全。两者都从融合结果生成代价地图，用 A* 规划前方 24 米的路径，并把同帧占用和路径叠加到高斯画面。两份配置均关闭标注框回放和车辆控制。建图使用外部位姿，显示用的单目深度不会写入规划。

准备 `full` 构建、[FlashOCC 双引擎](#flashocc-原生占用与三维可视化)和 [294 档深度引擎](docs/visualization/free_view.md#在线深度估计)。SSC-RS 版还需要 `model/sscrs/` 下的 `dense_head.engine` 和 `sscrs_weights.bin`。请用下面的命令重新生成带逐相机时间戳和激光时刻标定的独立场景目录。

```bash
python3 tools/nuscenes/prepare_nuscenes_mini.py --scene scene-0103 --output-dir data/replay/fusion
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_fusion_gaussian_planning.json)
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_fusion_sscrs_gaussian_planning.json)
```

输出依次为 `output/fusion/planning.mp4` 和 `output/fusion/sscrs_planning.mp4`。运行以下命令验收 40 帧占用、规划、路径叠加和 10 Hz 建图、30 Hz 渲染的回放目标。

```bash
bash tests/acceptance/verify_free_view_realtime.sh --fusion raw
bash tests/acceptance/verify_free_view_realtime.sh --fusion sscrs
```

**融合规则**

- 每路相机按自身位姿投影至激光采集时刻的车体坐标系。相机与激光的最大允许时间差为 60 ms。车体运动补偿无法消除运动目标自身的位移。点云按帧号从清单获取时间，必须来自同一场景。将 `infer → fusion` 连线放在各占用推理分支之后，点云到达时检查帧号和时间戳，缺少结果或时间不一致时停止处理。
- 在 FlashOCC 的 0.4 米网格中，沿径向估计地面并剔除自车回波。高出局部地面 0.25 米、同体素或上下相邻体素至少两次回波支持的障碍优先。独立的 `evidence` 字段让没有语义类别的命中也能进入代价地图。至少 4 条射线穿过且没有实测障碍时，才允许清除最高类别 softmax 分数低于 0.65 的静态障碍。射线不会清除车辆和行人类。每帧重新计算，不沿用上一帧的障碍。
- SSC-RS 只覆盖前方 51.2 米、左右各 25.6 米。在重叠区按物理坐标取 8 个 0.2 米子体素，至少 5 个预测同一障碍类别才采纳。可为实测障碍赋类，也可在实测邻域内视觉置信度低且无射线穿过的位置补全。SSC-RS 预训练数据为 SemanticKITTI，迁移到 nuScenes 32 线点云的精度尚未标定。
- 日志 `[Fusion]` 中 `hits` 是实测障碍体素数，`added` 和 `cleared` 是相对视觉新增和清除的体素数，`ssc_labels` 和 `ssc_added` 分别表示 SSC-RS 为实测障碍赋类和额外补全的数量。`fusion_ms` 只统计融合计算。体素数量变化和规划成功帧数不能衡量占用精度。

### 动态规划与预测回放

使用 `full` 构建和[激光与视觉融合占用](#激光与视觉融合占用)中 SSC-RS 版的模型及场景。使用同一份 `data/replay/fusion/scene-0103` 数据，无需标注文件。

```bash
python3 tools/validation/check_configs.py --assets config/integrated/pipeline_dynamic_planning.json
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_dynamic_planning.json)
bash tests/acceptance/verify_free_view_realtime.sh --dynamic
```

视频写入 `output/fusion/dynamic_planning.mp4`。加 `--interactive` 可交互查看。左上角显示规划距离和起止速度。验收会核对 40 帧的占用、预测、路径与显示匹配情况，并检查实测频率和漏帧数。多场景复现命令、精度指标和限制见[回放评估](docs/algorithms/dynamic_planning.md)。

#### 加入 PointPillars 检测

准备同一份 `scene-0103` 和 `model/pointpillar/pointpillar_7728.engine`。优先体验实时显示可先运行轻量版。视频分别写入 `output/fusion/dynamic_detection_fast.mp4` 和 `output/fusion/dynamic_detection.mp4`。

```bash
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_dynamic_detection_fast.json)
(cd build && ./lidar_app --async --config ../config/integrated/pipeline_dynamic_detection.json)
bash tests/acceptance/verify_free_view_realtime.sh --detection fast
bash tests/acceptance/verify_free_view_realtime.sh --detection full
```

两份检测融合配置均启用运动关联和速度平滑。nuScenes mini 全部 10 个场景共 404 帧，使用相同的检测框对照，轻量版的 ID 切换从 158 次降至 75 次，完整版从 183 次降至 82 次。两版仍有漏检和错配。参见[检测融合对比](docs/algorithms/dynamic_planning.md#检测融合对比)和[跟踪与预测同帧对照](docs/algorithms/dynamic_planning.md#跟踪与预测同帧对照)。

在 RTX 5060 上开启在线深度和高斯录制，点云分发到规划完成的平均耗时在完整版从 96.09 ms 降至 89.34 ms，轻量版从 63.17 ms 降至 55.87 ms。完整版仍有部分帧超过 100 ms。详见[感知与规划延迟](docs/algorithms/dynamic_planning.md#感知与规划延迟)。

在 RTX 5060 上回放 `scene-0103`，显示缓冲从 250 ms 缩短至 175 ms 后，点云分发到地图首次写入视频的平均延迟在完整版从 340 ms 降至 262 ms，轻量版从 333 ms 降至 257 ms。完整版循环回放 400 帧，实测建图 10.00 Hz、渲染 30.01 Hz，未漏渲染。以上是文件回放数据，详见[测试条件与分段延迟](docs/algorithms/dynamic_planning.md#点云分发到首次输出的延迟)。

### 随车滚动局部地图

[轻量版](config/mapping/pipeline_local_mapping_fast.json)和[完整版](config/mapping/pipeline_local_mapping.json)分别沿用对应的检测融合配置，把本帧融合占用和自车位姿送入独立建图任务。完整版额外运行 SSC-RS 和后向 PointPillars 检测。左下角显示 128 m × 128 m 的局部鸟瞰图，蓝线记录自车行驶轨迹，箭头指示车头朝向。高斯画面和鸟瞰图使用相同帧号、时间戳及位姿来源。

```bash
(cd build && ./lidar_app --async --config ../config/mapping/pipeline_local_mapping_fast.json)
(cd build && ./lidar_app --async --config ../config/mapping/pipeline_local_mapping.json)
bash tests/acceptance/verify_free_view_realtime.sh --local-map fast
bash tests/acceptance/verify_free_view_realtime.sh --local-map fast --loops 10
bash tests/acceptance/verify_free_view_realtime.sh --local-map full --loops 10
```

RTX 5060 上的 400 帧循环回放中，轻量版建图 9.98 Hz、渲染 29.87 Hz。完整版建图 9.21 Hz，低于 9.5 Hz 验收门槛。实时回放建议优先使用轻量版。

视频写入 `output/local_mapping/` 下的 `local_mapping_fast.mp4` 和 `local_mapping.mp4`。两份配置使用外部位姿，保留滚动窗口内的静态观测，规划继续使用原有静态占用、动态预测和代价地图。窗口之外的体素会被丢弃。详见[地图更新、显示与验收](docs/algorithms/local_mapping.md)。

### 全局增量建图

[全局配置](config/mapping/pipeline_global_mapping.json)在轻量版上分开保存 0.1 m 激光实测几何和 0.4 m 静态语义占用。写入几何层前，`static_cloud` 过滤当前运动框内高于地面的回波，并保留近地面回波。低速车辆和漏检目标仍可能留下残影。车辆驶离时保存地图块，返回或重启时自动恢复。两套全局建图配置均在线融合六路相机颜色，随车加载附近地图块，按局部点密度、拟合误差和多帧置信度[在线调整高斯尺度、方向、不透明度与颜色](docs/algorithms/global_mapping.md#实测表面的方向与形状)，并用上一帧激光校正当前深度纹理。外部位姿配置还启用了[激光约束的在线高斯优化](docs/algorithms/global_mapping.md#激光约束的在线高斯优化)，利用六路相机和 CUDA 稀疏可微渲染，在激光表面约束下调整静态高斯的颜色、不透明度、尺度、法向和位置，并在点数预算内分裂高残差高斯。它还使用 5 个历史关键帧、激光校正的在线深度和[一阶球谐方向颜色](docs/algorithms/global_mapping.md#trt-深度补点和方向颜色)补充静态表面。补点仅用于显示。[同帧画面对照](docs/algorithms/global_mapping.md#同帧画面对照)可检查最终显示效果。跟踪目标按自身坐标融合历史点，车辆与立面使用当前激光回波校正纹理深度。每辆车独立缓存最近 5 帧的实测点颜色，只补充当前视角下该车可见区域的空洞。路面纹理独立保留 10 帧。每块最多保存 4 个视角的实测点颜色，重启后可继续使用。虚拟相机按视角和距离选择历史观测，结合跟踪框和邻域深度过滤被遮挡的高斯点，再用可见的历史颜色和上一帧背景为遮挡空洞补色，仅用于显示。详见[跟车画面参数](docs/visualization/free_view.md#纹理与跟车画面)。

安装 SQLite3 开发库后重新配置和编译 `full`，并[准备 nuScenes 场景](#nuscenes-场景准备)。从仓库根目录执行以下命令。

```bash
(cd build && ./lidar_app --async --config ../config/mapping/pipeline_global_mapping.json)
python3 tools/visualization/export_global_map.py output/global_mapping/scene-0103-static.sqlite3 --output output/global_mapping/export
```

视频位于 `output/global_mapping/global_mapping.mp4`。更换场景或位姿原点时请同时修改 `map_frame` 和 `global_map_path`。激光自主定位和外部位姿两种配置均已启用双层建图。

| 查看内容 | 导出文件 |
|---|---|
| 实测几何，按激光反射强度显示 | `geometry.ply` |
| 实测点按同格静态语义着色，未分类点保留灰度 | `semantic_surface.ply` |
| 六路相机真彩色点云 | `rgb_surface.ply` |
| 真彩色点云，额外保留静态语义编号 | `semantic_rgb_surface.ply` |
| 有激光邻域支持的语义体素与俯视图 | `lidar_neighborhood.ply`、`global_map.png` |
| 完整静态语义占用，含预测补全 | `global_map.ply`、`semantic_occupancy.png` |
| 历次行驶轨迹 | `trajectory.csv` |

查看真实外观可打开 `semantic_rgb_surface.ply`。默认从数据库分块导出在线融合的颜色，无需重新读取图像。未着色点使用强度灰度，标记为 `rgb_valid=0`。旧库或需要对照单次行驶时，可在导出命令后加 `--rgb-scene data/replay/fusion/scene-0103` 指定原始数据，在另一个输出目录重新投影。

查看几何细节优先打开 `semantic_surface.ply`。需要减少单次回波时，在导出命令后加 `--min-observations 2` 并选择另一输出目录。旧数据库没有激光层时仍按原格式导出，重新回放后才有实测点。详见[分块存储与验收](docs/algorithms/global_mapping.md)。

### 全局地图离线导航模拟

[离线导航程序](apps/navigation_sim/main.cpp)直接读取全局地图 SQLite，在持久化的类别 9 道路上按车辆宽度和安全余量规划全局 A* 路线，再用纯追踪控制器和自行车运动学模型闭环更新已知初始位姿。未知区域和非道路格禁止通过，路线会避开阻断路段并检查完整车身是否留在道路内。默认闭环只检查静态道路，不包含交通规则、实时重定位或实车控制接口。

```bash
cmake --build build --target navigation_sim -j4
./build/navigation_sim \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --map-frame scene-0796/continuous --start 0,0,0 --goal 236.03,-8.80 \
  --output output/navigation/offline-scene-0796 \
  --vehicle-width 1.9 --vehicle-length 4.5 --wheelbase 2.7 --safety-margin 0.25 \
  --snap-radius 2.5 --max-speed 6 --max-accel 1.5 --max-decel 2.5 \
  --max-lateral-accel 1.2 --max-steer 0.5 --steering-rate 1 --dt 0.1 \
  --goal-tolerance 1 --max-steps 3000 --lookahead-min 2 --lookahead-gain 0.8 \
  --lookahead-max 8 --speed-gain 1.2 --max-cross-track 2
```

程序输出 `route.csv`、`trajectory.csv` 和 `summary.json`。本机示例中，两段约 236 m 和 252 m 的地图路线分别以 42.8 s 和 45.4 s 闭环到达，最大横向偏差为 0.21 m 和 0.43 m。参数、地图假设和限制见[全局地图离线导航模拟](docs/algorithms/offline_navigation.md)。

使用 `--local-planning` 可按车辆反馈滚动规划并保存 `local_plans.csv`，也可用 `--route` 载入已有路线。时空规划节点支持通过 `global_route_csv` 引入同一历史地图中的路线，依赖有效重定位。详见[路线跟踪与局部规划](docs/algorithms/offline_navigation.md#全局路线与局部规划)。

可选用 `record_perception` 录制融合代价地图与目标预测，再用 `navigation_sim --perception` 按时间回放。正常候选均不可行时逐步检查制动和停车，连续两轮恢复可行后重新跟踪。无法验证制动区间时模拟中止。详见[动态感知回放](docs/algorithms/offline_navigation.md#融合占用与动态目标回放)。

使用 [世界坐标系离线场景](docs/algorithms/offline_navigation.md#世界坐标系离线场景) 的 `--world-replay` 可利用整段录制构建静态障碍和分时目标，仿真车可离开录制车当前帧的感知范围。该模式使用后续帧，不能代表在线预测效果。默认在录制结束时停止，指定 `--world-tail-s` 可冻结末帧进行停车实验。

离线导航结果可生成 1440 × 900 双视图 MP4、静态预览和无需网络的交互式 HTML：

```bash
python3 tools/visualization/render_navigation.py \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --route output/navigation/offline-scene-0796/route.csv \
  --trajectory output/navigation/offline-scene-0796/trajectory.csv \
  --output output/navigation/offline-scene-0796/visualization
```

输出为 `navigation.mp4`、`navigation.html`、`preview.png` 和 `visualization.json`。页面支持播放、暂停、时间轴和倍速，并同时显示全图路线、车辆跟随区域及遥测数据。详见[全局导航离线可视化](docs/visualization/navigation_replay.md)。

自由视角节点还可把同一份 `route.csv`、`trajectory.csv` 和 `summary.json` 叠加到实际 3DGS 视频：青色贴地路线、橙色闭环轨迹、三维仿真车辆线框和路线进度状态条均按世界坐标投影。在 [全局建图配置](config/mapping/pipeline_global_mapping.json) 的 `map_vis` 中填写 `view3d_navigation_route`、`view3d_navigation_trajectory` 和可选的 `view3d_navigation_summary`。将 `view3d_navigation_local_plans` 指向同一次仿真的 `local_plans.csv`，可显示绿色局部预测轨迹和黄色前视目标。默认叠加使用当前记录车辆在全局路线上的空间进度选择仿真车辆状态。设置 `view3d_navigation_simulation=true` 并保持离线高斯跟随与 `view3d_render_hz=0`，可按轨迹 `time_s` 和 `video_fps` 回放，录制结束后冻结背景并继续显示仿真尾段。叠加不改变规划或控制。详见[3DGS 全局导航叠加](docs/visualization/navigation_3d_overlay.md)。

### 在线导航运行链路

[在线导航配置](config/integrated/pipeline_online_navigation.json)把点云分发、FlashOCC 融合占用、LiDAR 子图定位与历史回访、目标跟踪和预测、静态代价地图、时空规划、安全控制器及控制遥测接入同一条异步流水线。控制器严格配对同帧规划和位姿，允许两者以任意顺序到达，并检查规划时限、轨迹有效性、帧号连续性和看门狗超时。

定位降级、匹配位姿缺失、规划不可行、轨迹非有限或超时都会输出 `emergency=true`、`valid=false`、`brake=1`、`throttle=0` 的安全制动包。正常跟踪、制动和保持指令写入 `build/out/online_navigation/control_commands.jsonl` 及汇总文件。控制链路与 3DGS 显示分支保持独立。运行前需准备历史地图和 `global_route_csv`，命令与实测结果见[在线导航运行链路](docs/algorithms/online_runtime.md)。

需要画面时使用[在线导航 3DGS 配置](config/integrated/pipeline_online_navigation_view.json)，除车辆控制链外增加高斯背景、局部占用地图、规划路径、目标预测和控制状态条。视频输出为 `build/out/online_navigation/online_navigation_3d.mp4`，顶部控制条实时显示 `TRACKING`、`BRAKING`、`HOLD` 或红色 `EMERGENCY` 以及速度、油门、制动、转向和延迟。

### 在线感知闭环仿真

[在线感知闭环配置](config/integrated/pipeline_closed_loop_navigation.json)把 FlashOCC、PointPillars、融合占用、跟踪预测、时空规划、PID 控制和自行车模型接成同一闭环。`vehicle_simulator` 用控制指令更新车辆位姿，`frame_rebase` 根据同帧录制位姿把三维占用和目标框重投影到仿真车当前坐标系，使下一帧在线推理继续参与决策。

```bash
(cd build && ./lidar_app --async --queue 1 \
  --config ../config/integrated/pipeline_closed_loop_navigation.json)
```

使用脚本可以自行设置全局地图坐标系中的起点和终点。脚本会调用 `navigation_sim` 生成路线、选择最近的录制起始帧、生成闭环配置并启动 `lidar_app`。增加 `--render` 后还会生成二维 MP4 和可交互 HTML。

```bash
python3 tools/closed_loop/run_closed_loop.py \
  --start 57.307511,54.195006,0.819952 \
  --goal 125.533119,127.306335 \
  --output output/closed_loop/custom-scene-1077 \
  --render
```

默认 `scene-1077` 路线在 340 帧内于约第 310 帧到达终点，在线 FlashOCC 和 PointPillars 各执行 340 次，最高速度约 12.5 m/s，最大横向偏差约 2.3 m。自定义 100 米测试路线约在第 170 帧到达，最大横向偏差约 0.8 m。实现和输入边界见[在线导航运行链路](docs/algorithms/online_runtime.md#在线感知闭环仿真)。

### 激光自主定位建图

[激光定位配置](config/mapping/pipeline_lidar_mapping.json)从原始激光点云估计自车位姿，供语义建图、跟踪、预测和高斯显示使用。相机仍参与占用推理和可视化。此配置以首帧激光坐标为原点，每次启动创建独立数据库，适用于单次行驶回放。

```bash
(cd build && ./lidar_app --async --config ../config/mapping/pipeline_lidar_mapping.json)
python3 tests/acceptance/verify_lidar_mapping.py
```

视频位于 `output/localization/lidar_mapping.mp4`。日志中的 `[GlobalMap] session_path` 给出本次数据库路径。验收脚本在回放结束后使用 `poses.csv` 评估漂移。详见[激光里程计与误差评估](docs/algorithms/lidar_localization.md)。

### 回环优化与历史地图回访

录制完一趟激光自主定位轨迹后，可以离线检测回环并重建全局地图。回访配置实时匹配历史点云，使用历史道路给已通过碰撞检查的候选轨迹评分。定位不可靠时自动停用道路参考。

从仓库根目录运行以下命令。需要 NumPy、SciPy 和保留原始点云的场景目录。`--output` 指向新目录，示例选取最近一次 scene-0103 录制。

```bash
db=$(ls -t output/localization/scene-0103-*.sqlite3 | head -1)
python3 tools/mapping/optimize_map.py "$db" --output output/graph
(cd build && ./lidar_app --async --config out/graph/rebuild.json)
(cd build && ./lidar_app --async --config out/graph/revisit.json)
```

默认保留坡度。只有在已知路面近似平坦且已知首帧坐标系中的法向量时，才建议添加 `--plane-normal NX NY NZ`。详见[回环、重定位与误差说明](docs/algorithms/lidar_localization.md#回环与高度约束)。

### 自由视角与规划叠加

先[准备 nuScenes 场景](#nuscenes-场景准备)。只查看点云与相机融合效果时，可用 `offline-view` 预设，无需 TensorRT。交互模式需要图形桌面，移除 `--interactive` 会按配置录制视频。

```bash
cmake --preset offline-view
cmake --build --preset offline-view -j4
(cd build-offline-view && ./lidar_app --config ../config/visualization/pipeline_gaussian_view.json --interactive)
```

查看规划叠加时，使用 `full` 构建，并按[在线深度估计](docs/visualization/free_view.md#在线深度估计)准备 294 档深度引擎，再按 [FlashOCC 在线推理](#flashocc-原生占用与三维可视化)准备场景、轨迹和两个占用引擎。运行前可单独检查这个配置。

```bash
python3 tools/validation/check_configs.py --assets config/integrated/pipeline_gaussian_planning.json
(cd build && ./lidar_app --config ../config/integrated/pipeline_gaussian_planning.json --async --interactive)
```

按 `P` 切换全部图层、仅路径或关闭叠加。移除 `--interactive` 后视频写入 `output/free_view/planning.mp4`。

## 模型转换

仓库已提供 PointPillars ONNX 和引擎。仅重新构建引擎时可直接使用 ONNX。重新导出 ONNX 需要另行准备 OpenPCDet 和 `$OPENPCDET_ROOT/ckpt/pointpillar_7728.pth`。以下命令会更新 `model/pointpillar/` 下的对应文件。

### 导出流程

```bash
repo="$PWD"
export OPENPCDET_ROOT=/path/to/OpenPCDet
(cd "$OPENPCDET_ROOT/tools" && python3 "$repo/tools/export/export_pointpillar_trt.py")
trtexec --onnx=model/pointpillar/pointpillar_7728.onnx \
    --saveEngine=model/pointpillar/pointpillar_7728.engine \
    --memPoolSize=workspace:4096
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
x y z w l h rt class_id score track_id vx vy speed heading
```
前 9 列依次表示中心坐标、尺寸、朝向角（弧度）、类别 ID 和置信度。后 5 列为跟踪 ID、平面速度分量、速率和运动方向。未跟踪时 `track_id` 默认为 `-1`，未计算的运动属性默认为 `0`。

## BEV 可视化

`bev_visualizer` 生成俯视 BEV 图像（PNG），显示点云（灰度）和检测框（彩色），z > -1.5m 的框高亮显示；在 LiDAR 世界原点绘制青色三角形自车（Ego）标记。

## SSC-RS 语义占用预测（纯 LiDAR）

**SSC-RS**（`Jieqianyu/SSC-RS`，MIT）使用单帧 LiDAR 点云预测三维语义占用。

- 输入：KITTI 风格 `.bin` 点云（`x, y, z, intensity`）
- 输出栅格：`256 × 256 × 32`（x, y, z，单位体素 0.2 m）
  - x：`[0, 51.2]` m，y：`[-25.6, 25.6]` m，z：`[-2.0, 4.4]` m
- 20 类（0 = empty，1..19 = SemanticKITTI 语义类，按上游 `learning_map_inv` 顺序）
- 输出 `OccupancyPacket.classes`：长度 `256*256*32` 的 `uint8` 数组，索引 `(x*256 + y)*32 + z`

### 运行

此配置读取 SemanticKITTI 序列 08，需先通过[参考环境脚本](#ssc-rs-测试资源)准备点云。只使用仓库内的 10 帧点云可直接运行[快速开始](#快速开始)。

```bash
(cd build && ./lidar_app --config ../config/occupancy/pipeline_sscrs.json)
```

配置 `config/occupancy/pipeline_sscrs.json` 使用 `bin_source → occupancy_infer → occupancy_visualizer`：

- 输入：`../assets/sscrs_assets/SemanticKITTI/dataset/sequences/08/velodyne`（相对于 `build/`）
- 引擎：`../model/sscrs/dense_head.engine`
- 权重：`../model/sscrs/sscrs_weights.bin`
- 输出 PNG：`output/occupancy/occupancy_000000.png` …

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

联合管线配置 `config/planning/pipeline_sscrs_astar.json`（A*）与 `config/planning/pipeline_sscrs_pf.json`（势场法）通过节点 `infer`（类型 `cloud_fanout`）分发点云，先计算占用代价，再处理检测。

```
infer(cloud_fanout) -> occ_infer(occupancy_infer) -> costmap(occupancy_costmap) -> planner
infer(cloud_fanout) -> det_infer(detection_infer) -> tracker -> attribute -> planner
```

- 边顺序很重要：配置中 `infer -> occ_infer -> costmap -> planner` 必须排在检测分支边之前，确保规划器在同一帧先收到当前帧 `CostmapPacket` 再收到 `DetectionPacket`。
- 规划器参数 `costmap_cost_weight`：A* 的 costmap 通行代价权重（默认 `2.0`，`new_g = g + step * (1 + weight * cost)`；势场法使用 `repulsive_gain` 缩放 costmap 梯度斥力）。
- 规划器参数 `costmap_only`：为 `true` 时收到 `CostmapPacket` 即刻以空检测结果触发规划（occupancy-only 模式）；为 `false` 时缓存 costmap，由同帧 `DetectionPacket` 触发规划，帧号不匹配或无 costmap 时回退为纯检测规划。

运行以下两条命令可分别查看结果。

```bash
(cd build && ./lidar_app --config ../config/planning/pipeline_sscrs_astar.json)
(cd build && ./lidar_app --config ../config/planning/pipeline_sscrs_pf.json)
```

也可在仓库根目录执行 `bash tests/acceptance/verify_sscrs_planning.sh`。该脚本会先清空 `output/sscrs_astar/` 和 `output/sscrs_pf/`，然后重新运行两条管线并检查输出。

输出位于 `output/sscrs_astar/` 与 `output/sscrs_pf/`：检测 `.txt`、2D 代价图 `costmap/costmap_*.png`、BEV 图 `bev/bev_*.png`、规划轨迹图 `trajectory/trajectory_*.png`。单元测试 `planner_costmap`（`tests/unit/planning/test_planner_costmap.cpp`）覆盖 A*/势场法的 costmap 避障、`costmap_only` 触发与纯检测向后兼容；`tests/acceptance/verify_sscrs_planning.sh` 会检查两条管线的轨迹图与代价图落盘数量。

### 时序局部占用地图（跨帧）

`config/occupancy/pipeline_sscrs_temporal.json` 在每帧 SSC-RS 推理后，通过自车位姿把单帧占用融合到 odom/world 坐标系下的滚动局部地图（默认 `640×640×32`、0.2m，约 128m×128m×6.4m），实现跨帧历史保留、空闲清除、动态目标衰减与窗口回中：

```
source(bin_source) -> infer(cloud_fanout)
infer(cloud_fanout) -> occ_infer(occupancy_infer) -> temporal_map(temporal_occupancy_map)
infer(cloud_fanout) -> pose_estimator(pose_estimator) -> temporal_map
temporal_map -> map_vis(temporal_map_visualizer)
```

运行（输入为 `data/test_1` 的 108 帧点云，输出到 `output/temporal_map/`）：

```bash
(cd build && ./lidar_app --config ../config/occupancy/pipeline_sscrs_temporal.json)
```

位姿来源（`pose_estimator`）：

- `pose_source: "auto"`（默认）：优先使用外部位姿文件；外部位姿文件只有在首个处理帧存在对应位姿时才启用，否则整段忽略外部文件并改用 LiDAR 里程计，避免中途切换世界系。
- `pose_source: "external"`：仅使用外部位姿，缺帧输出 `valid=false` 并被地图跳过；`pose_source: "lidar_odometry"`：忽略外部位姿文件，仅用 Eigen 点云 ICP 里程计。
- 外部位姿格式：`kitti` 每行 12 个浮点数（行主序 3×4 的 `T_world_lidar`，数据行索引=frame_id，支持 `#` 注释）；`csv` 支持 `frame_id tx ty tz qx qy qz qw` 或 `frame_id` + 12 个矩阵元素；`pose_format: "auto"` 按 `.csv` 扩展名选择 csv，否则 kitti。
- 外部位姿在序列中途缺失时用相对 LiDAR 里程计从上次外部世界位姿继续累计；外部恢复时若与里程计预测差异超过 `pose_reset_translation=1.0m` 或 `pose_reset_rotation_deg=10°`，设置 `reset_map=true` 清空历史后从外部世界位姿重新开始。
- 纯 LiDAR 里程计时首帧 `T_world_lidar = I`；ICP 失败/降级会标记 `degraded=true` 并沿用预测位姿，不崩溃。当前示例配置为满足实时性将 `odom_max_points=2000`、`odom_max_iterations=12`（类默认值仍为 8000/20）。

地图与可视化：

- 每帧遍历 `256×256×32` 占用体素，变换到世界坐标系后与地图体素融合：占用累积置信度、冲突类别衰减不立即翻转、空闲观测衰减清除、时间半衰期衰减；自车偏离窗口中心超过阈值时按整格滚动回中。
- 输出 `output/temporal_map/temporal_map_<frame_id:06>.png`：world 坐标系俯视 BEV、20 类 SemanticKITTI 配色，青色三角形为朝向 `ego_yaw` 的 Ego 标记；`scale` 控制像素放大倍数。
- Phase 2 已支持相机着色：`TemporalOccupancySnapshot` 的 `rgb` / `color_valid` / `hasColor()` 由 `enable_color` 与相机标定/图像路径启用，前视相机 RGB 经像素深度缓冲投影到占用体素（详见下方“相机着色与时序 MP4”）；未着色、视野外或被遮挡体素回退 SemanticKITTI 语义色。
- 已知限制：SSC-RS 只覆盖自车前方 51.2m；`data/test_1` 没有真值位姿，集成验收以合成单测精度 + 真实序列的位姿健康度/位移/历史保留/PNG 差异指标为准；该示例输出时序 BEV 图像，未将融合后的时序地图送入规划器。三维实时渲染及规划叠加见[自由视角示例](#自由视角与规划叠加)。

#### 相机着色与时序 MP4

`config/occupancy/pipeline_sscrs_temporal_color.json` 在时序模式基础上开启相机彩色投影（Phase 2）：

```bash
(cd build && ./lidar_app --config ../config/occupancy/pipeline_sscrs_temporal_color.json)
```

- 相机参数：`enable_color: true`、`camera_image_dir: "../data/test_1/image"`、`calib_velo_to_cam: "../data/test_1/calib_velo_to_cam.txt"`、`calib_cam_to_cam: "../data/test_1/calib_cam_to_cam.txt"`、`camera_index: 2`、`camera_image_digits: 10`、`camera_min_depth: 0.5`。
- 标定与投影：C++ `CameraColorProjector` 解析 KITTI 标定并预合成 3×4 `P = P_rect_02 * R_rect_00 * [R|T]_velo_cam`；按 `frame_id` 读取 `%010llu.png` 彩色图像；对当前帧非空占用体素投影并按像素深度缓冲仅保留最近可见表面，遮挡/视野外/无效深度体素不写入颜色。颜色只保存于地图 `rgb/color_valid` 用于可视化，不改变语义类别、costmap 或规划器；被空闲清除/衰减的体素同步清除颜色。
- 可视化与视频：`temporal_map_visualizer` 支持可选 `video_path`（如 `./out/temporal_map_color.mp4`）与 `video_fps`（默认 10.0），使用 OpenCV `VideoWriter` 写 H.264（`avc1`，不可用时回退 `mp4v`）；未配置 `video_path` 时行为与原 PNG 输出一致。有效相机颜色优先显示，无相机颜色的体素回退 SemanticKITTI 语义色；Ego 标记保持青色。
- 输出：`output/temporal_map_color/temporal_map_*.png`（108 帧彩色 BEV）与 `output/temporal_map_color.mp4`（108 帧、640×640、10 FPS、H.264/yuv420p）。
- 限制：`data/test_1` 只有前视相机 02，后向/侧向/视野外/被遮挡表面无真实 RGB；相机与 LiDAR 为离线帧对齐；当前参考性能约 4.5–4.8 FPS（含图像读取、投影与 MP4 编码）。

```bash
# 彩色验收会检查 108 张 PNG、MP4 帧数/尺寸、color_updated 统计与非语义调色板像素
bash tests/acceptance/verify_sscrs_temporal_color.sh
```

#### nuScenes 场景准备

配置中的 `../../../dataset/nuscenes` 相对于构建目录。若仓库不在 `~/project/` 下，或数据集放在别处，请同步调整配置内的 `input_path`、`pose_file` 和 `camera_manifest`。

将 nuScenes `v1.0-mini` 解压到 `~/dataset/nuscenes`，确认目录中有 `samples/` 和 `v1.0-mini/`。以下命令为原始点云自由视角和 SSC-RS 着色生成场景文件。只运行 FlashOCC 时，直接使用[下一节](#flashocc-原生占用与三维可视化)的输出目录。

```bash
python3 tools/nuscenes/prepare_nuscenes_mini.py \
  --nuscenes-root ~/dataset/nuscenes \
  --output-dir ~/dataset/nuscenes/prepared \
  --scene scene-0103
```

使用 `full` 预设时，可以运行六相机着色示例。只体验自由视角时，直接回到[自由视角与规划叠加](#自由视角与规划叠加)。

```bash
(cd build && ./lidar_app --config ../config/occupancy/pipeline_sscrs_nuscenes_color.json)
```

转换输出每个场景 `prepared/<scene>/`：

- `pointcloud/%06d.bin`：LiDAR_TOP 原始点云按标定旋转到 ego 朝向（x 前、y 左、z 上、保留 LiDAR 原点），N×4 float32（x,y,z,intensity），供 SSC-RS 输入；
- `images/CAM_FRONT|CAM_FRONT_LEFT|CAM_FRONT_RIGHT|CAM_BACK|CAM_BACK_LEFT|CAM_BACK_RIGHT/%06d.jpg`：6 路相机图像软链接；
- `poses.csv`：按 LiDAR 关键帧 ego_pose 计算的 `T_world_lidar`（首帧 LiDAR 系为世界原点），供 `pose_estimator` 外部位姿模式；
- `cameras.json`：每帧 6 相机 3×4 投影矩阵 `P = K [R|t]_{cam<-proc}`，使用各相机自身时间戳的 ego_pose 做运动补偿，可直接把当前 LiDAR 坐标系点投影到对应相机像素。

运行时：
- `temporal_occupancy_map` 配置 `camera_manifest` 进入多相机模式；颜色投影对象为**地图当前可见占用体素**（包括历史保留表面），逐相机独立像素深度缓冲，6 相机按 `cameras.json` 顺序优先，缺图/坏相机跳过，单相机 KITTI 模式行为不变。
- `nuscenes_color` 配置输出 `output/nuscenes_multicam/temporal_map_*.png` 与 `output/nuscenes_multicam.mp4`（`scene-0103` 40 帧、640×640、H.264/yuv420p、4 FPS 回放 2 Hz 关键帧、10s、约 1.9MB）。
- 实测 `scene-0103`：40 帧全部 `color_views=6`、每帧 `color_updated>0`、总计约 1897 万次着色；耗时约 16.5s（~2.4 FPS，32 线 LiDAR + SSC-RS 推理 + 6 相机投影/PNG/MP4 编码）。
- 已知限制：SSC-RS 使用 SemanticKITTI 64 线预训练权重，直接用于 nuScenes 32 线存在域差异；SSC-RS 仍只输出前方 `51.2m×51.2m×6.4m` 占用，6 相机可利用历史地图表面着色，但无法生成网络从未观测到的侧后方新几何。

#### FlashOCC 原生占用与三维可视化

使用 `full` 预设构建。[纯视觉配置](#纯视觉占用与规划)使用相机帧直接触发推理，使用 `--camera-only` 命令准备数据并下载模型后即可按纯视觉配置运行。在激光辅助示例中，`flashocc_trt_infer` 按点云包的帧号读取 nuScenes 六路关键帧图像和标定，用 TensorRT 在线推理。点云包提供帧号和时间戳，点坐标不参与 FlashOCC 网络计算。当前输入是数据集回放，尚未接入实车相机流。

先准备 nuScenes mini。旧清单缺少反投影矩阵，需重新生成。脚本只选择关键帧，避免同一采样的其他曝光覆盖目标图像。以下命令会重建 `data/replay/flashocc/scene-0103/`，同时给规划示例生成同一批关键帧的标注轨迹。

```bash
python3 tools/nuscenes/prepare_nuscenes_mini.py --scene scene-0103 --output-dir data/replay/flashocc
python3 tools/nuscenes/free_view_tracks.py ~/dataset/nuscenes --scene scene-0103 --out data/replay/flashocc/tracks.json
```

兼容环境直接使用 `model/flashocc/` 中的引擎。若 TensorRT 无法加载，可从随仓库分发的 ONNX 重建，无需原始训练环境。参见[模型来源与重建说明](assets/README.md#flashocc-r50)。

```bash
git lfs pull --include="model/flashocc/**"
sha256sum -c assets/flashocc-onnx.sha256
python3 tests/acceptance/verify_flashocc_trt.py
```

<details>
<summary>可选：从上游 M1 检查点重新导出</summary>

从 [FlashOCC 官方模型表](https://github.com/Yzichen/FlashOCC#main-results)获取 [M1 R50 256×704 权重](https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view)，放到 FlashOCC 源码目录的 `ckpts/flashocc-r50-256x704.pth`。脚本会在加载前校验 SHA-256。以下示例输出到独立目录，保留 Git LFS 下载的文件。

从权重导出需要能加载 FlashOCC R50 的 PyTorch、MMCV、MMDetection3D 环境、ONNX 和 TensorRT 10 的 `trtexec`。默认读取同级项目 `../Occ/FlashOCC` 中的 `projects/configs/flashocc/flashocc-r50.py` 和 `ckpts/flashocc-r50-256x704.pth`。以下命令使用本机导出环境，其他环境可替换 Python 和 CUDA 路径，并按目标 GPU 调整 `TORCH_CUDA_ARCH_LIST`。通过 `--flashocc-root`、`--trtexec` 指定工具位置。

```bash
(
  export CUDA_HOME="$(realpath ../Occ/.cuda128)"
  export PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
  ../Occ/.venv_flashocc/bin/python tools/flashocc/build_engines.py --out output/local/flashocc
)
```

</details>

`model/flashocc/` 下的 `camera.plan` 处理六张 1600 × 900 图像，网络输入为 704 × 256。CUDA 按每路 `pixel_depth_to_key_ego` 反投影并累加鸟瞰特征，`occupancy.plan` 输出 18 类分数。CUDA 取最大值并映射到管线类别，空闲为 0。FlashOCC 节点运行时无需 Python、预生成占用包或单目深度引擎。启动时检查引擎接口和标定，缺图、解码失败或推理异常会中止管线。

输出 `OccupancyPacket` 使用 `200 × 200 × 16` 网格，每格 0.4 米，按 X、Y、Z 排列，Z 变化最快。沿用原对照数据的坐标约定，以左前相机曝光时刻为投影参考，网格原点为 `(-40, -40, -1) - lidar_translation`。彩色和语义示例将占用融合到 `400 × 400 × 16` 滚动地图。

```bash
(cd build && ./lidar_app --config ../config/occupancy/pipeline_flashocc_nuscenes_color.json)
(cd build && ./lidar_app --config ../config/occupancy/pipeline_flashocc_nuscenes_semantic.json)
```

输出位于 `output/flashocc_nuscenes_native*`，包括 BEV、三维着色和语义地图的 PNG 与 MP4。规划示例另需[在线深度引擎](docs/visualization/free_view.md#在线深度估计)。

**可选的离线对照**使用原有 `test_results_all.pkl` 和 nuScenes 元数据。验收脚本在独立临时目录运行在线节点，推理完成后才读取参考文件。它逐帧检查类别一致率和非空体素 IoU，并验证损坏图像会阻止当前帧规划。两项指标衡量实现一致性，不能替代基于真值的精度评估。

```bash
python3 tools/flashocc/convert_flashocc_to_packets.py --prepared-scene data/replay/flashocc/scene-0103 \
  --lidar-translation 0.985793 0 1.84019
python3 tests/acceptance/verify_flashocc_trt.py --reference output/flashocc_packets_native
```

历史记录见 [FlashOCC 原生网格与 3D 可视化设计](docs/superpowers/specs/2026-12-21-flashocc-native-grid-3d-viz-design.md) 和 [离线评估](docs/superpowers/specs/2026-12-21-flashocc-offline-eval.md)。

### SSC-RS 测试资源

[快速开始](#快速开始)读取 `model/` 下的模型。SSC-RS 数值对比测试和 `sscrs_benchmark` 另需 `assets/sscrs_assets/export/` 下的权重与引擎，以及 `assets/sscrs_assets/fixtures/` 下的参考张量。测试程序可用环境变量 `SSCRS_ASSETS` 指向已有资源目录。

首次准备时，以下脚本会获取参考实现、Python 环境、检查点和 SemanticKITTI 序列 08 的 3 帧数据。生成参考张量需要可用的 GPU 和参考环境。

```bash
bash tools/sscrs_reference/setup_reference.sh
external/sscrs_ref/venv/bin/python tools/sscrs_reference/export_fixtures.py
```

如果本机可以加载 Git LFS 提供的引擎，可直接复制测试用文件。`cp -n` 保留目标目录中已有的文件。

```bash
mkdir -p assets/sscrs_assets/export
cp -n model/sscrs/sscrs_weights.bin model/sscrs/dense_head.engine assets/sscrs_assets/export/
ctest --preset full
```

如果需要用本机环境重新导出测试模型，可改用以下流程。导出与构建会更新 `assets/sscrs_assets/export/` 下的文件。运行配置仍使用 `model/sscrs/`，如需切换模型，请在配置中指定对应的 `model_path` 和 `weights_path`。

```bash
external/sscrs_ref/venv/bin/python tools/export/sscrs_export.py \
  --weights assets/sscrs_assets/weights/weights_epoch_035.pth \
  --out assets/sscrs_assets/export/sscrs_weights.bin \
  --onnx assets/sscrs_assets/export/dense_head.onnx
bash tools/export/build_sscrs_dense_engine.sh
ctest --preset full
```

### 测试与验收

请从仓库根目录调用验收脚本。脚本使用 `build/` 下的程序和仓库根目录下的运行数据，部分脚本会清理对应的输出目录。实时回放验收需要 CUDA 和 `ffprobe`。

```bash
# 在线六相机深度、FlashOCC 在线推理、A* 路径叠加和实时帧率
bash tests/acceptance/verify_free_view_realtime.sh --planning

# 评估/可视化集成测试（需要先编译 lidar_app）
bash tests/acceptance/verify_sscrs_files.sh

# 时序局部占用地图集成验收（108 帧 test_1，含可选 MP4）
bash tests/acceptance/verify_sscrs_temporal.sh

# 相机着色时序地图验收（彩色 PNG + MP4）
bash tests/acceptance/verify_sscrs_temporal_color.sh

# nuScenes 真实 LiDAR + 6 相机时序着色验收（需先准备 scene-0103）
bash tests/acceptance/verify_sscrs_nuscenes_color.sh

# FlashOCC 原生 0.4m 占用 + 3D 彩色可视化验收（需先生成 FlashOCC 双引擎和场景）
bash tests/acceptance/verify_flashocc_nuscenes_native.sh

# SSC-RS 及地图相关 CTest、基准测试、检测可视化和时序地图回归
bash tests/acceptance/verify_sscrs_acceptance.sh
```

当前机器（RTX 5060 8GB）参考结果：推理路径 benchmark 约 **18 FPS**（3 帧固定夹具的 argmax 一致率 ≥ 0.9999，参考 mIoU 见 `assets/sscrs_assets/fixtures/frame_*/meta.json`）；时序地图管线 108 帧（含 PNG 写盘）参考约 **6.4 FPS**，pose 降级 0 帧，历史保留帧 107/108。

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
  --fixtures-root assets/sscrs_assets/fixtures \
  --out-dir output/ply \
  --kinds pred gt \
  --format binary
```

输出：

- `output/ply/pred_000000.ply` …（来自 `frame_*/pred_argmax.bin`）
- `output/ply/gt_000000.ply` …（来自 `frame_*/target_labels.bin`）

每个 PLY 默认包含青色自车线框标记；如只需语义体素可加 `--no-ego`。

可用 `--frames 0 1 2` 只导出指定帧，或 `--kinds pred` / `--kinds gt` 只导出其中一类。

### 从原始占用栅格 `.bin` 导出

输入文件为 `uint8` 原始数组，长度 `256*256*32 = 2,097,152`，x,y,z C-order（0..19 为类别，0 视为空；255 忽略）。

```bash
# 单个文件
python3 tools/to_ply/sscrs_to_ply.py \
  --input path/to/classes.bin \
  --output output/ply/classes.ply \
  --format binary

# 目录批量转换（输出 <stem>.ply）
python3 tools/to_ply/sscrs_to_ply.py \
  --input-dir path/to/raw_grids \
  --out-dir output/ply \
  --pattern '*.bin'
```

生成的点云或体素图可用 MeshLab、CloudCompare 或 Open3D 打开。

## 性能

[动态规划的三场景评估](docs/algorithms/dynamic_planning.md#回放结果与局限)列出了各模式的目标框召回率、未来轨迹误差、规划结果和实测频率。下文为调整 A* 网格与碰撞检查前的历史基准。

### 自由视角与规划

在 RTX 5060 8GB 上使用 Release 构建，连续运行三次 `bash tests/acceptance/verify_free_view_realtime.sh --planning`。每次回放 nuScenes mini 的 `scene-0103` 共 40 帧。FlashOCC 输入为每路 704 × 256，显示分支的单目深度输入为每路 518 × 294，渲染分辨率为 960 × 540。

| 指标 | 第一次 | 第二次 | 第三次 |
|---|---|---|---|
| 建图频率 | 10.04 Hz | 10.02 Hz | 10.01 Hz |
| 独立渲染频率 | 30.10 Hz | 30.08 Hz | 30.06 Hz |
| FlashOCC 推理（均值 / P95） | 15.64 / 17.48 ms | 14.64 / 15.55 ms | 14.61 / 16.30 ms |
| FlashOCC 含读图和解码（均值 / P95） | 23.11 / 25.09 ms | 21.92 / 23.35 ms | 21.59 / 24.15 ms |
| 深度处理（均值 / P95） | 18.19 / 19.91 ms | 16.79 / 18.10 ms | 16.87 / 19.23 ms |
| 高斯建图含深度处理（均值 / P95） | 59.68 / 65.66 ms | 55.48 / 63.96 ms | 55.78 / 66.59 ms |
| 输出视频帧数 | 118 | 118 | 118 |

三次回放均通过[实时验收](tests/acceptance/verify_free_view_realtime.sh)，没有错过渲染帧。40 帧均使用同帧占用代价地图，36 帧有可行路径，另外 4 帧无解。显示节点收到的路径点数逐帧匹配规划结果。与原离线预测对照，体素类别一致率和非空体素 IoU 均约为 99.90%。

测试从文件读取六路图像、点云、位姿和标注轨迹，按 10 Hz 加速回放原始 2 Hz 关键帧。渲染器在相邻地图之间插值，并使用 250 ms 的显示缓冲。在线控制链路已记录点云分发到规划和控制的处理延迟，真实相机采集、车辆执行器和硬件时钟对齐后的传感器到执行器端到端延迟仍需实车测量。

### PointPillars 单模型历史数据

下表仅统计 RTX 3090 上的检测阶段，不包含跟踪、占用、规划或渲染。

| 阶段 | 延迟 | 说明 |
|------|------|------|
| Voxelization + Copy | ~1ms | GPU FP16→FP32 转换 |
| TRT Inference | ~4.5ms | FP32，RTX 3090 |
| PostProcess | <1ms | Anchor 解码 + NMS |
| **合计** | **~6ms/帧** | ~170 FPS |
