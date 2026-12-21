# 时序局部占用地图与位姿融合设计（Phase 1）

- 日期：2026-12-21
- 分支：`feat/occupancy-temporal-map`（基于 `feat/ssc-rs-trt`）
- 范围：在既有 SSC-RS 单帧占用推理之后，新增基于位姿的跨帧局部占用地图（滚动稠密体素栅格），支持外部位姿与 LiDAR 里程计两种输入并自动降级
- 后续阶段：相机彩色信息投影到占用画面（Phase 2，另开 `feat/occupancy-camera-color` 分支，本设计只预留存储/数据包字段）

## 1. 意图与原因

当前 SSC-RS 每帧独立输出 `[256,256,32]` 的语义占用栅格，坐标系固定在当前自车（LiDAR）系，范围为前方 51.2m、左右 ±25.6m、垂直 [-2, 4.4]m。单帧占用只能看到当前帧视野，车辆移动后历史观测立即丢失，无法像 Tesla Occupancy 那样在行进中持续维护一块局部环境地图。

用户明确希望：

1. 车辆移动后，局部占用地图能够跨帧保留并持续更新；
2. 同时支持两种自车位姿来源：
   - 优先使用外部 odom/IMU/pose 输入；
   - 外部位姿缺失时自动退回 LiDAR 点云里程计。

现有 `data/test_1` 有 108 帧对齐的点云与图像，但没有 pose/odom 文件，因此两条路径都必须实现并分别验证：LiDAR 里程计让现有数据可直接跑通，外部位姿接口用于接入真实车辆/回放位姿。

## 2. 目标、非目标、反目标

### 目标

- G1：新增时序占用地图节点（`temporal_occupancy_map`），把每帧 `OccupancyPacket` 按自车位姿变换到统一 odom/world 坐标系，滚动维护局部稠密体素栅格，支持跨帧保留、占用累积、空闲清除和动态目标衰减。
- G2：新增位姿估计节点（`pose_estimator`），实现外部位姿文件输入、LiDAR 点云里程计、以及 `auto` 模式下的外部优先 + 里程计降级；统一输出 `EgoPosePacket`。
- G3：新增时序地图可视化节点（`temporal_map_visualizer`），每帧输出世界坐标系下的局部占用 BEV PNG（`temporal_map_<frame_id:06>.png`）并支持 OpenCV 窗口显示，Ego 标记随位姿移动。
- G4：新增组合配置 `config/pipeline_sscrs_temporal.json`，在 `data/test_1` 的 108 帧点云上可离线跑通完整链路并验证地图跨帧保留。
- G5：保持运行时纯 C++/CUDA/TensorRT，不引入 Python 运行时依赖；点云里程计不依赖 PCL，使用工程已有的 Eigen3。
- G6：现有 SSC-RS、costmap、A*/势场规划链路与 12 项既有 CTest 不回归；新增单元测试与集成验收脚本。
- G7：在 RTX 5060 8GB 上，`bin_source -> occupancy_infer -> pose/lidar_odometry -> temporal_map -> temporal_map_visualizer` 的端到端离线吞吐（含 PNG 写盘）目标 ≥ 5 FPS；地图融合单帧耗时 p50 ≤ 80ms（不满足时先做 profiling 再优化）。

### 非目标

- 不训练/微调 SSC-RS，不改动现有网络结构与权重。
- 不做相机彩色投影的运行时实现（Phase 2）；本阶段只在数据结构中预留 RGB/颜色有效标志，不新增相机节点、不改 `OccupancyInferNode`。
- 不改现有 `OccupancyPacket` 的布局/语义与默认配置；不修改现有 `occupancy_costmap`、规划器、检测/跟踪链路。
- 不实现全局长时间 SLAM、回环检测、地图持久化文件读写、多车协同。
- 不接入实时 LiDAR/ROS2/相机驱动；输入仍复用 `bin_source` 离线点云序列。
- 不将时序地图接入 costmap/规划器（作为后续增量）。
- 不实现动态物体实例跟踪/ID；动态目标仅通过占用证据衰减与空闲清除处理。

### 反目标

- 仅把历史帧叠加显示而不做坐标变换，导致车辆移动后地图错位/拖影。
- 将外部位姿写死为唯一输入，缺少外部文件时无法运行。
- 为了降级而引入 Python 脚本或外部服务参与运行时推理。
- 用静默失败掩盖坏位姿/解析错误：位姿文件损坏或 ICP 失败必须有明确日志且不能崩溃。
- 改变现有 `pipeline_sscrs.json` / `pipeline_sscrs_astar.json` / `pipeline_sscrs_pf.json` 的默认行为。

## 3. 已验证事实与约束

- 数据：`data/test_1/pointcloud/000000.bin`–`000107.bin` 共 108 帧（每帧 6 位 id，float32 N×4），`data/test_1/image/0000000000.png`–`0000000107.png` 共 108 帧（10 位 id），还有 KITTI 标定 `calib_velo_to_cam.txt`、`calib_cam_to_cam.txt`、`calib_imu_to_velo.txt`；没有 oxts/GPS/IMU 数据或 pose 文件。
- 约束：`OccupancyPacket` 常量 `kWidth=256`（x）、`kHeight=256`（y）、`kDepth=32`（z）、`kVoxelSize=0.2f`、原点 `(0,-25.6,-2.0)`；索引 `(x*256+y)*32+z`；值 0..19（0=empty，1..19=SemanticKITTI）。SSC-RS 推理路径现有 benchmark 约 17.7 FPS（56ms/帧）。
- 工程模式：节点通过 `REGISTER_NODE(type, Class)` 注册，`PipelineManager::buildFromJson` 按 type 分发参数；`Node::pushData` 推模式、`broadcast` 向所有下游广播（非最后一个下游会 clone 数据包）；主程序 `example/main.cpp` 从 id=`source` 的 `BinSourceNode` 读点云，直接 `pushData` 给 id=`infer` 的节点。
- `cloud_fanout` 节点已存在：`infer` 可以是 `cloud_fanout`，同时把同一帧点云扇出到占用推理和位姿估计分支。
- 依赖：CMake 已有 OpenCV（`WITH_OPENCV=ON`），`WITH_TRACK=ON` 时查找 Eigen3；Eigen3 头文件可用。当前没有 PCL 链接依赖，不引入 PCL。
- 现有可视化惯例：`IOutputNode` 的 `setOutputDir` / `setOutputType`（`file`/`window`/`display`/`both`），`output_dir` 非空始终写 PNG；Ego 标记使用青色三角形（BGR `255,255,0`）。
- 分支状态：`feat/ssc-rs-trt` 已推送，模型文件已通过 Git LFS 跟踪；本设计在从该分支切出的 `feat/occupancy-temporal-map` 上实施。

## 4. 方案选择

### 4.1 地图表示（用户已选方案 A）

采用**方案 A：odom/world 坐标系下的稠密滚动局部体素栅格**。

- 默认尺寸 `640×640×32`、分辨率 `0.2m`（约 `128m × 128m × 6.4m`），可通过配置调整。
- 采用 640 而非 512 的原因：SSC-RS 前方有效距离 51.2m，640 栅格半宽 64m，在自车偏离窗口中心 9.6m（48 cells）时触发回中，触发前仍保留 ≥54.4m 前方空间，不会裁掉当前帧前方观测；同时保留足够历史区域。
- 每个体素内部维护：`class`（0..19）、`confidence`（float，[0,1]）、`last_update_ns`；Phase 2 预留 `rgb[3]` 与 `color_valid`。
- 自车接近窗口边缘时按整格平移地图并更新 `origin`，越界区域丢弃、新暴露区域清空。
- 未选方案：
  - B：稀疏 8×8×8 体素块哈希——长期大范围更省内存，但哈希/块管理/空闲清除/渲染和测试复杂度显著更高，对当前局部实时地图属于过度设计；
  - C：每帧把上一帧地图用相对位姿变回自车系的滑窗——改动最小，但地图永远依附自车系、被 SSC-RS 前向窗口裁剪，不能真正保留历史，故排除。

### 4.2 位姿来源（用户已选两者都做）

`pose_estimator` 统一输出 `EgoPosePacket`：

- `pose_source: "auto"`（默认）：当前帧有外部位姿则使用外部；缺失/文件不存在/解析失败时用 LiDAR 点云里程计兜底；
- `"external"`：仅用外部位姿；缺失帧发出无效包并记录日志（测试/严格模式用）；
- `"lidar_odometry"`：忽略外部文件，只用点云里程计。

外部位姿优先且以外部位姿作为世界坐标基准；外部缺失帧的里程计相对运动从最近一次已接受位姿继续累计，避免坐标系跳变。

### 4.3 相机彩色投影（Phase 2）

本阶段不做实现，只预留 `TemporalOccupancySnapshot` 的可选 RGB 字段与 `hasColor()` 接口。Phase 2 在 `feat/occupancy-camera-color` 分支新增相机图像输入、KITTI 标定解析、可见体素投影与深度缓冲、颜色融合及彩色渲染；`data/test_1` 已有前视相机图像与标定，工具 `tools/project_detections_to_image.py` 已有投影公式参考，但运行时不使用 Python。

## 5. 数据包与坐标约定

修改 `include/lidar_core/core/packet.h`（新增类型，不改既有类型布局）：

### 5.1 坐标系

- `ego`/`lidar` 坐标系：SSC-RS 输入/输出使用的当前帧自车坐标系（x 前、y 左、z 上，SSC 栅格范围如前）。
- `world`/`odom` 坐标系：时序地图与位姿所在坐标系。
- 位姿 `T_world_lidar` 定义为 4×4 齐次变换，满足 `p_world = R * p_lidar + t`。外部位姿文件与 `EgoPosePacket::transform` 均遵循此约定。
- 纯 LiDAR 里程计模式下，第一帧的 `T_world_lidar = I`（即世界系 = 第一帧自车系）。

### 5.2 `EgoPosePacket`

```cpp
enum class PoseSource : uint8_t { External = 0, LidarOdometry = 1 };

class EgoPosePacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override;
    bool valid = false;                         // false 表示该帧位姿不可用
    PoseSource source = PoseSource::LidarOdometry;
    std::array<float, 16> transform{};          // 行主序 4x4 T_world_lidar
    bool degraded = false;                      // 外部缺失降级或 ICP 失败降级标志
};
```

提供辅助函数/工具在 `temporal_map_types.hpp` 中完成 `std::array<float,16>` 与内部 Eigen 矩阵的转换及点变换。

### 5.3 `TemporalOccupancySnapshot` 与 `TemporalOccupancyPacket`

```cpp
struct TemporalOccupancySnapshot {
    int width = 0;
    int height = 0;
    int depth = 0;
    float resolution = 0.2f;
    float origin_x = 0.0f;   // world 坐标系下 (0,0,0) 体素最小角
    float origin_y = 0.0f;
    float origin_z = 0.0f;
    std::vector<uint8_t> classes;      // width*height*depth, 0=empty/1..19，已按阈值过滤
    std::vector<uint8_t> rgb;          // Phase 2 预留；启用颜色时 size = numel*3，否则为空
    std::vector<uint8_t> color_valid;  // Phase 2 预留；启用颜色时 size = numel，否则为空
    size_t index(int x, int y, int z) const; // (x*height + y)*depth + z
    bool hasColor() const;
};

class TemporalOccupancyPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override; // 共享不可变 snapshot 指针，避免每帧深拷贝
    std::shared_ptr<const TemporalOccupancySnapshot> snapshot;
    // 当前帧自车在 world 系下的位姿/朝向（用于可视化 Ego 标记）
    float ego_x = 0.0f, ego_y = 0.0f, ego_z = 0.0f, ego_yaw = 0.0f;
    PoseSource pose_source = PoseSource::LidarOdometry;
};
```

`TemporalOccupancyPacket::clone()` 共享 `snapshot`（`shared_ptr<const>`），只复制元数据，避免广播时的深拷贝开销。地图内部 `classes/confidence/last_update_ns/rgb/color_valid` 为 SoA 数组，构造快照时先生成按阈值过滤后的 `classes` 拷贝（Phase 1 无颜色字段）。

## 6. 组件与接口

### 6.1 时序地图核心 `TemporalOccupancyMap`

文件：`src/nodes/mapping/temporal_occupancy_map.{h,cpp}`（不依赖节点/OpenCV，便于单测）。

配置 `TemporalMapConfig`（`include/lidar_core/core/temporal_map_types.hpp`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `resolution` | `0.2f` | 地图分辨率（m）；与 SSC 栅格一致 |
| `map_width` / `map_height` | `640` / `640` | 水平栅格尺寸（cells），支持小尺寸测试配置 |
| `map_depth` | `32` | 垂直栅格尺寸 |
| `recenter_threshold_cells` | `48` | 自车偏离窗口中心超过该格数时按整格滚动回中 |
| `z_recenter_threshold_cells` | `8` | z 方向偏离触发回中阈值 |
| `hit_alpha` | `0.55f` | 同类占用证据增量（目标为 1） |
| `conflict_alpha` | `0.30f` | 冲突类别证据衰减 |
| `miss_alpha` | `0.35f` | 空闲观测衰减 |
| `occupied_threshold` | `0.30f` | 输出为占用的最低 confidence |
| `min_confidence` | `0.02f` | 低于该值清空为 empty |
| `decay_half_life_s` | `8.0f` | 时间衰减半衰期（秒；安全检查：<=0 禁用衰减） |
| `decay_sweep_interval_frames` | `10` | 全图过期衰减扫描间隔（帧） |
| `nominal_frame_dt_s` | `0.1f` | `timestamp_ns` 缺失/非递增时的标称帧间隔 |
| `use_free_space_clearing` | `true` | 是否用 empty 预测做空闲清除 |
| `enable_color` | `false` | Phase 2 预留；Phase 1 恒为 false |

核心接口：

```cpp
class TemporalOccupancyMap {
public:
    explicit TemporalOccupancyMap(const TemporalMapConfig& config);
    // 输入单帧占用与位姿；返回新的不可变快照（或 nullptr 表示输入无效/丢帧）
    std::shared_ptr<const TemporalOccupancySnapshot> update(
        const OccupancyPacket& occupancy, const EgoPosePacket& pose,
        float* update_ms = nullptr);
    void reset();
    const TemporalMapConfig& config() const;
    // 测试/诊断访问器
    uint8_t classAtWorld(float wx, float wy, float wz) const;
    float confidenceAtWorld(float wx, float wy, float wz) const;
};
```

实现语义：

1. **输入校验**：pose.valid 为 false、变换含 NaN/Inf 时返回 `nullptr` 并记日志；`occupancy.classes.size()` 与 `kSpatialNumel` 不符时返回 `nullptr`。
2. **初始/滚动窗口**：
   - 首帧根据自车 world 坐标初始化窗口：x/y 以自车为中心（`origin = ego_xy - half_extent`），z 原点 `origin_z = ego_z - 2.0f`（对齐 SSC-RS z 范围）；
   - 每帧更新前检查自车相对窗口中心 x/y 偏移：超过 `recenter_threshold_cells * resolution` 时按整格平移地图回中（丢弃越界列/行、新边缘清零），更新 origin；z 同理按 `z_recenter_threshold_cells`；
   - 平移后的地图保留仍在窗口内的历史体素（按新 origin 重新索引）。
3. **时间基准**：`t = occupancy.timestamp_ns`；若该帧或上一帧 timestamp 无效（0/非递增），使用 `nominal_frame_dt_s` 推导等效时间。创建/更新体素时记录 `last_update_ns`。
4. **懒衰减 + 周期扫描**：每次触碰某体素时先按 `dt` 做 `conf *= 0.5^(dt / half_life)`；每 `decay_sweep_interval_frames` 帧对全图做一次衰减和清理（低于 `min_confidence` 清空）。衰减在 Phase 1 默认启用，可通过配置调长半衰期以保留静态环境。
5. **单帧融合**：遍历 `OccupancyPacket` 的 `256×256×32` 个体素中心 `p_l = origin_s + (i+0.5)*0.2`，用当前位姿变换到 world：`p_w = R*p_l + t`；映射到滚动窗口 index；越界丢弃。
   - `c != 0`（占用观测）：
     - 当前 `class == 0` 或 `conf <= 0`：`class = c`, `conf = hit_alpha`；
     - `class == c`：`conf = conf + (1 - conf) * hit_alpha`；
     - `class != c`（冲突）：`conf -= conflict_alpha`；若 `conf <= 0` 则切换 `class = c`, `conf = hit_alpha`；
   - `c == 0`（空闲观测，`use_free_space_clearing` 为 true）：`conf = max(0, conf - miss_alpha)`；`conf <= 0` 时 `class = 0`, `conf = 0`；
   - 所有更新后 clamp 到 [0,1]；只更新观测窗口内的体素，窗口外历史不受影响（保留）。
6. **快照输出**：从地图内部状态生成 `TemporalOccupancySnapshot`：`classes` 仅输出 `class != 0 && conf >= occupied_threshold` 的体素，否则 0；附带回传当前帧 `ego_x/y/z/yaw`（从位姿取平移与 yaw = `atan2(R10, R00)`）和 `pose_source`。Phase 1 `rgb/color_valid` 为空。
7. **性能**：只遍历输入 2,097,152 个体素；更新使用预先计算的浮点变换系数与连续索引；视 profiling 结果决定是否后续加 OpenMP/分块。周期衰减扫描不需要每帧进行。要求 `update_ms` 可在日志中输出，供验收统计。

### 6.2 LiDAR 里程计 `LidarOdometry`

文件：`src/nodes/mapping/lidar_odometry.{h,cpp}`（纯 C++/Eigen，可单测）。

- 输入：当前帧 `PointCloudPacket`（N×4 float32）；输出：相对上一帧的刚体变换。
- 预处理：过滤非有限点、按 `max_range`（默认 50m）裁剪，按 `voxel_size`（默认 0.4m）体素降采样到最多 `max_points`（默认 8000）点。
- 配准：当前帧点云对齐到上一帧点云的 point-to-point ICP：
  - 用自建 3D 体素哈希/网格做最近邻查找（不依赖 PCL/nanoflann），对应距离上限 `max_correspondence`（默认 1.0m）；
  - 初始猜测使用上一帧相对运动（恒定速度模型；首帧为单位阵）；
  - 每轮用 Eigen SVD/`umeyama` 求最优刚体变换，迭代最多 `max_iterations`（默认 20），收敛阈值 1e-4；
  - 拒绝条件：有效对应点 < `min_points`（默认 50）、配准平移超过 `max_translation`（默认 2.0m）、旋转超过 `max_rotation_deg`（默认 20°）或矩阵非有限；
  - 失败时返回 predicted transform（恒定速度/上一帧位姿）并设置 `degraded=true`，记录警告，不崩溃。
- 第一帧返回 `T_world_lidar = I` 并保存降采样点云作为下一帧目标。

### 6.3 位姿节点 `PoseEstimatorNode`

文件：`src/nodes/mapping/pose_estimator_node.{h,cpp}`，注册名 `pose_estimator`。

配置参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `pose_source` | `"auto"` | `auto` / `external` / `lidar_odometry` |
| `pose_file` | `""` | 外部位姿文件路径（空=无外部） |
| `pose_format` | `"auto"` | `auto` / `kitti` / `csv` |
| `odom_voxel_size` | `0.4f` | ICP 降采样体素（m） |
| `odom_max_correspondence` | `1.0f` | 最近邻最大距离（m） |
| `odom_max_iterations` | `20` | ICP 最大迭代次数 |
| `odom_min_points` | `50` | 最少有效对应点数 |
| `odom_max_translation` | `2.0f` | 单帧最大允许平移（m） |
| `odom_max_rotation_deg` | `20.0f` | 单帧最大允许旋转（度） |
| `odom_max_range` | `50.0f` | 参与配准的最大距离（m） |
| `odom_max_points` | `8000` | 降采样后最大点数 |

外部位姿文件格式：

- `kitti` 文本：每行 12 个浮点数（行主序 3×4 的 `T_world_lidar`，第 `i` 个数据行对应 `frame_id = i`），空行/`#` 注释忽略；解析失败行记录警告并跳过。
- `csv` 文本：每行逗号或空白分隔，支持两种列：
  - `frame_id tx ty tz qx qy qz qw`（四元数 xyzw，自动归一化）
  - `frame_id m00 m01 m02 m03 m10 ... m23`（13 列，行主序 3×4）
- 外部位姿约定 `T_world_lidar`；文件缺失或格式错误时记录警告，`auto` 模式自动退回 LiDAR 里程计，`external` 模式输出 `valid=false`。

位姿合成逻辑（`auto`/`external`/`lidar_odometry` 通用）：

1. 节点 `start()` 时若 `pose_file` 非空且模式不是 `lidar_odometry`，尝试加载外部位姿表（按 frame_id 查表）。解析错误不阻止启动。
2. 每帧接收 `PointCloudPacket`（frame_id/timestamp 传入）：
   - 若外部位姿可用（auto/external 且表中有该 frame）：采用外部位姿，`source=External`，更新最近 world 位姿与内部位姿锚点；
   - 否则若允许 LiDAR 里程计（auto/lidar_odometry）：
     - 首帧无上一帧：若外部不可用则 `T_world_lidar=I`；`source=LidarOdometry`, `degraded=false`（首帧正常初始化）；
     - 后续帧：用 `LidarOdometry` 估计 `T_prev_curr`（当前帧点云在上一帧自车系下的位姿），`T_world_curr = T_world_prev * T_prev_curr`；更新 `T_world_prev`；`source=LidarOdometry`；
     - ICP 失败：采用预测位姿（`T_world_prev * T_pred`）并 `degraded=true`；若打开日志可见警告；
   - 若 `external` 模式且该帧无外部位姿：广播 `valid=false` 的 `EgoPosePacket`（下游地图跳过该帧并记录日志）。
3. 广播 `EgoPosePacket`；所有点云无论是否产生有效位姿都要更新上一帧点云/内部状态，避免后续帧漂移。
4. 外部位姿自洽性：如果 `auto` 模式从 LiDAR 里程计切换/切换回外部位姿，直接以外部位姿为准更新 `T_world_prev`；若外部位姿出现 > 配置阈值跳变，记录警告（地图仍接受该位姿，后续可由用户检查标定）。

节点不修改输入 `PointCloudPacket`；使用 `broadcast()` 输出。

### 6.4 时序地图节点 `TemporalOccupancyMapNode`

文件：`src/nodes/mapping/temporal_occupancy_map_node.{h,cpp}`，注册名 `temporal_occupancy_map`。

- 输入：`OccupancyPacket`（来自 `occupancy_infer`）与 `EgoPosePacket`（来自 `pose_estimator`），到达顺序不固定。
- 内部用互斥锁保护的 pending 缓冲区（`std::map<uint64_t, Entry>`，最多保存 `max_pending_frames=8` 帧）：
  - 收到 `OccupancyPacket` 存 `occupancy`（按 `frame_id`）；
  - 收到 `EgoPosePacket` 存 `pose`；
  - 当同一 frame_id 的占用与位姿都到达时，按 frame_id 递增处理；跳过 `frame_id <= last_processed_frame` 的旧包；
  - 处理时调用 `TemporalOccupancyMap::update`，成功则将 `TemporalOccupancyPacket`（含 snapshot 与 ego 信息）`broadcast` 给下游；失败（无效位姿/尺寸错误）记录警告并丢弃该帧；
  - 超出 pending 上限时丢弃最旧帧并记录警告。
- 参数解析由 `PipelineManager` 按节点 type 包含 `"temporal_map"`/`temporal_occupancy_map` 分发 `TemporalMapConfig` 全部字段，并在 `start()` 前设置。
- `start()/stop()` 管理运行状态；无 OpenCV/CUDA 额外依赖。

### 6.5 时序地图可视化节点 `TemporalMapVisualizerNode`

文件：`src/nodes/output/temporal_map_visualizer_node.{h,cpp}`，注册名 `temporal_map_visualizer`，继承 `IOutputNode`。

- 输入：`TemporalOccupancyPacket`；`setOutputDir`/`setOutputType` 沿用现有可视化语义（`file`/`window`/`display`/`both`；`output_dir` 非空始终落盘）。
- 配置参数：`output_dir`（必填如 `./out/temporal_map`）、`output_type`（默认 `file`）、`scale`（默认 `1`，地图 640×640 -> 640×640 PNG；可配置 2 得 1280×1280）。
- 渲染：world 坐标俯视（x 向右、y 向上；与 `OccupancyVisualizerNode` 的映射方向一致），对每个 (x,y) 取最高 z 的非空类别，按内置 20 类 SemanticKITTI 色表着色；若 snapshot 有 `hasColor()`（Phase 2）优先使用有效 RGB，否则语义色；在地图对应像素位置绘制旋转的青色三角形 Ego 标记（`ego_x/ego_y/ego_yaw`）；左上角/底部可以绘制 `Frame: <id>` 等简单信息。
- 生成 `temporal_map_<frame_id:06>.png`；窗口显示时 `cv::imshow` + `waitKey(1)`，无 DISPLAY 时自动降级为只写文件不报错。
- 无 OpenCV 时返回启动失败并明确日志（项目 `WITH_OPENCV=ON` 为默认）。

### 6.6 配置与节点图

新增 `config/pipeline_sscrs_temporal.json`：

- 节点：
  - `source`：`bin_source`，`input_path: "../data/test_1/pointcloud"`，`input_type: "bin"`；
  - `infer`：`cloud_fanout`（主程序仍把点云推给 id=`infer`）；
  - `occ_infer`：`occupancy_infer`，模型路径 `../model/sscrs/dense_head.engine`、`../model/sscrs/sscrs_weights.bin`；
  - `pose_estimator`：`pose_estimator`，`pose_source: "auto"`、`pose_file: ""`（当前数据使用 LiDAR 里程计兜底）；
  - `temporal_map`：`temporal_occupancy_map`，默认 640×640×32 等参数；
  - `map_vis`：`temporal_map_visualizer`，`output_dir: "./out/temporal_map"`、`output_type: "file"`。
- 边：
  - `source -> infer`
  - `infer -> occ_infer`
  - `infer -> pose_estimator`
  - `occ_infer -> temporal_map`
  - `pose_estimator -> temporal_map`
  - `temporal_map -> map_vis`
- 注意 `main.cpp` 的数据驱动方式不变：`source.readNext` -> `infer.pushData`；`infer` 为 `cloud_fanout` 后扇出到占用推理和位姿估计；`temporal_map` 做按 frame_id 的双输入缓冲，因此边顺序/同步阻塞不影响结果。
- 回归：不改 `pipeline_sscrs.json`、`pipeline_sscrs_astar.json`、`pipeline_sscrs_pf.json`。

### 6.7 构建与接口改动

- `CMakeLists.txt`：
  - `find_package(Eigen3 REQUIRED)` 改为无条件（当前仅在 `WITH_TRACK` 下查找）；`lidar_nodes` 非条件链接 `Eigen3::Eigen`；
  - `MAPPING_NODE_SOURCES` 加入 `temporal_occupancy_map.cpp`、`temporal_occupancy_map_node.cpp`、`lidar_odometry.cpp`、`pose_estimator_node.cpp`；`OUTPUT_NODE_SOURCES` 加入 `temporal_map_visualizer_node.cpp`；
  - 新增测试可执行文件（GTest）及 `add_test`，OpenCV 测试沿用现有 `WITH_OPENCV` 条件编译与链接方式。
- `include/lidar_core/core/packet.h` 只追加新类型；`include/lidar_core/core/temporal_map_types.hpp` 新增配置与矩阵辅助函数。
- `PipelineManager` 参数分发：
  - 节点 type 含 `pose_estimator` 时调用 `PoseEstimatorNode` 的配置/参数设置接口；
  - 节点 type 含 `temporal_occupancy_map` 时解析 `TemporalMapConfig` 并 `setTemporalMapConfig`；
  - 节点 type 含 `temporal_map_visualizer` 时沿用 `IOutputNode` 的 `output_dir`/`output_type` 设置，另外解析 `scale` 并调用设置接口。
- 不修改 `OccupancyInferNode`、`occupancy_costmap_node`、规划器。

## 7. 验证策略

1. **地图核心单测**（`tests/sscrs/test_temporal_occupancy_map.cpp`）：
   - 首帧静态占用写入与快照阈值；
   - 相同 world 位置在自车平移/旋转后仍融合到同一体素（验证位姿变换与跨帧保留）；
   - 空闲观测衰减/清除；冲突类别不因单帧噪声立刻翻转；
   - 置信度累积、时间衰减、动态目标过期清空；
   - 滚动窗口回中：origin 改变、旧体素坐标迁移正确、越界体素丢弃、新窗口为空；
   - 无效位姿/错误尺寸/NaN 输入返回 nullptr 不崩溃；空占用快照全空。
2. **LiDAR 里程计单测**（`tests/sscrs/test_lidar_odometry.cpp`）：
   - 合成点云平移/平移+旋转后 ICP 恢复真值（误差容限按配置定义）；
   - 空点云/退化点数/超范围/NaN 点安全失败或降级，不崩溃；
   - 失败降级返回有限预测变换并标记 degraded。
3. **位姿节点单测**（`tests/sscrs/test_pose_estimator_node.cpp`）：
   - 外部 KITTI、CSV 两种文件解析与 frame_id 匹配；
   - `auto`：外部存在时优先、缺失帧用 LiDAR 里程计兜底；`external` 缺失输出 invalid；`lidar_odometry` 忽略外部文件；
   - 损坏/缺失文件启动不崩溃并记录降级。
4. **地图节点与可视化测试**（`tests/sscrs/test_temporal_map_nodes.cpp`、`test_temporal_map_visualizer.cpp`）：
   - 占用/位姿任意到达顺序都能输出 `TemporalOccupancyPacket`；缺位姿/重复帧/旧帧不崩溃；
   - 可视化写出合法 `temporal_map_000000.png`；尺寸与 `scale` 匹配；类别颜色、移动 Ego 标记像素校验；无 DISPLAY 时仍写文件；空地图输出合法 PNG。
5. **集成验收**（`tests/verify_sscrs_temporal.sh`）：
   - 从 `build/` 运行 `./lidar_app --config ../config/pipeline_sscrs_temporal.json` 处理 `data/test_1` 108 帧；
   - 断言退出码 0、生成 108 张 `build/out/temporal_map/temporal_map_*.png`、日志含帧处理与位姿降级信息、无 error/fatal 关键错误；
   - 记录运行日志中的地图融合耗时与总耗时/FPS，校验端到端 ≥5 FPS（或在未达标时作为性能待优化项报告）。
6. **回归**：`ctest --test-dir build --output-on-failure` 全通过；`verify_sscrs_files.sh`、`verify_sscrs_planning.sh`、`verify_sscrs_acceptance.sh`、`verify_visualizer_files.sh` 全通过。
7. **文档**：README 增加时序地图节点、位姿文件格式、参数表、配置运行方式、输出说明、已知限制与 Phase 2 说明。

## 8. 里程碑

1. 数据包/配置类型（`EgoPosePacket`、`TemporalOccupancySnapshot/Packet`、`TemporalMapConfig`）+ CMake/Eigen 依赖调整。
2. `TemporalOccupancyMap` 核心（融合、衰减、滚动回中、快照）+ 单测。
3. `LidarOdometry`（降采样、ICP、失败降级）+ 单测。
4. `PoseEstimatorNode`（KITTI/CSV 外部位姿解析、auto/external/lidar_odometry、优先级/兜底）+ 单测。
5. `TemporalOccupancyMapNode`（双输入按 frame 缓冲、处理、广播）+ 单测。
6. `TemporalMapVisualizerNode`（世界坐标 BEV PNG/窗口、旋转 Ego 标记）+ 测试。
7. `PipelineManager` 参数分发、`config/pipeline_sscrs_temporal.json`、集成脚本与 README。
8. 108 帧集成运行、性能 profiling（必要时优化）、全量回归并提交推送。

## 9. 已确认范围决定

- 地图表示采用方案 A：odom/world 坐标系下稠密滚动局部体素栅格；默认 640×640×32、0.2m，可配置。
- 位姿两者都做：外部输入优先 + LiDAR 点云里程计兜底；`auto` 为默认模式。
- 相机彩色信息投影到占用画面可行，Phase 2 单独分支实现，Phase 1 只预留 RGB 字段与快照接口。
- 本阶段不接入规划器/costmap、不加入相机输入、不实现全局 SLAM。
