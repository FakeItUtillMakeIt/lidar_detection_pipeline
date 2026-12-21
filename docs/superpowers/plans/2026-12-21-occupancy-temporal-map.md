# 时序局部占用地图 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 SSC-RS 单帧语义占用之后实现基于位姿的跨帧滚动局部占用地图（外部位姿优先 + LiDAR 点云里程计兜底），并输出每帧世界坐标系占用 BEV PNG。

**Architecture:** 新增 `EgoPosePacket` / `TemporalOccupancySnapshot` / `TemporalOccupancyPacket` 与 `TemporalMapConfig`；核心为不依赖节点/OpenCV 的 `TemporalOccupancyMap` 和纯 C++/Eigen 的 `LidarOdometry`；节点层由 `pose_estimator`、`temporal_occupancy_map`、`temporal_map_visualizer` 组成，通过 `cloud_fanout` 把点云同时送往占用推理与位姿估计，地图节点按 `frame_id` 缓冲双输入后融合。相机彩色投影留待 Phase 2，仅预留 RGB 字段。

**Tech Stack:** C++17, Eigen3, OpenCV (`WITH_OPENCV=ON`), GTest, CMake, existing SSC-RS `OccupancyPacket`/node pipeline; runtime 不引入 Python/PCL/ROS2。

**Spec:** `docs/superpowers/specs/2026-12-21-occupancy-temporal-map-design.md`

## Global Constraints

- 分支：`feat/occupancy-temporal-map`（基于 `feat/ssc-rs-trt`）；运行时不得引入 Python 进程/服务，不依赖 PCL。
- 现有 `OccupancyPacket` 保持 `kWidth=256`、`kHeight=256`、`kDepth=32`、`kVoxelSize=0.2f`、`kOriginX=0.0f`、`kOriginY=-25.6f`、`kOriginZ=-2.0f`，索引 `(x*256+y)*32+z`，值 0..19；不要修改其布局/语义。
- `TemporalMapConfig` 默认值：`resolution=0.2f`、`map_width=map_height=640`、`map_depth=32`、`recenter_threshold_cells=48`、`z_recenter_threshold_cells=8`、`hit_alpha=0.55f`、`conflict_alpha=0.30f`、`miss_alpha=0.35f`、`occupied_threshold=0.30f`、`min_confidence=0.02f`、`decay_half_life_s=8.0f`、`decay_sweep_interval_frames=10`、`nominal_frame_dt_s=0.1f`、`use_free_space_clearing=true`、`enable_color=false`、`max_pending_frames=8`。
- 坐标约定：`T_world_lidar` 行主序 4×4，`p_world = R * p_lidar + t`；纯 LiDAR 里程计首帧 `T_world_lidar = I`；z 回中目标保持 `ego_z - origin_z ≈ 2.0m`。
- 位姿模式：`auto` 默认，外部文件只有在首个处理帧存在对应位姿时才启用，否则整段忽略外部文件使用 LO；外部回归/切换差异超 `pose_reset_translation=1.0f` 或 `pose_reset_rotation_deg=10.0f` 时置 `reset_map=true`；`external` 缺帧输出 `valid=false`；`lidar_odometry` 忽略外部文件。
- ICP 首版 point-to-point ICP（Eigen + 自建最近邻，不用 PCL/nanoflann），合成单测要求 0.5–3m 平移、2–10° 旋转恢复误差 ≤0.15m/≤2°；允许在保持接口/确定性/验收指标前提下调整参数或升级 algorithm。
- 集成验收集（`data/test_1` 108 帧）：退出码 0、108 张 PNG、统计日志 108 帧、degraded ≤10%、首末位移 ≥1.0m、至少 50 帧 `retained_occupied>0`、0/50/107 帧 PNG 哈希互异、端到端 ≥5 FPS。
- 不修改 `config/pipeline_sscrs.json`、`pipeline_sscrs_astar.json`、`pipeline_sscrs_pf.json`；既有 CTest（12 项）与 `verify_sscrs_files.sh`、`verify_sscrs_planning.sh`、`verify_sscrs_acceptance.sh`、`verify_visualizer_files.sh` 必须继续通过。
- 本阶段不实现相机输入/彩色投影/costmap/规划器接入；只保留 snapshot 的 `rgb`/`color_valid`/`hasColor()` 字段。

## Review Focus

- 畸形的外部位姿文件 / 缺首帧 / 中途缺失 / 解析失败：`auto` 不应静默错位，应忽略无首帧的文件或 reset；`external` 应输出 invalid 帧。（Task 4 测试）
- 空点云、全 NaN、点数不足、过大帧间跳变：LiDAR 里程计应有限输出、标记 degraded、不崩溃且不产生 NaN 位姿。（Task 3 测试）
- 占用包与位姿包任意顺序、重复/旧帧、无效位姿、`reset_map` 清空历史：节点不得崩溃或错配帧。（Task 5 测试）
- 自车移动触发 x/y/z 滚动回中：历史占用坐标保持对齐、越界体素被裁掉、z 方向保持 `ego_z - origin_z≈2.0m` 不裁 SSC z 范围。（Task 2 测试）
- 空/小尺寸地图、`scale`、移动/旋转 Ego 标记、无 DISPLAY 环境：可视化仍生成合法 PNG 且内容更新。（Task 6 测试）

---

### Task 1: 数据包、配置类型与变换辅助函数

**Files:**
- Modify: `include/lidar_core/core/packet.h`（末尾追加 `PoseSource`、`EgoPosePacket`、`TemporalOccupancySnapshot`、`TemporalOccupancyPacket`；加 `#include <array>`）
- Create: `include/lidar_core/core/temporal_map_types.hpp`
- Modify: `CMakeLists.txt`（无条件 `find_package(Eigen3 REQUIRED)`；`lidar_core`/`lidar_nodes` 链接 `Eigen3::Eigen`；后续任务会继续追加源文件/测试）
- Test: `tests/sscrs/test_temporal_map_types.cpp`

**Interfaces:**
- Consumes: 现有 `BasePacket`、`OccupancyPacket` 常量。
- Produces:
  - `core::PoseSource { External=0, LidarOdometry=1 }`
  - `core::EgoPosePacket { bool valid=false; PoseSource source; std::array<float,16> transform = identity; bool degraded=false; bool reset_map=false; clone() deep copy }`
  - `core::TemporalOccupancySnapshot { int width,height,depth; float resolution; float origin_x,origin_y,origin_z; std::vector<uint8_t> classes; std::vector<uint8_t> rgb; std::vector<uint8_t> color_valid; size_t index(int,int,int) const; bool hasColor() const; }`
  - `core::TemporalOccupancyPacket { std::shared_ptr<const TemporalOccupancySnapshot> snapshot; float ego_x,ego_y,ego_z,ego_yaw; PoseSource pose_source; clone() 共享 snapshot }`
  - `core::TemporalMapConfig`（Global Constraints 中默认值字段）与 `core::TemporalMapStats { size_t observed_occupied, observed_empty, map_occupied, retained_occupied; int recenter_count; float update_ms; }`
  - `core::Transform4f = std::array<float,16>` 与内联函数 `identityTransform()`, `composeTransform(const Transform4f& a, const Transform4f& b)`（返回 `a*b`）, `isFiniteTransform()`, `transformPoint(t,x,y,z,ox,oy,oz)`, `yawFromTransform(t)`, `transformTranslationDiff(a,b)`, `transformRotationDiffDeg(a,b)`（定义为 `acos(clamp((trace(Ra^T Rb)-1)/2,-1,1))` 转度）。

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_temporal_map_types.cpp`：断言 `EgoPosePacket` 默认 `transform` 为单位阵且 `valid=false`；`clone()` 深拷贝字段；`composeTransform` 正确合成平移/旋转（例如绕 z 90° 乘平移）；`transformPoint` 正确；`yawFromTransform` 对 90° 返回 `pi/2`；`transformRotationDiffDeg` 对单位阵 vs 90° 返回约 90；`TemporalOccupancySnapshot::index` 与 `hasColor()`（空 rgb 为 false，`rgb.size==3*numel && color_valid.size==numel` 为 true）；`TemporalOccupancyPacket::clone()` 与原对象共享同一 `snapshot` 且 `frame_id` 相同。

- [ ] **Step 2: 编译测试确认失败**

在 `CMakeLists.txt` 添加 `test_temporal_map_types` 可执行文件（`tests/sscrs/test_temporal_map_types.cpp`，链接 `lidar_nodes`、`lidar_core`、`GTest::gtest_main`、`Eigen3::Eigen`），`add_test(NAME temporal_map_types COMMAND test_temporal_map_types)`。先配置构建（`cmake -S . -B build && cmake --build build --target test_temporal_map_types -j"$(nproc)"`），预期因类型/函数未定义编译失败。

- [ ] **Step 3: 实现新类型与辅助函数**

在 `packet.h` 追加类型；在 `temporal_map_types.hpp` 定义配置、stats 和变换内联函数；`CMakeLists.txt` 将 Eigen3 查找改为无条件并链接给 `lidar_core`/`lidar_nodes`。不修改既有 packet 字段。

- [ ] **Step 4: 构建并运行测试通过**

Run: `cmake -S . -B build && cmake --build build --target test_temporal_map_types -j"$(nproc)" && ctest --test-dir build -R temporal_map_types --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add include/lidar_core/core/packet.h include/lidar_core/core/temporal_map_types.hpp CMakeLists.txt tests/sscrs/test_temporal_map_types.cpp
git commit -m "feat: 新增时序占用数据包与地图配置类型"
```

---

### Task 2: TemporalOccupancyMap 核心

**Files:**
- Create: `src/nodes/mapping/temporal_occupancy_map.h`
- Create: `src/nodes/mapping/temporal_occupancy_map.cpp`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入 `temporal_occupancy_map.cpp`，添加 `test_temporal_occupancy_map` 测试）
- Test: `tests/sscrs/test_temporal_occupancy_map.cpp`

**Interfaces:**
- Consumes: Task 1 的 `TemporalMapConfig`、`Transform4f`、`OccupancyPacket`、`EgoPosePacket`、`TemporalOccupancySnapshot`。
- Produces: `class TemporalOccupancyMap`:
  - `explicit TemporalOccupancyMap(const TemporalMapConfig& config = {});`
  - `std::shared_ptr<const TemporalOccupancySnapshot> update(const OccupancyPacket& occupancy, const EgoPosePacket& pose, TemporalMapStats* stats = nullptr);`
  - `void reset();`
  - `const TemporalMapConfig& config() const;`
  - `bool initialized() const;`
  - `uint8_t classAtWorld(float wx, float wy, float wz) const;`（返回按 `occupied_threshold` 过滤后的输出类别，空/低于阈值返回 0）
  - `float confidenceAtWorld(float wx, float wy, float wz) const;`（返回内部 confidence，空返回 0）

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_temporal_occupancy_map.cpp`，使用小地图配置（`resolution=0.2f, map_width=map_height=64, map_depth=32`，测试按需覆盖 `recenter_threshold_cells`/`decay_half_life_s`/`decay_sweep_interval_frames`/`use_free_space_clearing`）。辅助函数构造全零 `256×256×32` `OccupancyPacket`、在给定 ego 栅格索引写入类别、构造 `EgoPosePacket`（平移+yaw，identity 默认）。测试必须覆盖：
1. 首帧：在 SSC `(25,128,15)` 写入 class 1（世界点约 `(5.1,0.1,1.1)`），pose identity，`update` 后 `classAtWorld` 为该类、`snapshot->classes` 对应索引非零、`stats.observed_occupied==1`、`stats.retained_occupied==0`、`map_occupied>=1`。
2. 跨帧同点融合：帧0 pose identity + 同一世界物体位于 ego `x=5.1`；帧1 pose 平移 `+1.0m x`，占用包在对应新 ego 索引（约 `x=4.1m`）写同一 class；两次 update 后该世界点仍为 class，`map_occupied` 不凭空增加重复点，且 `confidenceAtWorld` 大于帧0。
3. 历史保留：帧0 写入物体后，帧1 自车前进 `+6.0m x`（物体变为 `x<0` 超出前向 SSC 范围），帧1 全空占用；`stats.retained_occupied>0` 且 `classAtWorld(5.1,0.1,1.1)==1`（未被空隙清除）。
4. 空闲清除：帧0 写入 cell，随后相同 pose 全空帧连续 update（`miss_alpha=0.35`）：第一帧后 `classAtWorld==0` 但 `confidenceAtWorld≈0.20`（容差 0.01），第二帧后 `confidenceAtWorld==0`、内部清除。
5. 冲突不闪烁：同 pose 连续两帧 class 1（conf≈0.80），下一帧同位置 class 2：`classAtWorld` 仍为 1 且 confidence 约 `0.50`；再输入足够冲突帧后切换到 class 2。
6. 时间衰减：`use_free_space_clearing=false`，设 `decay_half_life_s=1.0`、`decay_sweep_interval_frames=1`，帧0 在 `t=1s` 写入 cell，随后只推进空占用时间戳（不触碰该 cell）至 `t=11s`；`classAtWorld` 被衰减清空（低于 `min_confidence`）。
7. x/y 滚动回中：`map_width=map_height=64`、`recenter_threshold_cells=4`、`use_free_space_clearing=false`；帧0 identity 在 SSC `x=0`（世界 `x≈0.1`）与 `x=25`（世界 `x≈5.1`）各写入一个物体；帧1 pose 平移 `+10.0m x` 空占用；`stats.recenter_count>=1`，新 snapshot 的 `origin_x≈3.6`，`x≈5.1` 物体仍保留（`classAtWorld` 正确），`x≈0.1` 物体因移出窗口被丢弃。
8. z 回中：`z_recenter_threshold_cells=4`、`use_free_space_clearing=false`；帧0 origin_z≈-2、物体世界 `z≈1.1`；帧1 pose `z=+2.0m`；`origin_z` 回中后满足 `|ego_z - origin_z - 2.0| <= resolution`，世界 `z≈1.1` 物体仍保留。
9. `reset_map`：帧0 写入物体；帧1 pose 平移 `+20m` 且 `reset_map=true`；旧世界点不再保留，窗口按新 ego 重新居中。
10. 无效输入：`pose.valid=false`、含 NaN 的 transform、`classes.size()!=256*256*32` 均返回 `nullptr` 且不崩溃；全空占用返回合法全空 snapshot、`map_occupied==0`；`reset()` 后再 update 重新初始化。

- [ ] **Step 2: 编译确认失败**

在 `CMakeLists.txt` 添加测试目标（`src/nodes/mapping` include dir，链接 `lidar_nodes`、`lidar_core`、`GTest::gtest_main`、`Eigen3::Eigen`），构建预期因 `TemporalOccupancyMap` 不存在而失败。

- [ ] **Step 3: 实现 `TemporalOccupancyMap`**

实现要点（细节见 spec §6.1）：
- 内部 SoA 存储 `classes/confidence/last_update_ns`（可选颜色数组仅在 `enable_color=true` 分配，Phase 1 `enable_color` 默认 false；如为 true 也至少可用但无颜色输入），`reset()` 清空并复位 origin/计数/初始化标志；
- 输入校验与 `pose.reset_map` 处理；
- 首帧/滚动窗口初始化与整格平移（x/y 阈值、z 按 `|ego_z - origin_z - 2.0| > z_recenter_threshold_cells*resolution` 回中到 `ego_z-2.0` 的量化值）；
- 时间基准：使用 `timestamp_ns`，为 0 或非递增时按 `nominal_frame_dt_s` 生成递增等效时间；
- 遍历全部 `256×256×32` SSC 体素中心，变换到 world 后 bounds check，执行懒衰减 + hit/conflict/miss 规则（spec §6.1 第 4/5 条）并更新时间戳；
- 周期性全图衰减清理（`decay_sweep_interval_frames`）；
- 生成按 `occupied_threshold` 过滤的 `TemporalOccupancySnapshot`（`rgb/color_valid` 在 Phase 1 为空），填 `stats`（`observed_occupied/observed_empty/map_occupied/retained_occupied/recenter_count/update_ms`，`retained_occupied` 为本帧未被观测更新但仍为输出的占用体素数）；
- 实现 `classAtWorld/confidenceAtWorld` 的 world→map 索引与边界判断。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_temporal_occupancy_map -j"$(nproc)" && ctest --test-dir build -R temporal_occupancy_map --output-on-failure`
Expected: 上述 10 类断言全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/mapping/temporal_occupancy_map.h src/nodes/mapping/temporal_occupancy_map.cpp CMakeLists.txt tests/sscrs/test_temporal_occupancy_map.cpp
git commit -m "feat: 实现跨帧滚动局部占用地图核心"
```

---

### Task 3: LiDAR 点云里程计

**Files:**
- Create: `src/nodes/mapping/lidar_odometry.h`
- Create: `src/nodes/mapping/lidar_odometry.cpp`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入 `lidar_odometry.cpp`，添加 `test_lidar_odometry`）
- Test: `tests/sscrs/test_lidar_odometry.cpp`

**Interfaces:**
- Consumes: `core::PointXYZI`、`core::Transform4f`/变换辅助（Task 1）。
- Produces:
  - `struct LidarOdometryConfig { float voxel_size=0.4f; float max_correspondence=1.0f; int max_iterations=20; int min_points=50; float max_translation=2.0f; float max_rotation_deg=20.0f; float max_range=50.0f; int max_points=8000; float convergence_threshold=1e-4f; };`
  - `struct LidarOdometryResult { core::Transform4f transform=identity; bool success=false; bool degraded=false; float fitness=0.0f; int correspondences=0; };`
  - `class LidarOdometry { explicit LidarOdometry(const LidarOdometryConfig& config = {}); LidarOdometryResult estimate(const std::vector<core::PointXYZI>& current_points); void reset(); };`
  - `estimate` 语义：返回值 `transform` 是 `T_prev_curr`（把当前帧 LiDAR 坐标点变换到上一帧 LiDAR 坐标系，`p_prev = R*p_curr + t`）；首次调用（含有效点云）返回单位阵 `success=true degraded=false` 并保存降采样点云；后续使用上一帧相对运动作为 ICP 初始猜测；ICP 失败/输入不足时返回有限的预测/上一相对变换，`success=false degraded=true`；无论成功失败都用当前帧降采样点云更新“上一帧”存储，保持下一帧可继续（首帧点云为空/不可用时 `success=false degraded=true`，返回单位阵且不崩溃）。

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_lidar_odometry.cpp`，构造确定性合成点云（例如多平面/随机采样的 3000–6000 个点，覆盖 ±20m、z∈[-2,4]；用固定种子/mt19937）。测试覆盖：
1. `FirstCallReturnsIdentityAndIsNotDegraded`：首帧有效点云 `transform==identity`、`success=true`、`degraded=false`。
2. `RecoversKnownTranslation`：令第二帧点云 `P_curr = P_prev - delta`（代表自车平移 `delta`），对 `delta=(1.0,0,0)`、`(2.0,0.5,0)` 断言 `success=true, degraded=false`，恢复 transform 平移误差 ≤0.15m（与真值 `delta` 对比）、旋转误差 ≤2°。
3. `RecoversKnownTranslationYaw`：构造自车平移+旋转（如 `delta=(1.0,0.2,0)`、`yaw=5°`）的对应点云，`T_prev_curr = T_world_prev^{-1} * T_world_curr` 真值；断言平移误差 ≤0.15m、旋转误差 ≤2°、`success=true`。
4. `EmptyOrNanCloudDegradesSafely`：首帧有效后，第二帧空点云 → `success=false, degraded=true`，`transform` 所有元素有限；第二帧全 NaN → 同样安全；`reset()` 后下一次有效点云回到首帧 identity 成功行为。
5. `RejectsExcessiveJump`：第二帧相对首帧位移 > `max_translation`（如 `(10,0,0)`）或大角度时，结果被拒绝并 `degraded=true`、`success=false`、transform 有限；进程不崩溃。

- [ ] **Step 2: 构建确认失败**

CMake 添加 `test_lidar_odometry` 目标，构建预期因 `LidarOdometry` 未定义失败。

- [ ] **Step 3: 实现 `LidarOdometry`**

实现要点：
- 预处理：过滤非有限点、按 `max_range` 裁剪、`voxel_size` 体素降采样（每体素取质心/均值），按固定遍历顺序截断到 `max_points`（确定性）；
- 自建 3D 体素网格（`unordered_map` 或排序网格）实现最近邻查找，不用 PCL/nanoflann；
- ICP：以上一帧 `last_transform_` 为初始猜测，迭代最近点找对应（`max_correspondence`），Eigen SVD/`umeyama` 求刚体变换，收敛阈值；累计变换得到 `T_prev_curr`（核对方向：`p_prev ≈ R*p_curr + t`）；
- 合法性检查：对应点数 ≥ `min_points`、平移 ≤ `max_translation`、旋转 ≤ `max_rotation_deg`、矩阵有限；失败返回有限预测变换并标记 `success=false, degraded=true`；成功更新 `last_transform_`；
- 首帧/空输入/重置行为按 Interfaces 定义。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_lidar_odometry -j"$(nproc)" && ctest --test-dir build -R lidar_odometry --output-on-failure`
Expected: PASS（若按测试点云参数需要微调实现参数，只能调整算法内部默认/实现，须保持测试容差和接口不变）。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/mapping/lidar_odometry.h src/nodes/mapping/lidar_odometry.cpp CMakeLists.txt tests/sscrs/test_lidar_odometry.cpp
git commit -m "feat: 实现 Eigen LiDAR 点云里程计"
```

---

### Task 4: PoseEstimatorNode（外部位姿解析 + 自动降级）

**Files:**
- Create: `src/nodes/mapping/pose_estimator_node.h`
- Create: `src/nodes/mapping/pose_estimator_node.cpp`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入 `pose_estimator_node.cpp`，添加 `test_pose_estimator_node`）
- Test: `tests/sscrs/test_pose_estimator_node.cpp`

**Interfaces:**
- Consumes: `LidarOdometry`/`LidarOdometryConfig`、`EgoPosePacket`、`Transform4f` 辅助函数。
- Produces:
  - `enum class PoseEstimatorMode { Auto = 0, External = 1, LidarOdometry = 2 };`
  - `struct PoseEstimatorConfig { PoseEstimatorMode mode = PoseEstimatorMode::Auto; std::string pose_file; std::string pose_format = "auto"; LidarOdometryConfig odom; float reset_translation = 1.0f; float reset_rotation_deg = 10.0f; };`
  - `class PoseEstimatorNode : public core::Node { PoseEstimatorNode(); explicit PoseEstimatorNode(const PoseEstimatorConfig&); ~PoseEstimatorNode() override; void setPoseEstimatorConfig(const PoseEstimatorConfig&); const PoseEstimatorConfig& getPoseEstimatorConfig() const; bool start() override; void stop() override; void pushData(std::shared_ptr<core::BasePacket>) override; };`
  - 注册名：`REGISTER_NODE("pose_estimator", PoseEstimatorNode)`。
  - 输入 `PointCloudPacket`，输出 `EgoPosePacket`（`broadcast`）。
  - 外部位姿文件格式：`kitti`（每行 12 个 float = 行主序 3×4 `T_world_lidar`，数据行索引=frame_id；跳过空行与 `#` 注释）；`csv`（逗号/空白分隔，8 列 `frame_id tx ty tz qx qy qz qw` 或 13 列 `frame_id` + 12 个行主序 3×4 元素）；`auto` 按扩展名 `.csv` 选 csv，否则 kitti；解析坏行记录警告并跳过。

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_pose_estimator_node.cpp`（测试临时文件放 `/tmp/opencode` 下 `mkdtemp` 目录并及时清理；用 `CaptureNode<EgoPosePacket>` 收集输出）。测试必须覆盖：
1. `ParsesKittiPoseFileAndPrefersExternal`：写两行 identity / 平移 `(2,3,4)` 的 kitti txt；mode Auto；push 两个 `PointCloudPacket`（frame 0/1，带少量有效合成点）；断言输出两帧 `valid=true, source=External, degraded=false, reset_map=false`，transform 平移分别≈(0,0,0)/(2,3,4)。
2. `ParsesCsvQuaternionPose`：写 csv `7 3 4 5 0 0 0.70710678 0.70710678`（yaw≈90°）；mode External；push frame 7 点云；断言 `valid=true, source=External`，平移≈(3,4,5)，`yawFromTransform≈pi/2`（容差 1e-3），旋转误差 ≤1°。
3. `AutoIgnoresExternalWithoutFirstFrame`：写 CSV 仅包含 frame 1 的外部位姿（平移 99m）；mode Auto；push frame 0、frame 1 相同合成点云；断言两帧 `source=LidarOdometry`、`valid=true`，frame1 平移远小于 99（未被外部错用）。
4. `AutoFallsBackThenResetsOnExternalReturn`：写 CSV 含 frame0 identity、frame2 平移 `(10,0,0)`（缺 frame1）；mode Auto；push frame0/1/2 合成点云（frame0、frame1 相同点云使 LO≈0 运动；frame2 任意）；断言 frame1 `source=LidarOdometry, valid=true, degraded=false`、frame2 `source=External, reset_map=true`（差异 10m > `reset_translation=1.0f`）。
5. `ExternalModeMissingFrameIsInvalid`：mode External、pose_file 仅 frame0；push frame0 有效 external，push frame1 → `valid=false`。
6. `LidarOdometryModeIgnoresExternalAndRecoversMotion`：mode LidarOdometry，pose_file 指向一个平移 99m 的文件（应被忽略）；push frame0 合成世界点云、frame1 根据已知自车运动 `+1.0m x` 变换后的当前帧点云；断言 frame1 `source=LidarOdometry, valid=true, degraded=false`，估计平移误差 ≤0.15m、旋转误差 ≤2°。
7. `MissingOrCorruptPoseFileFallsBackSafely`：mode Auto、pose_file 不存在或内容非法；start + push 两个有效合成点云；断言不崩溃、输出 valid、source=LidarOdometry；mode External 同条件 → valid=false 或明确失败、不崩溃。

- [ ] **Step 2: 构建确认失败**

CMake 添加测试目标，构建预期因节点未定义失败。

- [ ] **Step 3: 实现 `PoseEstimatorNode` 与文件解析**

实现要点（spec §6.3）：
- `start()`：若配置 `pose_file` 非空且 mode != LidarOdometry，读取/解析外部位姿表到 `std::map<uint64_t, Transform4f>`；解析失败只记录警告不阻止启动；构造 `LidarOdometry`；
- `pushData`：非 `PointCloudPacket` 记录错误返回；每帧（含外部可用帧）调用 `odom_.estimate(points)` 保持点云/速度状态；
  - 首帧处理：若 mode Auto 且已加载外部表但表中没有该帧（或解析失败/空文件），置 `external_disabled_=true` 并警告；以后整段忽略外部；
  - 外部位姿可用（Auto 未禁用 / External）：`T_world_curr = external`；Auto 中若上一帧不是外部且之前存在有效世界位姿，用 LO 预测 `T_world_pred = T_world_prev * odom_result.transform` 与 external 比较，平移差 > reset_translation 或旋转差 > reset_rotation_deg 则 `reset_map=true`；更新 `T_world_prev`、`has_world_prev_`；
  - 外部不可用且 mode 允许 LO：首帧（无上一有效位姿或第一帧）`T_world_curr = identity`；否则 `T_world_curr = T_world_prev * odom_result.transform`；`degraded = odom_result.degraded`；若无上一有效位姿（如 External 模式前序 invalid 后切换到? 该模式不走 LO）使用 identity；
  - 更新内部状态；`EgoPosePacket` 设置 `frame_id/timestamp_ns`、`valid`、`source`、`transform`、`degraded`、`reset_map` 并 `broadcast`；External 模式缺失外部位姿时仍广播 `valid=false` 包；
- `stop()` 清理/复位状态，`isRunning` 状态一致；`set/get` 配置接口。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_pose_estimator_node -j"$(nproc)" && ctest --test-dir build -R pose_estimator_node --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/mapping/pose_estimator_node.h src/nodes/mapping/pose_estimator_node.cpp CMakeLists.txt tests/sscrs/test_pose_estimator_node.cpp
git commit -m "feat: 新增外部位姿与 LiDAR 里程计融合的 pose_estimator 节点"
```

---

### Task 5: TemporalOccupancyMapNode（双输入缓冲与发布）

**Files:**
- Create: `src/nodes/mapping/temporal_occupancy_map_node.h`
- Create: `src/nodes/mapping/temporal_occupancy_map_node.cpp`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入 `temporal_occupancy_map_node.cpp`，添加 `test_temporal_map_nodes`）
- Test: `tests/sscrs/test_temporal_map_nodes.cpp`

**Interfaces:**
- Consumes: Task 2 `TemporalOccupancyMap`/`TemporalMapConfig`、Task 1 `TemporalOccupancyPacket`、`OccupancyPacket`、`EgoPosePacket`。
- Produces: `class TemporalOccupancyMapNode : public core::Node`:
  - 构造/析构；`void setTemporalMapConfig(const core::TemporalMapConfig&); const core::TemporalMapConfig& getTemporalMapConfig() const;`
  - `bool start() override; void stop() override; void pushData(std::shared_ptr<core::BasePacket>) override;`
  - 注册名：`REGISTER_NODE("temporal_occupancy_map", TemporalOccupancyMapNode)`。
  - 每帧成功处理后 INFO 日志行包含固定字段：`[TemporalOccupancyMapNode] frame_id=<id> pose_source=<external|lidar_odometry> degraded=<0|1> reset_map=<0|1> ego_x=<f> ego_y=<f> ego_z=<f> observed_occupied=<n> observed_empty=<n> map_occupied=<n> retained_occupied=<n> recenter_count=<n> update_ms=<f>`。

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_temporal_map_nodes.cpp`（小地图配置 `map_width=map_height=64, map_depth=32, resolution=0.2f`；`CaptureNode<TemporalOccupancyPacket>`）：
1. `ProcessesOccupancyThenPose`：同 frame0 先 push occupancy（class1 at `(25,128,15)`）再 push pose identity → 下游收到 1 个 `TemporalOccupancyPacket`，`snapshot` 有对应体素、`frame_id==0`、`ego_x/y` 与位姿一致、`pose_source` 匹配。
2. `ProcessesPoseThenOccupancy`：frame1 先 pose 后 occupancy → 同样收到 1 个输出，顺序无关。
3. `BuffersOutOfOrderAndIgnoresStale`：先 push frame1 occupancy 不 push pose（无输出）；再 push frame0 的 occupancy+pose → 只处理 frame0；再 push frame1 pose → 处理 frame1（按 frame_id 顺序）；重复 push frame0 包不再输出；frame_id 更旧的包被忽略。
4. `MissingPoseOrInvalidPoseSkipsSafely`：只 push occupancy 无 pose → 无输出；push `EgoPosePacket{valid=false}` + occupancy → 无输出、不崩溃；push nullptr/其他类型 packet → 不崩溃。
5. `ResetMapClearsHistory`：frame0 写入 cell 并输出；frame1 pose `reset_map=true` 平移 +20m + 新 occupancy；输出 snapshot 不含 frame0 世界点、ego 在 snapshot 原点中心附近。
6. `PendingOverflowDropsOldestWithoutCrash`：连续 push 超过 `max_pending_frames` 个 occupancy 不 push pose，不崩溃；之后提供对应 pose 只处理未丢弃帧或安全忽略；节点仍可继续处理新帧。

- [ ] **Step 2: 构建确认失败**

CMake 添加测试目标，构建预期因节点未定义失败。

- [ ] **Step 3: 实现节点**

实现要点：
- `std::mutex` 保护 pending `std::map<uint64_t, PendingFrame>`（`occupancy` / `pose`+`has_pose`），最多 `max_pending_frames`，超限丢最旧并警告；
- `pushData` 动态转换 `OccupancyPacket`/`EgoPosePacket`；其它/空包记录错误或忽略；
- 每收到一个包，循环检查 map 中最小的同时具备 occupancy+pose 的 frame；若 `frame_id <= last_processed_frame_` 则丢弃；否则调用 `map_.update(...)`，成功则构造 `TemporalOccupancyPacket`（`snapshot`、`ego_x/y/z/yaw`、`pose_source`）并 `broadcast`，记录固定格式 INFO 日志；失败记警告并仍更新/推进已处理状态避免卡住；处理完删除 entry；
- `reset_map` 由 `TemporalOccupancyMap::update` 处理（调用前日志记录），节点无需另写历史清理逻辑；`start/stop` 管理运行状态并初始化配置。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_temporal_map_nodes -j"$(nproc)" && ctest --test-dir build -R temporal_map_nodes --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/mapping/temporal_occupancy_map_node.h src/nodes/mapping/temporal_occupancy_map_node.cpp CMakeLists.txt tests/sscrs/test_temporal_map_nodes.cpp
git commit -m "feat: 新增 temporal_occupancy_map 节点"
```

---

### Task 6: TemporalMapVisualizerNode

**Files:**
- Create: `src/nodes/output/temporal_map_visualizer_node.h`
- Create: `src/nodes/output/temporal_map_visualizer_node.cpp`
- Modify: `CMakeLists.txt`（`OUTPUT_NODE_SOURCES` 加入 `temporal_map_visualizer_node.cpp`，添加 OpenCV 条件测试目标 `test_temporal_map_visualizer`）
- Test: `tests/sscrs/test_temporal_map_visualizer.cpp`

**Interfaces:**
- Consumes: Task 1 `TemporalOccupancyPacket`/`TemporalOccupancySnapshot`；`IOutputNode`；`WITH_OPENCV`。
- Produces: `class TemporalMapVisualizerNode : public IOutputNode`：
  - `bool start() override; void stop() override; void pushData(std::shared_ptr<core::BasePacket>) override;`
  - `void setOutputDir(const std::string&) override; void setOutputType(const std::string&) override; std::string getOutputDir() const override; void close() override;`
  - `void setScale(int scale); int getScale() const;`（`scale<=0` 回落 1）
  - 注册名：`REGISTER_NODE("temporal_map_visualizer", TemporalMapVisualizerNode)`。
  - 输出 `output_dir/temporal_map_<frame_id:06>.png`，图像尺寸 `width*scale × height*scale`；世界坐标 x→列、y 向上（行翻转），每个 (x,y) 取最高 z 非空类别，使用与 `OccupancyVisualizerNode` 相同的 20 类 BGR 色表；若 `snapshot->hasColor()` 且该体素 `color_valid` 非零则用 RGB（BGR 存图时注意通道顺序），否则语义色；在地图像素位置画朝向 `ego_yaw` 的青色三角形 Ego 标记（`BGR(255,255,0)`、白色描边）。`output_type` 语义沿用现有 visualizer（`file`/`window`/`display`/`both`，`output_dir` 非空始终写文件）；无 DISPLAY 时窗口自动降级为只写文件。

- [ ] **Step 1: 写失败测试**

创建 `tests/sscrs/test_temporal_map_visualizer.cpp`（`#ifdef WITH_OPENCV`，临时目录在 `/tmp/opencode` 下创建清理）：
1. `WritesMapPngWithSemanticColorsAndEgo`：构造小 snapshot `width=8,height=8,depth=2,resolution=1.0,origin_x=-4,origin_y=-4,origin_z=-2`，在 `(5,2,0)` 写 class 1，ego 设在 map 原点对应位置附近（如 `ego_x=-3.5, ego_y=-3.5, ego_yaw=0`），`scale=2`；push 到 `output_type=file` 节点；断言文件存在（`temporal_map_000042.png`）、`img.cols==16,img.rows==16`；类别对应像素块（col `5*2` 起、row `(8-1-2)*2` 起）为 `BGR(245,150,100)`；图像中存在青色像素（Ego 标记）。
2. `EmptyMapStillWritesWithEgo`：全空 snapshot，ego 任意，输出合法 PNG，背景黑色、存在青色 Ego 像素（尺寸正确）。
3. `EgoMovesAndRotatesImage`：相同地图内容，分别以 `ego_yaw=0` 与 `ego_yaw=pi/2`（或不同 ego_x/y）渲染两次，断言两张图字节/哈希不同（证明确实使用 ego 位姿）。
4. `ScaleAndColorHook`：`scale=1` 与 `scale=3` 分别输出尺寸正确；构造含 `rgb`/`color_valid` 的 snapshot（`hasColor()==true`）验证有效颜色被使用（如填充 `rgb` 为纯红/绿，检查图像像素）；另测 `setScale(0)` 回落 1。
5. `InvalidOrNullPacketDoesNotCrash`：push nullptr、`OccupancyPacket`、空 `snapshot` 的 `TemporalOccupancyPacket` 不崩溃且不写错误文件；无 DISPLAY（未调用窗口/测试仅 output_type=file）正常落盘。

- [ ] **Step 2: 构建确认失败**

CMake 按 `if(WITH_OPENCV)` 添加 `test_temporal_map_visualizer`（`target_compile_definitions(... WITH_OPENCV)`、链接 `lidar_nodes lidar_core GTest::gtest_main ${OpenCV_LIBS}`，include `tests/sscrs`、`src`、`src/nodes/output`、`src/nodes/mapping`），构建预期失败。

- [ ] **Step 3: 实现 `TemporalMapVisualizerNode`**

实现要点（spec §6.5）：
- 复用 `ensureDirectoryExists` 风格创建输出目录；`namedWindow` 失败时降级；`close()` 处理窗口；
- 渲染：遍历 snapshot x,y 取最高 z 非空类别（注意索引 `(x*height+y)*depth+z`），颜色优先 `hasColor()` 有效 RGB，映射到 `scale×scale` 像素块，行按 `(height-1-y)` 翻转；
- Ego 标记：世界坐标转像素 col/row，用 ego_yaw 旋转局部三角（前向 `+x` 长 `max(6, 12*scale)` px、半宽 `max(4, 6*scale)` px），`cv::fillPoly` 青色 + 白色轮廓；
- 写文件名 `temporal_map_%06llu.png`（`PRIu64`），日志失败警告；每帧 INFO 简短日志；线程安全 mutex；
- `pushData` 只处理 `TemporalOccupancyPacket` 且 snapshot 非空/尺寸合法。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_temporal_map_visualizer -j"$(nproc)" && ctest --test-dir build -R temporal_map_visualizer --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/output/temporal_map_visualizer_node.h src/nodes/output/temporal_map_visualizer_node.cpp CMakeLists.txt tests/sscrs/test_temporal_map_visualizer.cpp
git commit -m "feat: 新增时序局部占用地图可视化节点"
```

---

### Task 7: 管线配置、参数分发、集成验收与文档

**Files:**
- Modify: `src/core/pipeline_manager.cpp`（包含新节点头；type 含 `pose_estimator` 解析 `PoseEstimatorConfig`；type 含 `temporal_occupancy_map` 解析 `TemporalMapConfig`；type=`temporal_map_visualizer` 解析 `scale`）
- Create: `config/pipeline_sscrs_temporal.json`
- Create: `tests/verify_sscrs_temporal.sh`
- Modify: `README.md`
- Modify: `tests/verify_sscrs_acceptance.sh`（可选：加入 temporal 检查脚本或保持独立并在验收文档中说明；若加入需保证总时间合理）

**Interfaces:**
- Consumes: Task 4 `PoseEstimatorNode`/`PoseEstimatorConfig`、Task 5 `TemporalOccupancyMapNode`/`TemporalMapConfig`、Task 6 `TemporalMapVisualizerNode`。
- Produces:
  - `config/pipeline_sscrs_temporal.json`：`source` (`bin_source`, `input_path="../data/test_1/pointcloud"`, `input_type="bin"`) → `infer` (`cloud_fanout`) → `occ_infer` (`occupancy_infer`, `model_path="../model/sscrs/dense_head.engine"`, `weights_path="../model/sscrs/sscrs_weights.bin"`) 与 `pose_estimator` (`pose_estimator`, `pose_source="auto"`, `pose_file=""`)；`occ_infer -> temporal_map`、`pose_estimator -> temporal_map`、`temporal_map -> map_vis`；`temporal_map` 为 `temporal_occupancy_map`（默认参数）；`map_vis` 为 `temporal_map_visualizer`（`output_dir="./out/temporal_map"`, `output_type="file"`, `scale=1`）；边包含 `source->infer`。
  - `tests/verify_sscrs_temporal.sh`：从 `build/` 运行配置、校验输出/日志指标并按 Global Constraints 打印 PASS/统计；将日志保留在 `/tmp/opencode/verify_sscrs_temporal.log`（或类似路径），失败时输出日志尾部。

- [ ] **Step 1: 写集成验收脚本（先失败）**

创建 `tests/verify_sscrs_temporal.sh`（`set -euo pipefail`，参照 `verify_sscrs_planning.sh` 风格）：
1. `cd build`；清理 `out/temporal_map`；`timeout 300 ./lidar_app --config ../config/pipeline_sscrs_temporal.json > /tmp/opencode/verify_sscrs_temporal.log 2>&1` 记录退出码。
2. 校验退出码 0；`out/temporal_map/temporal_map_*.png` 数量 == 108，且 `temporal_map_000000.png`、`temporal_map_000107.png` 存在。
3. 提取日志 `[TemporalOccupancyMapNode] frame_id=` 统计行：
   - 行数 == 108；
   - `degraded=1` 行数 <= 10（约 ≤10%）；
   - 用 awk 从第一行/最后一行提取 `ego_x=`/`ego_y=` 计算位移 `sqrt(dx^2+dy^2) >= 1.0`；
   - `retained_occupied=` 数值 > 0 的行数 >= 50；
   - 三张代表帧 PNG（`000000`/`000050`/`000107`）`md5sum` 互不相同；
   - 提取日志 `FPS:` 或 wall time 计算端到端 FPS >= 5（如果日志无 FPS 用起始/结束时间计算；脚本必须给出具体统计值）。
4. 任何断言失败打印统计和日志尾部并 exit 1；成功打印 `PASS: sscrs_temporal ...` 各项统计。

Run: `bash tests/verify_sscrs_temporal.sh`（此时配置/节点尚未接线，预期失败）。

- [ ] **Step 2: 在 PipelineManager 接参数并创建配置**

修改 `src/core/pipeline_manager.cpp`：
- include `nodes/mapping/pose_estimator_node.h`、`nodes/mapping/temporal_occupancy_map_node.h`、`nodes/output/temporal_map_visualizer_node.h`；
- 在节点配置分发处：
  - `type.find("pose_estimator") != npos`：cast `PoseEstimatorNode`，读取 `pose_source` 字符串映射 Auto/External/LidarOdometry（未知值警告并 Auto）、`pose_file`、`pose_format`、以及 `odom_*` 和 `pose_reset_*` 字段，`setPoseEstimatorConfig`，记录 INFO 配置；
  - `type.find("temporal_occupancy_map") != npos`：cast `TemporalOccupancyMapNode`，逐字段解析 `TemporalMapConfig` 全部参数（缺失用默认值），`setTemporalMapConfig`，记录 INFO；
  - `type.find("temporal_map_visualizer") != npos`：IOutputNode 参数已由通用 block 设置后，再 cast 设置 `scale = params.value("scale", 1)`（确保通用 output block 的 type 匹配逻辑同时生效；注意现有 `if (type.find("output")... || type.find("visualizer")...)` 已覆盖）。
- 新建 `config/pipeline_sscrs_temporal.json`，路径按 Interfaces；确认 `model/sscrs` 文件存在。

- [ ] **Step 3: 构建并跑集成脚本**

Run: `cmake --build build --target lidar_app -j"$(nproc)" && bash tests/verify_sscrs_temporal.sh`
Expected: 108 帧处理、108 PNG、统计断言全部 PASS；若 degraded/位移/retained/FPS 未达标，先按 Task 3 允许范围调整 ICP 参数或算法（必要时升级 point-to-plane/GICP 并保证 Task 3 单测通过），不得放宽设计验收阈值。记录实测 update_ms/FPS/降级数。

- [ ] **Step 4: 更新 README**

在 README 增加：
- 节点表新增 `pose_estimator`、`temporal_occupancy_map`、`temporal_map_visualizer` 及配置参数；
- “时序局部占用地图”小节：运行 `./lidar_app --config ../config/pipeline_sscrs_temporal.json`，输出路径 `build/out/temporal_map/temporal_map_*.png`；坐标系/滚动窗口/融合衰减说明；外部位姿文件 `kitti`/`csv` 格式与 `auto`/`external`/`lidar_odometry` 语义（含首帧规则和 reset_map）；已知限制（前向 SSC 范围、无 GT 轨迹、Phase 2 相机彩色投影待做）；
- 更新测试/验收说明（新增 CTest 项与 `verify_sscrs_temporal.sh`）。

- [ ] **Step 5: 全量回归**

Run:
- `cmake --build build -j"$(nproc)" && ctest --test-dir build --output-on-failure`（既有 12 项 + 新增 6 项，共 18/18 通过）
- `bash tests/verify_sscrs_files.sh`
- `bash tests/verify_sscrs_planning.sh`
- `bash tests/verify_visualizer_files.sh`
- `bash tests/verify_sscrs_acceptance.sh`
- `bash tests/verify_sscrs_temporal.sh`
记录结果；如 `verify_sscrs_acceptance.sh` 内置 ctest 覆盖新测试则确认通过；检查 `git status --short` 不包含生成输出/临时文件。

- [ ] **Step 6: Commit**

```bash
git add src/core/pipeline_manager.cpp config/pipeline_sscrs_temporal.json tests/verify_sscrs_temporal.sh README.md tests/verify_sscrs_acceptance.sh
git commit -m "feat: 接入时序占用地图管线与集成验收文档"
```

---

## Self-Review 备注

- Spec 覆盖：Task 1 数据包/配置；Task 2 地图融合/滚动/衰减/统计；Task 3 LO；Task 4 位姿节点与外部文件解析；Task 5 地图节点双输入缓冲/日志；Task 6 可视化；Task 7 配置/集成/文档/回归；Phase 2 相机投影明确留待下一分支（未列任务）。
- 接口一致性：`TemporalMapConfig` 默认值、`update(occupancy, pose, stats*)`、`LidarOdometry::estimate` 返回 `T_prev_curr`、`PoseEstimatorConfig` 字段、节点注册名和固定日志格式在后续任务中保持同名。
- Review Focus 五类失败模式分别由 Task 4/3/5/2/6 的测试覆盖。
