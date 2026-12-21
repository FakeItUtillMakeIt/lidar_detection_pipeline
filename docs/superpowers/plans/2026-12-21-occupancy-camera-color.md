# 相机着色时序占用地图 Implementation Plan（Phase 2）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将前视相机 RGB 投影到跨帧局部占用地图，输出彩色 PNG 和 H.264 MP4。

**Architecture:** 纯 C++/OpenCV `CameraColorProjector` 负责 KITTI 标定、图像加载与 3×4 投影矩阵；`TemporalOccupancyMap` 维护每体素 RGB/color_valid，并在现有 2M 体素融合循环中用图像像素深度缓冲选择性着色；`TemporalMapVisualizerNode` 增加可选 VideoWriter MP4；配置使用 `config/pipeline_sscrs_temporal_color.json`。

**Tech Stack:** C++17, OpenCV (core/imgproc/highgui/videoio), Eigen, existing SSC-RS/TensorRT pipeline, GTest.

**Spec:** `docs/superpowers/specs/2026-12-21-occupancy-camera-color-design.md`

## Global Constraints

- 运行时不得依赖 Python；相机图像与标定均由 C++/OpenCV 读取。
- `enable_color=false` 时既有 `TemporalOccupancyMap` 输出、测试、配置行为完全不变；原有 18 项 CTest 与验收脚本必须通过。
- `TemporalOccupancySnapshot::rgb` 为 RGB 顺序（非 BGR），`color_valid` 长度与 `classes` 相同；只有 `enable_color=true` 时输出，`hasColor()` 语义保持。
- 投影公式：`P = P_rect_02 * R_rect_00 * [R|T]_velo_cam`，输入 LiDAR 点经 `P` 得 `[u*s,v*s,s]`，要求 `s > camera_min_depth` 且像素在图像内。
- 前视单相机 FOV 外/遮挡体素使用语义色；颜色不影响语义类别、costmap、规划器。
- 视频输出使用 OpenCV `VideoWriter`，四码 `avc1`（失败回退 `mp4v`），默认 10 FPS。

## Review Focus

- 标定文件缺失/格式错误/图像缺失：不得崩溃，语义地图仍更新，日志明确。
- 同像素多体素遮挡：仅最近可见体素着色，远体素 `color_valid=0`。
- 体素被空闲清除/衰减清空或地图回中平移/reset：颜色同步清除/迁移，不残留。
- 未启用颜色或快照无 RGB：可视化回退语义色；MP4 未配置视频路径时行为不变。
- 真实数据帧对齐：frame_id 108 帧全部读取到对应 `0000000000.png`…`0000000107.png`。

---

### Task 1: 相机标定/投影/图像加载 `CameraColorProjector`

**Files:**
- Create: `src/nodes/mapping/camera_color_projector.h`
- Create: `src/nodes/mapping/camera_color_projector.cpp`
- Test: `tests/sscrs/test_camera_color_projector.cpp`
- Modify: `CMakeLists.txt`（`MAPPING_NODE_SOURCES` 加入源文件；OpenCV 条件测试目标 `test_camera_color_projector`）
- Modify: `include/lidar_core/core/temporal_map_types.hpp`（新增 `CameraColorObservation`、`CameraProjectorConfig`）

**Interfaces:**
- `struct core::CameraColorObservation { const uint8_t* rgb=nullptr; int width=0; int height=0; std::array<float,12> projection{}; float min_depth=0.5f; };`
- `struct core::CameraProjectorConfig { std::string image_dir; std::string calib_velo_to_cam; std::string calib_cam_to_cam; int camera_index=2; int image_digits=10; float min_depth=0.5f; };`
- `class nodes::CameraColorProjector { explicit CameraColorProjector(const core::CameraProjectorConfig& = {}); bool loadCalibration(); bool loadFrame(uint64_t frame_id, core::CameraColorObservation& out); bool calibrated() const; };`
- 投影矩阵存储 3×4 行主序。

- [ ] 写失败测试 `test_camera_color_projector.cpp`：合成标定（R=I,T=0；R_rect=I；P_rect 已知 fx,fy,cx,cy）验证点投影；加载临时 PNG 验证 RGB 像素/尺寸/帧文件名 `%010llu.png`；验证缺失文件/坏标定返回 false 不崩溃。
- [ ] 构建确认失败（头文件/类型不存在）。
- [ ] 实现 `CameraColorProjector` 与 `CameraColorObservation`；解析 `R:`/`T:`/`R_rect_00:`/`P_rect_XX:`，合成 `P`；OpenCV 读图 BGR→RGB 存内部缓冲。
- [ ] 运行该测试通过并提交。

### Task 2: `TemporalOccupancyMap` 相机着色融合

**Files:**
- Modify: `include/lidar_core/core/temporal_map_types.hpp`（`TemporalMapConfig` 相机字段；`TemporalMapStats` 增加 `color_updated`）
- Modify: `src/nodes/mapping/temporal_occupancy_map.h`
- Modify: `src/nodes/mapping/temporal_occupancy_map.cpp`
- Test: `tests/sscrs/test_temporal_occupancy_map.cpp`

**Interfaces:**
- `TemporalMapConfig` 追加：`std::string camera_image_dir; std::string calib_velo_to_cam; std::string calib_cam_to_cam; int camera_index=2; int camera_image_digits=10; float camera_min_depth=0.5f;`
- `update(occupancy, pose, stats=nullptr, const core::CameraColorObservation* camera=nullptr)`
- `enable_color=true` 时内部维护 `color_rgb_`（numel*3）与 `color_valid_`（numel）；快照输出同尺寸 `rgb`/`color_valid`，其余逻辑不变。

- [ ] 在 `test_temporal_occupancy_map.cpp` 增测试：合成投影矩阵 `P=[[1,0,0,0],[0,1,0,0],[0,0,1,0]]`，图像 8×8；两个占用体素映射同像素 (4,0) 深度 1.1 与 1.3，图像像素 RGB(200,10,20)；断言近者 `color_valid=1`/RGB 匹配，远者 `color_valid=0`；另一可见体素独立着色；关闭颜色时 `snapshot->hasColor()==false`；颜色在未观测帧保留，体素被空闲清除后 `color_valid=0`；回中平移后颜色随体素迁移；reset 清空颜色。
- [ ] 运行测试确认新测试失败。
- [ ] 实现颜色存储/采样/深度缓冲/清除/平移/快照输出；校验 `camera` 无效时安全回退；更新 `TemporalMapStats.color_updated`。
- [ ] 运行全部地图测试通过并提交。

### Task 3: 节点接入、视频输出与配置

**Files:**
- Modify: `src/nodes/mapping/temporal_occupancy_map_node.h/.cpp`
- Modify: `src/nodes/output/temporal_map_visualizer_node.h/.cpp`
- Modify: `src/core/pipeline_manager.cpp`
- Create: `config/pipeline_sscrs_temporal_color.json`
- Test: `tests/sscrs/test_temporal_map_nodes.cpp`, `tests/sscrs/test_temporal_map_visualizer.cpp`

- [ ] 增加节点测试：`TemporalOccupancyMapNode` 设置 `enable_color=true` + 合成标定/图像目录，push 占用+位姿后输出 snapshot `hasColor()==true` 且有效体素有颜色；缺图/坏标定仍输出语义快照。
- [ ] 增加可视化测试：设置视频路径临时 `.mp4`，push 2 帧，stop 后可被 `cv::VideoCapture` 打开且帧数/尺寸正确；验证节点配置 `setVideoPath/setVideoFps` 默认值；不配置 video_path 时行为不变。
- [ ] 运行测试确认失败。
- [ ] 实现：节点构造/调用 `CameraColorProjector`、按帧传 `CameraColorObservation`、日志输出彩色统计；visualizer 懒创建 `cv::VideoWriter`（`avc1` 失败回退 `mp4v`）、stop/close 释放；`PipelineManager` 解析相机参数与 `video_path`/`video_fps`。
- [ ] 新建 `config/pipeline_sscrs_temporal_color.json`（`input_path="../data/test_1/pointcloud"`、`enable_color=true`、图像/标定路径指向 `../data/test_1/...`、PNG 输出 `./out/temporal_map_color`、MP4 `./out/temporal_map_color.mp4`）。
- [ ] 构建并运行新测试通过，提交。

### Task 4: 彩色集成验收、MP4 生成、README 与回归

**Files:**
- Create: `tests/verify_sscrs_temporal_color.sh`
- Modify: `tests/verify_sscrs_acceptance.sh`
- Modify: `README.md`

- [ ] 写验收脚本先运行确认失败：运行 color 配置 108 帧，校验退出码、108 张 `build/out/temporal_map_color/temporal_map_*.png`、`build/out/temporal_map_color.mp4` 存在且非空、日志含 108 条地图统计且无相机错误崩溃；打印统计。
- [ ] 构建 `lidar_app` 运行验收通过；用 ffprobe 检查 MP4 108 帧/尺寸/时长；检查彩色 PNG 像素含相机 RGB（非纯语义调色板）并生成可直接查看的 `build/out/temporal_map_color.mp4`。
- [ ] 更新 README：节点参数新增 `video_path`/`video_fps`、相机参数、颜色融合限制、运行命令与验收说明；acceptance 脚本纳入彩色验收。
- [ ] 运行全量：`ctest --test-dir build --output-on-failure`（预计 20 项）、`verify_sscrs_temporal.sh`、`verify_sscrs_temporal_color.sh`、`verify_sscrs_files.sh`、`verify_sscrs_planning.sh`、`verify_visualizer_files.sh`、`verify_sscrs_acceptance.sh`。
- [ ] 提交并推送/汇报 MP4 路径。
