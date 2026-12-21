# 相机着色时序占用地图设计（Phase 2）

- 日期：2026-12-21
- 分支：`feat/occupancy-camera-color`（基于 `feat/occupancy-temporal-map`）
- 状态：已实现并合并至 `main`（PR #3，2026-12-21）
- 目标：把 `data/test_1` 前视彩色相机图像的颜色按 KITTI 标定投影到跨帧局部占用地图，输出彩色 PNG 序列与 MP4。
- 非目标：多相机/实时相机驱动、相机与 LiDAR 硬件时间同步、RGB 反向修改语义类别/costmap/规划器。

## 方案

1. **相机标定与图像接入（C++/OpenCV）**
   - `CameraColorProjector` 解析 `calib_velo_to_cam.txt`（R/T）与 `calib_cam_to_cam.txt`（`R_rect_00`、`P_rect_02`），预合成 3×4 投影矩阵 `P = P_rect_02 * R_rect_00 * [R|T]_velo_cam`（LiDAR→图像像素，齐次 `u*s, v*s, s`）。
   - 按 `frame_id` 读取 `image_dir/%010llu.png`（可配置位数），转为连续 RGB 缓冲；只支持前视相机（Camera 02）与帧对齐离线数据。
   - 标定/图像缺失或损坏时记录日志并跳过着色，语义占用仍正常更新。

2. **占据地图颜色融合**
   - `TemporalMapConfig.enable_color=true` 时地图为每体素维护 `rgb[3]` 与 `color_valid`；默认关闭，不影响既有行为。
   - `TemporalOccupancyMap::update(..., const CameraColorObservation* camera=nullptr)`：对当前帧非空占用体素投影；按像素维护深度缓冲（仅保留最近深度体素）；遮挡体素不写颜色。
   - 投影落在图像外/深度无效/被遮挡的体素不更新色彩；地图中未被当前帧看到的体素保留已有颜色；体素被空闲清除/衰减清空时同步清除颜色。颜色只用于可视化，不改变语义类别或置信度。
   - 快照输出 `rgb`/`color_valid`（`hasColor()==true`）；未被相机着色的可见体素回退使用 SemanticKITTI 语义色。

3. **节点、配置与视频输出**
   - `TemporalMapConfig` 新增相机参数：`camera_image_dir`、`calib_velo_to_cam`、`calib_cam_to_cam`、`camera_index`、`camera_image_digits`、`camera_min_depth`；`PipelineManager` 解析这些参数。
   - `temporal_occupancy_map` 节点在 `enable_color` 且标定成功时按帧加载图像并传入地图核心；日志增加相机/着色统计（着色成功/失败）。
   - `temporal_map_visualizer` 新增可选视频参数 `video_path`、`video_fps`（默认 10）：逐帧用 OpenCV `VideoWriter` 写 H.264 MP4（`avc1`，失败回退 `mp4v`）；保留 PNG 输出/Ego 标记行为。
   - 新配置 `config/pipeline_sscrs_temporal_color.json`：完整时序管线 + `enable_color=true`、`data/test_1` 相机图像/标定路径、输出 `build/out/temporal_map_color/temporal_map_*.png` 与 `build/out/temporal_map_color.mp4`。

## 验证

- 相机投影单测：临时 KITTI 标定与合成图像，校验矩阵合成/点投影/图像加载/缺失图像安全失败。
- 地图着色单测：双体素同像素深度遮挡（近者得色、远者无色）、RGB 采样、快照 `hasColor()`、颜色跨帧保留、空闲清除时颜色清零、关闭颜色时无 RGB。
- 可视化单测：带 RGB 快照优先用相机颜色、无效颜色回退语义色；MP4 写入可被 OpenCV 打开且帧数/尺寸正确。
- 集成验收：`tests/verify_sscrs_temporal_color.sh` 运行新配置，断言 108 帧彩色 PNG 与 MP4 存在/非空、无崩溃、日志统计正常；现有 18 项 CTest、时序验收与 SSC-RS 验收保持通过。
- 已知限制：仅前视 FOV 内可见表面着色；遮挡/视野外保留语义色；单相机图像为离线帧对齐。
