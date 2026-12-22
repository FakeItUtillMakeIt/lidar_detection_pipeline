# nuScenes 激光 + 6 相机占用着色设计（Phase 3）

- 日期：2026-12-21
- 分支：`feat/occupancy-multicam-color`（基于 `main`）
- 目标：在时序占用地图上接入 nuScenes mini 的真实 LiDAR + 6 相机，完成多相机彩色投影并输出 PNG/MP4 验证。

## 方案

1. **离线数据准备（Python 开发工具，不进入运行时）**
   - `tools/nuscenes/prepare_nuscenes_mini.py` 读取官方 `v1.0-mini` 元数据（scene/sample/sample_data/calibrated_sensor/ego_pose），按场景生成：
     - `pointcloud/%06d.bin`：LiDAR_TOP 原始点云（N×5）旋转到 ego 朝向（x 前、y 左、z 上，保留 LiDAR 原点），保存 N×4 float32（x,y,z,intensity），供 SSC-RS 输入；
     - `images/<CAM>/%06d.<ext>`：6 相机图像软链接；
     - `poses.csv`：`T_world_lidar`（首帧 LiDAR 坐标系为 world，frame_id + 12 个 row-major 3×4 值），供 `pose_estimator` 外部位姿模式；
     - `cameras.json`：每帧 6 相机 3×4 投影矩阵 `P = K * [R|t]_{cam<-proc}`，已按各自相机时间戳 ego_pose 完成运动补偿，运行时直接投影当前 LiDAR 坐标系点。
   - 坐标约定：转换后点云为 ego 朝向 + LiDAR 原点；运行时地图把世界体素中心经 `T_world_lidar^{-1}` 变到当前 LiDAR 系，再用 `cameras.json` 的 `P` 投影到对应相机像素。

2. **多相机时序地图着色**
   - `TemporalOccupancyMap` 新增 `updateWithCameras(occupancy, pose, stats, vector<CameraColorObservation>)`；单相机 `update(...)` 内部委托同一实现。
   - 颜色投影目标从“当前帧输入非空占用体素”推广为“地图当前可见占用体素”（`visible_classes_ != 0`），使转向/行驶后被保留的历史地图表面也能被侧向/后向相机着色。
   - 每个相机独立像素深度缓冲：同一像素仅最近可见地图体素获胜；多相机重叠时按 `cameras.json` 中顺序，靠前相机优先（逆序处理覆盖）。
   - 无效/缺失相机安全跳过；颜色跨帧保留，空闲清除/衰减/reset 时同步清除，回中/平移同步迁移。
   - `TemporalMapStats.color_updated` 记录本帧成功着色次数。

3. **多相机加载与配置**
   - 新增 `MultiCameraColorProjector`：读取 `cameras.json` + 逐帧加载相机图像（OpenCV BGR→RGB），输出 `CameraColorObservation` 列表；缺失相机记录警告并跳过，不阻塞地图。
   - `TemporalMapConfig` 新增 `camera_manifest`；节点优先使用 manifest 多相机模式，未配置时保持原有 KITTI 单相机模式；日志新增 `color_views`。
   - 新配置 `config/pipeline_sscrs_nuscenes_color.json`：外部位姿 CSV、`scene-0103` 点云/6 相机、时序地图 + 彩色 MP4 输出（`out/nuscenes_multicam.mp4`，4 FPS 回放 2 Hz 关键帧）。
   - 新验收脚本 `tests/verify_sscrs_nuscenes_color.sh`：校验帧数、PNG 数、MP4 帧数、每帧 `color_views>=6`、`color_updated>0`、无相机加载错误。

## 已知限制

- nuScenes LiDAR 为 32 线，SSC-RS 在 SemanticKITTI 64 线上训练，存在域差异；输出仅用于可视化验证与效果观察。
- 仍使用 SSC-RS 前向 `[0,51.2] × [-25.6,25.6] × [-2,4.4]` 占用栅格；6 相机着色利用历史地图表面，无法补齐 SSC-RS 从未观测到的侧后方几何。
- nuScenes mini 关键帧 2 Hz，MP4 按 4 FPS 输出（约 2× 回放速度）。
