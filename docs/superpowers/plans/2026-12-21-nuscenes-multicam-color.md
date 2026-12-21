# nuScenes 6 相机占用着色 Implementation Plan（Phase 3）

**Spec:** `docs/superpowers/specs/2026-12-21-nuscenes-multicam-color-design.md`

## 任务

1. 多相机地图接口与地图表面着色
   - `TemporalOccupancyMap::updateWithCameras(...)`；统一颜色投影为地图可见体素 → 当前 LiDAR 系 → 每相机深度缓冲；多相机按顺序优先级覆盖；新增 `MultiCameraColorPriorityAndInvalidSkipped` 单测；保持单相机测试全部通过。
2. 多相机资源加载
   - `MultiCameraColorProjector` 解析 `cameras.json`（帧→相机投影/图像路径）、加载 6 相机 RGB；节点配置 `camera_manifest`；日志 `color_views`；单元测试合订入 `test_camera_color_projector`。
3. nuScenes mini 转换与管线配置
   - `tools/nuscenes/prepare_nuscenes_mini.py` 生成每场景运行时数据；新增 `config/pipeline_sscrs_nuscenes_color.json` 与 `tests/verify_sscrs_nuscenes_color.sh`。
4. 下载并验证 nuScenes mini
   - 官方 `v1.0-mini.tgz` 下载解压到 `/home/sevnce/dataset/nuscenes`；转换 `scene-0103`；运行管线生成 6 相机彩色 PNG/MP4，检查投影、帧数、相机视图、色彩覆盖；回归全部 CTest 与既有验收。
