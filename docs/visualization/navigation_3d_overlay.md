# 3DGS 全局导航叠加

[自由视角节点](../../src/nodes/visualization/free_view/visualizer.cpp)可以把离线全局导航结果投射到现有 3DGS 画面。叠加层不增加持久化地图点，也不改变占用、规划、碰撞检查或车辆控制。

## 配置

在 `free_view_visualizer` 的 `params` 中加入路线和轨迹文件，可选填局部规划和汇总文件：

```json
{
  "view3d_navigation_overlay": true,
  "view3d_navigation_route": "../output/navigation/local-scene-0796/route.csv",
  "view3d_navigation_trajectory": "../output/navigation/local-scene-0796/trajectory.csv",
  "view3d_navigation_local_plans": "../output/navigation/local-scene-0796/local_plans.csv",
  "view3d_navigation_summary": "../output/navigation/local-scene-0796/summary.json",
  "view3d_navigation_simulation": false
}
```

实际路径相对于 `lidar_app` 工作目录解析。路线和轨迹必须同时配置；省略 `view3d_navigation_summary` 时，节点会读取路线同目录下的 `summary.json`，不存在时使用默认 4.5 × 1.9 m 车辆尺寸。`view3d_navigation_overlay=false` 可关闭整个叠加层。

全局配置 [pipeline_global_mapping.json](../../config/mapping/pipeline_global_mapping.json) 已预留这些空参数。填写路径并保持 `view3d_local_map=true`，即可在同步后的 3DGS 帧上显示叠加内容。

用 [navigation_sim --local-planning](../algorithms/offline_navigation.md#全局路线与局部规划) 生成同一次运行的四个文件。示例路径对应 scene-0796，录制数据和路线必须在同一地图坐标系下。只显示全局路线和闭环轨迹时，将 `view3d_navigation_local_plans` 留空。

## 空间进度同步

这是 `view3d_navigation_simulation=false` 时的默认模式。录制视频中的车辆按原位姿和原速度运动，离线闭环模拟车辆按另一组 10 Hz 状态运动，两者时长可能不同。叠加层使用**空间进度同步**：

1. 将当前记录自车的世界坐标投影到全局路线，得到弧长 `route_s`。
2. 在闭环轨迹中查找相同 `route_s` 的仿真状态。
3. 用该状态的位置、航向和速度更新三维仿真车辆。
4. 选择进度不超过当前位置的最后一轮局部规划，按 `step` 读取该轮预测点。用该轮仿真车辆位姿把前视目标从车体坐标转换到地图坐标，沿全局路线取高度。到达最后一个无规划的状态后隐藏局部轨迹。

加载时检查规划轮次、预测时间顺序，以及每轮首个预测点与下一步执行位置的距离（容差 1 cm）。

这样可以在同一个全局道路位置比较真实世界画面和车辆模型，而不会把 42.8 s 的闭环动画错误地按 19.5 s 录制视频实时播放。该同步只用于显示，不参与规划。

## 仿真时间回放

将 `view3d_navigation_simulation` 设为 `true` 后，3DGS 画面与仿真车辆改用同一条视频时间轴。该模式适用于离线录制，并要求：

- `view3d_navigation_overlay=true`，已配置路线和轨迹。
- `trajectory.csv` 包含从 0 开始严格递增的 `time_s` 列。
- `summary.json` 包含非负的 `recording_duration_s`。
- `view3d_renderer=gaussian`、`view3d_mode=follow`、`view3d_interactive=false` 且 `view3d_render_hz=0`。
- 可选的 `local_plans.csv` 使用与轨迹一致的 `step` 和递增的预测时间。

```json
{
  "view3d_renderer": "gaussian",
  "view3d_mode": "follow",
  "view3d_interactive": false,
  "view3d_render_hz": 0,
  "view3d_navigation_overlay": true,
  "view3d_navigation_simulation": true
}
```

第一帧收到的地图时间戳作为本地时间零点。输出按 `video_fps` 采样，每一帧取相同仿真时刻的车辆位置、航向和速度，并使用不晚于该时刻的最新地图作为背景。相机跟随仿真车辆移动，10 Hz 地图在相邻更新之间保持，30 FPS 画面由独立渲染补齐。

录制时间结束后，背景保持最后一帧地图并显示 `FROZEN BACKGROUND`，仿真车辆继续运动到轨迹末尾。节点停止前会补齐剩余帧，输出时长取仿真轨迹时长与录制时长的较大值。时间模式不再额外绘制录制自车的实心模型，也不显示以录制自车为中心的二维局部地图 inset。若地图背景自身已经重建了录制车身，该车身仍会保留在背景中。

## 三维元素

- 尚未行驶的全局路线显示为贴地青色带。
- 已通过的路线显示为低亮灰色带。
- 闭环轨迹按自身世界坐标显示为橙色细带。
- 绿色细带显示当前轮次的局部预测轨迹，黄色 TARGET 标记当前全局路线前视目标。两者可能有横向偏差。
- 起终点使用竖立的绿色和橙色标记。
- 仿真车辆使用青色三维线框，并标注当前速度和横向偏差。
- 左上角状态条显示全局路线长度、当前路线进度、仿真速度和横向偏差。

路线高程取 `route.csv` 的静态道路高度，并依据当前记录车辆所在路面校正统一垂直偏移，同时保留全局路线本身的坡度变化。路线带通过场景深度检查；仿真车辆线框用于显示模型状态，始终覆盖在真实车辆上方，避免与已渲染车体完全重合时不可见。

## 限制

- 默认空间进度模式下，画面中的实心车辆对应录制位姿，青色线框对应仿真位姿，两者可能分开。
- 时间回放要求地图时间戳、录制时长和轨迹 `time_s` 来自同一次录制。背景只使用已经收到的地图帧，不重建仿真车离开局部地图范围后的新几何。
- 录制结束后的冻结背景中包含的车辆和目标也保持静止，只有青色仿真车辆、路线和规划叠加继续更新。
- 地图背景若包含已重建的录制自车，它会随背景一起运动或冻结。仿真车辆由独立线框叠加表示。
- 离线局部规划只使用静态道路，画面中的其他车辆不参与该轨迹的避障。

- 全局路线来自二维静态道路图和净空值，这里只把它投影到三维场景，不构成三维可通行体积。
- 3DGS 稠密补点和视觉表面只用于背景，不能作为导航几何或碰撞依据。
- 默认空间进度模式让仿真车辆与记录自车采用同一空间进度，两者并非同一时间轴下的车辆状态。
- `view3d_navigation_summary` 提供车辆尺寸；缺少该文件时使用默认示例尺寸。

## 验证

单元测试 `FreeView.LoadsAndProjectsGlobalNavigationOverlay` 检查 CSV 加载、路线投影、空间与时间轨迹插值、局部规划选择、时间顺序校验和三维投影绘制。真实场景时间回放验证在 `scene-0796` 和 `scene-1077` 上分别输出 640 和 730 帧，对应 21.3 s 和 24.3 s 仿真时长。两段 30 FPS 视频均为 960 × 540，录制分别在 19.55 s 和 19.90 s 后冻结背景。
