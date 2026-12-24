# 3DGS 全局导航叠加

[自由视角节点](../../src/nodes/visualization/free_view/visualizer.cpp)可以把离线全局导航结果投射到现有 3DGS 画面。叠加层不增加持久化地图点，也不改变占用、规划、碰撞检查或车辆控制。

## 配置

在 `free_view_visualizer` 的 `params` 中加入两个必填文件和一个可选汇总文件：

```json
{
  "view3d_navigation_overlay": true,
  "view3d_navigation_route": "../output/navigation/offline-scene-0103/route.csv",
  "view3d_navigation_trajectory": "../output/navigation/offline-scene-0103/trajectory.csv",
  "view3d_navigation_summary": "../output/navigation/offline-scene-0103/summary.json"
}
```

实际路径相对于 `lidar_app` 工作目录解析。路线和轨迹必须同时配置；省略 `view3d_navigation_summary` 时，节点会读取路线同目录下的 `summary.json`，不存在时使用默认 4.5 × 1.9 m 车辆尺寸。`view3d_navigation_overlay=false` 可关闭整个叠加层。

全局配置 [pipeline_global_mapping.json](../../config/mapping/pipeline_global_mapping.json) 已预留这些空参数。填写路径并保持 `view3d_local_map=true`，即可在同步后的 3DGS 帧上显示叠加内容。

## 空间同步

录制视频中的车辆按原位姿和原速度运动，离线闭环模拟车辆按另一组 10 Hz 状态运动，两者时长不同。因此叠加层使用**空间进度同步**：

1. 将当前记录自车的世界坐标投影到全局路线，得到弧长 `route_s`。
2. 在闭环轨迹中查找相同 `route_s` 的仿真状态。
3. 用该状态的位置、航向和速度更新三维仿真车辆。

这样可以在同一个全局道路位置比较真实世界画面和车辆模型，而不会把 42.8 s 的闭环动画错误地按 19.5 s 录制视频实时播放。该同步只用于显示，不参与规划。

## 三维元素

- 尚未行驶的全局路线显示为贴地青色带。
- 已通过的路线显示为低亮灰色带。
- 闭环轨迹按自身世界坐标显示为橙色细带。
- 起终点使用竖立的绿色和橙色标记。
- 仿真车辆使用青色三维线框，并标注当前速度和横向偏差。
- 左上角状态条显示全局路线长度、当前路线进度、仿真速度和横向偏差。

路线高程取 `route.csv` 的静态道路高度，并依据当前记录车辆所在路面校正统一垂直偏移，同时保留全局路线本身的坡度变化。路线带通过场景深度检查；仿真车辆线框用于显示模型状态，始终覆盖在真实车辆上方，避免与已渲染车体完全重合时不可见。

## 限制

- 全局路线来自二维静态道路图和净空值，这里只把它投影到三维场景，不构成三维可通行体积。
- 3DGS 稠密补点和视觉表面只用于背景，不能作为导航几何或碰撞依据。
- 仿真车辆与记录自车采用同一空间进度，不是同一时间轴下的车辆状态。
- `view3d_navigation_summary` 提供车辆尺寸；缺少该文件时使用默认示例尺寸。

## 验证

单元测试 `FreeView.LoadsAndProjectsGlobalNavigationOverlay` 检查 CSV 加载、路线投影、轨迹插值和三维投影绘制。真实场景验证在 `scene-0796` 和 `scene-1077` 上分别处理 196 和 200 帧，输出 960 × 540、30 FPS 的 3DGS 叠加视频。
