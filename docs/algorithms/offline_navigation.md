# 全局地图离线导航模拟

`navigation_sim` 从持久化全局地图计算分组目的地路线，再用车辆运动模型和纯追踪控制器闭环更新位姿。它用于验证全局路线和车辆模型，不读取相机、激光或动态检测结果，也不发送实车控制命令。

## 地图解释

程序只读打开 SQLite 数据库，核对版本和 `map_frame`，读取所有分块中的静态类别 9 道路。二维路由格把任意高度存在道路的 `(x,y)` 格视为候选道路；没有持久化道路的格子统一视为未知或不可通行。程序不会把相机补出的视觉高斯、稀疏激光点之间的空洞或实时预测对象当作可通行道路。

规划使用数据库中保存的 0.4 m 分辨率。每个道路格先计算到最近非道路格的距离，车辆中心必须满足

```text
clearance >= vehicle_width / 2 + safety_margin
```

8 邻域 A* 不允许对角穿角，并在代价中轻微偏好地图中心线。网格路线通过可通行直线复核后简化，再按不小于 0.5 m 的间距重采样。起点和目的地必须能在 `snap_radius` 内吸附到满足宽度和安全余量的道路格，否则返回明确的无解状态。

当前路由是静态二维投影。同一 `(x,y)` 的多层道路或立交会合并，路线也不会处理临时施工、动态目标、交通规则、车道方向或实时定位变化。输出路线不能直接作为实车安全依据。

## 闭环车辆

车辆状态为 `(x, y, yaw, speed)`，转向执行器带最大转角和转向速率限制。每一步由以下过程组成：

1. 将当前位姿投影到路线，计算剩余弧长和横向偏差。
2. 在路线前方取随速度变化的前视点，由纯追踪公式计算目标前轮转角。
3. 根据曲率横向加速度、终点制动距离和速度误差计算目标速度。
4. 把速度误差转换为油门或制动量，更新速度和转向。
5. 使用自行车运动学更新 `(x, y, yaw)`，再把新位姿反馈给路线投影和下一步控制。
6. 检查完整车辆矩形是否全部位于已持久化道路内，并检查最大横向偏差。

终点判定同时要求剩余路线不超过 `goal_tolerance` 且速度低于停止阈值。模拟只使用已知初始位姿，不估计定位误差，也不会根据新观测重新规划固定路线。

## 运行

在配置了 `WITH_PLANNER` 并找到 SQLite3 的 Release 构建中编译：

```bash
cmake --build build --target navigation_sim -j4
```

以下是 `scene-0796` 的实际运行示例。坐标均使用数据库保存的 `map_frame`：

```bash
./build/navigation_sim \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --map-frame scene-0796/continuous \
  --start 0,0,0 \
  --goal 236.03,-8.80 \
  --output output/navigation/offline-scene-0796 \
  --vehicle-width 1.9 --vehicle-length 4.5 --wheelbase 2.7 \
  --safety-margin 0.25 --snap-radius 2.5 \
  --max-speed 6 --max-accel 1.5 --max-decel 2.5 \
  --max-lateral-accel 1.2 --max-steer 0.5 --steering-rate 1 \
  --dt 0.1 --goal-tolerance 1 --max-steps 3000 \
  --lookahead-min 2 --lookahead-gain 0.8 --lookahead-max 8 \
  --speed-gain 1.2 --max-cross-track 2
```

该示例规划出 236.55 m 路线，闭环车辆在 42.8 s 到达，最大横向偏差为 0.21 m，未离开道路。`scene-1077` 的 251.98 m 示例路线在 45.4 s 到达，最大横向偏差为 0.43 m。耗时来自本机模型回放，不包含模型推理、编码或实车执行延迟。

输出目录包含：

| 文件 | 内容 |
|---|---|
| `route.csv` | 全局路线索引、XYZ、道路净空、航向和累计弧长 |
| `trajectory.csv` | 每步位姿、速度、转角、油门、制动、路线进度和横向偏差 |
| `summary.json` | 地图坐标系、路线状态、车辆配置和闭环到达指标 |

退出码为 0 表示到达；2 表示地图有效但没有路线；3 表示路线可行但闭环模拟失败；1 表示参数、数据库或地图格式错误。

## 验证

```bash
cmake --build build --target test_global_navigation -j4
./build/test_global_navigation
```

单元测试在临时 SQLite 地图上验证阻断道路绕行、无连通路线、坐标系拒绝、全车身道路约束，以及车辆模型从已知位姿跟踪新路线并在终点停车。

二维地图视频、预览和离线交互式页面见[全局导航离线可视化](../visualization/navigation_replay.md)。

把同一路线和闭环车辆投射到 3DGS 自由视角见[3DGS 全局导航叠加](../visualization/navigation_3d_overlay.md)。
