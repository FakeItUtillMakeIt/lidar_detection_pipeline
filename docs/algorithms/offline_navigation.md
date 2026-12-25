# 全局地图离线导航模拟

`navigation_sim` 从持久化全局地图计算分组目的地路线，再用车辆运动模型和纯追踪控制器闭环更新位姿。它用于验证全局路线和车辆模型，默认只使用静态地图，可选读取录制的感知结果，也不发送实车控制命令。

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

终点判定同时要求直线距离和剩余路线均不超过 `goal_tolerance` 且速度低于停止阈值。模拟只使用已知初始位姿，不估计定位误差，也不会根据新观测重新规划固定路线。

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

## 全局路线与局部规划

在原命令中加入 `--local-planning` 即可在 A* 之后执行滚动规划。也可以用 `--route` 替换 `--goal`，从上面的输出读取已有路线。CSV 没有坐标系字段，必须提供 `--map-frame` 并确保路线来自同一个地图坐标系。程序核对数据库坐标系、CSV 列名、有限数值、点索引和弧长，导入路线时不会重新运行 A*。

```bash
./build/navigation_sim \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --map-frame scene-0796/continuous --start 0,0,0 \
  --route output/navigation/offline-scene-0796/route.csv \
  --local-planning --output output/navigation/local-scene-0796 \
  --max-speed 6 --max-lateral-accel 1.2 --max-steer 0.5 --steering-rate 1 \
  --goal-tolerance 1 --lookahead-gain 0.8 --lookahead-max 8 \
  --speed-gain 1.2 --max-cross-track 2
```

`GlobalRouteTracker` 首次在全路线搜索最近投影，此后在上次进度后方 0.75 m 到前方 40 m 内匹配。前视距离随车速增加。轨迹新增航向误差（车头减路线航向）、目标前向距离和左向距离。

离线局部规划在车辆附近裁剪与数据库对齐的道路网格，每轮组合 7 个横向偏移和 4 个巡航速度，使用相同的车辆模型向前模拟至少 2 s。候选轨迹与时空规划器共用车身扫掠碰撞检查。规划根据前进距离和路线偏差选取轨迹，仅执行第一步，再以反馈位姿重新规划。道路被阻断时可能停车或返回无可行轨迹，不会自动重算全局路线。局部模式支持 0.05 至 0.5 s 步长、最高 30 m/s、车长不超过 15 m、车宽不超过 5 m、地图分辨率不小于 0.05 m。

`local_plans.csv` 记录每轮选中的轨迹。按 `step` 关联当前车辆状态，`time_ahead_s` 为未来相对时间，位姿使用地图坐标。`summary.json` 的 `local_plan_total_ms` 和 `local_plan_max_ms` 统计裁剪网格、生成和筛选候选的耗时，不含路线匹配、感知和渲染。

### 时空规划节点

在 `spacetime_planner.params` 中设置 `"global_route_csv": "output/navigation/offline-scene-0796/route.csv"` 可启用路线参考。位姿节点需配置 `pose_source: lidar_submap` 和同一历史地图对应的 `history_database`、`history_clouds`。只有确认重定位后才使用 `map_from_lidar`。定位降级、重置、失去匹配、方向相反或偏离超过半走廊宽度时，节点输出不可行的空轨迹。未配置路线时保持原行为。

在线节点保留原有短时横向偏移和速度候选，使用全局路线逐点评分，向下游提供车体坐标目标，并按剩余距离限制速度，预留 0.4 m 停车距离。实时占用与目标预测仍参与碰撞检查。急弯可能超过现有候选范围。离线车辆模拟使用静态地图和独立的运动学候选生成器，不能替代在线感知回放验证。

## 融合占用与动态目标回放

在 `spacetime_planner.params` 中设置以下字段，在运行 `lidar_app` 前创建输出目录。路径相对应用工作目录，已有录制文件将被覆盖。默认留空关闭录制。

```json
{
  "record_perception": "../output/navigation/perception/scene-0796/frames.jsonl",
  "record_frame": "scene-0796/continuous"
}
```

使用该场景的输入数据和位姿，确保 `EgoPosePacket.transform` 的世界坐标系与 SQLite 地图一致。`record_frame` 只声明坐标系，不进行坐标转换。录制发生在规划器收到时间戳和帧号匹配的代价地图与预测包之后。每行包含录制车平面位姿、二维代价网格、未确认运动的检测框和每个运动目标的带安全余量的预测序列。JSONL 写入会增加处理开销，适合离线评估。

在仓库根目录执行以下命令。加入 `--perception` 会自动启用局部规划，初速默认为零，可用 `--initial-speed` 指定。

```bash
./build/navigation_sim \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --map-frame scene-0796/continuous --start 0,0,0 \
  --route output/navigation/offline-scene-0796/route.csv \
  --perception output/navigation/perception/scene-0796/frames.jsonl \
  --output output/navigation/replay-0796 --max-speed 6 \
  --max-lateral-accel 1.2 --max-steer 0.5 --steering-rate 1 \
  --goal-tolerance 1 --lookahead-gain 0.8 --lookahead-max 8 \
  --speed-gain 1.2 --max-cross-track 3
```

- 首帧时间为零。每步使用不晚于仿真时间的最近观测，将仿真车身变换到录制车的传感器坐标系。轨迹的 `perception_frame` 记录关联帧号，-1 表示未关联。
- 候选横向偏移以 0.5 m 为间隔，上限为横向偏差限制和 3 m 的较小值。每个运动区间同时检查全局道路和所覆盖的所有预测时间片。局部规划会考虑代价网格的软代价，允许停车等待下一帧，障碍解除后继续跟踪路线。
- 最新观测超过 0.25 s、预测长度不足、当前车身已与障碍冲突或下一步制动无法通过检查时，模拟以退出码 3 结束，保留已执行轨迹。建议使用 15 步 × 0.2 s 的预测序列和 0.1 s 的车辆步长。
- `summary.json` 的 `rejections` 按首次失败原因统计非道路、感知范围外、融合占用、检测或预测目标。车身与致命占用格重叠会记录为碰撞，预测区间冲突只表示风险。局部规划计时不含读取、解析及构建每帧的时空网格。
- 回放中的交通参与者不会响应模拟车。录制车与仿真车速度差过大时，录制数据无法覆盖全程。按路线进度同步的 3DGS 画面不能用于判定时间同步的冲突。

### 制动、保持与恢复

在感知回放模式下，正常候选全部失败时，模拟器以车辆最大减速度尝试一个时间步，复核车身扫过的道路、融合代价与目标预测。每步重新检查，停车后保持，连续两轮找到完整可行轨迹才恢复跟踪。单步制动通过不能保证剩余停车距离可用。验证中止时车辆可能仍有速度，程序不会向实车发送指令。

程序保存最近 0.75 s 内至多 16 帧网格与位姿，仅在检查当前车身、制动或停车时使用历史覆盖。先检查当前观测及延伸至网格外的目标预测，再按世界坐标把车身投影到历史帧。历史帧须完整覆盖待检查区间，不能覆盖更新的障碍，也不能单独授权加速。

`trajectory.csv` 的 `action` 表示从该状态开始的动作，包括 `track`、`emergency_brake`、`hold` 和 `blocked`。末行没有动作时留空。`history_used` 标记使用历史覆盖的步骤。`conflict_object` 为关联的预测目标编号，-1 表示未关联。`conflict_s` 为被拒绝候选中最早冲突区间的起始时间，相对当前时刻，-1 表示无此信息。`summary.json` 的 `replay` 统计制动、保持、历史覆盖步数和恢复次数。

在仓库根目录生成冲突俯视图。左侧是录制车视野，右侧是仿真车周围 24 m。红色为当前致命占用格，紫色为检测及预测，橙色为模拟车。图中只画当前观测，历史网格未叠加。

```bash
python3 tools/visualization/render_navigation_conflict.py output/navigation/replay-0796 --step 22
```

受控测试覆盖慢车跟随、临时封路、绕行回归和横穿预测触发制动后停车恢复。两段实录均未完整到达。以下第二组参数使用近似录制初速，最高速度 13 m/s，最大横向加速度 2.5 m/s²。

| 场景 | 初速 | 结束时间 | 最后状态 |
|---|---:|---:|---|
| scene-0796 | 0 | 4.0 s | 31 号目标触发制动后恢复，随后与 48 号目标预测区间重叠 |
| scene-1077 | 0 | 7.8 s | 制动所需覆盖不足 |
| scene-0796 | 12.8 m/s | 19.8 s | 录制结束，剩余约 4 m |
| scene-1077 | 6.4 m/s | 6.9 s | 车尾与融合占用格重叠 |

## 世界坐标系离线场景

使用 `--world-replay` 替换 `--perception` 可以让仿真车辆按自己的速度和路径行驶，离开录制车当前帧的覆盖范围。该模式构建场景时读取整段录制，局部规划能查询后续时刻的目标和占用，适合离线比较控制器与路线。评估实时预测能力时应使用只读取截至当前时刻观测的 `--perception`。

- 以 SQLite 道路网格为基准，通过各帧录制车位姿查找对应的代价格。每个世界格在每帧最多投一次票，当帧目标框覆盖的格子不参与静态投票。至少 3 次命中且命中比例不低于 50% 的格子视为持续障碍。无静态样本的格子禁止通行。原始代价网格没有射线可见性标记，网格内的零代价不保证实际观测到空闲空间。
- 取每个跟踪目标的第一个样本在地图中的位置和朝向，连接相邻帧中的相同 ID。矩形方向按半圈取最短角，旋转按最多 0.1 rad 分段做车身扫掠。每个时间区间还保留原始网格内的短时障碍。目标轨迹可能包含跟踪器外推，不能视为人工标注真值。
- 时间戳须递增，超过 250 ms 的间断会报错。动态目标只在有记录的区间存在，不能恢复记录视野外未检测的交通参与者，目标不会响应模拟车。整段原始网格驻留内存，内存用量随录制时长增长。
- 默认仅运行到最后一个完整的车辆步长，未到达时返回退出码 3 和 `World replay ended`。可选的 `--world-tail-s` 指定冻结最后一帧目标及占用的最长秒数。延长段仅供停车仿真，汇总文件中的 `recording_duration_s`、`simulated_tail_s` 分别记录原始时长和实际使用的延长时间。

从仓库根目录运行以下对照实验。删除 `--world-tail-s 40` 即可仅评估录制时段。

```bash
for i in 0796 1077; do
  speed=12.8
  if [ "$i" = 1077 ]; then speed=6.4; fi
  db=output/continuous-80uodd3r/aligned/scene-$i/map.sqlite3
  out=output/navigation/tail-matched-$i
  ./build/navigation_sim --database "$db" --map-frame scene-$i/continuous \
    --route output/navigation/offline-scene-$i/route.csv \
    --world-replay output/navigation/perception/scene-$i/frames.jsonl \
    --world-tail-s 40 --output "$out" --initial-speed "$speed" --max-speed 13 \
    --max-lateral-accel 2.5 --max-steer 0.5 --steering-rate 1 --goal-tolerance 1 \
    --lookahead-gain 0.8 --lookahead-max 8 --speed-gain 1.2 --max-cross-track 3
  python3 tools/visualization/render_navigation.py --database "$db" \
    --route "$out/route.csv" --trajectory "$out/trajectory.csv" --output "$out/visualization"
done
```

| 场景 | 原始时段结束时剩余弧长 | 冻结时长 | 到达时间 | 最终误差 | 最大横向偏差 |
|---|---:|---:|---:|---:|---:|
| scene-0796 | 3.67 m | 1.75 s | 21.3 s | 0.002 m | 0.52 m |
| scene-1077 | 20.54 m | 4.40 s | 24.3 s | 0.017 m | 2.68 m |

两次到达均使用了冻结延长段。MP4 和 HTML 用紫色线框显示各观测时刻的目标，进入冻结段后显示 `FROZEN FINAL FRAME`。图中不绘制预测余量或完整扫掠区间。

## 验证

```bash
cmake --build build --target test_global_navigation -j4
./build/test_global_navigation
```

单元测试在临时 SQLite 地图上验证阻断道路绕行、无连通路线、坐标系拒绝、全车身道路约束，以及车辆模型从已知位姿跟踪新路线并在终点停车。

二维地图视频、预览和离线交互式页面见[全局导航离线可视化](../visualization/navigation_replay.md)。

把同一路线和闭环车辆投射到 3DGS 自由视角见[3DGS 全局导航叠加](../visualization/navigation_3d_overlay.md)。
