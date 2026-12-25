# 在线导航运行链路

[在线导航配置](../../config/integrated/pipeline_online_navigation.json)把点云分发、相机占用、融合、历史定位、目标跟踪、运动预测、静态代价地图、时空规划、安全控制和控制遥测接入同一条 `lidar_app` 流水线。车辆控制路径与 3DGS 显示分支保持独立，显示负载不改变规划和控制结果。

```text
LiDAR / 相机帧
      │
      ▼
FlashOCC + 融合占用 ──→ 跟踪与预测 ──→ 静态代价地图 ─┐
      │                                                ├─→ 时空规划 ─→ 安全控制器 ─→ 控制指令包
      └─→ LiDAR 子图定位 + 历史回访 ───────────────────┘         │                    │
                                                               └─ 全局路线参考       └─→ 控制遥测
```

## 输入与准备

仓库配置默认回放 `scene-0103` 的 40 帧数据。先按[全局增量建图](../../README.md#全局增量建图)生成 `output/global_mapping/scene-0103-static.sqlite3`，再生成与历史地图同坐标系的全局路线：

```bash
./build/navigation_sim \
  --database output/global_mapping/scene-0103-static.sqlite3 \
  --map-frame nuscenes-mini/scene-0103/lidar-0 \
  --start 0,0,0 --goal 115.6856,-21.3931 \
  --output output/navigation/online-scene-0103 \
  --max-speed 6 --max-lateral-accel 1.2 --max-steer 0.5 --steering-rate 1 \
  --goal-tolerance 1 --lookahead-gain 0.8 --lookahead-max 8 \
  --speed-gain 1.2 --max-cross-track 2
```

从仓库根目录运行在线链路：

```bash
(cd build && ./lidar_app --async --queue 1 \
  --config ../config/integrated/pipeline_online_navigation.json)
```

`--queue 1` 用于文件回放，避免读取线程预先排队造成与实际传感器节奏不符的额外延迟。在线传感器以真实采集节奏输入时，队列长度会直接反映处理积压。

输出位于 `build/out/online_navigation/`：

| 文件 | 内容 |
|---|---|
| `control_commands.jsonl` | 每帧一条控制指令和分段延迟 |
| `control_commands.jsonl.summary.json` | 指令、制动、跟踪状态和延迟汇总 |

## 3DGS 可视化

纯控制配置不启动高斯建图和视频编码，避免显示负载影响车辆控制链路。需要查看画面时使用[在线导航可视化配置](../../config/integrated/pipeline_online_navigation_view.json)。它在同一条控制链上增加 `gaussian_map`、`temporal_occupancy_map` 和 `free_view_visualizer`：

```bash
(cd build && ./lidar_app --async --queue 1 \
  --config ../config/integrated/pipeline_online_navigation_view.json)
```

输出视频为 `build/out/online_navigation/online_navigation_3d.mp4`，分辨率为 960 × 540，视频帧率 30 FPS。渲染线程按相邻 10 Hz 地图插值，视频帧数约为地图帧数的三倍。

画面包含：

- 六路相机融合的三维高斯背景和左下角局部占用地图。
- 绿色道路、红色占用障碍和黄色未知区域的表面叠加。
- 紫色三维目标框、跟踪编号、速度和历史轨迹。
- 橙色未来轨迹、当前规划路径和路径长度。
- 左上角状态栏中的规划长度与轨迹首尾速度。
- 状态栏下方的实时控制条。跟踪时显示 `CTRL TRACKING`、当前与目标速度、油门 `T`、制动 `B`、转向 `S` 和总处理延迟。制动、保持和紧急停止分别显示 `BRAKING`、`HOLD` 和红色 `EMERGENCY`。

控制条从 `ControlCommandPacket` 取得数据，与轨迹、占用和跟踪框使用同一个帧号和时间戳。按 `P` 切换占用与轨迹图层时，控制条仍保留，便于只观察控制状态或只观察场景。

一次 `scene-0103` 实测处理 40 帧并输出 118 帧视频，地图更新 10.08 Hz，渲染 30.19 Hz，未漏渲染。`[ReplayLatency]` 平均总延迟约 505 ms，包含配置中的 225 ms 显示缓冲。`[EncodeLatency]` 单独报告视频写入耗时。显示延迟不参与规划和控制，车辆控制链仍以纯配置的 `ControlCommandPacket` 为准。

## 输入边界

- `bin_source` 支持读取 KITTI `.bin`，也支持 `raw_udp` 或 `velodyne` 实时 LiDAR 读取。原始 UDP 帧使用接收时刻补全时间戳，Velodyne 读取器为每次输出分配递增帧号。
- 当前配置的 `cloud_fanout` 从 `cameras.json` 获取 LiDAR 时间。FlashOCC 在 `input_type=cloud` 下按帧号读取相机清单图像，并用 `max_camera_skew_ms` 检查六路相机与 LiDAR 的时间差。真实相机采集驱动仍需把同步后的帧号、图像和标定接入该接口，仓库尚未包含实车相机采集桥。
- `pose_estimator` 直接接收 `cloud_fanout` 分发的点云，以 `pose_source=lidar_submap` 运行局部子图配准。`history_database` 和 `history_clouds` 用于历史回访确认，并生成 `map_from_lidar` 与道路参考。方向、连续性或配准失败时不会沿用无效历史定位。
- `spacetime_planner` 使用 `global_route_csv` 投影地图坐标位姿。规划结果仍是当前 LiDAR 坐标系中的局部轨迹，供控制器直接使用。

在线配置让静态层接管已确认移动目标框内的全部障碍和语义冲突，并在框外 0.8 米范围内清理同类别边缘。规划器不会在自车速度高于 `cruise_speed` 时强制选择制动，而是保留保持当前速度的候选。当前车道存在前车时，规划器按 `standstill_gap`、`desired_headway` 和 `comfort_decel` 生成跟驰曲线。前车较慢且侧向空间可用时，±3 米换道候选通过时空碰撞检查后才参与评分。静态停车段和 `static_stop_margin` 用于防止有限时域内持续蠕行。

文件回放中的自车仍按录制位姿前进，不执行规划器输出。若录制车辆接近路线终点时仍保持约 15 m/s，剩余距离小于制动距离后，规划器会分别报告终点停车约束拒绝并返回不可行轨迹，控制器随后全制动。该现象来自开环回放，闭环车辆应在进入该状态前已经减速。

## 在线感知闭环仿真

[闭环配置](../../config/integrated/pipeline_closed_loop_navigation.json)在在线推理链路上增加车辆运动学反馈，FlashOCC、PointPillars、占用融合、跟踪预测、时空规划、PID 控制和车辆状态在同一帧链路中形成闭环。

```text
closed_loop_source → cloud_fanout → PointPillars / FlashOCC / fusion
                           │                         │
                           ▼                         ▼
                   vehicle_simulator → frame_rebase → 跟踪、预测与规划
                           ▲                              │
                           └──────── PID 控制器 ←─────────┘
```

`closed_loop_source` 按 10 Hz 生成单调递增的仿真帧号和时间戳，并循环读取录制点云。原始录制帧号保留在点云包中，FlashOCC 按它查找六路相机图像，输出仍使用仿真帧号。`frame_rebase` 读取 `poses.csv` 中同源录制帧的 `T_world_lidar`，再使用车辆仿真节点给出的 `T_world_sim` 计算

```text
p_sim = inverse(T_world_sim) * T_world_lidar * p_recorded
```

三维占用采用目标网格反向采样，检测框同时旋转中心、朝向和速度。跟踪、预测和规划随后都收到仿真车当前 LiDAR 坐标系中的观测。`vehicle_simulator` 将 `throttle`、`brake` 和归一化转向转换为加速度及前轮转角，按轴距、最大转角和转向速率积分位姿，再把同帧 `EgoPosePacket` 发给控制器、跟踪器、预测器和坐标重投影节点。

运行默认闭环配置。

```bash
(cd build && ./lidar_app --async --queue 1 \
  --config ../config/integrated/pipeline_closed_loop_navigation.json)
```

自行设置全局地图坐标系中的起点和终点可以使用封装脚本。该脚本先在 SQLite 地图上生成 A* 路线，选择空间位置最近的录制帧作为相机和占用回放起点，生成闭环 JSON 并启动 `lidar_app`。

```bash
python3 tools/closed_loop/run_closed_loop.py \
  --start 57.307511,54.195006,0.819952 \
  --goal 125.533119,127.306335 \
  --output output/closed_loop/custom-scene-1077 \
  --render
```

也可使用 `--database`、`--source-cloud`、`--camera-manifest`、`--reference-poses` 和 `--max-frames` 替换输入及运行长度。`--prepare-only` 只生成路线和配置。`--render` 会把车辆状态转换为通用 `trajectory.csv`，并调用二维导航可视化工具生成 `visualization/navigation.mp4` 和 `visualization/navigation.html`。

输出位于配置指定的目录。

| 文件 | 内容 |
|---|---|
| `pipeline.json` | 绑定本次起点、路线和参考帧的完整闭环配置 |
| `vehicle_states.jsonl` | 每步车辆位姿、速度、轮胎转角、执行量、路线进度和到达状态 |
| `vehicle_states.jsonl.summary.json` | 到达帧、最终误差、最大横向偏差和紧急制动步数 |
| `control_commands.jsonl` | PID 输出和规划延迟 |
| `trajectory.csv`、`summary.json` | 由封装脚本生成的通用导航回放文件 |

默认 `scene-1077` 闭环运行处理 340 帧，FlashOCC 和 PointPillars 各执行 340 次，车辆在第 309 至 311 帧到达终点并保持停车。最高速度约 12.5 m/s，最大横向偏差约 2.3 m，最终终点误差约 1.4 至 1.7 m。自定义 100.02 m 的 `scene-1077` 区段在 240 步运行中于第 168 至 169 帧到达，最大横向偏差约 0.6 至 0.8 m，最终误差约 1.7 至 2.2 m。上述终点误差均在配置的 2.5 m 到达容差内。

自动验收脚本检查车辆状态、控制指令、FlashOCC、PointPillars 和两个坐标重投影分支的帧数完全一致。

```bash
python3 tests/acceptance/verify_closed_loop_navigation.py
```

该模式仍以录制相机和点云作为模型输入。`frame_rebase` 会把在线推理得到的三维占用和目标预测放到正确的全局位置，但不会为新视角生成不存在的相机像素。循环超过录制时长后，动态目标按录制序列重复。车辆驶出录制覆盖范围或远离全部录制观测时，占用和目标会稀疏或缺失。要在任意无录制区域进行完整视觉闭环，需要先从全局地图或 3DGS 渲染新的六路相机和激光点云，再接入相同反馈链路。

## 安全控制

`pid_controller` 不再只消费规划轨迹。启用 `require_pose=true` 后，它同时接收同一帧的 `PlanningPacket` 和 `EgoPosePacket`，允许规划结果和位姿以任意先后顺序到达。控制器按帧号和时间戳严格配对，使用前后位姿估计自车速度，并按 `preview_seconds` 选择轨迹点。

出现以下情况时，控制器立即输出制动指令，不把无效规划交给执行器：

| 条件 | 控制包状态 |
|---|---|
| 位姿无效、降级、地图重置或变换非有限 | `EmergencyStop: Localization degraded` 等 |
| 计划等待的匹配位姿超时或帧号错位 | `EmergencyStop: Missing matching pose`，无后续输入时由看门狗输出 `Command watchdog timeout` |
| 从点云分发到控制器收齐计划的延迟超过 `max_plan_latency_ms` | `EmergencyStop: Planning deadline exceeded` |
| 规划不可行、轨迹为空、速度超限或时间非单调 | `EmergencyStop: No feasible trajectory` 或 `Invalid planned trajectory` |
| 同一路输入帧号或时间倒退 | `EmergencyStop: Non-monotonic ...` |
| 超过 `watchdog_timeout_ms` 没有新控制包 | 控制看门狗按 `watchdog_interval_ms` 重复发送 `Command watchdog timeout` |

紧急停止包同时包含以下语义：`command.is_valid=false`、`emergency=true`、`throttle=0`、`brake=1`、`steering=0`。实车执行桥必须在 `valid=false` 或 `emergency=true` 时执行全制动。

定位降级不会直接终止进程。`pose_estimator` 在子图配准失败时发布 `degraded=true` 的有限位姿，`occupancy_instance_tracker` 清空跟踪状态，`motion_predictor` 输出空预测，`static_occupancy` 保留融合占用，`spacetime_planner` 输出不可行轨迹，最终由控制器接管为安全停车。正常位姿恢复后重新建立连续跟踪。

主要控制参数：

| 参数 | 示例 | 作用 |
|---|---:|---|
| `require_pose` | `true` | 要求计划与同帧位姿严格配对 |
| `preview_seconds` | `0.4` | 轨迹前视时间 |
| `max_speed_mps` | `20.0` | 拒绝超过上限的规划速度 |
| `max_plan_latency_ms` | `350.0` | 从点云分发到收齐计划的处理时限，`0` 关闭 |
| `watchdog_timeout_ms` | `500.0` | 无新控制包时触发看门狗，`0` 关闭 |
| `watchdog_interval_ms` | `100.0` | 看门狗重复制动的周期 |

## 控制遥测与延迟

`ControlCommandPacket` 继承 `BasePacket`，包含控制器计算的 `ControlCommand`、`emergency`、当前与目标速度、轨迹点数以及三段延迟。`control_output` 将每条包写成一行 JSON：

| 字段 | 含义 |
|---|---|
| `frame`、`timestamp_ns` | 控制帧号和原始传感器时间戳 |
| `valid`、`emergency`、`status` | 指令可用性、紧急状态和原因 |
| `throttle`、`brake`、`steering` | 归一化执行量，转向左正右负 |
| `current_speed_mps`、`target_speed_mps` | 位姿估计速度与前视目标速度 |
| `plan_latency_ms` | 点云分发到控制器收齐匹配规划的时间 |
| `control_compute_ms` | 轨迹配对和控制量计算时间 |
| `total_latency_ms` | 点云分发到控制包生成的总处理时间 |

点云分发时刻、FlashOCC、融合、实例、预测、代价地图、规划和控制器逐级传递同一个 `dispatch_time`。`[Control]` 和 `[ControlSafety]` 日志同时打印 `plan_ms` 与 `total_ms`。`timestamp_ns` 保留传感器时间，实车测试可将其与执行器回执对齐，计算包含采集、通信和执行延迟的端到端指标。

3DGS 显示分支仍由 `free_view_visualizer` 独立调度。开启 `view3d_render_hz>0` 时，`[ReplayLatency]` 继续报告 `upstream_ms`、`map_ms`、`queue_ms`、`render_ms` 和 `total_ms`，其中 `render_ms` 包含视频写入调用。新增的 `[EncodeLatency]` 单独报告该次写入耗时。渲染与编码日志来自显示线程，不计入车辆控制链路。

## 实测与验证

单元测试 [test_control_runtime.cpp](../../tests/unit/control/test_control_runtime.cpp) 覆盖：

- 规划与位姿两种到达顺序、速度估计和跟踪控制量。
- 定位降级、缺失匹配位姿、不可行规划、规划超时和非法轨迹的制动输出。
- 无新计划时看门狗重复发送紧急制动。
- 降级位姿使预测器输出空预测、跟踪器清除目标 ID。
- 控制遥测 JSONL 和汇总文件。

在 `scene-0103` 的 40 帧在线回放中，`--queue 1` 下每帧均生成一条控制记录。共有 9 条有效跟踪指令和 31 条安全制动指令，后者主要来自子图定位降级或历史定位尚未确认。这验证了在线链路的故障隔离能力，不表示场景已经完成自动驾驶验证。

另用相同配置替换为 `scene-0796` 的 196 帧录制和已有路线，得到 122 条有效跟踪指令、64 条无可行轨迹、9 条规划超时和 1 条路线匹配失败。该结果说明链路能持续运行并区分规划失败和延迟超限。实车部署前仍需接入真实相机采集驱动、车辆执行器接口和车型参数，并在目标硬件上测量传感器到执行器的端到端延迟。

自动复核：

```bash
python3 tests/acceptance/verify_online_navigation.py
```
