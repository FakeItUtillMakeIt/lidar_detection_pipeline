# 自由视角三维回放

`free_view_visualizer` 可以接收时序占用快照或彩色高斯地图。新配置独立运行，原有 BEV、代价地图和规划节点保持原样。示例使用 nuScenes mini 的 scene-0103，运行目录为仓库下的 `build/`。换场景时须同步替换点云、位姿、相机清单、深度补点和标注路径。

## 快速开始

按 [README](../../README.md#自由视角与规划叠加) 选择构建预设，再按 [nuScenes 场景准备](../../README.md#nuscenes-场景准备) 生成 `pointcloud/`、`poses.csv` 和 `cameras.json`。下面的原始点云示例无需 FlashOCC、单目深度权重或跟踪器。使用 `offline-view` 预设时，将下面的 `cd build` 改为 `cd build-offline-view`。

```bash
cd build
./lidar_app --config ../config/visualization/pipeline_gaussian_view.json --interactive
```

在有图形桌面的终端运行。交互窗口在独立线程读取最新快照。同步和异步模式在输入结束后均保留窗口，按 Esc 或关闭窗口退出。按空格固定当前快照，后台数据流继续更新，恢复时回到最新帧。默认保留最近 12 帧，已从历史队列移除的旧帧无法再回看。

| 操作 | 效果 |
|---|---|
| 左键拖动、右键拖动、滚轮 | 旋转、水平平移、缩放 |
| W / S、A / D、Q / E | 前后、左右、降低或升高观察中心 |
| F、T、O、R | 跟车、俯视、切换环绕、恢复初始配置 |
| 空格、[、] | 暂停或恢复显示、上一帧、下一帧 |
| P | 在规划示例中切换全部图层、仅路径、关闭叠加 |
| Esc | 关闭交互窗口 |

`--interactive` 只开启窗口，关闭该节点的 PNG 和视频输出。无显示器时去掉这个参数即可按配置离线录制。也可在 JSON 中设置 `view3d_interactive=true` 并保留文件路径，普通录制按配置轨迹逐帧执行。实时模式会录制窗口中的相机视角，录制内容不含操作提示。

## 示例管线

在 `build/` 内执行以下命令。输出在 `out/free_view/`。

| 配置 | 输入和处理 | 输出 |
|---|---|---|
| `pipeline_free_view.json` | 在线 FlashOCC 占用、六相机着色、时序地图、光线投射 | `orbit.mp4` |
| `pipeline_gaussian_view.json` | 原始 LiDAR、六相机纹理、历史路面、跟车视角 | `lidar.mp4` |
| `pipeline_gaussian_replay.json` | 六相机纹理、可选深度补点、nuScenes 标注轨迹、2 倍超采样 | `tracks.mp4` 和 `frame20.ply` |
| `pipeline_gaussian_realtime.json` | 深度缓存或 LiDAR 插值、10 Hz 建图、30 Hz 独立渲染 | `realtime.mp4` |
| `pipeline_gaussian_online.json` | 六路在线 TensorRT 深度估计、10 Hz 建图、30 Hz 独立渲染 | `online.mp4` |
| `pipeline_vision_gaussian_planning.json` | 六相机驱动，FlashOCC 占用代价地图、A*、占用表面辅助深度与高斯建图 | `../vision/planning.mp4` |
| `pipeline_gaussian_planning.json` | 在线深度、在线 FlashOCC 占用、共享目标轨迹、逐帧 A* 规划与三维叠加 | `planning.mp4` |

```bash
./lidar_app --config ../config/visualization/pipeline_gaussian_view.json
# 先按 README 准备 FlashOCC 双引擎和 ../data/replay/flashocc/scene-0103
./lidar_app --config ../config/visualization/pipeline_free_view.json
```

在时序占用管线中将 `view3d_renderer` 改为 `gaussian`，即可提取六邻域表面体素并渲染。体素大小仍为 0.4 m。原始点云的稀疏地图使用 0.05 m 网格。两种高斯模式都用各向同性核，先确定每个像素最近的深度，再按高斯权重混合同一表面附近的样本。没有逐场景训练或生成式图像修复，遮挡背面、远处和无观测区域可能出现空洞与散点。

## 在线深度估计

先准备 scene-0103 的点云、六相机图片与投影清单、外部位姿。示例使用标注轨迹，可将 `tracks_file` 置空以跳过轨迹。输入仍来自文件回放，深度图和补点在每次运行时从当前图像和点云生成，直接送入建图节点。无需预先生成深度 PNG 和补点 BIN。

在仓库根目录运行 `git lfs pull`，然后用 `sha256sum -c assets/models.sha256` 校验文件。两档 Depth Anything V2 Small 的 ONNX 和 TensorRT 引擎均位于 `model/depth_anything_v2/`。若引擎与目标 GPU 或 TensorRT 环境不兼容，可用 `python3 tools/nuscenes/build_depth_engine.py --from-onnx` 重建。详见[模型准备、版本与重建](../../assets/README.md)。运行时无需 Python。

```bash
cmake --build build --target lidar_app -j4
python3 tools/nuscenes/free_view_tracks.py ~/dataset/nuscenes \
    --scene scene-0103 --out data/replay/free_view/tracks.json
python3 tools/validation/check_configs.py --models-only config/visualization/pipeline_gaussian_online.json
cd build
./lidar_app --config ../config/visualization/pipeline_gaussian_online.json --async
# 桌面交互，关闭视频输出
./lidar_app --config ../config/visualization/pipeline_gaussian_online.json --async --interactive
```

两档均为静态 Batch 6 的 FP16 引擎，输入 `images` 为 FP32 NCHW，输出 `depth` 为 FP32 NHW 相对视差。只构建一档可加 `--sizes 518` 或 `--sizes 294`。用 `gaussian_map.depth_engine` 切换，路径相对进程工作目录。

| 用途 | 每路网络输入 | `depth_engine` |
|---|---|---|
| 独立深度示例默认 | 924 × 518 | `../model/depth_anything_v2/depth_v2_small_518.plan` |
| 规划示例默认 | 518 × 294 | `../model/depth_anything_v2/depth_v2_small_294.plan` |

- 六路同尺寸 RGB 图像并行解码后，CUDA 在独立流上执行双三次缩放、归一化和推理。C++ 按每路 LiDAR 投影稳健拟合相机逆深度，进行局部残差校正。相机 Z 网格按原图宽高各四分之一生成，补点按 10 像素步长采样，仅保留雷达支持且深度连续的区域。
- 在线模式与 `depth_dir`、`surface_dir` 互斥。引擎缺失、接口不匹配或清单相机数量不符会导致启动失败。单帧相机不足六路或尺寸不一致时，对可用图像采用 LiDAR 插值。单路拟合失败时该路跳过补点并使用 LiDAR 插值。没有可用图像时跳过该帧。
- 输入线程完成深度估计后将该帧交给建图任务，双缓冲允许下一帧解码和推理与当前建图重叠。最多一帧处于建图阶段，地图按帧号顺序发布。渲染线程独立插值。在线配置的 `view3d_delay_ms` 为 250，给相邻快照的推理和建图留出时间。这个显示缓冲独立于推理耗时。`--async` 额外开启点云文件预读。
- 日志中 `[DepthTRT]` 的 `fitted` 是成功拟合的相机数，`inference_ms` 包含 GPU 预处理、推理和传输，`depth_ms` 还包括雷达校准和补点。`[GaussianMap]` 的 `build_ms` 从开始加载相机图像计到地图生成，含在线深度和等待上帧的时间。`integration_ms` 仅计建图任务。两者都不含显示缓冲和视频编码。

## 纯视觉规划与高斯显示

按 [README](../../README.md#纯视觉占用与规划) 准备纯视觉场景。相机帧携带图像路径、标定和时间戳，直接进入 FlashOCC。两个纯视觉配置都仅使用同帧占用代价地图触发 A*，不读取目标标注。高斯显示配置从当前帧的语义占用提取紫色跟踪框。

`geometry_source=occupancy` 时，建图节点提取朝向车体的可见占用表面，按参考点高度细化近处路面，用中距离表面点拟合单目深度。若拟合得到负斜率，会尝试只估计尺度，日志中的 `scale_only` 记录使用此方法的相机数。支持点不足时，显示分支使用预测表面插值。占用网格分辨率为 0.4 米，车体边缘、遮挡区和运动目标可能出现拉伸或残影。

独立渲染仍按 10 Hz 建图、30 Hz 显示调度。跨帧融合使用数据集外部位姿。传感器数据来自文件，运行时不读取激光点云。

## 激光与视觉融合规划

[融合配置与复现步骤](../../README.md#激光与视觉融合占用)提供基础融合和加入 SSC-RS 的两种模式。两者都以融合网格驱动代价地图和画面叠加。点云另一路直接送入高斯建图，用于几何重建和单目深度校准。外部位姿按帧号读取，缺失时停止回放。画面保留最近 3 帧几何。在线跟踪框只用于显示，未参与历史点云清理，运动目标可能出现残影。

启用 `depth_in_map_worker` 后，建图线程负责图像解码、深度估计和建图，允许下一帧占用推理与当前建图重叠。最多只有一帧正在建图，渲染线程继续独立插值。10 Hz 和 30 Hz 为回放调度目标，开启 SSC-RS 后 GPU 负载增加，应结合结束日志中的实测频率和漏帧数判断。

## 在线目标框与轨迹

纯视觉和两套融合高斯配置通过 `occupancy_instance_extractor` 提取具有物体语义的占用体素。每个鸟瞰网格列至少需要两个同类体素。按类别、四邻接和高度重叠聚类，用最小面积矩形和高度范围拟合三维框，过滤自车、过小、过大和过稀的候选。朝向表示几何主轴，无法判断车头方向。框的分数表示轮廓填充率。FlashOCC 中的其他物体和大型车辆共用映射类别，可能造成误检。

`occupancy_instance_tracker` 以同帧外部位姿补偿自车运动，分别跟踪车辆、行人和两轮目标，按采集时间用最近最多 4 次连续观测估算平面速度。首次观测只显示类别和 ID。速度单位为 m/s，轨迹线最多展示最近 8 帧、5 米的历史位置。位移至少 0.45 米且速度至少 0.5 m/s 才绘制轨迹线，以减少静止目标的抖动。目标丢失、帧号不连续或位姿重置会中断历史。小框和相互遮挡的标签可能被隐藏。

跟踪结果直接进入 `map_vis`，按帧号和时间戳与高斯画面匹配。画面不读取标注，跟踪框不参与地图积分或规划。日志中的 `[Instances]` 记录候选数和提取耗时，`[InstanceTracks]` 记录带 ID 的目标数、可估速目标数和跟踪耗时，`[Perception]` 记录同帧叠加数据。数量包含视角之外的目标。三套配置的验收命令分别为 `bash tests/acceptance/verify_free_view_realtime.sh --vision`、`--fusion raw` 和 `--fusion sscrs`。

## 动态规划显示

[动态规划示例](../../README.md#动态规划与预测回放)单独启用卡尔曼滤波、短时目标恢复和在线预测。高斯地图按跟踪 ID 维护框内点的局部历史。显示节点按帧号和采集时间匹配预测包，收到新帧时丢弃过期预测。黄色线连接历史位置，橙色虚线表示未来中心轨迹，半透明橙色框表示每隔 1 秒的预测范围。左上角速度为规划轨迹的首尾速度，单位为 m/s。按 `P` 可只看蓝色路径。

## 在线控制状态叠加

[在线导航可视化配置](../../config/integrated/pipeline_online_navigation_view.json)把 `ControlCommandPacket` 同时送入自由视角节点。画面在路径状态栏下方显示一行控制状态，内容来自与当前地图同帧号、同时间戳的控制包。

- `CTRL TRACKING` 显示当前速度、目标速度、油门 `T`、制动 `B` 和转向 `S`。
- `CTRL BRAKING` 和 `CTRL HOLD` 分别表示规划目标减速和停车保持。
- `CTRL EMERGENCY` 使用红色标记，显示制动量和具体原因，例如 `Localization degraded`、`No feasible trajectory` 或 `Command watchdog timeout`。
- 最后一项显示从点云分发到生成控制包的总处理延迟，单位毫秒。

控制条与控制、占用、预测和跟踪数据按帧号配对，不读取上一帧状态。按 `P` 关闭占用和路径图层时，控制条仍保留，只隐藏场景中的感知叠加。

## 占用与规划路径叠加

[规划配置](../../config/integrated/pipeline_gaussian_planning.json)使用 scene-0103。先按上节准备 294 档深度引擎，再按 [README](../../README.md#flashocc-原生占用与三维可视化) 准备 `data/replay/flashocc/` 下的场景与 `tracks.json`，以及 `model/flashocc/` 下的双引擎。六路图像、点云、位姿和目标标注从文件回放。占用预测、六路深度估计、代价地图和 A* 规划在运行时计算。`[FlashOCC]` 日志中的 `inference_ms` 包含传输、图像预处理、两个引擎、鸟瞰投影和类别映射，`total_ms` 还包括六路图像读取与解码。该示例未连接控制器。

规划示例默认使用 518 × 294 的单目深度输入，给同时运行的 FlashOCC 留出 GPU 时间。需要更多显示细节时可以把 `gaussian_map.depth_engine` 切回 924 × 518，并重新运行实时验收。此设置只影响高斯建图。

```bash
cd build
./lidar_app --config ../config/integrated/pipeline_gaussian_planning.json --async --interactive
# 录制 out/free_view/planning.mp4
./lidar_app --config ../config/integrated/pipeline_gaussian_planning.json --async
```

| 图层 | 含义 |
|---|---|
| 蓝色箭头带、端点圆标 | 当前帧规划器输出的相对路径，投影到拟合路面。左上角显示轨迹长度。示例目标设在车前 24 米，可调整 `planner.goal_x` 和 `goal_y`。 |
| `NO PATH` / `NO PLAN` | 规划器报告无解 / 当前帧没有有效的规划包。两种情况都清除旧路径。 |
| 绿色、红色 | 绿色为道路和停车区域的语义预测，红色为障碍物投影。颜色用于展示原始语义，未叠加规划器的膨胀代价。 |
| 黄色斜纹 | 可见地面附近没有有效地表语义的列。原始数据将空体素与未标注体素合并，这里只能表示缺少地面语义支持。 |
| 紫色框、编号、点线 | 在世界坐标中跟踪目标。最近最多 8 帧内水平位移达到 0.45 米时显示，轨迹线最长 5 米。缺帧、重置或目标丢失时清空对应历史。 |

管线对同一份点云按帧号分发。原生 FlashOCC 网格的尺寸、原点和分辨率由 `OccupancyPacket` 传到代价地图。示例用 0.4 米网格、0.8 米膨胀半径和 2 米影响范围。`track_replay` 将同一帧的目标框送给 A* 和高斯建图，`track_length_x=true` 表示输入框的长度沿局部 X 轴。FlashOCC 和高斯建图使用相同的六路关键帧。单目深度补点和渲染结果仅在显示分支使用。

`view3d_perception=true` 时，显示节点接收 `OccupancyPacket` 和 `PlanningPacket`，在对应的高斯地图到达时按帧号取出结果。配置中的分发顺序保证先送代价地图，再送目标框触发规划，最后生成高斯地图。未匹配的输入最多缓存 8 帧。切换视角和插值时，图层与当前显示的地图使用同一份原始位姿，只有相机和自车随显示时钟插值。按 P 切换图层不改变规划结果。

## 10 Hz 建图与 30 Hz 渲染

在仓库根目录编译，按下文“补点与动态目标回放”准备 `tracks.json`。深度缓存可选，缺失时使用 LiDAR 插值。要完全跳过标注和深度缓存，将地图参数 `tracks_file`、`depth_dir` 和 `surface_dir` 设为空字符串。

```bash
cmake --build build --target lidar_app test_free_view -j4
cd build
./lidar_app --config ../config/visualization/pipeline_gaussian_realtime.json --interactive
# 无窗口录制，输出 out/free_view/realtime.mp4
./lidar_app --config ../config/visualization/pipeline_gaussian_realtime.json
```

| 节点参数 | 实时示例 | 行为 |
|---|---:|---|
| `gaussian_map` 的 `map_hz` | 10 | 按单调时钟每 100 毫秒处理一组完整输入。0 表示随输入处理。 |
| `free_view_visualizer` 的 `view3d_render_hz` | 30 | 在独立线程调度绘制和录制，覆盖 `video_fps`。0 保持原来每张地图一帧的导出方式。 |
| `view3d_delay_ms` | 200 | 显示时间落后于建图采样时间，给下一张地图留出计算时间。减小延迟可能导致视角短暂静止。 |
| `view3d_history` | 6 | 只保留最近的不可变场景快照。渲染线程落后时跳过过期时刻。 |
| `view3d_supersample` | 1 | 实时示例以 960 × 540 直接绘制。高清离线回放仍使用 2。 |

渲染线程从相邻快照插值自车位置和航向，航向按最短角度变化。使用距离当前显示时间最近的三维几何和纹理重新投影，动态目标仍按地图频率更新。位姿来源切换、地图重置、帧号不连续或间隔超过 1 秒时停止跨帧插值。没有后继帧时保持最后一个位姿，仍可操作相机。文件输入结束后录制会等待最后一帧完成。

CUDA 渲染线程使用独立的非阻塞流。连续采样同一张不可变地图时，高斯点、相机网格和路面纹理只上传一次。切换快照时重新上传，即使回放重置后帧号相同也会更新。每次绘制都按当前视角重新投影，在显存中完成纹理遮挡判断，再将颜色、深度和来源掩码传给 CPU 补洞、叠加轨迹。直接绘制可变场景时跳过缓存。

示例按 10 Hz 重放输入文件，沿用外部位姿和标注框。它改变了原始数据的播放速度。40 组输入覆盖 39 个间隔，满速录制包含 40 个原始位姿和 78 个插值位姿，共 118 帧。在线深度配置的测速包含深度模型推理。两种配置都未运行在线检测和跟踪。画面不是传感器实时观测的替代品。

验收时查看退出日志 `[FreeView] maps=...` 中实测的 `map_hz`、`render_hz`、插值帧数 `interpolated` 和错过的渲染时刻 `missed`。视频标称帧率只表示播放速度。交互模式下暂停或等待操作会影响平均值，请用无窗口录制测吞吐。

## RealityView 实景跟车

在仓库根目录运行以下命令。示例沿用全局建图的 scene-0103 数据，使用独立的输出目录。重复运行时如需从空地图开始，请为 global_map_path 指定新的文件名。

```bash
cmake --build build -j4 --target lidar_app test_free_view
mkdir -p build/out/reality
(cd build && ./test_free_view && ./lidar_app --config ../config/visualization/pipeline_reality_view.json)
```

- `gaussian_map.reality_view` 默认为 false。启用后，分相机进行深度测试，只融合与最近表面深度一致的颜色。画面中心获得更高权重。CPU 和 CUDA 都检查虚拟画面中的三角形跨度与源深度跳变，避免把地平线上相邻但深度差大的路面采样全部剔除。没有深度的上半幅像素不再被固定放置到 65 米。
- 同时开启 `reuse_background` 后，保存最多三帧、每帧至多 65,000 个静态彩色深度样本。超过 450 ms 的记录会过期，跳帧、来源变化、时间倒退、定位退化或重置时清空旧记录。输入间隔超过 450 ms 时不会进行该短时补色。使用 10 Hz 的连续输入验证这个功能。按深度遮挡和当前跟踪框拒绝错误投影，历史颜色只进入空洞插值，不改写实测深度或规划数据。`[RealityView] history_pixels` 是命中的不同空洞像素数，不代表最终修复准确率。
- `view3d_show_inset=false` 隐藏左下角小地图。保留 `view3d_local_map=true` 以配对全局建图结果和当前帧。启用 `view3d_path_only` 可单独显示路径。关闭它和 `view3d_perception` 会隐藏诊断图层。
- 建议用相同机位、相同分辨率和新建数据库切换 `reality_view` 做对照。检查细杆、树冠、路沿和转弯处的错位。记录 `[FreeView]` 的 missed 和 `[ReplayLatency]` 的 total_ms，后者仅为内部回放分发到首次写出的延迟，不是实车端到端延迟。

### RealityView V2.0 回放与训练

默认示例依赖已有的 CUDA、TensorRT 引擎、外部位姿、相机标定和六路同步图像。车模由仓库自带脚本生成，需安装 Assimp 开发库并重新配置 CMake。找不到 Assimp 时仍可使用未指定车模的旧配置。若构建目录在 CUDA 头文件进入 CPATH 的环境中创建，重建时也应保留对应的 CPATH。当前机器使用以下命令。

~~~bash
export CPATH=/usr/local/cuda-12.6/include:$CPATH
cmake -S . -B build
cmake --build build -j4 --target lidar_app test_free_view
(cd build && ./test_free_view)
scene=output/continuous-80uodd3r/aligned/scene-0796
python3 tools/visualization/replay_reality.py "$scene"
python3 tools/visualization/replay_reality.py "$scene" --native
~~~

脚本每次创建新临时目录，打印目录位置，保存 run.json、run.log、view.mp4 和 map.sqlite3。可通过 --out 指定一个尚不存在的输出目录。省略场景参数时读取 scene-0103。--native 让全画面按 1280×720 渲染。--matched 对每个输入帧只写一帧，使用 10 FPS 编码，适合比较同一帧。用 --version 10、15、20 分别运行，保持 --native --matched 和场景相同。--matched 模式不能用于估算实时吞吐。

| --version | 变化 |
| --- | --- |
| 10 | 分相机深度合成、道路纹理和短时补色。 |
| 11 | 在 3×3 邻域用颜色一致且深度相容的雷达点约束逆深度，限制错误贴地。 |
| 12 | 区分地面、连续表面、深度突变与远景，按类型限制三角形跨越，边缘使用单侧切向估计。跟踪目标独立遮挡。划分依赖几何，没有单独训练树木、建筑或天空分割。 |
| 13 | 按相机位姿重投影历史颜色，检查深度、颜色、前后帧跟踪框及连续性。插值只改变相机和自车。 |
| 14 | 加载自制 GLB 车模，使用顶点光照、近似环境反射、发光灯带和接触阴影。车轮滚动和转向由位姿估计。没有接入转向、制动和车灯总线信号。 |
| 15 | 文件源按 replay_hz 调度。input_paced 关闭建图节点的重复等待。view3d_freshness 把推理计入显示缓冲并淘汰过时快照。环境 800×450，放大后叠加 1280×720 自车和界面。 |
| 20 | 在临时 RGB-D 高斯层内运行 12→16→3 模型，预测透明度、尺度和沿观测射线的深度修正。颜色、法向和方向系数仍来自几何与历史观测。 |

reality_version 控制建图侧版本，脚本同时设置显示侧开关。手工编辑配置时请一并设置 view3d_taa、view3d_vehicle_asset、view3d_environment_height 和相应的调度参数。view3d_environment_height 为 0 时使用输出分辨率，非零时不能同时启用超采样。对实时传感器不要启用文件源的 replay_hz。录制回放使用 10 Hz 的固定步长，与数据原始采样率可能不同。

#### 重新训练高斯预测模型

~~~bash
train=output/continuous-80uodd3r/aligned/scene-1077
work=$(mktemp -d)
python3 tools/visualization/replay_reality.py "$train" --capture --out "$work/capture"
# 以下步骤使用装有 PyTorch、OpenCV 和 NumPy 的环境
OPENBLAS_NUM_THREADS=1 python3 tools/visualization/train_gaussian_head.py \
    "$train" "$work/capture/samples.bin" "$work/gaussian_head.json"
~~~

训练导出只在指定 gaussian_training_file 时启用。每行是 20 个 float32，依次为帧号、相机号、世界坐标 XYZ、RGB 和 12 个模型输入。生成器假设帧号从 0 连续递增、相机顺序固定，点云为小端 float32 XYZI，图像和位姿遵循项目的对齐数据格式。训练使用下一时刻同一相机的中心、四个邻域颜色和下一帧 LiDAR 深度构造监督信号，按时间划分前 80% 训练和末 20% 验证，去掉跨界帧对。固定参数基线使用相同目标。验证损失度量局部投影一致性，不能当作整幅图的质量评分。模型推理仅使用当前和历史信息，回放的时间插值仍需要显示缓冲。

将新模型路径填入 gaussian_network 后才能切换权重。V2.0 检查模型格式、形状、数值与预算，不满足条件就报错。日志 GaussianHead 的 predicted 是预算裁剪前的候选数量。推理结果只参与显示。当前实现属于轻量的混合渲染实验，没有训练端到端场景重建网络。可运行 python3 tools/visualization/make_crossover.py 重新生成仓库内的车模。

## 纹理与跟车画面

高斯示例默认使用后方跟车视角。鼠标拖动可以检查侧面，按 O 开启环绕。要录制环绕视频，将 `view3d_mode` 设为 `orbit`，建议同时设置 `view3d_target=[0,0,-0.8]`、`view3d_elevation=28`、`view3d_distance=10`。原有 FlashOCC 配置不受影响。

- `gaussian_map.textured_surfaces` 启用相机纹理。每路相机按宽高各四分之一构建网格，按深度跳变切断三角形。渲染器优先用当前纹理，保留足够近且有邻域支持的高斯点，用邻域颜色填补剩余空洞。无深度图时使用 LiDAR 扫描线插值，远处和楼顶细节会减少。
- `sensor_height_m` 是雷达到路面的初始高度，示例为 1.84 米。每帧用近处点拟合路面，在局部 3 厘米网格上融合重叠相机颜色。自车盲区按 `road_history_frames` 保留路面纹理，未设置时沿用 `history_frames`。两套全局建图配置保留 10 帧路面纹理，静态补点仅保留当前帧，重置位姿时清空。开启纹理时会剔除车身范围内高于路面 0.5 米的自车回波。
- 两套全局建图配置开启 `gaussian_map.temporal_depth`。将上一帧离地激光回波按位姿重投影到当前六路图像，剔除前后帧跟踪框覆盖的回波。仅在深度一致的 5 × 5 邻域内校正纹理网格，更新量超过当前深度的 4% 时跳过。帧号不连续、位姿重置或时间间隔超过 750 ms 时跳过历史校正。日志 `[DepthHistory] refined` 记录被校正的网格点数。该操作只影响显示，不向地图写入估计深度。
- `gaussian_map.vehicle_texture_frames` 控制车辆纹理历史长度，范围为 0–10 帧，默认关闭。两套全局建图配置设为 5，依赖 `use_tracks` 和 `surface_constraints`。按跟踪 ID 将已着色的激光实测点变换到车辆局部坐标，跳过框底部 15% 的回波。每车以 8 cm 网格保留最多 1024 个样本，重复观测颜色接近时平滑更新。缺帧、时间间隔超过 750 ms、位姿异常、目标丢失或框发生大幅变化时丢弃旧样本。
- 虚拟相机按最近框面分配像素，在每辆车内分别过滤背面样本、按观测年龄加权并平滑颜色。仅混合当前深度为空且有样本支持的像素，保留已有表面与实测深度。动态纹理只保留在内存中，不进入静态地图、占用或规划。`[VehicleTexture] reused` 统计每帧复用的旧样本，`[VehicleView] painted` 统计每次渲染参与混色的空洞像素数。两者都不代表纹理精度。没有实际观测的车顶仍可能模糊。
- `gaussian_map.refine_tracks` 在目标自身坐标中融合历史点，用世界航向消除相邻帧检测框的 180° 翻转。断帧、类别改变或任一边长变化超过 1.5 倍时清空对应目标的历史。颜色接近的重复观测按帧平滑位置和颜色。旧点超出当前目标框时隐藏，框内旧点的半径和混合权重随时间衰减。权重参与归一化混色，单独可见的点仍能遮挡后方表面。
- `gaussian_map.surface_constraints` 需要激光点云、在线深度和相机纹理。将当前回波投到四分之一分辨率的纹理网格，在 24 × 24 网格块内按图像坐标拟合逆深度平面。单一车辆至少需要 6 点，框外立面候选至少需要 10 点。排除混合目标、近共线、残差过大或高度跨度不足的块。校正限于回波投影包围框，保留深度差较大的前景与无效像素。日志 `[SurfaceFit]` 的 `vehicle` 和 `wall` 是每帧校正的网格点数，`wall` 表示立面候选，可能包含其他直立表面。
- CPU 与 CUDA 都按四个角的深度选择网格对角线，检查每个三角形在屏幕上的横向和纵向跨度。深度不连续或拉伸过大时跳过该三角形。两套全局配置默认开启上述两项优化，均只影响可视化，不改变原始跟踪框或规划结果。
- 在相机纹理模式下，渲染器检查高斯像素周围八个方向的深度。超过一半的画面内采样点与中心深度差小于 0.25 m 加中心深度的 3.5% 时才保留该像素。这个过滤也会削弱细杆等窄结构。
- 开启 `gaussian_map.surface_constraints` 且有当前跟踪框时，渲染器将框投影到虚拟视角，计算最近框面深度。比框面远 0.55 m 以上的高斯点、短期背景和关键帧颜色会被排除。当前相机纹理保留，框面深度不写入地图或规划。关闭感知叠加仍执行该检查。任一角点超出深度范围或距相机前向深度不超过 1 m 时跳过该框。跟踪框近似物体轮廓，稀疏区可能出现局部模糊。
- `rolling.texture_keyframes` 开启后，虚拟相机从 50 m 内的可见地图块读取历史颜色，需要 `surface_budget` 大于 0。跳过当前时间戳和观察方向余弦低于 0.15 的视角。每个空洞像素优先取最近的 10 cm 深度区间，再按视向、相机距离、关键帧质量及点置信度选色。入选点参与颜色金字塔插值，不回写深度、占用或规划。该功能独立于短期背景缓存。日志 `[TextureMap] history` 为可用历史视角数，`[TextureView] seeds` 为去重后直接命中的空洞像素数，`holes` 为插值前空洞像素总数。
- `gaussian_map.reuse_background` 在两套全局建图配置中默认开启。每隔 3 个网格点从上一帧相机网格采样，要求深度为 2–35 米且相邻四点的深度差均小于中心深度的 3.5%。前后帧跟踪框各外扩 0.4 米，排除框内样本。位姿无效、降级、重置、来源切换、帧号不连续或时间间隔超过 750 ms 时不使用历史背景。
- 当虚拟视角露出原相机看不到的区域时，渲染器按世界坐标重投影历史背景，仅向空洞提供颜色。多尺度补洞先在半分辨率累积颜色和权重，只在空洞位置插值恢复原始分辨率。以视图深度的三次方加权，深度限制在 2–35 米，优先延续较远的背景。关闭 `reuse_background` 后只使用当前画面的多尺度补洞。补洞不修改深度，不向地图添加点，也不把补出的颜色传给下一帧。大面积缺少观测时仍有模糊。
- `free_view_visualizer` 的 `view3d_ego_vehicle` 绘制约 4.6 米长的示意车和接地阴影。`view3d_supersample` 取 1 或 2，取 2 时高斯画面的宽高各放大一倍再缩回，内部宽高各不超过 4096。交互时建议取 1。要恢复纯高斯点显示，可关闭 `textured_surfaces` 与 `view3d_ego_vehicle` 并设置 `view3d_supersample=1`。
- 远景深度在 35 米以外经过压缩，天空、首帧盲区和缺失的表面会近似显示。大角度侧视、反光车辆、细杆和移动目标边缘可能拉伸或闪烁。纹理、填补颜色与自车模型只用于显示，不进入 PLY、检测或规划。

## 补点与动态目标回放

以下命令在仓库根目录执行。轨迹转换需要 NumPy。深度工具额外使用 PyTorch、Transformers 和 OpenCV Python，默认模型为 Depth Anything V2 Small。已有本地权重时可以追加 `--local-only`。

```bash
python3 tools/nuscenes/free_view_tracks.py ~/dataset/nuscenes \
    --scene scene-0103 --out data/replay/free_view/tracks.json
python3 tools/nuscenes/free_view_depth.py ~/dataset/nuscenes/prepared/scene-0103 \
    --out data/replay/free_view/depth --surface-dir data/replay/free_view/quality \
    --size 518 --stride 10 --device cuda
cd build
./lidar_app --config ../config/visualization/pipeline_gaussian_replay.json
```

无 GPU 时将 `--device cuda` 换成 `--device cpu`。仅需旧版补点时可省略 `--surface-dir`。该目录对应 `gaussian_map` 的 `surface_dir`，每个六位帧号对应一张 16 位单通道 PNG，按清单中的相机顺序纵向拼接各路相机的 Z 深度（厘米），0 表示无效。scene-0103 的六路输入对应 400 × 1350。请勿混用不同场景或相机顺序的缓存。

深度工具用每路相机的 LiDAR 投影拟合逆深度的比例和偏置，在有可靠观测的邻域内校正，过滤深度突变。每帧补点文件由连续的 16 字节记录组成，每条含小端 float32 XYZ、RGB 三字节和一个填充字节。缺失补点时只用原始 LiDAR。补点仅用于显示。回放配置导出第 20 帧的局部世界坐标地图，PLY 包含 XYZ、RGB 和半径，可用点云查看器打开。

`tracks_file` 是按帧编号索引的标注数组，每个框为 `[track_id,x,y,z,dx,dy,dz,yaw]`，单位为米和弧度。车辆和行人点放入各自目标坐标系，随当前框变换，目标丢失时隐藏。示例使用数据集标注，不能据此评估在线跟踪精度。

要改用检测与跟踪节点，在原始点云配置中增加 `detection_infer` 和 `tracker`，沿用 `pipeline_tracked.json` 的节点参数并指向本机匹配的 TensorRT 引擎。保留 `infer` 作为 `cloud_fanout`，连接 `infer → detector → tracker → map`，同时保留原有点云和位姿到 `map` 的边。设 `use_tracks=true` 并移除 `tracks_file`。每帧都需有相同 frame_id 的 DetectionPacket，无目标时发送空数组。节点最多暂存 8 帧，更新后丢弃更早的不完整帧。

## 配置与性能

- `view3d_mode` 支持 `follow`、`orbit`、`top` 和 `world`。默认跟车，`world` 的目标使用固定世界坐标。可用 `view3d_follow_ego` 覆盖跟随行为。跟车使用平移与 yaw，忽略自车的 roll 和 pitch。
- `view3d_target` 使用米，跟车时以 LiDAR 为原点，x 前、y 左、z 上。`view3d_azimuth`、`view3d_elevation` 和垂直视场角 `view3d_fov` 使用度。180° 方位对应车后。`view3d_distance` 为相机到目标的距离，`view3d_max_distance` 为渲染距离上限。
- `view3d_orbit_dps` 是每秒旋转角度，`view3d_auto_rotate` 控制是否自动旋转。普通录制每张地图产生一帧，按 `video_fps` 计算运镜步长，实时模式按渲染时钟推进。
- `view3d_device=auto` 在高斯模式下优先使用 CUDA 光栅化，无 GPU 时使用 CPU。显式选择 `cuda` 需要可用 GPU。CUDA 路径在 GPU 上投影并绘制高斯点、相机三角形和路面网格，按渲染线程复用显存。CPU 负责六相机并行解码、雷达对齐、建图、空洞填补、自车绘制及体素光线投射。编译自由视角需要 CUDA 和 OpenCV。`offline-view` 预设无需 TensorRT，运行在线深度、占用回放或规划叠加示例请使用 `full` 预设。
- `history_frames`、`object_frames` 分别限制静态和目标保留帧数。`range_m` 和 `max_points` 限制局部范围与地图点数。到达上限后仅更新已有单元，直到旧点被清除。窗口的 `view3d_history` 越大，占用的快照内存越多。
- `output_dir_3d` 可单独输出 PNG，`video_path_3d` 设置视频路径。`ply_path` 和 `ply_frame` 在 `gaussian_map` 上成对设置，只保存指定帧。

## 验证

```bash
cmake --build build --target lidar_app test_free_view -j4
ctest --test-dir build -R '^free_view$' --output-on-failure
# 依赖 scene-0103 和 FlashOCC TensorRT 双引擎，输出写入临时目录
bash tests/acceptance/verify_free_view.sh
# 以下两项需要 CUDA。首项需要深度缓存和轨迹，第二项仅需已准备的场景。
bash tests/acceptance/verify_free_view_realtime.sh
bash tests/acceptance/verify_free_view_realtime.sh --raw
# 在线验收要求 40 帧各有六路有效拟合及补点，检查帧序、视频帧数和实测频率
bash tests/acceptance/verify_free_view_realtime.sh --online 518
bash tests/acceptance/verify_free_view_realtime.sh --online 294
# 逐帧比对原生 OCC、A* 输出与显示节点接收的路径点数，包含无解帧
bash tests/acceptance/verify_free_view_realtime.sh --planning
# 纯视觉占用规划和高斯显示，隔离点云与标注轨迹
bash tests/acceptance/verify_free_view_realtime.sh --vision
```

无 CUDA 设备时，CPU 与 GPU 的对照用例会跳过。控制器单测可在无显示器环境运行。窗口显示仍需在支持 OpenCV HighGUI 的桌面上确认。
