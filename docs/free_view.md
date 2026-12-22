# 自由视角三维回放

`free_view_visualizer` 可以接收时序占用快照或彩色高斯地图。新配置独立运行，原有 BEV、代价地图和规划节点保持原样。示例使用 nuScenes mini 的 scene-0103，运行目录为仓库下的 `build/`。换场景时须同步替换点云、位姿、相机清单、深度补点和标注路径。

## 快速开始

按 README 编译工程并开启 `WITH_OPENCV`。先按 README 的 nuScenes 小节准备 `pointcloud/`、`poses.csv` 和 `cameras.json`。原始点云路径无需 FlashOCC、单目深度权重或跟踪器。

```bash
cd build
./lidar_app --config ../config/pipeline_gaussian_view.json --interactive
```

在有图形桌面的终端运行。交互窗口在独立线程读取最新快照。同步模式在输入结束后保留窗口，按 Esc 或关闭窗口退出。按空格固定当前快照，后台数据流继续更新，恢复时回到最新帧。默认保留最近 12 帧，已从历史队列移除的旧帧无法再回看。

| 操作 | 效果 |
|---|---|
| 左键拖动、右键拖动、滚轮 | 旋转、水平平移、缩放 |
| W / S、A / D、Q / E | 前后、左右、降低或升高观察中心 |
| F、T、O、R | 跟车、俯视、切换环绕、恢复初始配置 |
| 空格、[、] | 暂停或恢复显示、上一帧、下一帧 |
| Esc | 关闭交互窗口 |

`--interactive` 只开启窗口，关闭该节点的 PNG 和视频输出。无显示器时去掉这个参数即可按配置离线录制。也可在 JSON 中设置 `view3d_interactive=true` 并保留文件路径，此时录制按配置轨迹逐帧执行，鼠标操作只改变窗口画面。

## 三条示例管线

在 `build/` 内执行以下命令。输出在 `out/free_view/`。

| 配置 | 输入和处理 | 输出 |
|---|---|---|
| `pipeline_free_view.json` | FlashOCC 原生占用包、六相机着色、时序地图、光线投射 | `orbit.mp4` |
| `pipeline_gaussian_view.json` | 原始 LiDAR、六相机投影、位姿、稀疏高斯地图 | `lidar.mp4` |
| `pipeline_gaussian_replay.json` | 原始点云、可选深度补点、nuScenes 标注框与轨迹 | `tracks.mp4` 和 `frame20.ply` |

```bash
./lidar_app --config ../config/pipeline_gaussian_view.json
# 使用 README 中已转换的 out/flashocc_packets_native
./lidar_app --config ../config/pipeline_free_view.json
```

在时序占用管线中将 `view3d_renderer` 改为 `gaussian`，即可提取六邻域表面体素并渲染。体素大小仍为 0.4 m。原始点云的稀疏地图使用 0.05 m 网格。两种高斯模式都用各向同性核，先确定每个像素最近的深度，再按高斯权重混合同一表面附近的样本。没有逐场景训练或生成式图像修复，遮挡背面、远处和无观测区域可能出现空洞与散点。

## 补点与动态目标回放

以下命令在仓库根目录执行。轨迹转换需要 NumPy。深度工具额外使用 PyTorch、Transformers 和 OpenCV Python，默认模型为 Depth Anything V2 Small。已有本地权重时可以追加 `--local-only`。

```bash
python3 tools/nuscenes/free_view_tracks.py ~/dataset/nuscenes \
    --scene scene-0103 --out build/out/free_view/tracks.json
python3 tools/nuscenes/free_view_depth.py ~/dataset/nuscenes/prepared/scene-0103 \
    --out build/out/free_view/depth --size 224 --stride 10
cd build
./lidar_app --config ../config/pipeline_gaussian_replay.json
```

深度工具用每路相机的 LiDAR 投影拟合逆深度的比例和偏置，在有可靠观测的邻域内校正，过滤深度突变。每帧补点文件由连续的 16 字节记录组成，每条含小端 float32 XYZ、RGB 三字节和一个填充字节。缺失补点时只用原始 LiDAR。补点仅用于显示。回放配置导出第 20 帧的局部世界坐标地图，PLY 包含 XYZ、RGB 和半径，可用点云查看器打开。

`tracks_file` 是按帧编号索引的标注数组，每个框为 `[track_id,x,y,z,dx,dy,dz,yaw]`，单位为米和弧度。车辆和行人点放入各自目标坐标系，随当前框变换，目标丢失时隐藏。示例使用数据集标注，不能据此评估在线跟踪精度。

要改用检测与跟踪节点，在原始点云配置中增加 `detection_infer` 和 `tracker`，沿用 `pipeline_tracked.json` 的节点参数并指向本机匹配的 TensorRT 引擎。保留 `infer` 作为 `cloud_fanout`，连接 `infer → detector → tracker → map`，同时保留原有点云和位姿到 `map` 的边。设 `use_tracks=true` 并移除 `tracks_file`。每帧都需有相同 frame_id 的 DetectionPacket，无目标时发送空数组。节点最多暂存 8 帧，更新后丢弃更早的不完整帧。

## 配置与性能

- `view3d_mode` 支持 `follow`、`orbit`、`top` 和 `world`。默认跟车，`world` 的目标使用固定世界坐标。可用 `view3d_follow_ego` 覆盖跟随行为。跟车使用平移与 yaw，忽略自车的 roll 和 pitch。
- `view3d_target` 使用米，跟车时以 LiDAR 为原点，x 前、y 左、z 上。`view3d_azimuth`、`view3d_elevation` 和垂直视场角 `view3d_fov` 使用度。180° 方位对应车后。`view3d_distance` 为相机到目标的距离，`view3d_max_distance` 为渲染距离上限。
- `view3d_orbit_dps` 是每秒旋转角度，`view3d_auto_rotate` 控制是否自动旋转。视频每张地图产生一帧，按 `video_fps` 计算运镜步长，窗口使用实际经过时间。
- `view3d_device=auto` 在高斯模式下优先使用 CUDA 光栅化，无 GPU 时使用 CPU。显式选择 `cuda` 需要可用 GPU。建图、投影与体素光线投射仍在 CPU 执行。工程编译仍需项目原有的 CUDA 和 TensorRT 依赖。
- `history_frames`、`object_frames` 分别限制静态和目标保留帧数。`range_m` 和 `max_points` 限制局部范围与地图点数。到达上限后仅更新已有单元，直到旧点被清除。窗口的 `view3d_history` 越大，占用的快照内存越多。
- `output_dir_3d` 可单独输出 PNG，`video_path_3d` 设置视频路径。`ply_path` 和 `ply_frame` 在 `gaussian_map` 上成对设置，只保存指定帧。

## 验证

```bash
cmake --build build --target lidar_app test_free_view -j4
ctest --test-dir build -R '^free_view$' --output-on-failure
# 依赖 scene-0103 和 FlashOCC 原生占用包，输出写入临时目录
bash tests/verify_free_view.sh
```

无 CUDA 设备时，CPU 与 GPU 的对照用例会跳过。控制器单测可在无显示器环境运行。窗口显示仍需在支持 OpenCV HighGUI 的桌面上确认。
