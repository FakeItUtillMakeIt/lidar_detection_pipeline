# FlashOCC 第二步 A：原生占用网格 + 3D 彩色占用可视化

- 日期：2026-12-21
- 分支：`feat/occupancy-multicam-color`
- 范围：仅包含“A. 占用网格/时序地图/3D 彩色可视化”；FlashOCC 的 TensorRT/C++ 推理移植（B）另行设计实现。
- 前置：第一步离线评估已完成（见 `2026-12-21-flashocc-offline-eval.md`），确认 FlashOCC 占用质量明显优于 SSC-RS，且投影对齐正确。

## 目标与理由

第一步已经验证 FlashOCC 能明显改善占用语义，但现有管线有三个瓶颈：

1. `OccupancyPacket` 硬编码 `256×256×32 @0.2m`（前方 51.2m×51.2m×6.4m），FlashOCC 的 80m×80m 环绕范围只保留了前向约 39m，且被上采样到 0.2m。
2. `TemporalOccupancyMap` 的 z 原点偏移硬编码为 2.0m，无法与 FlashOCC 原生 `z∈[-1,5.4]`（proc 系 `[-2.84,3.56]`）对齐；地图范围/回中也缺少面向 0.4m 的配置验证。
3. 现有彩色可视化是“每列取最高 z 的 BEV”，把透视纹理贴到俯视图会产生放射状拉伸，且高 z 误检体素会被天空像素着色，观感上限低。

本任务要达成：

- FlashOCC 离线结果直接以原生 `200×200×16 @ 0.4m`、完整 80m×80m 范围进入现有 C++ 时序占用地图，不再重采样到 0.2m。
- `TemporalOccupancyMap` 支持运行时网格元数据与可配置 z 范围，并保留 SSC-RS 默认行为完全不变。
- 时序地图 6 相机着色支持“仅着色外露表面”和“拒绝天空/过曝像素”，减少无效颜色。
- `temporal_map_visualizer` 在保留现有 BEV PNG/MP4 的同时，新增可选的 C++ 3D 光线投射彩色占用渲染（表面/法向着色、相机 RGB、未着色中性灰回退），直接输出现场 3D PNG/MP4。
- 运行时仍为纯 C++/CUDA/TensorRT，不引入 Python 依赖；现有 19 项 CTest 与 SSC-RS/检测/规划链路不回归。

## 非目标

- 不做 FlashOCC 网络 TensorRT/MMDeploy 导出与 C++ 推理节点（项目 B）。
- 不把 0.4m FlashOCC 地图接入 `occupancy_costmap`/规划器；`occupancy_costmap`、`occupancy_visualizer` 在本任务仍面向 SSC-RS 固定栅格。
- 不改变 SSC-RS 的 `256×256×32 @0.2m` 默认包装帧与推理输出；不改动 20 类语义 ID 体系。
- 不做 GPU 加速 3D 渲染（第一版 CPU 光线投射即可，分辨率/视角可配）；不重做 Python 离线对比脚本的界面。
- 不解决 FlashOCC 模型自身的高 z manmade 误检（只在外观上以中性灰/着色策略如实呈现）。

## 约束

- C++ 标准/构建沿用现有 CMake；仅新增少量 C++ 文件与 CMake 源文件条目。
- `OccupancyPacket` 现有静态常量与默认布局必须保持，历史测试与 SSC-RS 节点不改也能编译/通过。
- 所有新增行为默认关闭（`color_surface_only`、`reject_sky_colors`、`enable_3d` 等），保证旧配置行为逐像素不变。
- 离线转换/评估工具允许使用 Python（开发期），运行时节点不依赖 Python。

## 方案选择（已确认）

1. **（选定）网格参数化 + FlashOCC 原生栅格 + C++ 3D 彩色渲染**
   - 给 `OccupancyPacket` 增加运行时网格元数据（默认值 = 现有常量）；`TemporalOccupancyMap` 按输入元数据融合并自动取输入 z 原点；FlashOCC 离线回放直接输出 `200×200×16@0.4m` 全 80m；地图配置 `400×400×16@0.4m`（160m 窗口）；可视化新增可选 C++ 光线投射 3D 彩色视图。
   - 优点：一步解决范围、分辨率、渲染三个问题；C++ 运行时统一；为项目 B 的输出契约铺路；向后兼容 SSC-RS。
   - 代价：需要改 packet/map/visualizer 及对应测试；costmap/规划暂不接入原生网格。
2. 给 FlashOCC 单独新增一套占用包/地图/可视化路径：回归风险最小，但两套实现分叉，后续 B 接入与维护成本高。
3. 只升级 3D 可视化，沿用现有 51.2m/0.2m 栅格：改动最小，但不解决范围损失与上采样开销，无法充分发挥 FlashOCC。

## 设计

### 1. 占用包与网格元数据

`include/lidar_core/core/packet.h` 的 `OccupancyPacket`：

- 保留现有静态常量 `kWidth/kHeight/kDepth/kVoxelSize/kOriginX/kOriginY/kOriginZ` 与静态 `index(x,y,z)`（按默认尺寸计算，供既有代码与测试使用）。
- 新增实例字段，默认值取上述常量：
  - `int width = kWidth; int height = kHeight; int depth = kDepth;`
  - `float voxel_size = kVoxelSize;`
  - `float origin_x = kOriginX; float origin_y = kOriginY; float origin_z = kOriginZ;`
- 新增方法：
  - `size_t cellIndex(int x, int y, int z) const`：按实例 `width/height/depth` 计算。
  - `size_t cellCount() const`：`width*height*depth`（溢出安全/0 保护）。
  - `bool gridValid() const`：尺寸 >0、`voxel_size` 有限且 >0、三个 origin 有限。
- 约定：网格体素坐标位于“当前局部传感器系”（与传入 `pose.transform` 的平移同一个坐标系，即 SSC-RS/预处理 LiDAR 系）；体素中心为 `origin + (index + 0.5) * voxel_size`。FlashOCC 在 ego 系预测，离线转换时换算到 proc 系并写入 `origin_*`。

### 2. TemporalOccupancyMap 适配

`TemporalMapConfig`（`temporal_map_types.hpp`）新增：

- `bool color_surface_only = false;`：开启后只对“外露表面体素”做相机着色。
- `bool reject_sky_colors = false;`：开启后跳过明显的天空/过曝像素（见下）。
- 不新增 z 偏移配置：地图 z 原点从输入占用包 `origin_z` 自动推导（见下），默认包 `origin_z=-2.0` 与原行为一致。

`TemporalOccupancyMap`（`temporal_occupancy_map.cpp`）：

- 校验：`occupancy.gridValid()`、`classes.size() == occupancy.cellCount()`；替换所有 `OccupancyPacket::kWidth/kHeight/kDepth/kVoxelSize/kOrigin*` 遍历常量，改用 `occupancy.width/height/depth/voxel_size/origin_*`，体素中心按 `origin + (i+0.5)*voxel_size` 计算。
- z 原点：新增成员 `packet_z_min_`（初始为默认 `kOriginZ`, 即 -2.0）。每次 `reset()` 后首次成功初始化（`initializeAtPose`）时记录 `packet_z_min_ = occupancy.origin_z`，并令地图初始 `origin_z = pose_z + packet_z_min_`；`recenterIfNeeded` 中目标 z 原点、z 偏差计算全部改为使用 `packet_z_min_`（替换硬编码 `kZOriginOffset=2.0`）。对默认包 `packet_z_min_=-2.0`，与旧逻辑完全一致。假设同一序列内输入占用包的 `origin_*`/体素尺寸保持不变；变化时沿用首个包（起始时会重新初始化）。
- x/y 地图行为不变：初始化以 ego 为中心，`map_width*resolution` 为窗口宽度；回中阈值沿用配置单元格数。FlashOCC 配置为 `res=0.4, 400×400×16`，回中阈值 24 格（9.6m）。
- 6 相机着色（`updateImpl` 颜色段）：
  - `color_surface_only=true` 时，遍历可见占用体素前检查 6 邻域；仅当存在越界或 `visible_classes_ == 0` 的邻居才进入投影列表；否则跳过。默认 false 保持全量行为。
  - `reject_sky_colors=true` 时，对每个相机 z-buffer 胜出的像素做判断：像素为高亮度中性色（`min(R,G,B) > 195` 且 `max-min < 40`）且位于图像上方 55%（`py < 0.55 * height`）时，跳过该像素的颜色赋值；该体素仍可被其他相机（或后续帧）着色。默认 false 保持旧行为。
  - z-buffer、多相机优先级、stats、清理/衰减逻辑保持不变。

### 3. 离线 FlashOCC 转换与文件回放

- `tools/flashocc/convert_flashocc_to_packets.py` 改为输出原生栅格：
  - 文件：`<out>/%06d.bin`，每帧 `200*200*16=640000` 字节 uint8，x/y/z C-order；类别使用现有 `FLASHOCC_TO_PIPELINE` 语义映射到管线 20 类 ID（0=empty，17 free→0），不改类别体系。
  - 元数据：`<out>/grid.json`
    ```json
    {
      "width": 200, "height": 200, "depth": 16,
      "voxel_size": 0.4,
      "origin_x": -40.0 - t_el[0],
      "origin_y": -40.0 - t_el[1],
      "origin_z": -1.0 - t_el[2]
    }
    ```
    其中 `t_el` 为 LiDAR 原点在 ego 系平移（scene-0103：`[0.985793,0,1.84019]`），从而 `p_proc = p_ego - t_el` 后网格中心与现有 `poses.csv`/`cameras.json` 一致。默认输出目录改为 `build/out/flashocc_packets_native`。
- `OccupancyFileInferNode`：
  - `setParams` 支持 `input_dir`、`file_pattern`（默认 `%06llu.bin`）、`grid_file`（默认 `grid.json`）。
  - `loadModel` 时目录存在则读取 `grid.json`（字段 `width,height,depth,voxel_size,origin_x,origin_y,origin_z`，须全部为有限数值且尺寸/体素尺寸合法）；文件不存在时回退默认 `OccupancyPacket` 网格（兼容旧 256×256×32 目录）。解析失败直接报错返回 false。
  - `pushData` 按加载的网格设置输出包的 `width/height/depth/voxel_size/origin_*`，校验文件字节数等于 `cellCount()` 后广播。

### 4. C++ 3D 彩色占用可视化

新增 `src/nodes/output/temporal_map_3d_renderer.h/.cpp`（加入 `CMakeLists.txt` 的 `OUTPUT_NODE_SOURCES`）与 `TemporalMapVisualizerNode` 可选配置。

- `Render3DConfig`（定义在新增的 `src/nodes/output/temporal_map_3d_renderer.h`，由 `temporal_map_visualizer_node.h` 包含）默认关闭，字段：
  - `bool enabled = false;`
  - `std::string output_dir;`（3D PNG 目录，可空）
  - `std::string video_path;`（3D MP4 路径，可空；帧率复用 `video_fps_`）
  - `int width = 960; int height = 540;`
  - `float fov_deg = 58.0f;`
  - `float max_distance = 80.0f;`
  - `std::array<float,3> view_pos = {-2.0f, 0.0f, 9.2f};`
  - `std::array<float,3> view_target = {20.0f, 0.0f, -1.8f};`
  - 视角坐标为局部传感器系（x 前、y 左、z 上，原点在传感器/LiDAR；默认 z 对应约 9m 高度、目标点在地面附近），渲染时按 `packet.ego_x/ego_y/ego_z/ego_yaw` 变换到世界系（忽略 roll/pitch，与现有 BEV 自车标记一致）。
- `pipeline_manager.cpp` 解析 `temporal_map_visualizer` 新参数：`enable_3d`、`output_dir_3d`、`video_path_3d`、`render3d_width`、`render3d_height`、`view3d_pos`（3 元数组）、`view3d_target`（3 元数组）、`view3d_fov`、`view3d_max_distance`，并记录日志。
- 渲染算法（`renderVoxelScene3D`，CPU，无 CUDA）：
  - 由 `view_pos/target/fov` 建立 look-at 相机（右向量 = normalize(cross(forward, up(0,0,1)))，上向量 = cross(right, forward)，focal = height/2 / tan(fov/2)），每像素生成世界射线。
  - 射线按步长 `0.8 * snapshot.resolution` 步进至 `max_distance` 或离开地图包围盒；首个 `classes[idx] != 0` 体素即命中。
  - 颜色：`snapshot.hasColor() && color_valid[idx] != 0` 时取 `rgb[idx]`；`hasColor()` 但未着色（遮挡/天空/视野外）取中性深灰 `(44,44,50)`；无颜色快照（语义模式）用现有 20 类语义调色板。
  - 法向与明暗：对命中体素检查 6 邻域（越界视为空），选最朝向射线反方向的暴露面作为法向；`shade = 0.55 + 0.45*clamp(dot(normal, light), 0, 1)`，`light = normalize(-0.35,-0.2,0.9)`（世界系固定方向光）。
  - 背景 `RGB(12,12,16)`；输出 `cv::Mat` BGR，`cv::putText` 在左上角绘制 `"3D occupancy frame <id>"` 小标题。
  - 每帧有 3D 配置启用时：写 `output_dir/temporal_map_3d_%06llu.png`；若 `video_path` 非空则复用/照搬现有 H.264（`avc1` 失败回退 `mp4v`）逻辑写入视频。
- 性能目标：960×540 单帧渲染在 Release 下 < 250ms（实测后若超过，可降低默认分辨率或改为按行/active-ray 优化；配置可调）。

### 5. 配置与文档

- 更新 `config/pipeline_flashocc_nuscenes_color.json`：
  - `occ_infer.input_dir = "./out/flashocc_packets_native"`，无 `grid_file` 时默认读 `grid.json`。
  - `temporal_occupancy_map`：`resolution: 0.4, map_width: 400, map_height: 400, map_depth: 16, recenter_threshold_cells: 24, z_recenter_threshold_cells: 4`，其余融合参数与第一步一致；`enable_color: true, color_surface_only: true, reject_sky_colors: true`。
  - `map_vis`：BEV 输出 `./out/flashocc_nuscenes_native(.mp4)`；新增 3D：`enable_3d: true, output_dir_3d: "./out/flashocc_nuscenes_native_3d", video_path_3d: "./out/flashocc_nuscenes_native_3d.mp4", render3d_width: 960, render3d_height: 540, view3d_pos: [-2,0,9.2], view3d_target: [20,0,-1.8], view3d_fov: 58, view3d_max_distance: 80`。
- 更新 `config/pipeline_flashocc_nuscenes_semantic.json`：同样使用原生 0.4m 网格/地图，输出 `./out/flashocc_nuscenes_native_semantic`，`enable_color: false`，`enable_3d: false`。
- 更新 README 的 FlashOCC 小节：新转换命令、原生网格配置、3D 输出说明，以及“3D 未着色体素为中性灰、无色快照走语义色板”。
- 新增手动集成校验脚本 `tests/verify_flashocc_nuscenes_native.sh`（不加入 CTest）：运行原生颜色配置，校验 40 张 BEV PNG、40 张 3D PNG、BEV MP4 与 3D MP4 帧数/尺寸、日志 `color_views=6`、`color_updated>0`、无相机/视频错误。SSC-RS 既有验收脚本保持不变。
- 可选：更新 `tools/flashocc/render_flashocc_eval.py` 的输入目录默认值到原生输出，便于重新生成对比视频；不改变其离线评估定位。

### 6. 测试

在现有 19 个 CTest 目标内扩展（不新增测试可执行目标）：

- `test_temporal_map_types.cpp` / `test_occupancy_packet.cpp`：默认元数据与旧常量一致；自定义 `OccupancyPacket` 字段、`cellIndex`、`gridValid`、`cellCount`、clone 保留元数据。
- `test_temporal_occupancy_map.cpp`：
  - 用自定义 `200×200×16 @0.4m, origin_z=-2.84` 包（构造小地图 16×16×16@0.4）验证体素映射到正确世界坐标、z 原点自动取 `-2.84`、xy 回中与历史保留；
  - `color_surface_only=true` 时内部体素不出现在投影/颜色结果，表面体素可着色；
  - `reject_sky_colors=true` 时天空色像素被跳过、非天空像素正常着色（用 1×1 或小图模拟亮中性像素/纯色像素）；
  - 旧默认行为用例全部保持通过。
- `test_temporal_map_visualizer.cpp`：
  - 3D 渲染开启时生成 PNG（指定小尺寸）且命中体素颜色/语义回退正确（读取图像像素断言非背景）；关闭时不产生 3D 输出；
  - `video_path_3d` 生成可读 MP4 且帧数正确；
  - 非法/空快照 3D 也不崩溃。
- `test_temporal_map_nodes.cpp`（或该文件内新增用例）：`OccupancyFileInferNode` 读取临时目录的 `grid.json` + 数据文件输出带元数据的 `OccupancyPacket`；无 `grid.json` 回退默认 256×256×32；错误尺寸文件被拒绝。

## 验收标准

1. `cmake --build build` 成功，`ctest` 19/19 通过（含新增断言）。
2. 运行转换工具后生成 40 个 `200×200×16` 文件 + `grid.json`；`lidar_app --config ../config/pipeline_flashocc_nuscenes_color.json` 在 `scene-0103` 上：
   - 输出 40 张 BEV PNG、40 张 3D PNG、BEV MP4 与 3D MP4；
   - 日志显示加载原生网格、地图 400×400×16@0.4m，全部帧 `color_views=6`、`color_updated>0`；
   - 3D 视频为 H.264/yuv420p、帧数=40、内容非全黑。
3. 现有 SSC-RS 配置（KITTI 彩色、nuScenes 6 相机、语义/时序）行为与验收脚本不回归。
4. 运行时不依赖 Python；`occupancy_costmap`/规划链路不受影响。

## 留给构建者的细节

- 3D 光线投射的具体循环优化（提前退出、按分辨率调整步长）；只要满足功能与性能目标。
- 3D 渲染器内部辅助函数划分、代码复用现有 H.264 VideoWriter 状态结构的方式。
- `tests/verify_flashocc_nuscenes_native.sh` 的日志断言格式细节。
- 新配置下地图融合阈值是否需要微调（保持与第一步一致优先）。
