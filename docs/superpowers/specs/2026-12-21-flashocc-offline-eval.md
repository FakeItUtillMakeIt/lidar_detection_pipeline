# FlashOCC 离线占用评估（第一步）

- 日期：2026-12-21
- 分支：`feat/occupancy-multicam-color`
- 目标：在不做 TensorRT / MMDeploy 生产化移植的前提下，用 FlashOCC（6 相机占用模型）替换离线占用源，接入现有 C++ 时序占用地图 + 6 相机着色管线，并与 SSC-RS 对照，判断是否值得进入第二步生产化。

## 模型与输入

- 模型：FlashOCC R50（`256×704` 6 相机，`ckpts/flashocc-r50-256x704.pth`，44.8M 参数）。
- 输出：`200×200×16` 体素，0.4 m，18 类（0..16 语义 + 17 free）；ego 坐标系，`x/y ∈ [-40, 40] m`、`z ∈ [-1, 5.4] m`。
- 数据：nuScenes mini `occ3d_mini`，404 帧本地复现 mIoU 34.14%；`scene-0103` 40 帧平均 32.28%，逐帧 24.5%–48.5%（本地 GT、camera mask）。
- 离线推理已完成，结果保存在 `FlashOCC/data/occ3d_mini/test_results_all.pkl`；本仓库工具只负责后处理、适配与可视化，不依赖 FlashOCC 运行时 Python 环境。

## 适配方式

1. **坐标系修正**：FlashOCC 网格在 nuScenes ego 系（原点在 ego/后轴地面附近）；`tools/nuscenes/prepare_nuscenes_mini.py` 生成的运行时坐标系是“LiDAR 原点 + ego 朝向”的 proc 系。转换时按
   `p_proc = p_ego - t_lidar_ego`（`scene-0103`：`t_lidar_ego = [0.985793, 0, 1.84019]`）对齐到现有 `poses.csv` / `cameras.json`。
2. **网格重采样**：以现有 `OccupancyPacket` 的 `256×256×32 @ 0.2 m` 网格体素中心为准，换算到 ego 系后取对应 FlashOCC 0.4 m 体素类别（最近邻），写入离线 `.bin`（x/y/z C-order uint8）。
3. **类别映射**：FlashOCC 18 类映射到管线 20 类语义色 ID（0 = empty），例如 road→driveable_surface、sidewalk、building→manmade、car→car、person→pedestrian、vegetation 等；free(17)→empty(0)。
4. **离线回放节点**：`occupancy_file_infer`（`src/nodes/infer/occupancy_file_infer_node.*`）接收上游点云包只做帧同步，按 `frame_id` 读取预生成占用文件并广播 `OccupancyPacket`，从而复用既有 `temporal_occupancy_map`、`MultiCameraColorProjector`、`temporal_map_visualizer`，无需改动地图/着色/规划逻辑。
5. **配置与工具**：
   - `config/pipeline_flashocc_nuscenes_color.json`（彩色 BEV）
   - `config/pipeline_flashocc_nuscenes_semantic.json`（纯语义 BEV）
   - `tools/flashocc/convert_flashocc_to_packets.py`（FlashOCC 结果 → 管线占用栅格）
   - `tools/flashocc/render_flashocc_eval.py`（SSC-RS vs FlashOCC 对比视频 + 3D 彩色占用视频）

## 复现命令

```bash
# 1. FlashOCC 预测 -> 管线 256x256x32 占用包（离线；需 .venv_flashocc 与已准备的 scene-0103）
/home/sevnce/project/Occ/.venv_flashocc/bin/python tools/flashocc/convert_flashocc_to_packets.py \
  --out-dir build/out/flashocc_packets

# 2. 现有 C++ 时序地图 + 6 相机着色管线
cd build
./lidar_app --config ../config/pipeline_flashocc_nuscenes_color.json
./lidar_app --config ../config/pipeline_flashocc_nuscenes_semantic.json
cd ..

# 3. 对比视频与 3D 彩色占用视频（离线后处理）
/home/sevnce/project/Occ/.venv_flashocc/bin/python tools/flashocc/render_flashocc_eval.py
```

## 结果与观察

- **管线运行**：`scene-0103` 40 帧，全部 `color_views=6`、`color_updated>0`；FlashOCC 文件回放版本耗时约 17.0s（~2.35 FPS，含密集占用地图更新 + 6 相机颜色投影 + PNG/MP4 编码），与 SSC-RS 基线（~16.5s / 2.43 FPS）接近。
- **语义时序 BEV**：FlashOCC 语义地图结构清晰（道路、路缘、建筑、植被成片连续），SSC-RS 则是大面积洋红/多色噪点。FlashOCC 的主要问题是占用过度稠密：高 z 区域预测出大量 manmade 体素，且对不可见/远处自由空间约束不足，局部 mIoU 仅约 32%。
- **现有彩色 BEV**：沿用 `temporal_map_visualizer` 的“每列取最高占用 z”后，彩色 FlashOCC 比 SSC-RS 更平滑、彩色覆盖率高，但透视纹理贴到俯视图仍呈放射状拉伸，高 z 误检 manmade 会被天空像素着色，存在明显观感上限。该问题来自顶层体素选择 + 51.2m 前向栅格限制，而非投影对齐错误。
- **3D 彩色占用**：`render_flashocc_eval.py` 直接对完整 `200×200×16` 占用做光线投射，用当前 6 相机可见像素为体素着色（射线整列、天空/不可见体素用深灰回退）。从后方俯视虚拟视角可看到与 `CAM_FRONT` 对齐的道路标线、停放车辆和建筑立面，说明 FlashOCC 几何与相机投影一致，且比 SSC-RS 的几何更完整；这也是后续彩色占用可视化的更好载体。
- **范围损失**：现有 `OccupancyPacket` 栅格仅覆盖自车前方 `51.2m×51.2m×6.4m`，离线转换只保留了 FlashOCC `x∈[0,39]m` 左右的前向区域，未利用其 80m×80m 环绕优势。

## 可查看产物（`build/out/flashocc_eval/`，构建产物不入库）

- `flashocc_vs_sscrs_scene0103.mp4`：6 相机 + 3D 彩色占用 + SSC-RS/FlashOCC 语义与彩色时序 BEV 四联对比（1920×760，40 帧，4 FPS）。
- `flashocc_scene0103_3d_colored.mp4`：CAM_FRONT + 3D 语义 + 3D 相机纹理彩色占用（1920×760，40 帧，4 FPS）。
- `contact_sheet.png`、`stills/compare_frame020.png`、`stills/3d_frame020.png`。
- 管线原始输出：`build/out/flashocc_nuscenes_multicam.mp4`、`build/out/flashocc_nuscenes_semantic.mp4`；对照基线：`build/out/nuscenes_multicam.mp4`、`build/out/nuscenes_multicam_semantic.mp4`。

## 结论与建议

1. **值得进入第二步**：FlashOCC 作为占用源明显优于 SSC-RS（语义连续性与 3D 几何完整性），相机着色对齐验证通过。
2. 第二步生产化应同时解决三件事：将占用网格/地图从现有 `256×256×32` 前向窗口扩展为适配 FlashOCC 原生的环绕范围（或 0.4m 统一栅格）、把 RGB 可视化从“列最高 z”升级为 3D/表面感知渲染（或至少高度/法向筛选）、以及 TensorRT/自定义算子（`bev_pool_v2`、`nearest_assign`）导出与 C++ 推理集成。
3. 当前离线评估仍受 FlashOCC mini 精度限制（密集误检、高度偏高），第二步前可用更大验证集/更合适权重或后处理（置信度/高度/自由空间清理）继续筛选。
