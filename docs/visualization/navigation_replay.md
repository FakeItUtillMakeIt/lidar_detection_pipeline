# 全局导航离线可视化

[render_navigation.py](../../tools/visualization/render_navigation.py)读取全局地图 SQLite、`route.csv` 和 `trajectory.csv`，生成二维导航 MP4、静态预览以及不依赖网络的交互式 HTML。它不会重新规划、修改数据库或读取稠密高斯，只展示已经完成计算的地图和闭环轨迹。

需要 Python 3、NumPy 和 OpenCV。地图以只读 URI 打开，核对 `metadata` 版本、`map_frame` 和分辨率；提供 `summary.json` 时还会检查其地图坐标系和路线分辨率。

## 地图与轨迹

全局地图分块按与地图导出工具相同的方式投影到二维。道路、停车区、人行道、建筑、围栏、植被、地形和结构物的显示优先级分开设置；同一 `(x,y)` 有多种静态语义时，只保留较高优先级类别用于底图。导航规划仍独立使用原始类别 9 道路格，可视化优先级不改变路线或车辆碰撞边界。

二维动画同时展示：

- 完整全局地图和地图坐标系网格
- 由路线 `clearance_m` 绘制的规划安全走廊
- 青灰色虚线表示的全局规划路线
- 车辆尚未行驶的亮青色路线
- 已经实际行驶的橙色闭环轨迹
- 起点、终点、当前车辆矩形和车头方向
- 速度、转角、油门、制动、横向偏差、剩余距离和路线进度

左侧为完整路线总览，右侧为以车辆为中心、默认 64 m 宽的跟随视图。跟随视图只放大当前区域，不会改变地图坐标。比例尺和 25 m 坐标网格用于判断实际尺寸。

蓝色走廊来自规划阶段保存的道路净空值，宽度随路线变化，用于说明半车宽和安全余量下的可通行范围。它与类别 9 道路底图分开显示，也不代表实时动态障碍或已标定车型边界。

## 视频

运行时的轨迹通常为 10 Hz。工具在相邻轨迹状态之间插值到 30 FPS，输出 1440 × 900 的 MPEG-4 视频 `navigation.mp4`。首尾帧保持准确模拟时刻，不会延长或缩短路线时间。

`preview.png` 使用完整时间轴约 58% 处的状态，同时显示已走轨迹、剩余路线、跟随区域和遥测数据。

## 交互页面

`navigation.html` 是单文件离线页面，地图底图和轨迹数据直接嵌入，不需要 HTTP 服务器、CDN 或浏览器联网。打开后可执行以下操作：

- 播放或暂停闭环轨迹
- 拖动时间轴检查任意时刻
- 选择 0.5、1、2 或 4 倍播放速度
- 同时查看完整路线和车辆跟随视图
- 查看速度、转角、控制量、偏差和剩余距离

页面会响应桌面和移动窗口尺寸。所有数据只保存在页面内，不上传或改写文件。

## 运行

从仓库根目录渲染 `scene-0796`：

```bash
python3 tools/visualization/render_navigation.py \
  --database output/continuous-80uodd3r/aligned/scene-0796/map.sqlite3 \
  --route output/navigation/offline-scene-0796/route.csv \
  --trajectory output/navigation/offline-scene-0796/trajectory.csv \
  --output output/navigation/offline-scene-0796/visualization
```

省略 `--summary` 时，工具会读取轨迹同目录下已有的 `summary.json`。主要可选参数如下。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--fps` | `30` | MP4 输出帧率，范围 5–60 |
| `--follow-width` | `64` | 跟随视图水平显示宽度，单位米 |
| `--map-scale` | `8` | 地图底图初始像素/米上限 |
| `--max-map-width` | `2400` | 底图最长像素边上限 |
| `--no-video` | 关闭 | 只生成预览、HTML 和清单 |

## 输出

| 文件 | 内容 |
|---|---|
| `navigation.mp4` | 1440 × 900 二维闭环导航视频 |
| `navigation.html` | 可离线播放和拖动时间轴的交互式页面 |
| `preview.png` | 视频中段静态预览 |
| `visualization.json` | 输入规模、地图尺寸、帧数、时长和输出清单 |

本机生成结果：

| 场景 | 路线点 | 轨迹步数 | 视频帧数 | 输出大小 |
|---|---:|---:|---:|---:|
| `scene-0796` | 475 | 429 | 1285 | 约 17 MB |
| `scene-1077` | 505 | 455 | 1363 | 约 21 MB |

## 验证

```bash
python3 tests/unit/visualization/test_navigation_render.py -v
```

单元测试在临时 SQLite 地图上验证语义底图类别、预览尺寸、离线 HTML 数据嵌入以及不同地图坐标系拒绝。完整视频还要检查 OpenCV 可解码帧数、分辨率和帧率。

可视化仍是二维静态道路投影。多层道路会在底图中合并，动态目标和实时预测不在该离线动画内；HTML 中的车辆位置来自已完成的离线运动学闭环，不是录制位姿。

如需把全局路线和闭环车辆叠加到真实 3DGS 自由视角，见[3DGS 全局导航叠加](navigation_3d_overlay.md)。
