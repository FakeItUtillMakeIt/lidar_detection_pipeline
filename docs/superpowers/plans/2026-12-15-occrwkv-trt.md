# OccRWKV TensorRT 实时部署 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 C++/CUDA/TensorRT 管线中新增纯原生 OccRWKV 推理节点，输出 `[256,256,32]` 语义占用栅格并支持可视化。

**Architecture:** 采用混合方案：CUDA 原生实现预处理（过滤/占用体素化/多尺度 VFE）、`SemanticBranch`（稀疏卷积、SGFE、BEV 投影、RWKV Block）与 argmax；`CompletionBranch + BEVUNet` 组成固定形状的 `DenseHead`，由 ONNX 导出到 TensorRT，其中 11 个 RWKV Block 通过自定义 TRT 插件调用同一份原生 CUDA 实现，插件按权重名前缀从 `WeightStore` 读取权重。高层 `OccRWKVEngine` 串联 `preprocess -> semanticBranch -> DenseHead engine -> argmax`；`OccupancyInferNode` / `OccupancyVisualizerNode` 接入现有节点框架。

**Tech Stack:** C++17, CUDA, TensorRT 10.8 (`nvinfer`, `nvonnxparser`, `trtexec`), GTest, PyTorch (仅开发期参考环境与导出脚本), OpenCV (可视化), CMake.

**Spec:** `docs/superpowers/specs/2026-12-15-occrwkv-trt-design.md`

## Global Constraints

- 上游 OccRWKV 固定到 commit `dc769eec3157dffdffe278a1f66527fac3a321c9`，权重为官方 README 提供的预训练 checkpoint。
- 输入栅格：x∈[0,51.2]、y∈[-25.6,25.6]、z∈[-2,4.4]，voxel 0.2 m，尺寸 `[256,256,32]`（x,y,z），20 类（0=empty，1..19 为 `learning_map_inv` 顺序的语义类）。
- `OccupancyPacket` 类别栅格长度 `256*256*32`，索引 `(x*256 + y)*32 + z`。
- 运行时不得依赖 Python 进程；Python 仅用于开发期参考、权重/ONNX 导出和夹具生成。
- 参考资产目录统一为 `build/occrwkv_assets/`（已被 `.gitignore` 的 `/[Bb]uild*/` 忽略）；参考仓库与虚拟环境在 `build/occrwkv_ref/`。
- C++ 测试使用 GTest（已安装 `/usr/lib/x86_64-linux-gnu/libgtest.a`），CMake 目标名与路径必须与各任务 Interfaces 一致。
- 首版验收目标：独立运行 `config/pipeline_occrwkv.json`；固定 3 帧相对参考 `pred_argmax` 逐体素一致率 ≥ 99%、mIoU 下降 ≤ 0.2；RTX 5060 8GB 上 `bin_source -> occupancy_infer` 推理路径 ≥ 10 FPS（不含可视化 PNG I/O）。
- 现有检测/跟踪/规划链路与 `tests/verify_visualizer_files.sh` 必须保持通过。

## Review Focus

- **空点云 / 全部越界 / 含 NaN 的点云**：`preprocessPointCloud` 应返回 0 个有效体素且不越界、不崩溃；下游 `SemanticBranch` 对空稀疏输入应输出全零 BEV 特征而不是崩溃或产生 NaN。（Task 4、5、10 的测试）
- **稀疏输入中重复/乱序坐标以及空输入**：`uniqueCoords`/`scatter*`/`submanifoldConv3d` 必须得到字典序唯一切确结果；空输入返回空输出。（Task 4、7 测试）
- **缺失或损坏的 engine / weights / ONNX 文件**：`WeightStore::load`、`OccRWKVEngine::init`、`OccupancyInferNode::loadModel` 必须返回失败并输出明确日志，不能静默输出空栅格。（Task 8、9、13、14 测试）
- **全空占用栅格可视化与 `DISPLAY` 存在时的落盘**：可视化节点必须生成合法 PNG 且始终写文件（沿用之前修复的落盘语义）。（Task 15 测试）
- **多帧循环与现有链路回归**：同一 engine 连续多次推理结果稳定、无显存/资源错误；运行占用 pipeline 后现有检测可视化脚本仍通过。（Task 13、15、16 测试）

---

### Task 1: 参考环境与资产准备

**Files:**
- Create: `tools/occrwkv_reference/verify_assets.py`
- Create: `tools/occrwkv_reference/setup_reference.sh`
- Assets (gitignored, under `build/`):
  - `build/occrwkv_ref/OccRWKV/` (commit `dc769eec3157dffdffe278a1f66527fac3a321c9`)
  - `build/occrwkv_ref/venv/`
  - `build/occrwkv_assets/weights/occrwkv.pth`
  - `build/occrwkv_assets/SemanticKITTI/dataset/sequences/08/{velodyne,voxels}/`
- Test: `tools/occrwkv_reference/verify_assets.py`

**Interfaces:**
- Consumes: 无（环境与外部资产）
- Produces: 固定路径的参考仓库、Python 环境、权重文件、SemanticKITTI seq 08 的 000000–000002 帧（`velodyne/*.bin`、`voxels/*.bin`、`voxels/*.label`、`voxels/*.invalid`、`voxels/*.occluded` 按上游需要）

- [ ] **Step 1: 写资产检查脚本**

`tools/occrwkv_reference/verify_assets.py` 检查（全部通过返回 0，否则打印缺失项并返回 1）：
- `build/occrwkv_ref/OccRWKV` 存在且 `git rev-parse HEAD == dc769eec3157dffdffe278a1f66527fac3a321c9`；
- `build/occrwkv_ref/venv/bin/python` 存在；
- `build/occrwkv_assets/weights/occrwkv.pth` 存在且 `torch.load` 成功；
- 对 `000000`、`000001`、`000002`：`build/occrwkv_assets/SemanticKITTI/dataset/sequences/08/velodyne/{frame}.bin`、`.../voxels/{frame}.bin`、`.../voxels/{frame}.label`、`.../voxels/{frame}.invalid` 存在且非空；
- `/usr/src/tensorrt/bin/trtexec` 或 `$TRTEXEC` 可执行；`nvidia-smi` 可运行。

- [ ] **Step 2: 运行检查脚本确认失败**

Run: `python3 tools/occrwkv_reference/verify_assets.py`
Expected: 退出码 1，报告资产/环境缺失。

- [ ] **Step 3: 实现 `setup_reference.sh` 并准备资产**

脚本步骤：
1. `git clone https://github.com/jmwang0117/OccRWKV.git build/occrwkv_ref/OccRWKV`，`git checkout dc769eec3157dffdffe278a1f66527fac3a321c9`；若已存在则校验 HEAD。
2. 建 venv：`python3 -m venv --system-site-packages build/occrwkv_ref/venv`，安装上游依赖；若 RTX 5060/sm_120 上 PyTorch 2.1 + spconv cu120 不可运行，允许升级到兼容的 PyTorch/spconv/CUDA（或退回 CPU 参考执行），并把实际版本写入 `build/occrwkv_ref/env_versions.txt`。
3. 将 `build/occrwkv_ref/OccRWKV/networks/vrwkv.py` 中硬编码的 `/home/jmwang/OccRWKV/networks/cuda/...` 路径改为脚本内 `$OCCRWKV_ROOT/networks/cuda/...`（仅路径适配，不改数值逻辑），记录 patch 到 `env_versions.txt`。
4. 从 README 的 OneDrive 链接下载官方预训练权重到 `build/occrwkv_assets/weights/occrwkv.pth`（下载失败时允许人工放入该路径并在脚本中校验）。
5. 从 SemanticKITTI 官方渠道下载 seq 08 所需文件，放到上述子集路径；只需保留 000000–000002 帧。

- [ ] **Step 4: 验证环境与工具链**

Run: `python3 tools/occrwkv_reference/verify_assets.py`
Expected: 退出码 0。
另外确认现有构建目录可配置/编译一个最小 CUDA 测试目标（若 `sm_120` 与当前 CUDA 12.6/arch 86 组合无法执行新 kernel，先记录并在 Task 4 的 CMake 配置中统一目标架构/PTX 策略）。

- [ ] **Step 5: Commit**

```bash
git add tools/occrwkv_reference/verify_assets.py tools/occrwkv_reference/setup_reference.sh
git commit -m "chore: 准备 OccRWKV 参考环境与资产脚本"
```

---

### Task 2: Golden fixtures 导出

**Files:**
- Create: `tools/occrwkv_reference/export_fixtures.py`
- Create: `tools/occrwkv_reference/verify_fixtures.py`
- Generated (gitignored): `build/occrwkv_assets/fixtures/...`
- Test: `tools/occrwkv_reference/verify_fixtures.py`

**Interfaces:**
- Consumes: Task 1 的参考环境、权重、数据集。
- Produces: 以下固定路径的原始二进制夹具与 `meta.json`（所有 `.bin` 为 contiguous 小端，shape 见 `meta.json`）：
  - `fixtures/frame_000000|frame_000001|frame_000002/`：
    - `points.bin` float32 `[N,4]`（按上游 `get_mask(points, LIMS)` 过滤后的点）
    - `occupancy.bin` uint8 `[256,256,32]`（上游 dataset 的 `occupancy` 展平，x,y,z C-order）
    - `vfe_features.bin` float32 `[M,32]`
    - `vfe_coords.bin` int32 `[M,3]`（preprocess `coord_ind[:,1:]` 的 x,y,z，字典序）
    - `bev_dense.bin` float32（上游 `sem_branch.bev_projection(vw_feature,...)` 输出展平）
    - `sem_bev_0.bin` / `sem_bev_1.bin` / `sem_bev_2.bin` float32（上游 `sem_branch` 返回的 3 个 `mss_bev_dense` 展平）
    - `pred_argmax.bin` uint8 `[256,256,32]`（上游 `scores['pred_semantic_1_1']` argmax，0..19，x,y,z C-order）
    - `target_labels.bin` uint8 `[256,256,32]`（上游 `get_target(example)['1_1']`，0..19 或 255）
    - `dense_inputs/`：`occupancy_input.bin` float32 `[1,1,32,256,256]`、`bev_dense_input.bin` float32 `[1,32,256,256]`、`sem_bev_0_input.bin` `[1,64,128,128]`、`sem_bev_1_input.bin` `[1,128,64,64]`、`sem_bev_2_input.bin` `[1,256,32,32]`（上游 `DenseHead` 实际接收的 contiguous 张量）
    - `meta.json`：`num_points`、`num_voxels`、各张量 shape、`reference_miou`（按上游 `utils/metrics.py` 在 target!=255 上计算，语义 mIoU 为类 1..19 平均）
  - `fixtures/op_wkv/`：`w.bin`、`u.bin`、`k.bin`、`v.bin`、`y.bin`、`meta.json`（`B=1,T=1024,C=64`，用上游 `RUN_CUDA`/`WKV` 产生）
  - `fixtures/op_wkv_large/`：同上，`B=1,T=16384,C=64`
  - `fixtures/op_sparse_ops/`：`coords.bin` int32 `[K,3]`（含重复/乱序）、`unique_coords.bin` int32 `[U,3]`、`unique_inverse.bin` int32 `[K]`、`src.bin` float32 `[K,C]`、`idx.bin` int32 `[K]`、`max.bin` float32 `[U,C]`、`mean.bin` float32 `[U,C]`、`gather.bin` float32 `[K,C]`、`meta.json`
  - `fixtures/op_sparseconv_k1/` 与 `op_sparseconv_k3/`：`features.bin` float32 `[M,Cin]`、`coords.bin` int32 `[M,3]`、`weight.bin` float32（上游 `SubMConv3d.weight` contiguous 展平）、`bias.bin`（无 bias 时为空文件）、`out_features.bin` float32 `[M,Cout]`、`out_coords.bin` int32 `[M,3]`、`meta.json`
  - `fixtures/op_rwkv_block/`：`x.bin` float32 `[1,T,C]`、`y.bin` float32 `[1,T,C]`、`meta.json`（含 `prefix` = 如 `com_branch.rwkv_block3` 的实际权重前缀、`B,T,C`）

- [ ] **Step 1: 写夹具验证脚本**

`tools/occrwkv_reference/verify_fixtures.py` 读取 `build/occrwkv_assets/fixtures/`，校验所有上述文件存在、字节数与 `meta.json` 中 shape 一致、`pred_argmax` 值域 0..19、`vfe_coords` 字典序、`target_labels` 值域为 0..19/255、`reference_miou` 为有限数。

- [ ] **Step 2: 运行验证脚本确认失败**

Run: `python3 tools/occrwkv_reference/verify_fixtures.py`
Expected: 退出码 1，报告夹具缺失。

- [ ] **Step 3: 实现 `export_fixtures.py` 并生成夹具**

用 Task 1 的 venv 执行上游模型（`phase='test'`，加载权重，固定随机种子 0），对 3 个 frame 用 forward hooks 或直接调用子模块导出上述张量；op fixtures 用确定性 `torch.randn`（固定种子）调用上游 `WKV`/`spconv.SubMConv3d`/手写 scatter 生成。保存前统一 `.contiguous().cpu().numpy().tofile(...)`。

- [ ] **Step 4: 运行验证脚本确认通过**

Run: `build/occrwkv_ref/venv/bin/python tools/occrwkv_reference/export_fixtures.py && python3 tools/occrwkv_reference/verify_fixtures.py`
Expected: 退出码 0。

- [ ] **Step 5: Commit**

```bash
git add tools/occrwkv_reference/export_fixtures.py tools/occrwkv_reference/verify_fixtures.py
git commit -m "test: 增加 OccRWKV 参考夹具导出与校验"
```

---

### Task 3: OccupancyPacket 与 C++ 测试基础设施

**Files:**
- Modify: `include/lidar_core/core/packet.h`
- Modify: `CMakeLists.txt`（`enable_testing()`、`find_package(GTest REQUIRED)`、测试 target）
- Create: `tests/occrwkv/fixture_io.hpp`
- Test: `tests/occrwkv/test_occupancy_packet.cpp`

**Interfaces:**
- Consumes: 无
- Produces:
  - `struct OccupancyPacket`（`include/lidar_core/core/packet.h`）
  - `tests/occrwkv/fixture_io.hpp`：`std::string fixturePath(const std::string& rel)`（读环境变量 `OCCRWKV_ASSETS`，默认 `occrwkv_assets`，返回 `<root>/fixtures/<rel>`）、`std::string assetPath(const std::string& rel)`（返回 `<root>/<rel>`）、`std::vector<float> readFloatBin(path)`、`std::vector<int> readIntBin(path)`、`std::vector<uint8_t> readU8Bin(path)`、`float maxAbsDiff(a,b)`。

`packet.h` 中新增：

```cpp
class OccupancyPacket : public BasePacket {
public:
  std::shared_ptr<BasePacket> clone() const override {
    return std::make_shared<OccupancyPacket>(*this);
  }
  static constexpr int kWidth = 256;   // x
  static constexpr int kHeight = 256;  // y
  static constexpr int kDepth = 32;    // z
  static constexpr float kVoxelSize = 0.2f;
  static constexpr float kOriginX = 0.0f;
  static constexpr float kOriginY = -25.6f;
  static constexpr float kOriginZ = -2.0f;
  static size_t index(int x, int y, int z) {
    return (static_cast<size_t>(x) * kHeight + y) * kDepth + z;
  }
  std::vector<uint8_t> classes; // kWidth*kHeight*kDepth, index(x,y,z)
};
```

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_occupancy_packet.cpp`：
- `TEST(OccupancyPacket, LayoutIndexMatchesXyzOrder)`：设 `classes.assign(kWidth*kHeight*kDepth, 0)`，写 `classes[OccupancyPacket::index(10,20,5)] = 7`，断言 `(10*256+20)*32+5` 位置为 7。
- `TEST(OccupancyPacket, CloneIsDeepCopy)`：克隆后修改原 `classes`，断言克隆不变且 `frame_id`/`timestamp_ns` 保留。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_occupancy_packet -j"$(nproc)"`（先 `cmake -S . -B build` 重新生成）
Expected: 编译失败，`OccupancyPacket` 未定义。

- [ ] **Step 3: 实现并接入 CMake**

在 `CMakeLists.txt` 增加 `enable_testing()`、`find_package(GTest REQUIRED)`，添加 `add_executable(test_occupancy_packet tests/occrwkv/test_occupancy_packet.cpp)`，链接 `lidar_core` 与 `GTest::gtest_main`，`add_test(NAME occupancy_packet COMMAND test_occupancy_packet)`。实现 `fixture_io.hpp`。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_occupancy_packet -j"$(nproc)" && ./build/test_occupancy_packet`
（若 target 输出在 build 子目录，按 CMake 实际路径运行；也可用 `ctest --test-dir build -R occupancy_packet --output-on-failure`。）
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add include/lidar_core/core/packet.h CMakeLists.txt tests/occrwkv/fixture_io.hpp tests/occrwkv/test_occupancy_packet.cpp
git commit -m "feat: 新增 OccupancyPacket 与 OccRWKV 测试基础设施"
```

---

### Task 4: CUDA 设备缓冲与稀疏原语

**Files:**
- Create: `src/nodes/infer/occrwkv/device_buffer.hpp`
- Create: `src/nodes/infer/occrwkv/sparse_ops.hpp`, `src/nodes/infer/occrwkv/sparse_ops.cu`
- Modify: `CMakeLists.txt`（新增 `lidar_occrwkv` CUDA 库并链接进 `lidar_nodes`）
- Test: `tests/occrwkv/test_sparse_ops.cpp`

**Interfaces:**
- Consumes: 无
- Produces:
  - `template <typename T> class DeviceBuffer`（`device_buffer.hpp`）：`DeviceBuffer()`, `explicit DeviceBuffer(size_t n)`, 析构 `cudaFree`；禁拷贝、可移动；`T* data()`, `const T* data() const`, `size_t size() const`, `void resize(size_t n)`, `void copyFromHost(const T* src, size_t n)`, `void copyToHost(T* dst, size_t n) const`（内部用 `cudaMemcpy`，`n==0` 合法）。
  - `struct SparseFeaturesGpu { int channels = 0; int num_voxels = 0; DeviceBuffer<float> features; DeviceBuffer<int> coords; };`（`coords` 为 `num_voxels*3`，每行 `(x,y,z)`，字典序唯一）
  - `void uniqueCoords(const int* d_coords, int num, int* d_sorted_coords, int* d_out_num, int* d_inverse, cudaStream_t stream = 0);`
  - `void scatterMaxRows(const float* d_src, const int* d_idx, int num_src, int num_dst, int channels, float* d_dst, cudaStream_t stream = 0);`（内部将 `d_dst` 初始化为 `-inf`）
  - `void scatterMeanRows(const float* d_src, const int* d_idx, int num_src, int num_dst, int channels, float* d_dst, cudaStream_t stream = 0);`（内部清零后累加并除以计数）
  - `void gatherRows(const float* d_src, const int* d_idx, int num_rows, int channels, float* d_dst, cudaStream_t stream = 0);`

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_sparse_ops.cpp`：
- `TEST(SparseOps, UniqueCoordsMatchesReference)`：读 `op_sparse_ops/coords.bin`、`unique_coords.bin`、`unique_inverse.bin` 对比，验证输出计数、坐标、inverse 完全一致（包括重复和乱序）。
- `TEST(SparseOps, ScatterMaxMeanMatchReference)`：读 `src.bin`、`idx.bin`，分别在 GPU 执行 `scatterMaxRows`/`scatterMeanRows` 与 `max.bin`/`mean.bin` 比较，`maxAbsDiff <= 1e-4`。
- `TEST(SparseOps, GatherRowsMatchesReference)`。
- `TEST(SparseOps, EmptyInputIsSafe)`：`num=0` 调用 `uniqueCoords`/`scatter*`/`gatherRows` 返回安全（`d_out_num==0`，不崩溃）。
- `TEST(DeviceBuffer, CopyRoundTripAndZeroSize)`。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_sparse_ops -j"$(nproc)"`
Expected: 编译失败（头文件/库不存在）。

- [ ] **Step 3: 实现 `DeviceBuffer` 与稀疏原语**

实现 `uniqueCoords`（设备端按 `(x,y,z)` 字典序排序；输出唯一坐标与 `inverse` 映射）、`scatterMaxRows`/`scatterMeanRows`（每行按 index 归约）、`gatherRows`。在 `CMakeLists.txt` 增加 `add_library(lidar_occrwkv ...)` 包含 `sparse_ops.cu`，设置 C++/CUDA 标准与 include dirs，`target_link_libraries(lidar_nodes PRIVATE lidar_occrwkv)`。测试 target 链接 `lidar_occrwkv` 与 `GTest::gtest_main`。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_sparse_ops -j"$(nproc)" && ctest --test-dir build -R sparse_ops --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/device_buffer.hpp src/nodes/infer/occrwkv/sparse_ops.hpp src/nodes/infer/occrwkv/sparse_ops.cu CMakeLists.txt tests/occrwkv/test_sparse_ops.cpp
git commit -m "feat: 新增 OccRWKV CUDA 设备缓冲与稀疏原语"
```

---

### Task 5: 点云过滤、占用体素化与多尺度 VFE 预处理

**Files:**
- Create: `src/nodes/infer/occrwkv/preprocess.hpp`, `src/nodes/infer/occrwkv/preprocess.cu`
- Modify: `CMakeLists.txt`（`lidar_occrwkv` 加入 `preprocess.cu`）
- Test: `tests/occrwkv/test_preprocess.cpp`

**Interfaces:**
- Consumes: Task 4 的 `DeviceBuffer`、`SparseFeaturesGpu`、`uniqueCoords`、`scatterMaxRows`/`scatterMeanRows`；`include/lidar_core/core/packet.h` 的 `PointXYZI`。
- Produces:

```cpp
namespace occrwkv {
struct PreprocessOutput {
  DeviceBuffer<float> occupancy; // 256*256*32, x,y,z C-order (index = (x*256+y)*32+z), 值 0/1
  SparseFeaturesGpu vfe;         // channels=32, coords 字典序 (x,y,z)
};
bool preprocessPointCloud(const core::PointXYZI* points, int num_points,
                          PreprocessOutput& out, cudaStream_t stream = 0);
}
```

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_preprocess.cpp`：
- `TEST(Preprocess, MatchesGoldenFrame)`：读 `frame_000000/points.bin`（`N*4` float32 转 `PointXYZI`）和 `meta.json`，调用 `preprocessPointCloud`，copy 回 host：
  - `occupancy` 与 `frame_000000/occupancy.bin` 逐元素相等（0/1）；
  - `vfe.coords` 数量/顺序与 `vfe_coords.bin` 完全一致；
  - `vfe.features` 与 `vfe_features.bin` 同 shape，`maxAbsDiff <= 1e-4`。
- `TEST(Preprocess, HandlesEmptyOutOfRangeAndNaN)`：
  - `num_points=0` → occupancy 全 0、`vfe.num_voxels==0`；
  - 点全部在范围外（如 `(-1,0,0)`、`(100,0,0)`、`(0,0,-10)`）→ 全 0/空；
  - 含 `NaN`/`Inf` 坐标的点被忽略，其余正常点仍产生体素。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_preprocess -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现预处理**

严格对照上游 `networks/preprocess.py`（`PcPreprocessor`、`VFELayerMinus`、`add_pcmean_and_gridmean`、`extract_geometry_features`）与 `datasets/semantic_kitti.py`：
- 输入点使用 `(x,y,z,intensity)`；过滤非有限值与超出 `LIMS` 的点；按 `quantitize` 规则计算多尺度 `bxyz_indx`，输出二值占用体素；
- 在尺度 0.5 与 1.0 上构建 10 维特征（点坐标 + 相对体素均值 + 相对网格均值），经两个 `VFELayerMinus` Linear/weight_linear + ReLU + scatter_max + concat，再经 `aggtopmeanproj`/`aggtopproj`/`aggfusion` + scatter_max，输出目标尺度（scale 1）的 32 维特征与字典序坐标。
- 设备端分配/中间缓冲用 `DeviceBuffer`；对 `num_points <= 0` 走空输出路径。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_preprocess -j"$(nproc)" && ctest --test-dir build -R preprocess --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/preprocess.hpp src/nodes/infer/occrwkv/preprocess.cu CMakeLists.txt tests/occrwkv/test_preprocess.cpp
git commit -m "feat: 实现 OccRWKV 点云预处理与占用体素化 CUDA"
```

---

### Task 6: WKV 前向 CUDA 算子

**Files:**
- Create: `src/nodes/infer/occrwkv/wkv_kernel.hpp`, `src/nodes/infer/occrwkv/wkv_kernel.cu`
- Modify: `CMakeLists.txt`
- Test: `tests/occrwkv/test_wkv.cpp`

**Interfaces:**
- Consumes: `DeviceBuffer`
- Produces:

```cpp
namespace occrwkv {
// k,v,y: [B,T,C] contiguous; w,u: [C] (已按上游除以 T 的版本由调用方传入或内部按契约处理)
void wkvForward(const float* d_k, const float* d_v, const float* d_w, const float* d_u,
                float* d_y, int B, int T, int C, cudaStream_t stream = 0);
}
```

明确契约：`wkvForward` 直接执行上游 `networks/cuda/wkv_cuda.cu` 的 forward 公式，传入的 `w/u` 与上游 `RUN_CUDA(B,T,C,w,u,k,v)` 的 `w,u` 语义一致（调用方负责传入 `spatial_decay/T`、`spatial_first/T`）。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_wkv.cpp`：
- `TEST(Wkv, MatchesReferenceSmall)`：读 `op_wkv/` 的 `w,u,k,v,y` 与 `meta.json`（B=1,T=1024,C=64），运行 `wkvForward`，`maxAbsDiff <= 1e-3`。
- `TEST(Wkv, MatchesReferenceLarge)`：`op_wkv_large/`（T=16384，若参考环境内存受限可按 meta 记录）同样断言。
- 测试前 `cudaSetDevice(0)`，使用 `DeviceBuffer` 拷贝。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_wkv -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现 forward kernel**

移植上游 `networks/cuda/wkv_cuda.cu` 的 forward 部分（去掉 backward），按上游 `Tmax=66000` 语义处理长序列/分块，保留 fp32 累加；通过 `wkv_kernel.hpp` 暴露。注意上游编译选项 `-use_fast_math` 的影响，若数值差异超阈值优先用无 fast-math 版本对齐。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_wkv -j"$(nproc)" && ctest --test-dir build -R wkv --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/wkv_kernel.hpp src/nodes/infer/occrwkv/wkv_kernel.cu CMakeLists.txt tests/occrwkv/test_wkv.cpp
git commit -m "feat: 实现 WKV 前向 CUDA 算子"
```

---

### Task 7: 稀疏 SubMConv3d CUDA 算子

**Files:**
- Create: `src/nodes/infer/occrwkv/sparse_conv.hpp`, `src/nodes/infer/occrwkv/sparse_conv.cu`
- Modify: `CMakeLists.txt`
- Test: `tests/occrwkv/test_sparse_conv.cpp`

**Interfaces:**
- Consumes: `SparseFeaturesGpu`、`DeviceBuffer`
- Produces:

```cpp
namespace occrwkv {
// 输出与输入具有相同 coords/顺序；out.features shape [M, out_channels]
bool submanifoldConv3d(const SparseFeaturesGpu& in,
                       const float* d_weight, const float* d_bias, int out_channels,
                       int kernel_size, SparseFeaturesGpu& out, cudaStream_t stream = 0);
}
```

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_sparse_conv.cpp`：
- `TEST(SparseConv, MatchesKernel1Reference)`：读 `op_sparseconv_k1/`，调用 `submanifoldConv3d`，coords 与 `out_coords.bin` 完全一致，features `maxAbsDiff <= 1e-3`。
- `TEST(SparseConv, MatchesKernel3Reference)`：`op_sparseconv_k3/` 同样断言。
- `TEST(SparseConv, EmptyInputIsSafe)`：`in.num_voxels==0` 返回成功、`out.num_voxels==0`。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_sparse_conv -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现 SubMConv3d**

语义对齐 spconv `SubMConv3d`：仅对输入占用坐标输出，邻居偏移 `k×k×k`（以输出点为中心），缺失邻居按 0；权重布局按 fixture `meta.json` 与上游 spconv 权重 contiguous 内存布局读取（实现时先确认 `weight.shape` 并在测试中验证）；支持可选 bias。可用自定义 GEMM kernel 或 cuBLAS。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_sparse_conv -j"$(nproc)" && ctest --test-dir build -R sparse_conv --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/sparse_conv.hpp src/nodes/infer/occrwkv/sparse_conv.cu CMakeLists.txt tests/occrwkv/test_sparse_conv.cpp
git commit -m "feat: 实现稀疏 SubMConv3d CUDA 算子"
```

---

### Task 8: 权重文件格式与 WeightStore

**Files:**
- Create: `tools/occrwkv_export.py`（先实现 `--weights` 导出子命令）
- Create: `src/nodes/infer/occrwkv/weights.hpp`, `src/nodes/infer/occrwkv/weights.cpp`
- Modify: `CMakeLists.txt`（`lidar_occrwkv` 加入 `weights.cpp`）
- Test: `tests/occrwkv/test_weights.cpp`
- Generated: `build/occrwkv_assets/export/occrwkv_weights.bin`

**Interfaces:**
- Consumes: Task 1 参考环境与权重文件。
- Produces:
  - 二进制格式（小端紧密排列）：magic `"OCCW"`（4 bytes）+ `uint32 version=1` + `uint32 num_tensors`；每个 tensor：`uint32 name_len` + UTF-8 name + `uint32 ndim` + `ndim*uint32 dims` + `uint64 numel` + `numel*float32`。
  - `class WeightStore`（单例 `static WeightStore& global()`）：`bool load(const std::string& path)`（坏 magic/magic 版本/截断/重复名返回 false）、`bool has(const std::string& name) const`、`const float* getDevicePtr(const std::string& name) const`、`std::vector<int> shape(const std::string& name) const`、`int64_t numel(const std::string& name) const`。
  - `tools/occrwkv_export.py --weights <occrwkv.pth> --out <occrwkv_weights.bin>`：导出加载后模型 `named_parameters()` 与 `named_buffers()` 中全部浮点张量，key 保持 PyTorch 模块名（如 `sem_branch.rwkv_block1.ln1.weight`、`com_branch.rwkv_block3...`）。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_weights.cpp`：
- `TEST(WeightStore, LoadsTinyFileRoundTrip)`：在临时目录按上述格式写入 2 个 tensor（如 `a` shape [2,3]、`b` shape [4]）并断言 `has/getDevicePtr/shape/numel` 正确；
- `TEST(WeightStore, RejectsBadFiles)`：错误 magic、截断文件、重复名返回 `false`；
- `TEST(WeightStore, LoadsRealWeights)`：若 `assetPath("export/occrwkv_weights.bin")` 存在，断言含 `sem_branch.rwkv_block1.ln1.weight`（shape `[64]`）且 `com_branch.rwkv_block3.ln1.weight` 等关键 key；否则测试失败并提示先运行导出脚本。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_weights -j"$(nproc)"`
Expected: 编译失败或测试失败（文件不存在）。

- [ ] **Step 3: 实现导出与加载**

实现 Python `--weights` 子命令（使用 `build/occrwkv_ref/venv/bin/python` 运行，加载 Task 1 权重并调用上游模型构建/加载函数后遍历 `named_parameters()`/`named_buffers()`）；实现 C++ `WeightStore` 读取格式并上传至 GPU 缓存 `DeviceBuffer<float>`。

- [ ] **Step 4: 生成权重并运行测试通过**

Run:
```bash
build/occrwkv_ref/venv/bin/python tools/occrwkv_export.py \
  --weights build/occrwkv_assets/weights/occrwkv.pth \
  --out build/occrwkv_assets/export/occrwkv_weights.bin
cmake --build build --target test_weights -j"$(nproc)" && ctest --test-dir build -R weights --output-on-failure
```
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add tools/occrwkv_export.py src/nodes/infer/occrwkv/weights.hpp src/nodes/infer/occrwkv/weights.cpp CMakeLists.txt tests/occrwkv/test_weights.cpp
git commit -m "feat: 新增 OccRWKV 权重导出与 WeightStore 加载"
```

---

### Task 9: 原生 RWKV Block 实现

**Files:**
- Create: `src/nodes/infer/occrwkv/rwkv_block.hpp`, `src/nodes/infer/occrwkv/rwkv_block.cu`
- Modify: `CMakeLists.txt`
- Test: `tests/occrwkv/test_rwkv_block.cpp`

**Interfaces:**
- Consumes: `DeviceBuffer`, `wkvForward`, `WeightStore`
- Produces:

```cpp
namespace occrwkv {
// 输入/输出 x,y: [B,T,C] contiguous；weights prefix 对应上游 Block 参数前缀
bool rwkvBlockForward(const float* d_x, int B, int T, int C,
                      const WeightStore& weights, const std::string& prefix,
                      float* d_y, cudaStream_t stream = 0);
}
```

实现语义对齐上游 `networks/vrwkv.py` 的 `Block.forward`（推理态：`with_cp` 不启用、`post_norm=false`、`layer_scale=false`、`key_norm=None`、`layer_id=0` 故先做 `ln0`；包含 `VRWKV_SpatialMix` 的 `q_shift`、`spatial_mix_k/v/r`、`key/value/receptance` Linear、sigmoid、`RUN_CUDA`（传入 `spatial_decay/T` 与 `spatial_first/T`）、`output` Linear，以及 `VRWKV_ChannelMix` 的 `q_shift`、`spatial_mix_k/r`、`key` Linear + square(relu) + `value` Linear + sigmoid(receptance)）。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_rwkv_block.cpp`：
- 读 `op_rwkv_block/meta.json` 的 `prefix,B,T,C`，加载 `assetPath("export/occrwkv_weights.bin")`，输入 `x.bin`，运行 `rwkvBlockForward`，输出与 `y.bin` 比较 `maxAbsDiff <= 1e-3`。
- `TEST(RwkvBlock, MissingPrefixFails)`：不存在的 prefix 返回 false。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_rwkv_block -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现 Block 及其所需 LayerNorm/Linear/Shift 辅助 kernel**

按上游 `vrwkv.py` 逐层实现（Linear 可用 cuBLAS 或自定义 GEMM；LayerNorm 在最后一维；q_shift 按 `channel_gamma=1/4, shift_pixel=1` 实现）；所有参数按 WeightStore key 取名（`prefix + ".ln1.weight"` 等，具体后缀以实际上游 state_dict 为准并从导出的 weights 文件核对）。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_rwkv_block -j"$(nproc)" && ctest --test-dir build -R rwkv_block --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/rwkv_block.hpp src/nodes/infer/occrwkv/rwkv_block.cu CMakeLists.txt tests/occrwkv/test_rwkv_block.cpp
git commit -m "feat: 实现原生 OccRWKV Block CUDA/C++"
```

---

### Task 10: 原生 SemanticBranch 实现

**Files:**
- Create: `src/nodes/infer/occrwkv/semantic_branch.hpp`, `src/nodes/infer/occrwkv/semantic_branch.cpp`（orchestration）, `src/nodes/infer/occrwkv/semantic_branch.cu`（SFE/SGFE/BEV 投影 kernels）
- Modify: `CMakeLists.txt`
- Test: `tests/occrwkv/test_semantic_branch.cpp`

**Interfaces:**
- Consumes: `SparseFeaturesGpu`、`DeviceBuffer`、`sparse_conv`、`sparse_ops`、`rwkvBlockForward`、`WeightStore`
- Produces:

```cpp
namespace occrwkv {
struct SemanticOutputs {
  DeviceBuffer<float> bev_dense;   // 形状与 frame meta.json 的 bev_dense 一致
  DeviceBuffer<float> sem_bev[3];  // 依次对应 sem_bev_0/1/2
  int sem_shape[3][4];             // [W,H,D?] 以 meta.json 记录的实际 shape 为准
};
bool semanticBranchForward(const SparseFeaturesGpu& vfe,
                           const WeightStore& weights,
                           SemanticOutputs& out, cudaStream_t stream = 0);
}
```

实现语义对齐上游 `networks/semantic_segmentation.py` 与 `networks/occrwkv.py` 中 `sem_branch` 部分：初始 `bev_projection(vw_feature, coord, sizes, batch)`；`SFE`（`BasicBlock`: 1×1 与 3×3 SubMConv3d + BatchNorm1d + LeakyReLU(0.1) + residual sum）、`SGFE`（feature_reduce、4 尺度 coord 下采样 scatter_mean、fc_list/fcs/scale_selection/fc/out_fc/linear_output、按 output_scale 的 unique/scatter_max 投影）、3 个 RVWKV Block、以及 3 个 `bev_projection` 稠密化。权重 key 使用上游 `sem_branch.*` 原名。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_semantic_branch.cpp`：
- `TEST(SemanticBranch, MatchesGoldenFrameStages)`：读 `frame_000000/vfe_features.bin` 与 `vfe_coords.bin` 构造 `SparseFeaturesGpu`，加载权重，调用 `semanticBranchForward`，将 `bev_dense`、`sem_bev[0..2]` copy 回 host 与对应 fixture 比较，断言元素数一致且 `maxAbsDiff <= 1e-2 * max(1, maxAbs(reference))`。
- `TEST(SemanticBranch, EmptyInputProducesZeros)`：`num_voxels==0` 时调用成功且所有输出为 0（无 NaN）。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_semantic_branch -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现 SemanticBranch**

补齐所需 Linear/BatchNorm1d/LeakyReLU/sigmoid/cat/sum 等 kernel 与 `SGFE` 逻辑（可复用 `uniqueCoords`/`scatter*`/`gatherRows`）；按上游张量形状/坐标顺序逐步对齐 fixture；先实现并验证 `bev_projection` 与单层 `BasicBlock` 的中间一致性（可临时增加调试输出，最终保持测试仅断言四组输出）。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_semantic_branch -j"$(nproc)" && ctest --test-dir build -R semantic_branch --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/semantic_branch.hpp src/nodes/infer/occrwkv/semantic_branch.cpp src/nodes/infer/occrwkv/semantic_branch.cu CMakeLists.txt tests/occrwkv/test_semantic_branch.cpp
git commit -m "feat: 实现原生 OccRWKV SemanticBranch"
```

---

### Task 11: DenseHead ONNX 导出

**Files:**
- Modify: `tools/occrwkv_export.py`（新增 `--onnx <out.onnx>` 子命令/参数）
- Create: `tools/occrwkv_reference/verify_onnx.py`
- Generated: `build/occrwkv_assets/export/dense_head.onnx`
- Test: `tools/occrwkv_reference/verify_onnx.py`

**Interfaces:**
- Consumes: Task 1 参考环境/权重、Task 8 权重文件格式。
- Produces: ONNX 图（opset 17，无动态轴，batch=1）：
  - 输入 float32：`occupancy` `[1,1,32,256,256]`、`bev_dense` `[1,32,256,256]`、`sem_bev_0` `[1,64,128,128]`、`sem_bev_1` `[1,128,64,64]`、`sem_bev_2` `[1,256,32,32]`
  - 输出 float32：`logits` `[1,20,256,256,32]`（与上游 `pred_semantic_1_1` 同布局）
  - 自定义节点 domain `occrwkv`、op `RWKVBlock`，恰好 11 个（`com_branch.*` 3 个 + `bev_model.*` 8 个），每个节点 1 个输入 1 个输出，字符串属性 `prefix` 为对应上游模块前缀（如 `com_branch.rwkv_block3`）；非 RWKV 权重全部作为 ONNX initializer 内嵌。

- [ ] **Step 1: 写验证脚本并确认失败**

`tools/occrwkv_reference/verify_onnx.py`（使用参考 venv 的 `onnx`）：
- 文件存在且 `onnx.checker.check_model` 通过；
- 输入/输出名称与维度与上述契约一致；
- `RWKVBlock` 节点数量为 11，且所有该节点都有非空 `prefix` 属性。

Run: `build/occrwkv_ref/venv/bin/python tools/occrwkv_reference/verify_onnx.py`
Expected: 退出码 1（文件不存在）。

- [ ] **Step 2: 实现 ONNX 导出**

在 `tools/occrwkv_export.py` 中构建 `DenseHeadWrapper`（复用加载后的上游 `model.com_branch` 与 `model.bev_model` 模块和权重）：将每个 `RWKVBlock` 实例替换为发出 `torch.ops`/自定义符号调用的导出替身（仅输入 `x`，输出 `y`，携带 `prefix` 属性），`forward(occupancy, bev_dense, sem_bev_0, sem_bev_1, sem_bev_2)` 调用上游 CompletionBranch + BEVUNet 逻辑并输出 `logits`（补齐上游 forward 中 `occupancy` 的 reshape/permute 与 `x.view/permute` 逻辑；输入顺序/形状按 Interfaces）。

- [ ] **Step 3: 运行验证脚本确认通过**

Run: `build/occrwkv_ref/venv/bin/python tools/occrwkv_export.py --weights build/occrwkv_assets/weights/occrwkv.pth --onnx build/occrwkv_assets/export/dense_head.onnx && build/occrwkv_ref/venv/bin/python tools/occrwkv_reference/verify_onnx.py`
Expected: 退出码 0。

- [ ] **Step 4: Commit**

```bash
git add tools/occrwkv_export.py tools/occrwkv_reference/verify_onnx.py
git commit -m "feat: 导出 OccRWKV DenseHead ONNX"
```

---

### Task 12: RWKVBlock TensorRT 插件与 DenseHead 引擎构建

**Files:**
- Create: `src/nodes/infer/occrwkv/plugins.hpp`, `src/nodes/infer/occrwkv/plugins.cpp`
- Create: `tools/occrwkv_reference/make_plugin_test_onnx.py`
- Create: `tools/build_occrwkv_dense_engine.sh`
- Modify: `CMakeLists.txt`（新增 `occrwkv_plugins` SHARED 库；`lidar_nodes` 链接它；测试 target）
- Test: `tests/occrwkv/test_rwkv_plugin.cpp`, `tests/occrwkv/test_dense_engine.cpp`

**Interfaces:**
- Consumes: Task 9 `rwkvBlockForward`、Task 8 `WeightStore`、Task 11 `dense_head.onnx`、Task 3 `fixture_io.hpp`
- Produces:
  - 插件库 `build/liboccrwkv_plugins.so` 注册 `occrwkv::RWKVBlock` TRT 插件（creator + 静态 `REGISTER_TENSORRT_PLUGIN`；同时导出 `void ensureOccRWKVPluginsLoaded();` 供应用强制链接调用）。
  - 插件输入 `x` `[B,T,C]`（或 `[1,T,C]`），输出同形状；`prefix` 为插件字符串配置；`enqueue` 时调用 `rwkvBlockForward(x, B, T, C, WeightStore::global(), prefix, y, stream)`。插件支持 `IPluginV2DynamicExt` 的形状推断/配置。
  - `tools/build_occrwkv_dense_engine.sh`：调用 `/usr/src/tensorrt/bin/trtexec`（尊重 `$TRTEXEC`）以 `--onnx=build/occrwkv_assets/export/dense_head.onnx --plugins=build/liboccrwkv_plugins.so --saveEngine=build/occrwkv_assets/export/dense_head.engine` 构建 FP32 引擎（若 Task 16 需要可另加 `--fp16` 变体）。
  - 测试辅助 ONNX：`make_plugin_test_onnx.py` 生成 `build/occrwkv_assets/export/test_rwkv_plugin.onnx`，含单个 `occrwkv::RWKVBlock` 节点，输入输出形状取 `op_rwkv_block/meta.json`。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_rwkv_plugin.cpp`：
- 生成/确认 `test_rwkv_plugin.onnx` 存在；
- 加载 `WeightStore::global().load(assetPath("export/occrwkv_weights.bin"))`，用 `nvonnxparser` + TensorRT builder 构建/反序列化该小引擎（link `nvinfer`/`nvonnxparser`/cudart），分配输入/输出，执行后与 `op_rwkv_block/y.bin` 比较 `maxAbsDiff <= 1e-3`；
- `TEST(RwkvPlugin, MissingWeightsFailsClearly)`：不加载权重时执行返回错误/空输出，不崩溃。

`tests/occrwkv/test_dense_engine.cpp`：
- 加载 `assetPath("export/dense_head.engine")`，用 `frame_000000/dense_inputs/*.bin` 作为输入，执行 dense engine，对输出 `[1,20,256,256,32]` 做 argmax，与 `pred_argmax.bin` 比较一致率 ≥ 99.9%。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_rwkv_plugin test_dense_engine -j"$(nproc)"`
Expected: 编译失败或测试失败（插件/引擎不存在）。

- [ ] **Step 3: 实现插件并构建引擎**

实现插件类（`initialize`/`getOutputDimensions`/`supportsFormatCombination`/`enqueue`/`clone`/序列化/反序列化；fp32 输入输出），creator 注册名 `occrwkv::RWKVBlock`；构建 `liboccrwkv_plugins.so`；运行 `tools/build_occrwkv_dense_engine.sh` 生成 `dense_head.engine`。测试内使用 `TensorRT` C++ API 时可直接包含 `<NvInfer.h>`、`<NvOnnxParser.h>`；可复用 `src/nodes/infer/common/tensorrt.cpp` 的加载封装，但插件注册需调用 `ensureOccRWKVPluginsLoaded()`。

- [ ] **Step 4: 运行测试通过**

Run:
```bash
cmake --build build --target test_rwkv_plugin test_dense_engine occrwkv_plugins -j"$(nproc)"
build/occrwkv_ref/venv/bin/python tools/occrwkv_reference/make_plugin_test_onnx.py
bash tools/build_occrwkv_dense_engine.sh
ctest --test-dir build -R "rwkv_plugin|dense_engine" --output-on-failure
```
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/plugins.hpp src/nodes/infer/occrwkv/plugins.cpp tools/occrwkv_reference/make_plugin_test_onnx.py tools/build_occrwkv_dense_engine.sh CMakeLists.txt tests/occrwkv/test_rwkv_plugin.cpp tests/occrwkv/test_dense_engine.cpp
git commit -m "feat: 实现 RWKVBlock TRT 插件与 DenseHead 引擎构建"
```

---

### Task 13: OccRWKVEngine 高层引擎与全链路 parity

**Files:**
- Create: `src/nodes/infer/occrwkv/occrwkv_engine.hpp`, `src/nodes/infer/occrwkv/occrwkv_engine.cpp`, `src/nodes/infer/occrwkv/occrwkv_engine_kernels.cu`（如 argmax kernel）
- Modify: `CMakeLists.txt`
- Test: `tests/occrwkv/test_occrwkv_engine.cpp`

**Interfaces:**
- Consumes: `preprocessPointCloud`、`semanticBranchForward`、`WeightStore`、`dense_head.engine`、`TensorRT::load`（`src/nodes/infer/common/tensorrt.hpp`）、`OccupancyPacket`
- Produces:

```cpp
namespace occrwkv {
struct OccRWKVConfig {
  std::string dense_engine_path;
  std::string weights_path;
};
struct OccRWKVProfile {
  float preprocess_ms = 0, semantic_ms = 0, dense_ms = 0, argmax_ms = 0, total_ms = 0;
};
class OccRWKVEngine {
 public:
  explicit OccRWKVEngine(const OccRWKVConfig& config);
  ~OccRWKVEngine();
  bool init();
  bool infer(const core::PointXYZI* points, int num_points,
             uint64_t frame_id, uint64_t timestamp_ns,
             core::OccupancyPacket& out, OccRWKVProfile* profile = nullptr);
  void shutdown();
};
}
```

`infer` 步骤：预处理 → `SemanticBranch` → 将预处理 occupancy（x,y,z→`[1,1,32,256,256]` z,y,x 布局）与 semantic 输出（bev_dense/sem_bev_0..2）填入 TRT 输入绑定 → DenseHead 前向得 `logits [1,20,256,256,32]` → CUDA argmax 为 uint8 类别（0..19）→ copy 到 `OccupancyPacket::classes`（x,y,z C-order），`frame_id/timestamp_ns` 写入。mIoU/一致率按 Global Constraints。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_occrwkv_engine.cpp`：
- `TEST(OccRWKVEngine, MatchesGoldenFrames)`：对 `frame_000000/1/2` 逐帧读取 `points.bin` 与 `meta.json`，`init()` 后 `infer()`，断言：
  - 输出 `classes.size()==256*256*32`；
  - 与 `pred_argmax.bin` 逐体素一致率 ≥ 0.99；
  - 按上游协议计算 mIoU（仅计入 target!=255 的体素，混淆矩阵 20 类，类 1..19 的 IoU 平均，带 `+1e-15` 分母）且 `ours_miou >= meta["reference_miou"] - 0.2`。
- `TEST(OccRWKVEngine, MissingAssetsFailInit)`：不存在的 engine/weights 路径 `init()` 返回 false 且无崩溃。
- `TEST(OccRWKVEngine, RepeatedInferIsStable)`：同一帧连续 `infer()` 3 次输出完全相同。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_occrwkv_engine -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现 OccRWKVEngine**

串联已有组件；管理 GPU 缓冲与 TRT bindings（复用 `src/nodes/infer/common/tensorrt.cpp` 的 `TensorRT::load`/`Engine`，按其 API 按输入/输出名查找 index 与 `forward`），`init()` 中先 `WeightStore::global().load(config_.weights_path)`、`ensureOccRWKVPluginsLoaded()` 再加载 engine；在 `infer(..., profile)` 中用 CUDA events 记录各阶段耗时；确保 `shutdown()` 释放缓冲且析构安全；实现 argmax CUDA kernel。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_occrwkv_engine -j"$(nproc)" && ctest --test-dir build -R occrwkv_engine --output-on-failure`
Expected: PASS（3 帧一致率/mIoU 达标）。

- [ ] **Step 5: Commit**

```bash
git add src/nodes/infer/occrwkv/occrwkv_engine.hpp src/nodes/infer/occrwkv/occrwkv_engine.cpp src/nodes/infer/occrwkv/occrwkv_engine_kernels.cu CMakeLists.txt tests/occrwkv/test_occrwkv_engine.cpp
git commit -m "feat: 实现 OccRWKVEngine 并验证全链路精度 parity"
```

---

### Task 14: `occupancy_infer` 节点与参数分发

**Files:**
- Modify: `include/lidar_core/nodes/i_infer_node.h`（新增 `virtual void setParams(const nlohmann::json& params) {}`，包含 `<nlohmann/json.hpp>`）
- Modify: `src/core/pipeline_manager.cpp`（在 `infer` 分支调用 `infer_node->setParams(params)` 后再 `setModelParams`/`loadModel`）
- Create: `src/nodes/infer/occupancy_infer_node.h`, `src/nodes/infer/occupancy_infer_node.cpp`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入新节点源文件）
- Test: `tests/occrwkv/test_occupancy_infer_node.cpp`

**Interfaces:**
- Consumes: `OccRWKVEngine`、`OccupancyPacket`、`PointCloudPacket`、`IInferNode`、`REGISTER_NODE`
- Produces:
  - `class OccupancyInferNode : public IInferNode`，注册名 `occupancy_infer`；`setParams(json)` 读取 `weights_path`（必填）与 `model_path`（通用流程由 `setModelParams` 传入）；`loadModel` 用 `OccRWKVConfig{model_path_, weights_path_}` 初始化引擎；`pushData` 接受 `PointCloudPacket`，调用 `engine_->infer(...)`，构造 `OccupancyPacket` 并 `broadcast`；类型不符日志报错并返回；`start/stop` 管理运行状态并 `shutdown`。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_occupancy_infer_node.cpp`：
- `TEST(OccupancyInferNode, ProducesMatchingOccupancyPacket)`：构造节点，`setParams({{"weights_path", assetPath("export/occrwkv_weights.bin")}})`，`setModelParams(assetPath("export/dense_head.engine"), 0.1f, 0.01f)`，`loadModel` 返回 true；`start()`；用 `frame_000000/points.bin` 构造 `PointCloudPacket` 并挂一个测试下游捕获节点，`pushData` 后断言收到 `OccupancyPacket`、`classes.size()==256*256*32`、与 `pred_argmax.bin` 一致率 ≥ 0.99、`frame_id/timestamp_ns` 透传。
- `TEST(OccupancyInferNode, MissingEngineFailsLoad)`：不存在 engine 路径 `loadModel` 返回 false。
- `TEST(OccupancyInferNode, InvalidPacketTypeDoesNotCrash)`：先 start 正常引擎，推送非 `PointCloudPacket`（如 `DetectionPacket`），不崩溃且不向下游发送占用包。
- `TEST(OccupancyInferNode, ZeroPointFrameProducesEmptyGrid)`：`PointCloudPacket` 点数 0 时输出全 0 类别栅格（或按引擎约定合法结果），不崩溃。

- [ ] **Step 2: 运行确认失败**

Run: `cmake --build build --target test_occupancy_infer_node -j"$(nproc)"`
Expected: 编译失败。

- [ ] **Step 3: 实现节点与接口修改**

实现节点；在 `pipeline_manager.cpp` 的 `type.find("infer")` 分支中调用 `infer_node->setParams(params)`（放在 `setModelParams` 前或后均可，只需在 `loadModel` 前）；确保 `DetectionInferNode` 不受默认空实现影响。

- [ ] **Step 4: 运行测试通过**

Run: `cmake --build build --target test_occupancy_infer_node -j"$(nproc)" && ctest --test-dir build -R occupancy_infer_node --output-on-failure`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add include/lidar_core/nodes/i_infer_node.h src/core/pipeline_manager.cpp src/nodes/infer/occupancy_infer_node.h src/nodes/infer/occupancy_infer_node.cpp CMakeLists.txt tests/occrwkv/test_occupancy_infer_node.cpp
git commit -m "feat: 新增 occupancy_infer 节点并接入参数分发"
```

---

### Task 15: 占用可视化节点、Pipeline 配置与集成脚本

**Files:**
- Create: `src/nodes/output/occupancy_visualizer_node.h`, `src/nodes/output/occupancy_visualizer_node.cpp`
- Create: `config/pipeline_occrwkv.json`
- Create: `tests/verify_occrwkv_files.sh`
- Modify: `CMakeLists.txt`（`lidar_nodes` 加入可视化节点源文件；新增测试 target）
- Test: `tests/occrwkv/test_occupancy_visualizer.cpp`, `tests/verify_occrwkv_files.sh`

**Interfaces:**
- Consumes: `OccupancyPacket`、`IOutputNode`、OpenCV、`REGISTER_NODE`
- Produces:
  - `OccupancyVisualizerNode`，注册名 `occupancy_visualizer`；`setOutputDir`/`setOutputType`/`getOutputDir`；`setOutputType` 语义沿用现有 visualizer（`file`→不弹窗、`window`/`display`/`both`→弹窗、未配置时按 `DISPLAY`）；`pushData` 接收 `OccupancyPacket`，在 `output_dir` 非空时始终写 `occupancy_<frame_id:06>.png`，`output_dir` 空或 `show_window_` 时行为一致于现有节点（窗口可选额外显示）。
  - 渲染规则：输出 512×512 BGR PNG；对每个 `(x,y)`（x,y∈[0,255]）从 z=31 向下找第一个非 0 类别，取该类别颜色，否则黑；像素映射 `col=x*2`, `row=(255-y)*2`（2×2 块同色，公式 `col = x*2 + dx`, `row = (255-y)*2 + dy`）；类别颜色使用上游 `data/semantic-kitti.yaml` 的 `learning_map_inv` + `color_map` 对应 BGR（在 .cpp 中内嵌 20 项表，0 为黑）。
  - `config/pipeline_occrwkv.json`：节点 `source`(bin_source, `input_path: "./occrwkv_assets/SemanticKITTI/dataset/sequences/08/velodyne"`, `input_type: "bin"`) → `occupancy_infer`(`model_path: "./occrwkv_assets/export/dense_head.engine"`, `weights_path: "./occrwkv_assets/export/occrwkv_weights.bin"`) → `occupancy_vis`(occupancy_visualizer, `output_dir: "./out/occupancy"`, `output_type: "file"`)，边 source→infer、infer→vis。
  - `tests/verify_occrwkv_files.sh`：清理 `out/occupancy`，在 `build/` 下用当前 `DISPLAY` 运行 `./lidar_app --config ../config/pipeline_occrwkv.json`（超时 `timeout 120`），断言 `out/occupancy/occupancy_*.png` 数量 > 0，失败退出码非 0。

- [ ] **Step 1: 写失败测试**

`tests/occrwkv/test_occupancy_visualizer.cpp`（链接 OpenCV，定义 `WITH_OPENCV`）：
- `TEST(OccupancyVisualizer, WritesExpectedPixelAndFile)`：构造 `OccupancyPacket` 全 0，设置 `classes[index(10,20,5)] = 1`，`setOutputDir(tmpdir)`、`setOutputType("file")`、`start()`、`pushData(packet)`、`stop()`；断言 `tmpdir/occupancy_000000.png` 存在，`cv::imread` 尺寸 512×512，像素 `(col=20,row=(255-20)*2=470)` 等于类别 1 对应 BGR 颜色。
- `TEST(OccupancyVisualizer, EmptyGridWritesBlackImage)`：空栅格生成 512×512 全黑 PNG，不崩溃（覆盖 Review Focus）。

Run: `cmake --build build --target test_occupancy_visualizer -j"$(nproc)"`
Expected: 失败（节点/目标不存在）。

- [ ] **Step 2: 实现可视化节点与配置**

实现节点（含目录创建、落盘失败 warning 日志、线程安全锁、窗口显示逻辑）；在 `CMakeLists.txt` 注册测试 target（链接 `lidar_nodes`、OpenCV、GTest）并定义 `WITH_OPENCV`；写 `config/pipeline_occrwkv.json` 与 `tests/verify_occrwkv_files.sh`。

- [ ] **Step 3: 运行单元测试与集成脚本**

Run:
```bash
cmake --build build --target test_occupancy_visualizer lidar_app -j"$(nproc)"
ctest --test-dir build -R occupancy_visualizer --output-on-failure
bash tests/verify_occrwkv_files.sh
```
Expected: PASS，`out/occupancy` 有 PNG。

- [ ] **Step 4: Commit**

```bash
git add src/nodes/output/occupancy_visualizer_node.h src/nodes/output/occupancy_visualizer_node.cpp config/pipeline_occrwkv.json tests/verify_occrwkv_files.sh CMakeLists.txt tests/occrwkv/test_occupancy_visualizer.cpp
git commit -m "feat: 新增占用可视化节点与 OccRWKV pipeline 配置"
```

---

### Task 16: 性能基准与最终验收

**Files:**
- Create: `tools/benchmark_occrwkv.cpp`
- Create: `tests/verify_occrwkv_acceptance.sh`
- Modify: `CMakeLists.txt`（新增 `occrwkv_benchmark` target）
- Test: `tests/verify_occrwkv_acceptance.sh`

**Interfaces:**
- Consumes: `OccRWKVEngine`、`OccRWKVProfile`、fixtures、所有测试配置。
- Produces: `build/occrwkv_benchmark`：读 `OCCRWKV_ASSETS`（默认 `occrwkv_assets`），加载 `export/dense_head.engine` 与 `export/occrwkv_weights.bin`，对 `frame_000000/points.bin` warmup 3 次、计时 20 次，输出：
```
stage=preprocess ms=<avg>
stage=semantic ms=<avg>
stage=dense ms=<avg>
stage=argmax ms=<avg>
stage=total ms=<avg>
FPS: <1e3/avg_total_ms>
```
  - `tests/verify_occrwkv_acceptance.sh`：执行 `ctest --test-dir build -R "occrwkv|preprocess|wkv|sparse|weights|rwkv|semantic|dense" --output-on-failure`；运行 `build/occrwkv_benchmark` 并检查 `FPS >= ${OCCRWKV_MIN_FPS:-10}`；运行 `bash tests/verify_visualizer_files.sh`（现有检测可视化回归）与 `bash tests/verify_occrwkv_files.sh`；全部通过返回 0。

- [ ] **Step 1: 写验收脚本**

按上述逻辑写 `tests/verify_occrwkv_acceptance.sh`；先运行确认失败（benchmark 不存在）。

- [ ] **Step 2: 实现 benchmark 并接入 CMake**

`tools/benchmark_occrwkv.cpp` 复用 Task 3 的 `fixture_io.hpp` 和 `OccRWKVEngine`，`infer(..., &profile)` 累计并打印平均耗时与 FPS；CMake target 链接 `lidar_occrwkv`/`lidar_core`/`occrwkv_plugins`/TensorRT/CUDA/OpenCV? 按实际依赖。

- [ ] **Step 3: 运行验收脚本**

Run: `bash tests/verify_occrwkv_acceptance.sh`
Expected: PASS，打印各阶段耗时与 FPS≥10。若 FPS 不足：先用 FP32/FP16 对比排查并优化（启用 `--fp16` 构建 dense engine 后重新验证 parity；消除逐层 host 同步/重复分配；复用设备缓冲）；重新运行直到通过或报告实测瓶颈与数据。

- [ ] **Step 4: 复核结果并 Commit**

Run: `git status --short`（仅应包含本任务新增/修改文件）
Commit:
```bash
git add tools/benchmark_occrwkv.cpp tests/verify_occrwkv_acceptance.sh CMakeLists.txt
git commit -m "test: 增加 OccRWKV 性能基准与最终验收脚本"
```

---

## Self-Review Notes

- **Spec coverage:** G1 纯原生节点（Task 13/14）、G2 OccupancyPacket/输入输出（Task 3/5/13/14）、G3 parity 与 mIoU 协议（Task 2/10/13）、G4 分阶段耗时/FPS（Task 12/13/16）、G5 可视化（Task 15）、G6 回归（Task 16）；定制算子清单覆盖在 Task 4-10/12；构建/导出工具在 Task 1/2/8/11/12；独立验收与非目标范围已通过 Global Constraints 固定。
- **Type consistency:** `DeviceBuffer`、`SparseFeaturesGpu`、`PreprocessOutput`、`SemanticOutputs`、`OccRWKVConfig/OccRWKVEngine/OccRWKVProfile`、`WeightStore`、fixture 路径与 `meta.json` 字段在后续任务中保持同名；`OccupancyPacket::index` 在所有相关任务一致。
- **Review Focus tests:** 空/越界/NaN（Task 5）、重复/乱序/空稀疏输入（Task 4/7/10）、缺失资产/权重错误（Task 8/9/13/14）、空栅格与 DISPLAY 落盘（Task 15）、多帧稳定与现有回归（Task 13/15/16）。
- **比例：** 本计划只固定接口、测试断言、路径与决定，不包含生产实现全文。
