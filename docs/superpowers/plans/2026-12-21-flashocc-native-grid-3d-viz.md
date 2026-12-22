# FlashOCC Native Grid + 3D Colored Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Feed FlashOCC's native `200×200×16 @ 0.4m` 80m occupancy grid through the C++ temporal map with surface-aware 6-camera coloring, and add a C++ 3D ray-cast colored occupancy renderer/MP4 while keeping all SSC-RS/default behavior unchanged.

**Architecture:** Make `OccupancyPacket` carry runtime grid metadata (defaults = existing constants), teach `TemporalOccupancyMap` to fuse arbitrary packet grids and derive its z-grid origin from the input packet `origin_z`, add optional surface-only/sky-reject coloring, and add an optional OpenCV CPU ray-cast 3D renderer to `TemporalMapVisualizerNode`. Offline converter writes native FlashOCC `.bin` files + `grid.json`, replayed by `OccupancyFileInferNode`.

**Tech Stack:** C++17, OpenCV, nlohmann/json, CMake, GoogleTest, Python 3 + numpy (offline conversion/eval only).

**Spec:** `docs/superpowers/specs/2026-12-21-flashocc-native-grid-3d-viz-design.md`

## Global Constraints

- Runtime stays pure C++/CUDA/TensorRT; no Python dependency in C++ nodes.
- Existing static `OccupancyPacket` constants and default grid layout stay: `kWidth=256, kHeight=256, kDepth=32, kVoxelSize=0.2f, kOriginX=0.0f, kOriginY=-25.6f, kOriginZ=-2.0f`.
- New behaviors default OFF: `color_surface_only=false`, `reject_sky_colors=false`, `Render3DConfig.enabled=false`.
- Keep 19 CTest targets (extend existing test files; do not add CTest executables).
- Do not modify `occupancy_costmap`, `occupancy_visualizer`, planner, SSC-RS engine/inference behavior.
- FlashOCC classes use existing `FLASHOCC_TO_PIPELINE` mapping to pipeline 20-class IDs.
- Build/test commands from repo root unless stated:
  - `cmake --build build -j$(nproc)`
  - `ctest --test-dir build --output-on-failure`
  - targeted: `./build/test_occupancy_packet`, `./build/test_temporal_occupancy_map`, `./build/test_temporal_map_nodes`, `./build/test_temporal_map_visualizer`, `./build/test_temporal_map_types`
- Branch: `feat/occupancy-multicam-color` (already has step-1 commits `d0e7054`, `93085ca`).

## Review Focus

1. Malformed/missing `grid.json`, truncated/oversized occupancy files, or non-finite grid metadata must fail safely without crashes or partial packets — covered in Task 4 tests.
2. Default SSC-RS/KITTI behavior must be unchanged when new flags are off (colors, z origin, BEV output, costmap) — covered by existing tests plus Task 2/3/5 explicit tests.
3. Non-default `origin_z` (FlashOCC `-2.84019`) and slope/z-recenter must keep cells aligned to world z — covered in Task 2 tests.
4. 3D renderer must never index out of bounds when the camera/rays start outside the map, hit boundary voxels, or see empty space — covered in Task 5 tests.
5. `InitializeAtPose` / color projection with mixed grid packet metadata or empty occupancy must not read stale/default dims — covered in Task 2 validation tests.

---

### Task 1: `OccupancyPacket` runtime grid metadata

**Files:**
- Modify: `include/lidar_core/core/packet.h`
- Test: `tests/sscrs/test_occupancy_packet.cpp`

**Interfaces:**
- Consumes: existing `OccupancyPacket` static constants `kWidth/kHeight/kDepth/kVoxelSize/kOriginX/kOriginY/kOriginZ`, static `index(x,y,z)`.
- Produces: instance fields `int width, height, depth; float voxel_size, origin_x, origin_y, origin_z;` plus `size_t cellCount() const; bool gridValid() const; size_t cellIndex(int x, int y, int z) const;`.

- [ ] **Step 1: Add failing tests in `tests/sscrs/test_occupancy_packet.cpp`**

```cpp
TEST(OccupancyPacket, RuntimeGridMetadataDefaultsAndValidation) {
    OccupancyPacket p;
    EXPECT_EQ(p.width, 256); EXPECT_EQ(p.height, 256); EXPECT_EQ(p.depth, 32);
    EXPECT_FLOAT_EQ(p.voxel_size, 0.2f);
    EXPECT_FLOAT_EQ(p.origin_x, 0.0f);
    EXPECT_FLOAT_EQ(p.origin_y, -25.6f);
    EXPECT_FLOAT_EQ(p.origin_z, -2.0f);
    EXPECT_TRUE(p.gridValid());
    EXPECT_EQ(p.cellCount(), 256u * 256u * 32u);
    EXPECT_EQ(p.cellIndex(10, 20, 5), OccupancyPacket::index(10, 20, 5));

    p.width = 200; p.height = 200; p.depth = 16; p.voxel_size = 0.4f;
    p.origin_x = -40.985793f; p.origin_y = -40.0f; p.origin_z = -2.84019f;
    EXPECT_TRUE(p.gridValid());
    EXPECT_EQ(p.cellCount(), 200u * 200u * 16u);
    EXPECT_EQ(p.cellIndex(1, 2, 3), (1u * 200u + 2u) * 16u + 3u);

    p.voxel_size = 0.0f; EXPECT_FALSE(p.gridValid());
    p.voxel_size = 0.4f; p.depth = 0; EXPECT_FALSE(p.gridValid());
    p.depth = 16; p.origin_z = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(p.gridValid());
}

TEST(OccupancyPacket, ClonePreservesRuntimeGridMetadata) {
    OccupancyPacket p;
    p.width = 4; p.height = 3; p.depth = 2; p.voxel_size = 0.5f;
    p.origin_x = -1.0f; p.origin_y = 2.0f; p.origin_z = 0.25f;
    p.classes.assign(p.cellCount(), 0);
    p.classes[p.cellIndex(3, 2, 1)] = 7;
    auto cloned = std::dynamic_pointer_cast<OccupancyPacket>(p.clone());
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->width, 4); EXPECT_EQ(cloned->height, 3); EXPECT_EQ(cloned->depth, 2);
    EXPECT_FLOAT_EQ(cloned->voxel_size, 0.5f);
    EXPECT_FLOAT_EQ(cloned->origin_x, -1.0f);
    EXPECT_FLOAT_EQ(cloned->origin_y, 2.0f);
    EXPECT_FLOAT_EQ(cloned->origin_z, 0.25f);
    EXPECT_EQ(cloned->classes[cloned->cellIndex(3, 2, 1)], 7);
}
```

- [ ] **Step 2: Build and verify failure**

Run: `cmake --build build --target test_occupancy_packet -j$(nproc)`
Expected: compile error `OccupancyPacket has no member named width` (or equivalent).

- [ ] **Step 3: Implement metadata in `OccupancyPacket`**

Add `#include <cmath>` if needed. Keep static constants and `static size_t index(int,int,int)`. Add fields with defaults equal to constants and methods:

```cpp
size_t cellCount() const {
    if (width <= 0 || height <= 0 || depth <= 0) return 0;
    return static_cast<size_t>(width) * static_cast<size_t>(height) *
           static_cast<size_t>(depth);
}
bool gridValid() const {
    return width > 0 && height > 0 && depth > 0 &&
           std::isfinite(voxel_size) && voxel_size > 0.0f &&
           std::isfinite(origin_x) && std::isfinite(origin_y) &&
           std::isfinite(origin_z);
}
size_t cellIndex(int x, int y, int z) const {
    return (static_cast<size_t>(x) * static_cast<size_t>(height) +
            static_cast<size_t>(y)) * static_cast<size_t>(depth) +
           static_cast<size_t>(z);
}
```

- [ ] **Step 4: Build and run test**

Run: `cmake --build build --target test_occupancy_packet -j$(nproc) && ./build/test_occupancy_packet`
Expected: all tests pass (including existing ones).

- [ ] **Step 5: Commit**

```bash
git add include/lidar_core/core/packet.h tests/sscrs/test_occupancy_packet.cpp
git commit -m "feat: add runtime grid metadata to OccupancyPacket"
```

---

### Task 2: Temporal map consumes packet grid metadata and derives z origin

**Files:**
- Modify: `src/nodes/mapping/temporal_occupancy_map.cpp`, `src/nodes/mapping/temporal_occupancy_map.h`
- Test: `tests/sscrs/test_temporal_occupancy_map.cpp`

**Interfaces:**
- Consumes: Task 1 `OccupancyPacket::{width,height,depth,voxel_size,origin_x,origin_y,origin_z,gridValid,cellCount,cellIndex}`.
- Produces: `TemporalOccupancyMap` accepts any valid packet grid; map `origin_z` initialized as `pose_z + occupancy.origin_z` on first frame after reset; recenter z target uses the same stored `packet_z_min_`.

- [ ] **Step 1: Add failing native-grid tests in `tests/sscrs/test_temporal_occupancy_map.cpp`**

Add helper `makeNativeOccupancy(frame, ts)` building `200×200×16`, `voxel_size=0.4f`, origin `(-40.985793f, -40.0f, -2.84019f)`. Use map config: `resolution=0.4f, map_width=16, map_height=16, map_depth=16, recenter_threshold_cells=1000, z_recenter_threshold_cells=1000`.

Tests:

```cpp
TEST(TemporalOccupancyMapTest, NativeFlashOccGridMapsToWorldAndDerivesZOrigin) {
    TemporalMapConfig cfg = makeConfig();
    cfg.resolution = 0.4f; cfg.map_width = 16; cfg.map_height = 16; cfg.map_depth = 16;
    cfg.recenter_threshold_cells = 1000; cfg.z_recenter_threshold_cells = 1000;
    TemporalOccupancyMap map(cfg);
    auto occ = makeNativeOccupancy(0, 0);
    // cell (102,100,2) center local = (0.014207, 0.2, -1.84019)
    occ->classes[occ->cellIndex(102, 100, 2)] = 3;
    auto snapshot = map.update(*occ, makePose(0.0f, 0.0f, 0.0f));
    ASSERT_NE(snapshot, nullptr);
    EXPECT_NEAR(snapshot->origin_z, -2.84019f, 1e-4f);
    EXPECT_EQ(map.classAtWorld(0.014207f, 0.2f, -1.84019f), 3);
}

TEST(TemporalOccupancyMapTest, NativeGridZRecenterKeepsCellAligned) {
    TemporalMapConfig cfg = makeConfig();
    cfg.resolution = 0.4f; cfg.map_width = 16; cfg.map_height = 16; cfg.map_depth = 16;
    cfg.recenter_threshold_cells = 1000; cfg.z_recenter_threshold_cells = 1;
    cfg.use_free_space_clearing = false;
    TemporalOccupancyMap map(cfg);
    auto occ0 = makeNativeOccupancy(0, 0);
    occ0->classes[occ0->cellIndex(102, 100, 2)] = 3;  // local z=-1.84019
    auto snap0 = map.update(*occ0, makePose(0.0f, 0.0f, 0.0f));
    ASSERT_NE(snap0, nullptr);
    // Ego rises +0.8m; world cell (-1.84019) is now local z=-2.64019 = z index 0
    // center of native packet (origin_z=-2.84019). Recenter must shift map z by +2
    // cells and keep the world cell aligned.
    auto occ1 = makeNativeOccupancy(1, 0);
    occ1->classes[occ1->cellIndex(102, 100, 0)] = 3;
    TemporalMapStats stats;
    auto snap1 = map.update(*occ1, makePose(0.0f, 0.0f, 0.8f), &stats);
    ASSERT_NE(snap1, nullptr);
    EXPECT_GE(stats.recenter_count, 1);
    EXPECT_EQ(map.classAtWorld(0.014207f, 0.2f, -1.84019f), 3);
}

TEST(TemporalOccupancyMapTest, RejectsInvalidPacketGrid) {
    TemporalOccupancyMap map(makeConfig());
    auto bad_size = makeEmptyOccupancy(0, 0);
    bad_size->width = 4; bad_size->height = 4; bad_size->depth = 4; // size mismatch
    EXPECT_EQ(map.update(*bad_size, makePose(0,0,0)), nullptr);
    auto nan_grid = makeEmptyOccupancy(1, 0);
    nan_grid->origin_z = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(map.update(*nan_grid, makePose(0,0,0)), nullptr);
}
```

Note: simplify `NativeGridZRecenterKeepsCellAligned`: world cell z=-1.84019 with pose z=+2.0 means local z = -3.84019; packet local range [-2.84019, 3.55981] does not include -3.84019 — instead use pose z = +0.8 (shift 2 cells = 0.8m), local z=-2.64019 which is within packet (z index floor((-2.64019+2.84019)/0.4)=0, center local -2.64019). Set `z_recenter_threshold_cells=2` (0.8m): deviation after ego_z +0.8 = 2 cells not `>` threshold? existing recenter condition `deviation_z > threshold_z`; with threshold 1 cell (0.4m) or pose z=+1.2 local z=-3.04019 outside packet. Use pose z=+0.8 and `z_recenter_threshold_cells=1`; then shift_z = (target origin - origin)/res = (0.8 + (-2.84019) - (-2.84019))/0.4 = 2; uses occ1 cell z index 0 center local z=-2.64019 → world z=0.8-2.64019=-1.84019. Good. Implement test accordingly.

- [ ] **Step 2: Build/run targeted test and verify failure**

Run: `cmake --build build --target test_temporal_occupancy_map -j$(nproc) && ./build/test_temporal_occupancy_map`
Expected: compile failure (helper fields missing until Task 1; if Task 1 done, tests fail because map still fixed 256 grid).

- [ ] **Step 3: Implement generalized grid + derived z origin**

In `temporal_occupancy_map.h` add private member:
```cpp
float packet_z_min_ = core::OccupancyPacket::kOriginZ;
```
In `temporal_occupancy_map.cpp`:
- `reset()`: reset `initialized_ = false; packet_z_min_ = core::OccupancyPacket::kOriginZ;` plus existing clears.
- `updateImpl` validation: replace fixed-size check with
  ```cpp
  if (!occupancy.gridValid() || occupancy.classes.size() != occupancy.cellCount()) { warn; return nullptr; }
  ```
- After validation/pose checks and optional `pose.reset_map` reset:
  ```cpp
  if (!initialized_) {
      packet_z_min_ = occupancy.origin_z;
      initializeAtPose(pose);
  }
  ```
- `initializeAtPose`: `origin_z_ = ego_z + packet_z_min_;` (remove `kZOriginOffset` constant usage; delete constant).
- `recenterIfNeeded`: replace `kZOriginOffset`:
  ```cpp
  const double deviation_z = std::fabs(static_cast<double>(ego_z + packet_z_min_) - origin_z_);
  ...
  const double target_origin_z = static_cast<double>(ego_z) + packet_z_min_;
  ```
  and overflow branch `origin_z_ = ego_z + packet_z_min_;`.
- Fusion loop: use `const int kW = occupancy.width; kH = occupancy.height; kD = occupancy.depth; const float kVoxel = occupancy.voxel_size; const float lx0 = occupancy.origin_x; ly0 = occupancy.origin_y; lz0 = occupancy.origin_z;` and compute class index as `(x*kH + y)*kD + z` instead of `OccupancyPacket::index`. Remove constexpr fixed constants.
- Keep world mapping/fusion equations unchanged.

- [ ] **Step 4: Build and run test**

Run: `cmake --build build --target test_temporal_occupancy_map -j$(nproc) && ./build/test_temporal_occupancy_map`
Expected: all tests pass (existing + new).

- [ ] **Step 5: Commit**

```bash
git add src/nodes/mapping/temporal_occupancy_map.h src/nodes/mapping/temporal_occupancy_map.cpp tests/sscrs/test_temporal_occupancy_map.cpp
git commit -m "feat: generalize temporal map to packet grid metadata and derive z origin"
```

---

### Task 3: Surface-only and sky-reject camera coloring options

**Files:**
- Modify: `include/lidar_core/core/temporal_map_types.hpp`, `src/nodes/mapping/temporal_occupancy_map.cpp`, `src/core/pipeline_manager.cpp`
- Test: `tests/sscrs/test_temporal_occupancy_map.cpp`

**Interfaces:**
- Consumes: existing `TemporalOccupancyMap` color projection block, `CameraColorObservation` (`rgb,width,height,projection,min_depth`).
- Produces: `TemporalMapConfig::color_surface_only` and `reject_sky_colors` (both default `false`), parsed by `pipeline_manager` as `color_surface_only` / `reject_sky_colors`.

- [ ] **Step 1: Write failing tests**

Add to `test_temporal_occupancy_map.cpp`:

```cpp
TEST(TemporalOccupancyMapTest, SurfaceOnlyColorSkipsInteriorVoxel) {
    // 3x3x3 occupied block around packet cells x=24..26, y=127..129, z=14..16.
    auto makeBlock = [&]() {
        auto occ = makeEmptyOccupancy(0, 0);
        for (int dx = 0; dx < 3; ++dx)
          for (int dy = 0; dy < 3; ++dy)
            for (int dz = 0; dz < 3; ++dz)
              setClass(*occ, 24 + dx, 127 + dy, 14 + dz, 1);
        return occ;
    };
    // 1000x1000 image + scaled projection so each voxel center lands on a distinct pixel.
    const int kW = 1000, kH = 1000;
    std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3u, 0);
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
        rgb[i*3+0] = 200; rgb[i*3+1] = 100; rgb[i*3+2] = 50;
    }
    lidar_core::core::CameraColorObservation cam;
    cam.rgb = rgb.data(); cam.width = kW; cam.height = kH; cam.min_depth = 0.5f;
    cam.projection = {100,0,0,0, 0,100,0,0, 0,0,1,0};

    auto occ = makeBlock();
    TemporalMapConfig all_cfg = makeConfig();
    all_cfg.enable_color = true; all_cfg.color_surface_only = false;
    TemporalOccupancyMap all_map(all_cfg);
    auto all_snap = all_map.update(*occ, makePose(0,0,0), nullptr, &cam);
    ASSERT_NE(all_snap, nullptr);

    TemporalMapConfig surf_cfg = makeConfig();
    surf_cfg.enable_color = true; surf_cfg.color_surface_only = true;
    TemporalOccupancyMap surf_map(surf_cfg);
    TemporalMapStats surf_stats;
    auto surf_snap = surf_map.update(*occ, makePose(0,0,0), &surf_stats, &cam);
    ASSERT_NE(surf_snap, nullptr);
    EXPECT_GT(surf_stats.color_updated, 0u);
    auto cell = [&](const std::shared_ptr<const TemporalOccupancySnapshot>& s,
                    float wx, float wy, float wz) {
        int ix = static_cast<int>(std::floor((wx - s->origin_x) / s->resolution));
        int iy = static_cast<int>(std::floor((wy - s->origin_y) / s->resolution));
        int iz = static_cast<int>(std::floor((wz - s->origin_z) / s->resolution));
        return s->index(ix, iy, iz);
    };
    const size_t center = cell(surf_snap, 5.1f, 0.1f, 1.1f);
    EXPECT_EQ(all_snap->color_valid[cell(all_snap, 5.1f, 0.1f, 1.1f)], 1);
    EXPECT_EQ(surf_snap->color_valid[center], 0);
}

TEST(TemporalOccupancyMapTest, RejectSkyColorSkipsBrightNeutralTopPixels) {
    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.reject_sky_colors = true;
    TemporalOccupancyMap map(cfg);

    std::vector<uint8_t> rgb(8u * 8u * 3u, 0);
    auto setPixel = [&](int u, int v, uint8_t r, uint8_t g, uint8_t b) {
        const size_t p = (static_cast<size_t>(v) * 8u + static_cast<size_t>(u)) * 3u;
        rgb[p] = r; rgb[p+1] = g; rgb[p+2] = b;
    };
    setPixel(4, 0, 255, 255, 255);   // sky pixel for voxel A
    setPixel(1, 1, 10, 180, 30);     // valid pixel for voxel C
    lidar_core::core::CameraColorObservation cam;
    cam.rgb = rgb.data(); cam.width = 8; cam.height = 8; cam.min_depth = 0.5f;
    cam.projection = {1,0,0,0, 0,1,0,0, 0,0,1,0};

    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);  // A -> pixel (4,0)
    setClass(*occ, 8, 135, 15, 1);   // C -> pixel (1,1)
    TemporalMapStats stats;
    auto snap = map.update(*occ, makePose(0,0,0), &stats, &cam);
    ASSERT_NE(snap, nullptr);
    ASSERT_TRUE(snap->hasColor());
    EXPECT_EQ(stats.color_updated, 1u);
    auto cell = [&](float wx, float wy, float wz) {
        int ix = static_cast<int>(std::floor((wx - snap->origin_x) / snap->resolution));
        int iy = static_cast<int>(std::floor((wy - snap->origin_y) / snap->resolution));
        int iz = static_cast<int>(std::floor((wz - snap->origin_z) / snap->resolution));
        return snap->index(ix, iy, iz);
    };
    EXPECT_EQ(snap->color_valid[cell(5.1f, 0.1f, 1.1f)], 0);
    const size_t c_idx = cell(1.7f, 1.5f, 1.1f);
    EXPECT_EQ(snap->color_valid[c_idx], 1);
    EXPECT_EQ(snap->rgb[c_idx * 3u + 1u], 180);
}
```

Remove the stray `(void)all_snap;`/unused `cix` init syntax error by writing clean test (`const int cix = static_cast<int>(std::floor(...))`).

- [ ] **Step 2: Build/run and verify failure**

Run: `cmake --build build --target test_temporal_occupancy_map -j$(nproc) && ./build/test_temporal_occupancy_map`
Expected: compile failure (`color_surface_only` / `reject_sky_colors` fields missing).

- [ ] **Step 3: Implement config fields + coloring filters**

- `TemporalMapConfig`: add `bool color_surface_only = false; bool reject_sky_colors = false;`.
- `pipeline_manager.cpp` temporal map config parse: add
  ```cpp
  map_cfg.color_surface_only = params.value("color_surface_only", map_cfg.color_surface_only);
  map_cfg.reject_sky_colors = params.value("reject_sky_colors", map_cfg.reject_sky_colors);
  ```
  and include them in the config log line.
- In `TemporalOccupancyMap::updateImpl` visible-cell collection:
  - When `config_.color_surface_only`, before `visible.push_back(...)` check 6 neighbors of `(x,y,z)` in map grid; require at least one neighbor out-of-bounds or `visible_classes_[neighbor] == 0`; otherwise `continue`.
  - In the per-camera pixel loop, after computing winner `idx` for `pidx` with pixel coordinates `px = pidx % cam_w`, `py = pidx / cam_w`: when `config_.reject_sky_colors`, skip assignment if pixel is sky:
    ```cpp
    const uint8_t r = view.rgb[img_idx], g = view.rgb[img_idx+1], b = view.rgb[img_idx+2];
    const int mn = std::min({int(r), int(g), int(b)});
    const int mx = std::max({int(r), int(g), int(b)});
    const bool sky = mn > 195 && (mx - mn) < 40 && py < static_cast<int>(0.55f * cam_h);
    if (sky) continue;
    ```
    (Only when flag enabled; reuse r/g/b for assignment.)

- [ ] **Step 4: Build and run tests**

Run: `cmake --build build --target test_temporal_occupancy_map -j$(nproc) && ./build/test_temporal_occupancy_map`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add include/lidar_core/core/temporal_map_types.hpp src/nodes/mapping/temporal_occupancy_map.cpp src/core/pipeline_manager.cpp tests/sscrs/test_temporal_occupancy_map.cpp
git commit -m "feat: add optional surface-only and sky-reject occupancy coloring"
```

---

### Task 4: Native FlashOCC converter + `grid.json` loading in `OccupancyFileInferNode`

**Files:**
- Modify: `tools/flashocc/convert_flashocc_to_packets.py`, `src/nodes/infer/occupancy_file_infer_node.h`, `src/nodes/infer/occupancy_file_infer_node.cpp`
- Test: `tests/sscrs/test_temporal_map_nodes.cpp`

**Interfaces:**
- Consumes: `OccupancyPacket` runtime metadata (Task 1); `OccupancyFileInferNode` existing params `input_dir`, `file_pattern`.
- Produces: converter writes `grid.json` + `%06d.bin` native `200×200×16 @0.4m` files (default out dir `build/out/flashocc_packets_native`); `OccupancyFileInferNode` accepts param `grid_file` default `grid.json`, reads/validates metadata, populates packet metadata, falls back to defaults when no `grid.json`, rejects bad/truncated files.

- [ ] **Step 1: Write failing node tests in `tests/sscrs/test_temporal_map_nodes.cpp`**

Add `#include "nodes/infer/occupancy_file_infer_node.h"` and tests (use temp dir helper; existing `CaptureNode<T>` works):

```cpp
TEST(OccupancyFileInferNodeTest, LoadsGridJsonAndOccupancyFile) {
    // temp dir: write grid.json {width:4,height:3,depth:2,voxel_size:0.5,
    // origin_x:-1,origin_y:2,origin_z:0.25}; write 24-byte file 000007.bin
    // with classes[4]=9; node.setParams({{"input_dir", dir}});
    // ASSERT_TRUE(node.loadModel("")); ASSERT_TRUE(node.start());
    // pushData(PointCloudPacket frame_id=7); expect one OccupancyPacket:
    // width=4,height=3,depth=2,voxel_size=0.5, origins match, classes[4]==9.
}

TEST(OccupancyFileInferNodeTest, FallsBackToDefaultGridWithoutGridJson) {
    // temp dir with file 000001.bin size 256*256*32 (zeros; sparse write ok);
    // node params only input_dir; expect default dims/origins and classes copied.
}

TEST(OccupancyFileInferNodeTest, RejectsTruncatedOccupancyFile) {
    // grid.json 4x3x2 + file 000002.bin only 10 bytes; after pushData
    // capture has 0 OccPacket (and no crash).
}
```

Implement test setup with `std::ofstream` raw JSON text and binary files.

- [ ] **Step 2: Build/run targeted test and verify failure**

Run: `cmake --build build --target test_temporal_map_nodes -j$(nproc) && ./build/test_temporal_map_nodes`
Expected: new tests fail because node still assumes fixed 256×256×32 (metadata mismatch / rejects).

- [ ] **Step 3: Implement node grid metadata loading**

In `OccupancyFileInferNode` add private members:
```cpp
std::string grid_file_ = "grid.json";
int grid_width_ = core::OccupancyPacket::kWidth;
int grid_height_ = core::OccupancyPacket::kHeight;
int grid_depth_ = core::OccupancyPacket::kDepth;
float grid_voxel_size_ = core::OccupancyPacket::kVoxelSize;
float grid_origin_x_ = core::OccupancyPacket::kOriginX;
float grid_origin_y_ = core::OccupancyPacket::kOriginY;
float grid_origin_z_ = core::OccupancyPacket::kOriginZ;
```
- `setParams`: reset these defaults; parse `input_dir`/`occupancy_dir`, `file_pattern`, `grid_file` (string, default `grid.json`).
- `loadModel`: after checking dir exists, try `grid_file_` inside `occupancy_dir_`; if file exists, parse with `nlohmann::json` (include header already available via i_finfer? include `<nlohmann/json.hpp>` in .cpp if needed), read `width,height,depth` (integers >0), `voxel_size,origin_x,origin_y,origin_z` (finite, voxel_size>0); verify all present/valid else log error & return false. If file absent keep defaults and log fallback.
- `pushData`: required = `grid_width_*grid_height_*grid_depth_`; file size check as existing; fill `out_packet->width/height/depth/voxel_size/origin_x/y/z`; classes loaded.
- Update log line to include grid dims/origins.

- [ ] **Step 4: Rewrite converter for native grid**

In `tools/flashocc/convert_flashocc_to_packets.py`:
- Keep `FLASHOCC_TO_PIPELINE`, `FO_W=200,FO_H=200,FO_D=16,FO_RES=0.4,FO_ORIGIN=(-40,-40,-1)`, remove packet-grid resampling constants/build_mapping/convert_frame.
- `main`: after loading `t_el`, compute
  ```python
  origin = [FO_ORIGIN[0] - t_el[0], FO_ORIGIN[1] - t_el[1], FO_ORIGIN[2] - t_el[2]]
  grid = {"width": FO_W, "height": FO_H, "depth": FO_D,
          "voxel_size": FO_RES,
          "origin_x": float(origin[0]), "origin_y": float(origin[1]),
          "origin_z": float(origin[2])}
  ```
- Default `--out-dir` = `build/out/flashocc_packets_native`; `mkdir`; write `grid.json` with `json.dump(grid, indent=2)`.
- For each manifest frame matched by timestamp: `mapped = FLASHOCC_TO_PIPELINE[pred]`; validate shape `(200,200,16)`; `mapped.tofile(out_dir / f"{fid:06d}.bin")`.
- Print frame count, origin, first/last file paths, class histogram. Update docstring.

- [ ] **Step 5: Build, run tests, run converter and verify outputs**

Run:
```bash
cmake --build build --target test_temporal_map_nodes -j$(nproc)
./build/test_temporal_map_nodes
/home/sevnce/project/Occ/.venv_flashocc/bin/python tools/flashocc/convert_flashocc_to_packets.py --out-dir build/out/flashocc_packets_native
```
Expected: tests pass; converter prints 40 frames; `grid.json` contains `width:200,height:200,depth:16,voxel_size:0.4,origin_x≈-40.985793,origin_y=-40,origin_z≈-2.84019`; 40 files of 640000 bytes.

- [ ] **Step 6: Commit**

```bash
git add src/nodes/infer/occupancy_file_infer_node.h src/nodes/infer/occupancy_file_infer_node.cpp tools/flashocc/convert_flashocc_to_packets.py tests/sscrs/test_temporal_map_nodes.cpp
git commit -m "feat: write/read native FlashOCC occupancy grid metadata"
```

---

### Task 5: C++ 3D colored occupancy renderer integrated into visualizer

**Files:**
- Create: `src/nodes/output/temporal_map_3d_renderer.h`, `src/nodes/output/temporal_map_3d_renderer.cpp`
- Modify: `src/nodes/output/temporal_map_visualizer_node.h`, `src/nodes/output/temporal_map_visualizer_node.cpp`, `src/core/pipeline_manager.cpp`, `CMakeLists.txt`
- Test: `tests/sscrs/test_temporal_map_visualizer.cpp`

**Interfaces:**
- Consumes: `TemporalOccupancySnapshot` (`width,height,depth,resolution,origin_x/y/z,classes,rgb,color_valid,index,hasColor`) and `TemporalOccupancyPacket` (`ego_x,ego_y,ego_z,ego_yaw`).
- Produces:
  - `struct Render3DConfig { bool enabled=false; std::string output_dir; std::string video_path; int width=960; int height=540; float fov_deg=58.0f; float max_distance=80.0f; std::array<float,3> view_pos{-2.0f,0.0f,9.2f}; std::array<float,3> view_target{20.0f,0.0f,-1.8f}; };`
  - `const std::array<cv::Vec3b, 20>& temporalMapSemanticColors();`
  - `cv::Mat renderTemporalMap3D(const core::TemporalOccupancySnapshot&, const core::TemporalOccupancyPacket&, const Render3DConfig&);`
  - `TemporalMapVisualizerNode::setRender3DConfig(const Render3DConfig&)` / `getRender3DConfig()`.
  - Pipeline config keys `enable_3d`, `output_dir_3d`, `video_path_3d`, `render3d_width`, `render3d_height`, `view3d_pos`, `view3d_target`, `view3d_fov`, `view3d_max_distance`.

- [ ] **Step 1: Add failing visualizer tests in `tests/sscrs/test_temporal_map_visualizer.cpp`**

Add tests:

```cpp
TEST(TemporalMapVisualizerNodeTest, Renders3DPngWithCameraColor) {
    // TempDir; snapshot 8x8x2 res=1 origin=(-4,-4,-2); set cell (7,2,1) class=1,
    // center=(3.5,-1.5,-0.5); allocate rgb/color_valid; rgb red=(255,0,0), color_valid=1.
    // Render3DConfig cfg; enabled=true; output_dir=tmp; width=80; height=60;
    // fov_deg=60; max_distance=20; view_pos={0,-1.5,2.0}; view_target={3.5,-1.5,-0.5};
    // node.setRender3DConfig(cfg); start(); pushData(makePacket(5, snap));
    // stop(); expect temporal_map_3d_000005.png exists; size 80x60;
    // center pixel around (40,30) not background and red-dominant:
    // px[2] > 80 && px[2] > px[0] && px[2] > px[1].
}

TEST(TemporalMapVisualizerNodeTest, Renders3DSemanticFallback) {
    // Same cell geometry as above but snapshot without rgb/color_valid, class=1;
    // expect center pixel BGR from palette (245,150,100)*shade: px[0] > 80 && px[0] > px[1] && px[1] > px[2].
}

TEST(TemporalMapVisualizerNodeTest, Writes3DMp4AndDisabledByDefault) {
    // default node writes no temporal_map_3d_*.png;
    // with config enabled + video_path_3d=tmp/3d.mp4, two frames pushed ->
    // cv::VideoCapture reads 2 frames at 80x60.
}

TEST(TemporalMapVisualizerNodeTest, 3DRendersEmptySceneWithoutHits) {
    // empty snapshot, enabled 3D, view pointing at it -> PNG exists and all
    // pixels are background (12,12,16) (allow title text top rows) -> no crash.
}
```

- [ ] **Step 2: Build/run targeted test and verify failure**

Run: `cmake --build build --target test_temporal_map_visualizer -j$(nproc)`
Expected: compile failure (`Render3DConfig`/`setRender3DConfig` not defined).

- [ ] **Step 3: Implement `temporal_map_3d_renderer.{h,cpp}`**

Header: include `<array>`, `<string>`, `<opencv2/core.hpp>` under `#ifdef WITH_OPENCV`; define `Render3DConfig` unconditionally; under `WITH_OPENCV` declare `temporalMapSemanticColors()` and `renderTemporalMap3D(...)`. CMake: add `src/nodes/output/temporal_map_3d_renderer.cpp` to `OUTPUT_NODE_SOURCES`.

Implementation (`renderTemporalMap3D`):
- Validate snapshot dims/resolution/classes size; return background image on invalid.
- Move/copy the 20-class BGR palette from `temporal_map_visualizer_node.cpp` into `temporalMapSemanticColors()` and reuse it in BEV render (values unchanged).
- Camera basis in local sensor frame: `forward=normalize(target-pos)`, `right=normalize(cross(forward,{0,0,1}))` (fallback `{1,0,0}` if degenerate), `up=cross(right,forward)`, `focal=(height*0.5)/tan(fov/2)`; rotate local vectors/positions to world by `ego_yaw` and add `(ego_x,ego_y,ego_z)`:
  `rot(v) = {cos*y?}` — boundary: `wx = ego_x + c*lx - s*ly`, `wy = ego_y + s*lx + c*ly`, `wz = ego_z + lz`.
- For each pixel (col,row): local dir via `forward + ((col+0.5-width/2)/focal)*right + ((height/2-(row+0.5))/focal)*up`, normalize, rotate dir by yaw. March `t` from `step = 0.8f*snapshot.resolution` to `max_distance`, step=step; point = worldOrigin + t*dir; convert `ix=floor((wx-origin_x)/res)` etc.; if within bounds and `classes[idx]!=0` → hit, break. (Rays leaving map AABB may continue; simple bounds check each step; limit `max_distance` with finite guard; ensure resolution>0.)
- Hit color: if `snapshot.hasColor()`: use `rgb` if `color_valid[idx]!=0`, else neutral BGR `(50,44,44)` (RGB 44,44,50 converted to BGR = B=50,G=44,R=44); else class palette `temporalMapSemanticColors()[classes[idx] < 20 ? classes[idx] : 0]`.
- Normal: check 6 neighbors (`±x,±y,±z`), neighbor outside bounds or `classes[nidx]==0` is exposed; choose exposed normal with max `dot(-rayDir, normal)`; default `{0,0,1}`. `light=normalize({-0.35f,-0.2f,0.9f})`; `shade=0.55f+0.45f*clamp(dot(normal,light),0,1)`. Multiply BGR color channels by shade, clamp 0..255.
- Background `cv::Vec3b(16,12,12)` (BGR of RGB 12,12,16).
- Draw title with `cv::putText(img, "3D occupancy frame " + std::to_string(packet.frame_id), {8,18}, FONT_HERSHEY_SIMPLEX, 0.5, {230,230,235}, 1, LINE_AA)`.

- [ ] **Step 4: Wire config into visualizer node and pipeline manager**

In `temporal_map_visualizer_node.h`: include `temporal_map_3d_renderer.h`; add methods `void setRender3DConfig(const Render3DConfig& cfg); const Render3DConfig& getRender3DConfig() const;` member `Render3DConfig render3d_config_;` and `std::unique_ptr<VideoWriterState> video_state3d_;` (or reuse `VideoWriterState` for both; add a small helper to open/write if desired).

In `temporal_map_visualizer_node.cpp`:
- `setRender3DConfig`: sanitize width/height >= 8, finite fov in (5,120), finite max_distance > 0, finite view arrays (fallback defaults otherwise); assign.
- `close()`: release `video_state3d_` too.
- `start()`: ensure `render3d_config_.output_dir` and `video_path` parent dirs exist; log 3D config.
- `pushData`/`render`: after existing BEV output, when `render3d_config_.enabled` and snapshot valid, call `renderTemporalMap3D`, write PNG `temporal_map_3d_%06llu.png` in `render3d_config_.output_dir` (prefix as a named constant), and write 3D MP4 at `render3d_config_.video_path` with same `video_fps_` via 3D `VideoWriterState` (H.264 `avc1` fallback `mp4v`, size-change skip like BEV). Ensure `stop()`/re-init resets writer state properly.
- Note: guard OpenCV code under `#ifdef WITH_OPENCV` like existing file; `Render3DConfig` method works regardless.

In `pipeline_manager.cpp` under `temporal_map_visualizer` branch:
- Build `Render3DConfig cfg;` parse keys with defaults from cfg; parse arrays strictly if `is_array() && size()==3` all numbers; call `temporal_vis->setRender3DConfig(cfg)`; extend startup log.

- [ ] **Step 5: Build and run tests**

Run: `cmake --build build --target test_temporal_map_visualizer -j$(nproc) && ./build/test_temporal_map_visualizer`
Expected: all tests pass; existing BEV tests unaffected.

- [ ] **Step 6: Commit**

```bash
git add src/nodes/output/temporal_map_3d_renderer.h src/nodes/output/temporal_map_3d_renderer.cpp src/nodes/output/temporal_map_visualizer_node.h src/nodes/output/temporal_map_visualizer_node.cpp src/core/pipeline_manager.cpp CMakeLists.txt tests/sscrs/test_temporal_map_visualizer.cpp
git commit -m "feat: add C++ 3D colored occupancy ray-cast visualization"
```

---

### Task 6: Native FlashOCC configs, verification script, docs, end-to-end validation

**Files:**
- Modify: `config/pipeline_flashocc_nuscenes_color.json`, `config/pipeline_flashocc_nuscenes_semantic.json`, `README.md`
- Create: `tests/verify_flashocc_nuscenes_native.sh`
- Test: integration commands + `ctest` 19/19 + existing verification scripts.

**Interfaces:**
- Consumes: Task 2 map metadata/origin, Task 3 color flags, Task 4 native packets + grid.json, Task 5 3D visualizer config.
- Produces: native 0.4m FlashOCC pipelines producing BEV + 3D outputs.

- [ ] **Step 1: Update color config**

`config/pipeline_flashocc_nuscenes_color.json`:
- `occ_infer.params.input_dir = "./out/flashocc_packets_native"`
- `temporal_map.params`: `resolution: 0.4, map_width: 400, map_height: 400, map_depth: 16, recenter_threshold_cells: 24, z_recenter_threshold_cells: 4`, keep `hit_alpha 0.55, conflict_alpha 0.3, miss_alpha 0.35, occupied_threshold 0.3, min_confidence 0.02, decay_half_life_s 8.0, decay_sweep_interval_frames 10, nominal_frame_dt_s 0.5, use_free_space_clearing true, max_pending_frames 8, camera_min_depth 0.2`, add `color_surface_only: true, reject_sky_colors: true`, `enable_color: true`, camera_manifest unchanged.
- `map_vis.params`: `output_dir: "./out/flashocc_nuscenes_native"`, `video_path: "./out/flashocc_nuscenes_native.mp4"`, `video_fps: 4.0`, `scale: 1`, `output_type: "file"`, plus `enable_3d: true, output_dir_3d: "./out/flashocc_nuscenes_native_3d", video_path_3d: "./out/flashocc_nuscenes_native_3d.mp4", render3d_width: 960, render3d_height: 540, view3d_pos: [-2.0, 0.0, 9.2], view3d_target: [20.0, 0.0, -1.8], view3d_fov: 58.0, view3d_max_distance: 80.0`.

- [ ] **Step 2: Update semantic config**

`config/pipeline_flashocc_nuscenes_semantic.json`: native input dir + same 0.4m map config, `enable_color: false`, outputs `./out/flashocc_nuscenes_native_semantic` + `.mp4`, `enable_3d: false`.

- [ ] **Step 3: Add `tests/verify_flashocc_nuscenes_native.sh`**

Bash script (set -euo pipefail, executable):
- Locate repo root; require `build/out/flashocc_packets_native/grid.json` and 000000.bin (else exit with instruction to run converter).
- Run `./lidar_app --config ../config/pipeline_flashocc_nuscenes_color.json` from `build/`, capture log `/tmp/opencode/verify_flashocc_native.log`.
- Assert 40 PNGs in `out/flashocc_nuscenes_native/temporal_map_*.png` and 40 in `out/flashocc_nuscenes_native_3d/temporal_map_3d_*.png`; both MP4s exist; `ffprobe` frame count 40 for both; log has 40 `TemporalOccupancyMapNode] frame_id=` lines; all have `color_views=6`, none `color_updated=0`; log contains grid dims `200x200x16` (exact phrasing from `OccupancyFileInferNode` log) and map `400x400x16` res=0.4; grep no `Failed to read frame|Failed to open video writer|Non-finite|Bad occupancy file` errors.
- Run semantic config, assert 40 PNG + mp4 40 frames.
- Print PASS summary.

- [ ] **Step 4: Update docs**

- README FlashOCC subsection: update converter command to native (`--out-dir build/out/flashocc_packets_native`), mention `200×200×16@0.4m` + `grid.json`, map `400×400×16@0.4m`, new 3D visualization keys, outputs `flashocc_nuscenes_native*.mp4`, new verification script, link design doc.
- Add `occupancy_file_infer` grid_file param to node table and mention new map params `color_surface_only`, `reject_sky_colors`, new visualizer params in table/description.

- [ ] **Step 5: Run full verification**

```bash
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
bash tests/verify_flashocc_nuscenes_native.sh
bash tests/verify_sscrs_nuscenes_color.sh
```
Expected: 19/19 pass; native pipeline 40 BEV PNG + 40 3D PNG + both MP4s 40 frames; SSC-RS nuScenes verification passes. Manually inspect key frames via stills/ffprobe if needed.

- [ ] **Step 6: Commit**

```bash
git add config/pipeline_flashocc_nuscenes_color.json config/pipeline_flashocc_nuscenes_semantic.json README.md tests/verify_flashocc_nuscenes_native.sh
git commit -m "feat: enable native FlashOCC grid and 3D visualization configs"
```

---

## Self-Review Checklist (done before handoff)

- Spec sections covered: packet metadata (T1), temporal map grid/z-origin (T2), surface-only/sky-reject + config parse (T3), converter + file node + grid.json (T4), 3D renderer + visualizer config parsing + tests + CMake (T5), configs/README/verify script/integration (T6).
- Review Focus tests pinned: malformed/truncated files (T4), backward-compatible defaults (T2/T3/T5 existing+new tests), native z/recenter (T2), empty/outside 3D rays (T5 empty-scene test), invalid packet grid (T2).
- All new flags default OFF; 19 CTest targets preserved.
