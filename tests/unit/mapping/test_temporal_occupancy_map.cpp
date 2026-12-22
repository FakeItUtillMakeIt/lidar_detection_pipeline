#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/mapping/temporal_occupancy/temporal_occupancy_map.h"

namespace {

using lidar_core::core::EgoPosePacket;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PoseSource;
using lidar_core::core::TemporalMapConfig;
using lidar_core::core::TemporalMapStats;
using lidar_core::core::TemporalOccupancySnapshot;
using lidar_core::core::Transform4f;
using lidar_core::nodes::TemporalOccupancyMap;

constexpr size_t kSpatialNumel =
    static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
    OccupancyPacket::kDepth;

TemporalMapConfig makeConfig() {
    TemporalMapConfig c;
    c.resolution = 0.2f;
    c.map_width = 64;
    c.map_height = 64;
    c.map_depth = 32;
    c.recenter_threshold_cells = 1000;
    c.z_recenter_threshold_cells = 1000;
    c.hit_alpha = 0.55f;
    c.conflict_alpha = 0.30f;
    c.miss_alpha = 0.35f;
    c.occupied_threshold = 0.30f;
    c.min_confidence = 0.02f;
    c.decay_half_life_s = 8.0f;
    c.decay_sweep_interval_frames = 1000;
    c.nominal_frame_dt_s = 0.1f;
    c.use_free_space_clearing = true;
    return c;
}

std::shared_ptr<OccupancyPacket> makeNativeOccupancy(uint64_t frame_id = 0,
                                                     uint64_t timestamp_ns = 0) {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->frame_id = frame_id;
    packet->timestamp_ns = timestamp_ns;
    packet->width = 200;
    packet->height = 200;
    packet->depth = 16;
    packet->voxel_size = 0.4f;
    packet->origin_x = -40.985793f;
    packet->origin_y = -40.0f;
    packet->origin_z = -2.84019f;
    packet->classes.assign(packet->cellCount(), 0);
    return packet;
}

std::shared_ptr<OccupancyPacket> makeEmptyOccupancy(uint64_t frame_id = 0,
                                                    uint64_t timestamp_ns = 0) {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->frame_id = frame_id;
    packet->timestamp_ns = timestamp_ns;
    packet->classes.assign(kSpatialNumel, 0);
    return packet;
}

void setClass(OccupancyPacket& packet, int x, int y, int z, uint8_t cls) {
    packet.classes[OccupancyPacket::index(x, y, z)] = cls;
}

EgoPosePacket makePose(float tx, float ty, float tz, float yaw = 0.0f,
                       bool valid = true, bool reset_map = false) {
    EgoPosePacket pose;
    pose.valid = valid;
    pose.source = PoseSource::LidarOdometry;
    pose.reset_map = reset_map;
    Transform4f t = lidar_core::core::identityTransform();
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    t[0] = c;
    t[1] = -s;
    t[4] = s;
    t[5] = c;
    t[3] = tx;
    t[7] = ty;
    t[11] = tz;
    pose.transform = t;
    return pose;
}

TEST(TemporalOccupancyMapTest, NativeFlashOccGridMapsToWorldAndDerivesZOrigin) {
    TemporalMapConfig cfg = makeConfig();
    cfg.resolution = 0.4f;
    cfg.map_width = 16;
    cfg.map_height = 16;
    cfg.map_depth = 16;
    cfg.recenter_threshold_cells = 1000;
    cfg.z_recenter_threshold_cells = 1000;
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
    cfg.resolution = 0.4f;
    cfg.map_width = 16;
    cfg.map_height = 16;
    cfg.map_depth = 16;
    cfg.recenter_threshold_cells = 1000;
    cfg.z_recenter_threshold_cells = 1;
    cfg.use_free_space_clearing = false;
    TemporalOccupancyMap map(cfg);
    auto occ0 = makeNativeOccupancy(0, 0);
    occ0->classes[occ0->cellIndex(102, 100, 2)] = 3;  // local z=-1.84019
    auto snap0 = map.update(*occ0, makePose(0.0f, 0.0f, 0.0f));
    ASSERT_NE(snap0, nullptr);
    // Ego rises +0.8m; world cell (-1.84019) is now local z=-2.64019 = z index 0
    // center of native packet (origin_z=-2.84019). Recenter must shift map z by 2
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
    bad_size->width = 4;
    bad_size->height = 4;
    bad_size->depth = 4;  // size mismatch
    EXPECT_EQ(map.update(*bad_size, makePose(0, 0, 0)), nullptr);
    auto nan_grid = makeEmptyOccupancy(1, 0);
    nan_grid->origin_z = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(map.update(*nan_grid, makePose(0, 0, 0)), nullptr);
}

TEST(TemporalOccupancyMapTest, RejectsMixedPacketGridMetadata) {
    TemporalMapConfig cfg = makeConfig();
    cfg.resolution = 0.4f;
    cfg.map_width = 16;
    cfg.map_height = 16;
    cfg.map_depth = 16;
    cfg.recenter_threshold_cells = 1000;
    cfg.z_recenter_threshold_cells = 1000;
    TemporalOccupancyMap map(cfg);
    auto occ0 = makeNativeOccupancy(0, 0);
    occ0->classes[occ0->cellIndex(102, 100, 2)] = 3;
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto bad_z = makeNativeOccupancy(1, 0);
    bad_z->origin_z = 0.0f;
    bad_z->classes[bad_z->cellIndex(102, 100, 2)] = 1;
    EXPECT_EQ(map.update(*bad_z, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto bad_x = makeNativeOccupancy(2, 0);
    bad_x->origin_x += 0.4f;
    bad_x->classes[bad_x->cellIndex(102, 100, 2)] = 1;
    EXPECT_EQ(map.update(*bad_x, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto bad_voxel = makeNativeOccupancy(3, 0);
    bad_voxel->voxel_size = 0.2f;
    bad_voxel->classes[bad_voxel->cellIndex(102, 100, 2)] = 1;
    EXPECT_EQ(map.update(*bad_voxel, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto bad_dims = makeEmptyOccupancy(4, 0);
    setClass(*bad_dims, 25, 128, 15, 1);
    EXPECT_EQ(map.update(*bad_dims, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    EXPECT_EQ(map.classAtWorld(0.014207f, 0.2f, -1.84019f), 3);
}

// World point for OccupancyPacket voxel (25,128,15): (5.1, 0.1, 1.1).
constexpr float kObjX = 5.1f;
constexpr float kObjY = 0.1f;
constexpr float kObjZ = 1.1f;

}  // namespace

TEST(TemporalOccupancyMapTest, FirstFrameWritesCellAndStats) {
    TemporalOccupancyMap map(makeConfig());
    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);
    auto pose = makePose(0.0f, 0.0f, 0.0f);

    TemporalMapStats stats;
    auto snapshot = map.update(*occ, pose, &stats);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
    EXPECT_GT(map.confidenceAtWorld(kObjX, kObjY, kObjZ), 0.5f);
    EXPECT_EQ(stats.observed_occupied, 1u);
    // 64x64x32 map window at 0.2m overlaps SSC x in [0,6.4], y in [-6.4,6.4], z in [-2,4.4].
    EXPECT_EQ(stats.observed_empty + stats.observed_occupied,
              static_cast<size_t>(32 * 64 * 32));
    EXPECT_EQ(stats.retained_occupied, 0u);
    EXPECT_GE(stats.map_occupied, 1u);

    const int ix = static_cast<int>(std::floor((kObjX - snapshot->origin_x) / snapshot->resolution));
    const int iy = static_cast<int>(std::floor((kObjY - snapshot->origin_y) / snapshot->resolution));
    const int iz = static_cast<int>(std::floor((kObjZ - snapshot->origin_z) / snapshot->resolution));
    EXPECT_EQ(snapshot->classes[snapshot->index(ix, iy, iz)], 1);
    EXPECT_TRUE(snapshot->rgb.empty());
    EXPECT_FALSE(snapshot->hasColor());
}

TEST(TemporalOccupancyMapTest, FusesSameWorldCellAcrossEgoMotion) {
    TemporalOccupancyMap map(makeConfig());

    auto occ0 = makeEmptyOccupancy(0, 0);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    const float conf0 = map.confidenceAtWorld(kObjX, kObjY, kObjZ);

    // Ego moved +1m; world object at x=5.1m is now at ego x=4.1m.
    // Voxel x index: floor(4.1 / 0.2) = 20 gives p_l x = 4.1m at y=0.1,z=1.1.
    auto occ1 = makeEmptyOccupancy(1, 0);
    setClass(*occ1, 20, 128, 15, 1);
    TemporalMapStats stats;
    auto snapshot = map.update(*occ1, makePose(1.0f, 0.0f, 0.0f), &stats);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
    EXPECT_GT(map.confidenceAtWorld(kObjX, kObjY, kObjZ), conf0);
    EXPECT_EQ(stats.map_occupied, 1u + 0u);  // only one fused occupied cell
}

TEST(TemporalOccupancyMapTest, RetainsHistoryOutsideCurrentFootprint) {
    TemporalOccupancyMap map(makeConfig());
    auto occ0 = makeEmptyOccupancy(0, 0);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    // Ego moves +6m: world object (x=5.1) is now behind the ego (x=-0.9),
    // outside SSC-RS x>=0 footprint. Empty current frame must not touch it.
    auto occ1 = makeEmptyOccupancy(1, 0);
    TemporalMapStats stats;
    auto snapshot = map.update(*occ1, makePose(6.0f, 0.0f, 0.0f), &stats);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
    EXPECT_GT(stats.retained_occupied, 0u);
}

TEST(TemporalOccupancyMapTest, ObservedEmptyClearsCellOverFrames) {
    TemporalOccupancyMap map(makeConfig());
    auto occ0 = makeEmptyOccupancy(0, 0);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    const float conf0 = map.confidenceAtWorld(kObjX, kObjY, kObjZ);

    auto occ_empty = makeEmptyOccupancy(1, 0);
    ASSERT_NE(map.update(*occ_empty, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 0);
    const float conf1 = map.confidenceAtWorld(kObjX, kObjY, kObjZ);
    EXPECT_NEAR(conf1, conf0 - 0.35f, 0.03f);

    ASSERT_NE(map.update(*occ_empty, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 0);
    EXPECT_FLOAT_EQ(map.confidenceAtWorld(kObjX, kObjY, kObjZ), 0.0f);
}

TEST(TemporalOccupancyMapTest, ConflictDoesNotFlipImmediately) {
    TemporalOccupancyMap map(makeConfig());
    auto occ1 = makeEmptyOccupancy(0, 0);
    setClass(*occ1, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ1, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    ASSERT_NE(map.update(*occ1, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    const float before = map.confidenceAtWorld(kObjX, kObjY, kObjZ);
    EXPECT_GT(before, 0.7f);

    auto occ2 = makeEmptyOccupancy(2, 0);
    setClass(*occ2, 25, 128, 15, 2);
    ASSERT_NE(map.update(*occ2, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
    EXPECT_NEAR(map.confidenceAtWorld(kObjX, kObjY, kObjZ), before - 0.30f, 0.03f);

    // Repeated conflicts eventually switch the class.
    ASSERT_NE(map.update(*occ2, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    ASSERT_NE(map.update(*occ2, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 2);
}

TEST(TemporalOccupancyMapTest, TimeDecayClearsStaleCell) {
    TemporalMapConfig cfg = makeConfig();
    cfg.use_free_space_clearing = false;
    cfg.decay_half_life_s = 1.0f;
    cfg.decay_sweep_interval_frames = 1;
    TemporalOccupancyMap map(cfg);

    auto occ0 = makeEmptyOccupancy(0, 1000000000ULL);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);

    auto occ_late = makeEmptyOccupancy(1, 11000000000ULL);
    ASSERT_NE(map.update(*occ_late, makePose(0.0f, 0.0f, 0.0f)), nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 0);
    EXPECT_LT(map.confidenceAtWorld(kObjX, kObjY, kObjZ), 0.02f);
}

TEST(TemporalOccupancyMapTest, RecenterXYShiftsHistoryAndDropsOldCells) {
    TemporalMapConfig cfg = makeConfig();
    cfg.use_free_space_clearing = false;
    cfg.recenter_threshold_cells = 4;
    TemporalOccupancyMap map(cfg);

    auto occ0 = makeEmptyOccupancy(0, 0);
    // SSC x=0 center: world x=0.1; SSC x=25 center: world x=5.1.
    setClass(*occ0, 0, 128, 15, 2);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto occ_empty = makeEmptyOccupancy(1, 0);
    TemporalMapStats stats;
    auto snapshot = map.update(*occ_empty, makePose(10.0f, 0.0f, 0.0f), &stats);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_GE(stats.recenter_count, 1);
    EXPECT_NEAR(snapshot->origin_x, 3.6f, 0.01f);
    EXPECT_EQ(map.classAtWorld(0.1f, kObjY, kObjZ), 0);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
}

TEST(TemporalOccupancyMapTest, RecenterZKeepsSscRangeAligned) {
    TemporalMapConfig cfg = makeConfig();
    cfg.use_free_space_clearing = false;
    cfg.z_recenter_threshold_cells = 4;
    TemporalOccupancyMap map(cfg);

    auto occ0 = makeEmptyOccupancy(0, 0);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto occ_empty = makeEmptyOccupancy(1, 0);
    auto snapshot = map.update(*occ_empty, makePose(0.0f, 0.0f, 2.0f));
    ASSERT_NE(snapshot, nullptr);
    EXPECT_LE(std::fabs(2.0f - snapshot->origin_z - 2.0f), cfg.resolution + 1e-4f);
    EXPECT_GE(snapshot->origin_z, 0.0f);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 1);
}

TEST(TemporalOccupancyMapTest, ResetMapClearsHistoryAndRecenters) {
    TemporalOccupancyMap map(makeConfig());
    auto occ0 = makeEmptyOccupancy(0, 0);
    setClass(*occ0, 25, 128, 15, 1);
    ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    auto occ1 = makeEmptyOccupancy(1, 0);
    auto pose = makePose(20.0f, 0.0f, 0.0f, 0.0f, true, true);
    auto snapshot = map.update(*occ1, pose);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 0);
    EXPECT_NEAR(snapshot->origin_x, 20.0f - 6.4f, 0.01f);
    EXPECT_EQ(snapshot->classes[snapshot->index(32, 32, 10)], 0);
}

TEST(TemporalOccupancyMapTest, InvalidInputsReturnNullAndEmptyIsValid) {
    TemporalOccupancyMap map(makeConfig());
    auto occ = makeEmptyOccupancy(0, 0);

    auto invalid_pose = makePose(0.0f, 0.0f, 0.0f, 0.0f, false);
    EXPECT_EQ(map.update(*occ, invalid_pose), nullptr);

    auto nan_pose = makePose(0.0f, 0.0f, 0.0f);
    nan_pose.transform[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(map.update(*occ, nan_pose), nullptr);

    auto bad_occ = std::make_shared<OccupancyPacket>();
    bad_occ->classes.assign(10, 0);
    EXPECT_EQ(map.update(*bad_occ, makePose(0.0f, 0.0f, 0.0f)), nullptr);

    TemporalMapStats stats;
    auto snapshot = map.update(*occ, makePose(0.0f, 0.0f, 0.0f), &stats);
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(stats.map_occupied, 0u);
    EXPECT_EQ(stats.observed_occupied, 0u);
    bool all_zero = true;
    for (uint8_t v : snapshot->classes) {
        if (v != 0) {
            all_zero = false;
            break;
        }
    }
    EXPECT_TRUE(all_zero);

    map.reset();
    EXPECT_FALSE(map.initialized());
    EXPECT_EQ(map.classAtWorld(kObjX, kObjY, kObjZ), 0);
    EXPECT_FLOAT_EQ(map.confidenceAtWorld(kObjX, kObjY, kObjZ), 0.0f);
}

TEST(TemporalOccupancyMapTest, RecenterBeyondMapExtentClearsSafely) {
    auto checkAxis = [](float tx, float ty, float tz) {
        TemporalMapConfig cfg = makeConfig();
        cfg.use_free_space_clearing = false;
        cfg.recenter_threshold_cells = 4;
        cfg.z_recenter_threshold_cells = 4;
        TemporalOccupancyMap map(cfg);
        auto occ0 = makeEmptyOccupancy(0, 0);
        setClass(*occ0, 25, 128, 15, 1);
        ASSERT_NE(map.update(*occ0, makePose(0.0f, 0.0f, 0.0f)), nullptr);

        auto occ1 = makeEmptyOccupancy(1, 0);
        auto snapshot = map.update(*occ1, makePose(tx, ty, tz));
        ASSERT_NE(snapshot, nullptr);
        EXPECT_TRUE(snapshot->width == 64 && snapshot->height == 64 &&
                    snapshot->depth == 32);
        // Ego-centered re-anchor within one cell quantization.
        EXPECT_LE(std::fabs(snapshot->origin_x - (tx - 6.4f)), cfg.resolution + 1e-3f);
        EXPECT_LE(std::fabs(snapshot->origin_y - (ty - 6.4f)), cfg.resolution + 1e-3f);
        EXPECT_LE(std::fabs(snapshot->origin_z - (tz - 2.0f)), cfg.resolution + 1e-3f);
        bool all_zero = true;
        for (uint8_t v : snapshot->classes) {
            if (v != 0) {
                all_zero = false;
                break;
            }
        }
        EXPECT_TRUE(all_zero);
    };
    checkAxis(13.0f, 0.0f, 0.0f);   // > map x extent (64 * 0.2 = 12.8 m)
    checkAxis(0.0f, 13.0f, 0.0f);   // > map y extent
    checkAxis(0.0f, 0.0f, 20.0f);   // > map z extent (32 * 0.2 = 6.4 m)
}

TEST(TemporalOccupancyMapTest, CameraColorProjectionAndOcclusion) {
    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.use_free_space_clearing = true;
    TemporalOccupancyMap map(cfg);

    std::vector<uint8_t> rgb(8u * 8u * 3u, 0);
    auto setPixel = [&](int u, int v, uint8_t r, uint8_t g, uint8_t b) {
        const size_t p = (static_cast<size_t>(v) * 8u + static_cast<size_t>(u)) * 3u;
        rgb[p] = r; rgb[p + 1] = g; rgb[p + 2] = b;
    };
    setPixel(4, 0, 200, 10, 20);   // winner ray for voxels A (near) and B (far)
    setPixel(1, 1, 10, 180, 30);   // voxel C

    lidar_core::core::CameraColorObservation camera;
    camera.rgb = rgb.data();
    camera.width = 8;
    camera.height = 8;
    camera.min_depth = 0.5f;
    camera.projection = std::array<float, 12>{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0};

    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);  // A: p=(5.1,0.1,1.1), depth 1.1, pixel (4,0)
    setClass(*occ, 29, 128, 16, 1);  // B: p=(5.9,0.1,1.3), depth 1.3, same pixel (4,0)
    setClass(*occ, 8, 135, 15, 1);   // C: p=(1.7,1.5,1.1), pixel (1,1)

    TemporalMapStats stats;
    auto snapshot = map.update(*occ, makePose(0.0f, 0.0f, 0.0f), &stats, &camera);
    ASSERT_NE(snapshot, nullptr);
    ASSERT_TRUE(snapshot->hasColor());
    EXPECT_EQ(stats.color_updated, 2u);

    auto cell = [&](float wx, float wy, float wz) -> size_t {
        const int ix = static_cast<int>(std::floor((wx - snapshot->origin_x) / snapshot->resolution));
        const int iy = static_cast<int>(std::floor((wy - snapshot->origin_y) / snapshot->resolution));
        const int iz = static_cast<int>(std::floor((wz - snapshot->origin_z) / snapshot->resolution));
        return snapshot->index(ix, iy, iz);
    };
    const size_t idx_a = cell(5.1f, 0.1f, 1.1f);
    const size_t idx_b = cell(5.9f, 0.1f, 1.3f);
    const size_t idx_c = cell(1.7f, 1.5f, 1.1f);
    EXPECT_EQ(snapshot->color_valid[idx_a], 1);
    EXPECT_EQ(snapshot->rgb[idx_a * 3u + 0u], 200);
    EXPECT_EQ(snapshot->rgb[idx_a * 3u + 1u], 10);
    EXPECT_EQ(snapshot->rgb[idx_a * 3u + 2u], 20);
    EXPECT_EQ(snapshot->color_valid[idx_b], 0);
    EXPECT_EQ(snapshot->color_valid[idx_c], 1);
    EXPECT_EQ(snapshot->rgb[idx_c * 3u + 0u], 10);
    EXPECT_EQ(snapshot->rgb[idx_c * 3u + 1u], 180);
    EXPECT_EQ(snapshot->rgb[idx_c * 3u + 2u], 30);

    // Color persists when a later frame does not observe the cells
    // (ego moved +6m: the world cell is behind the SSC forward footprint).
    auto occ_empty = makeEmptyOccupancy(1, 0);
    auto snapshot2 = map.update(*occ_empty, makePose(6.0f, 0.0f, 0.0f), nullptr, nullptr);
    ASSERT_NE(snapshot2, nullptr);
    ASSERT_TRUE(snapshot2->hasColor());
    EXPECT_EQ(snapshot2->color_valid[idx_a], 1);
    EXPECT_EQ(snapshot2->rgb[idx_a * 3u + 0u], 200);

    // Empty observations of the cell clear occupancy and its color.
    map.update(*occ_empty, makePose(0.0f, 0.0f, 0.0f), nullptr, nullptr);
    auto snapshot3 = map.update(*occ_empty, makePose(0.0f, 0.0f, 0.0f), nullptr, nullptr);
    ASSERT_NE(snapshot3, nullptr);
    EXPECT_EQ(map.classAtWorld(5.1f, 0.1f, 1.1f), 0);
    EXPECT_EQ(snapshot3->color_valid[idx_a], 0);
}

TEST(TemporalOccupancyMapTest, CameraColorDisabledAndShiftColorConsistency) {
    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);
    std::vector<uint8_t> rgb(8u * 8u * 3u, 7);
    lidar_core::core::CameraColorObservation camera;
    camera.rgb = rgb.data();
    camera.width = 8;
    camera.height = 8;
    camera.projection = std::array<float, 12>{
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

    TemporalOccupancyMap disabled(makeConfig());
    auto snap_disabled = disabled.update(*occ, makePose(0.0f, 0.0f, 0.0f), nullptr, &camera);
    ASSERT_NE(snap_disabled, nullptr);
    EXPECT_FALSE(snap_disabled->hasColor());

    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.use_free_space_clearing = false;
    cfg.recenter_threshold_cells = 4;
    TemporalOccupancyMap map(cfg);
    auto snap0 = map.update(*occ, makePose(0.0f, 0.0f, 0.0f), nullptr, &camera);
    ASSERT_NE(snap0, nullptr);
    ASSERT_TRUE(snap0->hasColor());
    const int ix0 = static_cast<int>(std::floor((5.1f - snap0->origin_x) / snap0->resolution));
    const int iy0 = static_cast<int>(std::floor((0.1f - snap0->origin_y) / snap0->resolution));
    const int iz0 = static_cast<int>(std::floor((1.1f - snap0->origin_z) / snap0->resolution));
    const size_t idx0 = snap0->index(ix0, iy0, iz0);
    EXPECT_EQ(snap0->color_valid[idx0], 1);
    EXPECT_EQ(snap0->rgb[idx0 * 3u + 0u], 7);

    auto occ_empty = makeEmptyOccupancy(1, 0);
    auto snap1 = map.update(*occ_empty, makePose(10.0f, 0.0f, 0.0f), nullptr, nullptr);
    ASSERT_NE(snap1, nullptr);
    ASSERT_TRUE(snap1->hasColor());
    const int ix1 = static_cast<int>(std::floor((5.1f - snap1->origin_x) / snap1->resolution));
    const size_t idx1 = snap1->index(ix1, iy0, iz0);
    EXPECT_EQ(snap1->color_valid[idx1], 1);
    EXPECT_EQ(snap1->rgb[idx1 * 3u + 0u], 7);

    // reset_map reinitializes colors as empty.
    auto reset_pose = makePose(20.0f, 0.0f, 0.0f, 0.0f, true, true);
    auto snap2 = map.update(*occ_empty, reset_pose, nullptr, nullptr);
    ASSERT_NE(snap2, nullptr);
    ASSERT_TRUE(snap2->hasColor());
    for (uint8_t v : snap2->color_valid) {
        EXPECT_EQ(v, 0);
    }
}

TEST(TemporalOccupancyMapTest, DecaySweepClearsSnapshotColor) {
    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.use_free_space_clearing = false;
    cfg.decay_half_life_s = 1.0f;
    cfg.decay_sweep_interval_frames = 1;
    TemporalOccupancyMap map(cfg);

    std::vector<uint8_t> rgb(8u * 8u * 3u, 0);
    rgb[(0u * 8u + 4u) * 3u + 0u] = 200;
    rgb[(0u * 8u + 4u) * 3u + 1u] = 10;
    rgb[(0u * 8u + 4u) * 3u + 2u] = 20;
    lidar_core::core::CameraColorObservation camera;
    camera.rgb = rgb.data();
    camera.width = 8;
    camera.height = 8;
    camera.min_depth = 0.5f;
    camera.projection = std::array<float, 12>{
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

    auto occ0 = makeEmptyOccupancy(0, 1000000000ULL);
    setClass(*occ0, 25, 128, 15, 1);
    auto snap0 = map.update(*occ0, makePose(0.0f, 0.0f, 0.0f), nullptr, &camera);
    ASSERT_NE(snap0, nullptr);
    ASSERT_TRUE(snap0->hasColor());
    const int ix = static_cast<int>(std::floor((5.1f - snap0->origin_x) / snap0->resolution));
    const int iy = static_cast<int>(std::floor((0.1f - snap0->origin_y) / snap0->resolution));
    const int iz = static_cast<int>(std::floor((1.1f - snap0->origin_z) / snap0->resolution));
    const size_t idx = snap0->index(ix, iy, iz);
    EXPECT_EQ(snap0->color_valid[idx], 1);

    auto occ1 = makeEmptyOccupancy(1, 11000000000ULL);
    TemporalMapStats stats;
    auto snap1 = map.update(*occ1, makePose(0.0f, 0.0f, 0.0f), &stats, nullptr);
    ASSERT_NE(snap1, nullptr);
    ASSERT_TRUE(snap1->hasColor());
    EXPECT_EQ(snap1->classes[idx], 0);
    EXPECT_EQ(snap1->color_valid[idx], 0);
    EXPECT_EQ(snap1->rgb[idx * 3u + 0u], 0);
    EXPECT_EQ(snap1->rgb[idx * 3u + 1u], 0);
    EXPECT_EQ(snap1->rgb[idx * 3u + 2u], 0);
}

TEST(TemporalOccupancyMapTest, MultiCameraColorPriorityAndInvalidSkipped) {
    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.use_free_space_clearing = false;
    TemporalOccupancyMap map(cfg);
    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);

    std::vector<uint8_t> rgb0(8u * 8u * 3u, 0);
    std::vector<uint8_t> rgb1(8u * 8u * 3u, 0);
    const size_t pix = (0u * 8u + 4u) * 3u;
    rgb0[pix + 0] = 200; rgb0[pix + 1] = 0; rgb0[pix + 2] = 0;
    rgb1[pix + 0] = 0; rgb1[pix + 1] = 0; rgb1[pix + 2] = 200;
    const std::array<float, 12> proj{
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    lidar_core::core::CameraColorObservation view0;
    view0.rgb = rgb0.data(); view0.width = 8; view0.height = 8;
    view0.min_depth = 0.5f; view0.projection = proj;
    lidar_core::core::CameraColorObservation view1;
    view1.rgb = rgb1.data(); view1.width = 8; view1.height = 8;
    view1.min_depth = 0.5f; view1.projection = proj;
    lidar_core::core::CameraColorObservation invalid;
    invalid.rgb = nullptr; invalid.width = 8; invalid.height = 8;

    TemporalMapStats stats;
    auto snapshot = map.updateWithCameras(*occ, makePose(0.0f, 0.0f, 0.0f), &stats,
                                          {invalid, view0, view1});
    ASSERT_NE(snapshot, nullptr);
    ASSERT_TRUE(snapshot->hasColor());
    const int ix = static_cast<int>(std::floor((5.1f - snapshot->origin_x) / snapshot->resolution));
    const int iy = static_cast<int>(std::floor((0.1f - snapshot->origin_y) / snapshot->resolution));
    const int iz = static_cast<int>(std::floor((1.1f - snapshot->origin_z) / snapshot->resolution));
    const size_t idx = snapshot->index(ix, iy, iz);
    EXPECT_EQ(snapshot->color_valid[idx], 1);
    // First valid view has highest priority (processed last).
    EXPECT_EQ(snapshot->rgb[idx * 3u + 0u], 200);
    EXPECT_EQ(snapshot->rgb[idx * 3u + 1u], 0);
    EXPECT_EQ(snapshot->rgb[idx * 3u + 2u], 0);
    EXPECT_GE(stats.color_updated, 1u);
}

TEST(TemporalOccupancyMapTest, SurfaceOnlyColorSkipsInteriorVoxel) {
    auto makeBlock = [&]() {
        auto occ = makeEmptyOccupancy(0, 0);
        for (int dx = 0; dx < 3; ++dx) {
            for (int dy = 0; dy < 3; ++dy) {
                for (int dz = 0; dz < 3; ++dz) {
                    setClass(*occ, 24 + dx, 127 + dy, 14 + dz, 1);
                }
            }
        }
        return occ;
    };
    const int kW = 1000;
    const int kH = 1000;
    std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3u, 0);
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
        rgb[i * 3u + 0u] = 200;
        rgb[i * 3u + 1u] = 100;
        rgb[i * 3u + 2u] = 50;
    }
    lidar_core::core::CameraColorObservation cam;
    cam.rgb = rgb.data();
    cam.width = kW;
    cam.height = kH;
    cam.min_depth = 0.5f;
    cam.projection = {100, 0, 0, 0, 0, 100, 0, 0, 0, 0, 1, 0};

    auto occ = makeBlock();
    TemporalMapConfig all_cfg = makeConfig();
    all_cfg.enable_color = true;
    all_cfg.color_surface_only = false;
    TemporalOccupancyMap all_map(all_cfg);
    auto all_snap = all_map.update(*occ, makePose(0, 0, 0), nullptr, &cam);
    ASSERT_NE(all_snap, nullptr);

    TemporalMapConfig surf_cfg = makeConfig();
    surf_cfg.enable_color = true;
    surf_cfg.color_surface_only = true;
    TemporalOccupancyMap surf_map(surf_cfg);
    TemporalMapStats surf_stats;
    auto surf_snap = surf_map.update(*occ, makePose(0, 0, 0), &surf_stats, &cam);
    ASSERT_NE(surf_snap, nullptr);
    EXPECT_GT(surf_stats.color_updated, 0u);
    auto cell = [&](const std::shared_ptr<const TemporalOccupancySnapshot>& s,
                    float wx, float wy, float wz) {
        const int ix = static_cast<int>(std::floor((wx - s->origin_x) / s->resolution));
        const int iy = static_cast<int>(std::floor((wy - s->origin_y) / s->resolution));
        const int iz = static_cast<int>(std::floor((wz - s->origin_z) / s->resolution));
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
        rgb[p] = r;
        rgb[p + 1] = g;
        rgb[p + 2] = b;
    };
    setPixel(4, 0, 255, 255, 255);
    setPixel(1, 1, 10, 180, 30);
    lidar_core::core::CameraColorObservation cam;
    cam.rgb = rgb.data();
    cam.width = 8;
    cam.height = 8;
    cam.min_depth = 0.5f;
    cam.projection = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

    auto occ = makeEmptyOccupancy(0, 0);
    setClass(*occ, 25, 128, 15, 1);
    setClass(*occ, 8, 135, 15, 1);
    TemporalMapStats stats;
    auto snap = map.update(*occ, makePose(0, 0, 0), &stats, &cam);
    ASSERT_NE(snap, nullptr);
    ASSERT_TRUE(snap->hasColor());
    EXPECT_EQ(stats.color_updated, 1u);
    auto cell = [&](float wx, float wy, float wz) {
        const int ix = static_cast<int>(std::floor((wx - snap->origin_x) / snap->resolution));
        const int iy = static_cast<int>(std::floor((wy - snap->origin_y) / snap->resolution));
        const int iz = static_cast<int>(std::floor((wz - snap->origin_z) / snap->resolution));
        return snap->index(ix, iy, iz);
    };
    EXPECT_EQ(snap->color_valid[cell(5.1f, 0.1f, 1.1f)], 0);
    const size_t c_idx = cell(1.7f, 1.5f, 1.1f);
    EXPECT_EQ(snap->color_valid[c_idx], 1);
    EXPECT_EQ(snap->rgb[c_idx * 3u + 1u], 180);
}
