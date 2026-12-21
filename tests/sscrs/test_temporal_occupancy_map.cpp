#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

#include "lidar_core/core/packet.h"
#include "lidar_core/core/temporal_map_types.hpp"
#include "nodes/mapping/temporal_occupancy_map.h"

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
