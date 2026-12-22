#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/messages/packet.h"

using lidar_core::core::BasePacket;
using lidar_core::core::OccupancyPacket;

TEST(OccupancyPacket, LayoutIndexMatchesXyzOrder) {
    OccupancyPacket packet;
    ASSERT_EQ(packet.classes.size(), 0u);
    packet.classes.assign(
        static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
            OccupancyPacket::kDepth,
        0);
    ASSERT_EQ(packet.classes.size(), 256u * 256u * 32u);

    packet.classes[OccupancyPacket::index(10, 20, 5)] = 7;
    EXPECT_EQ(packet.classes[(10 * 256 + 20) * 32 + 5], 7);
    EXPECT_EQ(OccupancyPacket::index(10, 20, 5),
              static_cast<size_t>((10 * 256 + 20) * 32 + 5));
    EXPECT_EQ(OccupancyPacket::kWidth, 256);
    EXPECT_EQ(OccupancyPacket::kHeight, 256);
    EXPECT_EQ(OccupancyPacket::kDepth, 32);
    EXPECT_FLOAT_EQ(OccupancyPacket::kVoxelSize, 0.2f);
    EXPECT_FLOAT_EQ(OccupancyPacket::kOriginX, 0.0f);
    EXPECT_FLOAT_EQ(OccupancyPacket::kOriginY, -25.6f);
    EXPECT_FLOAT_EQ(OccupancyPacket::kOriginZ, -2.0f);
}

TEST(OccupancyPacket, RuntimeGridMetadataDefaultsAndValidation) {
    OccupancyPacket p;
    EXPECT_EQ(p.width, 256);
    EXPECT_EQ(p.height, 256);
    EXPECT_EQ(p.depth, 32);
    EXPECT_FLOAT_EQ(p.voxel_size, 0.2f);
    EXPECT_FLOAT_EQ(p.origin_x, 0.0f);
    EXPECT_FLOAT_EQ(p.origin_y, -25.6f);
    EXPECT_FLOAT_EQ(p.origin_z, -2.0f);
    EXPECT_TRUE(p.gridValid());
    EXPECT_EQ(p.cellCount(), 256u * 256u * 32u);
    EXPECT_EQ(p.cellIndex(10, 20, 5), OccupancyPacket::index(10, 20, 5));

    p.width = 200;
    p.height = 200;
    p.depth = 16;
    p.voxel_size = 0.4f;
    p.origin_x = -40.985793f;
    p.origin_y = -40.0f;
    p.origin_z = -2.84019f;
    EXPECT_TRUE(p.gridValid());
    EXPECT_EQ(p.cellCount(), 200u * 200u * 16u);
    EXPECT_EQ(p.cellIndex(1, 2, 3), (1u * 200u + 2u) * 16u + 3u);

    p.voxel_size = 0.0f;
    EXPECT_FALSE(p.gridValid());
    p.voxel_size = 0.4f;
    p.depth = 0;
    EXPECT_FALSE(p.gridValid());
    p.depth = 16;
    p.origin_z = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(p.gridValid());
}

TEST(OccupancyPacket, ClonePreservesRuntimeGridMetadata) {
    OccupancyPacket p;
    p.width = 4;
    p.height = 3;
    p.depth = 2;
    p.voxel_size = 0.5f;
    p.origin_x = -1.0f;
    p.origin_y = 2.0f;
    p.origin_z = 0.25f;
    p.classes.assign(p.cellCount(), 0);
    p.classes[p.cellIndex(3, 2, 1)] = 7;
    auto cloned = std::dynamic_pointer_cast<OccupancyPacket>(p.clone());
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->width, 4);
    EXPECT_EQ(cloned->height, 3);
    EXPECT_EQ(cloned->depth, 2);
    EXPECT_FLOAT_EQ(cloned->voxel_size, 0.5f);
    EXPECT_FLOAT_EQ(cloned->origin_x, -1.0f);
    EXPECT_FLOAT_EQ(cloned->origin_y, 2.0f);
    EXPECT_FLOAT_EQ(cloned->origin_z, 0.25f);
    EXPECT_EQ(cloned->classes[cloned->cellIndex(3, 2, 1)], 7);
}

TEST(OccupancyPacket, CellCountAndGridValidRejectOverflowOrHugeGrids) {
    OccupancyPacket p;
    p.width = 1 << 30;
    p.height = 1 << 30;
    p.depth = 16;
    EXPECT_EQ(p.cellCount(), 0u);
    EXPECT_FALSE(p.gridValid());

    p.width = 100000;
    p.height = 100000;
    p.depth = 100000;
    EXPECT_FALSE(p.gridValid());
}

TEST(OccupancyPacket, CloneIsDeepCopy) {
    OccupancyPacket packet;
    packet.frame_id = 42;
    packet.timestamp_ns = 123456789;
    packet.classes.assign(
        static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
            OccupancyPacket::kDepth,
        3);
    packet.classes[OccupancyPacket::index(1, 2, 3)] = 9;

    std::shared_ptr<BasePacket> cloned_base = packet.clone();
    ASSERT_NE(cloned_base, nullptr);
    auto cloned = std::dynamic_pointer_cast<OccupancyPacket>(cloned_base);
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->frame_id, 42u);
    EXPECT_EQ(cloned->timestamp_ns, 123456789u);
    EXPECT_EQ(cloned->classes.size(), packet.classes.size());
    EXPECT_EQ(cloned->classes[OccupancyPacket::index(1, 2, 3)], 9);

    packet.classes[OccupancyPacket::index(1, 2, 3)] = 4;
    EXPECT_EQ(cloned->classes[OccupancyPacket::index(1, 2, 3)], 9);
    EXPECT_EQ(cloned->classes[OccupancyPacket::index(10, 20, 5)], 3);
    EXPECT_NE(cloned.get(), &packet);
}

TEST(FixtureIo, MaxAbsDiffHandlesEmptyAndDiff) {
    EXPECT_FLOAT_EQ(maxAbsDiff(std::vector<float>{}, std::vector<float>{}), 0.0f);
    EXPECT_FLOAT_EQ(maxAbsDiff(std::vector<float>{1.0f, 2.0f}, std::vector<float>{4.0f, 2.0f}),
                    3.0f);
    EXPECT_TRUE(std::isinf(maxAbsDiff(std::vector<float>{1.0f}, std::vector<float>{})));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isinf(maxAbsDiff(std::vector<float>{nan}, std::vector<float>{nan})));
}
