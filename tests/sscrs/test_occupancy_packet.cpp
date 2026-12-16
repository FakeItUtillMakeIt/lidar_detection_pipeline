#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/core/packet.h"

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
