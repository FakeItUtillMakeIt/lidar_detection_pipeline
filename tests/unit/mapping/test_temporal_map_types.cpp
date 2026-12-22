#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"

namespace {

using lidar_core::core::EgoPosePacket;
using lidar_core::core::PoseSource;
using lidar_core::core::TemporalOccupancyPacket;
using lidar_core::core::TemporalOccupancySnapshot;
using lidar_core::core::Transform4f;

Transform4f makeYawTransform(float tx, float ty, float tz, float yaw) {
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
    return t;
}

}  // namespace

TEST(TemporalMapTypes, EgoPoseDefaultsAndClone) {
    EgoPosePacket pose;
    const Transform4f identity = lidar_core::core::identityTransform();
    EXPECT_EQ(pose.transform, identity);
    EXPECT_FALSE(pose.valid);
    EXPECT_EQ(pose.source, PoseSource::LidarOdometry);
    EXPECT_FALSE(pose.degraded);
    EXPECT_FALSE(pose.reset_map);

    pose.valid = true;
    pose.source = PoseSource::External;
    pose.transform[3] = 5.0f;
    pose.degraded = true;
    pose.reset_map = true;
    pose.frame_id = 42;
    pose.timestamp_ns = 123;

    auto cloned_base = pose.clone();
    auto cloned = std::dynamic_pointer_cast<EgoPosePacket>(cloned_base);
    ASSERT_NE(cloned, nullptr);
    EXPECT_TRUE(cloned->valid);
    EXPECT_EQ(cloned->source, PoseSource::External);
    EXPECT_FLOAT_EQ(cloned->transform[3], 5.0f);
    EXPECT_TRUE(cloned->degraded);
    EXPECT_TRUE(cloned->reset_map);
    EXPECT_EQ(cloned->frame_id, 42u);
    EXPECT_EQ(cloned->timestamp_ns, 123u);

    pose.transform[3] = 9.0f;
    EXPECT_FLOAT_EQ(cloned->transform[3], 5.0f);
}

TEST(TemporalMapTypes, TransformHelpersComposeAndPoint) {
    const Transform4f yaw90 = makeYawTransform(1.0f, 2.0f, 3.0f, static_cast<float>(M_PI / 2.0));
    const Transform4f translation = lidar_core::core::identityTransform();
    Transform4f tr = translation;
    tr[3] = 10.0f;

    const Transform4f composed = lidar_core::core::composeTransform(yaw90, tr);
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    // compose(yaw90, translation) applies translation first then yaw90.
    // p=(0,0,0) -> translation -> (10,0,0) -> yaw90*10 + t = (1, 12, 3)
    lidar_core::core::transformPoint(composed, 0.0f, 0.0f, 0.0f, ox, oy, oz);
    EXPECT_NEAR(ox, 1.0f, 1e-4f);
    EXPECT_NEAR(oy, 12.0f, 1e-4f);
    EXPECT_NEAR(oz, 3.0f, 1e-4f);

    lidar_core::core::transformPoint(yaw90, 1.0f, 0.0f, 0.0f, ox, oy, oz);
    EXPECT_NEAR(ox, 1.0f, 1e-4f);
    EXPECT_NEAR(oy, 3.0f, 1e-4f);
    EXPECT_NEAR(oz, 3.0f, 1e-4f);

    EXPECT_NEAR(lidar_core::core::yawFromTransform(yaw90), M_PI / 2.0, 1e-4f);
    EXPECT_TRUE(lidar_core::core::isFiniteTransform(yaw90));
    Transform4f bad = yaw90;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(lidar_core::core::isFiniteTransform(bad));
}

TEST(TemporalMapTypes, TransformDifferences) {
    const Transform4f a = makeYawTransform(0.0f, 0.0f, 0.0f, 0.0f);
    const Transform4f b = makeYawTransform(3.0f, 4.0f, 0.0f, static_cast<float>(M_PI / 2.0));
    EXPECT_NEAR(lidar_core::core::transformTranslationDiff(a, b), 5.0, 1e-4);
    EXPECT_NEAR(lidar_core::core::transformRotationDiffDeg(a, b), 90.0, 1e-3);
    EXPECT_NEAR(lidar_core::core::transformRotationDiffDeg(a, a), 0.0, 1e-3);
}

TEST(TemporalMapTypes, SnapshotIndexAndColorCheck) {
    TemporalOccupancySnapshot snapshot;
    snapshot.width = 4;
    snapshot.height = 5;
    snapshot.depth = 6;
    snapshot.classes.assign(4u * 5u * 6u, 0);
    EXPECT_EQ(snapshot.index(2, 3, 4), (2u * 5u + 3u) * 6u + 4u);
    EXPECT_FALSE(snapshot.hasColor());

    snapshot.rgb.assign(snapshot.classes.size() * 3u, 0);
    snapshot.color_valid.assign(snapshot.classes.size(), 0);
    EXPECT_TRUE(snapshot.hasColor());
    snapshot.color_valid.pop_back();
    EXPECT_FALSE(snapshot.hasColor());
}

TEST(TemporalMapTypes, TemporalPacketCloneSharesSnapshot) {
    TemporalOccupancyPacket packet;
    auto snapshot = std::make_shared<TemporalOccupancySnapshot>();
    snapshot->width = 2;
    snapshot->height = 2;
    snapshot->depth = 2;
    snapshot->classes.assign(8, 0);
    packet.snapshot = snapshot;
    packet.frame_id = 7;
    packet.ego_x = 1.0f;
    packet.ego_yaw = 0.5f;
    packet.pose_source = PoseSource::External;

    auto cloned_base = packet.clone();
    auto cloned = std::dynamic_pointer_cast<TemporalOccupancyPacket>(cloned_base);
    ASSERT_NE(cloned, nullptr);
    ASSERT_NE(cloned->snapshot, nullptr);
    EXPECT_EQ(cloned->snapshot.get(), packet.snapshot.get());
    EXPECT_EQ(cloned->frame_id, 7u);
    EXPECT_FLOAT_EQ(cloned->ego_x, 1.0f);
    EXPECT_FLOAT_EQ(cloned->ego_yaw, 0.5f);
    EXPECT_EQ(cloned->pose_source, PoseSource::External);
    EXPECT_NE(cloned.get(), &packet);
}
