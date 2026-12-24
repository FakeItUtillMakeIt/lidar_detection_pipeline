#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/localization/lidar_odometry.h"
#include "nodes/localization/submap_odometry.h"

namespace {

using lidar_core::core::PointXYZI;
using lidar_core::core::Transform4f;
using lidar_core::nodes::LidarOdometry;
using lidar_core::nodes::LidarOdometryConfig;
using lidar_core::nodes::LidarOdometryResult;

Transform4f makeVehiclePose(float tx, float ty, float tz, float yaw) {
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

PointXYZI makePoint(float x, float y, float z) {
    PointXYZI p;
    p.x = x;
    p.y = y;
    p.z = z;
    p.intensity = 0.0f;
    return p;
}

std::vector<PointXYZI> makeCloud() {
    std::vector<PointXYZI> pts;
    // Dense ground plane.
    for (float x = -8.0f; x <= 8.001f; x += 0.5f) {
        for (float y = -8.0f; y <= 8.001f; y += 0.5f) {
            pts.push_back(makePoint(x, y, 0.0f));
        }
    }
    // Walls x = +/-6 and y = +/-6.
    for (float y = -8.0f; y <= 8.001f; y += 0.5f) {
        for (float z = 0.0f; z <= 4.001f; z += 0.5f) {
            pts.push_back(makePoint(6.0f, y, z));
            pts.push_back(makePoint(-6.0f, y, z));
        }
    }
    for (float x = -8.0f; x <= 8.001f; x += 0.5f) {
        for (float z = 0.0f; z <= 4.001f; z += 0.5f) {
            pts.push_back(makePoint(x, 6.0f, z));
            pts.push_back(makePoint(x, -6.0f, z));
        }
    }
    // Deterministic interior points for non-degenerate geometry.
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist_xy(-7.0f, 7.0f);
    std::uniform_real_distribution<float> dist_z(0.2f, 3.5f);
    for (int i = 0; i < 1500; ++i) {
        pts.push_back(makePoint(dist_xy(rng), dist_xy(rng), dist_z(rng)));
    }
    return pts;
}

// Given T_world_curr (vehicle pose relative to world/previous frame) and world
// points P_prev in the previous ego frame, current frame points are
// P_curr = R^T (P_prev - t). The ICP target T_prev_curr then equals T_world_curr.
std::vector<PointXYZI> makeCurrentCloud(const std::vector<PointXYZI>& prev_world,
                                        const Transform4f& t_world_curr) {
    const float c = t_world_curr[0];
    const float s = t_world_curr[4];
    const float tx = t_world_curr[3];
    const float ty = t_world_curr[7];
    const float tz = t_world_curr[11];
    std::vector<PointXYZI> out;
    out.reserve(prev_world.size());
    for (const auto& p : prev_world) {
        const float dx = p.x - tx;
        const float dy = p.y - ty;
        const float dz = p.z - tz;
        // R^T for rotation [[c,-s,0],[s,c,0],[0,0,1]].
        out.push_back(makePoint(c * dx + s * dy, -s * dx + c * dy, dz));
    }
    return out;
}

bool allFinite(const Transform4f& t) {
    for (float v : t) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

}  // namespace

TEST(LidarOdometryTest, FirstCallReturnsIdentityAndIsNotDegraded) {
    LidarOdometry odom;
    const auto result = odom.estimate(makeCloud());
    EXPECT_TRUE(result.success);
    EXPECT_FALSE(result.degraded);
    const Transform4f identity = lidar_core::core::identityTransform();
    EXPECT_EQ(result.transform, identity);
}

LidarOdometryConfig makeRecoveryConfig() {
    LidarOdometryConfig cfg;
    cfg.max_translation = 3.5f;  // synthetic recovery covers 0.5-3m motions
    return cfg;
}

TEST(LidarOdometryTest, RecoversKnownTranslation) {
    const auto cloud_prev = makeCloud();
    for (const auto& delta : {std::array<float, 3>{0.5f, -0.3f, 0.0f},
                              std::array<float, 3>{1.0f, 0.0f, 0.0f},
                              std::array<float, 3>{2.0f, 0.5f, 0.0f}}) {
        LidarOdometry odom(makeRecoveryConfig());
        auto first = odom.estimate(cloud_prev);
        ASSERT_TRUE(first.success);

        const Transform4f vehicle =
            makeVehiclePose(delta[0], delta[1], delta[2], 0.0f);
        const auto cloud_curr = makeCurrentCloud(cloud_prev, vehicle);
        const auto result = odom.estimate(cloud_curr);
        EXPECT_TRUE(result.success) << "delta=" << delta[0] << "," << delta[1];
        EXPECT_FALSE(result.degraded);
        EXPECT_LE(lidar_core::core::transformTranslationDiff(result.transform, vehicle),
                  0.15);
        EXPECT_LE(lidar_core::core::transformRotationDiffDeg(result.transform, vehicle),
                  2.0);
    }
}

TEST(LidarOdometryTest, RecoversKnownTranslationYaw) {
    const auto cloud_prev = makeCloud();
    LidarOdometry odom(makeRecoveryConfig());
    ASSERT_TRUE(odom.estimate(cloud_prev).success);

    const float yaw = 5.0f * static_cast<float>(M_PI / 180.0);
    const Transform4f vehicle = makeVehiclePose(1.0f, 0.2f, 0.0f, yaw);
    const auto cloud_curr = makeCurrentCloud(cloud_prev, vehicle);
    const auto result = odom.estimate(cloud_curr);
    EXPECT_TRUE(result.success);
    EXPECT_FALSE(result.degraded);
    EXPECT_LE(lidar_core::core::transformTranslationDiff(result.transform, vehicle),
              0.15);
    EXPECT_LE(lidar_core::core::transformRotationDiffDeg(result.transform, vehicle),
              2.0);
}

TEST(LidarOdometryTest, EmptyOrNanCloudDegradesSafely) {
    const auto cloud_prev = makeCloud();
    LidarOdometry odom;
    ASSERT_TRUE(odom.estimate(cloud_prev).success);

    const auto empty_result = odom.estimate({});
    EXPECT_FALSE(empty_result.success);
    EXPECT_TRUE(empty_result.degraded);
    EXPECT_TRUE(allFinite(empty_result.transform));

    std::vector<PointXYZI> nan_cloud(100, makePoint(
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN()));
    const auto nan_result = odom.estimate(nan_cloud);
    EXPECT_FALSE(nan_result.success);
    EXPECT_TRUE(nan_result.degraded);
    EXPECT_TRUE(allFinite(nan_result.transform));

    odom.reset();
    const auto after_reset = odom.estimate(cloud_prev);
    EXPECT_TRUE(after_reset.success);
    EXPECT_FALSE(after_reset.degraded);
    EXPECT_EQ(after_reset.transform, lidar_core::core::identityTransform());
}

TEST(LidarOdometryTest, RejectsExcessiveJump) {
    const auto cloud_prev = makeCloud();
    LidarOdometry odom;
    ASSERT_TRUE(odom.estimate(cloud_prev).success);

    const Transform4f vehicle = makeVehiclePose(10.0f, 0.0f, 0.0f, 0.0f);
    const auto cloud_curr = makeCurrentCloud(cloud_prev, vehicle);
    const auto result = odom.estimate(cloud_curr);
    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.degraded);
    EXPECT_TRUE(allFinite(result.transform));
}

TEST(LidarOdometryTest, RejectsLargeYawJump) {
    const auto cloud_prev = makeCloud();
    for (float yaw_deg : {25.0f, 45.0f, 90.0f}) {
        LidarOdometry odom(makeRecoveryConfig());
        ASSERT_TRUE(odom.estimate(cloud_prev).success);
        const float yaw = yaw_deg * static_cast<float>(M_PI / 180.0);
        const Transform4f vehicle = makeVehiclePose(1.0f, 0.2f, 0.0f, yaw);
        const auto cloud_curr = makeCurrentCloud(cloud_prev, vehicle);
        const auto result = odom.estimate(cloud_curr);
        EXPECT_FALSE(result.success) << "yaw=" << yaw_deg;
        EXPECT_TRUE(result.degraded) << "yaw=" << yaw_deg;
        EXPECT_TRUE(allFinite(result.transform)) << "yaw=" << yaw_deg;
    }
}

TEST(SubmapOdometryTest, RecoversLargeFirstStepAndRejectsMissingData) {
    LidarOdometryConfig cfg;
    cfg.max_translation = 7;
    cfg.max_correspondence = 1.45f;
    lidar_core::nodes::SubmapOdometry odom(cfg);
    std::vector<PointXYZI> world;
    for (int i = -100; i <= 100; ++i) {
        for (int j = -10; j <= 20; ++j) {
            world.push_back(makePoint(.15f*i, .4f*j, -1.8f));
            world.push_back(makePoint(.15f*i, 7.2f, .15f*j));
            world.push_back(makePoint(12.2f, .15f*i, .15f*j));
        }
    }
    ASSERT_TRUE(odom.estimate(world).success);
    EXPECT_TRUE(odom.estimate({}).degraded);
    auto pose = lidar_core::core::identityTransform();
    for (int i = 1; i <= 3; ++i) {
        const auto expected = makeVehiclePose(4.1f*i, -.2f*i, .04f*i, -.02f*i);
        const auto result = odom.estimate(makeCurrentCloud(world, expected));
        ASSERT_TRUE(result.success);
        pose = lidar_core::core::composeTransform(pose, result.transform);
        for (int k : {3, 7, 11}) EXPECT_NEAR(pose[k], expected[k], .1f);
        EXPECT_NEAR(pose[4], expected[4], .01f);
    }
}

TEST(SubmapOdometryTest, RejectsUnobservableMotionOnFlatGround) {
    lidar_core::nodes::SubmapOdometry odom({});
    std::vector<PointXYZI> ground;
    for (int i = -50; i <= 50; ++i)
        for (int j = -50; j <= 50; ++j)
            ground.push_back(makePoint(.2f*i, .2f*j, -1.8f));
    ASSERT_TRUE(odom.estimate(ground).success);
    const auto result = odom.estimate(ground);
    EXPECT_TRUE(result.degraded);
    EXPECT_FALSE(result.success);
}
