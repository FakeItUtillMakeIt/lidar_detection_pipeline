#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/localization/pose_estimator_node.h"

namespace {

using lidar_core::core::BasePacket;
using lidar_core::core::EgoPosePacket;
using lidar_core::core::PointCloudPacket;
using lidar_core::core::PointXYZI;
using lidar_core::core::PoseSource;
using lidar_core::core::Transform4f;
using lidar_core::nodes::PoseEstimatorConfig;
using lidar_core::nodes::PoseEstimatorMode;
using lidar_core::nodes::PoseEstimatorNode;

class TempDir {
public:
    TempDir() {
        char tmpl[] = "/tmp/opencode/pose_estimator_test_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) {
            path_ = created;
        }
    }
    ~TempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }
    bool valid() const { return !path_.empty(); }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

void writeFile(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    out << content;
}

template <typename PacketT>
class CaptureNode : public lidar_core::core::Node {
public:
    CaptureNode() : lidar_core::core::Node("CaptureNode") {}
    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<BasePacket> packet) override {
        auto typed = std::dynamic_pointer_cast<PacketT>(packet);
        if (!typed) return;
        packets.push_back(typed);
    }
    std::vector<std::shared_ptr<PacketT>> packets;
};

PointXYZI makePoint(float x, float y, float z) {
    PointXYZI p;
    p.x = x;
    p.y = y;
    p.z = z;
    p.intensity = 0.0f;
    return p;
}

std::vector<PointXYZI> makeSmallCloud() {
    std::vector<PointXYZI> pts;
    for (float x = -5.0f; x <= 5.001f; x += 0.5f) {
        for (float y = -5.0f; y <= 5.001f; y += 0.5f) {
            pts.push_back(makePoint(x, y, 0.0f));
        }
    }
    for (float y = -5.0f; y <= 5.001f; y += 0.5f) {
        for (float z = 0.0f; z <= 3.001f; z += 0.5f) {
            pts.push_back(makePoint(4.0f, y, z));
            pts.push_back(makePoint(-4.0f, y, z));
        }
    }
    for (float x = -5.0f; x <= 5.001f; x += 0.5f) {
        for (float z = 0.0f; z <= 3.001f; z += 0.5f) {
            pts.push_back(makePoint(x, 4.0f, z));
            pts.push_back(makePoint(x, -4.0f, z));
        }
    }
    return pts;
}

std::shared_ptr<PointCloudPacket> makeCloud(uint64_t frame_id,
                                            const std::vector<PointXYZI>& points) {
    auto cloud = std::make_shared<PointCloudPacket>();
    cloud->frame_id = frame_id;
    cloud->timestamp_ns = frame_id * 100000000ULL;
    cloud->points = points;
    return cloud;
}

std::vector<PointXYZI> makeCurrentCloud(const std::vector<PointXYZI>& world,
                                        float tx, float yaw) {
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    std::vector<PointXYZI> out;
    out.reserve(world.size());
    for (const auto& p : world) {
        const float dx = p.x - tx;
        out.push_back(makePoint(c * dx + s * p.y, -s * dx + c * p.y, p.z));
    }
    return out;
}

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

PoseEstimatorConfig makeConfig(PoseEstimatorMode mode, const std::string& file = "") {
    PoseEstimatorConfig cfg;
    cfg.mode = mode;
    cfg.pose_file = file;
    cfg.pose_format = "auto";
    return cfg;
}

}  // namespace

TEST(PoseEstimatorNodeTest, ParsesKittiPoseFileAndPrefersExternal) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.txt";
    writeFile(file,
              "# comment\n"
              "1 0 0 0 0 1 0 0 0 0 1 0\n"
              "1 0 0 2 0 1 0 3 0 0 1 4\n");

    auto node = std::make_shared<PoseEstimatorNode>(makeConfig(PoseEstimatorMode::Auto, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    node->pushData(makeCloud(0, makeSmallCloud()));
    node->pushData(makeCloud(1, makeSmallCloud()));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_TRUE(capture->packets[0]->valid);
    EXPECT_EQ(capture->packets[0]->source, PoseSource::External);
    EXPECT_FALSE(capture->packets[0]->degraded);
    EXPECT_FALSE(capture->packets[0]->reset_map);
    EXPECT_NEAR(capture->packets[0]->transform[3], 0.0f, 1e-5f);
    EXPECT_NEAR(capture->packets[0]->transform[7], 0.0f, 1e-5f);
    EXPECT_NEAR(capture->packets[0]->transform[11], 0.0f, 1e-5f);

    EXPECT_TRUE(capture->packets[1]->valid);
    EXPECT_EQ(capture->packets[1]->source, PoseSource::External);
    EXPECT_FALSE(capture->packets[1]->degraded);
    EXPECT_FALSE(capture->packets[1]->reset_map);
    EXPECT_NEAR(capture->packets[1]->transform[3], 2.0f, 1e-5f);
    EXPECT_NEAR(capture->packets[1]->transform[7], 3.0f, 1e-5f);
    EXPECT_NEAR(capture->packets[1]->transform[11], 4.0f, 1e-5f);
}

TEST(PoseEstimatorNodeTest, ParsesCsvQuaternionPose) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file, "7 3 4 5 0 0 0.70710678 0.70710678\n");

    auto node = std::make_shared<PoseEstimatorNode>(
        makeConfig(PoseEstimatorMode::External, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    node->pushData(makeCloud(7, makeSmallCloud()));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& pose = *capture->packets[0];
    EXPECT_TRUE(pose.valid);
    EXPECT_EQ(pose.source, PoseSource::External);
    EXPECT_NEAR(pose.transform[3], 3.0f, 1e-4f);
    EXPECT_NEAR(pose.transform[7], 4.0f, 1e-4f);
    EXPECT_NEAR(pose.transform[11], 5.0f, 1e-4f);
    EXPECT_NEAR(lidar_core::core::yawFromTransform(pose.transform),
                static_cast<float>(M_PI / 2.0), 1e-3f);
    const Transform4f expected = makeVehiclePose(3, 4, 5, static_cast<float>(M_PI / 2.0));
    EXPECT_LE(lidar_core::core::transformRotationDiffDeg(pose.transform, expected), 1.0);
}

TEST(PoseEstimatorNodeTest, AutoIgnoresExternalWithoutFirstFrame) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file, "1,99,0,0,0,0,0,1\n");

    auto node = std::make_shared<PoseEstimatorNode>(
        makeConfig(PoseEstimatorMode::Auto, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    const auto cloud = makeSmallCloud();
    node->pushData(makeCloud(0, cloud));
    node->pushData(makeCloud(1, cloud));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 2u);
    for (const auto& pose : capture->packets) {
        EXPECT_TRUE(pose->valid);
        EXPECT_EQ(pose->source, PoseSource::LidarOdometry);
    }
    EXPECT_NEAR(capture->packets[1]->transform[3], 0.0f, 1e-2f);
    EXPECT_LT(std::fabs(capture->packets[1]->transform[3]), 1.0f);
}

TEST(PoseEstimatorNodeTest, AutoFallsBackThenResetsOnExternalReturn) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file,
              "0,0,0,0,0,0,0,1\n"
              "2,10,0,0,0,0,0,1\n");

    auto node = std::make_shared<PoseEstimatorNode>(
        makeConfig(PoseEstimatorMode::Auto, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    const auto cloud = makeSmallCloud();
    node->pushData(makeCloud(0, cloud));
    node->pushData(makeCloud(1, cloud));
    node->pushData(makeCloud(2, cloud));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 3u);
    EXPECT_EQ(capture->packets[0]->source, PoseSource::External);
    EXPECT_FALSE(capture->packets[0]->reset_map);

    EXPECT_TRUE(capture->packets[1]->valid);
    EXPECT_EQ(capture->packets[1]->source, PoseSource::LidarOdometry);
    EXPECT_FALSE(capture->packets[1]->degraded);

    EXPECT_TRUE(capture->packets[2]->valid);
    EXPECT_EQ(capture->packets[2]->source, PoseSource::External);
    EXPECT_TRUE(capture->packets[2]->reset_map);
    EXPECT_NEAR(capture->packets[2]->transform[3], 10.0f, 1e-4f);
}

TEST(PoseEstimatorNodeTest, ExternalModeMissingFrameIsInvalid) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file, "0,0,0,0,0,0,0,1\n");

    auto node = std::make_shared<PoseEstimatorNode>(
        makeConfig(PoseEstimatorMode::External, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    const auto cloud = makeSmallCloud();
    node->pushData(makeCloud(0, cloud));
    node->pushData(makeCloud(1, cloud));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_TRUE(capture->packets[0]->valid);
    EXPECT_EQ(capture->packets[0]->source, PoseSource::External);
    EXPECT_FALSE(capture->packets[1]->valid);
}

TEST(PoseEstimatorNodeTest, LidarOdometryModeIgnoresExternalAndRecoversMotion) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file, "0,99,0,0,0,0,0,1\n");

    PoseEstimatorConfig cfg = makeConfig(PoseEstimatorMode::LidarOdometry, file);
    cfg.odom.max_translation = 3.5f;
    auto node = std::make_shared<PoseEstimatorNode>(cfg);
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    const auto world = makeSmallCloud();
    const float yaw = 3.0f * static_cast<float>(M_PI / 180.0);
    node->pushData(makeCloud(0, world));
    node->pushData(makeCloud(1, makeCurrentCloud(world, 1.0f, yaw)));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_TRUE(capture->packets[0]->valid);
    EXPECT_EQ(capture->packets[0]->source, PoseSource::LidarOdometry);
    EXPECT_NEAR(capture->packets[0]->transform[3], 0.0f, 1e-5f);

    const auto& pose = *capture->packets[1];
    EXPECT_TRUE(pose.valid);
    EXPECT_EQ(pose.source, PoseSource::LidarOdometry);
    EXPECT_FALSE(pose.degraded);
    const Transform4f expected = makeVehiclePose(1.0f, 0.0f, 0.0f, yaw);
    EXPECT_LE(lidar_core::core::transformTranslationDiff(pose.transform, expected), 0.15);
    EXPECT_LE(lidar_core::core::transformRotationDiffDeg(pose.transform, expected), 2.0);
}

TEST(PoseEstimatorNodeTest, MissingOrCorruptPoseFileFallsBackSafely) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const auto cloud = makeSmallCloud();

    {
        auto node = std::make_shared<PoseEstimatorNode>(
            makeConfig(PoseEstimatorMode::Auto, tmp.path() + "/missing.csv"));
        auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
        node->addDownstream(capture);
        ASSERT_TRUE(node->start());
        node->pushData(makeCloud(0, cloud));
        node->pushData(makeCloud(1, cloud));
        node->stop();
        ASSERT_EQ(capture->packets.size(), 2u);
        EXPECT_TRUE(capture->packets[0]->valid);
        EXPECT_TRUE(capture->packets[1]->valid);
        EXPECT_EQ(capture->packets[0]->source, PoseSource::LidarOdometry);
        EXPECT_EQ(capture->packets[1]->source, PoseSource::LidarOdometry);
    }

    const std::string corrupt = tmp.path() + "/corrupt.csv";
    writeFile(corrupt, "not,a,valid,pose,file\ngarbage\n");
    {
        auto node = std::make_shared<PoseEstimatorNode>(
            makeConfig(PoseEstimatorMode::External, corrupt));
        auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
        node->addDownstream(capture);
        ASSERT_TRUE(node->start());
        node->pushData(makeCloud(0, cloud));
        node->stop();
        ASSERT_EQ(capture->packets.size(), 1u);
        EXPECT_FALSE(capture->packets[0]->valid);
        const bool finite = lidar_core::core::isFiniteTransform(capture->packets[0]->transform);
        EXPECT_TRUE(finite);
    }
}

TEST(PoseEstimatorNodeTest, ExternalModeResetsAfterGapJump) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string file = tmp.path() + "/poses.csv";
    writeFile(file,
              "0,0,0,0,0,0,0,1\n"
              "2,10,0,0,0,0,0,1\n");

    auto node = std::make_shared<PoseEstimatorNode>(
        makeConfig(PoseEstimatorMode::External, file));
    auto capture = std::make_shared<CaptureNode<EgoPosePacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    const auto cloud = makeSmallCloud();
    node->pushData(makeCloud(0, cloud));
    node->pushData(makeCloud(1, cloud));
    node->pushData(makeCloud(2, cloud));
    node->stop();

    ASSERT_EQ(capture->packets.size(), 3u);
    EXPECT_TRUE(capture->packets[0]->valid);
    EXPECT_EQ(capture->packets[0]->source, PoseSource::External);
    EXPECT_FALSE(capture->packets[0]->reset_map);
    EXPECT_FALSE(capture->packets[1]->valid);
    EXPECT_TRUE(capture->packets[2]->valid);
    EXPECT_EQ(capture->packets[2]->source, PoseSource::External);
    EXPECT_TRUE(capture->packets[2]->reset_map);
    EXPECT_NEAR(capture->packets[2]->transform[3], 10.0f, 1e-4f);
}
