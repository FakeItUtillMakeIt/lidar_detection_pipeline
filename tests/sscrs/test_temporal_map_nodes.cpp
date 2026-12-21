#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "lidar_core/core/node.h"
#include "lidar_core/core/packet.h"
#include "lidar_core/core/temporal_map_types.hpp"
#include "nodes/mapping/temporal_occupancy_map_node.h"

namespace {

using lidar_core::core::BasePacket;
using lidar_core::core::DetectionPacket;
using lidar_core::core::EgoPosePacket;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PointCloudPacket;
using lidar_core::core::PoseSource;
using lidar_core::core::TemporalMapConfig;
using lidar_core::core::TemporalOccupancyPacket;
using lidar_core::core::TemporalOccupancySnapshot;
using lidar_core::core::Transform4f;
using lidar_core::nodes::TemporalOccupancyMapNode;

constexpr size_t kSpatialNumel =
    static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
    OccupancyPacket::kDepth;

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

TemporalMapConfig makeConfig() {
    TemporalMapConfig c;
    c.resolution = 0.2f;
    c.map_width = 64;
    c.map_height = 64;
    c.map_depth = 32;
    c.recenter_threshold_cells = 1000;
    c.z_recenter_threshold_cells = 1000;
    c.max_pending_frames = 8;
    return c;
}

std::shared_ptr<OccupancyPacket> makeOccupancy(uint64_t frame_id, bool with_cell = true) {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->frame_id = frame_id;
    packet->classes.assign(kSpatialNumel, 0);
    if (with_cell) {
        packet->classes[OccupancyPacket::index(25, 128, 15)] = 1;
    }
    return packet;
}

std::shared_ptr<EgoPosePacket> makePose(uint64_t frame_id, float tx, float ty, float tz,
                                        bool valid = true, bool reset_map = false) {
    auto pose = std::make_shared<EgoPosePacket>();
    pose->frame_id = frame_id;
    pose->valid = valid;
    pose->source = PoseSource::LidarOdometry;
    pose->reset_map = reset_map;
    Transform4f t = lidar_core::core::identityTransform();
    t[3] = tx;
    t[7] = ty;
    t[11] = tz;
    pose->transform = t;
    return pose;
}

uint8_t snapshotClassAtWorld(const TemporalOccupancySnapshot& s,
                             float wx, float wy, float wz) {
    const int ix = static_cast<int>(std::floor((wx - s.origin_x) / s.resolution));
    const int iy = static_cast<int>(std::floor((wy - s.origin_y) / s.resolution));
    const int iz = static_cast<int>(std::floor((wz - s.origin_z) / s.resolution));
    if (ix < 0 || ix >= s.width || iy < 0 || iy >= s.height || iz < 0 || iz >= s.depth) {
        return 0;
    }
    return s.classes[s.index(ix, iy, iz)];
}

}  // namespace

TEST(TemporalOccupancyMapNodeTest, ProcessesOccupancyThenPose) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& out = *capture->packets[0];
    ASSERT_NE(out.snapshot, nullptr);
    EXPECT_EQ(out.frame_id, 0u);
    EXPECT_FLOAT_EQ(out.ego_x, 0.0f);
    EXPECT_FLOAT_EQ(out.ego_y, 0.0f);
    EXPECT_EQ(out.pose_source, PoseSource::LidarOdometry);
    EXPECT_EQ(snapshotClassAtWorld(*out.snapshot, 5.1f, 0.1f, 1.1f), 1);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, ProcessesPoseThenOccupancy) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makePose(1, 1.0f, 0.0f, 0.0f));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makeOccupancy(1));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_EQ(capture->packets[0]->frame_id, 1u);
    EXPECT_FLOAT_EQ(capture->packets[0]->ego_x, 1.0f);
    ASSERT_NE(capture->packets[0]->snapshot, nullptr);
    EXPECT_EQ(snapshotClassAtWorld(*capture->packets[0]->snapshot, 6.1f, 0.1f, 1.1f), 1);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, BuffersOutOfOrderAndIgnoresStale) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(1));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_EQ(capture->packets[0]->frame_id, 0u);

    node->pushData(makePose(1, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_EQ(capture->packets[1]->frame_id, 1u);

    // Duplicate/stale frame 0 packets must be ignored.
    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 50.0f, 0.0f, 0.0f));
    EXPECT_EQ(capture->packets.size(), 2u);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, MissingPoseOrInvalidPoseSkipsSafely) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f, false, false));
    EXPECT_EQ(capture->packets.size(), 0u);

    node->pushData(nullptr);
    node->pushData(std::make_shared<DetectionPacket>());
    node->pushData(std::make_shared<PointCloudPacket>());
    EXPECT_EQ(capture->packets.size(), 0u);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, ResetMapClearsHistory) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);

    node->pushData(makeOccupancy(1, false));
    node->pushData(makePose(1, 20.0f, 0.0f, 0.0f, true, true));
    ASSERT_EQ(capture->packets.size(), 2u);
    const auto& snapshot = *capture->packets[1]->snapshot;
    EXPECT_NEAR(snapshot.origin_x, 20.0f - 6.4f, 0.01f);
    for (uint8_t v : snapshot.classes) {
        EXPECT_EQ(v, 0u);
    }
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, PendingOverflowDropsOldestWithoutCrash) {
    TemporalMapConfig cfg = makeConfig();
    cfg.max_pending_frames = 4;
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(cfg);
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    for (uint64_t f = 0; f < 6; ++f) {
        node->pushData(makeOccupancy(f));
    }
    EXPECT_EQ(capture->packets.size(), 0u);
    for (uint64_t f = 2; f < 6; ++f) {
        node->pushData(makePose(f, 0.0f, 0.0f, 0.0f));
    }
    ASSERT_EQ(capture->packets.size(), 4u);
    for (uint64_t i = 0; i < 4; ++i) {
        EXPECT_EQ(capture->packets[i]->frame_id, i + 2);
    }

    node->pushData(makeOccupancy(10));
    node->pushData(makePose(10, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 5u);
    EXPECT_EQ(capture->packets[4]->frame_id, 10u);
    node->stop();
}
