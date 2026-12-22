#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/core/pipeline.h"
#include "nodes/perception/occupancy/occupancy_infer_node.h"

namespace {

using PointT = lidar_core::core::PointXYZI;
using lidar_core::core::BasePacket;
using lidar_core::core::DetectionPacket;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PointCloudPacket;

constexpr size_t kSpatialNumel = 256u * 256u * 32u;

std::vector<PointT> loadFramePoints(const std::string& frame) {
    const std::vector<float> raw =
        readFloatBin(fixturePath(frame + "/points.bin"));
    if (raw.size() % 4u != 0u) {
        throw std::runtime_error("points.bin size is not a multiple of 4 floats");
    }
    const size_t count = raw.size() / 4u;
    std::vector<PointT> points(count);
    for (size_t i = 0; i < count; ++i) {
        points[i].x = raw[4u * i + 0u];
        points[i].y = raw[4u * i + 1u];
        points[i].z = raw[4u * i + 2u];
        points[i].intensity = raw[4u * i + 3u];
    }
    return points;
}

class CaptureNode : public lidar_core::core::Node {
public:
    CaptureNode() : lidar_core::core::Node("CaptureNode") {}

    bool start() override {
        running_ = true;
        return true;
    }

    void stop() override { running_ = false; }

    void pushData(std::shared_ptr<BasePacket> packet) override {
        packets.push_back(std::move(packet));
    }

    std::vector<std::shared_ptr<BasePacket>> packets;
};

std::shared_ptr<lidar_core::nodes::OccupancyInferNode> makeLoadedNode() {
    auto node = std::make_shared<lidar_core::nodes::OccupancyInferNode>();
    nlohmann::json params;
    params["weights_path"] = assetPath("export/sscrs_weights.bin");
    node->setParams(params);
    node->setModelParams(assetPath("export/dense_head.engine"), 0.1f, 0.01f);
    return node;
}

}  // namespace

TEST(OccupancyInferNode, ProducesMatchingOccupancyPacket) {
    auto node = makeLoadedNode();
    ASSERT_TRUE(node->loadModel(node->getModelPath()));
    ASSERT_TRUE(node->start());
    EXPECT_TRUE(node->isRunning());

    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);

    const std::string frame = "frame_000000";
    auto input = std::make_shared<PointCloudPacket>();
    input->points = loadFramePoints(frame);
    input->frame_id = 42;
    input->timestamp_ns = 123456;

    node->pushData(input);

    ASSERT_EQ(capture->packets.size(), 1u);
    auto occ = std::dynamic_pointer_cast<OccupancyPacket>(capture->packets[0]);
    ASSERT_NE(occ, nullptr);
    ASSERT_EQ(occ->classes.size(), kSpatialNumel);
    EXPECT_EQ(occ->frame_id, 42u);
    EXPECT_EQ(occ->timestamp_ns, 123456u);

    const std::vector<uint8_t> ref_pred =
        readU8Bin(fixturePath(frame + "/pred_argmax.bin"));
    ASSERT_EQ(ref_pred.size(), kSpatialNumel);
    size_t matches = 0;
    for (size_t i = 0; i < kSpatialNumel; ++i) {
        if (occ->classes[i] == ref_pred[i]) {
            ++matches;
        }
    }
    const double agreement =
        static_cast<double>(matches) / static_cast<double>(kSpatialNumel);
    EXPECT_GE(agreement, 0.99);

    node->stop();
    EXPECT_FALSE(node->isRunning());
}

TEST(OccupancyInferNode, MissingEngineFailsLoad) {
    auto node = std::make_shared<lidar_core::nodes::OccupancyInferNode>();
    nlohmann::json params;
    params["weights_path"] = assetPath("export/sscrs_weights.bin");
    node->setParams(params);
    node->setModelParams("/nonexistent/dense_head.engine", 0.1f, 0.01f);
    EXPECT_FALSE(node->loadModel(node->getModelPath()));
    EXPECT_FALSE(node->start());
}

TEST(OccupancyInferNode, MissingWeightsPathFailsLoad) {
    auto node = std::make_shared<lidar_core::nodes::OccupancyInferNode>();
    node->setModelParams(assetPath("export/dense_head.engine"), 0.1f, 0.01f);
    EXPECT_FALSE(node->loadModel(node->getModelPath()));
}

TEST(OccupancyInferNode, InvalidPacketTypeDoesNotCrash) {
    auto node = makeLoadedNode();
    ASSERT_TRUE(node->loadModel(node->getModelPath()));
    ASSERT_TRUE(node->start());

    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);

    auto det = std::make_shared<DetectionPacket>();
    det->frame_id = 7;
    node->pushData(det);
    node->pushData(nullptr);

    EXPECT_TRUE(capture->packets.empty());

    node->stop();
}

TEST(OccupancyInferNode, ZeroPointFrameProducesEmptyGrid) {
    auto node = makeLoadedNode();
    ASSERT_TRUE(node->loadModel(node->getModelPath()));
    ASSERT_TRUE(node->start());

    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);

    auto input = std::make_shared<PointCloudPacket>();
    input->frame_id = 11;
    input->timestamp_ns = 22;
    node->pushData(input);

    ASSERT_EQ(capture->packets.size(), 1u);
    auto occ = std::dynamic_pointer_cast<OccupancyPacket>(capture->packets[0]);
    ASSERT_NE(occ, nullptr);
    ASSERT_EQ(occ->classes.size(), kSpatialNumel);
    EXPECT_EQ(occ->frame_id, 11u);
    EXPECT_EQ(occ->timestamp_ns, 22u);
    for (uint8_t value : occ->classes) {
        ASSERT_LT(value, 20u);
    }

    node->stop();
}

TEST(OccupancyInferNode, PipelineDispatchesParamsBeforeLoad) {
    auto pipeline = std::make_shared<lidar_core::core::Pipeline>("sscrs_test");
    nlohmann::json config;
    config["nodes"] = nlohmann::json::array();
    config["nodes"].push_back({
        {"id", "occupancy"},
        {"type", "occupancy_infer"},
        {"params", {
            {"model_path", assetPath("export/dense_head.engine")},
            {"weights_path", assetPath("export/sscrs_weights.bin")},
            {"score_thresh", 0.1f},
            {"nms_thresh", 0.01f},
        }},
    });
    config["edges"] = nlohmann::json::array();

    ASSERT_TRUE(pipeline->buildFromJson(config));
    auto node = pipeline->getNode("occupancy");
    ASSERT_NE(node, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<lidar_core::nodes::OccupancyInferNode>(node),
              nullptr);
    ASSERT_TRUE(pipeline->start());
    EXPECT_TRUE(node->isRunning());
    pipeline->stop();
    EXPECT_FALSE(node->isRunning());
}
