#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <unistd.h>
#endif

#include "lidar_core/messages/costmap_types.hpp"
#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/core/pipeline.h"
#include "lidar_core/interfaces/i_costmap_node.h"
#include "nodes/mapping/costmap/occupancy_costmap_node.h"
#include "nodes/source/cloud_fanout_node.h"

namespace {

using lidar_core::core::BasePacket;
using lidar_core::core::CostmapConfig;
using lidar_core::core::CostmapPacket;
using lidar_core::core::DetectionPacket;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PointCloudPacket;
using lidar_core::nodes::CloudFanoutNode;
using lidar_core::nodes::ICostmapNode;
using lidar_core::nodes::OccupancyCostmapNode;

constexpr size_t kSpatialNumel =
    static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
    OccupancyPacket::kDepth;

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

std::shared_ptr<OccupancyPacket> makeOccupancy() {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->classes.assign(kSpatialNumel, 0);
    return packet;
}

float cell2D(const CostmapPacket& packet, int x, int y) {
    return packet.cost_2d[static_cast<size_t>(x) * packet.height + y];
}

}  // namespace

TEST(OccupancyCostmapTest, PreservesNativeGridOriginAndStrides) {
    auto grid=std::make_shared<OccupancyPacket>();
    grid->width=10; grid->height=8; grid->depth=6;
    grid->origin_x=-2.1f; grid->origin_y=-1.6f; grid->origin_z=-2.8f;
    grid->voxel_size=.4f;
    grid->classes.assign(grid->cellCount(),0);
    grid->classes[grid->cellIndex(6,3,4)]=1;
    grid->evidence.assign(grid->cellCount(),0);
    grid->evidence[grid->cellIndex(9,7,4)]=OccupancyPacket::LidarHit;
    grid->classes[grid->cellIndex(1,2,0)]=1; // below the projection band
    auto node=std::make_shared<OccupancyCostmapNode>();
    CostmapConfig config;
    config.resolution=.4f;
    node->setCostmapConfig(config);
    auto sink=std::make_shared<CaptureNode>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    node->pushData(grid);
    ASSERT_EQ(sink->packets.size(),1u);
    auto result=std::dynamic_pointer_cast<CostmapPacket>(sink->packets.front());
    ASSERT_TRUE(result && result->hasCostmap3D());
    EXPECT_EQ(result->width,10);
    EXPECT_EQ(result->height,8);
    EXPECT_FLOAT_EQ(result->origin_x,-2.1f);
    EXPECT_FLOAT_EQ(result->origin_z_3d,-2.8f);
    EXPECT_FLOAT_EQ(result->cost3DAt(6,3,4),1.f);
    EXPECT_FLOAT_EQ(result->cost3DAt(9,7,4),1.f);
    EXPECT_FLOAT_EQ(cell2D(*result,9,7),1.f);
    EXPECT_FLOAT_EQ(result->cost2DAt(.5f,-.2f),1.f);
    EXPECT_FLOAT_EQ(cell2D(*result,1,2),0.f);
    grid->voxel_size=0;
    node->pushData(grid);
    EXPECT_EQ(sink->packets.size(),1u);
}

TEST(OccupancyCostmapTest, Builds2DAnd3DCostmap) {
    auto occupancy = makeOccupancy();
    occupancy->frame_id = 7;
    occupancy->timestamp_ns = 123;
    occupancy->classes[OccupancyPacket::index(50, 180, 5)] = 1;   // car
    occupancy->classes[OccupancyPacket::index(20, 100, 2)] = 9;   // road
    occupancy->classes[OccupancyPacket::index(60, 180, 5)] = 11;  // sidewalk
    occupancy->classes[OccupancyPacket::index(10, 10, 31)] = 13;  // building (high z)

    auto node = std::make_shared<OccupancyCostmapNode>();
    node->setCostmapConfig(CostmapConfig{});
    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);

    ASSERT_TRUE(node->start());
    EXPECT_TRUE(node->isRunning());
    node->pushData(occupancy);

    ASSERT_EQ(capture->packets.size(), 1u);
    auto out = std::dynamic_pointer_cast<CostmapPacket>(capture->packets[0]);
    ASSERT_NE(out, nullptr);

    EXPECT_EQ(out->frame_id, 7u);
    EXPECT_EQ(out->timestamp_ns, 123u);
    EXPECT_EQ(out->width, 256);
    EXPECT_EQ(out->height, 256);
    EXPECT_FLOAT_EQ(out->resolution, 0.2f);
    EXPECT_FLOAT_EQ(out->origin_x, 0.0f);
    EXPECT_FLOAT_EQ(out->origin_y, -25.6f);
    EXPECT_FLOAT_EQ(out->lethal_threshold, 0.5f);
    EXPECT_FLOAT_EQ(out->lethal_cost, 1.0f);
    EXPECT_FLOAT_EQ(out->inflation_radius, 0.5f);
    EXPECT_FLOAT_EQ(out->influence_dist, 2.0f);
    ASSERT_EQ(out->cost_2d.size(), 256u * 256u);
    EXPECT_TRUE(out->hasCostmap2D());

    EXPECT_EQ(out->width_3d, 256);
    EXPECT_EQ(out->height_3d, 256);
    EXPECT_EQ(out->depth_3d, 32);
    EXPECT_FLOAT_EQ(out->voxel_size, 0.2f);
    EXPECT_FLOAT_EQ(out->origin_x_3d, 0.0f);
    EXPECT_FLOAT_EQ(out->origin_y_3d, -25.6f);
    EXPECT_FLOAT_EQ(out->origin_z_3d, -2.0f);
    ASSERT_EQ(out->cost_3d.size(), kSpatialNumel);
    EXPECT_TRUE(out->hasCostmap3D());

    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(50, 180, 5)], 1.0f);
    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(20, 100, 2)], 0.0f);
    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(60, 180, 5)], 0.25f);
    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(10, 10, 31)], 1.0f);

    EXPECT_FLOAT_EQ(cell2D(*out, 50, 180), 1.0f);
    EXPECT_FLOAT_EQ(cell2D(*out, 52, 180), 1.0f);
    const float soft = cell2D(*out, 55, 180);
    EXPECT_GT(soft, 0.0f);
    EXPECT_LT(soft, 0.5f);
    EXPECT_NEAR(soft, 0.33f, 0.01f);
    EXPECT_FLOAT_EQ(cell2D(*out, 65, 180), 0.0f);
    EXPECT_FLOAT_EQ(cell2D(*out, 10, 10), 0.0f);
    EXPECT_FLOAT_EQ(cell2D(*out, 20, 100), 0.0f);
    EXPECT_FLOAT_EQ(cell2D(*out, 60, 180), 0.25f);

    EXPECT_FLOAT_EQ(out->cost2DAt(10.1f, 10.5f), 1.0f);
    EXPECT_FLOAT_EQ(out->cost2DAt(-100.0f, 0.0f), 0.0f);
    EXPECT_FLOAT_EQ(out->cost3DAt(50, 180, 5), 1.0f);
    EXPECT_FLOAT_EQ(out->cost3DAt(-1, 0, 0), 0.0f);

    node->stop();
    EXPECT_FALSE(node->isRunning());
}

TEST(OccupancyCostmapTest, ConfigResolutionAndCustomClassCosts) {
    CostmapConfig cfg;
    cfg.resolution = 0.5f;
    cfg.inflation_radius = 0.5f;
    cfg.influence_dist = 2.0f;
    cfg.class_costs[1] = 0.4f;
    cfg.class_costs[4] = 2.0f;

    auto occupancy = makeOccupancy();
    occupancy->frame_id = 8;
    occupancy->classes[OccupancyPacket::index(50, 180, 5)] = 1;
    occupancy->classes[OccupancyPacket::index(100, 100, 5)] = 4;

    auto node = std::make_shared<OccupancyCostmapNode>();
    node->setCostmapConfig(cfg);
    EXPECT_FLOAT_EQ(node->getCostmapConfig().resolution, 0.5f);
    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    node->pushData(occupancy);

    ASSERT_EQ(capture->packets.size(), 1u);
    auto out = std::dynamic_pointer_cast<CostmapPacket>(capture->packets[0]);
    ASSERT_NE(out, nullptr);

    EXPECT_EQ(out->width, 103);
    EXPECT_EQ(out->height, 103);
    EXPECT_FLOAT_EQ(out->resolution, 0.5f);
    ASSERT_EQ(out->cost_2d.size(), 103u * 103u);
    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(50, 180, 5)], 0.4f);
    EXPECT_FLOAT_EQ(out->cost_3d[OccupancyPacket::index(100, 100, 5)], 2.0f);

    // Voxel (50,180,5) center in world: (10.1, 10.5) -> cell (20, 72).
    EXPECT_FLOAT_EQ(cell2D(*out, 20, 72), 0.4f);
    // Class 1 cost is below lethal_threshold, so it must not inflate neighbors.
    EXPECT_FLOAT_EQ(cell2D(*out, 21, 72), 0.0f);

    // Voxel (100,100,5) center in world: (20.1, -5.5) -> cell (40, 40).
    EXPECT_FLOAT_EQ(cell2D(*out, 40, 40), 2.0f);
    // Adjacent cell is 0.5 m away, within inflation radius.
    EXPECT_FLOAT_EQ(cell2D(*out, 41, 40), 1.0f);

    node->stop();
}

TEST(OccupancyCostmapTest, InvalidPacketTypeNoBroadcast) {
    auto node = std::make_shared<OccupancyCostmapNode>();
    node->setCostmapConfig(CostmapConfig{});
    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    auto det = std::make_shared<DetectionPacket>();
    det->frame_id = 9;
    node->pushData(det);
    node->pushData(nullptr);
    auto truncated = std::make_shared<OccupancyPacket>();
    truncated->classes.assign(10, 0);
    node->pushData(truncated);

    EXPECT_TRUE(capture->packets.empty());
    node->stop();
}

TEST(OccupancyCostmapTest, PipelineParsesCostmapParams) {
    auto pipeline = std::make_shared<lidar_core::core::Pipeline>("costmap_test");
    nlohmann::json class_costs = nlohmann::json::array();
    for (int i = 0; i < 20; ++i) {
        class_costs.push_back(0.0f);
    }
    class_costs[1] = 0.8f;
    class_costs[13] = 0.7f;

    nlohmann::json config;
    config["nodes"] = nlohmann::json::array();
    config["nodes"].push_back({
        {"id", "costmap"},
        {"type", "occupancy_costmap"},
        {"params", {
            {"resolution", 0.25f},
            {"inflation_radius", 0.75f},
            {"influence_dist", 3.0f},
            {"min_obstacle_z", -1.5f},
            {"max_obstacle_z", 2.5f},
            {"lethal_cost", 0.9f},
            {"lethal_threshold", 0.6f},
            {"class_costs", class_costs},
            {"output_dir", "test_costmap_out"},
        }},
    });
    config["edges"] = nlohmann::json::array();

    ASSERT_TRUE(pipeline->buildFromJson(config));
    auto node = pipeline->getNode("costmap");
    ASSERT_NE(node, nullptr);
    auto costmap_node = std::dynamic_pointer_cast<ICostmapNode>(node);
    ASSERT_NE(costmap_node, nullptr);

    const CostmapConfig& cfg = costmap_node->getCostmapConfig();
    EXPECT_FLOAT_EQ(cfg.resolution, 0.25f);
    EXPECT_FLOAT_EQ(cfg.inflation_radius, 0.75f);
    EXPECT_FLOAT_EQ(cfg.influence_dist, 3.0f);
    EXPECT_FLOAT_EQ(cfg.min_obstacle_z, -1.5f);
    EXPECT_FLOAT_EQ(cfg.max_obstacle_z, 2.5f);
    EXPECT_FLOAT_EQ(cfg.lethal_cost, 0.9f);
    EXPECT_FLOAT_EQ(cfg.lethal_threshold, 0.6f);
    EXPECT_FLOAT_EQ(cfg.class_costs[1], 0.8f);
    EXPECT_FLOAT_EQ(cfg.class_costs[13], 0.7f);
    EXPECT_FLOAT_EQ(cfg.class_costs[0], 0.0f);
    EXPECT_EQ(costmap_node->getOutputDir(), "test_costmap_out");
}

#ifdef WITH_OPENCV
TEST(OccupancyCostmapTest, Saves2DCostmapPng) {
    namespace fs = std::filesystem;
    const fs::path out_dir =
        fs::temp_directory_path() /
        ("sscrs_costmap_png_test_" + std::to_string(::getpid()));
    fs::remove_all(out_dir);

    auto occupancy = makeOccupancy();
    occupancy->frame_id = 42;
    occupancy->timestamp_ns = 999;
    occupancy->classes[OccupancyPacket::index(50, 180, 5)] = 1;  // car -> lethal
    occupancy->classes[OccupancyPacket::index(20, 100, 2)] = 9;  // road -> free

    auto node = std::make_shared<OccupancyCostmapNode>();
    node->setCostmapConfig(CostmapConfig{});
    node->setOutputDir(out_dir.string());
    EXPECT_EQ(node->getOutputDir(), out_dir.string());
    auto capture = std::make_shared<CaptureNode>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    node->pushData(occupancy);
    ASSERT_EQ(capture->packets.size(), 1u);

    const fs::path png = out_dir / "costmap_000042.png";
    ASSERT_TRUE(fs::exists(png));
    cv::Mat img = cv::imread(png.string(), cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    EXPECT_EQ(img.cols, 512);
    EXPECT_EQ(img.rows, 512);

    // x=50, y=180 -> col=100, row=(255-180)*2=150; lethal red (BGR 0,0,255)
    const cv::Vec3b lethal = img.at<cv::Vec3b>(150, 100);
    EXPECT_EQ(static_cast<int>(lethal[0]), 0);
    EXPECT_EQ(static_cast<int>(lethal[1]), 0);
    EXPECT_EQ(static_cast<int>(lethal[2]), 255);

    // free cell x=10,y=10 -> col=20,row=(255-10)*2=490 -> black
    const cv::Vec3b free_px = img.at<cv::Vec3b>(490, 20);
    EXPECT_EQ(static_cast<int>(free_px[0]), 0);
    EXPECT_EQ(static_cast<int>(free_px[1]), 0);
    EXPECT_EQ(static_cast<int>(free_px[2]), 0);

    // ego marker at world origin (0,0): row=256, col=10 -> cyan BGR (255,255,0)
    const cv::Vec3b ego_px = img.at<cv::Vec3b>(256, 10);
    EXPECT_EQ(static_cast<int>(ego_px[0]), 255);
    EXPECT_EQ(static_cast<int>(ego_px[1]), 255);
    EXPECT_EQ(static_cast<int>(ego_px[2]), 0);

    node->stop();
    fs::remove_all(out_dir);
}
#endif

TEST(OccupancyCostmapTest, CloudFanoutBroadcastsPointCloud) {
    auto fanout = std::make_shared<CloudFanoutNode>();
    auto capture1 = std::make_shared<CaptureNode>();
    auto capture2 = std::make_shared<CaptureNode>();
    fanout->addDownstream(capture1);
    fanout->addDownstream(capture2);

    EXPECT_TRUE(fanout->loadModel(""));
    EXPECT_EQ(fanout->getModelPath(), "");
    fanout->setModelParams("", 0.1f, 0.01f);
    ASSERT_TRUE(fanout->start());
    EXPECT_TRUE(fanout->isRunning());

    auto input = std::make_shared<PointCloudPacket>();
    input->frame_id = 5;
    input->timestamp_ns = 77;
    input->points.push_back({1.0f, 2.0f, 3.0f, 4.0f});
    fanout->pushData(input);

    ASSERT_EQ(capture1->packets.size(), 1u);
    ASSERT_EQ(capture2->packets.size(), 1u);
    auto out1 = std::dynamic_pointer_cast<PointCloudPacket>(capture1->packets[0]);
    auto out2 = std::dynamic_pointer_cast<PointCloudPacket>(capture2->packets[0]);
    ASSERT_NE(out1, nullptr);
    ASSERT_NE(out2, nullptr);
    EXPECT_NE(capture1->packets[0].get(), capture2->packets[0].get());
    EXPECT_EQ(out1->frame_id, 5u);
    EXPECT_EQ(out2->frame_id, 5u);
    EXPECT_EQ(out1->timestamp_ns, 77u);
    ASSERT_EQ(out1->points.size(), 1u);
    ASSERT_EQ(out2->points.size(), 1u);
    EXPECT_FLOAT_EQ(out1->points[0].x, 1.0f);
    EXPECT_FLOAT_EQ(out2->points[0].x, 1.0f);

    out1->points[0].x = 42.0f;
    EXPECT_FLOAT_EQ(out2->points[0].x, 1.0f);

    fanout->pushData(nullptr);
    EXPECT_EQ(capture1->packets.size(), 1u);
    EXPECT_EQ(capture2->packets.size(), 1u);

    fanout->stop();
    EXPECT_FALSE(fanout->isRunning());
}
