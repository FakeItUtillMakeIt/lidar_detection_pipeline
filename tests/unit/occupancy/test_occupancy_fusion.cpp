#include "lidar_core/core/node_factory.h"
#include <gtest/gtest.h>

namespace {
using namespace lidar_core::core;
using Grid = OccupancyPacket;

struct Capture final : Node {
    bool start() override { return true; }
    void stop() override {}
    void pushData(std::shared_ptr<BasePacket> p) override {
        grid = std::dynamic_pointer_cast<Grid>(p);
    }
    std::shared_ptr<Grid> grid;
};

class FusionTest : public testing::Test {
protected:
    std::shared_ptr<Grid> vision = std::make_shared<Grid>();
    std::shared_ptr<PointCloudPacket> cloud = std::make_shared<PointCloudPacket>();
    std::shared_ptr<Capture> sink = std::make_shared<Capture>();

    void SetUp() override {
        vision->producer = Grid::Producer::FlashOccLidarTime;
        vision->origin_x = -8; vision->origin_y = -4; vision->origin_z = -2;
        vision->width = 50; vision->height = 20; vision->depth = 10;
        vision->voxel_size = .4f;
        vision->classes.assign(vision->cellCount(), 0);
        vision->confidence.assign(vision->cellCount(), 100);
        cloud->timestamp_ns = vision->timestamp_ns = 1234567;
        cloud->frame_id = vision->frame_id = 17;
        cloud->points.assign(5, PointXYZI{8.2f,.1f,.1f,0});
    }

    std::shared_ptr<Node> make(bool ssc = false) {
        auto node = NodeFactory::instance().create("occupancy_fusion", {{"require_sscrs",ssc}});
        node->addDownstream(sink);
        node->start();
        return node;
    }

    size_t cell(int x, int y=10, int z=5) { return vision->cellIndex(x,y,z); }
};

TEST_F(FusionTest, HitOverridesFreeAndGroundWhileRaysProtectDynamicAndConfidentClasses) {
    auto node = make();
    vision->classes[cell(28)] = 13;
    vision->classes[cell(29)] = 1;
    vision->classes[cell(30)] = 14;
    vision->confidence[cell(30)] = 220;
    vision->classes[cell(31)] = 9;
    vision->classes[cell(32)] = 9;
    vision->classes[cell(42)] = 13;
    cloud->points.insert(cloud->points.end(), {{5,.1,.1,0},{5,.2,.1,0},{.1,.1,.1,0},{.1,.1,.1,0},
        {6,.1,-1.8,0},{6,.1,-1.8,0},{NAN,.1,.1,0},{6,.1,.1,0}});
    node->pushData(vision);
    EXPECT_FALSE(sink->grid);
    node->pushData(cloud);
    ASSERT_TRUE(sink->grid);
    const auto& g = *sink->grid;
    EXPECT_EQ(g.producer, Grid::Producer::Fusion);
    EXPECT_EQ(g.classes[cell(28)],0);
    EXPECT_EQ(g.classes[cell(29)],1);
    EXPECT_EQ(g.classes[cell(30)],14);
    EXPECT_EQ(g.classes[cell(31)],9);
    EXPECT_EQ(g.classes[cell(42)],13);
    EXPECT_TRUE(g.obstacleEvidence(cell(32)));
    EXPECT_TRUE(g.obstacleEvidence(cell(40)));
    EXPECT_FALSE(g.obstacleEvidence(cell(20)));
    EXPECT_FALSE(g.obstacleEvidence(cell(35,10,0)));
    EXPECT_FALSE(g.obstacleEvidence(cell(35)));
    EXPECT_TRUE(g.confidence.empty());
    EXPECT_THROW(node->pushData(cloud), std::runtime_error);
}

TEST_F(FusionTest, RisingRoadDoesNotMaskAnObstacleOnTheSlope) {
    auto node = make();
    cloud->points.clear();
    for (float x : {3.f,5.f,7.f,10.f}) {
        const float z = -1.84f + .07f*x;
        cloud->points.push_back({x,.01f,z,0});
        cloud->points.push_back({x,.02f,z,0});
    }
    cloud->points.push_back({10,.01f,-.5f,0});
    cloud->points.push_back({10,.02f,-.5f,0});
    node->pushData(vision);
    node->pushData(cloud);
    ASSERT_TRUE(sink->grid);
    EXPECT_FALSE(sink->grid->obstacleEvidence(cell(45,10,2)));
    EXPECT_TRUE(sink->grid->obstacleEvidence(cell(45,10,3)));
}

TEST_F(FusionTest, CompletionNeedsLocalHitMajorityWeakVisionAndNoFreeRay) {
    auto node = make(true);
    auto ssc = std::make_shared<Grid>();
    ssc->producer = Grid::Producer::SscRs;
    ssc->timestamp_ns = cloud->timestamp_ns;
    ssc->frame_id = cloud->frame_id;
    // Deliberately predict obstacles everywhere, including observed free space.
    ssc->classes.assign(ssc->cellCount(),13);
    for (int x=40; x<42; ++x) for (int z=10; z<12; ++z)
        ssc->classes[ssc->cellIndex(x,130,z)] = 0; // 4/8 is not enough
    vision->confidence[cell(40,9)] = 255;
    cloud->points.push_back({10,.1,.1,0});
    node->pushData(ssc);
    node->pushData(vision);
    node->pushData(cloud);
    ASSERT_TRUE(sink->grid);
    const auto& g = *sink->grid;
    EXPECT_EQ(g.classes[cell(40)],13);
    EXPECT_EQ(g.evidence[cell(40)],Grid::LidarHit);
    EXPECT_EQ(g.evidence[cell(40,10,6)],Grid::SscCompletion);
    EXPECT_FALSE(g.obstacleEvidence(cell(40,11)));
    EXPECT_FALSE(g.obstacleEvidence(cell(40,9)));
    EXPECT_FALSE(g.obstacleEvidence(cell(39)));
    EXPECT_FALSE(g.obstacleEvidence(cell(44)));
}

TEST_F(FusionTest, OverlapMatchesSerialAndRejectsStaleCompletion) {
    auto ssc = std::make_shared<Grid>();
    ssc->producer = Grid::Producer::SscRs;
    ssc->timestamp_ns = cloud->timestamp_ns;
    ssc->frame_id = cloud->frame_id;
    ssc->classes.assign(ssc->cellCount(),13);
    cloud->dispatch_time = std::chrono::steady_clock::now();
    auto serial = make(true);
    serial->pushData(ssc);
    serial->pushData(vision->clone());
    serial->pushData(cloud);
    const auto reference = std::move(sink->grid);
    ASSERT_TRUE(reference);

    auto node = NodeFactory::instance().create("occupancy_fusion",
        {{"require_sscrs",true},{"overlap_sscrs",true}});
    node->addDownstream(sink);
    node->start();
    EXPECT_THROW(node->pushData(ssc),std::runtime_error);
    node->pushData(vision->clone());
    node->pushData(cloud);
    EXPECT_FALSE(sink->grid);
    auto stale = ssc->clone();
    ++stale->timestamp_ns;
    EXPECT_THROW(node->pushData(stale),std::runtime_error);
    EXPECT_FALSE(sink->grid);
    node->pushData(vision);
    node->pushData(cloud);
    node->pushData(ssc);
    ASSERT_TRUE(sink->grid);
    EXPECT_EQ(sink->grid->classes,reference->classes);
    EXPECT_EQ(sink->grid->evidence,reference->evidence);
    EXPECT_EQ(sink->grid->dispatch_time,cloud->dispatch_time);
}

TEST_F(FusionTest, RejectsIncompleteStaleOrInvalidInputs) {
    auto node = make(true);
    node->pushData(vision);
    EXPECT_THROW(node->pushData(cloud),std::runtime_error);
    node = make();
    node->pushData(vision);
    EXPECT_THROW(node->pushData(vision),std::runtime_error);
    cloud->timestamp_ns++;
    EXPECT_THROW(node->pushData(cloud),std::runtime_error);
    cloud->timestamp_ns--;
    cloud->frame_id++;
    node->pushData(vision);
    EXPECT_THROW(node->pushData(cloud),std::runtime_error);
    cloud->frame_id--;
    cloud->points.clear();
    node->pushData(vision);
    EXPECT_THROW(node->pushData(cloud),std::runtime_error);
    vision->producer = Grid::Producer::FlashOcc;
    EXPECT_THROW(node->pushData(vision),std::runtime_error);
    vision->producer = Grid::Producer::FlashOccLidarTime;
    vision->confidence.pop_back();
    EXPECT_THROW(node->pushData(vision),std::runtime_error);
    EXPECT_FALSE(sink->grid);
}
}
