#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "lidar_core/messages/costmap_types.hpp"
#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/planning_types.hpp"
#include "nodes/planning/astar/astar_planner.h"
#include "nodes/mapping/costmap/occupancy_costmap_node.h"
#include "nodes/planning/potential_field/potential_field_planner.h"

namespace {

using lidar_core::core::BasePacket;
using lidar_core::core::CostmapConfig;
using lidar_core::core::CostmapPacket;
using lidar_core::core::Detection;
using lidar_core::core::DetectionPacket;
using lidar_core::core::EgoState;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PlanningConfig;
using lidar_core::core::PlanningPacket;
using lidar_core::core::PointXYZI;
using lidar_core::nodes::AStarPlanner;
using lidar_core::nodes::OccupancyCostmapNode;
using lidar_core::nodes::PotentialFieldPlanner;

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
        if (!typed) {
            return;
        }
        last = typed;
        ++count;
    }

    std::shared_ptr<PacketT> last;
    int count = 0;
};

constexpr size_t kSpatialNumel =
    static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
    OccupancyPacket::kDepth;

std::shared_ptr<CostmapPacket> makeBarrierCostmap() {
    auto costmap = std::make_shared<CostmapPacket>();
    costmap->width = 60;    // x in [0, 30)m
    costmap->height = 40;   // y in [-10, 10)m
    costmap->resolution = 0.5f;
    costmap->origin_x = 0.0f;
    costmap->origin_y = -10.0f;
    costmap->lethal_threshold = 0.5f;
    costmap->lethal_cost = 1.0f;
    costmap->inflation_radius = 0.5f;
    costmap->influence_dist = 2.0f;
    costmap->cost_2d.assign(
        static_cast<size_t>(costmap->width) * static_cast<size_t>(costmap->height),
        0.0f);

    auto setCell = [&](int cx, int cy, float cost) {
        costmap->cost_2d[static_cast<size_t>(cx) * costmap->height + cy] = cost;
    };

    // Lethal barrier wall across x ~= 8..10 m, y ~= -1.5..1.5 m.
    for (int cx = 16; cx <= 19; ++cx) {
        for (int cy = 17; cy <= 22; ++cy) {
            setCell(cx, cy, 1.0f);
        }
    }
    // Soft strip on the negative-y side biases A* to detour on the +y side
    // (due to grid truncation, the negative adjacent cell sits on a lethal
    // cell edge). It also adds a soft cell above the wall so the planned path
    // keeps enough clearance for trajectory smoothing.
    for (int cx = 12; cx <= 23; ++cx) {
        for (int cy = 15; cy <= 16; ++cy) {
            setCell(cx, cy, 0.4f);
        }
        setCell(cx, 23, 0.4f);
    }
    return costmap;
}

std::shared_ptr<CostmapPacket> makeCostmapOnlySafeMap() {
    auto costmap = std::make_shared<CostmapPacket>();
    costmap->width = 60;
    costmap->height = 40;
    costmap->resolution = 0.5f;
    costmap->origin_x = 0.0f;
    costmap->origin_y = -10.0f;
    costmap->lethal_threshold = 0.5f;
    costmap->lethal_cost = 1.0f;
    costmap->inflation_radius = 0.5f;
    costmap->influence_dist = 2.0f;
    costmap->cost_2d.assign(
        static_cast<size_t>(costmap->width) * static_cast<size_t>(costmap->height),
        0.0f);
    // Single soft cell far from the straight-line path.
    costmap->cost_2d[static_cast<size_t>(30) * costmap->height + 36] = 0.25f;
    return costmap;
}

PlanningConfig makePlannerConfig() {
    PlanningConfig config;
    config.goal_x = 20.0f;
    config.goal_y = 0.0f;
    config.enable_boundary = false;
    config.max_speed = 8.0f;
    config.planning_resolution = 0.1f;
    config.obstacle_influence_dist = 5.0f;
    config.repulsive_gain = 50.0f;
    config.attractive_gain = 0.5f;
    config.costmap_cost_weight = 2.0f;
    config.costmap_only = false;
    return config;
}

bool trajectoryHitsLethal(const std::vector<PlanningPacket::PathPoint>& trajectory,
                          const CostmapPacket& costmap) {
    for (const auto& pt : trajectory) {
        if (costmap.cost2DAt(pt.x, pt.y) >= costmap.lethal_threshold) {
            return true;
        }
    }
    return false;
}

float maxAbsY(const std::vector<PlanningPacket::PathPoint>& trajectory) {
    float result = 0.0f;
    for (const auto& pt : trajectory) {
        result = std::max(result, std::fabs(pt.y));
    }
    return result;
}

std::shared_ptr<CostmapPacket> buildOccupancyCostmap(
    const std::shared_ptr<OccupancyPacket>& occupancy) {
    auto costmap_node = std::make_shared<OccupancyCostmapNode>();
    costmap_node->setCostmapConfig(CostmapConfig{});
    auto capture = std::make_shared<CaptureNode<CostmapPacket>>();
    costmap_node->addDownstream(capture);
    EXPECT_TRUE(costmap_node->start());
    costmap_node->pushData(occupancy);
    EXPECT_EQ(capture->count, 1);
    return capture->last;
}

}  // namespace

TEST(PlannerCostmapTest, AStarAvoidsCostmapObstacle) {
    auto planner = std::make_shared<AStarPlanner>();
    PlanningConfig config = makePlannerConfig();
    config.costmap_only = false;
    planner->setPlannerConfig(config);
    auto capture = std::make_shared<CaptureNode<PlanningPacket>>();
    planner->addDownstream(capture);
    ASSERT_TRUE(planner->start());

    auto costmap = makeBarrierCostmap();
    costmap->frame_id = 1;
    costmap->timestamp_ns = 111;

    auto detections = std::make_shared<DetectionPacket>();
    detections->frame_id = 1;
    detections->timestamp_ns = 111;

    planner->pushData(costmap);
    EXPECT_EQ(capture->count, 0);  // non-costmap_only caches until detection
    planner->pushData(detections);

    ASSERT_EQ(capture->count, 1);
    ASSERT_NE(capture->last, nullptr);
    const auto& plan = *capture->last;
    EXPECT_EQ(plan.frame_id, 1u);
    EXPECT_EQ(plan.timestamp_ns, 111u);
    EXPECT_EQ(plan.planning_timestamp_ns, 111u);
    EXPECT_TRUE(plan.is_feasible);
    EXPECT_FALSE(plan.trajectory.empty());
    EXPECT_FALSE(trajectoryHitsLethal(plan.trajectory, *costmap));
    EXPECT_GE(maxAbsY(plan.trajectory), 1.5f);

    // A later detection frame without a matching costmap falls back to
    // detection-only planning (no crash, straight path).
    auto next_detections = std::make_shared<DetectionPacket>();
    next_detections->frame_id = 2;
    next_detections->timestamp_ns = 222;
    planner->pushData(next_detections);
    ASSERT_EQ(capture->count, 2);
    EXPECT_EQ(capture->last->frame_id, 2u);
    EXPECT_EQ(capture->last->timestamp_ns, 222u);
    EXPECT_TRUE(capture->last->is_feasible);
    EXPECT_FALSE(capture->last->trajectory.empty());

    planner->stop();
}

TEST(PlannerCostmapTest, AStarCostmapOnlyTrigger) {
    auto planner = std::make_shared<AStarPlanner>();
    PlanningConfig config = makePlannerConfig();
    config.costmap_only = true;
    planner->setPlannerConfig(config);
    auto capture = std::make_shared<CaptureNode<PlanningPacket>>();
    planner->addDownstream(capture);
    ASSERT_TRUE(planner->start());

    auto costmap = makeBarrierCostmap();
    costmap->frame_id = 42;
    costmap->timestamp_ns = 999;
    planner->pushData(costmap);

    ASSERT_EQ(capture->count, 1);
    const auto& plan = *capture->last;
    EXPECT_EQ(plan.frame_id, 42u);
    EXPECT_EQ(plan.timestamp_ns, 999u);
    EXPECT_EQ(plan.planning_timestamp_ns, 999u);
    EXPECT_TRUE(plan.obstacles.empty());
    EXPECT_TRUE(plan.cloud_points.empty());
    EXPECT_TRUE(plan.is_feasible);
    EXPECT_FALSE(plan.trajectory.empty());
    EXPECT_FALSE(trajectoryHitsLethal(plan.trajectory, *costmap));
    EXPECT_GE(maxAbsY(plan.trajectory), 1.5f);

    planner->stop();
}

TEST(PlannerCostmapTest, AStarDetectionOnlyStillWorks) {
    auto planner = std::make_shared<AStarPlanner>();
    PlanningConfig config = makePlannerConfig();
    config.costmap_only = false;
    planner->setPlannerConfig(config);
    auto capture = std::make_shared<CaptureNode<PlanningPacket>>();
    planner->addDownstream(capture);
    ASSERT_TRUE(planner->start());

    auto detections = std::make_shared<DetectionPacket>();
    detections->frame_id = 5;
    detections->timestamp_ns = 555;
    Detection obstacle;
    obstacle.x = 15.0f;
    obstacle.y = 8.0f;
    obstacle.z = 0.0f;
    obstacle.w = 2.0f;
    obstacle.l = 4.0f;
    obstacle.h = 1.5f;
    obstacle.class_id = 0;
    obstacle.score = 0.9f;
    detections->detections.push_back(obstacle);
    detections->cloud_points.push_back({1.0f, 2.0f, 3.0f, 4.0f});

    planner->pushData(detections);

    ASSERT_EQ(capture->count, 1);
    const auto& plan = *capture->last;
    EXPECT_EQ(plan.frame_id, 5u);
    EXPECT_EQ(plan.timestamp_ns, 555u);
    EXPECT_EQ(plan.planning_timestamp_ns, 555u);
    ASSERT_EQ(plan.obstacles.size(), 1u);
    EXPECT_FLOAT_EQ(plan.obstacles[0].x, 15.0f);
    ASSERT_EQ(plan.cloud_points.size(), 1u);
    EXPECT_FLOAT_EQ(plan.cloud_points[0].x, 1.0f);
    EXPECT_TRUE(plan.is_feasible);
    EXPECT_FALSE(plan.trajectory.empty());

    planner->stop();
}

TEST(PlannerCostmapTest, PotentialFieldAvoidsCostmapObstacle) {
    auto occupancy = std::make_shared<OccupancyPacket>();
    occupancy->classes.assign(kSpatialNumel, 0);
    occupancy->frame_id = 3;
    occupancy->timestamp_ns = 333;
    // Car voxel at x=8.1m, y=1.3m, z=-0.9m (ix=40, iy=134, iz=5).
    occupancy->classes[OccupancyPacket::index(40, 134, 5)] = 1;

    auto costmap = buildOccupancyCostmap(occupancy);
    ASSERT_NE(costmap, nullptr);
    EXPECT_EQ(costmap->frame_id, 3u);
    EXPECT_EQ(costmap->timestamp_ns, 333u);
    EXPECT_FLOAT_EQ(costmap->cost2DAt(8.1f, 1.3f), 1.0f);

    auto planner = std::make_shared<PotentialFieldPlanner>();
    PlanningConfig config = makePlannerConfig();
    config.costmap_only = false;
    planner->setPlannerConfig(config);
    auto capture = std::make_shared<CaptureNode<PlanningPacket>>();
    planner->addDownstream(capture);
    ASSERT_TRUE(planner->start());

    auto detections = std::make_shared<DetectionPacket>();
    detections->frame_id = 3;
    detections->timestamp_ns = 333;
    planner->pushData(costmap);
    EXPECT_EQ(capture->count, 0);
    planner->pushData(detections);

    ASSERT_EQ(capture->count, 1);
    const auto& plan = *capture->last;
    EXPECT_EQ(plan.frame_id, 3u);
    EXPECT_EQ(plan.timestamp_ns, 333u);
    EXPECT_TRUE(plan.is_feasible) << "status=" << plan.planning_status;
    EXPECT_FALSE(plan.trajectory.empty());
    EXPECT_FALSE(trajectoryHitsLethal(plan.trajectory, *costmap));
    // Obstacle is above the centerline; the field must deflect the path.
    float min_y = 0.0f;
    for (const auto& pt : plan.trajectory) {
        min_y = std::min(min_y, pt.y);
    }
    EXPECT_LT(min_y, -0.3f);

    planner->stop();
}

TEST(PlannerCostmapTest, PotentialFieldCostmapOnlyTrigger) {
    auto planner = std::make_shared<PotentialFieldPlanner>();
    PlanningConfig config = makePlannerConfig();
    config.costmap_only = true;
    planner->setPlannerConfig(config);
    auto capture = std::make_shared<CaptureNode<PlanningPacket>>();
    planner->addDownstream(capture);
    ASSERT_TRUE(planner->start());

    auto costmap = makeCostmapOnlySafeMap();
    costmap->frame_id = 11;
    costmap->timestamp_ns = 222;
    planner->pushData(costmap);

    ASSERT_EQ(capture->count, 1);
    const auto& plan = *capture->last;
    EXPECT_EQ(plan.frame_id, 11u);
    EXPECT_EQ(plan.timestamp_ns, 222u);
    EXPECT_EQ(plan.planning_timestamp_ns, 222u);
    EXPECT_TRUE(plan.obstacles.empty());
    EXPECT_TRUE(plan.cloud_points.empty());
    EXPECT_TRUE(plan.is_feasible) << "status=" << plan.planning_status;
    EXPECT_FALSE(plan.trajectory.empty());

    planner->stop();
}

// Regression from staggered barriers: FlashOCC 0.4 m cells, A* 0.5 m nodes.
// Query the original costmap along every segment, including after smoothing.
TEST(PlannerCostmapTest, StaggeredBarriersAndMetricTime) {
    auto planner = std::make_shared<AStarPlanner>();
    auto config = makePlannerConfig();
    config.costmap_only = true;
    config.goal_x = 24;
    config.enable_boundary = true;
    config.boundary_left = 4.5f;
    config.boundary_right = -4.5f;
    planner->setPlannerConfig(config);
    ASSERT_TRUE(planner->start());
    auto map = std::make_shared<OccupancyCostmapNode>();
    CostmapConfig cc{};
    cc.resolution = .4f;
    cc.inflation_radius = .8f;
    cc.influence_dist = 2;
    map->setCostmapConfig(cc);
    auto sink = std::make_shared<CaptureNode<CostmapPacket>>();
    map->addDownstream(sink);
    ASSERT_TRUE(map->start());
    auto grid = std::make_shared<OccupancyPacket>();
    grid->width = grid->height = 200;
    grid->depth = 16;
    grid->origin_x = grid->origin_y = -40;
    grid->origin_z = -1;
    grid->voxel_size = .4f;
    grid->classes.resize(grid->cellCount());
    for (int offset : {8, 14, 20}) {
        grid->evidence.assign(grid->cellCount(), 0);
        for (int x = 115; x < 119; ++x) {
            for (int y = 88; y < 99; ++y)
                grid->evidence[grid->cellIndex(x,y,3)] = OccupancyPacket::LidarHit;
            for (int y = 99; y < 112; ++y)
                grid->evidence[grid->cellIndex(x+offset,y,3)] = OccupancyPacket::LidarHit;
        }
        map->pushData(grid);
        planner->pushData(sink->last);
        auto& path = planner->getLatestTrajectory();
        if (offset == 20) { ASSERT_TRUE(path.is_feasible); }
        if (!path.is_feasible) {
            EXPECT_TRUE(path.points.empty());
            continue;
        }
        ASSERT_GT(path.points.size(), 1u);
        EXPECT_NEAR(path.total_time, path.total_length/config.max_speed, 1e-4);
        for (size_t i=1; i<path.points.size(); ++i) {
            const auto& a = path.points[i-1];
            const auto& b = path.points[i];
            for (int j=0; j<=50; ++j) {
                float t = j/50.f;
                ASSERT_LT(sink->last->cost2DAt(a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)), cc.lethal_threshold);
            }
        }
    }
}

TEST(PlannerCostmapTest, RejectBlockedStartAndCornerCut) {
    AStarPlanner planner;
    auto config = makePlannerConfig();
    config.costmap_only = true;
    config.goal_x = 2;
    planner.setPlannerConfig(config);
    ASSERT_TRUE(planner.start());
    auto map = makeCostmapOnlySafeMap();
    map->origin_x = -.25f;
    map->origin_y = -10.25f;
    map->cost_2d[20] = 1;
    planner.pushData(map);
    EXPECT_FALSE(planner.isPlanningFeasible());
    map->cost_2d[20] = 0;
    for (int index : {19,21,60}) map->cost_2d[index] = 1;
    planner.pushData(map);
    EXPECT_FALSE(planner.isPlanningFeasible());
}
