#include "lidar_core/core/node_factory.h"
#include "lidar_core/messages/prediction.hpp"
#include <gtest/gtest.h>
#include <fstream>
#include <unistd.h>
#ifdef TEST_CONTROL
#include "nodes/control/pid/pid_controller.h"
#endif

namespace {
using namespace lidar_core::core;

template <class T> struct Sink : Node {
    Sink() : Node("capture") {}
    bool start() override { return true; }
    void stop() override {}
    void pushData(std::shared_ptr<BasePacket> p) override { last = std::dynamic_pointer_cast<T>(p); }
    std::shared_ptr<T> last;
};

template <class T> struct Fixture {
    std::shared_ptr<Node> node;
    std::shared_ptr<Sink<T>> capture = std::make_shared<Sink<T>>();
    explicit Fixture(const char* name, const nlohmann::json& params = nlohmann::json::object())
        : node(NodeFactory::instance().create(name, params)) {
        node->addDownstream(capture);
        EXPECT_TRUE(node->start());
    }
    template <class A, class B> std::shared_ptr<T> send(A a, B b, int frame = 1) {
        capture->last.reset();
        a.frame_id = b.frame_id = frame;
        a.timestamp_ns = b.timestamp_ns = frame * 500000000ULL;
        node->pushData(std::make_shared<A>(a));
        node->pushData(std::make_shared<B>(b));
        EXPECT_TRUE(capture->last);
        return capture->last;
    }
};

TEST(Dynamic, StaticCloudProtectsGroundAndOnlyUsesObservedBox) {
    Fixture<PointCloudPacket> filter("static_cloud");
    PredictionPacket p;
    p.pose.valid = true;
    p.pose.frame_id = 1;
    p.pose.timestamp_ns = 500000000ULL;
    p.moving.push_back({1, 0, 4, 1, .9f, false, -.85f, 2.2f,
                        {{10, 0, M_PI_2, 0}, {20, 0, 0, 0}}, 5});
    PointCloudPacket cloud;
    cloud.points = {{10, 1.5, -.6, 0}, {11.1, 0, -.6, 1}, {10, 0, 2, 2},
                    {10, 0, -1.8, 3}, {10, 0, -1.7, 4}, {20, 0, -.6, 5}};
    auto out = filter.send(cloud, p);
    ASSERT_EQ(out->points.size(), 5u);
    for (size_t i = 0; i < out->points.size(); ++i)
        EXPECT_EQ(out->points[i].intensity, i + 1);
    auto& f = p.moving.front();
    f.speed = 1;
    EXPECT_EQ(filter.send(cloud, p)->points.size(), 6u);
    f.category = 1;
    EXPECT_EQ(filter.send(cloud, p)->points.size(), 5u);
    f.coasting = true;
    EXPECT_EQ(filter.send(cloud, p)->points.size(), 6u);
    f.coasting = false;
    f.confidence = .1f;
    EXPECT_EQ(filter.send(cloud, p)->points.size(), 6u);
    f.confidence = .9f;
    f.samples.clear();
    EXPECT_EQ(filter.send(cloud, p)->points.size(), 6u);
    EXPECT_THROW(filter.send(cloud, p, 2), std::invalid_argument);
}

TEST(Dynamic, PredictionCoordinatesTurnAndCoasting) {
    Fixture<PredictionPacket> predictor("motion_predictor");
    EgoPosePacket pose;
    pose.valid = true;
    pose.transform[0] = pose.transform[5] = 0;
    pose.transform[1] = -1;
    pose.transform[4] = 1;
    DetectionPacket tracks;
    auto& d = tracks.detections.emplace_back();
    d.x = 10;
    d.w = 4;
    d.l = 2;
    d.h = 1.6;
    d.score = .9;
    d.track_id = 4;
    d.track_active = true;
    d.track_age = 2;
    d.heading = M_PI_2;
    d.speed = 2;
    auto first = predictor.send(tracks, pose);
    ASSERT_EQ(first->moving.size(), 1u);
    auto& samples = first->moving.front().samples;
    ASSERT_EQ(samples.size(), 16u);
    EXPECT_NEAR(samples.back().x, 16, .001);
    EXPECT_NEAR(samples.back().y, 0, .001);
    d.heading += .3f;
    pose.transform[7] = 1;
    auto next = predictor.send(tracks, pose, 2);
    EXPECT_NEAR(next->ego_speed, 2, .001);
    EXPECT_GT(next->moving.front().samples.back().y, 2);
    auto coast = predictor.send(DetectionPacket{}, pose, 3);
    ASSERT_EQ(coast->moving.size(), 1u);
    EXPECT_TRUE(coast->moving[0].coasting);
    EXPECT_LT(coast->moving[0].confidence, next->moving[0].confidence);
    EXPECT_TRUE(predictor.send(DetectionPacket{}, pose, 4)->moving.empty());
    d.speed = .3f;
    EXPECT_TRUE(predictor.send(tracks, pose, 5)->moving.empty());
    d.speed = 3;
    predictor.send(tracks, pose, 6);
    pose.reset_map = true;
    EXPECT_TRUE(predictor.send(DetectionPacket{}, pose, 7)->moving.empty());
}

TEST(Dynamic, StableMotionGuardsJumpsAndKeepsMeasuredObstacles) {
    Fixture<PredictionPacket> predictor("motion_predictor",
                                        {{"confirm_motion", true}, {"stable_motion", true}});
    EgoPosePacket pose;
    pose.valid = true;
    DetectionPacket tracks;
    auto& d = tracks.detections.emplace_back();
    d.x = 10;
    d.w = 4;
    d.l = 2;
    d.h = 1.6f;
    d.score = .85f;
    d.track_id = 8;
    d.track_active = d.pillar_supported = true;
    d.track_age = 2;
    d.heading = M_PI_2;
    d.speed = 8;
    auto jump = predictor.send(tracks, pose);
    EXPECT_TRUE(jump->moving.empty());
    ASSERT_EQ(jump->stationary.size(), 1u);
    // A second measurement along the car axis is enough for fast traffic.
    // The footprint can be fitted in either of two opposite directions.
    d.track_id = 9;
    d.heading = 0;
    d.rt = M_PI;
    auto aligned = predictor.send(tracks, pose, 2);
    EXPECT_TRUE(aligned->stationary.empty());
    ASSERT_EQ(aligned->moving.size(), 1u);
    EXPECT_NEAR(aligned->moving.front().samples.back().x, 34, .01f);
    ++d.track_age;
    d.x += 4;
    d.heading = .3f;
    auto noisy = predictor.send(tracks, pose, 3);
    ASSERT_EQ(noisy->moving.size(), 1u);
    const auto& end = noisy->moving.front().samples.back();
    EXPECT_LT(std::abs(end.yaw - d.rt), .4f);
    EXPECT_GT(end.x, 35.f);
    EXPECT_GT(end.y, 0);
    EXPECT_LT(end.y, 8.f);
}

TEST(Dynamic, StaticRetentionUsesPoseFreeRaysAndClassGates) {
    Fixture<OccupancyPacket> split("static_occupancy");
    PredictionPacket p;
    p.pose.valid = true;
    p.moving.push_back({1, 0, 4, 2, .8f, false, .5f, 1, {{4.5f, .5f, 0, 0}}});
    OccupancyPacket g;
    g.width = 10;
    g.height = g.depth = 1;
    g.origin_x = g.origin_y = g.origin_z = 0;
    g.voxel_size = 1;
    g.classes = {0, 0, 0, 1, 6, 13, 0, 13, 13, 13};
    g.evidence.resize(10);
    g.evidence[6] = OccupancyPacket::LidarHit;
    p.pose.frame_id = 1;
    p.pose.timestamp_ns = 500000000;
    auto s = split.send(g, p);
    EXPECT_EQ(s->classes[3], 0);
    EXPECT_EQ(s->classes[4], 6);
    EXPECT_EQ(s->classes[5], 13);
    EXPECT_TRUE(s->obstacleEvidence(6));
    EXPECT_EQ(g.classes[3], 1);
    g.classes.assign(10, 0);
    g.evidence.assign(10, 0);
    g.evidence[7] = OccupancyPacket::LidarFree;
    p.pose.frame_id++;
    p.pose.timestamp_ns += 500000000;
    p.pose.transform[3] = 1;
    auto n = split.send(g, p, 2);
    EXPECT_EQ(n->classes[6], 13);
    EXPECT_EQ(n->classes[7], 0);
    p.pose.frame_id++;
    p.pose.timestamp_ns += 500000000;
    EXPECT_EQ(split.send(g, p, 3)->classes[6], 0);
    EXPECT_THROW(split.send(g, p, 4), std::invalid_argument);
}

TEST(Dynamic, StaticTransferCanResolveConflictsInsideConfirmedMovingBox) {
    Fixture<OccupancyPacket> split(
        "static_occupancy",
        {{"clear_all_classes", true}, {"moving_clear_margin_m", 1.f}});
    PredictionPacket p;
    p.pose.valid = true;
    p.pose.frame_id = 1;
    p.pose.timestamp_ns = 500000000ULL;
    p.moving.push_back({1, 0, 4, 2, .9f, false, .5f, 1, {{5, .5f, 0, 0}}});
    OccupancyPacket g;
    g.width = 12;
    g.height = g.depth = 1;
    g.origin_x = g.origin_y = g.origin_z = 0;
    g.voxel_size = 1;
    g.classes.assign(12, 0);
    g.classes[1] = 1;   // outside the moving-box margin
    g.classes[2] = 1;   // same-class target edge in the margin
    g.classes[3] = 15;  // semantic conflict inside the fitted box
    g.classes[4] = 1;
    g.classes[5] = 0;   // unlabelled return inside the fitted box
    g.classes[6] = 1;
    g.classes[7] = 15;  // structural class in the margin stays blocking
    g.classes[8] = 15;  // outside the moving-box margin
    g.evidence.assign(12, 0);
    g.evidence[5] = OccupancyPacket::LidarHit;
    auto out = split.send(g, p);
    EXPECT_EQ(out->classes[1], 1);
    for (int i : {2, 3, 4, 5, 6}) EXPECT_EQ(out->classes[i], 0);
    EXPECT_FALSE(out->obstacleEvidence(5));
    EXPECT_EQ(out->classes[7], 15);
    EXPECT_EQ(out->classes[8], 15);

    g.classes.assign(12, 0);
    g.evidence.assign(12, 0);
    p.moving.clear();
    p.pose.frame_id = 2;
    p.pose.timestamp_ns = 1000000000ULL;
    auto next = split.send(g, p, 2);
    EXPECT_EQ(next->classes[3], 0);
    EXPECT_EQ(next->classes[8], 15);
}

TEST(Dynamic, LargeGridRetainsHistoryWithoutRefreshingExpiredVoxels) {
    Fixture<OccupancyPacket> split("static_occupancy");
    PredictionPacket p;
    p.pose.valid = true;
    OccupancyPacket grid;
    grid.width = grid.height = 200;
    grid.depth = 16;
    grid.voxel_size = .4f;
    grid.classes.resize(grid.cellCount());
    grid.evidence.resize(grid.cellCount());
    auto run = [&](int frame) {
        p.pose.frame_id = frame;
        p.pose.timestamp_ns = frame * 500000000ULL;
        return split.send(grid, p, frame);
    };
    const auto k = grid.cellIndex(30,40,5);
    grid.classes[k] = grid.classes[k+1] = 13;
    run(1);
    grid.classes[k] = grid.classes[k+1] = 0;
    grid.evidence[k+1] = OccupancyPacket::LidarFree;
    grid.classes[k+2] = 14;
    auto second = run(2);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->classes[k],13);
    EXPECT_EQ(second->classes[k+1],0);
    grid.classes[k+2] = 0;
    auto third = run(3);
    ASSERT_TRUE(third);
    EXPECT_EQ(third->classes[k],0);
    EXPECT_EQ(third->classes[k+2],14);
}

CostmapPacket emptyMap() {
    CostmapPacket m;
    m.width = 200;
    m.height = 100;
    m.origin_x = -10;
    m.origin_y = -10;
    m.resolution = .2f;
    m.cost_2d.resize(m.width * m.height);
    return m;
}

CostmapPacket wideMap() {
    CostmapPacket m;
    m.width = 400;
    m.height = 120;
    m.origin_x = -20;
    m.origin_y = -12;
    m.resolution = .2f;
    m.cost_2d.assign(m.width * m.height, 0);
    return m;
}

TEST(Dynamic, DetectionConstrainsFirstPlanAndSlowMotionNeedsConfirmation) {
    Fixture<PredictionPacket> predictor("motion_predictor", {{"confirm_motion", true}});
    Fixture<PlanningPacket> planner("spacetime_planner");
    EgoPosePacket pose;
    pose.valid = true;
    DetectionPacket tracks;
    auto& d = tracks.detections.emplace_back();
    d.x = 2.5f;
    d.w = 4;
    d.l = 2;
    d.h = 1.6f;
    d.score = .8f;
    d.track_id = 5;
    d.track_active = d.pillar_supported = true;
    d.track_age = 1;
    auto first = predictor.send(tracks, pose);
    EXPECT_TRUE(first->moving.empty());
    ASSERT_EQ(first->stationary.size(), 1u);
    EXPECT_FALSE(planner.send(emptyMap(), *first)->is_feasible);
    d.speed = 1.2f;
    d.heading = M_PI;
    ++d.track_age;
    EXPECT_TRUE(predictor.send(tracks, pose, 2)->moving.empty());
    d.heading = 0;
    ++d.track_age;
    EXPECT_TRUE(predictor.send(tracks, pose, 3)->moving.empty());
    ++d.track_age;
    d.x += .6f;
    auto confirmed = predictor.send(tracks, pose, 4);
    EXPECT_EQ(confirmed->moving.size(), 1u);
    EXPECT_TRUE(confirmed->stationary.empty());
    d.speed = 4;
    pose.reset_map = true;
    EXPECT_EQ(predictor.send(tracks, pose, 5)->moving.size(), 1u);
}

TEST(Dynamic, SweepChecksBodyAndTimeOfCrossing) {
    Fixture<PlanningPacket> planner("spacetime_planner");
    auto m = emptyMap();
    PredictionPacket p;
    p.ego_speed = 5;
    auto clear = planner.send(m, p);
    ASSERT_TRUE(clear->is_feasible);
    ASSERT_EQ(clear->trajectory.size(), 16u);
    Forecast crossing{4, 1, .6f, .6f, 1, false, 0, 1, {}};
    for (int i = 0; i <= 15; ++i)
        crossing.samples.push_back({10.f, -7.f + i, 0, .3f});
    p.moving.push_back(crossing);
    auto yield = planner.send(m, p);
    ASSERT_TRUE(yield->is_feasible);
    EXPECT_LT(yield->trajectory[7].x, 7);
    for (auto& point : yield->trajectory) {
        EXPECT_LE(std::abs(point.curvature), .2f);
        EXPECT_LE(point.acceleration, 2.501f);
        EXPECT_GE(point.acceleration, -4.001f);
    }
    for (auto& state : p.moving.front().samples)
        state.y += 7;
    auto early = planner.send(m, p);
    ASSERT_TRUE(early->is_feasible);
    EXPECT_GT(early->trajectory[7].x, yield->trajectory[7].x);
    // With a stopped ego the same crossing can be handled by waiting.
    p.ego_speed = 0;
    for (int i = 0; i <= p.steps; ++i)
        p.moving[0].samples[i] = {4.f, std::max(0.f, (i - 6) * 1.f), 0, .25f};
    auto wait = planner.send(m, p);
    ASSERT_TRUE(wait->is_feasible);
    EXPECT_FLOAT_EQ(wait->trajectory[1].speed, 0);
    EXPECT_GT(wait->trajectory.back().speed, 0);
    // Fast crossing between samples, and a static cell under the vehicle flank.
    p.moving.front().samples[0] = {0, -5, 0, 0};
    p.moving.front().samples[1] = {0, 5, 0, 0};
    EXPECT_FALSE(planner.send(m, p)->is_feasible);
    p.moving.clear();
    m.cost_2d[50 * 100 + 54] = 1;
    EXPECT_FALSE(planner.send(m, p)->is_feasible);
}

TEST(Dynamic, FasterLeaderKeepsCurrentSpeedAboveCruiseTarget) {
    Fixture<PlanningPacket> planner("spacetime_planner",
                                    {{"cruise_speed", 6.f},
                                     {"max_accel", 1.5f},
                                     {"max_decel", 2.5f},
                                     {"max_lateral_accel", 1.2f}});
    PredictionPacket p;
    p.ego_speed = 15;
    Forecast leader{5, 0, 4, 2, 1, false, -1, 1.6f, {}};
    for (int i = 0; i <= p.steps; ++i)
        leader.samples.push_back({25.f + 3.f * i, 0, 0, .2f});
    p.moving.push_back(leader);
    auto plan = planner.send(wideMap(), p);
    ASSERT_TRUE(plan->is_feasible);
    EXPECT_EQ(plan->planning_status, "Progress");
    EXPECT_NEAR(plan->trajectory.back().speed, 15.f, .1f);
    EXPECT_GT(plan->trajectory.back().x, 44.f);
    EXPECT_NEAR(plan->trajectory.back().y, 0.f, .1f);
}

TEST(Dynamic, SlowerLeaderTriggersLaneChangeWhenAdjacentLaneIsOpen) {
    Fixture<PlanningPacket> planner("spacetime_planner",
                                    {{"cruise_speed", 10.f},
                                     {"max_accel", 2.f},
                                     {"max_decel", 4.f},
                                     {"max_lateral_accel", 2.f}});
    PredictionPacket p;
    p.ego_speed = 10;
    Detection leader{};
    leader.x = 30;
    leader.w = 4;
    leader.l = 2;
    leader.h = 1.6f;
    leader.score = 1;
    leader.class_id = 0;
    p.stationary.push_back(leader);
    auto plan = planner.send(wideMap(), p);
    ASSERT_TRUE(plan->is_feasible);
    EXPECT_GT(std::abs(plan->trajectory.back().y), 2.f);
    EXPECT_GT(plan->trajectory.back().speed, 8.f);
    EXPECT_GT(plan->trajectory.back().x, 24.f);
}

TEST(Dynamic, SlowerLeaderIsFollowedWhenAdjacentLanesBlocked) {
    Fixture<PlanningPacket> planner("spacetime_planner",
                                    {{"cruise_speed", 10.f},
                                     {"max_accel", 2.f},
                                     {"max_decel", 4.f},
                                     {"max_lateral_accel", 2.f}});
    auto m = wideMap();
    for (int ix = 0; ix < m.width; ++ix) {
        const float x = m.origin_x + (ix + .5f) * m.resolution;
        if (x < 8 || x > 50) continue;
        for (int iy = 0; iy < m.height; ++iy) {
            const float y = m.origin_y + (iy + .5f) * m.resolution;
            if (std::abs(y) >= 1.7f && std::abs(y) <= 2.8f)
                m.cost_2d[ix * m.height + iy] = 1;
        }
    }
    PredictionPacket p;
    p.ego_speed = 10;
    Forecast leader{5, 0, 4, 2, 1, false, -1, 1.6f, {}};
    for (int i = 0; i <= p.steps; ++i)
        leader.samples.push_back({18.f + .8f * i, 0, 0, .2f});
    p.moving.push_back(leader);
    auto plan = planner.send(m, p);
    ASSERT_TRUE(plan->is_feasible);
    EXPECT_LT(std::abs(plan->trajectory.back().y), .5f);
    EXPECT_LT(plan->trajectory.back().speed, 6.f);
    EXPECT_GT(plan->trajectory.back().speed, 3.f);
}

TEST(Dynamic, RejectStaleAndTruncatedInputs) {
    Fixture<PlanningPacket> planner("spacetime_planner");
    PredictionPacket p;
    auto map = std::make_shared<CostmapPacket>(emptyMap());
    map->timestamp_ns = 100;
    planner.node->pushData(map);
    p.timestamp_ns = 99;
    EXPECT_THROW(planner.node->pushData(std::make_shared<PredictionPacket>(p)), std::runtime_error);
    p.moving.push_back({1, 0, 4, 2, 1, false, 0, 1, {}});
    EXPECT_THROW(planner.send(*map, p), std::runtime_error);
    EXPECT_FALSE(planner.capture->last);
}

#ifdef TEST_CONTROL
TEST(Dynamic, OfflineLongitudinalPidLoopStopsBeforeWall) {
    Fixture<PlanningPacket> planner("spacetime_planner");
    lidar_core::nodes::PIDController pid;
    lidar_core::nodes::PIDParams gains;
    gains.preview_seconds = .4f;
    gains.ki_speed = gains.kd_speed = 0;
    pid.setPIDParams(gains);
    ASSERT_TRUE(pid.start());
    EgoState ego;
    ego.dt = .1f;
    float position = 0, peak = 0;
    bool braked = false;
    for (int i = 1; i <= 110; ++i) {
        PredictionPacket p;
        p.ego_speed = ego.speed;
        auto m = emptyMap();
        int wall = int((22 - position - m.origin_x) / m.resolution);
        ASSERT_GE(wall, 0);
        for (int y = 0; y < m.height; ++y)
            m.cost_2d[wall * m.height + y] = 1;
        auto plan = planner.send(m, p, i);
        pid.updateEgoState(ego);
        pid.pushData(plan);
        const auto& u = pid.getLatestCommand();
        EXPECT_TRUE(u.is_valid);
        braked |= u.brake > 0;
        ego.speed = std::max(0.f, ego.speed + ego.dt * (2.5f * u.throttle - 4 * u.brake));
        position += ego.speed * ego.dt;
        peak = std::max(peak, ego.speed);
        ASSERT_LT(position + 2.25f, 22);
    }
    EXPECT_GT(peak, 3);
    EXPECT_TRUE(braked);
    EXPECT_LT(ego.speed, .2);
    auto invalid = std::make_shared<PlanningPacket>();
    invalid->trajectory.emplace_back().speed = 8;
    pid.pushData(invalid);
    EXPECT_EQ(pid.getLatestCommand().throttle, 0);
    EXPECT_EQ(pid.getLatestCommand().brake, 1);
}
#endif

TEST(Dynamic, GlobalRouteRequiresLocalizationAndStopsAtGoal) {
    char path[] = "/tmp/navigation-route-XXXXXX";
    const int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    std::ofstream(path) << "index,x,y,z,clearance_m,heading_rad,arc_length_m\n"
                        << "0,10,20,0,3,0,0\n1,30,21,0,3,0,20.024984\n";
    Fixture<PlanningPacket> planner("spacetime_planner", {{"global_route_csv", std::string(path)}});
    std::remove(path);
    PredictionPacket p;
    p.ego_speed = 5;
    p.pose.valid = true;
    auto m = emptyMap();
    EXPECT_FALSE(planner.send(m, p)->is_feasible);
    p.pose.relocalized = true;
    auto& t = p.pose.map_from_lidar;
    t[0] = t[5] = t[10] = t[15] = 1;
    t[3] = 10;
    t[7] = 20;
    auto plan = planner.send(m, p, 2);
    ASSERT_TRUE(plan->is_feasible);
    EXPECT_GT(plan->goal_y, .1);
    EXPECT_GT(plan->trajectory.back().y, .5);
    t[3] = 24;
    t[7] = 20.7f;
    auto braking = planner.send(m, p, 3);
    ASSERT_TRUE(braking->is_feasible);
    EXPECT_NEAR(braking->trajectory.back().speed, 0, 1e-3);
    EXPECT_LE(braking->trajectory.back().x, 6.);
    t[3] = 30;
    t[7] = 21;
    p.ego_speed = 0;
    auto end = planner.send(m, p, 4);
    ASSERT_TRUE(end->is_feasible);
    EXPECT_EQ(end->planning_status, "Stop");
    EXPECT_FLOAT_EQ(end->trajectory.back().x, 0);
    p.pose.degraded = true;
    const auto degraded = planner.send(m, p, 5);
    EXPECT_FALSE(degraded->is_feasible);
    EXPECT_TRUE(degraded->trajectory.empty());
    EXPECT_EQ(degraded->planning_status, "Invalid or degraded pose");
    p.pose.degraded = false;
    p.pose.reset_map = true;
    const auto reset = planner.send(m, p, 6);
    EXPECT_FALSE(reset->is_feasible);
    EXPECT_EQ(reset->planning_status, "Invalid or degraded pose");
}

TEST(Dynamic, RoadPriorOnlyRanksFeasibleTrajectoriesAfterRelocalization) {
    Fixture<PlanningPacket> planner("spacetime_planner");
    PredictionPacket p;
    p.ego_speed = 5;
    p.pose.valid = true;
    p.pose.road_reference = {{1.f, 0.f}, {18.f, 1.f}, {28.f, 1.f}};
    auto m = emptyMap();
    auto unverified = planner.send(m, p);
    ASSERT_TRUE(unverified->is_feasible);
    EXPECT_NEAR(unverified->trajectory.back().y, 0.f, .01f);
    p.pose.relocalized = true;
    auto guided = planner.send(m, p, 2);
    ASSERT_TRUE(guided->is_feasible);
    EXPECT_GT(guided->trajectory.back().y, .5f);
    p.pose.degraded = true;
    EXPECT_NEAR(planner.send(m, p, 3)->trajectory.back().y, 0.f, .01f);
    p.pose.degraded = false;
    std::fill(m.cost_2d.begin(), m.cost_2d.end(), m.lethal_threshold);
    EXPECT_FALSE(planner.send(m, p, 4)->is_feasible);
}
} // namespace
