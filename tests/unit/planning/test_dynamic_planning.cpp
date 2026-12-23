#include "lidar_core/core/node_factory.h"
#include "lidar_core/messages/prediction.hpp"
#include <gtest/gtest.h>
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
    explicit Fixture(const char* name)
        : node(NodeFactory::instance().create(name, nlohmann::json::object())) {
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
} // namespace
