#include <gtest/gtest.h>

#include <sqlite3.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "nodes/planning/navigation/global_navigation.h"
#include "nodes/planning/dynamic/replay.h"

namespace {

using namespace lidar_core::nodes::navigation;

constexpr int kSide = 32;
constexpr int kDepth = 16;

class TempMap {
public:
    TempMap() {
        char path[] = "/tmp/global-navigation-XXXXXX";
        const char* dir = mkdtemp(path);
        if (!dir) throw std::runtime_error("mkdtemp failed");
        directory_ = dir;
        database_ = directory_ / "map.sqlite3";
    }

    ~TempMap() {
        if (!directory_.empty()) std::filesystem::remove_all(directory_);
    }

    void write(const std::vector<std::pair<int, int>>& roads) {
        sqlite3* db = nullptr;
        ASSERT_EQ(sqlite3_open(database_.c_str(), &db), SQLITE_OK);
        char* error = nullptr;
        const char* schema =
            "CREATE TABLE metadata(id INTEGER PRIMARY KEY,version INTEGER,"
            "frame TEXT,res REAL);"
            "CREATE TABLE tiles(x INTEGER,y INTEGER,z INTEGER,labels BLOB NOT NULL,"
            "PRIMARY KEY(x,y,z)) WITHOUT ROWID;"
            "INSERT INTO metadata VALUES(1,1,'synthetic',1.0);";
        ASSERT_EQ(sqlite3_exec(db, schema, nullptr, nullptr, &error), SQLITE_OK)
            << (error ? error : "");
        if (error) sqlite3_free(error);

        std::array<uint8_t, kSide * kSide * kDepth> labels{};
        for (const auto& [x, y] : roads) {
            ASSERT_GE(x, 0);
            ASSERT_LT(x, kSide);
            ASSERT_GE(y, 0);
            ASSERT_LT(y, kSide);
            const size_t index =
                (size_t(x) * size_t(kSide) + size_t(y)) * size_t(kDepth) + 5u;
            labels[index] = 9;
        }
        sqlite3_stmt* insert = nullptr;
        ASSERT_EQ(sqlite3_prepare_v2(
                      db, "INSERT INTO tiles VALUES(0,0,0,?)", -1, &insert, nullptr),
                  SQLITE_OK);
        ASSERT_EQ(sqlite3_bind_blob(insert, 1, labels.data(), int(labels.size()),
                                    SQLITE_TRANSIENT),
                  SQLITE_OK);
        ASSERT_EQ(sqlite3_step(insert), SQLITE_DONE);
        sqlite3_finalize(insert);
        sqlite3_close(db);
    }

    std::string path() const { return database_.string(); }

private:
    std::filesystem::path directory_;
    std::filesystem::path database_;
};

TEST(GlobalNavigation, PlansAroundBlockedRoadAndRejectsDisconnectedGoal) {
    TempMap map;
    std::vector<std::pair<int, int>> roads;
    for (int x = 1; x <= 30; ++x) {
        for (int y = 5; y <= 24; ++y) {
            const bool wall = x >= 13 && x <= 16 && y >= 10 && y <= 19;
            if (!wall) roads.emplace_back(x, y);
        }
    }
    map.write(roads);

    GlobalRoutingConfig config;
    config.expected_frame = "synthetic";
    config.vehicle_width_m = 1.6;
    config.safety_margin_m = 0.25;
    config.snap_radius_m = 1.5;
    GlobalNavigationMap navigation(map.path(), config);
    ASSERT_EQ(navigation.frame(), "synthetic");
    EXPECT_DOUBLE_EQ(navigation.resolution(), 1.0);
    EXPECT_GT(navigation.road_cells(), 500u);

    const Pose2D start{2.5, 14.5, 0.0};
    const auto route = navigation.plan(start, {28.5, 14.5});
    ASSERT_TRUE(route.feasible) << route.status;
    EXPECT_EQ(route.status, "Evaluated");
    EXPECT_GT(route.length_m, 27.0);
    EXPECT_GT(route.points.size(), 20u);
    for (const auto& point : route.points) {
        EXPECT_FALSE(point.x >= 13.0 && point.x < 17.0 &&
                     point.y >= 10.0 && point.y < 20.0)
            << "route crossed the removed road wall";
    }

    TempMap blocked;
    std::vector<std::pair<int, int>> split;
    for (int x = 1; x <= 30; ++x)
        for (int y = 5; y <= 24; ++y)
            if (x != 15) split.emplace_back(x, y);
    blocked.write(split);
    GlobalNavigationMap split_map(blocked.path(), config);
    const auto impossible = split_map.plan(start, {26.5, 14.5});
    EXPECT_FALSE(impossible.feasible);
    EXPECT_EQ(impossible.status,
              "No route connects the start and goal through mapped road");
}

TEST(GlobalNavigation, ClosedLoopKinematicModelTracksNewRoute) {
    TempMap map;
    std::vector<std::pair<int, int>> roads;
    for (int x = 1; x <= 30; ++x)
        for (int y = 7; y <= 23; ++y)
            roads.emplace_back(x, y);
    map.write(roads);

    GlobalRoutingConfig routing;
    routing.expected_frame = "synthetic";
    routing.vehicle_width_m = 1.6;
    routing.safety_margin_m = 0.25;
    routing.snap_radius_m = 1.5;
    GlobalNavigationMap navigation(map.path(), routing);
    const auto route = navigation.plan({2.5, 15.5, 0.0}, {28.5, 15.5});
    ASSERT_TRUE(route.feasible) << route.status;

    VehicleConfig vehicle;
    vehicle.length_m = 2.8;
    vehicle.width_m = 1.6;
    vehicle.wheelbase_m = 1.5;
    vehicle.max_speed_mps = 2.5;
    vehicle.max_accel_mps2 = 1.5;
    vehicle.max_decel_mps2 = 2.0;
    vehicle.max_lateral_accel_mps2 = 1.2;
    vehicle.max_steer_angle_rad = 0.55;
    vehicle.steering_rate_radps = 1.5;
    vehicle.dt_s = 0.05;
    vehicle.goal_tolerance_m = 0.4;
    vehicle.max_steps = 1200;
    RouteTrackerConfig tracker;
    tracker.lookahead_min_m = 1.2;
    tracker.lookahead_speed_gain_s = 0.5;
    tracker.lookahead_max_m = 3.0;
    tracker.speed_gain = 1.2;
    tracker.max_cross_track_m = 0.8;
    tracker.stopped_speed_mps = 0.1;

    const auto simulation =
        navigation.simulate(route, {2.5, 15.5, 0.0}, vehicle, tracker);
    EXPECT_TRUE(simulation.reached) << simulation.status;
    EXPECT_FALSE(simulation.collision);
    EXPECT_EQ(simulation.status, "Reached");
    EXPECT_LE(simulation.goal_error_m, 0.4);
    EXPECT_LE(simulation.max_cross_track_m, 0.8);
    ASSERT_GT(simulation.steps.size(), 10u);
    EXPECT_LE(simulation.steps.back().speed_mps, 0.1);
    for (const auto& step : simulation.steps) {
        EXPECT_LE(std::abs(step.steering_angle_rad),
                  vehicle.max_steer_angle_rad + 1e-9);
        EXPECT_GE(step.throttle, 0.0);
        EXPECT_LE(step.throttle, 1.0);
        EXPECT_GE(step.brake, 0.0);
        EXPECT_LE(step.brake, 1.0);
        EXPECT_GE(step.speed_mps, 0.0);
        EXPECT_LE(step.speed_mps, vehicle.max_speed_mps + 1e-9);
    }
}

TEST(GlobalNavigation, CsvRouteAndRotatedTarget) {
    TempMap temp;
    const auto file = temp.path() + ".csv";
    std::ofstream csv(file);
    csv << "index,x,y,z,clearance_m,heading_rad,arc_length_m\n"
        << "0,10,0,0,3,1.57,0\n1,10,80,0,3,1.57,80\n" << std::flush;
    const auto route = loadRouteCsv(file, "synthetic");
    const Pose2D pose{9, 55, std::acos(-1.) / 2};
    const auto match = GlobalRouteTracker::project(route, pose);
    EXPECT_DOUBLE_EQ(match.s, 55);
    EXPECT_DOUBLE_EQ(match.cross_track, 1);
    const auto target = GlobalRouteTracker::localTarget(route, pose, match.s, 5, {});
    EXPECT_NEAR(target.x, 5, 1e-6);
    EXPECT_NEAR(target.y, -1, 1e-6);
    csv << "2,10,81,0,3,1.57,79\n" << std::flush;
    EXPECT_THROW(loadRouteCsv(file, "synthetic"), std::invalid_argument);
}

TEST(GlobalNavigation, ReplansAndExecutesOnlyFirstSample) {
    TempMap temp;
    std::vector<std::pair<int, int>> road;
    for (int x = 0; x <= 31; ++x)
        for (int y = 6; y <= 24; ++y)
            road.emplace_back(x, y);
    temp.write(road);
    GlobalNavigationMap map(temp.path(), {});
    const Pose2D start{4.5, 14.5, 0};
    auto route = map.plan(start, {26.5, 17.5});
    ASSERT_TRUE(route.feasible);
    RouteTrackerConfig tracker;
    tracker.local_planning = true;
    const auto run = map.simulate(route, start, {}, tracker);
    ASSERT_TRUE(run.reached) << run.status;
    EXPECT_FALSE(run.collision);
    EXPECT_LE(run.goal_error_m, 0.5);
    EXPECT_LE(run.steps.back().speed_mps, tracker.stopped_speed_mps);
    ASSERT_EQ(run.local_plans.size(), (run.steps.size() - 1) * 20);
    for (size_t i = 1; i < run.steps.size(); ++i) {
        const auto& first = run.local_plans[(i - 1) * 20];
        EXPECT_EQ(first.step, int(i - 1));
        EXPECT_DOUBLE_EQ(first.pose.x, run.steps[i].pose.x);
        EXPECT_DOUBLE_EQ(first.pose.y, run.steps[i].pose.y);
        EXPECT_DOUBLE_EQ(first.speed_mps, run.steps[i].speed_mps);
    }
    route.frame = "other";
    EXPECT_EQ(map.simulate(route, start, {}, tracker).status, "Route frame mismatch");
}

TEST(GlobalNavigation, StaleRouteStopsAtUnknownStrip) {
    TempMap temp;
    std::vector<std::pair<int, int>> road;
    for (int x = 0; x <= 31; ++x)
        for (int y = 6; y <= 24; ++y)
            if (x != 15) road.emplace_back(x, y);
    temp.write(road);
    GlobalNavigationMap map(temp.path(), {});
    GlobalRoute route;
    route.frame = "synthetic";
    route.feasible = true;
    route.length_m = 22;
    route.points = {{4.5, 15.5}, {26.5, 15.5, 0, 0, 3, 22}};
    RouteTrackerConfig tracker;
    tracker.local_planning = true;
    VehicleConfig vehicle;
    vehicle.max_steps = 200;
    const auto run = map.simulate(route, {4.5, 15.5, 0}, vehicle, tracker);
    EXPECT_FALSE(run.reached);
    EXPECT_FALSE(run.collision);
    ASSERT_GT(run.steps.size(), 1u);
    EXPECT_LT(run.steps.back().pose.x + vehicle.length_m / 2, 15);
    EXPECT_EQ(run.status, "Local path blocked");
}

TEST(GlobalNavigation, PerceptionReplayUsesSensorPoseAndRejectsStaleFrames) {
    using namespace lidar_core::nodes::dynamic;
    TempMap temp;
    const auto file = temp.path() + ".jsonl";
    {
        PerceptionRecorder recorder(file, "synthetic");
        Map m;
        m.resolution = .5f;
        m.origin_x = m.origin_y = -10;
        m.width = m.height = 40;
        m.cost_2d.resize(1600);
        m.cost_2d[30 * 40 + 20] = 1;
        Prediction p;
        p.pose.valid = true;
        p.pose.transform = {0,-1,0,10, 1,0,0,20, 0,0,1,0, 0,0,0,1};
        p.timestamp_ns = 1000000000;
        recorder.write(m, p);
        p.timestamp_ns += 500000000;
        p.frame_id++;
        m.cost_2d.assign(1600, 0);
        recorder.write(m, p);
    }
    EXPECT_THROW(PerceptionReplay(file, "foreign"), std::runtime_error);
    PerceptionReplay replay(file, "synthetic");
    EXPECT_TRUE(replay.update(0, 2).empty());
    float risk = 0;
    auto state = replay.local(10, 25, 0, 0);
    EXPECT_FALSE(replay.clear(state, state, 1, 1, 0, .1, risk));
    EXPECT_EQ(replay.update(.3, 2), "Stale perception");
    EXPECT_TRUE(replay.update(.5, 2).empty());
    EXPECT_TRUE(replay.clear(state, state, 1, 1, 0, .1, risk));
    EXPECT_EQ(replay.update(.6, 3), "Insufficient prediction horizon");
    EXPECT_EQ(replay.update(.8, 2), "Perception recording ended");
}

TEST(GlobalNavigation, ReplayHistoryReprojectsExpiresAndNeverOverridesNewObstacles) {
    using namespace lidar_core::nodes::dynamic;
    TempMap temp;
    const auto file = temp.path() + ".jsonl";
    {
        PerceptionRecorder recorder(file, "synthetic");
        Map m;
        m.resolution = .5f;
        m.origin_x = m.origin_y = -5;
        m.width = m.height = 20;
        m.cost_2d.resize(400);
        Prediction p;
        p.pose.valid = true;
        p.timestamp_ns = 1000000000;
        // The old axes are rotated 90 degrees. A cell at (0.25, 3.25)
        // obstructs (-3.25, 0.25) in world coordinates.
        p.pose.transform = {0,-1,0,0, 1,0,0,0, 0,0,1,0, 0,0,0,1};
        m.cost_2d[10 * 20 + 16] = 1;
        recorder.write(m, p);
        p.pose.transform = {1,0,0,5, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        m.cost_2d.assign(400, 0);
        for (int i = 1; i <= 8; ++i) {
            p.frame_id = i;
            p.timestamp_ns += 100000000;
            if (i == 2) m.cost_2d[10] = 1;
            p.moving.clear();
            if (i == 3) {
                auto& actor = p.moving.emplace_back();
                actor.id = 17;
                actor.w = actor.l = .5f;
                actor.samples.assign(p.steps + 1, {-6.5f, 0, 0, 0});
            }
            recorder.write(m, p);
        }
    }
    PerceptionReplay replay(file, "synthetic");
    ASSERT_TRUE(replay.update(.1, 2).empty());
    float risk = 0;
    const auto outside = replay.local(-1.5, 0, 0, 0);
    const auto edge = replay.local(0, 0, 0, 0);
    const auto occupied = replay.local(-3.25, .25, 0, 0);
    Rejections result;
    EXPECT_FALSE(replay.clear(outside, outside, 1, 1, 0, .1, risk));
    EXPECT_TRUE(replay.clear(outside, outside, 1, 1, 0, .1, risk, &result, true));
    EXPECT_TRUE(result.used_history);
    EXPECT_FALSE(replay.clear(occupied, occupied, 1, 1, 0, .1, risk, nullptr, true));
    EXPECT_TRUE(replay.clear(edge, edge, 1, 1, 0, .1, risk, nullptr, true));
    ASSERT_TRUE(replay.update(.2, 2).empty());
    EXPECT_FALSE(replay.clear(edge, edge, 1, 1, 0, .1, risk, nullptr, true));
    ASSERT_TRUE(replay.update(.3, 2).empty());
    Rejections conflict;
    EXPECT_FALSE(replay.clear(outside, outside, 1, 1, 0, .1, risk, &conflict, true));
    EXPECT_EQ(conflict.object_id, 17);
    ASSERT_TRUE(replay.update(.7, 2).empty());
    EXPECT_FALSE(replay.clear(outside, outside, 1, 1, 0, .1, risk, nullptr, true));
}

TEST(GlobalNavigation, WorldReplayUsesWorldCoverageAndRecordedTrackMotion) {
    using namespace lidar_core::nodes::dynamic;
    TempMap temp;
    const auto file = temp.path() + ".jsonl";
    Map local;
    local.resolution = .5f;
    local.origin_x = local.origin_y = -5;
    local.width = local.height = 20;
    local.cost_2d.resize(400);
    {
        PerceptionRecorder recorder(file, "synthetic");
        for (int i = 0; i < 5; ++i) {
            Prediction p;
            p.pose.valid = true;
            p.timestamp_ns = 1000000000 + i * 100000000;
            p.frame_id = i;
            p.pose.transform = {0,-1,0,10, 1,0,0,20, 0,0,1,0, 0,0,0,1};
            if (i == 4) p.pose.transform[3] = 40;
            if (i < 2) {
                auto& box = p.moving.emplace_back();
                box.id = 13;
                box.w = box.l = .5f;
                box.samples.assign(p.steps + 1, {i == 0 ? -2.f : 2.f, 0, 0, 0});
            }
            // Persistent obstacle, plus one short-lived cell.
            local.cost_2d[15 * 20 + 15] = 1;
            local.cost_2d[4 * 20 + 4] = i == 2 ? 1.f : 0.f;
            recorder.write(local, p);
        }
    }
    Map bounds;
    bounds.resolution = .5f;
    bounds.width = bounds.height = 100;
    bounds.origin_x = bounds.origin_y = 0;
    PerceptionReplay replay(file, "synthetic");
    EXPECT_NEAR(replay.buildWorld(bounds, 0), .4, 1e-6);
    float risk = 0;
    auto check = [&](double x, double y, Rejections& result) {
        State q = replay.local(x, y, 0, 0);
        return replay.clear(q, q, .25, .25, 0, .05, risk, &result);
    };
    Rejections result;
    ASSERT_TRUE(replay.update(0, 2).empty());
    EXPECT_FALSE(check(10, 20, result));
    EXPECT_EQ(result.object_id, 13);
    EXPECT_TRUE(check(12.75, 17.25, result));
    ASSERT_TRUE(replay.update(.2, 2).empty());
    EXPECT_FALSE(check(12.75, 17.25, result));
    ASSERT_TRUE(replay.update(.39, 2).empty());
    EXPECT_EQ(replay.planningSteps(20, .1), 0);
    EXPECT_EQ(replay.update(.5, 2), "World replay ended");

    PerceptionReplay extended(file, "synthetic");
    extended.buildWorld(bounds, 1);
    ASSERT_TRUE(extended.update(.6, 2).empty());
    auto query = [&](float x, float y) {
        State q = extended.local(x, y, 0, 0);
        return extended.clear(q, q, .25, .25, 0, .05, risk);
    };
    EXPECT_TRUE(query(10, 20)); // Recording vehicle is now 30 m away.
    EXPECT_FALSE(query(7.25, 22.75)); // Persistently occupied.
    EXPECT_TRUE(query(12.75, 17.25)); // Transient cell is gone.
    EXPECT_FALSE(query(25, 20)); // Never covered.
    EXPECT_EQ(extended.frame_id(), 4u);
    EXPECT_EQ(extended.update(1.5, 2), "World replay ended");
}

TEST(GlobalNavigation, WorldReplayHandlesBoxAxisFlipsAndTimeGaps) {
    using namespace lidar_core::nodes::dynamic;
    Map map;
    map.origin_x = map.origin_y = -10;
    map.resolution = .5f;
    map.width = map.height = 40;
    map.cost_2d.resize(1600);
    WorldScene scene(map);
    Prediction p;
    auto& actor = p.moving.emplace_back();
    actor.id = 1;
    actor.w = 10;
    actor.l = 1;
    actor.samples.push_back({0, 0, 0, 0});
    scene.append(0, 0, 0, 0, 0, Map(map), p);
    actor.samples[0].yaw = 3.14159f;
    scene.append(1, .1, 0, 0, 0, Map(map), p);
    EXPECT_THROW(scene.append(2, .5, 0, 0, 0, Map(map), p), std::runtime_error);
    scene.finish(0);
    State q{0, 3, 0, 0};
    float risk = 0;
    EXPECT_TRUE(scene.clear(q, q, 1, 1, 0, .05, risk, nullptr));
}

TEST(GlobalNavigation, ReplayFollowsWaitsAndDetours) {
    using namespace lidar_core::nodes::dynamic;
    TempMap temp;
    std::vector<std::pair<int, int>> road;
    for (int x = 0; x <= 31; ++x)
        for (int y = 5; y <= 25; ++y)
            road.emplace_back(x, y);
    temp.write(road);
    GlobalNavigationMap map(temp.path(), {});
    const Pose2D start{4.5, 15.5, 0};
    const auto route = map.plan(start, {27.5, 15.5});
    ASSERT_TRUE(route.feasible);
    VehicleConfig vehicle;
    vehicle.max_steps = 180;
    RouteTrackerConfig tracker;
    tracker.local_planning = true;
    tracker.perception_file = temp.path() + ".jsonl";
    for (int scenario = 0; scenario < 4; ++scenario) {
        SCOPED_TRACE(scenario);
        tracker.initial_speed_mps = scenario == 3 ? 1.0 : 0.0;
        tracker.max_cross_track_m = scenario == 2 ? 3.0 : 1.0;
        {
            PerceptionRecorder recorder(tracker.perception_file, "synthetic");
            Map m;
            m.resolution = .5f;
            m.origin_x = m.origin_y = -2;
            m.width = m.height = 72;
            m.cost_2d.resize(72 * 72);
            for (int i = 0; i < 180; ++i) {
                Prediction p;
                p.timestamp_ns = (i + 1) * 100000000ULL;
                p.frame_id = i;
                p.pose.valid = true;
                if (scenario == 0) {
                    auto& lead = p.moving.emplace_back();
                    lead.w = 4;
                    lead.l = 2;
                    for (int k = 0; k <= p.steps; ++k)
                        lead.samples.push_back({12.f + 1.5f * (.1f * i + k * p.dt), 15.5f, 0, .1f});
                } else if (scenario == 1 && i < 65) {
                    auto& wall = p.stationary.emplace_back();
                    wall.x = 15;
                    wall.y = 15.5;
                    wall.w = 1;
                    wall.l = 12;
                    wall.rt = 0;
                } else if (scenario == 2) {
                    m.cost_2d[36 * 72 + 34] = m.cost_2d[36 * 72 + 35] = 1;
                } else if (scenario == 3 && i < 8) {
                    // A crossing forecast conflicts with every two-second
                    // rollout but leaves the first braking interval clear.
                    auto& actor = p.moving.emplace_back();
                    actor.id = 42;
                    actor.w = 14;
                    actor.l = 1;
                    for (int k = 0; k <= p.steps; ++k)
                        actor.samples.push_back({7.f, 8.f + 5.f * k * p.dt, 0, .1f});
                }
                recorder.write(m, p);
            }
        }
        const auto run = map.simulate(route, start, vehicle, tracker);
        ASSERT_TRUE(run.reached) << run.status << " at " << run.elapsed_s
                                 << " x=" << run.steps.back().pose.x;
        EXPECT_FALSE(run.collision);
        EXPECT_NEAR(run.steps.back().cross_track_m, 0, .25);
        if (scenario == 0) {
            EXPECT_GT(run.elapsed_s, 12);
            for (const auto& step : run.steps)
                EXPECT_GT(12 + 1.5 * step.time_s - step.pose.x, 4.25);
        } else if (scenario == 1) {
            ASSERT_GT(run.steps.size(), 65u);
            EXPECT_NEAR(run.steps[60].speed_mps, 0, .15);
            EXPECT_LT(run.steps[60].pose.x, 12.25);
        } else if (scenario == 2) {
            EXPECT_GT(run.max_cross_track_m, 1);
        } else {
            ASSERT_GT(run.steps.size(), 10u);
            EXPECT_EQ(run.steps.front().action, "emergency_brake");
            EXPECT_EQ(run.steps.front().conflict_object, 42);
            EXPECT_GT(run.steps.front().conflict_s, 0);
            EXPECT_EQ(run.emergency_steps, 4);
            EXPECT_GT(run.hold_steps, 0);
            EXPECT_EQ(run.recoveries, 1);
            EXPECT_DOUBLE_EQ(run.steps[1].brake, 1);
            EXPECT_DOUBLE_EQ(run.steps[4].speed_mps, 0);
            EXPECT_EQ(run.steps[8].action, "hold");
            EXPECT_EQ(run.steps[9].action, "track");
        }
    }
}

TEST(GlobalNavigation, RejectsForeignFrame) {
    TempMap map;
    map.write({{2, 2}, {3, 2}});
    GlobalRoutingConfig config;
    config.expected_frame = "another-frame";
    EXPECT_THROW(GlobalNavigationMap navigation(map.path(), config),
                 std::runtime_error);
}

}  // namespace
