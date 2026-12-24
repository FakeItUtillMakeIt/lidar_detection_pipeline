#include <gtest/gtest.h>

#include <sqlite3.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "nodes/planning/navigation/global_navigation.h"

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

TEST(GlobalNavigation, RejectsForeignFrame) {
    TempMap map;
    map.write({{2, 2}, {3, 2}});
    GlobalRoutingConfig config;
    config.expected_frame = "another-frame";
    EXPECT_THROW(GlobalNavigationMap navigation(map.path(), config),
                 std::runtime_error);
}

}  // namespace
