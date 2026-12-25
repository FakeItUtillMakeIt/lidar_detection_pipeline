#include "nodes/planning/navigation/global_navigation.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

using lidar_core::nodes::navigation::GlobalNavigationMap;
using lidar_core::nodes::navigation::GlobalRoute;
using lidar_core::nodes::navigation::GlobalRoutingConfig;
using lidar_core::nodes::navigation::Pose2D;
using lidar_core::nodes::navigation::RouteTrackerConfig;
using lidar_core::nodes::navigation::VehicleConfig;

struct Options {
    std::string database;
    std::string route_csv;
    std::string output = "output/navigation/offline";
    std::string frame;
    Pose2D start;
    bool has_goal = false;
    double goal_x = 0.0;
    double goal_y = 0.0;
    GlobalRoutingConfig routing;
    VehicleConfig vehicle;
    RouteTrackerConfig tracker;
};

void usage(std::ostream& out) {
    out <<
        "Usage: navigation_sim --database <map.sqlite3> (--goal <x,y> | --route <route.csv>) [--local-planning]\n"
        "       [--start <x,y,yaw>] [--output <directory>] [--map-frame <name>]\n"
        "       [--vehicle-width <m>] [--vehicle-length <m>] [--wheelbase <m>]\n"
        "       [--safety-margin <m>] [--snap-radius <m>]\n"
        "       [--max-speed <m/s>] [--max-accel <m/s2>] [--max-decel <m/s2>]\n"
        "       [--max-lateral-accel <m/s2>] [--max-steer <rad>]\n"
        "       [--steering-rate <rad/s>] [--dt <s>] [--goal-tolerance <m>]\n"
        "       [--perception <frames.jsonl> | --world-replay <frames.jsonl>]\n"
        "       [--world-tail-s <s>] [--initial-speed <m/s>]\n"
        "       [--max-steps <count>] [--lookahead-min <m>]\n"
        "       [--lookahead-gain <s>] [--lookahead-max <m>]\n"
        "       [--speed-gain <1/s>] [--max-cross-track <m>]\n"
        "       [--max-grid-cells <count>]\n"
        "\n"
        "Goal and start coordinates use the global map frame. The route uses\n"
        "persisted static class-9 road cells and rejects unknown/non-road cells.\n";
}

double number(const char* text, const char* option) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text, &end);
    if (errno || end == text || *end != '\0' || !std::isfinite(value))
        throw std::invalid_argument(std::string("invalid value for ") + option);
    return value;
}

long long integer(const char* text, const char* option) {
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(text, &end, 10);
    if (errno || end == text || *end != '\0')
        throw std::invalid_argument(std::string("invalid value for ") + option);
    return value;
}

std::vector<double> tuple(const std::string& value, size_t expected,
                          const char* option) {
    std::vector<double> out;
    size_t begin = 0;
    while (begin <= value.size()) {
        const size_t comma = value.find(',', begin);
        const auto part = value.substr(
            begin, comma == std::string::npos ? std::string::npos : comma - begin);
        out.push_back(number(part.c_str(), option));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    if (out.size() != expected)
        throw std::invalid_argument(std::string(option) + " expects " +
                                    std::to_string(expected) + " comma-separated values");
    return out;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() {
            if (i + 1 >= argc)
                throw std::invalid_argument("missing value after " + arg);
            return argv[++i];
        };
        if (arg == "--database") options.database = value();
        else if (arg == "--perception" || arg == "--world-replay") {
            if (!options.tracker.perception_file.empty())
                throw std::invalid_argument("select only one perception mode");
            options.tracker.world_replay = arg == "--world-replay";
            options.tracker.perception_file = value();
            if (options.tracker.perception_file.empty()) throw std::invalid_argument("empty replay path");
            options.tracker.local_planning = true;
        } else if (arg == "--world-tail-s") {
            options.tracker.world_tail_s = number(value(), "--world-tail-s");
        } else if (arg == "--initial-speed")
            options.tracker.initial_speed_mps = number(value(), "--initial-speed");
        else if (arg == "--route") options.route_csv = value();
        else if (arg == "--local-planning") options.tracker.local_planning = true;
        else if (arg == "--output") options.output = value();
        else if (arg == "--map-frame") options.frame = value();
        else if (arg == "--start") {
            const auto v = tuple(value(), 3, "--start");
            options.start = {v[0], v[1], v[2]};
        } else if (arg == "--goal") {
            const auto v = tuple(value(), 2, "--goal");
            options.has_goal = true;
            options.goal_x = v[0];
            options.goal_y = v[1];
        } else if (arg == "--vehicle-width") {
            options.vehicle.width_m = number(value(), "--vehicle-width");
            options.routing.vehicle_width_m = options.vehicle.width_m;
        } else if (arg == "--vehicle-length") {
            options.vehicle.length_m = number(value(), "--vehicle-length");
        } else if (arg == "--wheelbase") {
            options.vehicle.wheelbase_m = number(value(), "--wheelbase");
        } else if (arg == "--safety-margin") {
            options.routing.safety_margin_m = number(value(), "--safety-margin");
        } else if (arg == "--snap-radius") {
            options.routing.snap_radius_m = number(value(), "--snap-radius");
        } else if (arg == "--max-speed") {
            options.vehicle.max_speed_mps = number(value(), "--max-speed");
        } else if (arg == "--max-accel") {
            options.vehicle.max_accel_mps2 = number(value(), "--max-accel");
        } else if (arg == "--max-decel") {
            options.vehicle.max_decel_mps2 = number(value(), "--max-decel");
        } else if (arg == "--max-lateral-accel") {
            options.vehicle.max_lateral_accel_mps2 =
                number(value(), "--max-lateral-accel");
        } else if (arg == "--max-steer") {
            options.vehicle.max_steer_angle_rad = number(value(), "--max-steer");
        } else if (arg == "--steering-rate") {
            options.vehicle.steering_rate_radps =
                number(value(), "--steering-rate");
        } else if (arg == "--dt") {
            options.vehicle.dt_s = number(value(), "--dt");
        } else if (arg == "--goal-tolerance") {
            options.vehicle.goal_tolerance_m =
                number(value(), "--goal-tolerance");
        } else if (arg == "--max-steps") {
            const auto v = integer(value(), "--max-steps");
            if (v <= 0 || v > std::numeric_limits<int>::max())
                throw std::invalid_argument("--max-steps out of range");
            options.vehicle.max_steps = int(v);
        } else if (arg == "--lookahead-min") {
            options.tracker.lookahead_min_m = number(value(), "--lookahead-min");
        } else if (arg == "--lookahead-gain") {
            options.tracker.lookahead_speed_gain_s =
                number(value(), "--lookahead-gain");
        } else if (arg == "--lookahead-max") {
            options.tracker.lookahead_max_m = number(value(), "--lookahead-max");
        } else if (arg == "--speed-gain") {
            options.tracker.speed_gain = number(value(), "--speed-gain");
        } else if (arg == "--max-cross-track") {
            options.tracker.max_cross_track_m =
                number(value(), "--max-cross-track");
        } else if (arg == "--max-grid-cells") {
            const auto v = integer(value(), "--max-grid-cells");
            if (v <= 0) throw std::invalid_argument("--max-grid-cells must be positive");
            options.routing.max_grid_cells = size_t(v);
        } else if (arg == "--help" || arg == "-h") {
            usage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    if (options.database.empty())
        throw std::invalid_argument("--database is required");
    if (options.has_goal == !options.route_csv.empty())
        throw std::invalid_argument("provide exactly one of --goal or --route");
    if (!options.route_csv.empty() && options.frame.empty())
        throw std::invalid_argument("--route requires --map-frame");
    if (options.tracker.world_tail_s < 0 || (options.tracker.world_tail_s && !options.tracker.world_replay))
        throw std::invalid_argument("--world-tail-s requires --world-replay and a nonnegative duration");
    options.routing.expected_frame = options.frame;
    return options;
}

nlohmann::json summaryJson(const Options& options, const GlobalRoute& route,
                           const lidar_core::nodes::navigation::ClosedLoopResult* loop) {
    nlohmann::json out;
    out["database"] = options.database;
    out["frame"] = route.frame;
    out["start"] = {{"x", options.start.x}, {"y", options.start.y},
                    {"yaw", options.start.yaw}};
    out["goal"] = {{"x", options.goal_x}, {"y", options.goal_y}};
    out["route"] = {
        {"feasible", route.feasible}, {"status", route.status},
        {"resolution_m", route.resolution_m}, {"length_m", route.length_m},
        {"points", route.points.size()}, {"plan_ms", route.plan_ms},
        {"explored_nodes", route.explored_nodes},
        {"start_snap_m", route.start_snap_m},
        {"goal_snap_m", route.goal_snap_m}};
    out["vehicle"] = {
        {"length_m", options.vehicle.length_m},
        {"width_m", options.vehicle.width_m},
        {"wheelbase_m", options.vehicle.wheelbase_m},
        {"max_speed_mps", options.vehicle.max_speed_mps},
        {"max_accel_mps2", options.vehicle.max_accel_mps2},
        {"max_decel_mps2", options.vehicle.max_decel_mps2},
        {"max_lateral_accel_mps2", options.vehicle.max_lateral_accel_mps2},
        {"max_steer_angle_rad", options.vehicle.max_steer_angle_rad},
        {"steering_rate_radps", options.vehicle.steering_rate_radps},
        {"dt_s", options.vehicle.dt_s}};
    if (!options.route_csv.empty()) out["route_csv"] = options.route_csv;
    if (!options.tracker.perception_file.empty()) out["perception"] = options.tracker.perception_file;
    if (options.tracker.world_replay) {
        out["world_replay"] = true;
        out["world_tail_s"] = options.tracker.world_tail_s;
        if (loop) {
            out["recording_duration_s"] = loop->recording_duration_s;
            out["simulated_tail_s"] = std::max(0., loop->elapsed_s - loop->recording_duration_s);
        }
    }
    out["initial_speed_mps"] = options.tracker.initial_speed_mps;
    out["local_planning"] = options.tracker.local_planning;
    if (loop) {
        if (options.tracker.local_planning) {
            out["local_plan_max_ms"] = loop->max_plan_ms;
            out["local_plan_total_ms"] = loop->total_plan_ms;
        }
        if (!options.tracker.perception_file.empty()) {
            out["replay"] = {{"emergency_steps", loop->emergency_steps},
                             {"hold_steps", loop->hold_steps},
                             {"history_steps", loop->history_steps},
                             {"recoveries", loop->recoveries}};
        }
        if (!loop->diagnostics.empty()) out["rejections"] = loop->diagnostics;
        out["closed_loop"] = {
            {"reached", loop->reached}, {"collision", loop->collision},
            {"status", loop->status}, {"elapsed_s", loop->elapsed_s},
            {"steps", loop->steps.size()},
            {"goal_error_m", loop->goal_error_m},
            {"route_error_m", loop->route_error_m},
            {"max_cross_track_m", loop->max_cross_track_m}};
    }
    return out;
}

void writeRouteCsv(const std::filesystem::path& path, const GlobalRoute& route) {
    std::ofstream out(path);
    out << "index,x,y,z,clearance_m,heading_rad,arc_length_m\n";
    out << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < route.points.size(); ++i) {
        const auto& p = route.points[i];
        out << i << ',' << p.x << ',' << p.y << ',' << p.z << ','
            << p.clearance_m << ',' << p.heading << ',' << p.arc_length_m << '\n';
    }
}

void writeTrajectoryCsv(const std::filesystem::path& path,
                        const lidar_core::nodes::navigation::ClosedLoopResult& loop) {
    std::ofstream out(path);
    out << "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
           "route_s,cross_track_m,remaining_m,route_segment,heading_error_rad,target_forward_m,target_left_m,perception_frame,"
           "action,history_used,conflict_object,conflict_s\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& s : loop.steps) {
        out << s.step << ',' << s.time_s << ',' << s.pose.x << ',' << s.pose.y
            << ',' << s.pose.yaw << ',' << s.speed_mps << ','
            << s.steering_angle_rad << ',' << s.throttle << ',' << s.brake << ','
            << s.route_distance_m << ',' << s.cross_track_m << ','
            << s.remaining_m << ',' << s.route_segment << ',' << s.heading_error_rad << ','
            << s.target_local.x << ',' << s.target_local.y << ',' << s.perception_frame << ','
            << s.action << ',' << s.history_used << ',' << s.conflict_object << ',' << s.conflict_s << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n\n";
        usage(std::cerr);
        return 1;
    }

    try {
        GlobalNavigationMap map(options.database, options.routing);
        GlobalRoute route;
        if (options.route_csv.empty()) {
            route = map.plan(options.start, {options.goal_x, options.goal_y});
        } else {
            route = lidar_core::nodes::navigation::loadRouteCsv(options.route_csv, options.frame);
            route.resolution_m = map.resolution();
            options.goal_x = route.points.back().x;
            options.goal_y = route.points.back().y;
        }
        std::filesystem::create_directories(options.output);
        const auto destination = std::filesystem::path(options.output) / "route.csv";
        if (options.route_csv.empty() || !std::filesystem::exists(destination) ||
            !std::filesystem::equivalent(destination, options.route_csv))
            writeRouteCsv(destination, route);
        if (!route.feasible) {
            std::ofstream json(std::filesystem::path(options.output) / "summary.json");
            json << std::setw(2) << summaryJson(options, route, nullptr) << '\n';
            std::cerr << "Global route failed: " << route.status << '\n';
            return 2;
        }

        const auto loop = map.simulate(
            route, options.start, options.vehicle, options.tracker);
        if (options.tracker.local_planning) {
            std::ofstream plans(std::filesystem::path(options.output) / "local_plans.csv");
            plans << "step,time_ahead_s,x,y,yaw_rad,speed_mps\n" << std::fixed << std::setprecision(6);
            for (const auto& p : loop.local_plans)
                plans << p.step << ',' << p.time_ahead_s << ',' << p.pose.x << ',' << p.pose.y
                      << ',' << p.pose.yaw << ',' << p.speed_mps << '\n';
        }
        writeTrajectoryCsv(
            std::filesystem::path(options.output) / "trajectory.csv", loop);
        std::ofstream json(std::filesystem::path(options.output) / "summary.json");
        json << std::setw(2) << summaryJson(options, route, &loop) << '\n';
        std::cout << "frame=" << route.frame
                  << " route_points=" << route.points.size()
                  << " route_m=" << std::fixed << std::setprecision(2) << route.length_m
                  << " plan_ms=" << route.plan_ms << '\n'
                  << "closed_loop=" << (loop.reached ? "reached" : loop.status)
                  << " collision=" << (loop.collision ? 1 : 0)
                  << " elapsed_s=" << loop.elapsed_s
                  << " goal_error_m=" << loop.goal_error_m
                  << " max_cross_track_m=" << loop.max_cross_track_m << '\n';
        return loop.reached ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << "navigation_sim: " << e.what() << '\n';
        return 1;
    }
}
