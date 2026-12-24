#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lidar_core::nodes::navigation {

struct Position2D {
    double x = 0.0;
    double y = 0.0;
};

struct Pose2D {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

struct GlobalRoutingConfig {
    std::string expected_frame;
    double vehicle_width_m = 1.9;
    double safety_margin_m = 0.25;
    double snap_radius_m = 2.0;
    double clearance_preference_m = 3.0;
    size_t max_grid_cells = 8u * 1024u * 1024u;
};

struct RoutePoint {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double heading = 0.0;
    double clearance_m = 0.0;
    double arc_length_m = 0.0;
};

struct GlobalRoute {
    std::string frame;
    std::string status;
    bool feasible = false;
    double resolution_m = 0.0;
    double length_m = 0.0;
    double start_snap_m = 0.0;
    double goal_snap_m = 0.0;
    double plan_ms = 0.0;
    size_t explored_nodes = 0;
    std::vector<RoutePoint> points;
};

struct VehicleConfig {
    double length_m = 4.5;
    double width_m = 1.9;
    double wheelbase_m = 2.7;
    double max_speed_mps = 4.0;
    double max_accel_mps2 = 1.5;
    double max_decel_mps2 = 2.5;
    double max_lateral_accel_mps2 = 1.5;
    double max_steer_angle_rad = 0.55;
    double steering_rate_radps = 1.2;
    double dt_s = 0.1;
    double goal_tolerance_m = 0.5;
    int max_steps = 3000;
};

struct RouteTrackerConfig {
    double lookahead_min_m = 2.0;
    double lookahead_speed_gain_s = 0.6;
    double lookahead_max_m = 6.0;
    double speed_gain = 1.0;
    double max_cross_track_m = 1.5;
    double stopped_speed_mps = 0.15;
};

struct ClosedLoopStep {
    int step = 0;
    double time_s = 0.0;
    Pose2D pose;
    double speed_mps = 0.0;
    double steering_angle_rad = 0.0;
    double throttle = 0.0;
    double brake = 0.0;
    double route_distance_m = 0.0;
    double cross_track_m = 0.0;
    double remaining_m = 0.0;
    size_t route_segment = 0;
};

struct ClosedLoopResult {
    bool reached = false;
    bool collision = false;
    std::string status;
    double elapsed_s = 0.0;
    double goal_error_m = 0.0;
    double route_error_m = 0.0;
    double max_cross_track_m = 0.0;
    std::vector<ClosedLoopStep> steps;
};

// Read-only global map query, 2D route planning and kinematic replay in one
// fixed world frame. Only persisted static road voxels are considered known.
class GlobalNavigationMap {
public:
    explicit GlobalNavigationMap(const std::string& database_path,
                                 const GlobalRoutingConfig& routing);
    ~GlobalNavigationMap();

    GlobalNavigationMap(const GlobalNavigationMap&) = delete;
    GlobalNavigationMap& operator=(const GlobalNavigationMap&) = delete;

    const std::string& frame() const;
    double resolution() const;
    size_t road_cells() const;

    GlobalRoute plan(const Pose2D& start, const Position2D& goal) const;
    ClosedLoopResult simulate(const GlobalRoute& route, const Pose2D& start,
                              const VehicleConfig& vehicle,
                              const RouteTrackerConfig& tracker) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace lidar_core::nodes::navigation
