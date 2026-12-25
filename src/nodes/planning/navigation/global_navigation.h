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

GlobalRoute loadRouteCsv(const std::string& path, const std::string& frame);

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
    bool local_planning = false;
    std::string perception_file;
    bool world_replay = false;
    double world_tail_s = 0;
    double initial_speed_mps = 0;
    double lookahead_min_m = 2.0;
    double lookahead_speed_gain_s = 0.6;
    double lookahead_max_m = 6.0;
    double speed_gain = 1.0;
    double max_cross_track_m = 1.5;
    double stopped_speed_mps = 0.15;
};

// Stateless route queries. Pass the previous match to limit forward search
// at crossings. The first match searches the entire route.
class GlobalRouteTracker {
public:
    struct Projection {
        double x = 0.0;
        double y = 0.0;
        double tx = 1.0;
        double ty = 0.0;
        double s = 0.0;
        double cross_track = 0.0;
        size_t segment = 0;
    };

    // previous_s limits ambiguous forward matching after the first frame.
    // lookahead_m widens that forward search for callers that track actors
    // beyond the default navigation target window.
    static Projection project(const GlobalRoute& route, const Pose2D& pose,
                              double previous_s = -1.0, double lookahead_m = 40.0);
    static Position2D pointAt(const GlobalRoute& route, double s);
    static Position2D localTarget(const GlobalRoute& route, const Pose2D& pose, double progress,
                                  double speed, const RouteTrackerConfig& tracker, double offset = 0.0);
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
    double heading_error_rad = 0.0;
    Position2D target_local;
    size_t route_segment = 0;
    int64_t perception_frame = -1;
    std::string action;
    bool history_used = false;
    int conflict_object = -1;
    double conflict_s = -1;
};

struct LocalPlanPoint {
    int step;
    double time_ahead_s;
    Pose2D pose;
    double speed_mps;
};

struct ClosedLoopResult {
    std::vector<LocalPlanPoint> local_plans;
    double max_plan_ms = 0.0;
    double total_plan_ms = 0.0;
    bool reached = false;
    bool collision = false;
    std::string status;
    std::string diagnostics;
    double recording_duration_s = 0;
    int emergency_steps = 0;
    int hold_steps = 0;
    int history_steps = 0;
    int recoveries = 0;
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
