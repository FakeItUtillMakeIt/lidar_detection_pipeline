// src/nodes/localization/lidar_odometry.h
#pragma once

#include <vector>

#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"

namespace lidar_core {
namespace nodes {

struct LidarOdometryConfig {
    float voxel_size = 0.4f;
    float max_correspondence = 1.0f;
    int max_iterations = 20;
    int min_points = 50;
    float max_translation = 2.0f;
    float max_rotation_deg = 20.0f;
    float max_range = 50.0f;
    int max_points = 8000;
    float convergence_threshold = 1e-4f;
};

struct LidarOdometryResult {
    core::Transform4f transform = core::identityTransform();
    bool success = false;
    bool degraded = false;
    float fitness = 0.0f;
    int correspondences = 0;
    int structure_matches = 0;  // confirmed returns on non-horizontal planes
};

// Point-to-point ICP between consecutive LiDAR scans.
// Result transform maps current-frame points into the previous-frame coordinate
// system (T_prev_curr): p_prev = R * p_curr + t.
class LidarOdometry {
public:
    explicit LidarOdometry(const LidarOdometryConfig& config = {});

    LidarOdometryResult estimate(const std::vector<core::PointXYZI>& current_points);
    void reset();
    const LidarOdometryConfig& config() const { return config_; }

private:
    LidarOdometryConfig config_;
    bool has_previous_ = false;
    bool has_motion_history_ = false;
    std::vector<core::PointXYZI> previous_points_;
    core::Transform4f last_transform_ = core::identityTransform();
};

}  // namespace nodes
}  // namespace lidar_core
