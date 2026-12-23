#pragma once
#include <deque>

#include "lidar_odometry.h"

namespace lidar_core::nodes {

// Recent scans are expressed in the last accepted LiDAR frame. No global
// coordinates or external poses enter the registration.
class SubmapOdometry {
public:
    explicit SubmapOdometry(LidarOdometryConfig config);
    LidarOdometryResult estimate(const std::vector<core::PointXYZI>& points);

private:
    LidarOdometryConfig config_;
    std::deque<std::vector<core::PointXYZI>> scans_;
    core::Transform4f velocity_ = core::identityTransform();
};
}  // namespace lidar_core::nodes
