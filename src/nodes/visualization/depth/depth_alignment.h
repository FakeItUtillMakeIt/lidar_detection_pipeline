#pragma once
#include "nodes/visualization/gaussian/gaussian_packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {

struct DepthFrame {
    cv::Mat1w surface_cm; // vertically stacked quarter-size camera Z, zero means no fit
    Points supplement;
    int fitted=0;
    int scale_only=0;
};

// predictions contains one relative disparity plane per camera in manifest order.
DepthFrame alignDepth(const std::vector<core::CameraColorObservation>& cameras,
                      const std::vector<core::PointXYZI>& cloud,
                      const cv::Mat1f& predictions, float radius, float sensor_height,
                      bool occupancy_geometry=false);

} // namespace lidar_core::nodes::view
