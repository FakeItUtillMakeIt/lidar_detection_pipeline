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

struct SurfaceStats { size_t vehicle=0, wall=0; };
SurfaceStats constrainSurfaces(cv::Mat1w& depth,
                               const std::vector<core::CameraColorObservation>& cameras,
                               const std::vector<core::PointXYZI>& cloud,
                               const std::vector<core::Detection>& boxes,float height);

// Prior scan in world coordinates, excluding tracked objects and the ego body.
class DepthHistory {
    std::vector<core::PointXYZI> world_;
    uint64_t last_=0, stamp_=0;
public:
    size_t refine(cv::Mat1w& depth, const std::vector<core::CameraColorObservation>& cameras,
                  const core::PointCloudPacket& cloud, const core::EgoPosePacket& pose,
                  const std::vector<core::Detection>& tracks, float sensor_height);
};

// predictions contains one relative disparity plane per camera in manifest order.
DepthFrame alignDepth(const std::vector<core::CameraColorObservation>& cameras,
                      const std::vector<core::PointXYZI>& cloud,
                      const cv::Mat1f& predictions, float radius, float sensor_height,
                      bool occupancy_geometry=false);

} // namespace lidar_core::nodes::view
