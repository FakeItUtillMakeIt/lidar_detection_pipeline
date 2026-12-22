#pragma once

#include "camera.h"
#include <memory>
#include "nodes/mapping/gaussian_packet.h"

namespace lidar_core::nodes::view {

std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s);

struct Scene {
    core::TemporalOccupancyPacket pose;
    std::shared_ptr<const Points> points;
    cv::Mat render(const Camera& camera, bool gpu) const;
};

} // namespace lidar_core::nodes::view
