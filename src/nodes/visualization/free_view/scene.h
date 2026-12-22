#pragma once

#include "camera.h"
#include <memory>
#include "nodes/visualization/gaussian/gaussian_packet.h"

namespace lidar_core::nodes::view {

std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s);

struct Scene {
    core::TemporalOccupancyPacket pose;
    std::shared_ptr<const Points> points;
    std::shared_ptr<const Perception> perception;
    std::shared_ptr<const CameraSurfaces> surfaces;
    std::chrono::steady_clock::time_point sample_time{};
    bool reset_map=false;
    cv::Mat render(const Camera& camera, bool gpu) const;
};

} // namespace lidar_core::nodes::view
