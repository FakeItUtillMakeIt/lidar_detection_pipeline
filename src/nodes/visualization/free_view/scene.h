#pragma once

#include "camera.h"
#include "navigation_overlay.h"
#include <memory>
#include "nodes/visualization/gaussian/gaussian_packet.h"

namespace lidar_core::nodes::view {

std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s);

struct TemporalResolve;
struct Scene {
    core::TemporalOccupancyPacket pose;
    std::shared_ptr<const Points> points;
    std::shared_ptr<const Points> dense;
    std::shared_ptr<const Points> reference;
    std::shared_ptr<const Perception> perception;
    std::shared_ptr<const CameraSurfaces> surfaces;
    std::chrono::steady_clock::time_point sample_time{};
    // These belong to the selected geometry, even when sample_time is interpolated.
    std::chrono::steady_clock::time_point dispatch_time{},build_start{},queued{};
    std::vector<core::TextureViews> texture_tiles;
    cv::Mat inset;
    bool reset_map=false;
    std::shared_ptr<const NavigationOverlay> navigation;
    float simulation_time = -1;
    // Only immutable snapshots in the render queue can reuse device geometry.
    std::uint64_t upload_id=0;
    cv::Mat render(const Camera& camera, bool gpu, TemporalResolve* history=nullptr) const;
};

} // namespace lidar_core::nodes::view
