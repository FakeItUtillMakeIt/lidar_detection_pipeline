// src/nodes/visualization/occupancy/temporal_map_3d_renderer.h
#pragma once

#include <array>
#include <string>

#include "lidar_core/messages/packet.h"

#ifdef WITH_OPENCV
#include <opencv2/core.hpp>
#endif

namespace lidar_core {
namespace nodes {

// Optional 3D colored occupancy renderer configuration (local sensor frame:
// x forward, y left, z up, origin at sensor/LiDAR).
struct Render3DConfig {
    bool enabled = false;
    std::string output_dir;
    std::string video_path;
    int width = 960;
    int height = 540;
    float fov_deg = 58.0f;
    float max_distance = 80.0f;
    std::array<float, 3> view_pos{-2.0f, 0.0f, 9.2f};
    std::array<float, 3> view_target{20.0f, 0.0f, -1.8f};
};

#ifdef WITH_OPENCV
// Existing 20-class semantic BGR palette shared by BEV and 3D rendering.
const std::array<cv::Vec3b, 20>& temporalMapSemanticColors();

// Ray-cast the temporal occupancy snapshot from the configured chase camera.
cv::Mat renderTemporalMap3D(const core::TemporalOccupancySnapshot& snapshot,
                            const core::TemporalOccupancyPacket& packet,
                            const Render3DConfig& config);
#endif

}  // namespace nodes
}  // namespace lidar_core
