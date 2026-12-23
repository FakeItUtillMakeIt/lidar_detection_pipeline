#pragma once

#include "camera.h"
#include "raster.h"
#include "nodes/visualization/gaussian/camera_surface.h"

namespace lidar_core::nodes::view {

MeshView meshView(const Render3DConfig& view);

void composite(const Render3DConfig& view, const core::TemporalOccupancyPacket& pose,
               const CameraSurfaces* surfaces, bool vehicle, cv::Mat1b from_map, cv::Mat& img, cv::Mat1f& depth,
               const Perception* perception, Layers layers);

} // namespace lidar_core::nodes::view
