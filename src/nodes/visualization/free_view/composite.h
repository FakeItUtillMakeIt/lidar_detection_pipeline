#pragma once

#include "camera.h"
#include "temporal_resolve.h"
#include "raster.h"
#include "nodes/visualization/gaussian/camera_surface.h"

namespace lidar_core::nodes::view {

class NavigationOverlay;

float textureScore(const core::TextureKeyframe& frame, const cv::Vec3f& eye);

MeshView meshView(const Render3DConfig& view);

void composite(const Render3DConfig& view, const core::TemporalOccupancyPacket& pose,
               const CameraSurfaces* surfaces, bool vehicle, cv::Mat1b from_map, cv::Mat& img, cv::Mat1f& depth,
               const Perception* perception, Layers layers,
               const std::vector<core::TextureViews>& tiles = {},
               const NavigationOverlay* navigation = nullptr, float time = -1, TemporalResolve* history=nullptr,
               const VehicleAsset* asset=nullptr, VehicleMotion wheels={},
               const Render3DConfig* output=nullptr);

} // namespace lidar_core::nodes::view
