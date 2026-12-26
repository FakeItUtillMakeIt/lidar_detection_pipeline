#pragma once

#include "nodes/visualization/occupancy/temporal_map_3d_renderer.h"
#include "perception.h"
#include "vehicle_asset.h"
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {

struct Camera {
    Render3DConfig lens;
    std::shared_ptr<const VehicleAsset> vehicle;
    cv::Vec3f target{0, 0, -1.25f};
    float distance = 16, azimuth = 180, elevation = 35;
    float speed = 36;
    int supersample = 1, environment_height=0;
    Layers layers=Layers::Off;
    bool ego_vehicle = false, show_inset = true, taa = false;
    bool follow = true, rotating = false;

    explicit Camera(const nlohmann::json& params);
    void rotate(float dx, float dy);
    void zoom(float steps);
    void move(float forward, float right, float up);
    void advance(double seconds);
    void key(int key);
    // Both returned vectors are in world coordinates, z up.
    Render3DConfig world(const core::TemporalOccupancyPacket& pose) const;
};

} // namespace lidar_core::nodes::view
