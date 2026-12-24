#pragma once

#include "nodes/visualization/occupancy/temporal_map_3d_renderer.h"
#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace lidar_core::nodes::view {

struct NavigationRoutePoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float arc = 0.0f;
    float clearance = 0.0f;
};

struct NavigationVehiclePose {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float yaw = 0.0f;
    float speed = 0.0f;
    float steering = 0.0f;
    float route_s = 0.0f;
    float cross_track = 0.0f;
};

class NavigationOverlay {
public:
    static std::shared_ptr<NavigationOverlay> load(const std::string& route_csv,
                                                   const std::string& trajectory_csv,
                                                   const std::string& summary_json = "");

    float length() const { return route_.empty() ? 0.0f : route_.back().arc; }
    float vehicle_length() const { return vehicle_length_; }
    float vehicle_width() const { return vehicle_width_; }

    // Project a recorded ego position onto the global route and interpolate the
    // closed-loop vehicle at the same spatial progress.
    float progress_at(float x, float y) const;
    NavigationVehiclePose pose_at_progress(float progress) const;

    const std::vector<NavigationRoutePoint>& route() const { return route_; }

private:
    std::vector<NavigationRoutePoint> route_;
    struct Sample {
        float route_s = 0.0f;
        float x = 0.0f;
        float y = 0.0f;
        float yaw = 0.0f;
        float speed = 0.0f;
        float steering = 0.0f;
        float cross_track = 0.0f;
    };
    std::vector<Sample> trajectory_;
    float vehicle_length_ = 4.5f;
    float vehicle_width_ = 1.9f;
};

// Project the world-space navigation overlay into the current free-view image.
void paintNavigationOverlay(const NavigationOverlay& navigation,
                            const core::TemporalOccupancyPacket& pose,
                            const Render3DConfig& view, const cv::Mat1f& depth,
                            cv::Mat& image);

}  // namespace lidar_core::nodes::view
