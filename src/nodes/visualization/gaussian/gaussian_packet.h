#pragma once
#include "lidar_core/messages/temporal_map_types.hpp"
#include "splat.h"
#include <chrono>

namespace lidar_core::nodes::view {

struct CameraSurfaces;

using Points = std::vector<Splat>;
struct GaussianPacket : core::BasePacket {
    core::TemporalOccupancyPacket pose;
    // Scheduling time is monotonic and independent of the sensor clock.
    std::chrono::steady_clock::time_point sample_time{};
    std::chrono::steady_clock::time_point dispatch_time{},build_start{};
    bool reset_map=false;
    core::Transform4f world_from_lidar=core::identityTransform();
    std::vector<core::Detection> tracks;
    std::shared_ptr<const Points> points;
    std::shared_ptr<const Points> dense;
    std::shared_ptr<const CameraSurfaces> surfaces;
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<GaussianPacket>(*this);
    }
};

} // namespace lidar_core::nodes::view
