#pragma once
#include "lidar_core/core/packet.h"

namespace lidar_core::nodes::view {

struct Splat {
    float x, y, z, radius;
    unsigned char r, g, b;
};

using Points = std::vector<Splat>;
struct GaussianPacket : core::BasePacket {
    core::TemporalOccupancyPacket pose;
    std::shared_ptr<const Points> points;
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<GaussianPacket>(*this);
    }
};

} // namespace lidar_core::nodes::view
