#pragma once
#include "lidar_core/messages/packet.h"

namespace lidar_core::core {

// All samples are in the current frame's frozen LiDAR axes. Like occupancy
// instances, w is the extent along rt, l is the perpendicular extent.
struct ForecastState {
    float x, y, yaw, margin;
};

struct Forecast {
    int id, category;
    float w, l, confidence;
    bool coasting;
    float center_z, height;             // current measurement, only for the observed-frame mask
    std::vector<ForecastState> samples; // t=0 followed by steps at dt
    float speed = 0; // measured track speed in m/s
};

struct PredictionPacket final : BasePacket {
    EgoPosePacket pose;
    float dt = .2f;
    int steps = 15;
    float ego_speed = 0;
    std::vector<Forecast> moving;
    // Detections without confirmed motion may be missing in the occupancy grid.
    std::vector<Detection> stationary;

    std::shared_ptr<BasePacket> clone() const override { return std::make_shared<PredictionPacket>(*this); }
};

} // namespace lidar_core::core
