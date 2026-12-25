#pragma once

#include "packet.h"
#include "planning_types.hpp"

namespace lidar_core::core {

// Terminal command for an online actuator bridge. An emergency or invalid
// command always requires zero throttle and full brake.
class ControlCommandPacket final : public BasePacket {
public:
    ControlCommand command;
    bool emergency = false;
    float current_speed_mps = 0.0f;
    float target_speed_mps = 0.0f;
    int trajectory_points = 0;
    double plan_latency_ms = -1.0;
    double control_compute_ms = -1.0;
    double total_latency_ms = -1.0;

    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<ControlCommandPacket>(*this);
    }
};

}  // namespace lidar_core::core
