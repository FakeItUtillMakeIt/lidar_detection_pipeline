#pragma once

#include "lidar_core/core/node.h"
#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>

namespace lidar_core::nodes {

// Terminal online control adapter. Each line is one actuator-oriented command
// and its source-to-control latency; a hardware CAN bridge can consume the
// same ControlCommandPacket type directly.
class ControlOutputNode final : public core::Node {
public:
    explicit ControlOutputNode(const nlohmann::json& params);
    ~ControlOutputNode() override;

    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    void writeSummaryLocked();

    std::string output_path_;
    std::string summary_path_;
    bool append_ = false;
    bool flush_each_ = true;
    std::ofstream output_;
    std::mutex mutex_;
    std::atomic<bool> opened_{false};
    uint64_t commands_ = 0;
    uint64_t valid_commands_ = 0;
    uint64_t emergency_commands_ = 0;
    uint64_t tracking_commands_ = 0;
    uint64_t braking_commands_ = 0;
    uint64_t hold_commands_ = 0;
    uint64_t last_frame_ = 0;
    std::string last_status_;
    uint64_t plan_samples_ = 0;
    double plan_sum_ms_ = 0.0;
    double plan_max_ms_ = 0.0;
    uint64_t total_samples_ = 0;
    double total_sum_ms_ = 0.0;
    double total_max_ms_ = 0.0;
};

}  // namespace lidar_core::nodes
