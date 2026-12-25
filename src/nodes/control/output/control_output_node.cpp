#include "control_output_node.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/messages/control.hpp"
#include "nodes/registry/configured_node.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace lidar_core::nodes {
namespace {

void ensureParent(const std::filesystem::path& path) {
    const auto parent = path.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);
}

void recordLatency(double value, double& sum, double& maximum, uint64_t& count) {
    if (!std::isfinite(value) || value < 0.0)
        return;
    sum += value;
    maximum = std::max(maximum, value);
    ++count;
}

}  // namespace

ControlOutputNode::ControlOutputNode(const nlohmann::json& params)
    : Node("ControlOutputNode"),
      output_path_(params.value("output_path", std::string{})),
      summary_path_(params.value("summary_path", std::string{})),
      append_(params.value("append", false)),
      flush_each_(params.value("flush_each", true)) {
    if (output_path_.empty())
        throw std::invalid_argument("control_output requires output_path");
    if (summary_path_.empty())
        summary_path_ = output_path_ + ".summary.json";
}

ControlOutputNode::~ControlOutputNode() {
    stop();
}

bool ControlOutputNode::start() {
    if (opened_)
        return true;
    try {
        ensureParent(output_path_);
        ensureParent(summary_path_);
        const auto mode = std::ios::out |
                          (append_ ? std::ios::app : std::ios::trunc);
        output_.open(output_path_, mode);
        if (!output_.is_open()) {
            LOG_ERROR_FMT("[ControlOutput] Cannot open {}", output_path_);
            return false;
        }
        commands_ = valid_commands_ = emergency_commands_ = 0;
        tracking_commands_ = braking_commands_ = hold_commands_ = 0;
        plan_samples_ = total_samples_ = 0;
        plan_sum_ms_ = plan_max_ms_ = 0.0;
        total_sum_ms_ = total_max_ms_ = 0.0;
        last_frame_ = 0;
        last_status_.clear();
        opened_ = true;
        running_ = true;
        LOG_INFO_FMT("[ControlOutput] Started output={} summary={}",
                     output_path_, summary_path_);
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[ControlOutput] Start failed: {}", e.what());
        output_.close();
        return false;
    }
}

void ControlOutputNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    const auto command = std::dynamic_pointer_cast<core::ControlCommandPacket>(packet);
    if (!command)
        throw std::invalid_argument("control_output expects ControlCommandPacket");

    std::lock_guard<std::mutex> lock(mutex_);
    if (!opened_ || !running_ || !output_.is_open())
        return;

    const nlohmann::json row = {
        {"frame", command->frame_id},
        {"timestamp_ns", command->timestamp_ns},
        {"valid", command->command.is_valid},
        {"emergency", command->emergency},
        {"status", command->command.status},
        {"throttle", command->command.throttle},
        {"brake", command->command.brake},
        {"steering", command->command.steering},
        {"current_speed_mps", command->current_speed_mps},
        {"target_speed_mps", command->target_speed_mps},
        {"trajectory_points", command->trajectory_points},
        {"plan_latency_ms", command->plan_latency_ms},
        {"control_compute_ms", command->control_compute_ms},
        {"total_latency_ms", command->total_latency_ms},
    };
    output_ << row.dump() << '\n';
    if (flush_each_)
        output_.flush();
    if (!output_)
        throw std::runtime_error("failed to write control output");

    ++commands_;
    if (command->command.is_valid)
        ++valid_commands_;
    if (command->emergency)
        ++emergency_commands_;
    if (command->command.status == "Tracking")
        ++tracking_commands_;
    if (command->command.status == "Braking")
        ++braking_commands_;
    if (command->command.status == "Hold")
        ++hold_commands_;
    last_frame_ = command->frame_id;
    last_status_ = command->command.status;
    recordLatency(command->plan_latency_ms, plan_sum_ms_, plan_max_ms_, plan_samples_);
    recordLatency(command->total_latency_ms, total_sum_ms_, total_max_ms_, total_samples_);
}

void ControlOutputNode::writeSummaryLocked() {
    if (summary_path_.empty())
        return;
    nlohmann::json summary = {
        {"commands", commands_},
        {"valid_commands", valid_commands_},
        {"emergency_commands", emergency_commands_},
        {"tracking_commands", tracking_commands_},
        {"braking_commands", braking_commands_},
        {"hold_commands", hold_commands_},
        {"last_frame", last_frame_},
        {"last_status", last_status_},
        {"plan_latency", {
            {"samples", plan_samples_},
            {"mean_ms", plan_samples_ ? plan_sum_ms_ / double(plan_samples_) : 0.0},
            {"max_ms", plan_max_ms_},
        }},
        {"total_latency", {
            {"samples", total_samples_},
            {"mean_ms", total_samples_ ? total_sum_ms_ / double(total_samples_) : 0.0},
            {"max_ms", total_max_ms_},
        }},
    };
    try {
        ensureParent(summary_path_);
        std::ofstream summary_file(summary_path_, std::ios::out | std::ios::trunc);
        if (!summary_file.is_open()) {
            LOG_WARN_FMT("[ControlOutput] Cannot write summary {}", summary_path_);
            return;
        }
        summary_file << std::setw(2) << summary << '\n';
    } catch (const std::exception& e) {
        LOG_WARN_FMT("[ControlOutput] Summary failed: {}", e.what());
    }
}

void ControlOutputNode::stop() {
    if (!running_.exchange(false) && !opened_)
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (opened_) {
        output_.flush();
        output_.close();
        writeSummaryLocked();
        opened_ = false;
        LOG_INFO_FMT("[ControlOutput] commands={} valid={} emergency={} tracking={} braking={} hold={}",
                     commands_, valid_commands_, emergency_commands_,
                     tracking_commands_, braking_commands_, hold_commands_);
    }
}

view::Register<ControlOutputNode> registration("control_output");

}  // namespace lidar_core::nodes
