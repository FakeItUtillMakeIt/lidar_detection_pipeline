#include "pid_controller.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/messages/control.hpp"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/registry/register_node.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lidar_core::nodes {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

float msSince(std::chrono::steady_clock::time_point end,
              std::chrono::steady_clock::time_point begin) {
    return float(std::chrono::duration<double, std::milli>(end - begin).count());
}

}  // namespace

PIDController::PIDController() : IControlNode("PIDController") {}

PIDController::~PIDController() {
    stop();
}

void PIDController::setControllerType(ControllerType type) {
    std::lock_guard<std::mutex> lock(mutex_);
    controller_type_ = type;
}

ControllerType PIDController::getControllerType() const {
    return controller_type_;
}

void PIDController::setPIDParams(const PIDParams& params) {
    std::lock_guard<std::mutex> lock(mutex_);
    pid_params_ = params;
}

const PIDParams& PIDController::getPIDParams() const {
    return pid_params_;
}

void PIDController::updateEgoState(const core::EgoState& state) {
    std::lock_guard<std::mutex> lock(mutex_);
    ego_state_ = state;
    legacy_ego_valid_ = true;
}

const core::ControlCommand& PIDController::getLatestCommand() const {
    return latest_command_;
}

void PIDController::clearControllerStateLocked() {
    speed_pid_state_ = PIDState();
    heading_pid_state_ = PIDState();
    lateral_pid_state_ = PIDState();
    current_point_index_ = 0;
    trajectory_received_ = false;
}

void PIDController::resetStateLocked() {
    clearControllerStateLocked();
    latest_command_ = core::ControlCommand();
    legacy_ego_valid_ = false;
    ego_state_ = core::EgoState();
    poses_.clear();
    pending_plan_.reset();
    have_last_pose_ = false;
    have_last_plan_ = false;
    last_plan_frame_ = 0;
    last_plan_timestamp_ = 0;
    watchdog_armed_ = false;
    watchdog_stop_sent_ = false;
    last_activity_ = {};
    last_watchdog_stop_ = {};
    last_output_frame_ = 0;
    last_output_timestamp_ = 0;
    last_output_dispatch_ = {};
}

void PIDController::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    resetStateLocked();
}

bool PIDController::start() {
    if (running_)
        return true;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        resetStateLocked();
        running_ = true;
    }
    if (pid_params_.watchdog_timeout_ms > 0.0f)
        watchdog_ = std::thread(&PIDController::watchdogLoop, this);

    LOG_INFO_FMT("[PIDController] Started, kp_speed={}, kp_heading={}, require_pose={}, "
                 "latency_limit_ms={:.1f}, watchdog_ms={:.1f}",
                 pid_params_.kp_speed, pid_params_.kp_heading, pid_params_.require_pose,
                 pid_params_.max_plan_latency_ms, pid_params_.watchdog_timeout_ms);
    return true;
}

void PIDController::stop() {
    if (!running_.exchange(false))
        return;

    changed_.notify_all();
    if (watchdog_.joinable())
        watchdog_.join();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        resetStateLocked();
    }
    LOG_INFO_FMT("[PIDController] Stopped");
}

void PIDController::markActivityLocked(Clock::time_point now) {
    watchdog_armed_ = pid_params_.watchdog_timeout_ms > 0.0f;
    watchdog_stop_sent_ = false;
    last_activity_ = now;
}

void PIDController::publishEmergencyLocked(const std::string& reason, uint64_t frame_id,
                                           uint64_t timestamp_ns,
                                           Clock::time_point dispatch_time,
                                           double plan_latency_ms,
                                           float current_speed_mps) {
    const auto now = Clock::now();
    auto out = std::make_shared<core::ControlCommandPacket>();
    out->frame_id = frame_id;
    out->timestamp_ns = timestamp_ns;
    out->dispatch_time = dispatch_time;
    out->command.timestamp_ns = timestamp_ns;
    out->command.throttle = 0.0f;
    out->command.brake = 1.0f;
    out->command.steering = 0.0f;
    out->command.is_valid = false;
    out->command.status = "EmergencyStop: " + reason;
    out->emergency = true;
    out->current_speed_mps = current_speed_mps;
    out->target_speed_mps = 0.0f;
    out->plan_latency_ms = plan_latency_ms;
    out->total_latency_ms =
        dispatch_time != Clock::time_point{} ? msSince(now, dispatch_time) : -1.0;
    latest_command_ = out->command;
    last_output_frame_ = frame_id;
    last_output_timestamp_ = timestamp_ns;
    last_output_dispatch_ = dispatch_time;
    LOG_WARN_FMT("[ControlSafety] frame={} emergency=1 reason='{}' speed={:.2f} "
                 "plan_ms={:.2f} total_ms={:.2f}",
                 frame_id, reason, current_speed_mps, plan_latency_ms,
                 out->total_latency_ms);
    broadcast(out);
}

void PIDController::handlePoseLocked(const core::EgoPosePacket& pose) {
    if (!pid_params_.require_pose)
        return;

    const auto now = Clock::now();
    const bool finite = core::isFiniteTransform(pose.transform);
    if (!pose.valid || pose.degraded || pose.reset_map || !finite ||
        !pose.timestamp_ns) {
        clearControllerStateLocked();
        poses_.clear();
        pending_plan_.reset();
        have_last_pose_ = false;
        if (pose.reset_map) {
            have_last_plan_ = false;
            last_plan_frame_ = 0;
            last_plan_timestamp_ = 0;
        }
        ego_state_.speed = 0.0f;
        const char* reason = !pose.valid         ? "Invalid pose"
                             : pose.degraded     ? "Localization degraded"
                             : pose.reset_map    ? "Map reset"
                             : !finite           ? "Non-finite pose"
                                                 : "Missing pose timestamp";
        publishEmergencyLocked(reason, pose.frame_id, pose.timestamp_ns,
                               pose.dispatch_time, -1.0, 0.0f);
        markActivityLocked(now);
        return;
    }

    if (have_last_pose_ && pose.frame_id <= last_pose_.frame_id) {
        clearControllerStateLocked();
        pending_plan_.reset();
        publishEmergencyLocked("Non-monotonic pose frame", pose.frame_id,
                               pose.timestamp_ns, pose.dispatch_time, -1.0,
                               ego_state_.speed);
        markActivityLocked(now);
        return;
    }

    float speed = 0.0f;
    float dt = pid_params_.dt;
    if (have_last_pose_ && pose.frame_id == last_pose_.frame_id + 1 &&
        pose.timestamp_ns > last_pose_.timestamp_ns) {
        const double seconds = (pose.timestamp_ns - last_pose_.timestamp_ns) * 1.0e-9;
        if (seconds > 1.0e-4 && seconds <= 1.5) {
            dt = float(seconds);
            const double dx = double(pose.transform[3]) - last_pose_.transform[3];
            const double dy = double(pose.transform[7]) - last_pose_.transform[7];
            const float previous_yaw = core::yawFromTransform(last_pose_.transform);
            const float current_yaw = core::yawFromTransform(pose.transform);
            const float middle_yaw =
                previous_yaw + 0.5f * std::remainder(current_yaw - previous_yaw, kTwoPi);
            const double forward =
                (std::cos(middle_yaw) * dx + std::sin(middle_yaw) * dy) / seconds;
            if (!std::isfinite(forward) ||
                forward > double(pid_params_.max_speed_mps) + 0.5) {
                clearControllerStateLocked();
                poses_.clear();
                have_last_pose_ = false;
                publishEmergencyLocked("Implausible pose velocity", pose.frame_id,
                                       pose.timestamp_ns, pose.dispatch_time, -1.0,
                                       0.0f);
                markActivityLocked(now);
                return;
            }
            speed = float(std::clamp(std::max(0.0, forward), 0.0,
                                     double(pid_params_.max_speed_mps)));
        }
    }

    ego_state_.x = 0.0f;
    ego_state_.y = 0.0f;
    ego_state_.z = 0.0f;
    ego_state_.heading = 0.0f;
    ego_state_.speed = speed;
    ego_state_.dt = dt;
    ego_state_.timestamp_ns = pose.timestamp_ns;
    legacy_ego_valid_ = false;
    last_pose_ = pose;
    have_last_pose_ = true;

    poses_[pose.frame_id] = PoseSample{pose, speed, dt};
    while (poses_.size() > 16)
        poses_.erase(poses_.begin());
    if (!watchdog_armed_ && pid_params_.watchdog_timeout_ms > 0.0f) {
        watchdog_armed_ = true;
        last_activity_ = now;
    }
    if (pending_plan_) {
        if (pending_plan_->frame_id == pose.frame_id &&
            pending_plan_->timestamp_ns == pose.timestamp_ns) {
            auto pending = std::move(pending_plan_);
            pending_plan_.reset();
            handlePlanLocked(*pending);
        } else if (pose.frame_id > pending_plan_->frame_id) {
            const auto frame = pending_plan_->frame_id;
            const auto timestamp = pending_plan_->timestamp_ns;
            const auto dispatch = pending_plan_->dispatch_time;
            pending_plan_.reset();
            publishEmergencyLocked("Missing matching pose", frame, timestamp,
                                   dispatch, -1.0, speed);
            markActivityLocked(now);
        }
    }
}

void PIDController::handlePlanLocked(const core::PlanningPacket& plan) {
    const auto start = Clock::now();
    double plan_latency_ms = -1.0;
    if (plan.dispatch_time != Clock::time_point{}) {
        plan_latency_ms = msSince(start, plan.dispatch_time);
        if (!std::isfinite(plan_latency_ms) || plan_latency_ms < 0.0) {
            publishEmergencyLocked("Invalid source timing", plan.frame_id,
                                   plan.timestamp_ns, plan.dispatch_time, -1.0,
                                   ego_state_.speed);
            markActivityLocked(start);
            return;
        }
    }

    const core::EgoPosePacket* pose = nullptr;
    if (pid_params_.require_pose) {
        const auto it = poses_.find(plan.frame_id);
        if (it == poses_.end() || it->second.pose.timestamp_ns != plan.timestamp_ns) {
            if (pending_plan_) {
                const auto frame = pending_plan_->frame_id;
                const auto timestamp = pending_plan_->timestamp_ns;
                const auto dispatch = pending_plan_->dispatch_time;
                pending_plan_.reset();
                publishEmergencyLocked("Missing matching pose", frame, timestamp,
                                       dispatch, -1.0, 0.0f);
            }
            pending_plan_ = std::make_shared<core::PlanningPacket>(plan);
            if (pid_params_.watchdog_timeout_ms > 0.0f) {
                watchdog_armed_ = true;
                watchdog_stop_sent_ = false;
                last_activity_ = start;
            }
            return;
        }
        pose = &it->second.pose;
        if (!pose->valid || pose->degraded || pose->reset_map ||
            !core::isFiniteTransform(pose->transform)) {
            publishEmergencyLocked("Pose unavailable for plan", plan.frame_id,
                                   plan.timestamp_ns, plan.dispatch_time,
                                   plan_latency_ms, 0.0f);
            markActivityLocked(start);
            return;
        }
        if (have_last_plan_ &&
            (plan.frame_id <= last_plan_frame_ ||
             plan.timestamp_ns <= last_plan_timestamp_)) {
            publishEmergencyLocked("Non-monotonic planning frame", plan.frame_id,
                                   plan.timestamp_ns, plan.dispatch_time,
                                   plan_latency_ms, it->second.speed_mps);
            markActivityLocked(start);
            return;
        }
        ego_state_.x = 0.0f;
        ego_state_.y = 0.0f;
        ego_state_.z = 0.0f;
        ego_state_.heading = 0.0f;
        ego_state_.speed = it->second.speed_mps;
        ego_state_.dt = it->second.dt_s;
        ego_state_.timestamp_ns = plan.timestamp_ns;
        legacy_ego_valid_ = false;
    }

    if (pid_params_.require_pose) {
        have_last_plan_ = true;
        last_plan_frame_ = plan.frame_id;
        last_plan_timestamp_ = plan.timestamp_ns;
    }

    if (pid_params_.max_plan_latency_ms > 0.0f && plan_latency_ms >= 0.0f &&
        plan_latency_ms > pid_params_.max_plan_latency_ms) {
        publishEmergencyLocked("Planning deadline exceeded", plan.frame_id,
                               plan.timestamp_ns, plan.dispatch_time,
                               plan_latency_ms, ego_state_.speed);
        markActivityLocked(Clock::now());
        return;
    }

    if (!plan.is_feasible || plan.trajectory.empty()) {
        const std::string reason = plan.planning_status.empty()
                                       ? "No feasible trajectory"
                                       : "No feasible trajectory: " + plan.planning_status;
        publishEmergencyLocked(reason, plan.frame_id, plan.timestamp_ns,
                               plan.dispatch_time, plan_latency_ms, ego_state_.speed);
        markActivityLocked(Clock::now());
        return;
    }

    float previous_time = -1.0f;
    for (const auto& point : plan.trajectory) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.heading) || !std::isfinite(point.speed) ||
            !std::isfinite(point.relative_time) ||
            point.speed < -1.0e-4f ||
            point.speed > pid_params_.max_speed_mps + 1.0e-3f ||
            point.relative_time < -1.0e-4f ||
            (previous_time >= 0.0f && point.relative_time + 1.0e-4f < previous_time)) {
            publishEmergencyLocked("Invalid planned trajectory", plan.frame_id,
                                   plan.timestamp_ns, plan.dispatch_time,
                                   plan_latency_ms, ego_state_.speed);
            markActivityLocked(Clock::now());
            return;
        }
        previous_time = point.relative_time;
    }

    current_point_index_ = 0;
    int target_index =
        findNearestPoint(plan.trajectory, ego_state_.x, ego_state_.y);
    if (pid_params_.preview_seconds > 0.0f) {
        const float target_time =
            plan.trajectory[target_index].relative_time + pid_params_.preview_seconds;
        while (target_index + 1 < int(plan.trajectory.size()) &&
               plan.trajectory[target_index].relative_time < target_time) {
            ++target_index;
        }
    }
    current_point_index_ = target_index;
    const auto& target = plan.trajectory[target_index];
    const float target_speed = std::clamp(
        target.speed, 0.0f, pid_params_.max_speed_mps);
    const float dt = std::max(ego_state_.dt, 1.0e-3f);

    latest_command_ = core::ControlCommand();
    longitudinalControl(target_speed, ego_state_.speed, dt);
    const float lateral_error = computeLateralError(
        target, ego_state_.x, ego_state_.y, ego_state_.heading);
    lateralControl(target.heading, ego_state_.heading, lateral_error, 0.0f, dt);
    if (target_speed <= 0.05f && ego_state_.speed <= 0.1f) {
        latest_command_.throttle = 0.0f;
        latest_command_.brake = 1.0f;
        latest_command_.steering = 0.0f;
    }
    latest_command_.throttle =
        std::clamp(latest_command_.throttle, 0.0f, 1.0f);
    latest_command_.brake = std::clamp(latest_command_.brake, 0.0f, 1.0f);
    latest_command_.steering =
        std::clamp(latest_command_.steering, -1.0f, 1.0f);
    if (!(std::isfinite(latest_command_.throttle) &&
          std::isfinite(latest_command_.brake) &&
          std::isfinite(latest_command_.steering))) {
        latest_command_ = core::ControlCommand();
        publishEmergencyLocked("Non-finite control output", plan.frame_id,
                               plan.timestamp_ns, plan.dispatch_time,
                               plan_latency_ms, ego_state_.speed);
        markActivityLocked(Clock::now());
        return;
    }

    latest_command_.timestamp_ns = plan.timestamp_ns;
    latest_command_.is_valid = true;
    latest_command_.status =
        target_speed > 0.05f ? "Tracking" : (ego_state_.speed > 0.1f ? "Braking" : "Hold");
    const auto finish = Clock::now();
    auto out = std::make_shared<core::ControlCommandPacket>();
    out->frame_id = plan.frame_id;
    out->timestamp_ns = plan.timestamp_ns;
    out->dispatch_time = plan.dispatch_time;
    out->command = latest_command_;
    out->current_speed_mps = ego_state_.speed;
    out->target_speed_mps = target_speed;
    out->trajectory_points = int(plan.trajectory.size());
    out->plan_latency_ms = plan_latency_ms;
    out->control_compute_ms = msSince(finish, start);
    out->total_latency_ms =
        plan.dispatch_time != Clock::time_point{} ? msSince(finish, plan.dispatch_time) : -1.0;
    last_output_frame_ = plan.frame_id;
    last_output_timestamp_ = plan.timestamp_ns;
    last_output_dispatch_ = plan.dispatch_time;
    markActivityLocked(finish);
    LOG_INFO_FMT("[Control] frame={} state={} speed={:.2f} target={:.2f} "
                 "throttle={:.2f} brake={:.2f} steering={:.2f} plan_ms={:.2f} total_ms={:.2f}",
                 plan.frame_id, latest_command_.status, ego_state_.speed, target_speed,
                 latest_command_.throttle, latest_command_.brake,
                 latest_command_.steering, plan_latency_ms, out->total_latency_ms);
    broadcast(out);
}

void PIDController::watchdogLoop() {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto interval = std::chrono::milliseconds(std::max(
        10, int(std::lround(pid_params_.watchdog_interval_ms))));
    while (running_) {
        changed_.wait_for(lock, interval, [this] { return !running_.load(); });
        if (!running_)
            break;
        if (!watchdog_armed_ || pid_params_.watchdog_timeout_ms <= 0.0f)
            continue;
        const auto now = Clock::now();
        const auto timeout = std::chrono::milliseconds(std::max(
            10, int(std::lround(pid_params_.watchdog_timeout_ms))));
        if (!watchdog_stop_sent_) {
            if (now - last_activity_ < timeout)
                continue;
            watchdog_stop_sent_ = true;
        } else if (now - last_watchdog_stop_ < interval) {
            continue;
        }
        last_watchdog_stop_ = now;
        pending_plan_.reset();
        publishEmergencyLocked("Command watchdog timeout", last_output_frame_,
                               last_output_timestamp_, last_output_dispatch_,
                               -1.0, ego_state_.speed);
    }
}

void PIDController::pushData(std::shared_ptr<core::BasePacket> packet) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!packet) {
        if (pid_params_.require_pose)
            publishEmergencyLocked("Null input", 0, 0, {}, -1.0, ego_state_.speed);
        return;
    }
    if (auto pose = std::dynamic_pointer_cast<core::EgoPosePacket>(packet)) {
        handlePoseLocked(*pose);
        return;
    }
    if (auto plan = std::dynamic_pointer_cast<core::PlanningPacket>(packet)) {
        handlePlanLocked(*plan);
        return;
    }
    if (pid_params_.require_pose) {
        publishEmergencyLocked("Unexpected packet type", packet->frame_id,
                               packet->timestamp_ns, packet->dispatch_time,
                               -1.0, ego_state_.speed);
        markActivityLocked(Clock::now());
        return;
    }
    LOG_ERROR_FMT("[PIDController] Invalid packet type, expected PlanningPacket");
}

float PIDController::computePID(float error, float& integral, float& prev_error,
                                float kp, float ki, float kd, float dt) {
    if (!(dt > 0.0f))
        dt = pid_params_.dt;
    integral += error * dt;
    integral = clamp(integral, -pid_params_.max_integral, pid_params_.max_integral);
    const float derivative = (error - prev_error) / dt;
    prev_error = error;
    return kp * error + ki * integral + kd * derivative;
}

void PIDController::longitudinalControl(float target_speed, float current_speed, float dt) {
    const float speed_error = target_speed - current_speed;
    const float pid_output = computePID(
        speed_error, speed_pid_state_.integral, speed_pid_state_.prev_error,
        pid_params_.kp_speed, pid_params_.ki_speed, pid_params_.kd_speed, dt);
    if (pid_output >= 0.0f) {
        latest_command_.throttle = std::clamp(pid_output, 0.0f, 1.0f);
        latest_command_.brake = 0.0f;
    } else {
        latest_command_.throttle = 0.0f;
        latest_command_.brake = std::clamp(-pid_output, 0.0f, 1.0f);
    }
}

void PIDController::lateralControl(float target_heading, float current_heading,
                                   float target_lateral_offset, float current_lateral_offset,
                                   float dt) {
    const float heading_error = computeHeadingError(target_heading, current_heading);
    const float lateral_error = target_lateral_offset - current_lateral_offset;
    const float heading_pid = computePID(
        heading_error, heading_pid_state_.integral, heading_pid_state_.prev_error,
        pid_params_.kp_heading, pid_params_.ki_heading, pid_params_.kd_heading, dt);
    const float lateral_pid = computePID(
        lateral_error, lateral_pid_state_.integral, lateral_pid_state_.prev_error,
        pid_params_.kp_lateral, pid_params_.ki_lateral, pid_params_.kd_lateral, dt);
    latest_command_.steering =
        clamp(heading_pid + lateral_pid, -1.0f, 1.0f);
}

int PIDController::findNearestPoint(
    const std::vector<core::PlanningPacket::PathPoint>& trajectory,
    float ego_x, float ego_y) {
    if (trajectory.empty())
        return 0;
    float min_dist = std::numeric_limits<float>::max();
    int nearest_idx = 0;
    for (size_t i = current_point_index_; i < trajectory.size(); ++i) {
        const float dx = trajectory[i].x - ego_x;
        const float dy = trajectory[i].y - ego_y;
        const float dist = std::sqrt(dx * dx + dy * dy);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_idx = int(i);
        }
    }
    current_point_index_ = nearest_idx;
    return nearest_idx;
}

float PIDController::computeLateralError(
    const core::PlanningPacket::PathPoint& target_point,
    float ego_x, float ego_y, float ego_heading) {
    const float dx = target_point.x - ego_x;
    const float dy = target_point.y - ego_y;
    const float cos_h = std::cos(-ego_heading);
    const float sin_h = std::sin(-ego_heading);
    return dx * sin_h + dy * cos_h;
}

float PIDController::computeHeadingError(float target_heading, float current_heading) {
    return std::remainder(target_heading - current_heading, kTwoPi);
}

float PIDController::clamp(float value, float min_val, float max_val) {
    if (!std::isfinite(value))
        return 0.0f;
    return std::max(min_val, std::min(max_val, value));
}

REGISTER_NODE("pid_controller", PIDController)

}  // namespace lidar_core::nodes
