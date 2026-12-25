// src/nodes/control/pid/pid_controller.h
#pragma once

#include "lidar_core/interfaces/i_control_node.h"
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace lidar_core {
namespace nodes {

class PIDController : public IControlNode {
public:
    PIDController();
    ~PIDController() override;

    // IControlNode 接口
    void setControllerType(ControllerType type) override;
    ControllerType getControllerType() const override;
    void setPIDParams(const PIDParams& params) override;
    const PIDParams& getPIDParams() const override;
    void updateEgoState(const core::EgoState& state) override;
    const core::ControlCommand& getLatestCommand() const override;
    void reset() override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    using Clock = std::chrono::steady_clock;

    struct PoseSample {
        core::EgoPosePacket pose;
        float speed_mps = 0.0f;
        float dt_s = 0.1f;
    };

    void clearControllerStateLocked();
    void resetStateLocked();
    void handlePoseLocked(const core::EgoPosePacket& pose);
    void handlePlanLocked(const core::PlanningPacket& plan);
    void publishEmergencyLocked(const std::string& reason, uint64_t frame_id,
                                uint64_t timestamp_ns, Clock::time_point dispatch_time,
                                double plan_latency_ms = -1.0,
                                float current_speed_mps = 0.0f);
    void markActivityLocked(Clock::time_point now);
    void watchdogLoop();

    // PID计算
    float computePID(float error, float& integral, float& prev_error, 
                     float kp, float ki, float kd, float dt);

    // 纵向控制 (速度控制)
    void longitudinalControl(float target_speed, float current_speed, float dt);

    // 横向控制 (航向/转向控制)
    void lateralControl(float target_heading, float current_heading, 
                       float target_lateral_offset, float current_lateral_offset, float dt);

    // 查找最近轨迹点
    int findNearestPoint(const std::vector<core::PlanningPacket::PathPoint>& trajectory,
                        float ego_x, float ego_y);

    // 计算横向偏差
    float computeLateralError(const core::PlanningPacket::PathPoint& target_point,
                             float ego_x, float ego_y, float ego_heading);

    // 计算航向偏差
    float computeHeadingError(float target_heading, float current_heading);

    // 限制输出范围
    float clamp(float value, float min_val, float max_val);

    ControllerType controller_type_ = ControllerType::PID;
    PIDParams pid_params_;
    core::EgoState ego_state_;
    core::ControlCommand latest_command_;

    // PID状态
    struct PIDState {
        float integral = 0.0f;
        float prev_error = 0.0f;
    };
    PIDState speed_pid_state_;
    PIDState heading_pid_state_;
    PIDState lateral_pid_state_;

    // 轨迹跟踪状态
    int current_point_index_ = 0;
    bool trajectory_received_ = false;
    bool legacy_ego_valid_ = false;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::thread watchdog_;
    std::map<uint64_t, PoseSample> poses_;
    std::shared_ptr<core::PlanningPacket> pending_plan_;
    core::EgoPosePacket last_pose_;
    bool have_last_pose_ = false;
    bool have_last_plan_ = false;
    uint64_t last_plan_frame_ = 0;
    uint64_t last_plan_timestamp_ = 0;
    bool watchdog_armed_ = false;
    bool watchdog_stop_sent_ = false;
    Clock::time_point last_activity_{};
    Clock::time_point last_watchdog_stop_{};
    uint64_t last_output_frame_ = 0;
    uint64_t last_output_timestamp_ = 0;
    Clock::time_point last_output_dispatch_{};
};

} // namespace nodes
} // namespace lidar_core
