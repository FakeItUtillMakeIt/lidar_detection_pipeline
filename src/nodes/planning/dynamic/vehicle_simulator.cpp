#include "frame_pair.h"
#include "../navigation/global_navigation.h"
#include "lidar_core/messages/control.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <stdexcept>

namespace lidar_core::nodes::dynamic {
namespace {

constexpr float kPi = 3.14159265358979323846f;

core::Transform4f poseTransform(float x, float y, float yaw) {
    auto t = core::identityTransform();
    const float c = std::cos(yaw), s = std::sin(yaw);
    t[0] = c;
    t[1] = -s;
    t[3] = x;
    t[4] = s;
    t[5] = c;
    t[7] = y;
    return t;
}

struct Telemetry {
    uint64_t frame = 0;
    uint64_t timestamp_ns = 0;
    float x = 0, y = 0, yaw = 0, speed = 0, steering = 0;
    float throttle = 0, brake = 0;
    bool emergency = false;
    bool route_available = false;
    double route_s = 0, remaining = 0, cross_track = 0, goal_error = 0;
    size_t route_segment = 0;
    bool reached = false;
    std::string action;
};

class VehicleSimulator final : public core::Node {
public:
    explicit VehicleSimulator(const nlohmann::json& p)
        : Node("VehicleSimulator"),
          start_x_(p.value("start_x", 0.f)), start_y_(p.value("start_y", 0.f)),
          start_yaw_(p.value("start_yaw", 0.f)),
          initialSpeed_(p.value("initial_speed_mps", 0.f)), speed_(initialSpeed_),
          wheelbase_(p.value("wheelbase_m", 2.7f)),
          max_speed_(p.value("max_speed_mps", 15.f)),
          max_accel_(p.value("max_accel_mps2", 1.5f)),
          max_decel_(p.value("max_decel_mps2", 2.5f)),
          max_steer_(p.value("max_steer_angle_rad", .5f)),
          steering_rate_(p.value("steering_rate_radps", 1.f)),
          goal_tolerance_(p.value("goal_tolerance_m", 1.f)),
          stopped_speed_(p.value("stopped_speed_mps", .1f)),
          hold_at_goal_(p.value("hold_at_goal", true)),
          output_path_(p.value("output_path", std::string{})),
          summary_path_(p.value("summary_path", std::string{})) {
        if (p.contains("start_pose")) {
            const auto& pose = p.at("start_pose");
            if (!pose.is_array() || pose.size() != 3)
                throw std::invalid_argument("start_pose expects [x,y,yaw]");
            start_x_ = pose.at(0).get<float>();
            start_y_ = pose.at(1).get<float>();
            start_yaw_ = pose.at(2).get<float>();
        }
        if (!(std::isfinite(start_x_ + start_y_ + start_yaw_ + speed_) &&
              wheelbase_ > .2f && max_speed_ > 0 && max_speed_ <= 60 &&
              max_accel_ > 0 && max_accel_ <= 15 && max_decel_ > 0 && max_decel_ <= 15 &&
              max_steer_ > 0 && max_steer_ < 1.4f && steering_rate_ > 0 &&
              goal_tolerance_ > 0 && goal_tolerance_ <= 10 && stopped_speed_ >= 0 &&
              stopped_speed_ <= 2 && speed_ >= 0 && speed_ <= max_speed_))
            throw std::invalid_argument("invalid vehicle simulator configuration");
        if (summary_path_.empty() && !output_path_.empty())
            summary_path_ = output_path_ + ".summary.json";
        const auto route = p.value("global_route_csv", std::string{});
        if (!route.empty())
            route_ = navigation::loadRouteCsv(route, "simulation");
    }

    bool start() override {
        std::lock_guard<std::mutex> lock(mutex_);
        x_ = start_x_;
        y_ = start_y_;
        yaw_ = start_yaw_;
        speed_ = initialSpeed_;
        steering_ = 0;
        first_frame_ = true;
        has_pending_control_ = false;
        pending_control_.reset();
        reached_ = false;
        reached_frame_ = -1;
        frames_ = emergency_steps_ = hold_steps_ = 0;
        progress_ = -1;
        remaining_ = route_.feasible ? route_.length_m : 0;
        cross_track_ = goal_error_ = 0;
        max_cross_track_ = 0;
        last_timestamp_ns_ = 0;
        last_frame_ = 0;
        if (!output_path_.empty()) {
            const std::filesystem::path path(output_path_);
            if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
            output_.open(output_path_, std::ios::out | std::ios::trunc);
            if (!output_.is_open()) throw std::runtime_error("cannot open vehicle telemetry: " + output_path_);
        }
        running_ = true;
        LOG_INFO_FMT("[VehicleSimulator] start=({:.2f},{:.2f},{:.3f}) speed={:.2f} route={}",
                     x_, y_, yaw_, speed_, route_.feasible ? route_.length_m : 0.0);
        return true;
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_) return;
        running_ = false;
        if (output_.is_open()) {
            output_.flush();
            output_.close();
        }
        if (!summary_path_.empty()) {
            const std::filesystem::path path(summary_path_);
            if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
            nlohmann::json summary = {
                {"frames", frames_},
                {"reached", reached_},
                {"reached_frame", reached_frame_},
                {"emergency_steps", emergency_steps_},
                {"hold_steps", hold_steps_},
                {"route_length_m", route_.feasible ? route_.length_m : 0.0},
                {"remaining_m", remaining_},
                {"cross_track_m", cross_track_},
                {"max_cross_track_m", max_cross_track_},
                {"goal_error_m", goal_error_},
                {"final", {{"x", x_}, {"y", y_}, {"yaw", yaw_}, {"speed_mps", speed_},
                           {"steering_rad", steering_}}},
            };
            std::ofstream file(summary_path_, std::ios::out | std::ios::trunc);
            if (file) file << std::setw(2) << summary << '\n';
        }
        LOG_INFO_FMT("[VehicleSimulator] frames={} reached={} final=({:.2f},{:.2f},{:.3f}) "
                     "speed={:.2f} remaining={:.2f} emergency_steps={}",
                     frames_, reached_, x_, y_, yaw_, speed_, remaining_, emergency_steps_);
    }

    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!packet) throw std::invalid_argument("VehicleSimulator received null packet");
        if (auto control = std::dynamic_pointer_cast<core::ControlCommandPacket>(packet)) {
            std::lock_guard<std::mutex> lock(mutex_);
            pending_control_ = control;
            has_pending_control_ = true;
            return;
        }
        auto cloud = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
        if (!cloud) throw std::invalid_argument("VehicleSimulator expected cloud or control command");
        std::shared_ptr<core::EgoPosePacket> pose;
        Telemetry telemetry;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!running_) throw std::runtime_error("VehicleSimulator is not running");
            pose = step(*cloud, telemetry);
        }
        if (pose) broadcast(pose);
    }

private:
    // Must be called with mutex held. Returns a pose only for a cloud tick.
    std::shared_ptr<core::EgoPosePacket> step(const core::PointCloudPacket& cloud,
                                              Telemetry& telemetry) {
        if (!cloud.timestamp_ns)
            throw std::runtime_error("VehicleSimulator requires cloud timestamp");
        if (!first_frame_ && cloud.timestamp_ns <= last_timestamp_ns_)
            throw std::runtime_error("VehicleSimulator cloud timestamps must increase");

        double throttle = 0, brake = 0, steering_command = 0;
        bool emergency = false;
        std::string action = "initial";
        if (!first_frame_) {
            const double seconds = (cloud.timestamp_ns - last_timestamp_ns_) * 1e-9;
            if (!(seconds > 0 && seconds <= 1.0))
                throw std::runtime_error("VehicleSimulator unsupported frame interval");
            if (has_pending_control_) {
                const auto& command = pending_control_->command;
                emergency = pending_control_->emergency || !command.is_valid ||
                            pending_control_->frame_id != last_frame_;
                throttle = emergency ? 0.0 : std::clamp(double(command.throttle), 0.0, 1.0);
                brake = emergency ? 1.0 : std::clamp(double(command.brake), 0.0, 1.0);
                steering_command = emergency ? 0.0 : std::clamp(double(command.steering), -1.0, 1.0);
                action = emergency ? "emergency_brake" : (brake > 0 ? "brake" : "drive");
            } else {
                emergency = true;
                brake = 1.0;
                action = "no_command";
            }
            has_pending_control_ = false;
            pending_control_.reset();
            if (reached_ && hold_at_goal_) {
                speed_ = 0;
                throttle = brake = steering_command = 0;
                action = "hold";
            } else {
                const double acceleration = throttle * max_accel_ - brake * max_decel_;
                speed_ = std::clamp(speed_ + acceleration * seconds, 0.0, double(max_speed_));
                const double target_steer = steering_command * max_steer_;
                const double delta = std::clamp(target_steer - steering_,
                                                -steering_rate_ * seconds,
                                                steering_rate_ * seconds);
                steering_ += delta;
                const double yaw_rate = speed_ * std::tan(steering_) / wheelbase_;
                const double mid_yaw = yaw_ + .5 * yaw_rate * seconds;
                x_ += speed_ * std::cos(mid_yaw) * seconds;
                y_ += speed_ * std::sin(mid_yaw) * seconds;
                yaw_ = float(std::remainder(yaw_ + yaw_rate * seconds, 2.0 * kPi));
            }
        }
        first_frame_ = false;
        last_timestamp_ns_ = cloud.timestamp_ns;
        last_frame_ = cloud.frame_id;
        ++frames_;
        if (emergency && !reached_) ++emergency_steps_;
        if (action == "hold") ++hold_steps_;

        size_t route_segment = 0;
        if (route_.feasible) {
            const auto match = navigation::GlobalRouteTracker::project(
                route_, {x_, y_, yaw_}, progress_);
            progress_ = match.s;
            route_segment = match.segment;
            remaining_ = std::max(0.0, route_.length_m - match.s);
            cross_track_ = match.cross_track;
            max_cross_track_ = std::max(max_cross_track_, std::abs(cross_track_));
            goal_error_ = std::hypot(double(x_) - route_.points.back().x,
                                     double(y_) - route_.points.back().y);
            if (!reached_ && remaining_ <= goal_tolerance_ && goal_error_ <= goal_tolerance_ &&
                speed_ <= stopped_speed_) {
                reached_ = true;
                reached_frame_ = int64_t(cloud.frame_id);
                if (hold_at_goal_) speed_ = 0;
                LOG_INFO_FMT("[VehicleSimulator] reached goal frame={} time_s={:.2f} error={:.3f}",
                             cloud.frame_id, cloud.frame_id * .1, goal_error_);
            }
        }

        auto out = std::make_shared<core::EgoPosePacket>();
        out->frame_id = cloud.frame_id;
        out->timestamp_ns = cloud.timestamp_ns;
        out->dispatch_time = cloud.dispatch_time;
        out->source = core::PoseSource::External;
        out->valid = true;
        out->relocalized = true;
        out->transform = poseTransform(x_, y_, yaw_);
        out->map_from_lidar = out->transform;

        telemetry = {cloud.frame_id, cloud.timestamp_ns, x_, y_, yaw_, speed_, steering_,
                     float(throttle), float(brake), emergency, route_.feasible,
                     progress_, remaining_, cross_track_, goal_error_, route_segment,
                     reached_, action};
        writeTelemetry(telemetry);
        return out;
    }

    void writeTelemetry(const Telemetry& t) {
        if (!output_.is_open()) return;
        const nlohmann::json row = {
            {"frame", t.frame}, {"timestamp_ns", t.timestamp_ns},
            {"action", t.action}, {"emergency", t.emergency},
            {"x", t.x}, {"y", t.y}, {"yaw", t.yaw}, {"speed_mps", t.speed},
            {"steering_rad", t.steering}, {"throttle", t.throttle}, {"brake", t.brake},
            {"route_available", t.route_available}, {"route_s", t.route_s},
            {"remaining_m", t.remaining}, {"cross_track_m", t.cross_track},
            {"route_segment", t.route_segment}, {"goal_error_m", t.goal_error},
            {"reached", t.reached},
        };
        output_ << row.dump() << '\n';
        output_.flush();
        if (!output_) throw std::runtime_error("failed to write vehicle telemetry");
    }

    float start_x_, start_y_, start_yaw_;
    float initialSpeed_ = 0;
    float speed_ = 0;
    float x_ = 0, y_ = 0, yaw_ = 0, steering_ = 0;
    float wheelbase_, max_speed_, max_accel_, max_decel_, max_steer_, steering_rate_;
    float goal_tolerance_, stopped_speed_;
    bool hold_at_goal_;
    std::string output_path_, summary_path_;
    navigation::GlobalRoute route_;
    double progress_ = -1, remaining_ = 0, cross_track_ = 0, goal_error_ = 0;
    double max_cross_track_ = 0;
    bool first_frame_ = true, reached_ = false;
    int64_t reached_frame_ = -1;
    uint64_t last_timestamp_ns_ = 0, last_frame_ = 0, frames_ = 0, emergency_steps_ = 0, hold_steps_ = 0;
    std::shared_ptr<core::ControlCommandPacket> pending_control_;
    bool has_pending_control_ = false;
    std::ofstream output_;
    std::mutex mutex_;
};

view::Register<VehicleSimulator> registration("vehicle_simulator");

} // namespace
} // namespace lidar_core::nodes::dynamic
