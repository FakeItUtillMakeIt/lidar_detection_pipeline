#include "lidar_core/core/node_factory.h"
#include "lidar_core/messages/control.hpp"
#include "lidar_core/messages/prediction.hpp"
#include "lidar_core/messages/temporal_map_types.hpp"

#include <gtest/gtest.h>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace lidar_core::core;
using Clock = std::chrono::steady_clock;

template <class T>
struct Capture final : Node {
    Capture() : Node("capture") {}
    bool start() override { return true; }
    void stop() override {}
    void pushData(std::shared_ptr<BasePacket> packet) override {
        auto value = std::dynamic_pointer_cast<T>(packet);
        if (!value) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            packets.push_back(value);
        }
        changed.notify_all();
    }
    bool waitForSize(size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, timeout,
                                [&] { return packets.size() >= count; });
    }
    std::vector<std::shared_ptr<T>> packets;
    std::mutex mutex;
    std::condition_variable changed;
};

std::shared_ptr<EgoPosePacket> makePose(uint64_t frame_id, float x, float y,
                                        uint64_t timestamp_ns) {
    auto pose = std::make_shared<EgoPosePacket>();
    pose->frame_id = frame_id;
    pose->timestamp_ns = timestamp_ns;
    pose->valid = true;
    pose->transform = identityTransform();
    pose->transform[3] = x;
    pose->transform[7] = y;
    pose->dispatch_time = Clock::now();
    return pose;
}

std::shared_ptr<PlanningPacket> makePlan(uint64_t frame_id, uint64_t timestamp_ns,
                                         float speed, bool feasible = true) {
    auto plan = std::make_shared<PlanningPacket>();
    plan->frame_id = frame_id;
    plan->timestamp_ns = plan->planning_timestamp_ns = timestamp_ns;
    plan->dispatch_time = Clock::now();
    plan->is_feasible = feasible;
    plan->planning_status = feasible ? "Progress" : "No feasible profile";
    for (int i = 0; i < 5; ++i) {
        PlanningPacket::PathPoint point;
        point.x = float(i);
        point.relative_time = 0.2f * i;
        point.speed = speed;
        point.heading = 0.0f;
        point.curvature = 0.0f;
        point.acceleration = 0.0f;
        plan->trajectory.push_back(point);
    }
    return plan;
}

nlohmann::json onlineParams() {
    return {
        {"require_pose", true},
        {"kp_speed", 1.0f},
        {"ki_speed", 0.0f},
        {"kd_speed", 0.0f},
        {"kp_heading", 0.0f},
        {"ki_heading", 0.0f},
        {"kd_heading", 0.0f},
        {"kp_lateral", 0.0f},
        {"ki_lateral", 0.0f},
        {"kd_lateral", 0.0f},
        {"preview_seconds", 0.4f},
        {"dt", 0.1f},
        {"max_speed_mps", 20.0f},
        {"max_plan_latency_ms", 500.0f},
    };
}

TEST(ControlRuntime, PairedPoseAndPlanDriveTrackingAndBraking) {
    auto controller = NodeFactory::instance().create("pid_controller", onlineParams());
    auto capture = std::make_shared<Capture<ControlCommandPacket>>();
    ASSERT_TRUE(controller);
    controller->addDownstream(capture);
    ASSERT_TRUE(controller->start());

    const uint64_t t1 = 1000000000ULL;
    auto pose1 = makePose(1, 0.0f, 0.0f, t1);
    auto plan1 = makePlan(1, t1, 5.0f);
    plan1->dispatch_time = pose1->dispatch_time;
    controller->pushData(plan1);
    EXPECT_TRUE(capture->packets.empty());
    controller->pushData(pose1);
    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& first = *capture->packets.back();
    EXPECT_TRUE(first.command.is_valid);
    EXPECT_FALSE(first.emergency);
    EXPECT_EQ(first.command.status, "Tracking");
    EXPECT_NEAR(first.current_speed_mps, 0.0f, 1e-3f);
    EXPECT_NEAR(first.target_speed_mps, 5.0f, 1e-3f);
    EXPECT_GT(first.command.throttle, 0.0f);
    EXPECT_FLOAT_EQ(first.command.brake, 0.0f);
    EXPECT_GE(first.plan_latency_ms, 0.0);
    EXPECT_GE(first.total_latency_ms, first.plan_latency_ms);
    EXPECT_EQ(first.dispatch_time, pose1->dispatch_time);

    const uint64_t t2 = 1200000000ULL; // 1 m in 0.2 s = 5 m/s
    controller->pushData(makePose(2, 1.0f, 0.0f, t2));
    controller->pushData(makePlan(2, t2, 0.0f));
    ASSERT_EQ(capture->packets.size(), 2u);
    const auto& second = *capture->packets.back();
    EXPECT_TRUE(second.command.is_valid);
    EXPECT_FALSE(second.emergency);
    EXPECT_EQ(second.command.status, "Braking");
    EXPECT_NEAR(second.current_speed_mps, 5.0f, 0.05f);
    EXPECT_FLOAT_EQ(second.command.throttle, 0.0f);
    EXPECT_GT(second.command.brake, 0.0f);
    EXPECT_FLOAT_EQ(second.command.steering, 0.0f);
}

TEST(ControlRuntime, DegradedPoseImmediatelyRequestsEmergencyStop) {
    auto controller = NodeFactory::instance().create("pid_controller", onlineParams());
    auto capture = std::make_shared<Capture<ControlCommandPacket>>();
    controller->addDownstream(capture);
    ASSERT_TRUE(controller->start());

    const uint64_t t1 = 1000000000ULL;
    controller->pushData(makePose(1, 0.0f, 0.0f, t1));
    controller->pushData(makePlan(1, t1, 5.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_FALSE(capture->packets.back()->emergency);

    auto degraded = makePose(2, 1.0f, 0.0f, 1200000000ULL);
    degraded->degraded = true;
    controller->pushData(degraded);
    ASSERT_EQ(capture->packets.size(), 2u);
    const auto& stop = *capture->packets.back();
    EXPECT_TRUE(stop.emergency);
    EXPECT_FALSE(stop.command.is_valid);
    EXPECT_FLOAT_EQ(stop.command.throttle, 0.0f);
    EXPECT_FLOAT_EQ(stop.command.brake, 1.0f);
    EXPECT_FLOAT_EQ(stop.command.steering, 0.0f);
    EXPECT_NE(stop.command.status.find("Localization degraded"), std::string::npos);

    auto reset = makePose(3, 1.5f, 0.0f, 1400000000ULL);
    reset->reset_map = true;
    controller->pushData(reset);
    ASSERT_EQ(capture->packets.size(), 3u);
    EXPECT_TRUE(capture->packets.back()->emergency);
    EXPECT_NE(capture->packets.back()->command.status.find("Map reset"),
              std::string::npos);
}

TEST(ControlRuntime, MissingPoseInfeasiblePlanAndBadInputsFailSafe) {
    auto params = onlineParams();
    params["max_plan_latency_ms"] = 50.0f;
    auto controller = NodeFactory::instance().create("pid_controller", params);
    auto capture = std::make_shared<Capture<ControlCommandPacket>>();
    controller->addDownstream(capture);
    ASSERT_TRUE(controller->start());

    const uint64_t t = 1000000000ULL;
    controller->pushData(makePlan(1, t, 4.0f));
    EXPECT_TRUE(capture->packets.empty());

    controller->pushData(makePose(2, 0.0f, 0.0f, t + 200000000ULL));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_TRUE(capture->packets.back()->emergency);
    EXPECT_NE(capture->packets.back()->command.status.find("Missing matching pose"),
              std::string::npos);
    controller->pushData(makePlan(2, t + 200000000ULL, 4.0f, false));
    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_TRUE(capture->packets.back()->emergency);
    EXPECT_NE(capture->packets.back()->command.status.find("No feasible trajectory"),
              std::string::npos);

    const uint64_t t3 = t + 400000000ULL;
    controller->pushData(makePose(3, 0.5f, 0.0f, t3));
    auto stale = makePlan(3, t3, 4.0f);
    stale->dispatch_time = Clock::now() - std::chrono::milliseconds(200);
    controller->pushData(stale);
    ASSERT_EQ(capture->packets.size(), 3u);
    EXPECT_TRUE(capture->packets.back()->emergency);
    EXPECT_NE(capture->packets.back()->command.status.find("Planning deadline exceeded"),
              std::string::npos);

    const uint64_t t4 = t + 600000000ULL;
    controller->pushData(makePose(4, 1.0f, 0.0f, t4));
    auto invalid = makePlan(4, t4, 4.0f);
    invalid->trajectory[2].speed = std::numeric_limits<float>::quiet_NaN();
    controller->pushData(invalid);
    ASSERT_EQ(capture->packets.size(), 4u);
    EXPECT_TRUE(capture->packets.back()->emergency);
    EXPECT_NE(capture->packets.back()->command.status.find("Invalid planned trajectory"),
              std::string::npos);
}

TEST(ControlRuntime, WatchdogEmitsRepeatedEmergencyStopsWithoutPlans) {
    auto params = onlineParams();
    params["max_plan_latency_ms"] = 0.0f;
    params["watchdog_timeout_ms"] = 60.0f;
    params["watchdog_interval_ms"] = 20.0f;
    auto controller = NodeFactory::instance().create("pid_controller", params);
    auto capture = std::make_shared<Capture<ControlCommandPacket>>();
    controller->addDownstream(capture);
    ASSERT_TRUE(controller->start());

    controller->pushData(makePose(1, 0.0f, 0.0f, 1000000000ULL));
    ASSERT_TRUE(capture->waitForSize(2, std::chrono::milliseconds(500)));
    std::lock_guard<std::mutex> lock(capture->mutex);
    ASSERT_GE(capture->packets.size(), 2u);
    for (const auto& packet : capture->packets) {
        EXPECT_TRUE(packet->emergency);
        EXPECT_FALSE(packet->command.is_valid);
        EXPECT_FLOAT_EQ(packet->command.throttle, 0.0f);
        EXPECT_FLOAT_EQ(packet->command.brake, 1.0f);
        EXPECT_NE(packet->command.status.find("watchdog"), std::string::npos);
    }
}

TEST(ControlRuntime, DegradedPoseProducesEmptyPredictionsAndUntrackedBoxes) {
    auto predictor = NodeFactory::instance().create("motion_predictor", nlohmann::json::object());
    auto predictions = std::make_shared<Capture<PredictionPacket>>();
    predictor->addDownstream(predictions);
    ASSERT_TRUE(predictor->start());

    auto pose = makePose(3, 0.0f, 0.0f, 1500000000ULL);
    pose->degraded = true;
    DetectionPacket tracks;
    tracks.frame_id = 3;
    tracks.timestamp_ns = 1500000000ULL;
    tracks.detections.resize(1);
    tracks.detections[0].track_id = 7;
    tracks.detections[0].track_active = true;
    predictor->pushData(std::make_shared<DetectionPacket>(tracks));
    predictor->pushData(pose);
    ASSERT_EQ(predictions->packets.size(), 1u);
    EXPECT_TRUE(predictions->packets.back()->moving.empty());
    EXPECT_TRUE(predictions->packets.back()->stationary.empty());
    EXPECT_TRUE(predictions->packets.back()->pose.degraded);

    auto tracker = NodeFactory::instance().create(
        "occupancy_instance_tracker", nlohmann::json::object());
    auto boxes_out = std::make_shared<Capture<DetectionPacket>>();
    tracker->addDownstream(boxes_out);
    ASSERT_TRUE(tracker->start());
    auto boxes = std::make_shared<DetectionPacket>(tracks);
    tracker->pushData(boxes);
    tracker->pushData(pose);
    ASSERT_EQ(boxes_out->packets.size(), 1u);
    ASSERT_EQ(boxes_out->packets.back()->detections.size(), 1u);
    EXPECT_FALSE(boxes_out->packets.back()->detections[0].track_active);
    EXPECT_EQ(boxes_out->packets.back()->detections[0].track_id, -1);
}

TEST(ControlRuntime, OutputWritesCommandsAndSummary) {
    const auto directory = std::filesystem::temp_directory_path() /
                           ("lidar-control-output-" + std::to_string(getpid()));
    std::filesystem::remove_all(directory);
    const auto output = directory / "control.jsonl";
    auto node = NodeFactory::instance().create("control_output",
        {{"output_path", output.string()}});
    ASSERT_TRUE(node);
    ASSERT_TRUE(node->start());

    auto valid = std::make_shared<ControlCommandPacket>();
    valid->frame_id = 4;
    valid->timestamp_ns = 2000000000ULL;
    valid->command.is_valid = true;
    valid->command.status = "Tracking";
    valid->command.throttle = 0.4f;
    valid->target_speed_mps = 5.0f;
    valid->plan_latency_ms = 12.5;
    valid->control_compute_ms = 0.25;
    valid->total_latency_ms = 12.75;
    node->pushData(valid);

    auto emergency = std::make_shared<ControlCommandPacket>();
    emergency->frame_id = 5;
    emergency->timestamp_ns = 2500000000ULL;
    emergency->emergency = true;
    emergency->command.status = "EmergencyStop: test";
    emergency->command.brake = 1.0f;
    node->pushData(emergency);
    node->stop();

    std::ifstream input(output);
    ASSERT_TRUE(input.is_open());
    std::string line;
    std::getline(input, line);
    const auto first = nlohmann::json::parse(line);
    EXPECT_EQ(first.at("frame"), 4);
    EXPECT_TRUE(first.at("valid"));
    EXPECT_FALSE(first.at("emergency"));
    EXPECT_FLOAT_EQ(first.at("throttle").get<float>(), 0.4f);
    std::getline(input, line);
    const auto second = nlohmann::json::parse(line);
    EXPECT_EQ(second.at("frame"), 5);
    EXPECT_TRUE(second.at("emergency"));

    std::ifstream summary_file(output.string() + ".summary.json");
    ASSERT_TRUE(summary_file.is_open());
    nlohmann::json summary;
    summary_file >> summary;
    EXPECT_EQ(summary.at("commands"), 2);
    EXPECT_EQ(summary.at("valid_commands"), 1);
    EXPECT_EQ(summary.at("emergency_commands"), 1);
    EXPECT_EQ(summary.at("last_frame"), 5);
    EXPECT_NEAR(summary.at("total_latency").at("mean_ms").get<double>(), 12.75, 1e-6);
    std::filesystem::remove_all(directory);
}

}  // namespace
