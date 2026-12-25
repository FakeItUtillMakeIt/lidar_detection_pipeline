#include "lidar_core/core/node_factory.h"
#include "lidar_core/interfaces/i_source_node.h"
#include "lidar_core/messages/control.hpp"
#include "lidar_core/messages/prediction.hpp"
#include "lidar_core/messages/temporal_map_types.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {

using namespace lidar_core::core;
using lidar_core::nodes::IPacketSource;

template <class T>
struct Capture final : Node {
    Capture() : Node("capture") {}
    bool start() override { return true; }
    void stop() override {}
    void pushData(std::shared_ptr<BasePacket> packet) override {
        if (auto typed = std::dynamic_pointer_cast<T>(packet)) last = typed;
    }
    std::shared_ptr<T> last;
};

std::filesystem::path tempDirectory(const char* name) {
    auto path = std::filesystem::temp_directory_path() /
                (std::string(name) + "-" + std::to_string(getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

void writeCloud(const std::filesystem::path& path, float x) {
    std::ofstream out(path, std::ios::binary);
    const PointXYZI point{x, 0, 0, 1};
    out.write(reinterpret_cast<const char*>(&point), sizeof(point));
}

TEST(ClosedLoopNodes, SourceLoopsAndRemapsClockWhileKeepingRecordedFrameId) {
    const auto directory = tempDirectory("lidar-closed-loop-source");
    writeCloud(directory / "000000.bin", 1);
    writeCloud(directory / "000001.bin", 2);
    auto node = NodeFactory::instance().create(
        "closed_loop_source",
        {{"input_path", directory.string()}, {"loop", true}, {"max_frames", 5},
         {"start_frame_index", 0}, {"frame_period_s", .1},
         {"start_timestamp_ns", 1000000000ULL}});
    auto source = std::dynamic_pointer_cast<IPacketSource>(node);
    ASSERT_TRUE(source);
    ASSERT_TRUE(source->start());
    std::vector<std::shared_ptr<PointCloudPacket>> frames;
    for (int i = 0; i < 5; ++i) {
        auto cloud = std::dynamic_pointer_cast<PointCloudPacket>(source->readPacket());
        ASSERT_TRUE(cloud);
        frames.push_back(cloud);
    }
    EXPECT_TRUE(source->atEnd());
    EXPECT_EQ(source->readPacket(), nullptr);
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(frames[i]->frame_id, uint64_t(i));
        EXPECT_EQ(frames[i]->source_frame_id, uint64_t(i % 2));
        EXPECT_TRUE(frames[i]->source_clock_remapped);
        EXPECT_EQ(frames[i]->timestamp_ns, 1000000000ULL + uint64_t(i) * 100000000ULL);
        EXPECT_EQ(frames[i]->points.front().x, float((i % 2) + 1));
    }
    EXPECT_TRUE(frames[0]->has_next_source_frame);
    EXPECT_EQ(frames[0]->next_source_frame_id, 1u);
    EXPECT_FALSE(frames[4]->has_next_source_frame);
    source->stop();
    std::filesystem::remove_all(directory);
}

TEST(ClosedLoopNodes, VehicleSimulatorIntegratesAppliedControlAndEmergencyBrake) {
    const auto directory = tempDirectory("lidar-vehicle-sim");
    const auto states = directory / "states.jsonl";
    auto sim = NodeFactory::instance().create(
        "vehicle_simulator",
        {{"start_x", 0.f}, {"start_y", 0.f}, {"start_yaw", 0.f},
         {"initial_speed_mps", 0.f}, {"wheelbase_m", 2.7f},
         {"max_speed_mps", 10.f}, {"max_accel_mps2", 2.f},
         {"max_decel_mps2", 4.f}, {"max_steer_angle_rad", .5f},
         {"steering_rate_radps", 2.f}, {"output_path", states.string()}});
    auto poses = std::make_shared<Capture<EgoPosePacket>>();
    sim->addDownstream(poses);
    ASSERT_TRUE(sim->start());

    auto cloud = [](uint64_t frame) {
        auto packet = std::make_shared<PointCloudPacket>();
        packet->frame_id = frame;
        packet->timestamp_ns = 1000000000ULL + frame * 100000000ULL;
        packet->dispatch_time = std::chrono::steady_clock::now();
        return packet;
    };
    auto control = [](uint64_t frame, bool valid, float throttle, float brake,
                      float steering, bool emergency = false) {
        auto packet = std::make_shared<ControlCommandPacket>();
        packet->frame_id = frame;
        packet->timestamp_ns = 1000000000ULL + frame * 100000000ULL;
        packet->command.is_valid = valid;
        packet->command.throttle = throttle;
        packet->command.brake = brake;
        packet->command.steering = steering;
        packet->emergency = emergency;
        return packet;
    };

    sim->pushData(cloud(0));
    ASSERT_TRUE(poses->last);
    EXPECT_NEAR(poses->last->transform[3], 0, 1e-6);
    sim->pushData(control(0, true, 1, 0, 0));
    const auto first = poses->last;
    sim->pushData(cloud(1));
    ASSERT_TRUE(poses->last != first);
    EXPECT_NEAR(poses->last->transform[3], .02f, 1e-4);
    EXPECT_NEAR(poses->last->transform[7], 0, 1e-5);

    sim->pushData(control(1, true, 1, 0, 1));
    sim->pushData(cloud(2));
    EXPECT_GT(poses->last->transform[4], 0); // positive yaw turns left
    EXPECT_GT(poses->last->transform[7], 0);

    sim->pushData(control(2, false, 0, 1, 0, true));
    sim->pushData(cloud(3));
    sim->stop();
    std::ifstream input(states);
    nlohmann::json last;
    std::string line;
    while (std::getline(input, line)) last = nlohmann::json::parse(line);
    EXPECT_EQ(last.at("frame"), 3);
    EXPECT_TRUE(last.at("emergency"));
    EXPECT_NEAR(last.at("speed_mps").get<float>(), 0.f, 1e-5);
    const auto summary = nlohmann::json::parse(
        std::ifstream(states.string() + ".summary.json"));
    EXPECT_EQ(summary.at("frames"), 4);
    EXPECT_GE(summary.at("emergency_steps").get<int>(), 1);
    std::filesystem::remove_all(directory);
}

TEST(ClosedLoopNodes, RebaseMovesDetectionsAndOccupancyIntoSimulatedFrame) {
    const auto directory = tempDirectory("lidar-frame-rebase");
    const auto poses = directory / "poses.csv";
    {
        std::ofstream out(poses);
        out << "# frame_id m00 m01 m02 m03 m10 m11 m12 m13 m20 m21 m22 m23\n"
            << "0 1 0 0 0 0 1 0 0 0 0 1 0\n"
            << "1 0 -1 0 2 1 0 0 1 0 0 1 0\n";
    }
    auto node = NodeFactory::instance().create(
        "frame_rebase",
        {{"reference_pose_file", poses.string()}, {"reference_frame_count", 2}});
    auto output = std::make_shared<Capture<BasePacket>>();
    node->addDownstream(output);
    ASSERT_TRUE(node->start());

    auto sim = std::make_shared<EgoPosePacket>();
    sim->frame_id = 1;
    sim->timestamp_ns = 2000000000ULL;
    sim->valid = true;
    sim->transform = identityTransform();
    sim->transform[3] = 1;
    sim->transform[0] = 0;
    sim->transform[1] = -1;
    sim->transform[4] = 1;
    sim->transform[5] = 0;

    auto boxes = std::make_shared<DetectionPacket>();
    boxes->frame_id = 1;
    boxes->timestamp_ns = sim->timestamp_ns;
    boxes->source = DetectionPacket::Source::PointPillars;
    Detection box{};
    box.x = 1;
    box.y = 0;
    box.z = 0;
    box.w = 4;
    box.l = 2;
    box.h = 1.5f;
    box.rt = .5f;
    box.class_id = 0;
    box.score = .9f;
    boxes->detections.push_back(box);
    node->pushData(boxes);
    node->pushData(sim);
    auto rebased = std::dynamic_pointer_cast<DetectionPacket>(output->last);
    ASSERT_TRUE(rebased);
    ASSERT_EQ(rebased->detections.size(), 1u);
    EXPECT_NEAR(rebased->detections[0].x, 2.f, 1e-4f);
    EXPECT_NEAR(rebased->detections[0].y, -1.f, 1e-4f);
    EXPECT_NEAR(rebased->detections[0].rt, .5f, 1e-4f);
    EXPECT_FLOAT_EQ(rebased->detections[0].w, 4.f);
    EXPECT_FLOAT_EQ(rebased->detections[0].l, 2.f);

    auto grid = std::make_shared<OccupancyPacket>();
    grid->frame_id = 2;
    grid->timestamp_ns = 2100000000ULL;
    grid->width = 4;
    grid->height = 4;
    grid->depth = 1;
    grid->voxel_size = 1;
    grid->origin_x = grid->origin_y = grid->origin_z = 0;
    grid->classes.assign(16, 0);
    grid->classes[grid->cellIndex(1, 1, 0)] = 1;
    sim->frame_id = 2;
    sim->timestamp_ns = grid->timestamp_ns;
    sim->transform = identityTransform();
    sim->transform[3] = 1; // reference frame 0 is identity, simulated shift is +x
    node->pushData(grid);
    node->pushData(sim);
    auto rebased_grid = std::dynamic_pointer_cast<OccupancyPacket>(output->last);
    ASSERT_TRUE(rebased_grid);
    EXPECT_EQ(rebased_grid->classes[rebased_grid->cellIndex(0, 1, 0)], 1);
    EXPECT_EQ(rebased_grid->classes[rebased_grid->cellIndex(1, 1, 0)], 0);
    node->stop();
    std::filesystem::remove_all(directory);
}

} // namespace
