#include "nodes/perception/occupancy/flashocc/manifest.h"

#include "lidar_core/core/node_factory.h"
#include "lidar_core/interfaces/i_source_node.h"
#include <gtest/gtest.h>
#include <chrono>
#include <fstream>
#include <nlohmann/json.hpp>

namespace {
using lidar_core::nodes::flashocc::loadManifest;
namespace fs = std::filesystem;

class FlashOccManifest : public testing::Test {
protected:
    fs::path dir = fs::temp_directory_path() /
        ("ldp-flashocc-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    nlohmann::json frame = {{"frame_id", 42}, {"lidar_translation", {1, 0, 1.84}}};

    void SetUp() override {
        ASSERT_TRUE(fs::create_directory(dir));
        for (std::string name : {"CAM_BACK", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                                 "CAM_FRONT", "CAM_BACK_RIGHT", "CAM_BACK_LEFT"}) {
            const auto image = name + ".jpg";
            std::ofstream(dir / image).put('x');
            frame["cameras"].push_back({{"name", name}, {"image", image},
                {"pixel_depth_to_key_ego", {1,0,0,1, 0,1,0,2, 0,0,1,3}}});
        }
    }
    void TearDown() override { fs::remove_all(dir); }

    fs::path write(bool duplicate = false) {
        auto path = dir / "cameras.json";
        nlohmann::json data = {{"frames", {frame}}};
        if (duplicate) data["frames"].push_back(frame);
        std::ofstream(path) << data;
        return path;
    }
};

TEST_F(FlashOccManifest, CameraSourceDeliversImagesAndTimestampWithoutCloud) {
    using namespace lidar_core;
    frame["reference_translation"] = {1, 0, 1.84};
    frame.erase("lidar_translation");
    frame["timestamp"] = 12345;
    auto source = std::dynamic_pointer_cast<nodes::IPacketSource>(
        core::NodeFactory::instance().create("flashocc_camera_source", {{"camera_manifest", write().string()}}));
    ASSERT_TRUE(source);
    ASSERT_TRUE(source->start());
    auto packet = std::dynamic_pointer_cast<nodes::flashocc::CameraFramePacket>(source->readPacket());
    ASSERT_TRUE(packet);
    EXPECT_EQ(packet->frame_id, 42u);
    EXPECT_EQ(packet->timestamp_ns, 12345000u);
    EXPECT_EQ(packet->frame.paths[1], (dir / "CAM_FRONT.jpg").string());
    EXPECT_TRUE(source->atEnd());
    EXPECT_FALSE(source->readPacket());
    source->stop();
}

TEST_F(FlashOccManifest, CameraSourceRejectsMissingTime) {
    EXPECT_THROW(lidar_core::core::NodeFactory::instance().create(
        "flashocc_camera_source", {{"camera_manifest", write().string()}}), std::runtime_error);
}

TEST_F(FlashOccManifest, ResolvesImagesAndOrdersRaysByCameraName) {
    frame["cameras"][2]["pixel_depth_to_key_ego"][3] = 7;
    auto frames = loadManifest(write());
    ASSERT_EQ(frames.size(), 1u);
    const auto& f = frames.at(42);
    EXPECT_EQ(f.paths[0], (dir / "CAM_FRONT_LEFT.jpg").string());
    EXPECT_EQ(f.paths[4], (dir / "CAM_BACK.jpg").string());
    EXPECT_EQ(f.rays[0][3], 7);
    EXPECT_FLOAT_EQ(f.reference_translation[2], 1.84f);
}

TEST_F(FlashOccManifest, RejectsAmbiguousOrMissingViewsAndFrames) {
    EXPECT_THROW(loadManifest(write(true)), std::runtime_error);
    frame["cameras"][1]["name"] = "CAM_BACK";
    EXPECT_THROW(loadManifest(write()), std::runtime_error);
    frame["cameras"].erase(1);
    EXPECT_THROW(loadManifest(write()), std::runtime_error);
}

TEST_F(FlashOccManifest, RejectsMissingFiles) {
    fs::remove(dir / "CAM_BACK.jpg");
    EXPECT_THROW(loadManifest(write()), std::runtime_error);
}

TEST_F(FlashOccManifest, RejectsOldOrInvalidCalibration) {
    auto& camera = frame["cameras"][0];
    camera.erase("pixel_depth_to_key_ego");
    EXPECT_THROW(loadManifest(write()), nlohmann::json::out_of_range);
    camera["pixel_depth_to_key_ego"] = {1, 2, 3};
    EXPECT_THROW(loadManifest(write()), std::runtime_error);
    camera["pixel_depth_to_key_ego"] = std::array<float, 12>{};
    EXPECT_THROW(loadManifest(write()), std::runtime_error);
}

TEST_F(FlashOccManifest, AlignsCameraRaysToLidarTimeAndChecksEachExposure) {
    frame["lidar_timestamp"] = 100000;
    for (auto& camera : frame["cameras"]) {
        camera["timestamp"] = 50000;
        camera["pixel_depth_to_lidar_ego"] = {1,0,0,8, 0,1,0,2, 0,0,1,3};
    }
    const auto frames = loadManifest(write(),50);
    EXPECT_EQ(frames.at(42).timestamp_ns,100000000u);
    EXPECT_EQ(frames.at(42).rays[0][3],8);
    EXPECT_EQ(loadManifest(write()).at(42).rays[0][3],1);
    frame["cameras"][4]["timestamp"] = 150001;
    EXPECT_THROW(loadManifest(write(),50),std::runtime_error);
    frame["cameras"][4].erase("timestamp");
    EXPECT_THROW(loadManifest(write(),50),nlohmann::json::exception);
}
} // namespace
