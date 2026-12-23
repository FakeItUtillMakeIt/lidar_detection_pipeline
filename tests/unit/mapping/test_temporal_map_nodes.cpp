#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>
#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#endif

#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/perception/occupancy/occupancy_file_infer_node.h"
#include "nodes/mapping/temporal_occupancy/temporal_occupancy_map_node.h"

namespace {

using lidar_core::core::BasePacket;
using lidar_core::core::DetectionPacket;
using lidar_core::core::EgoPosePacket;
using lidar_core::core::OccupancyPacket;
using lidar_core::core::PointCloudPacket;
using lidar_core::core::PoseSource;
using lidar_core::core::TemporalMapConfig;
using lidar_core::core::TemporalOccupancyPacket;
using lidar_core::core::TemporalOccupancySnapshot;
using lidar_core::core::Transform4f;
using lidar_core::nodes::OccupancyFileInferNode;
using lidar_core::nodes::TemporalOccupancyMapNode;

class OccFileTempDir {
public:
    OccFileTempDir() {
        char tmpl[] = "/tmp/opencode/occ_file_node_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) path_ = created;
    }
    ~OccFileTempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }
    bool valid() const { return !path_.empty(); }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

constexpr size_t kSpatialNumel =
    static_cast<size_t>(OccupancyPacket::kWidth) * OccupancyPacket::kHeight *
    OccupancyPacket::kDepth;

template <typename PacketT>
class CaptureNode : public lidar_core::core::Node {
public:
    CaptureNode() : lidar_core::core::Node("CaptureNode") {}
    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<BasePacket> packet) override {
        auto typed = std::dynamic_pointer_cast<PacketT>(packet);
        if (!typed) return;
        packets.push_back(typed);
    }
    std::vector<std::shared_ptr<PacketT>> packets;
};

TemporalMapConfig makeConfig() {
    TemporalMapConfig c;
    c.resolution = 0.2f;
    c.map_width = 64;
    c.map_height = 64;
    c.map_depth = 32;
    c.recenter_threshold_cells = 1000;
    c.z_recenter_threshold_cells = 1000;
    c.max_pending_frames = 8;
    return c;
}

std::shared_ptr<OccupancyPacket> makeOccupancy(uint64_t frame_id, bool with_cell = true) {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->frame_id = frame_id;
    packet->classes.assign(kSpatialNumel, 0);
    if (with_cell) {
        packet->classes[OccupancyPacket::index(25, 128, 15)] = 1;
    }
    return packet;
}

std::shared_ptr<EgoPosePacket> makePose(uint64_t frame_id, float tx, float ty, float tz,
                                        bool valid = true, bool reset_map = false) {
    auto pose = std::make_shared<EgoPosePacket>();
    pose->frame_id = frame_id;
    pose->valid = valid;
    pose->source = PoseSource::LidarOdometry;
    pose->reset_map = reset_map;
    Transform4f t = lidar_core::core::identityTransform();
    t[3] = tx;
    t[7] = ty;
    t[11] = tz;
    pose->transform = t;
    return pose;
}

uint8_t snapshotClassAtWorld(const TemporalOccupancySnapshot& s,
                             float wx, float wy, float wz) {
    const int ix = static_cast<int>(std::floor((wx - s.origin_x) / s.resolution));
    const int iy = static_cast<int>(std::floor((wy - s.origin_y) / s.resolution));
    const int iz = static_cast<int>(std::floor((wz - s.origin_z) / s.resolution));
    if (ix < 0 || ix >= s.width || iy < 0 || iy >= s.height || iz < 0 || iz >= s.depth) {
        return 0;
    }
    return s.classes[s.index(ix, iy, iz)];
}

}  // namespace

TEST(OccupancyFileInferNodeTest, LoadsGridJsonAndOccupancyFile) {
    OccFileTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    {
        std::ofstream f(tmp.path() + "/grid.json");
        f << R"({"width":4,"height":3,"depth":2,"voxel_size":0.5,)"
             R"("origin_x":-1.0,"origin_y":2.0,"origin_z":0.25})";
    }
    std::vector<uint8_t> data(4u * 3u * 2u, 0);
    data[4] = 9;
    {
        std::ofstream f(tmp.path() + "/000007.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }

    auto node = std::make_shared<OccupancyFileInferNode>();
    node->setParams({{"input_dir", tmp.path()}});
    ASSERT_TRUE(node->loadModel(""));
    auto capture = std::make_shared<CaptureNode<OccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    auto cloud = std::make_shared<PointCloudPacket>();
    cloud->frame_id = 7;
    cloud->timestamp_ns = 123;
    node->pushData(cloud);
    node->stop();

    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& out = *capture->packets[0];
    EXPECT_EQ(out.frame_id, 7u);
    EXPECT_EQ(out.width, 4);
    EXPECT_EQ(out.height, 3);
    EXPECT_EQ(out.depth, 2);
    EXPECT_FLOAT_EQ(out.voxel_size, 0.5f);
    EXPECT_FLOAT_EQ(out.origin_x, -1.0f);
    EXPECT_FLOAT_EQ(out.origin_y, 2.0f);
    EXPECT_FLOAT_EQ(out.origin_z, 0.25f);
    ASSERT_EQ(out.classes.size(), 24u);
    EXPECT_EQ(out.classes[4], 9);
}

TEST(OccupancyFileInferNodeTest, FallsBackToDefaultGridWithoutGridJson) {
    OccFileTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    std::vector<uint8_t> data(kSpatialNumel, 0);
    data[100] = 5;
    {
        std::ofstream f(tmp.path() + "/000001.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    auto node = std::make_shared<OccupancyFileInferNode>();
    node->setParams({{"input_dir", tmp.path()}});
    ASSERT_TRUE(node->loadModel(""));
    auto capture = std::make_shared<CaptureNode<OccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    auto cloud = std::make_shared<PointCloudPacket>();
    cloud->frame_id = 1;
    node->pushData(cloud);
    node->stop();

    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& out = *capture->packets[0];
    EXPECT_EQ(out.width, 256);
    EXPECT_EQ(out.height, 256);
    EXPECT_EQ(out.depth, 32);
    EXPECT_FLOAT_EQ(out.voxel_size, 0.2f);
    EXPECT_FLOAT_EQ(out.origin_y, -25.6f);
    EXPECT_FLOAT_EQ(out.origin_z, -2.0f);
    EXPECT_EQ(out.classes[100], 5);
}

TEST(OccupancyFileInferNodeTest, RejectsTruncatedOccupancyFile) {
    OccFileTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    {
        std::ofstream f(tmp.path() + "/grid.json");
        f << R"({"width":4,"height":3,"depth":2,"voxel_size":0.5,)"
             R"("origin_x":-1.0,"origin_y":2.0,"origin_z":0.25})";
    }
    {
        std::ofstream f(tmp.path() + "/000002.bin", std::ios::binary);
        const char junk[10] = {};
        f.write(junk, sizeof(junk));
    }
    auto node = std::make_shared<OccupancyFileInferNode>();
    node->setParams({{"input_dir", tmp.path()}});
    ASSERT_TRUE(node->loadModel(""));
    auto capture = std::make_shared<CaptureNode<OccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    auto cloud = std::make_shared<PointCloudPacket>();
    cloud->frame_id = 2;
    node->pushData(cloud);
    node->stop();
    EXPECT_TRUE(capture->packets.empty());
}

TEST(OccupancyFileInferNodeTest, RejectsMalformedGridJson) {
    OccFileTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    {
        std::ofstream f(tmp.path() + "/grid.json");
        f << R"({"width":4,"height":3})";
    }
    auto node = std::make_shared<OccupancyFileInferNode>();
    node->setParams({{"input_dir", tmp.path()}});
    EXPECT_FALSE(node->loadModel(""));
    EXPECT_FALSE(node->start());
}

TEST(OccupancyFileInferNodeTest, RejectsInvalidGridNumericMetadata) {
    const char* kBadGrids[] = {
        R"({"width":4,"height":3,"depth":2,"voxel_size":0.5,"origin_x":0,"origin_y":0,"origin_z":1e39})",
        R"({"width":4,"height":3,"depth":2,"voxel_size":0,"origin_x":0,"origin_y":0,"origin_z":0})",
        R"({"width":4,"height":3,"depth":2,"voxel_size":1e39,"origin_x":0,"origin_y":0,"origin_z":0})",
        R"({"width":100000,"height":100000,"depth":100000,"voxel_size":0.5,"origin_x":0,"origin_y":0,"origin_z":0})",
        R"({not valid json)",
    };
    for (const char* grid : kBadGrids) {
        OccFileTempDir tmp;
        ASSERT_TRUE(tmp.valid());
        {
            std::ofstream f(tmp.path() + "/grid.json");
            f << grid;
        }
        auto node = std::make_shared<OccupancyFileInferNode>();
        node->setParams({{"input_dir", tmp.path()}});
        EXPECT_FALSE(node->loadModel("")) << grid;
        EXPECT_FALSE(node->start()) << grid;
    }
}

TEST(OccupancyFileInferNodeTest, RejectsOversizedOccupancyFile) {
    OccFileTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    {
        std::ofstream f(tmp.path() + "/grid.json");
        f << R"({"width":4,"height":3,"depth":2,"voxel_size":0.5,)"
             R"("origin_x":-1.0,"origin_y":2.0,"origin_z":0.25})";
    }
    std::vector<uint8_t> data(25, 0);
    {
        std::ofstream f(tmp.path() + "/000003.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    auto node = std::make_shared<OccupancyFileInferNode>();
    node->setParams({{"input_dir", tmp.path()}});
    ASSERT_TRUE(node->loadModel(""));
    auto capture = std::make_shared<CaptureNode<OccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());
    auto cloud = std::make_shared<PointCloudPacket>();
    cloud->frame_id = 3;
    node->pushData(cloud);
    node->stop();
    EXPECT_TRUE(capture->packets.empty());
}

TEST(TemporalOccupancyMapNodeTest, ProcessesOccupancyThenPose) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& out = *capture->packets[0];
    ASSERT_NE(out.snapshot, nullptr);
    EXPECT_EQ(out.frame_id, 0u);
    EXPECT_FLOAT_EQ(out.ego_x, 0.0f);
    EXPECT_FLOAT_EQ(out.ego_y, 0.0f);
    EXPECT_EQ(out.pose_source, PoseSource::LidarOdometry);
    EXPECT_EQ(snapshotClassAtWorld(*out.snapshot, 5.1f, 0.1f, 1.1f), 1);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, ProcessesPoseThenOccupancy) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makePose(1, 1.0f, 0.0f, 0.0f));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makeOccupancy(1));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_EQ(capture->packets[0]->frame_id, 1u);
    EXPECT_FLOAT_EQ(capture->packets[0]->ego_x, 1.0f);
    ASSERT_NE(capture->packets[0]->snapshot, nullptr);
    EXPECT_EQ(snapshotClassAtWorld(*capture->packets[0]->snapshot, 6.1f, 0.1f, 1.1f), 1);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, BuffersOutOfOrderAndIgnoresStale) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(1));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    EXPECT_EQ(capture->packets[0]->frame_id, 0u);

    node->pushData(makePose(1, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_EQ(capture->packets[1]->frame_id, 1u);

    // Duplicate/stale frame 0 packets must be ignored.
    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 50.0f, 0.0f, 0.0f));
    EXPECT_EQ(capture->packets.size(), 2u);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, MissingPoseOrInvalidPoseSkipsSafely) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    EXPECT_EQ(capture->packets.size(), 0u);
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f, false, false));
    EXPECT_EQ(capture->packets.size(), 0u);

    node->pushData(nullptr);
    node->pushData(std::make_shared<DetectionPacket>());
    node->pushData(std::make_shared<PointCloudPacket>());
    EXPECT_EQ(capture->packets.size(), 0u);
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, ResetMapClearsHistory) {
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(makeConfig());
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);

    node->pushData(makeOccupancy(1, false));
    node->pushData(makePose(1, 20.0f, 0.0f, 0.0f, true, true));
    ASSERT_EQ(capture->packets.size(), 2u);
    const auto& snapshot = *capture->packets[1]->snapshot;
    EXPECT_NEAR(snapshot.origin_x, 20.0f - 6.4f, 0.01f);
    for (uint8_t v : snapshot.classes) {
        EXPECT_EQ(v, 0u);
    }
    node->stop();
}

TEST(TemporalOccupancyMapNodeTest, PendingOverflowDropsOldestWithoutCrash) {
    TemporalMapConfig cfg = makeConfig();
    cfg.max_pending_frames = 4;
    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(cfg);
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    for (uint64_t f = 0; f < 6; ++f) {
        node->pushData(makeOccupancy(f));
    }
    EXPECT_EQ(capture->packets.size(), 0u);
    for (uint64_t f = 2; f < 6; ++f) {
        node->pushData(makePose(f, 0.0f, 0.0f, 0.0f));
    }
    ASSERT_EQ(capture->packets.size(), 4u);
    for (uint64_t i = 0; i < 4; ++i) {
        EXPECT_EQ(capture->packets[i]->frame_id, i + 2);
    }

    node->pushData(makeOccupancy(10));
    node->pushData(makePose(10, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 5u);
    EXPECT_EQ(capture->packets[4]->frame_id, 10u);
    node->stop();
}

#ifdef WITH_OPENCV
namespace {
class ColorTempDir {
public:
    ColorTempDir() {
        char tmpl[] = "/tmp/opencode/temporal_node_color_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) path_ = created;
    }
    ~ColorTempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }
    bool valid() const { return !path_.empty(); }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};
}  // namespace

TEST(TemporalOccupancyMapNodeTest, ColorsSnapshotWhenCameraConfigured) {
    ColorTempDir tmp;
    ASSERT_TRUE(tmp.valid());
    const std::string image_dir = tmp.path() + "/image";
    std::filesystem::create_directories(image_dir);
    {
        std::ofstream f(tmp.path() + "/calib_velo_to_cam.txt");
        f << "R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n";
    }
    {
        std::ofstream f(tmp.path() + "/calib_cam_to_cam.txt");
        f << "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
             "P_rect_02: 1 0 0 0 0 1 0 0 0 0 1 0\n";
    }
    cv::Mat img(8, 8, CV_8UC3, cv::Scalar(0, 0, 0));
    img.at<cv::Vec3b>(0, 4) = cv::Vec3b(56, 34, 12);  // BGR -> RGB (12,34,56)
    ASSERT_TRUE(cv::imwrite(image_dir + "/0000000000.png", img));

    TemporalMapConfig cfg = makeConfig();
    cfg.enable_color = true;
    cfg.camera_image_dir = image_dir;
    cfg.calib_velo_to_cam = tmp.path() + "/calib_velo_to_cam.txt";
    cfg.calib_cam_to_cam = tmp.path() + "/calib_cam_to_cam.txt";
    cfg.camera_index = 2;
    cfg.camera_image_digits = 10;

    auto node = std::make_shared<TemporalOccupancyMapNode>();
    node->setTemporalMapConfig(cfg);
    auto capture = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node->addDownstream(capture);
    ASSERT_TRUE(node->start());

    node->pushData(makeOccupancy(0));
    node->pushData(makePose(0, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 1u);
    const auto& snap = *capture->packets[0]->snapshot;
    ASSERT_TRUE(snap.hasColor());
    const int ix = static_cast<int>(std::floor((5.1f - snap.origin_x) / snap.resolution));
    const int iy = static_cast<int>(std::floor((0.1f - snap.origin_y) / snap.resolution));
    const int iz = static_cast<int>(std::floor((1.1f - snap.origin_z) / snap.resolution));
    const size_t idx = snap.index(ix, iy, iz);
    EXPECT_EQ(snap.classes[idx], 1);
    EXPECT_EQ(snap.color_valid[idx], 1);
    EXPECT_EQ(snap.rgb[idx * 3u + 0u], 12);
    EXPECT_EQ(snap.rgb[idx * 3u + 1u], 34);
    EXPECT_EQ(snap.rgb[idx * 3u + 2u], 56);

    // Missing image frame: semantic snapshot still produced with RGB hook.
    node->pushData(makeOccupancy(1, false));
    node->pushData(makePose(1, 0.0f, 0.0f, 0.0f));
    ASSERT_EQ(capture->packets.size(), 2u);
    EXPECT_TRUE(capture->packets[1]->snapshot->hasColor());
    node->stop();
}
#endif

TEST(TemporalMapNodeTest, AsyncFusedMapRetainsOnlyStaticObservationsAndDrainsOnStop) {
    auto cfg = makeConfig();
    cfg.async_updates = cfg.fused_static = true;
    cfg.miss_alpha = 1.f;
    cfg.recenter_threshold_cells = 2;
    lidar_core::nodes::TemporalOccupancyMapNode node;
    node.setTemporalMapConfig(cfg);
    auto sink = std::make_shared<CaptureNode<TemporalOccupancyPacket>>();
    node.addDownstream(sink);
    ASSERT_TRUE(node.start());
    for (int frame=1; frame<=4; ++frame) {
        auto pose = makePose(frame,frame==1 ? 0.f : 1.f,0,0,true,frame==4);
        auto grid = std::make_shared<OccupancyPacket>();
        grid->producer = OccupancyPacket::Producer::Fusion;
        grid->frame_id = frame;
        pose->timestamp_ns = grid->timestamp_ns = frame*100000000ULL;
        grid->width = 16;
        grid->height = grid->depth = 1;
        grid->voxel_size = cfg.resolution;
        grid->origin_x = grid->origin_y = grid->origin_z = 0;
        grid->classes.resize(16);
        grid->evidence.resize(16);
        if (frame==1) {
            grid->classes[6] = grid->classes[10] = 13;
            grid->classes[7] = 1;
            grid->classes[8] = 6;
            grid->classes[9] = 9;
            grid->evidence[6] = grid->evidence[7] = grid->evidence[8] = OccupancyPacket::LidarHit;
        }
        if (frame==3) {
            grid->evidence[1] = grid->evidence[5] = OccupancyPacket::LidarFree;
            grid->classes[5] = 9;
        }
        node.pushData(grid);
        node.pushData(pose);
    }
    node.stop();
    EXPECT_FALSE(node.keepOpen());
    ASSERT_EQ(sink->packets.size(),4u);
    auto at = [&](int frame,float x) {
        const auto& packet = *sink->packets.at(frame-1);
        EXPECT_EQ(packet.frame_id,frame);
        return snapshotClassAtWorld(*packet.snapshot,x,.1f,.1f);
    };
    EXPECT_EQ(at(1,1.3f),13);
    EXPECT_EQ(at(1,1.5f),0);
    EXPECT_EQ(at(1,1.7f),0);
    EXPECT_EQ(at(2,1.3f),13);
    EXPECT_NE(sink->packets[0]->snapshot->origin_x,sink->packets[1]->snapshot->origin_x);
    EXPECT_EQ(at(3,1.3f),0);
    EXPECT_EQ(at(3,1.9f),9);
    EXPECT_EQ(at(3,2.1f),9);
    EXPECT_EQ(at(4,1.9f),0);
}
