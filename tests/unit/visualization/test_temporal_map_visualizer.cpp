#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "lidar_core/messages/packet.h"
#include "nodes/visualization/occupancy/temporal_map_visualizer_node.h"

namespace {

using lidar_core::core::OccupancyPacket;
using lidar_core::core::TemporalOccupancyPacket;
using lidar_core::core::TemporalOccupancySnapshot;
using lidar_core::nodes::Render3DConfig;
using lidar_core::nodes::TemporalMapVisualizerNode;

class TempDir {
public:
    TempDir() {
        char tmpl[] = "/tmp/opencode/temporal_map_vis_test_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) {
            path_ = created;
        }
    }
    ~TempDir() {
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

std::shared_ptr<TemporalOccupancySnapshot> makeSnapshot() {
    auto s = std::make_shared<TemporalOccupancySnapshot>();
    s->width = 8;
    s->height = 8;
    s->depth = 2;
    s->resolution = 1.0f;
    s->origin_x = -4.0f;
    s->origin_y = -4.0f;
    s->origin_z = -2.0f;
    s->classes.assign(8u * 8u * 2u, 0);
    return s;
}

std::shared_ptr<TemporalOccupancyPacket> makePacket(
    uint64_t frame_id, std::shared_ptr<TemporalOccupancySnapshot> snapshot,
    float ego_x = -3.5f, float ego_y = -3.5f, float ego_yaw = 0.0f) {
    auto packet = std::make_shared<TemporalOccupancyPacket>();
    packet->frame_id = frame_id;
    packet->snapshot = std::move(snapshot);
    packet->ego_x = ego_x;
    packet->ego_y = ego_y;
    packet->ego_z = 0.0f;
    packet->ego_yaw = ego_yaw;
    return packet;
}

int countCyan(const cv::Mat& img) {
    int count = 0;
    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            const cv::Vec3b& px = img.at<cv::Vec3b>(r, c);
            if (px[0] == 255 && px[1] == 255 && px[2] == 0) count++;
        }
    }
    return count;
}

}  // namespace

TEST(TemporalMapVisualizerNodeTest, WritesMapPngWithSemanticColorsAndEgo) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto snapshot = makeSnapshot();
    snapshot->classes[snapshot->index(7, 2, 0)] = 1;

    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setScale(2);
    ASSERT_EQ(node->getScale(), 2);
    ASSERT_TRUE(node->start());
    // Face -x (away from the checked cell) so the large test-scale triangle
    // does not cover the class-1 pixel block in this tiny 8x8 map.
    node->pushData(makePacket(42, snapshot, -3.5f, -3.5f,
                              static_cast<float>(M_PI)));
    node->stop();

    const std::string file = tmp.path() + "/temporal_map_000042.png";
    ASSERT_TRUE(std::filesystem::exists(file)) << file;
    cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 16);
    ASSERT_EQ(img.rows, 16);

    const int base_col = 7 * 2;
    const int base_row = (8 - 1 - 2) * 2;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const cv::Vec3b& px = img.at<cv::Vec3b>(base_row + dy, base_col + dx);
            EXPECT_EQ(px[0], 245);
            EXPECT_EQ(px[1], 150);
            EXPECT_EQ(px[2], 100);
        }
    }
    EXPECT_GT(countCyan(img), 0);
}

TEST(TemporalMapVisualizerNodeTest, EmptyMapStillWritesWithEgo) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setScale(2);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(1, makeSnapshot()));
    node->stop();

    const std::string file = tmp.path() + "/temporal_map_000001.png";
    ASSERT_TRUE(std::filesystem::exists(file)) << file;
    cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 16);
    ASSERT_EQ(img.rows, 16);
    const cv::Vec3b& bg = img.at<cv::Vec3b>(0, 15);
    EXPECT_EQ(bg[0], 0);
    EXPECT_EQ(bg[1], 0);
    EXPECT_EQ(bg[2], 0);
    EXPECT_GT(countCyan(img), 0);
}

TEST(TemporalMapVisualizerNodeTest, EgoMovesAndRotatesImage) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setScale(2);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(10, makeSnapshot(), -2.0f, -2.0f, 0.0f));
    node->pushData(makePacket(11, makeSnapshot(), 1.0f, 1.0f,
                              static_cast<float>(M_PI / 2.0)));
    node->stop();

    cv::Mat a = cv::imread(tmp.path() + "/temporal_map_000010.png", cv::IMREAD_COLOR);
    cv::Mat b = cv::imread(tmp.path() + "/temporal_map_000011.png", cv::IMREAD_COLOR);
    ASSERT_FALSE(a.empty());
    ASSERT_FALSE(b.empty());
    EXPECT_EQ(a.size(), b.size());
    EXPECT_GT(cv::norm(a, b, cv::NORM_L1), 0.0);
}

TEST(TemporalMapVisualizerNodeTest, ScaleAndColorHook) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setScale(1);
    ASSERT_EQ(node->getScale(), 1);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(20, makeSnapshot()));
    node->setScale(3);
    ASSERT_EQ(node->getScale(), 3);
    node->pushData(makePacket(21, makeSnapshot()));
    node->setScale(0);
    EXPECT_EQ(node->getScale(), 1);
    node->stop();

    cv::Mat img1 = cv::imread(tmp.path() + "/temporal_map_000020.png", cv::IMREAD_COLOR);
    cv::Mat img3 = cv::imread(tmp.path() + "/temporal_map_000021.png", cv::IMREAD_COLOR);
    ASSERT_FALSE(img1.empty());
    ASSERT_FALSE(img3.empty());
    EXPECT_EQ(img1.cols, 8);
    EXPECT_EQ(img1.rows, 8);
    EXPECT_EQ(img3.cols, 24);
    EXPECT_EQ(img3.rows, 24);

    // Color hook: RGB red with valid flag, and invalid-color semantic fallback.
    auto color_snap = makeSnapshot();
    const size_t red_idx = color_snap->index(6, 2, 0);
    color_snap->classes[red_idx] = 1;
    color_snap->rgb.assign(color_snap->classes.size() * 3u, 0);
    color_snap->color_valid.assign(color_snap->classes.size(), 0);
    color_snap->rgb[red_idx * 3u + 0u] = 255;  // R
    color_snap->color_valid[red_idx] = 1;
    const size_t sem_idx = color_snap->index(6, 4, 0);
    color_snap->classes[sem_idx] = 2;
    color_snap->color_valid[sem_idx] = 0;

    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setScale(2);
    node->start();
    // start() resets only running state; node already configured. Push frame 30.
    node->pushData(makePacket(30, color_snap, -3.5f, -3.5f,
                              static_cast<float>(M_PI)));
    node->stop();
    cv::Mat color_img = cv::imread(tmp.path() + "/temporal_map_000030.png", cv::IMREAD_COLOR);
    ASSERT_FALSE(color_img.empty());
    // RGB red -> BGR (0,0,255) at cell (6,2) block: col 12..13, row 10..11.
    const cv::Vec3b red_px = color_img.at<cv::Vec3b>(10, 12);
    EXPECT_EQ(red_px[0], 0);
    EXPECT_EQ(red_px[1], 0);
    EXPECT_EQ(red_px[2], 255);
    // Invalid color falls back to class 2 semantic BGR (245,230,100).
    const cv::Vec3b sem_px = color_img.at<cv::Vec3b>((8 - 1 - 4) * 2, 6 * 2);
    EXPECT_EQ(sem_px[0], 245);
    EXPECT_EQ(sem_px[1], 230);
    EXPECT_EQ(sem_px[2], 100);
}

TEST(TemporalMapVisualizerNodeTest, Renders3DPngWithCameraColor) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto snap = makeSnapshot();
    const size_t cell_idx = snap->index(7, 2, 1);
    snap->classes[cell_idx] = 1;
    snap->rgb.assign(snap->classes.size() * 3u, 0);
    snap->color_valid.assign(snap->classes.size(), 0);
    snap->rgb[cell_idx * 3u + 0u] = 255;
    snap->color_valid[cell_idx] = 1;

    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.output_dir = tmp.path();
    cfg.width = 80;
    cfg.height = 60;
    cfg.fov_deg = 60.0f;
    cfg.max_distance = 20.0f;
    cfg.view_pos = {0.0f, -1.5f, 2.0f};
    cfg.view_target = {3.5f, -1.5f, -0.5f};

    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setRender3DConfig(cfg);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(5, snap, 0.0f, 0.0f, 0.0f));
    node->stop();

    const std::string file = tmp.path() + "/temporal_map_3d_000005.png";
    ASSERT_TRUE(std::filesystem::exists(file)) << file;
    cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 80);
    ASSERT_EQ(img.rows, 60);
    const cv::Vec3b px = img.at<cv::Vec3b>(30, 40);
    EXPECT_GT(px[2], 80);
    EXPECT_GT(px[2], px[0]);
    EXPECT_GT(px[2], px[1]);
}

TEST(TemporalMapVisualizerNodeTest, Renders3DSemanticFallback) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto snap = makeSnapshot();
    snap->classes[snap->index(7, 2, 1)] = 1;

    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.output_dir = tmp.path();
    cfg.width = 80;
    cfg.height = 60;
    cfg.fov_deg = 60.0f;
    cfg.max_distance = 20.0f;
    cfg.view_pos = {0.0f, -1.5f, 2.0f};
    cfg.view_target = {3.5f, -1.5f, -0.5f};

    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setRender3DConfig(cfg);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(6, snap, 0.0f, 0.0f, 0.0f));
    node->stop();

    cv::Mat img = cv::imread(tmp.path() + "/temporal_map_3d_000006.png", cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    const cv::Vec3b px = img.at<cv::Vec3b>(30, 40);
    EXPECT_GT(px[0], 80);
    EXPECT_GT(px[0], px[1]);
    EXPECT_GT(px[1], px[2]);
}

TEST(TemporalMapVisualizerNodeTest, Writes3DMp4AndDisabledByDefault) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto snap = makeSnapshot();
    snap->classes[snap->index(7, 2, 1)] = 1;

    auto off_node = std::make_shared<TemporalMapVisualizerNode>();
    off_node->setOutputDir(tmp.path());
    off_node->setOutputType("file");
    ASSERT_TRUE(off_node->start());
    off_node->pushData(makePacket(0, snap));
    off_node->stop();
    EXPECT_FALSE(std::filesystem::exists(tmp.path() + "/temporal_map_3d_000000.png"));

    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.video_path = tmp.path() + "/33d.mp4";
    cfg.width = 80;
    cfg.height = 60;
    cfg.fov_deg = 60.0f;
    cfg.max_distance = 20.0f;
    cfg.view_pos = {0.0f, -1.5f, 2.0f};
    cfg.view_target = {3.5f, -1.5f, -0.5f};
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setRender3DConfig(cfg);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(1, snap, 0.0f, 0.0f, 0.0f));
    node->pushData(makePacket(2, snap, 0.0f, 0.0f, 0.0f));
    node->stop();

    const std::string video = tmp.path() + "/33d.mp4";
    ASSERT_TRUE(std::filesystem::exists(video));
    cv::VideoCapture cap(video);
    ASSERT_TRUE(cap.isOpened());
    int frames = 0;
    cv::Mat frame;
    while (cap.read(frame)) {
        EXPECT_EQ(frame.cols, 80);
        EXPECT_EQ(frame.rows, 60);
        frames++;
    }
    EXPECT_EQ(frames, 2);
}

TEST(TemporalMapVisualizerNodeTest, 3DRendersEmptySceneWithoutHits) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto snap = makeSnapshot();
    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.output_dir = tmp.path();
    cfg.width = 80;
    cfg.height = 60;
    cfg.fov_deg = 60.0f;
    cfg.max_distance = 20.0f;
    cfg.view_pos = {0.0f, -1.5f, 2.0f};
    cfg.view_target = {3.5f, -1.5f, -0.5f};

    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    node->setRender3DConfig(cfg);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(7, snap));
    node->stop();

    cv::Mat img = cv::imread(tmp.path() + "/temporal_map_3d_000007.png", cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    const cv::Vec3b bg = img.at<cv::Vec3b>(50, 10);
    EXPECT_EQ(bg[0], 16);
    EXPECT_EQ(bg[1], 12);
    EXPECT_EQ(bg[2], 12);
}

TEST(TemporalMapVisualizerNodeTest, 3DRendererPerformanceAt960x540) {
    auto snap = std::make_shared<TemporalOccupancySnapshot>();
    snap->width = 400;
    snap->height = 400;
    snap->depth = 16;
    snap->resolution = 0.4f;
    snap->origin_x = -80.0f;
    snap->origin_y = -80.0f;
    snap->origin_z = -2.84f;
    const size_t total = 400u * 400u * 16u;
    snap->classes.assign(total, 0);
    snap->rgb.assign(total * 3u, 0);
    snap->color_valid.assign(total, 0);
    // Ground plane + side walls to exercise rays across the map.
    for (int x = 0; x < 400; ++x) {
        for (int y = 0; y < 400; ++y) {
            const int gz = 3;
            const size_t gi = snap->index(x, y, gz);
            snap->classes[gi] = 11;
            snap->color_valid[gi] = 1;
            snap->rgb[gi * 3u + 0u] = 110;
            snap->rgb[gi * 3u + 1u] = 110;
            snap->rgb[gi * 3u + 2u] = 110;
            if (y < 60 || y > 339) {
                for (int z = 4; z < 16; ++z) {
                    const size_t wi = snap->index(x, y, z);
                    snap->classes[wi] = 15;
                    snap->color_valid[wi] = 1;
                    snap->rgb[wi * 3u + 0u] = 120;
                    snap->rgb[wi * 3u + 1u] = 100;
                    snap->rgb[wi * 3u + 2u] = 90;
                }
            }
        }
    }
    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.width = 960;
    cfg.height = 540;
    cfg.fov_deg = 58.0f;
    cfg.max_distance = 80.0f;
    auto packet = std::make_shared<TemporalOccupancyPacket>();
    packet->frame_id = 1;
    packet->ego_x = -78.0f;
    packet->ego_y = -78.0f;
    packet->ego_z = 0.0f;
    cv::Mat warmup = renderTemporalMap3D(*snap, *packet, cfg);
    ASSERT_FALSE(warmup.empty());
    const auto start = std::chrono::steady_clock::now();
    cv::Mat img = renderTemporalMap3D(*snap, *packet, cfg);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 960);
    ASSERT_EQ(img.rows, 540);
    EXPECT_LT(ms, 250.0) << "3D render took " << ms << " ms";
}

TEST(TemporalMapVisualizerNodeTest, 3DSanitizesExtremeConfigAndNonFinitePose) {
    Render3DConfig cfg;
    cfg.enabled = true;
    cfg.width = 100000;
    cfg.height = 100000;
    cfg.max_distance = 1e30f;
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setRender3DConfig(cfg);
    const Render3DConfig& out_cfg = node->getRender3DConfig();
    EXPECT_LE(out_cfg.width, 4096);
    EXPECT_LE(out_cfg.height, 4096);
    EXPECT_LE(out_cfg.max_distance, 10000.0f);

    auto snap = makeSnapshot();
    snap->classes[snap->index(7, 2, 1)] = 1;
    auto packet = makePacket(1, snap, 0.0f, 0.0f, 0.0f);
    packet->ego_y = std::numeric_limits<float>::quiet_NaN();
    Render3DConfig small;
    small.enabled = true;
    small.width = 80;
    small.height = 60;
    small.fov_deg = 60.0f;
    small.max_distance = 20.0f;
    small.view_pos = {0.0f, -1.5f, 2.0f};
    small.view_target = {3.5f, -1.5f, -0.5f};
    cv::Mat img = renderTemporalMap3D(*snap, *packet, small);
    ASSERT_FALSE(img.empty());
    const cv::Vec3b bg = img.at<cv::Vec3b>(50, 10);
    EXPECT_EQ(bg[0], 16);
    EXPECT_EQ(bg[1], 12);
    EXPECT_EQ(bg[2], 12);
}

TEST(TemporalMapVisualizerNodeTest, InvalidOrNullPacketDoesNotCrash) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    ASSERT_TRUE(node->start());

    node->pushData(nullptr);
    node->pushData(std::make_shared<OccupancyPacket>());
    node->pushData(std::make_shared<TemporalOccupancyPacket>());
    auto bad = makePacket(0, makeSnapshot());
    auto empty_snap = std::make_shared<TemporalOccupancySnapshot>();
    bad = makePacket(0, empty_snap);
    node->pushData(bad);
    node->stop();

    EXPECT_FALSE(std::filesystem::exists(tmp.path() + "/temporal_map_000000.png"));
}

TEST(TemporalMapVisualizerNodeTest, WritesMp4Video) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    auto node = std::make_shared<TemporalMapVisualizerNode>();
    node->setOutputDir(tmp.path() + "/png");
    node->setOutputType("file");
    node->setScale(2);
    node->setVideoPath(tmp.path() + "/temporal_map.mp4");
    node->setVideoFps(10.0);
    EXPECT_EQ(node->getVideoPath(), tmp.path() + "/temporal_map.mp4");
    EXPECT_DOUBLE_EQ(node->getVideoFps(), 10.0);
    node->setVideoFps(-1.0);
    EXPECT_DOUBLE_EQ(node->getVideoFps(), 10.0);
    ASSERT_TRUE(node->start());
    node->pushData(makePacket(0, makeSnapshot()));
    node->pushData(makePacket(1, makeSnapshot()));
    node->stop();

    const std::string video = tmp.path() + "/temporal_map.mp4";
    ASSERT_TRUE(std::filesystem::exists(video)) << video;
    EXPECT_GT(std::filesystem::file_size(video), 0u);
    cv::VideoCapture cap(video);
    ASSERT_TRUE(cap.isOpened()) << video;
    int frames = 0;
    cv::Mat frame;
    while (cap.read(frame)) {
        EXPECT_EQ(frame.cols, 16);
        EXPECT_EQ(frame.rows, 16);
        frames++;
    }
    EXPECT_EQ(frames, 2);
}
