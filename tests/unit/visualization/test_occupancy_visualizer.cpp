#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "lidar_core/messages/packet.h"
#include "nodes/visualization/occupancy/occupancy_visualizer_node.h"

namespace {

using lidar_core::core::DetectionPacket;
using lidar_core::core::OccupancyPacket;

constexpr size_t kSpatialNumel = 256u * 256u * 32u;

class TempOutputDir {
public:
    TempOutputDir() {
        char tmpl[] = "/tmp/opencode/occupancy_visualizer_test_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) {
            dir_ = created;
        }
    }

    ~TempOutputDir() {
        if (!dir_.empty()) {
            std::remove((dir_ + "/occupancy_000000.png").c_str());
            std::remove((dir_ + "/occupancy_000001.png").c_str());
            rmdir(dir_.c_str());
        }
    }

    bool valid() const { return !dir_.empty(); }
    const std::string& path() const { return dir_; }

private:
    std::string dir_;
};

std::shared_ptr<OccupancyPacket> makeZeroPacket(uint64_t frame_id) {
    auto packet = std::make_shared<OccupancyPacket>();
    packet->frame_id = frame_id;
    packet->classes.assign(kSpatialNumel, 0);
    return packet;
}

}  // namespace

TEST(OccupancyVisualizerNode, WritesExpectedPixelAndFile) {
    TempOutputDir tmp;
    ASSERT_TRUE(tmp.valid());

    auto node = std::make_shared<lidar_core::nodes::OccupancyVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    ASSERT_TRUE(node->start());

    auto packet = makeZeroPacket(0);
    packet->classes[OccupancyPacket::index(10, 20, 5)] = 1;
    node->pushData(packet);
    node->stop();

    const std::string file = tmp.path() + "/occupancy_000000.png";
    ASSERT_EQ(access(file.c_str(), F_OK), 0) << file;

    cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 512);
    ASSERT_EQ(img.rows, 512);

    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const cv::Vec3b& px =
                img.at<cv::Vec3b>((255 - 20) * 2 + dy, 10 * 2 + dx);
            EXPECT_EQ(px[0], 245);
            EXPECT_EQ(px[1], 150);
            EXPECT_EQ(px[2], 100);
        }
    }

    const cv::Vec3b& black = img.at<cv::Vec3b>((255 - 20) * 2, 10 * 2 + 2);
    EXPECT_EQ(black[0], 0);
    EXPECT_EQ(black[1], 0);
    EXPECT_EQ(black[2], 0);

    // 自车标记位于世界原点 (0,0)：x=col0, y 中心，像素 (row=256, col=10) 为青色
    const cv::Vec3b& ego = img.at<cv::Vec3b>(256, 10);
    EXPECT_EQ(ego[0], 255);
    EXPECT_EQ(ego[1], 255);
    EXPECT_EQ(ego[2], 0);
}

TEST(OccupancyVisualizerNode, EmptyGridWritesBlackImage) {
    TempOutputDir tmp;
    ASSERT_TRUE(tmp.valid());

    auto node = std::make_shared<lidar_core::nodes::OccupancyVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    ASSERT_TRUE(node->start());

    auto packet = makeZeroPacket(1);
    node->pushData(packet);
    node->stop();

    const std::string file = tmp.path() + "/occupancy_000001.png";
    ASSERT_EQ(access(file.c_str(), F_OK), 0) << file;

    cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(img.cols, 512);
    ASSERT_EQ(img.rows, 512);
    // 背景保持黑色，只有世界原点的青色自车标记非黑
    const cv::Vec3b& bg = img.at<cv::Vec3b>(100, 300);
    EXPECT_EQ(bg[0], 0);
    EXPECT_EQ(bg[1], 0);
    EXPECT_EQ(bg[2], 0);
    const cv::Vec3b& ego = img.at<cv::Vec3b>(256, 10);
    EXPECT_EQ(ego[0], 255);
    EXPECT_EQ(ego[1], 255);
    EXPECT_EQ(ego[2], 0);
}

TEST(OccupancyVisualizerNode, InvalidOrNullPacketDoesNotCrash) {
    TempOutputDir tmp;
    ASSERT_TRUE(tmp.valid());

    auto node = std::make_shared<lidar_core::nodes::OccupancyVisualizerNode>();
    node->setOutputDir(tmp.path());
    node->setOutputType("file");
    ASSERT_TRUE(node->start());

    node->pushData(nullptr);
    node->pushData(std::make_shared<DetectionPacket>());
    node->stop();

    const std::string file = tmp.path() + "/occupancy_000000.png";
    EXPECT_NE(access(file.c_str(), F_OK), 0);
}
