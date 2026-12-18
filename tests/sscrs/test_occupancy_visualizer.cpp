#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "lidar_core/core/packet.h"
#include "nodes/output/occupancy_visualizer_node.h"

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
    EXPECT_EQ(cv::countNonZero(img.reshape(1)), 0);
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
