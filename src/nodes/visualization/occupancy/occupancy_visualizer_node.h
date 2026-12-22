// src/nodes/visualization/occupancy/occupancy_visualizer_node.h
#pragma once

#include "lidar_core/interfaces/i_output_node.h"
#include <memory>
#include <mutex>
#include <string>

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace lidar_core {
namespace nodes {

class OccupancyVisualizerNode : public IOutputNode {
public:
    OccupancyVisualizerNode();
    ~OccupancyVisualizerNode() override;

    // IOutputNode 接口
    void setOutputDir(const std::string& dir) override;
    void setOutputType(const std::string& type) override;
    std::string getOutputDir() const override;
    void close() override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
#ifdef WITH_OPENCV
    void renderOccupancy(const core::OccupancyPacket& packet, uint64_t frame_id);
#endif

    std::string output_dir_;
    std::string window_name_ = "Occupancy";
    bool show_window_ = false;  // 是否显示窗口
    int width_ = 512;
    int height_ = 512;
    std::mutex mutex_;
};

} // namespace nodes
} // namespace lidar_core
