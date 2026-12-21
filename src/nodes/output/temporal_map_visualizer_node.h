// src/nodes/output/temporal_map_visualizer_node.h
#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "lidar_core/nodes/i_output_node.h"

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace lidar_core {
namespace nodes {

class TemporalMapVisualizerNode : public IOutputNode {
public:
    TemporalMapVisualizerNode();
    ~TemporalMapVisualizerNode() override;

    void setOutputDir(const std::string& dir) override;
    void setOutputType(const std::string& type) override;
    std::string getOutputDir() const override;
    void setScale(int scale);
    int getScale() const { return scale_; }
    void close() override;

    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
#ifdef WITH_OPENCV
    void render(const core::TemporalOccupancyPacket& packet);
#endif

    std::string output_dir_;
    std::string window_name_ = "TemporalMap";
    bool show_window_ = false;
    int scale_ = 1;
    std::mutex mutex_;
};

}  // namespace nodes
}  // namespace lidar_core
