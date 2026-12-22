// src/nodes/visualization/occupancy/temporal_map_visualizer_node.h
#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "lidar_core/interfaces/i_output_node.h"
#include "temporal_map_3d_renderer.h"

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
    void setVideoPath(const std::string& path);
    std::string getVideoPath() const { return video_path_; }
    void setVideoFps(double fps);
    double getVideoFps() const { return video_fps_; }
    void setRender3DConfig(const Render3DConfig& config);
    const Render3DConfig& getRender3DConfig() const { return render3d_config_; }
    void close() override;

    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    struct VideoWriterState;

#ifdef WITH_OPENCV
    void render(const core::TemporalOccupancyPacket& packet);
#endif

    std::string output_dir_;
    std::string video_path_;
    double video_fps_ = 10.0;
    std::string window_name_ = "TemporalMap";
    bool show_window_ = false;
    int scale_ = 1;
    Render3DConfig render3d_config_;
    std::unique_ptr<VideoWriterState> video_state_;
    std::unique_ptr<VideoWriterState> video_state3d_;
    std::mutex mutex_;
};

}  // namespace nodes
}  // namespace lidar_core
