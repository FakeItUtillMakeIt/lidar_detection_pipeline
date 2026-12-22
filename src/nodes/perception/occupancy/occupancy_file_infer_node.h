// src/nodes/perception/occupancy/occupancy_file_infer_node.h
#pragma once

#include "lidar_core/interfaces/i_infer_node.h"

#include <string>

namespace lidar_core {
namespace nodes {

// Offline evaluation source: replays precomputed occupancy grids
// (256x256x32 uint8, x/y/z C-order) per frame_id instead of running SSC-RS.
// The incoming PointCloudPacket is used only for frame_id/timestamp sync.
class OccupancyFileInferNode : public IInferNode {
public:
    OccupancyFileInferNode();
    ~OccupancyFileInferNode() override;

    void setParams(const nlohmann::json& params) override;
    bool loadModel(const std::string& model_path) override;
    void setModelParams(const std::string& model_path,
                        float score_thresh = 0.1f,
                        float nms_thresh = 0.01f) override;
    std::string getModelPath() const override;

    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    std::string occupancy_dir_;
    std::string file_pattern_ = "%06llu.bin";
    std::string grid_file_ = "grid.json";
    int grid_width_ = core::OccupancyPacket::kWidth;
    int grid_height_ = core::OccupancyPacket::kHeight;
    int grid_depth_ = core::OccupancyPacket::kDepth;
    float grid_voxel_size_ = core::OccupancyPacket::kVoxelSize;
    float grid_origin_x_ = core::OccupancyPacket::kOriginX;
    float grid_origin_y_ = core::OccupancyPacket::kOriginY;
    float grid_origin_z_ = core::OccupancyPacket::kOriginZ;
    std::string model_path_;
    bool params_valid_ = false;
    bool loaded_ = false;
};

}  // namespace nodes
}  // namespace lidar_core
