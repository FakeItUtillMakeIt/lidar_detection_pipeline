// src/nodes/perception/occupancy/occupancy_infer_node.h
#pragma once

#include "lidar_core/interfaces/i_infer_node.h"
#include "nodes/perception/occupancy/sscrs/sscrs_engine.hpp"

#include <memory>
#include <string>

namespace lidar_core {
namespace nodes {

class OccupancyInferNode : public IInferNode {
public:
    OccupancyInferNode();
    ~OccupancyInferNode() override;

    // IInferNode 接口
    void setParams(const nlohmann::json& params) override;
    bool loadModel(const std::string& model_path) override;
    void setModelParams(const std::string& model_path,
                        float score_thresh = 0.1f,
                        float nms_thresh = 0.01f) override;
    std::string getModelPath() const override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    std::string model_path_;
    std::string weights_path_;
    bool params_valid_ = false;
    std::shared_ptr<sscrs::SscRsEngine> engine_;
};

} // namespace nodes
} // namespace lidar_core
