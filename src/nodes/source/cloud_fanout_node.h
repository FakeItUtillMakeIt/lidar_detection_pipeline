// src/nodes/source/cloud_fanout_node.h
#pragma once

#include "lidar_core/interfaces/i_infer_node.h"

#include <string>
#include <map>

namespace lidar_core {
namespace nodes {

// 点云扇出节点：将上游 PointCloudPacket 原样广播给多个下游分支。
class CloudFanoutNode : public IInferNode {
public:
    CloudFanoutNode();
    ~CloudFanoutNode() override;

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
    std::map<uint64_t, uint64_t> times_;
};

}  // namespace nodes
}  // namespace lidar_core
