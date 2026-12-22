// src/nodes/source/cloud_fanout_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "cloud_fanout_node.h"

#include "nodes/registry/register_node.h"

namespace lidar_core {
namespace nodes {

CloudFanoutNode::CloudFanoutNode()
    : IInferNode("CloudFanoutNode") {}

CloudFanoutNode::~CloudFanoutNode() {
    stop();
}

bool CloudFanoutNode::loadModel(const std::string& model_path) {
    (void)model_path;
    return true;
}

void CloudFanoutNode::setModelParams(const std::string& model_path,
                                     float score_thresh,
                                     float nms_thresh) {
    (void)model_path;
    (void)score_thresh;
    (void)nms_thresh;
}

std::string CloudFanoutNode::getModelPath() const {
    return "";
}

bool CloudFanoutNode::start() {
    if (running_) {
        return true;
    }
    running_ = true;
    LOG_INFO_FMT("[CloudFanoutNode] Started");
    return true;
}

void CloudFanoutNode::stop() {
    if (!running_) {
        return;
    }
    running_ = false;
    LOG_INFO_FMT("[CloudFanoutNode] Stopped");
}

void CloudFanoutNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) {
        LOG_ERROR_FMT("[CloudFanoutNode] Null packet");
        return;
    }
    broadcast(packet);
}

REGISTER_NODE("cloud_fanout", CloudFanoutNode)

}  // namespace nodes
}  // namespace lidar_core
