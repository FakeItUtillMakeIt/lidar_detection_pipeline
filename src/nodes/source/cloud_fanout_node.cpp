// src/nodes/source/cloud_fanout_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "cloud_fanout_node.h"
#include "manifest_time.h"
#include <fstream>

#include "nodes/registry/register_node.h"

namespace lidar_core {
namespace nodes {

CloudFanoutNode::CloudFanoutNode()
    : IInferNode("CloudFanoutNode") {}

CloudFanoutNode::~CloudFanoutNode() {
    stop();
}

void CloudFanoutNode::setParams(const nlohmann::json& params) {
    times_.clear();
    if (!params.contains("timestamp_manifest")) return;
    std::ifstream input(params.at("timestamp_manifest").get<std::string>());
    const auto root = nlohmann::json::parse(input);
    for (const auto& frame : root.at("frames")) {
        const auto& id = frame.at("frame_id");
        if (!id.is_number_unsigned() ||
            !times_.emplace(id.get<uint64_t>(), manifestTimeNs(frame.at("lidar_timestamp"))).second)
            throw std::runtime_error("invalid or duplicate LiDAR frame");
    }
    if (times_.empty()) throw std::runtime_error("empty LiDAR timestamp manifest");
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
    if (!times_.empty()) {
        const auto cloud = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
        if (cloud && cloud->source_clock_remapped) {
            if (!times_.count(cloud->source_frame_id))
                throw std::runtime_error("Missing camera manifest for recorded source frame");
        } else {
            const auto time = times_.at(packet->frame_id);
            if (packet->timestamp_ns && packet->timestamp_ns != time)
                throw std::runtime_error("LiDAR frame timestamp mismatch");
            packet->timestamp_ns = time;
        }
    }
    if (auto cloud=std::dynamic_pointer_cast<core::PointCloudPacket>(packet)) {
        cloud->replay = std::make_shared<core::PointCloudPacket::ReplaySlot>();
        if (cloud->dispatch_time == std::chrono::steady_clock::time_point{})
            cloud->dispatch_time=std::chrono::steady_clock::now();
    }
    broadcast(packet);
}

REGISTER_NODE("cloud_fanout", CloudFanoutNode)

}  // namespace nodes
}  // namespace lidar_core
