// src/nodes/perception/occupancy/occupancy_infer_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "occupancy_infer_node.h"
#include "nodes/registry/register_node.h"

namespace lidar_core {
namespace nodes {

OccupancyInferNode::OccupancyInferNode()
    : IInferNode("OccupancyInferNode") {}

OccupancyInferNode::~OccupancyInferNode() {
    stop();
}

void OccupancyInferNode::setParams(const nlohmann::json& params) {
    weights_path_.clear();
    params_valid_ = false;
    if (params.is_object() && params.contains("weights_path") &&
        params["weights_path"].is_string()) {
        weights_path_ = params["weights_path"].get<std::string>();
    }
    if (weights_path_.empty()) {
        LOG_ERROR_FMT("[OccupancyInferNode] Missing or empty 'weights_path' param");
        return;
    }
    params_valid_ = true;
}

bool OccupancyInferNode::loadModel(const std::string& model_path) {
    model_path_ = model_path;
    if (!params_valid_ || weights_path_.empty()) {
        LOG_ERROR_FMT("[OccupancyInferNode] Cannot load model: weights_path not set");
        return false;
    }
    if (model_path_.empty()) {
        LOG_ERROR_FMT("[OccupancyInferNode] Cannot load model: model_path is empty");
        return false;
    }

    sscrs::SscRsConfig config;
    config.dense_engine_path = model_path_;
    config.weights_path = weights_path_;

    auto engine = std::make_shared<sscrs::SscRsEngine>(config);
    if (!engine->init()) {
        LOG_ERROR_FMT("[OccupancyInferNode] Failed to init SSC-RS engine (engine={}, weights={})",
                      model_path_, weights_path_);
        return false;
    }
    engine_ = std::move(engine);
    LOG_INFO_FMT("[OccupancyInferNode] Model loaded: {} (weights: {})",
                 model_path_, weights_path_);
    return true;
}

void OccupancyInferNode::setModelParams(const std::string& model_path,
                                        float score_thresh,
                                        float nms_thresh) {
    model_path_ = model_path;
    // SSC-RS 阈值由专用后处理/引擎参数决定，此处保留接口兼容性
    (void)score_thresh;
    (void)nms_thresh;
}

std::string OccupancyInferNode::getModelPath() const {
    return model_path_;
}

bool OccupancyInferNode::start() {
    if (running_) {
        return true;
    }
    if (!engine_) {
        LOG_ERROR_FMT("[OccupancyInferNode] Engine not initialized");
        return false;
    }
    running_ = true;
    LOG_INFO_FMT("[OccupancyInferNode] Started");
    return true;
}

void OccupancyInferNode::stop() {
    if (!running_) {
        return;
    }
    running_ = false;
    if (engine_) {
        engine_->shutdown();
    }
    LOG_INFO_FMT("[OccupancyInferNode] Stopped");
}

void OccupancyInferNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto cloud_packet = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
    if (!cloud_packet) {
        LOG_ERROR_FMT("[OccupancyInferNode] Invalid packet type");
        return;
    }
    if (!engine_) {
        LOG_ERROR_FMT("[OccupancyInferNode] Engine not initialized");
        return;
    }

    const core::PointXYZI* points_ptr =
        cloud_packet->points.empty() ? nullptr : cloud_packet->points.data();
    const int num_points = static_cast<int>(cloud_packet->points.size());

    auto out_packet = std::make_shared<core::OccupancyPacket>();
    if (!engine_->infer(points_ptr, num_points,
                        cloud_packet->frame_id, cloud_packet->timestamp_ns,
                        *out_packet, nullptr)) {
        LOG_ERROR_FMT("[OccupancyInferNode] Inference failed (frame_id={})",
                      cloud_packet->frame_id);
        return;
    }

    LOG_INFO_FMT("[OccupancyInferNode] Inferred frame_id={}, points={}, voxels={}",
                 cloud_packet->frame_id, num_points, out_packet->classes.size());
    out_packet->producer = core::OccupancyPacket::Producer::SscRs;
    broadcast(out_packet);
}

REGISTER_NODE("occupancy_infer", OccupancyInferNode)

} // namespace nodes
} // namespace lidar_core
