// src/nodes/perception/detection/detection_infer_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "detection_infer_node.h"
#include "nodes/registry/register_node.h"
#include <cstring>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <iostream>

namespace lidar_core {
namespace nodes {

DetectionInferNode::DetectionInferNode() 
    : IInferNode("DetectionInferNode")
    , score_thresh_(0.1f)
    , nms_thresh_(0.01f) {
}

DetectionInferNode::~DetectionInferNode() {
    stop();
}

void DetectionInferNode::setParams(const nlohmann::json& params) {
    intensity_divisor_ = params.value("intensity_divisor", 1.f);
    rear_pass_ = params.value("rear_pass", false);
    if (!(std::isfinite(intensity_divisor_) && intensity_divisor_ >= 1))
        throw std::invalid_argument("invalid PointPillars intensity divisor");
}

bool DetectionInferNode::loadModel(const std::string& model_path) {
    model_path_ = model_path;
    
    // 创建引擎配置
    pipeline::EngineConfig config;
    config.model_path = model_path;
    config.score_thresh = score_thresh_;
    config.nms_thresh = nms_thresh_;
    config.async_mode = false;

    // 创建引擎
    engine_ = std::make_shared<pipeline::PointPillarsEngine>(config);
    if (!engine_->init()) {
        LOG_ERROR_FMT("[DetectionInferNode] Failed to init engine");
        return false;
    }

    LOG_INFO_FMT("[DetectionInferNode] Model loaded: {}", model_path);
    return true;
}

void DetectionInferNode::setModelParams(const std::string& model_path, 
                                        float score_thresh,
                                        float nms_thresh) {
    model_path_ = model_path;
    score_thresh_ = score_thresh;
    nms_thresh_ = nms_thresh;
}

std::string DetectionInferNode::getModelPath() const {
    return model_path_;
}

bool DetectionInferNode::start() {
    if (running_)
        return true;

    if (!engine_) {
        LOG_ERROR_FMT("[DetectionInferNode] Engine not initialized");
        return false;
    }

    running_ = true;
    LOG_INFO_FMT("[DetectionInferNode] Started");
    return true;
}

void DetectionInferNode::stop() {
    if (!running_)
        return;
    running_ = false;
    
    if (engine_) {
        engine_->shutdown();
    }
    LOG_INFO_FMT("[DetectionInferNode] Stopped");
}

void DetectionInferNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto cloud_packet = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
    if (!cloud_packet) {
        LOG_ERROR_FMT("[DetectionInferNode] Invalid packet type");
        return;
    }

    const auto start = std::chrono::steady_clock::now();
    // 转换点云数据
    pipeline::PointCloud cloud;
    cloud.frame_id = cloud_packet->frame_id;
    cloud.timestamp_ns = cloud_packet->timestamp_ns;
    cloud.points.resize(cloud_packet->points.size());
    static_assert(sizeof(pipeline::PointXYZI) == sizeof(core::PointXYZI),
                  "PointXYZI layout must match between namespaces");
    if (!cloud.points.empty())
        std::memcpy(cloud.points.data(), cloud_packet->points.data(),
                    cloud_packet->points.size() * sizeof(core::PointXYZI));

    // The KITTI checkpoint expects normalized intensity and x >= 0.
    // Transform only this branch's copy. Keep the original cloud for other nodes.
    if (intensity_divisor_ != 1)
        for (auto& p : cloud.points)
            p.intensity = std::clamp(p.intensity / intensity_divisor_, 0.f, 1.f);
    auto detections = engine_->detect(cloud);
    if (rear_pass_) {
        for (auto& p : cloud.points) {
            p.x = -p.x;
            p.y = -p.y;
        }
        for (auto d : engine_->detect(cloud)) {
            d.x = -d.x;
            d.y = -d.y;
            d.rt = std::remainder(d.rt + float(M_PI), 2.f * float(M_PI));
            detections.push_back(d);
        }
    }

    // 创建检测结果包
    auto det_packet = std::make_shared<core::DetectionPacket>();
    det_packet->source = core::DetectionPacket::Source::PointPillars;
    det_packet->frame_id = cloud_packet->frame_id;
    det_packet->timestamp_ns = cloud_packet->timestamp_ns;
    det_packet->dispatch_time = cloud_packet->dispatch_time;
    det_packet->detections.reserve(detections.size());
    det_packet->cloud_points = cloud_packet->points;  // 携带点云
    
    for (const auto& det : detections) {
        core::Detection detection;
        detection.x = det.x;
        detection.y = det.y;
        detection.z = det.z;
        detection.w = det.w;
        detection.l = det.l;
        detection.h = det.h;
        detection.rt = det.rt;
        detection.class_id = det.class_id;
        detection.score = det.score;
        detection.frame_id = det.frame_id;
        det_packet->detections.push_back(detection);
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    LOG_INFO_FMT("[PointPillars] frame={} passes={} boxes={} detect_ms={:.2f}",
                 cloud.frame_id, rear_pass_ ? 2 : 1, detections.size(), ms);
    broadcast(det_packet);
}

// 注册节点
REGISTER_NODE("detection_infer", DetectionInferNode)

} // namespace nodes
} // namespace lidar_core
