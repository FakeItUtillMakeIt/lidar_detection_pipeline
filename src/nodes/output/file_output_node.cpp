// src/nodes/output/file_output_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "file_output_node.h"
#include "nodes/registry/register_node.h"
#include <iostream>

namespace lidar_core {
namespace nodes {

FileOutputNode::FileOutputNode() : IOutputNode("FileOutputNode") {
}

FileOutputNode::~FileOutputNode() {
    close();
}

void FileOutputNode::setOutputDir(const std::string& dir) {
    output_dir_ = dir;
}

void FileOutputNode::setOutputType(const std::string& type) {
    output_type_ = type;
}

std::string FileOutputNode::getOutputDir() const {
    return output_dir_;
}

void FileOutputNode::close() {
    if (output_) {
        output_->close();
        output_.reset();
    }
}

bool FileOutputNode::start() {
    if (running_)
        return true;

    // 创建输出配置
    pipeline::OutputConfig config;
    config.type = pipeline::OutputType::FILE;
    config.output_dir = output_dir_;

    // 创建输出
    output_ = pipeline::createOutput(config);
    if (!output_) {
        LOG_ERROR_FMT("[FileOutputNode] Failed to create output");
        return false;
    }

    running_ = true;
    LOG_INFO_FMT("[FileOutputNode] Started, output dir: {}", output_dir_);
    return true;
}

void FileOutputNode::stop() {
    if (!running_)
        return;
    running_ = false;
    close();
    LOG_INFO_FMT("[FileOutputNode] Stopped");
}

void FileOutputNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto det_packet = std::dynamic_pointer_cast<core::DetectionPacket>(packet);
    if (!det_packet) {
        LOG_ERROR_FMT("[FileOutputNode] Invalid packet type");
        return;
    }

    if (!output_) {
        LOG_ERROR_FMT("[FileOutputNode] Output not initialized");
        return;
    }

    // 转换检测结果
    std::vector<pipeline::Detection> detections;
    for (const auto& det : det_packet->detections) {
        pipeline::Detection detection;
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
        detection.track_id = det.track_id;
        detection.track_age = det.track_age;
        detection.vx = det.vx;
        detection.vy = det.vy;
        detection.speed = det.speed;
        detection.heading = det.heading;
        detections.push_back(detection);
    }

    // 写入文件
    output_->write(detections, det_packet->frame_id);
}

// 注册节点
REGISTER_NODE("file_output", FileOutputNode)

} // namespace nodes
} // namespace lidar_core
