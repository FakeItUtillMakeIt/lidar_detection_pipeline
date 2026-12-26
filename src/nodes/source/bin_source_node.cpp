// src/nodes/source/bin_source_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "bin_source_node.h"
#include "bin_reader.hpp"
#include "nodes/registry/register_node.h"
#include <chrono>
#include <thread>
#include <iostream>

namespace lidar_core {
namespace nodes {

BinSourceNode::BinSourceNode() : ISourceNode("BinSourceNode") {
}

BinSourceNode::~BinSourceNode() {
    stop();
}

void BinSourceNode::setInputPath(const std::string& path) {
    input_path_ = path;
}

void BinSourceNode::setInputType(const std::string& type) {
    input_type_ = type;
}

std::string BinSourceNode::getInputPath() const {
    return input_path_;
}

bool BinSourceNode::start() {
    if (running_)
        return true;

    // 创建读取器配置
    pipeline::ReaderConfig config;
    config.input_path = input_path_;
    
    if (input_type_ == "velodyne") {
        config.type = pipeline::ReaderType::VELODYNE_UDP;
    } else if (input_type_ == "raw_udp") {
        config.type = pipeline::ReaderType::RAW_UDP;
    } else {
        config.type = pipeline::ReaderType::BIN_FILE;
    }

    // 创建读取器
    reader_ = pipeline::createReader(config);
    if (!reader_ || !reader_->open()) {
        LOG_ERROR_FMT("[BinSourceNode] Failed to open input: {}", input_path_);
        return false;
    }

    next_dispatch_={};
    running_ = true;
    LOG_INFO_FMT("[BinSourceNode] Started, input: {}", input_path_);
    return true;
}

void BinSourceNode::stop() {
    if (!running_)
        return;
    running_ = false;
    
    if (reader_) {
        reader_->close();
    }
    LOG_INFO_FMT("[BinSourceNode] Stopped");
}

void BinSourceNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    // 源节点不接收外部数据，由外部调用readNext
}

bool BinSourceNode::atEnd() const {
    auto file=dynamic_cast<const pipeline::BinFileReader*>(reader_.get());
    return file && file->atEnd();
}

bool BinSourceNode::readNext(std::shared_ptr<core::PointCloudPacket> packet) {
    if (!reader_ || !packet)
        return false;

    pipeline::PointCloud cloud;
    if (!reader_->read(cloud))
        return false;

    if (replay_period_.count()) {
        const auto now=std::chrono::steady_clock::now();
        if (now>=next_dispatch_+replay_period_) next_dispatch_=now;
        std::this_thread::sleep_until(next_dispatch_);
        next_dispatch_+=replay_period_;
    }
    // 转换数据
    packet->frame_id = cloud.frame_id;
    packet->timestamp_ns = cloud.timestamp_ns;
    if (!packet->timestamp_ns && input_type_ == "raw_udp")
        packet->timestamp_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    packet->points.reserve(cloud.points.size());
    
    for (const auto& pt : cloud.points) {
        core::PointXYZI point;
        point.x = pt.x;
        point.y = pt.y;
        point.z = pt.z;
        point.intensity = pt.intensity;
        packet->points.push_back(point);
    }

    return true;
}

void BinSourceNode::setReplayRate(double hz) {
    if (hz!=0 && (!(hz>=1 && hz<=120) || input_type_!="bin"))
        throw std::invalid_argument("replay_hz requires bin input and 1..120 Hz");
    replay_period_=std::chrono::nanoseconds(hz?int64_t(1.e9/hz):0);
}

void configureNode(BinSourceNode& node,const nlohmann::json& params) {
    configureNode(static_cast<ISourceNode&>(node),params);
    node.setReplayRate(params.value("replay_hz",0.));
}

// 注册节点
REGISTER_NODE("bin_source", BinSourceNode)

} // namespace nodes
} // namespace lidar_core
