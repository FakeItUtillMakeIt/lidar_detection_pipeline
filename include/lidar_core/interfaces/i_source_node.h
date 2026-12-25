// include/lidar_core/interfaces/i_source_node.h
#pragma once

#include "lidar_core/core/node.h"
#include <chrono>
#include <string>

namespace lidar_core {
namespace nodes {

// A null packet indicates a transient empty poll or EOF, distinguished by atEnd().
class IPacketSource : public core::Node {
public:
    using core::Node::Node;
    virtual std::shared_ptr<core::BasePacket> readPacket() = 0;
    virtual bool atEnd() const { return false; }
};

// Adapter for the existing point cloud sources.
class ISourceNode : public IPacketSource {
public:
    using IPacketSource::IPacketSource;
    std::shared_ptr<core::BasePacket> readPacket() override {
        auto packet = std::make_shared<core::PointCloudPacket>();
        if (!readNext(packet))
            return nullptr;
        if (packet->dispatch_time == std::chrono::steady_clock::time_point{})
            packet->dispatch_time = std::chrono::steady_clock::now();
        return packet;
    }
    virtual bool readNext(std::shared_ptr<core::PointCloudPacket> packet) = 0;

    // 设置输入路径
    virtual void setInputPath(const std::string& path) = 0;

    // 设置输入类型
    virtual void setInputType(const std::string& type) = 0;

    // 获取输入路径
    virtual std::string getInputPath() const = 0;
};

} // namespace nodes
} // namespace lidar_core
