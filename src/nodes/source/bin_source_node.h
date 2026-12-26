// src/nodes/source/bin_source_node.h
#pragma once

#include "lidar_core/interfaces/i_source_node.h"
#include "reader.hpp"
#include <memory>

namespace lidar_core {
namespace nodes {

class BinSourceNode : public ISourceNode {
public:
    BinSourceNode();
    ~BinSourceNode() override;

    // ISourceNode 接口
    void setReplayRate(double hz);
    void setInputPath(const std::string& path) override;
    void setInputType(const std::string& type) override;
    std::string getInputPath() const override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

    bool atEnd() const override;

    // 读取下一帧数据
    bool readNext(std::shared_ptr<core::PointCloudPacket> packet) override;

private:
    std::chrono::steady_clock::duration replay_period_{};
    std::chrono::steady_clock::time_point next_dispatch_{};
    std::string input_path_;
    std::string input_type_;
    std::shared_ptr<pipeline::PointCloudReader> reader_;
};

} // namespace nodes
} // namespace lidar_core
