// src/nodes/planner/occupancy_costmap_node.h
#pragma once

#include "lidar_core/nodes/i_costmap_node.h"

namespace lidar_core {
namespace nodes {

class OccupancyCostmapNode : public ICostmapNode {
public:
    OccupancyCostmapNode();
    ~OccupancyCostmapNode() override;

    // ICostmapNode 接口
    void setCostmapConfig(const core::CostmapConfig& config) override;
    const core::CostmapConfig& getCostmapConfig() const override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    core::CostmapConfig config_;
};

}  // namespace nodes
}  // namespace lidar_core
