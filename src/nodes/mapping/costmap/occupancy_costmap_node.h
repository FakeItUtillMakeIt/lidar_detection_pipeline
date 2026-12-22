// src/nodes/mapping/costmap/occupancy_costmap_node.h
#pragma once

#include "lidar_core/interfaces/i_costmap_node.h"

namespace lidar_core {
namespace nodes {

class OccupancyCostmapNode : public ICostmapNode {
public:
    OccupancyCostmapNode();
    ~OccupancyCostmapNode() override;

    // ICostmapNode 接口
    void setCostmapConfig(const core::CostmapConfig& config) override;
    const core::CostmapConfig& getCostmapConfig() const override;
    void setOutputDir(const std::string& dir) override;
    std::string getOutputDir() const override;

    // Node 接口
    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    void saveCostmapImage(const core::CostmapPacket& costmap) const;

    core::CostmapConfig config_;
    std::string output_dir_;
};

}  // namespace nodes
}  // namespace lidar_core
