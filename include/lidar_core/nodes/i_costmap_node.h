// include/lidar_core/nodes/i_costmap_node.h
#pragma once

#include "lidar_core/core/costmap_types.hpp"
#include "lidar_core/core/node.h"

namespace lidar_core {
namespace nodes {

// 代价地图节点接口
class ICostmapNode : public core::Node {
public:
    using core::Node::Node;

    // 设置代价地图配置
    virtual void setCostmapConfig(const core::CostmapConfig& config) = 0;
    virtual const core::CostmapConfig& getCostmapConfig() const = 0;
};

}  // namespace nodes
}  // namespace lidar_core
