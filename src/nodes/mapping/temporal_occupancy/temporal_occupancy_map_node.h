// src/nodes/mapping/temporal_occupancy/temporal_occupancy_map_node.h
#pragma once

#include <cstdint>
#include <map>
#include <future>
#include <memory>
#include <mutex>

#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "temporal_occupancy_map.h"

namespace lidar_core {
namespace nodes {

class CameraColorProjector;
class MultiCameraColorProjector;

class TemporalOccupancyMapNode : public core::Node {
public:
    TemporalOccupancyMapNode();
    ~TemporalOccupancyMapNode() override;

    void setTemporalMapConfig(const core::TemporalMapConfig& config);
    const core::TemporalMapConfig& getTemporalMapConfig() const { return config_; }

    bool start() override;
    void stop() override;
    bool keepOpen() const override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    struct PendingFrame {
        std::shared_ptr<core::OccupancyPacket> occupancy;
        std::shared_ptr<const core::PointCloudPacket> cloud;
        bool has_pose = false;
        core::EgoPosePacket pose;
    };

    core::TemporalMapConfig config_;
    std::unique_ptr<TemporalOccupancyMap> map_;
    std::unique_ptr<CameraColorProjector> camera_projector_;
    std::unique_ptr<MultiCameraColorProjector> multi_camera_projector_;
    std::map<uint64_t, PendingFrame> pending_;
    bool has_last_processed_ = false;
    uint64_t last_processed_frame_ = 0;
    std::shared_ptr<core::TemporalOccupancyPacket> integrate(const PendingFrame& frame);
    mutable std::mutex mutex_;
    mutable std::future<void> worker_;
};

}  // namespace nodes
}  // namespace lidar_core
