// src/nodes/mapping/temporal_occupancy/temporal_occupancy_map.h
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "lidar_core/messages/packet.h"
#include "nodes/mapping/storage/global_map_store.h"
#include "lidar_core/messages/temporal_map_types.hpp"

namespace lidar_core {
namespace nodes {

class TemporalOccupancyMap {
public:
    explicit TemporalOccupancyMap(const core::TemporalMapConfig& config = {});

    std::shared_ptr<const core::TemporalOccupancySnapshot> update(
        const core::OccupancyPacket& occupancy,
        const core::EgoPosePacket& pose,
        core::TemporalMapStats* stats = nullptr,
        const core::CameraColorObservation* camera = nullptr,
        const core::PointCloudPacket* cloud = nullptr);

    std::shared_ptr<const core::TemporalOccupancySnapshot> updateWithCameras(
        const core::OccupancyPacket& occupancy,
        const core::EgoPosePacket& pose,
        core::TemporalMapStats* stats,
        const std::vector<core::CameraColorObservation>& cameras,
        const core::PointCloudPacket* cloud = nullptr);

    void reset();
    void flush() { if (store_) store_->flush(); }

    const core::TemporalMapConfig& config() const { return config_; }
    bool initialized() const { return initialized_; }

    uint8_t classAtWorld(float wx, float wy, float wz) const;
    float confidenceAtWorld(float wx, float wy, float wz) const;

private:
    std::shared_ptr<const core::TemporalOccupancySnapshot> updateImpl(
        const core::OccupancyPacket& occupancy,
        const core::EgoPosePacket& pose,
        core::TemporalMapStats* stats,
        const std::vector<core::CameraColorObservation>& cameras,
        const core::PointCloudPacket* cloud = nullptr);

    size_t cellIndex(int x, int y, int z) const;
    bool worldToCell(float wx, float wy, float wz, int& ix, int& iy, int& iz) const;
    void initializeAtPose(const core::EgoPosePacket& pose);
    void recenterIfNeeded(float ego_x, float ego_y, float ego_z);
    void shiftCells(int dx, int dy, int dz);
    void applyDecaySweep(uint64_t time_ns,
                         core::TemporalOccupancySnapshot& snapshot,
                         core::TemporalMapStats& stats);

    core::TemporalMapConfig config_;
    std::unique_ptr<GlobalMapStore> store_;
    bool initialized_ = false;
    int width_ = 0;
    int height_ = 0;
    int depth_ = 0;
    float resolution_ = 0.2f;
    float origin_x_ = 0.0f;
    float origin_y_ = 0.0f;
    float origin_z_ = 0.0f;
    int packet_width_ = core::OccupancyPacket::kWidth;
    int packet_height_ = core::OccupancyPacket::kHeight;
    int packet_depth_ = core::OccupancyPacket::kDepth;
    float packet_voxel_size_ = core::OccupancyPacket::kVoxelSize;
    float packet_origin_x_ = core::OccupancyPacket::kOriginX;
    float packet_origin_y_ = core::OccupancyPacket::kOriginY;
    float packet_origin_z_ = core::OccupancyPacket::kOriginZ;
    std::vector<uint8_t> classes_;
    std::vector<float> confidence_;
    std::vector<uint64_t> last_update_ns_;
    std::vector<uint8_t> visible_classes_;
    std::vector<std::array<uint8_t, 3>> color_rgb_;
    std::vector<uint8_t> color_valid_;
    size_t map_occupied_count_ = 0;
    uint64_t last_time_ns_ = 0;
    uint64_t frame_counter_ = 0;
    int recenter_count_ = 0;
};

}  // namespace nodes
}  // namespace lidar_core
