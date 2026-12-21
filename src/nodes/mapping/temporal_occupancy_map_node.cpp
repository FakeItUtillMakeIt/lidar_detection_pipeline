// src/nodes/mapping/temporal_occupancy_map_node.cpp
#include "temporal_occupancy_map_node.h"

#include <utility>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"
#include "node_factory.h"

namespace lidar_core {
namespace nodes {

TemporalOccupancyMapNode::TemporalOccupancyMapNode()
    : core::Node("TemporalOccupancyMapNode") {}

TemporalOccupancyMapNode::~TemporalOccupancyMapNode() {
    stop();
}

void TemporalOccupancyMapNode::setTemporalMapConfig(const core::TemporalMapConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
    if (config_.max_pending_frames <= 0) {
        config_.max_pending_frames = 8;
    }
    map_ = std::make_unique<TemporalOccupancyMap>(config_);
    pending_.clear();
    has_last_processed_ = false;
    last_processed_frame_ = 0;
}

bool TemporalOccupancyMapNode::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_) return true;
    if (config_.max_pending_frames <= 0) config_.max_pending_frames = 8;
    if (!map_) {
        map_ = std::make_unique<TemporalOccupancyMap>(config_);
    } else {
        map_->reset();
    }
    pending_.clear();
    has_last_processed_ = false;
    last_processed_frame_ = 0;
    running_ = true;
    LOG_INFO_FMT("[TemporalOccupancyMapNode] Started (map={}x{}x{}, res={})",
                 config_.map_width, config_.map_height, config_.map_depth,
                 config_.resolution);
    return true;
}

void TemporalOccupancyMapNode::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return;
    running_ = false;
    pending_.clear();
    LOG_INFO_FMT("[TemporalOccupancyMapNode] Stopped");
}

void TemporalOccupancyMapNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) {
        LOG_ERROR_FMT("[TemporalOccupancyMapNode] Null packet");
        return;
    }
    std::vector<std::shared_ptr<core::BasePacket>> outputs;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_ || !map_) {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] Node not started; dropping packet");
            return;
        }

        if (auto occ = std::dynamic_pointer_cast<core::OccupancyPacket>(packet)) {
            const uint64_t fid = occ->frame_id;
            if (has_last_processed_ && fid <= last_processed_frame_) {
                return;
            }
            if (pending_.find(fid) == pending_.end() &&
                static_cast<int>(pending_.size()) >= config_.max_pending_frames) {
                const uint64_t dropped = pending_.begin()->first;
                pending_.erase(pending_.begin());
                LOG_WARN_FMT("[TemporalOccupancyMapNode] Pending overflow; dropped frame {}",
                             dropped);
            }
            pending_[fid].occupancy = occ;
        } else if (auto pose = std::dynamic_pointer_cast<core::EgoPosePacket>(packet)) {
            const uint64_t fid = pose->frame_id;
            if (has_last_processed_ && fid <= last_processed_frame_) {
                return;
            }
            if (pending_.find(fid) == pending_.end() &&
                static_cast<int>(pending_.size()) >= config_.max_pending_frames) {
                const uint64_t dropped = pending_.begin()->first;
                pending_.erase(pending_.begin());
                LOG_WARN_FMT("[TemporalOccupancyMapNode] Pending overflow; dropped frame {}",
                             dropped);
            }
            auto& entry = pending_[fid];
            entry.pose = *pose;
            entry.has_pose = true;
        } else {
            LOG_ERROR_FMT("[TemporalOccupancyMapNode] Invalid packet type");
            return;
        }

        auto it = pending_.begin();
        while (it != pending_.end()) {
            if (!it->second.occupancy || !it->second.has_pose) {
                ++it;
                continue;
            }
            const uint64_t fid = it->first;
            auto occupancy = it->second.occupancy;
            core::EgoPosePacket pose = it->second.pose;
            it = pending_.erase(it);

            if (has_last_processed_ && fid <= last_processed_frame_) {
                continue;
            }
            has_last_processed_ = true;
            last_processed_frame_ = fid;

            core::TemporalMapStats stats;
            auto snapshot = map_->update(*occupancy, pose, &stats);
            if (!snapshot) {
                LOG_WARN_FMT("[TemporalOccupancyMapNode] Skipping frame {} (invalid input)",
                             fid);
                continue;
            }

            auto out = std::make_shared<core::TemporalOccupancyPacket>();
            out->frame_id = fid;
            out->timestamp_ns = occupancy->timestamp_ns;
            out->snapshot = snapshot;
            out->ego_x = pose.transform[3];
            out->ego_y = pose.transform[7];
            out->ego_z = pose.transform[11];
            out->ego_yaw = core::yawFromTransform(pose.transform);
            out->pose_source = pose.source;

            LOG_INFO_FMT(
                "[TemporalOccupancyMapNode] frame_id={} pose_source={} degraded={} "
                "reset_map={} ego_x={:.3f} ego_y={:.3f} ego_z={:.3f} "
                "observed_occupied={} observed_empty={} map_occupied={} "
                "retained_occupied={} recenter_count={} update_ms={:.2f}",
                fid, pose.source == core::PoseSource::External ? "external" : "lidar_odometry",
                pose.degraded ? 1 : 0, pose.reset_map ? 1 : 0, out->ego_x, out->ego_y,
                out->ego_z, stats.observed_occupied, stats.observed_empty,
                stats.map_occupied, stats.retained_occupied, stats.recenter_count,
                stats.update_ms);
            outputs.push_back(out);
        }
    }

    for (auto& out : outputs) {
        broadcast(out);
    }
}

REGISTER_NODE("temporal_occupancy_map", TemporalOccupancyMapNode)

}  // namespace nodes
}  // namespace lidar_core
