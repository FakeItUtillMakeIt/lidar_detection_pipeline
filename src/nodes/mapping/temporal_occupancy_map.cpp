// src/nodes/mapping/temporal_occupancy_map.cpp
#include "temporal_occupancy_map.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "3rd_party/log_mgr/log_mgr.h"

namespace lidar_core {
namespace nodes {

namespace {
constexpr float kZOriginOffset = -core::OccupancyPacket::kOriginZ;  // 2.0 m
}

TemporalOccupancyMap::TemporalOccupancyMap(const core::TemporalMapConfig& config)
    : config_(config) {
    if (!std::isfinite(config_.resolution) || config_.resolution <= 0.0f) {
        config_.resolution = 0.2f;
    }
    if (config_.map_width <= 0) config_.map_width = 640;
    if (config_.map_height <= 0) config_.map_height = 640;
    if (config_.map_depth <= 0) config_.map_depth = 32;
    if (config_.recenter_threshold_cells < 0) config_.recenter_threshold_cells = 0;
    if (config_.z_recenter_threshold_cells < 0) config_.z_recenter_threshold_cells = 0;
    config_.hit_alpha = std::clamp(config_.hit_alpha, 0.0f, 1.0f);
    config_.conflict_alpha = std::clamp(config_.conflict_alpha, 0.0f, 1.0f);
    config_.miss_alpha = std::clamp(config_.miss_alpha, 0.0f, 1.0f);
    config_.occupied_threshold = std::clamp(config_.occupied_threshold, 0.0f, 1.0f);
    config_.min_confidence = std::clamp(config_.min_confidence, 0.0f, 1.0f);
}

void TemporalOccupancyMap::reset() {
    initialized_ = false;
    classes_.clear();
    confidence_.clear();
    last_update_ns_.clear();
    origin_x_ = 0.0f;
    origin_y_ = 0.0f;
    origin_z_ = 0.0f;
    last_time_ns_ = 0;
    frame_counter_ = 0;
    recenter_count_ = 0;
}

void TemporalOccupancyMap::initializeAtPose(const core::EgoPosePacket& pose) {
    width_ = config_.map_width;
    height_ = config_.map_height;
    depth_ = config_.map_depth;
    resolution_ = config_.resolution;
    const float ego_x = pose.transform[3];
    const float ego_y = pose.transform[7];
    const float ego_z = pose.transform[11];
    origin_x_ = ego_x - static_cast<float>(width_) * resolution_ * 0.5f;
    origin_y_ = ego_y - static_cast<float>(height_) * resolution_ * 0.5f;
    origin_z_ = ego_z - kZOriginOffset;
    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(height_) *
                         static_cast<size_t>(depth_);
    classes_.assign(total, 0);
    confidence_.assign(total, 0.0f);
    last_update_ns_.assign(total, 0);
    initialized_ = true;
    last_time_ns_ = 0;
    frame_counter_ = 0;
    recenter_count_ = 0;
}

size_t TemporalOccupancyMap::cellIndex(int x, int y, int z) const {
    return (static_cast<size_t>(x) * static_cast<size_t>(height_) +
            static_cast<size_t>(y)) * static_cast<size_t>(depth_) +
           static_cast<size_t>(z);
}

bool TemporalOccupancyMap::worldToCell(float wx, float wy, float wz,
                                       int& ix, int& iy, int& iz) const {
    if (!initialized_) return false;
    const float fx = std::floor((wx - origin_x_) / resolution_);
    const float fy = std::floor((wy - origin_y_) / resolution_);
    const float fz = std::floor((wz - origin_z_) / resolution_);
    if (!(fx >= 0.0f) || fx >= static_cast<float>(width_) ||
        !(fy >= 0.0f) || fy >= static_cast<float>(height_) ||
        !(fz >= 0.0f) || fz >= static_cast<float>(depth_)) {
        return false;
    }
    ix = static_cast<int>(fx);
    iy = static_cast<int>(fy);
    iz = static_cast<int>(fz);
    return true;
}

void TemporalOccupancyMap::shiftCells(int dx, int dy, int dz) {
    if (!initialized_ || (dx == 0 && dy == 0 && dz == 0)) return;
    const size_t total = classes_.size();
    std::vector<uint8_t> new_classes(total, 0);
    std::vector<float> new_confidence(total, 0.0f);
    std::vector<uint64_t> new_last(total, 0);
    for (int x = 0; x < width_; ++x) {
        const int nx = x - dx;
        if (nx < 0 || nx >= width_) continue;
        for (int y = 0; y < height_; ++y) {
            const int ny = y - dy;
            if (ny < 0 || ny >= height_) continue;
            for (int z = 0; z < depth_; ++z) {
                const int nz = z - dz;
                if (nz < 0 || nz >= depth_) continue;
                const size_t old_idx = cellIndex(x, y, z);
                if (classes_[old_idx] == 0 && confidence_[old_idx] == 0.0f) continue;
                const size_t new_idx = cellIndex(nx, ny, nz);
                new_classes[new_idx] = classes_[old_idx];
                new_confidence[new_idx] = confidence_[old_idx];
                new_last[new_idx] = last_update_ns_[old_idx];
            }
        }
    }
    classes_.swap(new_classes);
    confidence_.swap(new_confidence);
    last_update_ns_.swap(new_last);
}

void TemporalOccupancyMap::recenterIfNeeded(float ego_x, float ego_y, float ego_z) {
    const float threshold_xy = static_cast<float>(config_.recenter_threshold_cells) * resolution_;
    const float center_x = origin_x_ + static_cast<float>(width_) * resolution_ * 0.5f;
    const float center_y = origin_y_ + static_cast<float>(height_) * resolution_ * 0.5f;
    const float offset_x = ego_x - center_x;
    const float offset_y = ego_y - center_y;
    int shift_x = 0;
    int shift_y = 0;
    if (std::fabs(offset_x) > threshold_xy) {
        shift_x = static_cast<int>(std::lround(offset_x / resolution_));
    }
    if (std::fabs(offset_y) > threshold_xy) {
        shift_y = static_cast<int>(std::lround(offset_y / resolution_));
    }
    if (shift_x != 0 || shift_y != 0) {
        shiftCells(shift_x, shift_y, 0);
        origin_x_ += static_cast<float>(shift_x) * resolution_;
        origin_y_ += static_cast<float>(shift_y) * resolution_;
        recenter_count_++;
    }

    const float deviation_z = std::fabs(ego_z - origin_z_ - kZOriginOffset);
    const float threshold_z =
        static_cast<float>(config_.z_recenter_threshold_cells) * resolution_;
    if (deviation_z > threshold_z) {
        const float target_origin_z = ego_z - kZOriginOffset;
        const int shift_z =
            static_cast<int>(std::lround((target_origin_z - origin_z_) / resolution_));
        if (shift_z != 0) {
            shiftCells(0, 0, shift_z);
            origin_z_ += static_cast<float>(shift_z) * resolution_;
            recenter_count_++;
        }
    }
}

void TemporalOccupancyMap::applyDecaySweep(
    uint64_t time_ns, core::TemporalOccupancySnapshot& snapshot,
    core::TemporalMapStats& stats) {
    if (config_.decay_half_life_s <= 0.0f) return;
    const size_t total = classes_.size();
    for (size_t idx = 0; idx < total; ++idx) {
        if (classes_[idx] == 0) continue;
        const uint64_t last = last_update_ns_[idx];
        float conf = confidence_[idx];
        bool was_visible = conf >= config_.occupied_threshold;
        bool was_retained = false;
        if (last != 0 && time_ns > last) {
            const double dt = static_cast<double>(time_ns - last) * 1e-9;
            conf *= static_cast<float>(std::pow(0.5, dt / config_.decay_half_life_s));
            if (conf < config_.min_confidence) {
                classes_[idx] = 0;
                confidence_[idx] = 0.0f;
            } else {
                confidence_[idx] = conf;
            }
        }
        if (was_visible && snapshot.classes[idx] != 0 && last < time_ns) {
            was_retained = true;
        }
        last_update_ns_[idx] = time_ns;
        const bool visible = classes_[idx] != 0 &&
                             confidence_[idx] >= config_.occupied_threshold;
        if (!visible && snapshot.classes[idx] != 0) {
            snapshot.classes[idx] = 0;
            if (stats.map_occupied > 0) stats.map_occupied--;
            if (was_retained && stats.retained_occupied > 0) stats.retained_occupied--;
        }
    }
}

std::shared_ptr<const core::TemporalOccupancySnapshot> TemporalOccupancyMap::update(
    const core::OccupancyPacket& occupancy, const core::EgoPosePacket& pose,
    core::TemporalMapStats* stats) {
    const auto start_time = std::chrono::steady_clock::now();
    core::TemporalMapStats local_stats;
    core::TemporalMapStats& out_stats = stats ? *stats : local_stats;
    out_stats = core::TemporalMapStats{};

    const size_t required =
        static_cast<size_t>(core::OccupancyPacket::kWidth) *
        core::OccupancyPacket::kHeight * core::OccupancyPacket::kDepth;
    if (occupancy.classes.size() != required) {
        LOG_WARN_FMT("[TemporalOccupancyMap] Invalid occupancy size: {} (expected {})",
                     occupancy.classes.size(), required);
        return nullptr;
    }
    if (!pose.valid) {
        LOG_WARN_FMT("[TemporalOccupancyMap] Invalid pose packet (frame_id={})",
                     occupancy.frame_id);
        return nullptr;
    }
    if (!core::isFiniteTransform(pose.transform)) {
        LOG_WARN_FMT("[TemporalOccupancyMap] Non-finite pose transform (frame_id={})",
                     occupancy.frame_id);
        return nullptr;
    }
    if (pose.reset_map) {
        reset();
    }
    if (!initialized_) {
        initializeAtPose(pose);
    }

    const uint64_t nominal_ns = static_cast<uint64_t>(
        std::max(0.001, static_cast<double>(config_.nominal_frame_dt_s)) * 1e9);
    uint64_t time_ns = occupancy.timestamp_ns;
    if (time_ns == 0 || (last_time_ns_ > 0 && time_ns <= last_time_ns_)) {
        time_ns = (last_time_ns_ == 0) ? nominal_ns : last_time_ns_ + nominal_ns;
    }
    last_time_ns_ = time_ns;
    frame_counter_++;

    const float ego_x = pose.transform[3];
    const float ego_y = pose.transform[7];
    const float ego_z = pose.transform[11];
    recenterIfNeeded(ego_x, ego_y, ego_z);

    const float* R = pose.transform.data();
    const float tx = pose.transform[3];
    const float ty = pose.transform[7];
    const float tz = pose.transform[11];
    constexpr int kW = core::OccupancyPacket::kWidth;
    constexpr int kH = core::OccupancyPacket::kHeight;
    constexpr int kD = core::OccupancyPacket::kDepth;
    constexpr float kVoxel = core::OccupancyPacket::kVoxelSize;
    const float lx0 = core::OccupancyPacket::kOriginX;
    const float ly0 = core::OccupancyPacket::kOriginY;
    const float lz0 = core::OccupancyPacket::kOriginZ;

    for (int x = 0; x < kW; ++x) {
        const float plx = lx0 + (static_cast<float>(x) + 0.5f) * kVoxel;
        for (int y = 0; y < kH; ++y) {
            const float ply = ly0 + (static_cast<float>(y) + 0.5f) * kVoxel;
            const float r0x_plus_r1y = R[0] * plx + R[1] * ply;
            const float r4x_plus_r5y = R[4] * plx + R[5] * ply;
            const float r8x_plus_r9y = R[8] * plx + R[9] * ply;
            const size_t row_base = (static_cast<size_t>(x) * kH +
                                     static_cast<size_t>(y)) * kD;
            for (int z = 0; z < kD; ++z) {
                const float plz = lz0 + (static_cast<float>(z) + 0.5f) * kVoxel;
                const float pwx = r0x_plus_r1y + R[2] * plz + tx;
                const float pwy = r4x_plus_r5y + R[6] * plz + ty;
                const float pwz = r8x_plus_r9y + R[10] * plz + tz;
                int mx, my, mz;
                if (!worldToCell(pwx, pwy, pwz, mx, my, mz)) continue;

                const uint8_t c = occupancy.classes[row_base + static_cast<size_t>(z)];
                if (c != 0) {
                    out_stats.observed_occupied++;
                } else {
                    out_stats.observed_empty++;
                    if (!config_.use_free_space_clearing) continue;
                }

                const size_t idx = cellIndex(mx, my, mz);
                uint8_t& cls = classes_[idx];
                float& conf = confidence_[idx];
                uint64_t& last = last_update_ns_[idx];

                if (last != 0 && time_ns > last && config_.decay_half_life_s > 0.0f) {
                    const double dt = static_cast<double>(time_ns - last) * 1e-9;
                    conf *= static_cast<float>(
                        std::pow(0.5, dt / config_.decay_half_life_s));
                    if (conf < config_.min_confidence) {
                        cls = 0;
                        conf = 0.0f;
                    }
                }

                if (c != 0) {
                    if (cls == 0 || conf <= 0.0f) {
                        cls = c;
                        conf = config_.hit_alpha;
                    } else if (cls == c) {
                        conf = conf + (1.0f - conf) * config_.hit_alpha;
                    } else {
                        conf -= config_.conflict_alpha;
                        if (conf <= 0.0f) {
                            cls = c;
                            conf = config_.hit_alpha;
                        }
                    }
                    conf = std::clamp(conf, 0.0f, 1.0f);
                } else if (cls != 0) {
                    conf = std::max(0.0f, conf - config_.miss_alpha);
                    if (conf <= 0.0f) {
                        cls = 0;
                        conf = 0.0f;
                    }
                }
                last = time_ns;
            }
        }
    }

    auto snapshot = std::make_shared<core::TemporalOccupancySnapshot>();
    snapshot->width = width_;
    snapshot->height = height_;
    snapshot->depth = depth_;
    snapshot->resolution = resolution_;
    snapshot->origin_x = origin_x_;
    snapshot->origin_y = origin_y_;
    snapshot->origin_z = origin_z_;
    snapshot->classes.assign(classes_.size(), 0);
    for (size_t idx = 0; idx < classes_.size(); ++idx) {
        if (classes_[idx] != 0 && confidence_[idx] >= config_.occupied_threshold) {
            snapshot->classes[idx] = classes_[idx];
            out_stats.map_occupied++;
            if (last_update_ns_[idx] < time_ns) {
                out_stats.retained_occupied++;
            }
        }
    }

    if (config_.decay_sweep_interval_frames > 0 &&
        frame_counter_ % static_cast<uint64_t>(config_.decay_sweep_interval_frames) == 0) {
        applyDecaySweep(time_ns, *snapshot, out_stats);
    }

    const auto end_time = std::chrono::steady_clock::now();
    out_stats.update_ms =
        std::chrono::duration<float, std::milli>(end_time - start_time).count();
    out_stats.recenter_count = recenter_count_;
    return snapshot;
}

uint8_t TemporalOccupancyMap::classAtWorld(float wx, float wy, float wz) const {
    int ix, iy, iz;
    if (!worldToCell(wx, wy, wz, ix, iy, iz)) return 0;
    const size_t idx = cellIndex(ix, iy, iz);
    if (classes_[idx] == 0) return 0;
    if (confidence_[idx] < config_.occupied_threshold) return 0;
    return classes_[idx];
}

float TemporalOccupancyMap::confidenceAtWorld(float wx, float wy, float wz) const {
    int ix, iy, iz;
    if (!worldToCell(wx, wy, wz, ix, iy, iz)) return 0.0f;
    const size_t idx = cellIndex(ix, iy, iz);
    if (classes_[idx] == 0) return 0.0f;
    return confidence_[idx];
}

}  // namespace nodes
}  // namespace lidar_core
