// src/nodes/mapping/temporal_occupancy/temporal_occupancy_map.cpp
#include "temporal_occupancy_map.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "3rd_party/log_mgr/log_mgr.h"

namespace lidar_core {
namespace nodes {

namespace {
static_assert(sizeof(std::array<uint8_t, 3>) == 3, "RGB array must be tightly packed");

template <typename T>
void shiftArrayX(std::vector<T>& a, int w, int h, int d, int dx) {
    if (dx == 0) return;
    if (dx >= w || dx <= -w) {
        std::fill(a.begin(), a.end(), T{});
        return;
    }
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(d);
    T* base = a.data();
    if (dx > 0) {
        const size_t kept = static_cast<size_t>(w - dx);
        std::memmove(base, base + static_cast<size_t>(dx) * plane,
                     kept * plane * sizeof(T));
        std::memset(base + kept * plane, 0, static_cast<size_t>(dx) * plane * sizeof(T));
    } else {
        const size_t s = static_cast<size_t>(-dx);
        const size_t kept = static_cast<size_t>(w) - s;
        std::memmove(base + s * plane, base, kept * plane * sizeof(T));
        std::memset(base, 0, s * plane * sizeof(T));
    }
}

template <typename T>
void shiftArrayY(std::vector<T>& a, int w, int h, int d, int dy) {
    if (dy == 0) return;
    if (dy >= h || dy <= -h) {
        std::fill(a.begin(), a.end(), T{});
        return;
    }
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(d);
    for (int x = 0; x < w; ++x) {
        T* base = a.data() + static_cast<size_t>(x) * plane;
        if (dy > 0) {
            const size_t kept_rows = static_cast<size_t>(h - dy);
            std::memmove(base, base + static_cast<size_t>(dy) * d,
                         kept_rows * d * sizeof(T));
            std::memset(base + kept_rows * d, 0, static_cast<size_t>(dy) * d * sizeof(T));
        } else {
            const size_t s = static_cast<size_t>(-dy);
            const size_t kept_rows = static_cast<size_t>(h) - s;
            std::memmove(base + s * d, base, kept_rows * d * sizeof(T));
            std::memset(base, 0, s * d * sizeof(T));
        }
    }
}

template <typename T>
void shiftArrayZ(std::vector<T>& a, int w, int h, int d, int dz) {
    if (dz == 0) return;
    if (dz >= d || dz <= -d) {
        std::fill(a.begin(), a.end(), T{});
        return;
    }
    const size_t rows = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (size_t r = 0; r < rows; ++r) {
        T* base = a.data() + r * static_cast<size_t>(d);
        if (dz > 0) {
            const size_t kept = static_cast<size_t>(d - dz);
            std::memmove(base, base + dz, kept * sizeof(T));
            std::memset(base + kept, 0, static_cast<size_t>(dz) * sizeof(T));
        } else {
            const size_t s = static_cast<size_t>(-dz);
            const size_t kept = static_cast<size_t>(d) - s;
            std::memmove(base + s, base, kept * sizeof(T));
            std::memset(base, 0, s * sizeof(T));
        }
    }
}
}  // namespace

TemporalOccupancyMap::TemporalOccupancyMap(const core::TemporalMapConfig& config)
    : config_(config) {
    if ((config_.online_rgb && (!config_.lidar_geometry || config_.enable_color ||
                               config_.camera_manifest.empty())) ||
        (config_.optimize_splats && !config_.surface_budget) ||
        (config_.photometric_fit && !config_.optimize_splats) ||
        config_.photometric_keyframes < 0 || config_.photometric_keyframes > 10 ||
        (config_.photometric_keyframes && !config_.photometric_fit) ||
        ((config_.photometric_cuda || config_.photometric_reference) && !config_.photometric_fit) ||
        config_.texture_keyframes < 0 || config_.texture_keyframes > 8 ||
        (config_.texture_keyframes && !config_.online_rgb) ||
        config_.surface_budget < 0 || config_.surface_budget > 500000 ||
        (config_.surface_budget && !config_.online_rgb))
        throw std::invalid_argument("Invalid online geometry color configuration");
    if (config_.lidar_geometry && (config_.global_map_path.empty() || !config_.fused_static ||
                                    config_.enable_color || config_.resolution != .4f))
        throw std::invalid_argument("LiDAR geometry requires 0.4 m global static mapping");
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
    flush();
    store_.reset();
    initialized_ = false;
    classes_.clear();
    confidence_.clear();
    last_update_ns_.clear();
    visible_classes_.clear();
    color_rgb_.clear();
    color_valid_.clear();
    map_occupied_count_ = 0;
    origin_x_ = 0.0f;
    origin_y_ = 0.0f;
    origin_z_ = 0.0f;
    packet_width_ = core::OccupancyPacket::kWidth;
    packet_height_ = core::OccupancyPacket::kHeight;
    packet_depth_ = core::OccupancyPacket::kDepth;
    packet_voxel_size_ = core::OccupancyPacket::kVoxelSize;
    packet_origin_x_ = core::OccupancyPacket::kOriginX;
    packet_origin_y_ = core::OccupancyPacket::kOriginY;
    packet_origin_z_ = core::OccupancyPacket::kOriginZ;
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
    origin_z_ = ego_z + packet_origin_z_;
    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(height_) *
                         static_cast<size_t>(depth_);
    classes_.assign(total, 0);
    confidence_.assign(total, 0.0f);
    last_update_ns_.assign(total, 0);
    visible_classes_.assign(total, 0);
    if (config_.enable_color) {
        color_rgb_.assign(total, std::array<uint8_t, 3>{0, 0, 0});
        color_valid_.assign(total, 0);
    } else {
        color_rgb_.clear();
        color_valid_.clear();
    }
    map_occupied_count_ = 0;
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
    shiftArrayX(classes_, width_, height_, depth_, dx);
    shiftArrayX(confidence_, width_, height_, depth_, dx);
    shiftArrayX(last_update_ns_, width_, height_, depth_, dx);
    shiftArrayX(visible_classes_, width_, height_, depth_, dx);

    shiftArrayY(classes_, width_, height_, depth_, dy);
    shiftArrayY(confidence_, width_, height_, depth_, dy);
    shiftArrayY(last_update_ns_, width_, height_, depth_, dy);
    shiftArrayY(visible_classes_, width_, height_, depth_, dy);

    shiftArrayZ(classes_, width_, height_, depth_, dz);
    shiftArrayZ(confidence_, width_, height_, depth_, dz);
    shiftArrayZ(last_update_ns_, width_, height_, depth_, dz);
    shiftArrayZ(visible_classes_, width_, height_, depth_, dz);

    if (!color_rgb_.empty()) {
        shiftArrayX(color_rgb_, width_, height_, depth_, dx);
        shiftArrayY(color_rgb_, width_, height_, depth_, dy);
        shiftArrayZ(color_rgb_, width_, height_, depth_, dz);
        shiftArrayX(color_valid_, width_, height_, depth_, dx);
        shiftArrayY(color_valid_, width_, height_, depth_, dy);
        shiftArrayZ(color_valid_, width_, height_, depth_, dz);
    }

    map_occupied_count_ = static_cast<size_t>(
        std::count_if(visible_classes_.begin(), visible_classes_.end(),
                      [](uint8_t v) { return v != 0; }));
}

void TemporalOccupancyMap::recenterIfNeeded(float ego_x, float ego_y, float ego_z) {
    const double threshold_xy =
        static_cast<double>(config_.recenter_threshold_cells) * resolution_;
    const double center_x =
        origin_x_ + static_cast<double>(width_) * resolution_ * 0.5;
    const double center_y =
        origin_y_ + static_cast<double>(height_) * resolution_ * 0.5;
    const double offset_x = static_cast<double>(ego_x) - center_x;
    const double offset_y = static_cast<double>(ego_y) - center_y;
    int shift_x = 0;
    int shift_y = 0;
    int shift_z = 0;
    bool overflow = false;
    if (std::fabs(offset_x) > threshold_xy) {
        const double raw = offset_x / resolution_;
        if (!std::isfinite(raw) || std::fabs(raw) >= static_cast<double>(width_)) {
            overflow = true;
        } else {
            shift_x = static_cast<int>(std::lround(raw));
        }
    }
    if (std::fabs(offset_y) > threshold_xy) {
        const double raw = offset_y / resolution_;
        if (!std::isfinite(raw) || std::fabs(raw) >= static_cast<double>(height_)) {
            overflow = true;
        } else {
            shift_y = static_cast<int>(std::lround(raw));
        }
    }

    const double deviation_z = std::fabs(
        static_cast<double>(ego_z) + static_cast<double>(packet_origin_z_) - origin_z_);
    const double threshold_z =
        static_cast<double>(config_.z_recenter_threshold_cells) * resolution_;
    if (deviation_z > threshold_z) {
        const double target_origin_z =
            static_cast<double>(ego_z) + static_cast<double>(packet_origin_z_);
        const double raw = (target_origin_z - origin_z_) / resolution_;
        if (!std::isfinite(raw) || std::fabs(raw) >= static_cast<double>(depth_)) {
            overflow = true;
        } else {
            shift_z = static_cast<int>(std::lround(raw));
        }
    }

    if (overflow) {
        std::fill(classes_.begin(), classes_.end(), 0);
        std::fill(confidence_.begin(), confidence_.end(), 0.0f);
        std::fill(last_update_ns_.begin(), last_update_ns_.end(), 0);
        std::fill(visible_classes_.begin(), visible_classes_.end(), 0);
        if (!color_rgb_.empty()) {
            std::fill(color_rgb_.begin(), color_rgb_.end(),
                      std::array<uint8_t, 3>{0, 0, 0});
            std::fill(color_valid_.begin(), color_valid_.end(), 0);
        }
        map_occupied_count_ = 0;
        origin_x_ = ego_x - static_cast<float>(width_) * resolution_ * 0.5f;
        origin_y_ = ego_y - static_cast<float>(height_) * resolution_ * 0.5f;
        origin_z_ = ego_z + packet_origin_z_;
        recenter_count_++;
        return;
    }

    if (shift_x != 0 || shift_y != 0) {
        shiftCells(shift_x, shift_y, 0);
        origin_x_ += static_cast<float>(shift_x) * resolution_;
        origin_y_ += static_cast<float>(shift_y) * resolution_;
        recenter_count_++;
    }
    if (shift_z != 0) {
        shiftCells(0, 0, shift_z);
        origin_z_ += static_cast<float>(shift_z) * resolution_;
        recenter_count_++;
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
        const bool was_visible = snapshot.classes[idx] != 0;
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
        const bool visible = classes_[idx] != 0 &&
                             confidence_[idx] >= config_.occupied_threshold;
        if (visible) {
            visible_classes_[idx] = classes_[idx];
        } else {
            visible_classes_[idx] = 0;
        }
        if (!visible) {
            if (!color_rgb_.empty() && idx < color_valid_.size()) {
                color_valid_[idx] = 0;
                color_rgb_[idx] = {0, 0, 0};
            }
            if (snapshot.hasColor() && idx < snapshot.color_valid.size()) {
                snapshot.color_valid[idx] = 0;
                snapshot.rgb[idx * 3u + 0u] = 0;
                snapshot.rgb[idx * 3u + 1u] = 0;
                snapshot.rgb[idx * 3u + 2u] = 0;
            }
        }
        if (was_visible && !visible) {
            map_occupied_count_ = map_occupied_count_ > 0 ? map_occupied_count_ - 1 : 0;
            if (snapshot.classes[idx] != 0) snapshot.classes[idx] = 0;
            if (stats.map_occupied > 0) stats.map_occupied--;
            if (last < time_ns && stats.retained_occupied > 0) stats.retained_occupied--;
        }
        last_update_ns_[idx] = time_ns;
    }
}

std::shared_ptr<const core::TemporalOccupancySnapshot> TemporalOccupancyMap::update(
    const core::OccupancyPacket& occupancy, const core::EgoPosePacket& pose,
    core::TemporalMapStats* stats, const core::CameraColorObservation* camera,
    const core::PointCloudPacket* cloud) {
    if (camera) {
        return updateImpl(occupancy, pose, stats, {*camera}, cloud);
    }
    return updateImpl(occupancy, pose, stats, {}, cloud);
}

std::shared_ptr<const core::TemporalOccupancySnapshot>
TemporalOccupancyMap::updateWithCameras(
    const core::OccupancyPacket& occupancy, const core::EgoPosePacket& pose,
    core::TemporalMapStats* stats,
    const std::vector<core::CameraColorObservation>& cameras, const core::PointCloudPacket* cloud) {
    return updateImpl(occupancy, pose, stats, cameras, cloud);
}

std::shared_ptr<const core::TemporalOccupancySnapshot> TemporalOccupancyMap::updateImpl(
    const core::OccupancyPacket& occupancy, const core::EgoPosePacket& pose,
    core::TemporalMapStats* stats,
    const std::vector<core::CameraColorObservation>& cameras,
    const core::PointCloudPacket* cloud) {
    if (config_.lidar_geometry && (!cloud || cloud->frame_id != occupancy.frame_id ||
        cloud->timestamp_ns != occupancy.timestamp_ns))
        throw std::invalid_argument("LiDAR geometry requires the matching source scan");
    const auto start_time = std::chrono::steady_clock::now();
    core::TemporalMapStats local_stats;
    core::TemporalMapStats& out_stats = stats ? *stats : local_stats;
    out_stats = core::TemporalMapStats{};

    if (!occupancy.gridValid() ||
        occupancy.classes.size() != occupancy.cellCount()) {
        LOG_WARN_FMT("[TemporalOccupancyMap] Invalid occupancy grid/size: {} (expected {})",
                     occupancy.classes.size(), occupancy.cellCount());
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
    if (config_.fused_static &&
        (occupancy.producer != core::OccupancyPacket::Producer::Fusion ||
         occupancy.evidence.size() != occupancy.cellCount() ||
         occupancy.frame_id != pose.frame_id || !occupancy.timestamp_ns ||
         occupancy.timestamp_ns != pose.timestamp_ns)) {
        LOG_WARN_FMT("[TemporalOccupancyMap] Missing or misaligned fusion evidence");
        return nullptr;
    }
    // Relative odometry starts at a new origin on every reset. It must
    // never restore tiles from another run without explicit relocalization.
    const auto session = config_.global_map_path.find("{session}");
    const bool relative = session != std::string::npos;
    const auto required = relative ? core::PoseSource::LidarOdometry : core::PoseSource::External;
    if (!config_.global_map_path.empty() &&
        (!config_.fused_static || config_.enable_color || config_.map_frame.empty() ||
         pose.source != required || pose.degraded))
        throw std::invalid_argument("Global map requires static labels and matching non-degraded poses");
    if (pose.reset_map) {
        reset();
    }
    const bool first = !initialized_;
    if (first) {
        if (!config_.global_map_path.empty()) {
            auto path = config_.global_map_path;
            auto frame = config_.map_frame;
            if (relative) {
                const auto id = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
                path.replace(session, 9, id);
                frame += "/" + id;
                LOG_INFO_FMT("[GlobalMap] session_path={}", path);
            }
            store_ = GlobalMapStore::open(path, frame, config_.resolution, relative);
        }
        packet_width_ = occupancy.width;
        packet_height_ = occupancy.height;
        packet_depth_ = occupancy.depth;
        packet_voxel_size_ = occupancy.voxel_size;
        packet_origin_x_ = occupancy.origin_x;
        packet_origin_y_ = occupancy.origin_y;
        packet_origin_z_ = occupancy.origin_z;
        initializeAtPose(pose);
    } else {
        auto sameFloat = [](float a, float b) {
            return std::fabs(a - b) <= 1e-5f;
        };
        if (occupancy.width != packet_width_ ||
            occupancy.height != packet_height_ ||
            occupancy.depth != packet_depth_ ||
            !sameFloat(occupancy.voxel_size, packet_voxel_size_) ||
            !sameFloat(occupancy.origin_x, packet_origin_x_) ||
            !sameFloat(occupancy.origin_y, packet_origin_y_) ||
            !sameFloat(occupancy.origin_z, packet_origin_z_)) {
            LOG_WARN_FMT("[TemporalOccupancyMap] Occupancy grid metadata changed "
                         "(frame_id={}); ignoring packet (expected {}x{}x{} voxel={} "
                         "origin=({},{},{}), got {}x{}x{} voxel={} origin=({},{},{}))",
                         occupancy.frame_id, packet_width_, packet_height_, packet_depth_,
                         packet_voxel_size_, packet_origin_x_, packet_origin_y_,
                         packet_origin_z_, occupancy.width, occupancy.height,
                         occupancy.depth, occupancy.voxel_size, occupancy.origin_x,
                         occupancy.origin_y, occupancy.origin_z);
            return nullptr;
        }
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
    const auto previous_center = recenter_count_;
    recenterIfNeeded(ego_x, ego_y, ego_z);
    if (store_ && (first || previous_center != recenter_count_)) {
        // Every run uses the same world voxel lattice, even if its first
        // pose has a fractional translation or the window jumped entirely.
        auto snap = [&](float v) {
            const double index = std::round(double(v) / resolution_);
            if (!(std::abs(index)<1.e9)) throw std::runtime_error("Global map origin out of range");
            return float(index * resolution_);
        };
        origin_x_ = snap(origin_x_);
        origin_y_ = snap(origin_y_);
        origin_z_ = snap(origin_z_);
        core::TemporalOccupancySnapshot window;
        window.width = width_;
        window.height = height_;
        window.depth = depth_;
        window.resolution = resolution_;
        window.origin_x = origin_x_;
        window.origin_y = origin_y_;
        window.origin_z = origin_z_;
        const auto restored = store_->enter(window, [&](size_t k, uint8_t label) {
            classes_[k] = visible_classes_[k] = label;
            confidence_[k] = std::max(config_.hit_alpha, config_.occupied_threshold);
            last_update_ns_[k] = time_ns;
        });
        map_occupied_count_ += restored;
        LOG_INFO_FMT("[GlobalMap] frame={} restored={} origin=({:.2f},{:.2f},{:.2f})",
                     pose.frame_id, restored, origin_x_, origin_y_, origin_z_);
    }

    const float* R = pose.transform.data();
    const float tx = pose.transform[3];
    const float ty = pose.transform[7];
    const float tz = pose.transform[11];
    const int kW = packet_width_;
    const int kH = packet_height_;
    const int kD = packet_depth_;
    const float kVoxel = packet_voxel_size_;
    const float lx0 = packet_origin_x_;
    const float ly0 = packet_origin_y_;
    const float lz0 = packet_origin_z_;
    const float inv_res = 1.0f / resolution_;
    // Neighbouring voxels usually share the previous observation time.
    // Reuse the exact decay multiplier without quantizing sensor timestamps.
    uint64_t decay_from = 0;
    float decay_factor = 1.f;
    const size_t map_occupied_before = map_occupied_count_;
    size_t touched_visible_before = 0;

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
                const auto source = row_base + static_cast<size_t>(z);
                const auto c = occupancy.classes[source];
                const auto flags = config_.fused_static ? occupancy.evidence[source] : 0;
                if (config_.fused_static) {
                    // Vehicles, people and ambiguous returns remain in the live
                    // perception layer. Unknown space is not a clearing ray.
                    if ((c >= 1 && c <= 8) || c > 19) continue;
                    if (!c && (!(flags & core::OccupancyPacket::LidarFree) ||
                               occupancy.obstacleEvidence(source))) continue;
                    if ((flags & core::OccupancyPacket::LidarHit) && (c <= 12 || c == 17))
                        continue;
                }
                const float plz = lz0 + (static_cast<float>(z) + 0.5f) * kVoxel;
                const float pwx = r0x_plus_r1y + R[2] * plz + tx;
                const float pwy = r4x_plus_r5y + R[6] * plz + ty;
                const float pwz = r8x_plus_r9y + R[10] * plz + tz;
                const float fxf = std::floor((pwx - origin_x_) * inv_res);
                const float fyf = std::floor((pwy - origin_y_) * inv_res);
                const float fzf = std::floor((pwz - origin_z_) * inv_res);
                if (!(fxf >= 0.0f) || fxf >= static_cast<float>(width_) ||
                    !(fyf >= 0.0f) || fyf >= static_cast<float>(height_) ||
                    !(fzf >= 0.0f) || fzf >= static_cast<float>(depth_)) {
                    continue;
                }
                const int mx = static_cast<int>(fxf);
                const int my = static_cast<int>(fyf);
                const int mz = static_cast<int>(fzf);

                if (c != 0) {
                    out_stats.observed_occupied++;
                } else {
                    out_stats.observed_empty++;
                    if (!config_.use_free_space_clearing) continue;
                }

                const size_t idx = cellIndex(mx, my, mz);
                uint8_t& cls = classes_[idx];
                // A beam passing above the ground must not erase the road.
                if (config_.fused_static && !c && (cls <= 12 || cls == 17)) continue;
                if (c == 0 && cls == 0) {
                    // Empty observation on an already-empty map cell: no state changes.
                    continue;
                }
                const uint8_t old_cls = cls;
                float& conf = confidence_[idx];
                uint64_t& last = last_update_ns_[idx];
                const bool was_visible =
                    cls != 0 && conf >= config_.occupied_threshold;
                const bool first_touch = (last != time_ns);
                if (first_touch && was_visible) {
                    touched_visible_before++;
                }

                if (last != 0 && time_ns > last && config_.decay_half_life_s > 0.0f) {
                    if (decay_from != last) {
                        const double dt = static_cast<double>(time_ns - last) * 1e-9;
                        decay_factor = static_cast<float>(std::pow(0.5, dt / config_.decay_half_life_s));
                        decay_from = last;
                    }
                    conf *= decay_factor;
                    if (conf < config_.min_confidence) {
                        cls = 0;
                        conf = 0.0f;
                    }
                }

                if (c != 0) {
                    const float hit = (flags & core::OccupancyPacket::LidarHit)
                                          ? 1.f : config_.hit_alpha;
                    // A free beam may carry a ground label. In that case a
                    // historical wall must not survive as a class conflict.
                    const bool cleared = (flags & core::OccupancyPacket::LidarFree) &&
                                         (c <= 12 || c == 17) && cls >= 13 && cls != 17 &&
                                         config_.use_free_space_clearing;
                    if (cls == 0 || conf <= 0.0f || cleared) {
                        cls = c;
                        conf = hit;
                    } else if (cls == c) {
                        conf = conf + (1.0f - conf) * hit;
                    } else {
                        conf -= config_.conflict_alpha;
                        if (conf <= 0.0f) {
                            cls = c;
                            conf = hit;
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

                const bool now_visible =
                    cls != 0 && conf >= config_.occupied_threshold;
                if (now_visible) {
                    visible_classes_[idx] = cls;
                    if (!was_visible) map_occupied_count_++;
                    if (!color_rgb_.empty() && cls != old_cls) {
                        color_valid_[idx] = 0;
                        color_rgb_[idx] = {0, 0, 0};
                    }
                } else {
                    visible_classes_[idx] = 0;
                    if (!color_rgb_.empty()) {
                        color_valid_[idx] = 0;
                        color_rgb_[idx] = {0, 0, 0};
                    }
                    if (was_visible && map_occupied_count_ > 0) map_occupied_count_--;
                }
            }
        }
    }

    if (config_.enable_color && !color_rgb_.empty() && !cameras.empty()) {
        struct ValidView {
            const uint8_t* rgb = nullptr;
            int width = 0;
            int height = 0;
            float min_depth = 0.5f;
            std::array<float, 12> projection{};
        };
        std::vector<ValidView> views;
        for (const auto& cam : cameras) {
            if (!cam.rgb || cam.width <= 0 || cam.height <= 0) continue;
            bool finite = true;
            for (float v : cam.projection) {
                if (!std::isfinite(v)) finite = false;
            }
            if (!finite) continue;
            ValidView view;
            view.rgb = cam.rgb;
            view.width = cam.width;
            view.height = cam.height;
            view.min_depth = std::isfinite(cam.min_depth)
                                 ? std::max(0.0f, cam.min_depth)
                                 : 0.5f;
            view.projection = cam.projection;
            views.push_back(view);
        }

        if (!views.empty()) {
            struct VisibleCell {
                uint32_t idx = 0;
                float x = 0.0f;
                float y = 0.0f;
                float z = 0.0f;
            };
            std::vector<VisibleCell> visible;
            visible.reserve(map_occupied_count_);
            const float* Rt = pose.transform.data();
            const float ptx = pose.transform[3];
            const float pty = pose.transform[7];
            const float ptz = pose.transform[11];
            for (int x = 0; x < width_; ++x) {
                const float wx = origin_x_ + (static_cast<float>(x) + 0.5f) * resolution_;
                for (int y = 0; y < height_; ++y) {
                    const float wy = origin_y_ + (static_cast<float>(y) + 0.5f) * resolution_;
                    for (int z = 0; z < depth_; ++z) {
                        const size_t idx = cellIndex(x, y, z);
                        if (visible_classes_[idx] == 0) continue;
                        if (config_.color_surface_only) {
                            static constexpr int kOffsets[6][3] = {
                                {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                                {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                            bool exposed = false;
                            for (const auto& o : kOffsets) {
                                const int nx = x + o[0];
                                const int ny = y + o[1];
                                const int nz = z + o[2];
                                if (nx < 0 || nx >= width_ || ny < 0 ||
                                    ny >= height_ || nz < 0 || nz >= depth_ ||
                                    visible_classes_[cellIndex(nx, ny, nz)] == 0) {
                                    exposed = true;
                                    break;
                                }
                            }
                            if (!exposed) continue;
                        }
                        const float wz =
                            origin_z_ + (static_cast<float>(z) + 0.5f) * resolution_;
                        const float dx = wx - ptx;
                        const float dy = wy - pty;
                        const float dz = wz - ptz;
                        // Transform world -> current LiDAR frame (R^T * (p_w - t)).
                        const float cx = Rt[0] * dx + Rt[4] * dy + Rt[8] * dz;
                        const float cy = Rt[1] * dx + Rt[5] * dy + Rt[9] * dz;
                        const float cz = Rt[2] * dx + Rt[6] * dy + Rt[10] * dz;
                        visible.push_back(VisibleCell{
                            static_cast<uint32_t>(idx), cx, cy, cz});
                    }
                }
            }

            // Reverse order so views[0] has highest priority when several
            // cameras observe the same map cell in one frame.
            for (auto vit = views.rbegin(); vit != views.rend(); ++vit) {
                const ValidView& view = *vit;
                const int cam_w = view.width;
                const int cam_h = view.height;
                const size_t pixels =
                    static_cast<size_t>(cam_w) * static_cast<size_t>(cam_h);
                std::vector<float> zbuf(pixels, std::numeric_limits<float>::infinity());
                std::vector<uint32_t> winners(pixels,
                                              std::numeric_limits<uint32_t>::max());
                for (const auto& cell : visible) {
                    float u = 0.0f, v = 0.0f, depth = 0.0f;
                    if (!core::projectLidarPoint(view.projection, cell.x, cell.y, cell.z,
                                                 u, v, depth) ||
                        depth <= view.min_depth || u < 0.0f || v < 0.0f ||
                        u >= static_cast<float>(cam_w) ||
                        v >= static_cast<float>(cam_h)) {
                        continue;
                    }
                    const int px = static_cast<int>(u);
                    const int py = static_cast<int>(v);
                    if (px < 0 || py < 0 || px >= cam_w || py >= cam_h) continue;
                    const size_t pidx =
                        static_cast<size_t>(py) * static_cast<size_t>(cam_w) +
                        static_cast<size_t>(px);
                    if (depth < zbuf[pidx]) {
                        zbuf[pidx] = depth;
                        winners[pidx] = cell.idx;
                    }
                }
                for (size_t pidx = 0; pidx < pixels; ++pidx) {
                    const uint32_t idx = winners[pidx];
                    if (idx == std::numeric_limits<uint32_t>::max()) continue;
                    const size_t img_idx = pidx * 3u;
                    const uint8_t r = view.rgb[img_idx];
                    const uint8_t g = view.rgb[img_idx + 1u];
                    const uint8_t b = view.rgb[img_idx + 2u];
                    if (config_.reject_sky_colors) {
                        const int px = static_cast<int>(pidx % static_cast<size_t>(cam_w));
                        const int py = static_cast<int>(pidx / static_cast<size_t>(cam_w));
                        const int mn = std::min({static_cast<int>(r), static_cast<int>(g),
                                                 static_cast<int>(b)});
                        const int mx = std::max({static_cast<int>(r), static_cast<int>(g),
                                                 static_cast<int>(b)});
                        if (mn > 195 && (mx - mn) < 40 &&
                            py < static_cast<int>(0.55f * static_cast<float>(cam_h))) {
                            continue;
                        }
                    }
                    color_rgb_[idx] = std::array<uint8_t, 3>{r, g, b};
                    color_valid_[idx] = 1;
                    out_stats.color_updated++;
                }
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
    snapshot->classes = visible_classes_;
    if (config_.enable_color && !color_rgb_.empty() &&
        color_rgb_.size() == visible_classes_.size() &&
        color_valid_.size() == visible_classes_.size()) {
        snapshot->rgb.resize(color_rgb_.size() * 3u);
        std::memcpy(snapshot->rgb.data(), color_rgb_.data(), snapshot->rgb.size());
        snapshot->color_valid = color_valid_;
    }
    out_stats.map_occupied = map_occupied_count_;
    out_stats.retained_occupied =
        map_occupied_before >= touched_visible_before
            ? map_occupied_before - touched_visible_before
            : 0u;

    if (config_.decay_sweep_interval_frames > 0 &&
        frame_counter_ % static_cast<uint64_t>(config_.decay_sweep_interval_frames) == 0) {
        applyDecaySweep(time_ns, *snapshot, out_stats);
    }

    if (store_ && config_.lidar_geometry)
        store_->integrateGeometry(*snapshot, pose, cloud->points,
                                  config_.online_rgb ? &cameras : nullptr, config_);
    if (store_) store_->record(snapshot, pose);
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
