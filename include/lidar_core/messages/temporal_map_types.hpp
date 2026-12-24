// include/lidar_core/messages/temporal_map_types.hpp
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "packet.h"

namespace lidar_core {
namespace core {

struct TemporalMapConfig {
    float resolution = 0.2f;
    int map_width = 640;
    int map_height = 640;
    int map_depth = 32;
    int recenter_threshold_cells = 48;
    int z_recenter_threshold_cells = 8;
    float hit_alpha = 0.55f;
    float conflict_alpha = 0.30f;
    float miss_alpha = 0.35f;
    float occupied_threshold = 0.30f;
    float min_confidence = 0.02f;
    float decay_half_life_s = 8.0f;
    int decay_sweep_interval_frames = 10;
    float nominal_frame_dt_s = 0.1f;
    bool use_free_space_clearing = true;
    bool enable_color = false;
    bool color_surface_only = false;
    bool reject_sky_colors = false;
    int max_pending_frames = 8;
    bool async_updates = false;
    bool fused_static = false;
    bool lidar_geometry = false;
    bool online_rgb = false;
    int surface_budget = 0;
    int texture_keyframes = 0;
    bool optimize_splats = false;
    bool photometric_fit = false;
    bool photometric_cuda = false;
    int photometric_keyframes = 0;
    bool photometric_reference = false;
    std::string global_map_path;
    std::string map_frame;

    // Camera color projection (Phase 2/3)
    std::string camera_image_dir;
    std::string calib_velo_to_cam;
    std::string calib_cam_to_cam;
    int camera_index = 2;
    int camera_image_digits = 10;
    float camera_min_depth = 0.5f;
    std::string camera_manifest;  // multi-camera prepared manifest (e.g. nuScenes)
};

struct CameraColorObservation {
    const uint8_t* rgb = nullptr;        // width*height*3, row-major RGB
    int width = 0;
    int height = 0;
    std::array<float, 12> projection{};  // row-major 3x4 LiDAR -> pixel homography
    float min_depth = 0.5f;
    bool bgr = false;
};

struct CameraProjectorConfig {
    std::string image_dir;
    std::string calib_velo_to_cam;
    std::string calib_cam_to_cam;
    int camera_index = 2;
    int image_digits = 10;
    float min_depth = 0.5f;
    std::string manifest_path;  // multi-camera manifest (nuScenes prepared)
};

struct TemporalMapStats {
    size_t observed_occupied = 0;
    size_t observed_empty = 0;
    size_t map_occupied = 0;
    size_t retained_occupied = 0;
    size_t color_updated = 0;
    int recenter_count = 0;
    float update_ms = 0.0f;
};

using Transform4f = std::array<float, 16>;

inline Transform4f identityTransform() {
    Transform4f t{};
    t[0] = 1.0f;
    t[5] = 1.0f;
    t[10] = 1.0f;
    t[15] = 1.0f;
    return t;
}

// Row-major 4x4 matrix multiplication: result = a * b.
inline Transform4f composeTransform(const Transform4f& a, const Transform4f& b) {
    Transform4f out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a[static_cast<size_t>(r * 4 + k)] *
                       b[static_cast<size_t>(k * 4 + c)];
            }
            out[static_cast<size_t>(r * 4 + c)] = sum;
        }
    }
    return out;
}

inline bool isFiniteTransform(const Transform4f& t) {
    for (float v : t) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

inline void transformPoint(const Transform4f& t, float x, float y, float z,
                           float& ox, float& oy, float& oz) {
    ox = t[0] * x + t[1] * y + t[2] * z + t[3];
    oy = t[4] * x + t[5] * y + t[6] * z + t[7];
    oz = t[8] * x + t[9] * y + t[10] * z + t[11];
}

inline float yawFromTransform(const Transform4f& t) {
    return std::atan2(t[4], t[0]);
}

// Project LiDAR point through a row-major 3x4 matrix [u*s, v*s, s].
inline bool projectLidarPoint(const std::array<float, 12>& p, float x, float y, float z,
                              float& u, float& v, float& depth) {
    const float uh = p[0] * x + p[1] * y + p[2] * z + p[3];
    const float vh = p[4] * x + p[5] * y + p[6] * z + p[7];
    const float sh = p[8] * x + p[9] * y + p[10] * z + p[11];
    if (!std::isfinite(uh) || !std::isfinite(vh) || !std::isfinite(sh) || sh <= 0.0f) {
        return false;
    }
    const float inv = 1.0f / sh;
    u = uh * inv;
    v = vh * inv;
    depth = sh;
    return std::isfinite(u) && std::isfinite(v);
}

inline double transformTranslationDiff(const Transform4f& a, const Transform4f& b) {
    const double dx = static_cast<double>(a[3]) - static_cast<double>(b[3]);
    const double dy = static_cast<double>(a[7]) - static_cast<double>(b[7]);
    const double dz = static_cast<double>(a[11]) - static_cast<double>(b[11]);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline double transformRotationDiffDeg(const Transform4f& a, const Transform4f& b) {
    // trace(Ra^T * Rb) = sum_{i,j in 0..2} Ra[i,j] * Rb[i,j] for row-major 3x3.
    double trace = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            trace += static_cast<double>(a[static_cast<size_t>(r * 4 + c)]) *
                     static_cast<double>(b[static_cast<size_t>(r * 4 + c)]);
        }
    }
    const double cos_angle = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cos_angle) * 180.0 / 3.14159265358979323846;
}

}  // namespace core
}  // namespace lidar_core
