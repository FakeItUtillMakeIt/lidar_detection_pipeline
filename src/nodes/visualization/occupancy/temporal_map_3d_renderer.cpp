// src/nodes/visualization/occupancy/temporal_map_3d_renderer.cpp
#include "temporal_map_3d_renderer.h"

#include <algorithm>
#include <cmath>
#include <string>

#ifdef WITH_OPENCV
#include <opencv2/imgproc.hpp>
#endif

namespace lidar_core {
namespace nodes {

#ifdef WITH_OPENCV
namespace {

constexpr size_t kClassColorCount = 20;
const cv::Vec3b kBackgroundBgr(16, 12, 12);  // RGB (12, 12, 16)
const cv::Vec3b kNeutralFallbackBgr(50, 44, 44);  // RGB (44, 44, 50)

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3f normalize(const Vec3f& v) {
    const float n = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (!(n > 1e-6f) || !std::isfinite(n)) return Vec3f{1.0f, 0.0f, 0.0f};
    return Vec3f{v.x / n, v.y / n, v.z / n};
}

Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return Vec3f{a.y * b.z - a.z * b.y,
                 a.z * b.x - a.x * b.z,
                 a.x * b.y - a.y * b.x};
}

float dot(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

float clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

uint8_t scaleChannel(float v, float shade) {
    const float s = v * shade;
    if (s <= 0.0f) return 0;
    if (s >= 255.0f) return 255;
    return static_cast<uint8_t>(s);
}

}  // namespace

const std::array<cv::Vec3b, kClassColorCount>& temporalMapSemanticColors() {
    static const std::array<cv::Vec3b, kClassColorCount> kColors = {
        cv::Vec3b(0, 0, 0),
        cv::Vec3b(245, 150, 100),
        cv::Vec3b(245, 230, 100),
        cv::Vec3b(150, 60, 30),
        cv::Vec3b(180, 30, 80),
        cv::Vec3b(255, 0, 0),
        cv::Vec3b(30, 30, 255),
        cv::Vec3b(200, 40, 255),
        cv::Vec3b(90, 30, 150),
        cv::Vec3b(255, 0, 255),
        cv::Vec3b(255, 150, 255),
        cv::Vec3b(75, 0, 75),
        cv::Vec3b(75, 0, 175),
        cv::Vec3b(0, 200, 255),
        cv::Vec3b(50, 120, 255),
        cv::Vec3b(0, 175, 0),
        cv::Vec3b(0, 60, 135),
        cv::Vec3b(80, 240, 150),
        cv::Vec3b(150, 240, 255),
        cv::Vec3b(0, 0, 255),
    };
    return kColors;
}

cv::Mat renderTemporalMap3D(const core::TemporalOccupancySnapshot& snapshot,
                            const core::TemporalOccupancyPacket& packet,
                            const Render3DConfig& config) {
    const int img_w = std::clamp(config.width, 8, 4096);
    const int img_h = std::clamp(config.height, 8, 4096);
    cv::Mat img(img_h, img_w, CV_8UC3, kBackgroundBgr);
    const bool conf_valid =
        std::isfinite(config.fov_deg) && config.fov_deg > 5.0f &&
        config.fov_deg < 120.0f && std::isfinite(config.max_distance) &&
        config.max_distance > 0.0f;
    if (!conf_valid) return img;

    const size_t required =
        static_cast<size_t>(snapshot.width) * static_cast<size_t>(snapshot.height) *
        static_cast<size_t>(snapshot.depth);
    if (snapshot.width <= 0 || snapshot.height <= 0 || snapshot.depth <= 0 ||
        !std::isfinite(snapshot.resolution) || snapshot.resolution <= 0.0f ||
        snapshot.classes.size() != required || !std::isfinite(snapshot.origin_x) ||
        !std::isfinite(snapshot.origin_y) || !std::isfinite(snapshot.origin_z)) {
        return img;
    }
    if (!std::isfinite(packet.ego_x) || !std::isfinite(packet.ego_y) ||
        !std::isfinite(packet.ego_z) || !std::isfinite(packet.ego_yaw)) {
        return img;
    }
    const auto& colors = temporalMapSemanticColors();
    const auto* classes = snapshot.classes.data();
    const bool has_color = snapshot.hasColor();

    const Vec3f pos{config.view_pos[0], config.view_pos[1], config.view_pos[2]};
    const Vec3f target{config.view_target[0], config.view_target[1],
                       config.view_target[2]};
    const Vec3f forward = normalize(Vec3f{target.x - pos.x, target.y - pos.y,
                                          target.z - pos.z});
    Vec3f right = cross(forward, Vec3f{0.0f, 0.0f, 1.0f});
    if (!(right.x * right.x + right.y * right.y + right.z * right.z > 1e-10f)) {
        right = Vec3f{1.0f, 0.0f, 0.0f};
    }
    right = normalize(right);
    const Vec3f up = cross(right, forward);
    const float focal =
        (static_cast<float>(img_h) * 0.5f) /
        std::tan(config.fov_deg * 0.5f * 3.14159265358979323846f / 180.0f);

    const float yaw = packet.ego_yaw;
    const float cy = std::cos(yaw);
    const float sy = std::sin(yaw);
    auto toWorld = [&](const Vec3f& v) {
        return Vec3f{packet.ego_x + cy * v.x - sy * v.y,
                     packet.ego_y + sy * v.x + cy * v.y,
                     packet.ego_z + v.z};
    };
    auto rotateDir = [&](const Vec3f& v) {
        return Vec3f{cy * v.x - sy * v.y, sy * v.x + cy * v.y, v.z};
    };

    const Vec3f world_origin = toWorld(pos);
    const Vec3f light = normalize(Vec3f{-0.35f, -0.2f, 0.9f});
    const float inv_res = 1.0f / snapshot.resolution;
    const float step = std::max(0.8f * snapshot.resolution, 1e-4f);
    const float max_distance =
        std::clamp(config.max_distance, 0.0f, 10000.0f);
    const double max_steps_d =
        std::ceil(static_cast<double>(max_distance) / static_cast<double>(step));
    const int max_steps = static_cast<int>(
        std::min(200000.0, std::max(1.0, max_steps_d)));
    const int w = snapshot.width;
    const int h = snapshot.height;
    const int d = snapshot.depth;
    const double box_x0 = snapshot.origin_x;
    const double box_y0 = snapshot.origin_y;
    const double box_z0 = snapshot.origin_z;
    const double box_x1 = box_x0 + static_cast<double>(w) * snapshot.resolution;
    const double box_y1 = box_y0 + static_cast<double>(h) * snapshot.resolution;
    const double box_z1 = box_z0 + static_cast<double>(d) * snapshot.resolution;
    const double wo_x = world_origin.x;
    const double wo_y = world_origin.y;
    const double wo_z = world_origin.z;

    auto cellAt = [&](int x, int y, int z) -> uint8_t {
        return classes[(static_cast<size_t>(x) * static_cast<size_t>(h) +
                        static_cast<size_t>(y)) * static_cast<size_t>(d) +
                       static_cast<size_t>(z)];
    };

    static constexpr int kNormals[6][3] = {
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

    for (int row = 0; row < img_h; ++row) {
        cv::Vec3b* row_ptr = img.ptr<cv::Vec3b>(row);
        const float sy_ndc =
            (static_cast<float>(img_h) * 0.5f - (static_cast<float>(row) + 0.5f)) / focal;
        for (int col = 0; col < img_w; ++col) {
            const float sx_ndc =
                (static_cast<float>(col) + 0.5f - static_cast<float>(img_w) * 0.5f) / focal;
            const Vec3f ray = normalize(rotateDir(Vec3f{
                forward.x + sx_ndc * right.x + sy_ndc * up.x,
                forward.y + sx_ndc * right.y + sy_ndc * up.y,
                forward.z + sx_ndc * right.z + sy_ndc * up.z}));
            double t_enter = 0.0;
            double t_exit = static_cast<double>(max_distance);
            bool miss = false;
            auto slab = [&](double o, double dir, double lo, double hi) {
                if (std::fabs(dir) < 1e-9) {
                    if (o < lo || o > hi) miss = true;
                    return;
                }
                double t1 = (lo - o) / dir;
                double t2 = (hi - o) / dir;
                if (t1 > t2) std::swap(t1, t2);
                if (t1 > t_enter) t_enter = t1;
                if (t2 < t_exit) t_exit = t2;
                if (t_enter > t_exit) miss = true;
            };
            slab(wo_x, ray.x, box_x0, box_x1);
            slab(wo_y, ray.y, box_y0, box_y1);
            slab(wo_z, ray.z, box_z0, box_z1);
            if (miss) continue;
            const int start_step = static_cast<int>(
                std::max(1.0, std::floor(t_enter / static_cast<double>(step))));
            for (int s = start_step; s <= max_steps; ++s) {
                const double t = static_cast<double>(s) * static_cast<double>(step);
                if (t > t_exit) break;
                const float tf = static_cast<float>(t);
                const float px = world_origin.x + tf * ray.x;
                const float py = world_origin.y + tf * ray.y;
                const float pz = world_origin.z + tf * ray.z;
                const int ix = static_cast<int>(std::floor((px - snapshot.origin_x) * inv_res));
                const int iy = static_cast<int>(std::floor((py - snapshot.origin_y) * inv_res));
                const int iz = static_cast<int>(std::floor((pz - snapshot.origin_z) * inv_res));
                if (ix < 0 || ix >= w || iy < 0 || iy >= h || iz < 0 || iz >= d) {
                    continue;
                }
                const uint8_t cls = cellAt(ix, iy, iz);
                if (cls == 0) continue;

                cv::Vec3b base;
                if (has_color) {
                    const size_t idx =
                        (static_cast<size_t>(ix) * static_cast<size_t>(h) +
                         static_cast<size_t>(iy)) * static_cast<size_t>(d) +
                        static_cast<size_t>(iz);
                    if (snapshot.color_valid[idx] != 0) {
                        base = cv::Vec3b(snapshot.rgb[idx * 3u + 2u],
                                         snapshot.rgb[idx * 3u + 1u],
                                         snapshot.rgb[idx * 3u + 0u]);
                    } else {
                        base = kNeutralFallbackBgr;
                    }
                } else {
                    base = colors[cls < kClassColorCount ? cls : 0];
                }

                Vec3f best_normal{0.0f, 0.0f, 1.0f};
                float best_dot = -2.0f;
                bool found = false;
                for (const auto& nrm : kNormals) {
                    const int nx = ix + nrm[0];
                    const int ny = iy + nrm[1];
                    const int nz = iz + nrm[2];
                    const bool exposed =
                        nx < 0 || nx >= w || ny < 0 || ny >= h || nz < 0 || nz >= d ||
                        cellAt(nx, ny, nz) == 0;
                    if (!exposed) continue;
                    const Vec3f n{static_cast<float>(nrm[0]),
                                  static_cast<float>(nrm[1]),
                                  static_cast<float>(nrm[2])};
                    const float d_dot = -dot(ray, n);
                    if (!found || d_dot > best_dot) {
                        found = true;
                        best_dot = d_dot;
                        best_normal = n;
                    }
                }
                const float shade = 0.55f + 0.45f * clamp01(dot(best_normal, light));
                row_ptr[col] = cv::Vec3b(scaleChannel(base[0], shade),
                                         scaleChannel(base[1], shade),
                                         scaleChannel(base[2], shade));
                break;
            }
        }
    }

    cv::putText(img, "3D occupancy frame " + std::to_string(packet.frame_id),
                cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(230, 230, 235), 1, cv::LINE_AA);
    return img;
}

#endif  // WITH_OPENCV

}  // namespace nodes
}  // namespace lidar_core
