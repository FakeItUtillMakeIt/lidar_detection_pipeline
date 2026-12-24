#pragma once
#include "lidar_core/messages/temporal_map_types.hpp"
#include "photometric_fit.h"
#include <algorithm>
#include <cmath>

namespace lidar_core::nodes::storage {

struct Observation {
    float r = 0, g = 0, b = 0, weight = 0;
};

// A bounded history lets a revisited cell adapt to changing illumination.
struct SurfaceColor {
    uint8_t r = 0, g = 0, b = 0, weight = 0;

    void fuse(const Observation& o) {
        if (!o.weight) return;
        float w = std::min(1.f, o.weight);
        const float error = std::max({std::abs(o.r-r), std::abs(o.g-g), std::abs(o.b-b)});
        if (weight && error > 48) w *= 48 / error;
        const float alpha = w / (weight / 16.f + w);
        auto blend = [&](int a, float b) {
            return uint8_t(std::clamp(a + alpha * (b - a) + .5f, 0.f, 255.f));
        };
        r = blend(r, o.r);
        g = blend(g, o.g);
        b = blend(b, o.b);
        weight = uint8_t(std::min(128, weight + std::max(1, int(w * 16 + .5f))));
    }
};
static_assert(sizeof(SurfaceColor) == 4);

// Fuse overlapping views before integrating one observation per cell and scan.
inline std::vector<Observation> projectSurface(
    const std::vector<core::PointXYZI>& points,
    const std::vector<core::CameraColorObservation>& cameras,
    std::vector<photo::View>* views = nullptr) {
    struct Hit { size_t index, pixel, cell; float depth, weight; };
    std::vector<Observation> result(points.size());
    std::vector<Hit> hits;
    std::vector<float> front;
    for (const auto& cam : cameras) {
        const int w = cam.width, h = cam.height;
        if (!cam.rgb || w <= 0 || h <= 0) continue;
        const int stride = (w + 3) / 4;
        front.assign(size_t(stride) * ((h + 3) / 4), INFINITY);
        hits.clear();
        if (views) views->push_back({cam.projection,w,h,{}});
        for (size_t i = 0; i < points.size(); ++i) {
            const auto& p = points[i];
            float u, v, z;
            if (!core::projectLidarPoint(cam.projection, p.x, p.y, p.z, u, v, z) ||
                z < cam.min_depth || u < 0 || v < 0 || u >= w || v >= h) continue;
            size_t cell = size_t(int(v)/4) * stride + int(u)/4;
            front[cell] = std::min(front[cell], z);
            float x = 2*u/w-1, y = 2*v/h-1;
            hits.push_back({i, (size_t(int(v))*w + int(u))*3, cell, z,
                            1.f / ((1 + 2*(x*x + y*y)) * (1 + .025f*z))});
        }
        // Estimate a bounded exposure correction from common visible midtones.
        float reference = 0, current = 0;
        int pairs = 0;
        for (const auto& hit : hits) {
            const auto& prev = result[hit.index];
            if (!prev.weight || hit.depth > front[hit.cell] + .3f) continue;
            auto px = cam.rgb + hit.pixel;
            float a = prev.r + prev.g + prev.b, b = px[0] + px[1] + px[2];
            if (a > 90 && a < 660 && b > 90 && b < 660 && std::abs(a-b) < 120) {
                reference += a;
                current += b;
                ++pairs;
            }
        }
        const float gain = pairs >= 32 ? std::clamp(reference/current, .88f, 1.12f) : 1.f;
        for (const auto& hit : hits) {
            if (hit.depth > front[hit.cell] + .3f + .025f*hit.depth) continue;
            auto px = cam.rgb + hit.pixel;
            if (views && hit.depth == front[hit.cell]) {
                size_t pixel = hit.pixel/3;
                views->back().rays.push_back({float(pixel%w)+.5f, float(pixel/w)+.5f, hit.depth,
                    {float(px[cam.bgr ? 2 : 0]),float(px[1]),float(px[cam.bgr ? 0 : 2])}});
            }
            auto& o = result[hit.index];
            o.weight += hit.weight;
            const float a = hit.weight / o.weight;
            o.r += a * (std::min(255.f, gain*px[cam.bgr ? 2 : 0]) - o.r);
            o.g += a * (std::min(255.f, gain*px[1]) - o.g);
            o.b += a * (std::min(255.f, gain*px[cam.bgr ? 0 : 2]) - o.b);
        }
    }
    return result;
}

}  // namespace lidar_core::nodes::storage
