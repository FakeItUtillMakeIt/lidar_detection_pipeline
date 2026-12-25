#pragma once

#include "lidar_core/messages/prediction.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lidar_core::nodes::dynamic {
using Map = core::CostmapPacket;
using State = core::ForecastState;

// Rasterize the swept rectangle on a time interval. Projection of the
// displacement covers translation. The corner arc bounds rotation between
// endpoints. Test cell overlap along both box axes (not just cell centres).
template <class Visit>
bool sweep(const Map& m, State a, State b, float length, float width, float left, float right, bool clip,
           Visit visit) {
    const float angle = (a.yaw + b.yaw) * .5f;
    const float c = std::cos(angle), s = std::sin(angle);
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float padding =
        std::max(a.margin, b.margin) + .25f * std::hypot(length, width) * std::abs(b.yaw - a.yaw);
    const float u = .5f * (length + std::abs(c * dx + s * dy)) + padding;
    const float v = .5f * (width + std::abs(c * dy - s * dx)) + padding;
    const float x = .5f * (a.x + b.x), y = .5f * (a.y + b.y);
    const float rx = u * std::abs(c) + v * std::abs(s), ry = v * std::abs(c) + u * std::abs(s);
    const float r = m.resolution;
    if (!clip && (y + ry > left || y - ry < right || x - rx < m.origin_x || y - ry < m.origin_y ||
                  x + rx >= m.origin_x + m.width * r || y + ry >= m.origin_y + m.height * r))
        return false;
    const int x0 = std::max(0, int(std::floor((x - rx - m.origin_x) / r)));
    const int y0 = std::max(0, int(std::floor((y - ry - m.origin_y) / r)));
    const int x1 = std::min(m.width - 1, int(std::floor((x + rx - m.origin_x) / r)));
    const int y1 = std::min(m.height - 1, int(std::floor((y + ry - m.origin_y) / r)));
    const float extra = .5f * r * (std::abs(c) + std::abs(s));
    for (int i = x0; i <= x1; ++i) {
        const float px = m.origin_x + (i + .5f) * r - x;
        for (int j = y0; j <= y1; ++j) {
            const float py = m.origin_y + (j + .5f) * r - y;
            if (std::abs(px * c + py * s) <= u + extra && std::abs(py * c - px * s) <= v + extra &&
                !visit(size_t(i) * m.height + j))
                return false;
        }
    }
    return true;
}

} // namespace lidar_core::nodes::dynamic
