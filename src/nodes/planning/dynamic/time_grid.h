#pragma once

#include "swept_collision.h"

namespace lidar_core::nodes::dynamic {
using Prediction = core::PredictionPacket;

// One slice per time INTERVAL, including both endpoints. Reuse the static
// layer by reference and store only moving obstacle masks per interval.
class TimeGrid {
public:
    TimeGrid(const Map& m, const Prediction& p) : map(m), cells(m.cost_2d.size()) {
        if (!m.hasCostmap2D() ||
            !(m.resolution >= .05f && m.resolution <= 2 && std::abs(m.origin_x) < 1e4 &&
              std::abs(m.origin_y) < 1e4 && m.lethal_threshold > 0) ||
            p.steps < 2 || p.steps > 60 || !(p.dt >= .05f && p.dt <= .5f && p.dt * p.steps <= 6) ||
            cells > 64000000 / size_t(p.steps) || !(p.ego_speed >= 0 && p.ego_speed <= 60))
            throw std::runtime_error("invalid space-time grid");
        occupied.resize(cells * p.steps);
        // A detector-only object must constrain the very first plan, even
        // before it has enough observations for a velocity estimate.
        for (const auto& b : p.stationary) {
            if (!(b.w > 0 && b.w <= 30 && b.l > 0 && b.l <= 15 && std::abs(b.x) < 1e4 &&
                  std::abs(b.y) < 1e4 && std::isfinite(b.rt)))
                throw std::runtime_error("invalid stationary detection");
            State q{b.x, b.y, b.rt, .15f};
            sweep(m, q, q, b.w, b.l, 0, 0, true, [&](size_t k) {
                for (int i = 0; i < p.steps; ++i)
                    occupied[i * cells + k] = 1;
                return true;
            });
        }
        for (const auto& actor : p.moving) {
            if (actor.samples.size() != size_t(p.steps + 1) ||
                !(actor.w > 0 && actor.w <= 30 && actor.l > 0 && actor.l <= 15))
                throw std::runtime_error("incomplete forecast");
            for (auto& q : actor.samples)
                if (!(std::abs(q.x) < 1e4 && std::abs(q.y) < 1e4 && std::isfinite(q.yaw) && q.margin >= 0 &&
                      q.margin < 20))
                    throw std::runtime_error("invalid prediction");
            for (int i = 0; i < p.steps; ++i)
                sweep(m, actor.samples[i], actor.samples[i + 1], actor.w, actor.l, 0, 0, true,
                      [&](size_t k) {
                          occupied[i * cells + k] = 1;
                          return true;
                      });
        }
    }
    float cost(int interval, size_t index) const {
        return occupied[interval * cells + index] ? map.lethal_threshold : map.cost_2d[index];
    }
    bool dynamic(size_t interval, size_t index) const {
        return occupied[interval * cells + index] != 0;
    }
    const Map& map;

private:
    size_t cells;
    std::vector<uint8_t> occupied;
};

} // namespace lidar_core::nodes::dynamic
