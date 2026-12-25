#include "world_scene.h"
#include "replay.h"

namespace lidar_core::nodes::dynamic {

WorldScene::WorldScene(Map bounds) : bounds_(std::move(bounds)) {
    if (bounds_.width <= 0 || bounds_.height <= 0 || !(bounds_.resolution > 0) ||
        size_t(bounds_.width) * bounds_.height > 16000000)
        throw std::invalid_argument("Invalid world replay bounds");
    bounds_.cost_2d.clear();
    evidence_.resize(size_t(bounds_.width) * bounds_.height);
}

void WorldScene::stamp(Tick& tick, int id, Actor a, Actor b) {
    // A box axis is equivalent modulo pi. Split rotations so that the
    // swept-corner padding of a single large turn cannot span several lanes.
    const float turn = std::remainder(b.pose.yaw - a.pose.yaw, 3.141592654f);
    const int count = std::max(1, int(std::ceil(std::abs(turn) / .1f)));
    Actor prev = a;
    for (int i = 1; i <= count; ++i) {
        const float t = float(i) / count;
        auto mix = [t](float x, float y) { return x + t * (y - x); };
        const Actor next{{mix(a.pose.x, b.pose.x), mix(a.pose.y, b.pose.y),
                          a.pose.yaw + turn * t, mix(a.pose.margin, b.pose.margin)},
                         mix(a.length, b.length), mix(a.width, b.width)};
        sweep(bounds_, prev.pose, next.pose, std::max(prev.length, next.length),
              std::max(prev.width, next.width), 0, 0, true, [&](size_t k) {
                  tick.objects[k] = id;
                  return true;
              });
        prev = next;
    }
}

void WorldScene::append(uint64_t id, double time, double x, double y, double yaw,
                        Map&& map, const Prediction& prediction) {
    if (evidence_.empty() || !map.hasCostmap2D() || !(map.resolution > 0 && map.lethal_threshold > 0) ||
        !std::isfinite(x + y + yaw + time))
        throw std::invalid_argument("Invalid world observation");
    if (!ticks_.empty() && (time <= ticks_.back().time || time - ticks_.back().time > .250001))
        throw std::runtime_error("World replay has a time gap exceeding 250 ms");
    ticks_.push_back({id, time, x, y, yaw, std::move(map), {}});
    auto& tick = ticks_.back();
    const double c = std::cos(yaw), s = std::sin(yaw);
    auto world = [&](State a) {
        return State{float(x + c * a.x - s * a.y), float(y + s * a.x + c * a.y),
                     float(yaw + a.yaw), a.margin};
    };
    for (const auto& b : prediction.stationary) {
        Actor actor{world({b.x, b.y, b.rt, .15f}), b.w, b.l};
        stamp(tick, -1, actor, actor);
    }
    std::unordered_map<int, Actor> current;
    for (const auto& track : prediction.moving) {
        if (track.samples.empty()) throw std::invalid_argument("Missing world track pose");
        Actor actor{world(track.samples.front()), track.w, track.l};
        if (!current.emplace(track.id, actor).second)
            throw std::runtime_error("Duplicate world replay track ID");
        stamp(tick, track.id, actor, actor);
        auto prev = previous_.find(track.id);
        if (prev != previous_.end())
            stamp(ticks_[ticks_.size() - 2], track.id, prev->second, actor);
    }
    previous_ = std::move(current);
    accumulate(tick);
}

void WorldScene::accumulate(const Tick& tick) {
    const auto& m = tick.raw;
    const double c = std::cos(tick.yaw), s = std::sin(tick.yaw);
    // Visit each world cell at most once per observation, even on turns.
    const double radius = std::hypot(std::max(std::abs(m.origin_x), std::abs(m.origin_x + m.width * m.resolution)),
                                     std::max(std::abs(m.origin_y), std::abs(m.origin_y + m.height * m.resolution)));
    const double r = bounds_.resolution;
    const double cx = tick.x - bounds_.origin_x, cy = tick.y - bounds_.origin_y;
    const int x0 = int(std::clamp((cx - radius) / r, 0., double(bounds_.width)));
    const int y0 = int(std::clamp((cy - radius) / r, 0., double(bounds_.height)));
    for (int i = x0; i < bounds_.width && i * r <= cx + radius; ++i) {
        for (int j = y0; j < bounds_.height && j * r <= cy + radius; ++j) {
            const double dx = (i + .5) * r - cx, dy = (j + .5) * r - cy;
            const double u = (c * dx + s * dy - m.origin_x) / m.resolution;
            const double v = (c * dy - s * dx - m.origin_y) / m.resolution;
            if (!(u >= 0 && v >= 0 && u < m.width && v < m.height)) continue;
            const size_t k = size_t(i) * bounds_.height + j;
            if (tick.objects.count(k)) continue;
            const float cost = m.cost_2d[size_t(u) * m.height + size_t(v)];
            auto& e = evidence_[k];
            ++e.views;
            if (cost >= m.lethal_threshold) ++e.hits;
            else e.soft += cost * (bounds_.lethal_threshold / m.lethal_threshold);
        }
    }
}

void WorldScene::finish(double tail) {
    if (evidence_.empty() || ticks_.size() < 2 || !(tail >= 0 && std::isfinite(tail)))
        throw std::invalid_argument("World replay requires two frames and nonnegative tail");
    end_ = duration() + tail;
    bounds_.cost_2d.reserve(evidence_.size());
    for (const auto& e : evidence_) {
        // Unknown and persistent obstacles are both impassable. Short-lived
        // obstacles remain in the original timestamped grid checked below.
        const bool fixed = e.hits >= 3 && e.hits >= .5 * e.views;
        bounds_.cost_2d.push_back(!e.views ? -1.f : fixed ? 1.f : e.soft / e.views);
    }
    evidence_.clear();
    evidence_.shrink_to_fit();
}

bool WorldScene::select(double time, uint64_t& id) {
    if (time < elapsed_ || time > end_ + 1e-9) return false;
    elapsed_ = time;
    while (current_ + 1 < ticks_.size() && ticks_[current_ + 1].time <= time + 1e-10)
        ++current_;
    id = ticks_[current_].id;
    return true;
}

bool WorldScene::clear(State a, State b, float length, float width, double begin, double end,
                       float& risk, Rejections* rejected) const {
    if (!bounds_.hasCostmap2D() || !(begin >= 0 && end > begin) || end > remaining() + 1e-5) return false;
    size_t first = current_;
    while (first + 1 < ticks_.size() && ticks_[first + 1].time <= elapsed_ + begin + 1e-10) ++first;
    size_t last = first;
    while (last + 1 < ticks_.size() && ticks_[last + 1].time < elapsed_ + end - 1e-10) ++last;
    auto reject = [&](int Rejections::*counter, int id = -1) {
        if (rejected) {
            ++(rejected->*counter);
            if (counter != &Rejections::coverage &&
                (rejected->conflict_s < 0 || begin < rejected->conflict_s)) {
                rejected->conflict_s = begin;
                rejected->object_id = id;
            }
        }
        return false;
    };
    bool visited_block = false;
    const bool ok = sweep(bounds_, a, b, length, width, 1e5f, -1e5f, false, [&](size_t k) {
        const float cost = bounds_.cost_2d[k];
        visited_block = true;
        for (size_t i = first; i <= last; ++i) {
            const auto actor = ticks_[i].objects.find(k);
            if (actor != ticks_[i].objects.end()) return reject(&Rejections::objects, actor->second);
        }
        if (cost < 0) return reject(&Rejections::coverage);
        if (cost >= bounds_.lethal_threshold) return reject(&Rejections::occupancy);
        visited_block = false;
        risk = std::max(risk, cost);
        return true;
    });
    if (!ok) return visited_block ? false : reject(&Rejections::coverage);
    // Keep transient occupancy in its native grid to avoid resampling away a
    // one-cell obstacle. Never require the simulated car to stay inside it.
    for (size_t i = first; i <= last; ++i) {
        const auto& t = ticks_[i];
        const double c = std::cos(t.yaw), s = std::sin(t.yaw);
        auto local = [&](State q) {
            const double x = q.x - t.x, y = q.y - t.y;
            return State{float(c * x + s * y), float(c * y - s * x), float(q.yaw - t.yaw), q.margin};
        };
        if (!sweep(t.raw, local(a), local(b), length, width, 0, 0, true, [&](size_t k) {
                return t.raw.cost_2d[k] < t.raw.lethal_threshold;
            })) return reject(&Rejections::occupancy);
    }
    return true;
}

} // namespace lidar_core::nodes::dynamic
