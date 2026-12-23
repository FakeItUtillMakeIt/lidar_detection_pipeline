#include "frame_pair.h"
#include <algorithm>
#include <chrono>
#include <limits>

namespace lidar_core::nodes::dynamic {
namespace {
using Map = core::CostmapPacket;
using Plan = core::PlanningPacket;
using Point = Plan::PathPoint;
using Prediction = core::PredictionPacket;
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
    const Map& map;

private:
    size_t cells;
    std::vector<uint8_t> occupied;
};

struct Profile {
    float acceleration;
    float release; // seconds before resuming acceleration
};

// Only rank candidates that pass the original swept-volume tests.
// Never penalize stopping short of the historical look-ahead.
float roadPenalty(const Prediction& p, const Point& end) {
    const auto& road = p.pose.road_reference;
    if (!p.pose.valid || p.pose.degraded || p.pose.reset_map || !p.pose.relocalized || road.size() < 2 ||
        end.x < road.front()[0] || end.x > road.back()[0])
        return 0;
    for (size_t i = 1; i < road.size(); ++i) {
        const auto& a = road[i - 1];
        const auto& b = road[i];
        if (b[0] < end.x || !(b[0] > a[0])) continue;
        const float y = a[1] + (b[1] - a[1]) * ((end.x - a[0]) / (b[0] - a[0]));
        if (std::isfinite(y)) return std::min(1.5f, .9f * std::abs(end.y - y));
    }
    return 0;
}

class SpacetimePlanner final : public FramePair<Map, Prediction> {
public:
    explicit SpacetimePlanner(const nlohmann::json& p)
        : FramePair("SpacetimePlanner"), length_(p.value("vehicle_length", 4.5f)),
          width_(p.value("vehicle_width", 1.9f)), radius_(p.value("min_turn_radius", 5.f)),
          lane_(p.value("half_corridor", 4.5f)), cruise_(p.value("cruise_speed", 8.f)),
          accel_(p.value("max_accel", 2.5f)), brake_(p.value("max_decel", 4.f)),
          lateral_(p.value("max_lateral_accel", 2.5f)) {
        if (!(length_ > 0 && length_ < 15 && width_ > 0 && width_ < 5 && radius_ >= 1 && radius_ < 100 &&
              lane_ > width_ * .5f && lane_ < 40 && cruise_ > 0 && cruise_ <= 30 && accel_ > 0 &&
              accel_ <= 10 && brake_ > 0 && brake_ <= 12 && lateral_ > 0 && lateral_ <= 10))
            throw std::invalid_argument("invalid trajectory limits");
    }

private:
    // Search a short-horizon lattice of smooth lane offsets and speed
    // profiles. Offset is a quintic in arc length with zero end derivatives.
    float evaluate(const TimeGrid& grid, const Prediction& p, float offset, Profile profile,
                   std::vector<Point>& path) const {
        constexpr float invalid = std::numeric_limits<float>::infinity();
        path.assign(1, Point{});
        path.front().speed = p.ego_speed;
        const float transition = std::max(10.f, std::max(cruise_, p.ego_speed) * 2.5f);
        float score = 0, distance = 0;
        for (int i = 0; i < p.steps; ++i) {
            const auto& prev = path.back();
            Point q;
            q.relative_time = (i + 1) * p.dt;
            float a = i * p.dt >= profile.release ? accel_ : profile.acceleration;
            if (prev.speed > cruise_ && a >= 0) a = -std::min(brake_, (prev.speed - cruise_) / p.dt);
            q.speed = std::clamp(prev.speed + p.dt * a, 0.f, std::max(prev.speed, cruise_));
            q.acceleration = (q.speed - prev.speed) / p.dt;
            const float ds = (prev.speed + q.speed) * .5f * p.dt;
            distance += ds;
            const float t = std::min(1.f, distance / transition);
            const float slope = offset * 30 * t * t * (1 - t) * (1 - t) / transition;
            q.heading = std::asin(slope);
            q.curvature = ds > 1e-5f ? (q.heading - prev.heading) / ds : 0;
            const float peak = std::max(q.speed, prev.speed);
            if (std::abs(q.curvature) > 1.f / radius_ || std::abs(q.curvature) * peak * peak > lateral_)
                return invalid;
            const float mid = .5f * (q.heading + prev.heading);
            q.x = prev.x + ds * std::cos(mid);
            q.y = prev.y + ds * std::sin(mid);
            float risk = 0;
            const float sag = ds * std::abs(q.heading - prev.heading) * .25f;
            if (!sweep(grid.map, {prev.x, prev.y, prev.heading, sag}, {q.x, q.y, q.heading, sag}, length_,
                       width_, lane_, -lane_, false, [&](size_t k) {
                           float cost = grid.cost(i, k);
                           if (!(cost < grid.map.lethal_threshold)) return false;
                           risk = std::max(risk, cost);
                           return true;
                       }))
                return invalid;
            score += p.dt * (risk * 3.f + .16f * std::abs(q.y) + .05f * q.acceleration * q.acceleration);
            path.push_back(q);
        }
        return score - path.back().x + .3f * std::abs(path.back().y);
    }

    void process(const Map& map, const Prediction& p) override {
        auto start = std::chrono::steady_clock::now();
        const TimeGrid grid(map, p);
        auto plan = std::make_shared<Plan>();
        plan->frame_id = p.frame_id;
        plan->planning_timestamp_ns = plan->timestamp_ns = p.timestamp_ns;
        plan->goal_x = cruise_ * p.steps * p.dt;
        float best = std::numeric_limits<float>::infinity();
        std::vector<Point> trial;
        trial.reserve(p.steps + 1);
        const Profile profiles[] = {{accel_, 0},   {accel_ * .5f, 10}, {0, 10},         {-brake_ * .5f, 10},
                                    {-brake_, 10}, {-brake_, .6f},     {-brake_, 1.2f}, {-brake_, 2.f}};
        for (float y : {0.f, -1.f, 1.f, -2.f, 2.f, -3.f, 3.f}) {
            for (auto v : profiles) {
                float score = evaluate(grid, p, y, v, trial);
                if (std::isfinite(score)) score += roadPenalty(p, trial.back());
                if (score < best) {
                    best = score;
                    plan->trajectory = trial;
                }
            }
        }
        plan->is_feasible = !plan->trajectory.empty();
        plan->planning_status = !plan->is_feasible                     ? "No feasible profile"
                                : plan->trajectory.back().speed < .01f ? "Stop"
                                                                       : "Progress";
        const auto done = std::chrono::steady_clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        const double ms = Ms(done - start).count();
        if (p.pose.dispatch_time != std::chrono::steady_clock::time_point{})
            LOG_INFO_FMT("[PlanningLatency] frame={} upstream_ms={:.2f} plan_ms={:.2f} total_ms={:.2f}",
                         p.frame_id, Ms(start - p.pose.dispatch_time).count(), ms,
                         Ms(done - p.pose.dispatch_time).count());
        LOG_INFO_FMT("[SpaceTime] frame={} status={} points={} distance={:.2f} plan_ms={:.2f}", p.frame_id,
                     plan->planning_status, plan->trajectory.size(),
                     plan->is_feasible ? plan->trajectory.back().x : 0.f, ms);
        broadcast(plan);
    }
    float length_, width_, radius_, lane_, cruise_, accel_, brake_, lateral_;
};
view::Register<SpacetimePlanner> planner("spacetime_planner");
} // namespace
} // namespace lidar_core::nodes::dynamic
