#include "time_grid.h"
#include "replay.h"
#include "frame_pair.h"
#include "../navigation/global_navigation.h"
#include <algorithm>
#include <chrono>
#include <limits>

namespace lidar_core::nodes::dynamic {
namespace {
using Plan = core::PlanningPacket;
using Point = Plan::PathPoint;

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
        const auto recording = p.value("record_perception", std::string{});
        if (!recording.empty())
            recorder_ = std::make_unique<PerceptionRecorder>(recording, p.at("record_frame").get<std::string>());
        const auto csv = p.value("global_route_csv", std::string{});
        if (!csv.empty())
            route_ = navigation::loadRouteCsv(csv, "history");
        if (!(length_ > 0 && length_ < 15 && width_ > 0 && width_ < 5 && radius_ >= 1 && radius_ < 100 &&
              lane_ > width_ * .5f && lane_ < 40 && cruise_ > 0 && cruise_ <= 30 && accel_ > 0 &&
              accel_ <= 10 && brake_ > 0 && brake_ <= 12 && lateral_ > 0 && lateral_ <= 10))
            throw std::invalid_argument("invalid trajectory limits");
    }

private:
    void reset() override { progress_ = -1; }

    bool matchRoute(const Prediction& p, Plan& plan) {
        const auto& pose = p.pose;
        const auto& t = pose.map_from_lidar;
        if (!pose.valid || pose.degraded || pose.reset_map || !pose.relocalized ||
            !std::isfinite(t[3]) || !std::isfinite(t[7]) ||
            !(std::abs(std::hypot(t[0], t[4]) - 1.f) < .1f))
            return false;
        origin_ = {t[3], t[7], std::atan2(t[4], t[0])};
        const auto match = navigation::GlobalRouteTracker::project(route_, origin_, progress_);
        if (std::hypot(match.x - origin_.x, match.y - origin_.y) > lane_ ||
            match.tx * std::cos(origin_.yaw) + match.ty * std::sin(origin_.yaw) <= 0)
            return false;
        progress_ = match.s;
        remaining_ = float(route_.length_m - progress_);
        const auto target = navigation::GlobalRouteTracker::localTarget(
            route_, origin_, progress_, p.ego_speed, {});
        plan.goal_x = target.x;
        plan.goal_y = target.y;
        return true;
    }

    float routeError(const Point& q, float distance) const {
        const auto ref = navigation::GlobalRouteTracker::pointAt(route_, progress_ + distance);
        const double c = std::cos(origin_.yaw), s = std::sin(origin_.yaw);
        return std::hypot(origin_.x + c * q.x - s * q.y - ref.x,
                          origin_.y + s * q.x + c * q.y - ref.y);
    }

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
            if (route_.feasible) {
                // Leave room for this interval and a full stop after it.
                const float budget = std::max(0.f, remaining_ - distance - .4f);
                // Trapezoidal integration includes the last partial braking
                // step. Invert the sum of the remaining sampled speeds.
                const float dv = brake_ * p.dt;
                const float sum = budget / p.dt - .5f * prev.speed;
                const float n = std::floor(std::sqrt(.25f + 2 * std::max(0.f, sum) / dv) - .5f);
                const float cap = sum / (n + 1) + .5f * n * dv;
                if (prev.speed - dv > cap + 1e-4f || sum < -1e-4f)
                    return invalid;
                q.speed = std::min(q.speed, std::max(0.f, cap));
            }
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
            const float deviation = route_.feasible ? routeError(q, distance) : .16f * std::abs(q.y);
            score += p.dt * (risk * 3.f + deviation + .05f * q.acceleration * q.acceleration);
            path.push_back(q);
        }
        if (route_.feasible) return score - distance + 2.f * routeError(path.back(), distance);
        return score - path.back().x + .3f * std::abs(path.back().y);
    }

    void process(const Map& map, const Prediction& p) override {
        auto start = std::chrono::steady_clock::now();
        auto plan = std::make_shared<Plan>();
        plan->frame_id = p.frame_id;
        plan->planning_timestamp_ns = plan->timestamp_ns = p.timestamp_ns;
        plan->dispatch_time = p.pose.dispatch_time;
        plan->goal_x = cruise_ * p.steps * p.dt;
        if (!core::isFiniteTransform(p.pose.transform) ||
            (route_.feasible && (!p.pose.valid || p.pose.degraded || p.pose.reset_map))) {
            plan->planning_status = "Invalid or degraded pose";
            LOG_WARN_FMT("[SpaceTime] frame={} status={}", p.frame_id, plan->planning_status);
            broadcast(plan);
            return;
        }
        const TimeGrid grid(map, p);
        if (recorder_) recorder_->write(map, p);
        if (route_.feasible && !matchRoute(p, *plan)) {
            reset();
            plan->goal_x = plan->goal_y = 0;
            plan->planning_status = "Global route match unavailable";
            broadcast(plan);
            return;
        }
        float best = std::numeric_limits<float>::infinity();
        std::vector<Point> trial;
        trial.reserve(p.steps + 1);
        const Profile profiles[] = {{accel_, 0},   {accel_ * .5f, 10}, {0, 10},         {-brake_ * .5f, 10},
                                    {-brake_, 10}, {-brake_, .6f},     {-brake_, 1.2f}, {-brake_, 2.f}};
        for (float y : {0.f, -1.f, 1.f, -2.f, 2.f, -3.f, 3.f}) {
            for (auto v : profiles) {
                float score = evaluate(grid, p, y, v, trial);
                if (!route_.feasible && std::isfinite(score)) score += roadPenalty(p, trial.back());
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
    std::unique_ptr<PerceptionRecorder> recorder_;
    navigation::GlobalRoute route_;
    navigation::Pose2D origin_;
    double progress_ = -1;
    float remaining_ = 0;
    float length_, width_, radius_, lane_, cruise_, accel_, brake_, lateral_;
};
view::Register<SpacetimePlanner> planner("spacetime_planner");
} // namespace
} // namespace lidar_core::nodes::dynamic
