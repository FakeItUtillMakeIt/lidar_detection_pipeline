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

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLaneShapePeak = 5.7735027f;

struct Profile {
    enum class Kind { Hold, Accelerate, Brake, Stop, StopAfterAccelerating, Wait, Follow };

    Kind kind = Kind::Hold;
    float rate = 0;
    float release = 0;
    float headway = 0;
    bool firm = false;
};

struct Leader {
    int id = -1;
    float gap = std::numeric_limits<float>::infinity();
    float speed = 0;
};

struct Rejections {
    int lateral = 0;
    int bounds = 0;
    int limits = 0;
    int stationary = 0;
    int moving = 0;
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
          lateral_(p.value("max_lateral_accel", 2.5f)),
          standstill_(p.value("standstill_gap", 2.f)),
          stop_margin_(p.value("static_stop_margin", .5f)),
          headway_(p.value("desired_headway", 1.2f)),
          comfort_(p.value("comfort_decel", std::min(p.value("max_decel", 4.f) * .5f,
                                                     p.value("max_decel", 4.f)))) {
        const auto recording = p.value("record_perception", std::string{});
        if (!recording.empty())
            recorder_ = std::make_unique<PerceptionRecorder>(recording, p.at("record_frame").get<std::string>());
        const auto csv = p.value("global_route_csv", std::string{});
        if (!csv.empty())
            route_ = navigation::loadRouteCsv(csv, "history");
        if (!(length_ > 0 && length_ < 15 && width_ > 0 && width_ < 5 && radius_ >= 1 && radius_ < 100 &&
              lane_ > width_ * .5f && lane_ < 40 && cruise_ > 0 && cruise_ <= 30 && accel_ > 0 &&
              accel_ <= 10 && brake_ > 0 && brake_ <= 12 && lateral_ > 0 && lateral_ <= 10 &&
              standstill_ >= .5f && standstill_ <= 10 && stop_margin_ >= 0 && stop_margin_ <= 3 &&
              headway_ >= .4f && headway_ <= 4 &&
              comfort_ > 0 && comfort_ <= brake_))
            throw std::invalid_argument("invalid trajectory limits");
    }

private:
    void reset() override {
        progress_ = -1;
        ego_cross_ = 0;
    }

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
        ego_cross_ = float(match.cross_track);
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

    std::pair<float, float> routeReference(float distance, float offset, float transition,
                                           float blend) const {
        const double s = std::clamp(progress_ + distance, 0.0, route_.length_m);
        const auto center = navigation::GlobalRouteTracker::pointAt(route_, s);
        const auto before = navigation::GlobalRouteTracker::pointAt(
            route_, std::max(0.0, s - .75));
        const auto after = navigation::GlobalRouteTracker::pointAt(
            route_, std::min(route_.length_m, s + .75));
        double tx = after.x - before.x, ty = after.y - before.y;
        double length = std::hypot(tx, ty);
        if (length < 1e-6) {
            tx = std::cos(origin_.yaw);
            ty = std::sin(origin_.yaw);
        } else {
            tx /= length;
            ty /= length;
        }
        const float u = blend > 1e-4f ? std::clamp(distance / blend, 0.f, 1.f) : 1.f;
        const float decay = 1.f - std::clamp(u * u * u * (10.f + u * (-15.f + 6.f * u)), 0.f, 1.f);
        const float v = transition > 1e-4f ? std::clamp(distance / transition, 0.f, 1.f) : 1.f;
        const float lane = offset * v * v * v * (10.f + v * (-15.f + 6.f * v));
        const float cross = ego_cross_ * decay + lane;
        const double wx = center.x - ty * cross;
        const double wy = center.y + tx * cross;
        const double dx = wx - origin_.x, dy = wy - origin_.y;
        const float c = std::cos(origin_.yaw), sn = std::sin(origin_.yaw);
        return {float(c * dx + sn * dy), float(-sn * dx + c * dy)};
    }

    float routeTangentSpeed(const Prediction& p, const core::Forecast& f,
                            const navigation::GlobalRouteTracker::Projection& match) const {
        const float elapsed = p.dt * p.steps;
        if (!(elapsed > 0) || f.samples.size() < 2) return 0;
        float ax, ay, az, bx, by, bz;
        core::transformPoint(p.pose.transform, f.samples.front().x, f.samples.front().y, 0, ax, ay, az);
        core::transformPoint(p.pose.transform, f.samples.back().x, f.samples.back().y, 0, bx, by, bz);
        return ((bx - ax) * float(match.tx) + (by - ay) * float(match.ty)) / elapsed;
    }

    Leader findLeader(const Prediction& p, float offset) const {
        Leader best;
        auto take = [&](int id, float gap, float speed) {
            if (gap > 90 || !std::isfinite(gap + speed)) return;
            if (gap < best.gap) best = {id, gap, speed};
        };
        if (route_.feasible) {
            const float target_cross = ego_cross_ + offset;
            for (const auto& f : p.moving) {
                if (f.confidence < (f.coasting ? .15f : .35f) || f.samples.size() < 2 || f.w <= 0 ||
                    f.l <= 0)
                    continue;
                const auto& start = f.samples.front();
                float wx, wy, wz;
                core::transformPoint(p.pose.transform, start.x, start.y, 0, wx, wy, wz);
                const navigation::Pose2D actor_pose{wx, wy, origin_.yaw + start.yaw};
                const auto match = navigation::GlobalRouteTracker::project(route_, actor_pose, progress_, 120.0);
                const float relative_s = float(match.s - progress_);
                if (relative_s < 0) continue;
                const float gate = .5f * (width_ + f.l) + .4f;
                if (std::abs(float(match.cross_track) - target_cross) > gate) continue;
                const float gap = relative_s - .5f * (length_ + f.w);
                const float speed = routeTangentSpeed(p, f, match);
                if (speed < -.1f) continue;
                take(f.id, gap, std::max(0.f, speed));
            }
            for (const auto& b : p.stationary) {
                if (b.w <= 0 || b.l <= 0) continue;
                float wx, wy, wz;
                core::transformPoint(p.pose.transform, b.x, b.y, 0, wx, wy, wz);
                const navigation::Pose2D actor_pose{wx, wy, origin_.yaw + b.rt};
                const auto match = navigation::GlobalRouteTracker::project(route_, actor_pose, progress_, 120.0);
                const float relative_s = float(match.s - progress_);
                if (relative_s < 0) continue;
                const float gate = .5f * (width_ + b.l) + .4f;
                if (std::abs(float(match.cross_track) - target_cross) > gate) continue;
                take(-1, relative_s - .5f * (length_ + b.w), 0);
            }
            return best;
        }

        for (const auto& f : p.moving) {
            if (f.confidence < (f.coasting ? .15f : .35f) || f.samples.size() < 2 || f.w <= 0 ||
                f.l <= 0)
                continue;
            const auto& start = f.samples.front();
            if (start.x < 0 || std::abs(start.y - offset) > .5f * (width_ + f.l) + .4f) continue;
            const float elapsed = p.dt * p.steps;
            const float speed = elapsed > 0 ? (f.samples.back().x - start.x) / elapsed : f.speed;
            if (speed < -.1f) continue;
            take(f.id, start.x - .5f * (length_ + f.w), std::max(0.f, speed));
        }
        for (const auto& b : p.stationary) {
            if (b.w <= 0 || b.l <= 0 || b.x < 0 ||
                std::abs(b.y - offset) > .5f * (width_ + b.l) + .4f)
                continue;
            take(-1, b.x - .5f * (length_ + b.w), 0);
        }
        return best;
    }

    float followAcceleration(const Leader& leader, const Profile& profile, float speed,
                             float distance, float time) const {
        const float gap = leader.gap + leader.speed * time - distance;
        const float max_brake = profile.firm ? brake_ : comfort_;
        const float headway = profile.headway > 0 ? profile.headway : headway_;
        const float desired_speed = std::clamp(leader.speed, .1f, 50.f);
        const float approach = std::max(.05f, 2.f * std::sqrt(accel_ * max_brake));
        const float desired_gap = standstill_ + std::max(
            0.f, speed * headway + speed * (speed - leader.speed) / approach);
        const float ratio = desired_gap / std::max(.25f, gap);
        const float ratio_speed = speed / desired_speed;
        const float acceleration = accel_ *
            (1.f - ratio_speed * ratio_speed * ratio_speed * ratio_speed - ratio * ratio);
        return std::clamp(acceleration, -max_brake, accel_);
    }

    float stoppingMargin(float speed) const {
        return stop_margin_ * std::clamp(speed, 0.f, 1.f);
    }

    float candidateAcceleration(const Profile& profile, const Prediction& p, const Leader* leader,
                                float speed, float distance, float time) const {
        switch (profile.kind) {
        case Profile::Kind::Hold:
            return 0;
        case Profile::Kind::Accelerate:
            return speed < cruise_ ? profile.rate : 0;
        case Profile::Kind::Brake:
            return -profile.rate;
        case Profile::Kind::Stop:
            return time < profile.release ? 0 : -profile.rate;
        case Profile::Kind::StopAfterAccelerating:
            if (time >= profile.release) return -brake_;
            return speed < cruise_ ? profile.rate : 0;
        case Profile::Kind::Wait:
            if (time < profile.release) return -brake_;
            return speed < cruise_ ? profile.rate : 0;
        case Profile::Kind::Follow:
            if (!leader) return speed < cruise_ ? accel_ : 0;
            return followAcceleration(*leader, profile, speed, distance, time);
        }
        return 0;
    }

    float evaluate(const TimeGrid& grid, const Prediction& p, float offset, const Profile& profile,
                   const Leader* leader, std::vector<Point>& path, Rejections& rejected) const {
        constexpr float invalid = std::numeric_limits<float>::infinity();
        path.assign(1, Point{});
        path.front().speed = p.ego_speed;
        const float reference_speed = std::max({cruise_, p.ego_speed, leader ? leader->speed : 0.f, 2.f});
        const float lateral_accel = std::max(lateral_, .1f);
        const float transition = std::max(
            8.f, reference_speed * std::sqrt(kLaneShapePeak * std::abs(offset) / lateral_accel));
        const float blend = route_.feasible
            ? std::min(std::max(1.f, remaining_),
                       std::clamp(reference_speed * 1.2f, 8.f, 25.f))
            : 0.f;
        const auto base = route_.feasible
            ? routeReference(0, offset, transition, blend)
            : std::pair<float, float>{0, 0};
        const auto relative = [&](float distance) {
            auto point = routeReference(distance, offset, transition, blend);
            point.first -= base.first;
            point.second -= base.second;
            return point;
        };
        const auto blend_end = relative(blend);
        const auto blend_before = relative(std::max(0.f, blend - .25f));
        const auto blend_after = relative(std::min(std::max(0.f, remaining_), blend + .25f));
        const float blend_dx = blend_after.first - blend_before.first;
        const float blend_dy = blend_after.second - blend_before.second;
        const float blend_heading = std::hypot(blend_dx, blend_dy) > 1e-5f
            ? std::atan2(blend_dy, blend_dx)
            : std::atan2(blend_end.second, blend_end.first);
        const float chord = std::max(.05f, std::hypot(blend_end.first, blend_end.second));
        const float m0x = chord, m0y = 0;
        const float m1x = chord * std::cos(blend_heading);
        const float m1y = chord * std::sin(blend_heading);
        float score = 0, distance = 0;
        for (int i = 0; i < p.steps; ++i) {
            const auto& prev = path.back();
            Point q;
            q.relative_time = (i + 1) * p.dt;
            const float requested = candidateAcceleration(
                profile, p, leader, prev.speed, distance, i * p.dt);
            q.speed = std::clamp(prev.speed + p.dt * requested, 0.f, std::max(prev.speed, cruise_));
            if (route_.feasible) {
                // Leave room for this interval and a full stop after it.
                const float budget = std::max(0.f, remaining_ - distance - .4f);
                const float dv = brake_ * p.dt;
                const float sum = budget / p.dt - .5f * prev.speed;
                const float n = std::floor(std::sqrt(.25f + 2 * std::max(0.f, sum) / dv) - .5f);
                const float cap = sum / (n + 1) + .5f * n * dv;
                if (prev.speed - dv > cap + 1e-4f || sum < -1e-4f) {
                    ++rejected.limits;
                    return invalid;
                }
                q.speed = std::min(q.speed, std::max(0.f, cap));
            }
            q.acceleration = (q.speed - prev.speed) / p.dt;
            const float ds = (prev.speed + q.speed) * .5f * p.dt;
            distance += ds;
            if (route_.feasible) {
                if (distance < blend) {
                    const float u = std::clamp(distance / blend, 0.f, 1.f);
                    const float u2 = u * u, u3 = u2 * u;
                    const float h10 = u3 - 2 * u2 + u;
                    const float h01 = -2 * u3 + 3 * u2;
                    const float h11 = u3 - u2;
                    q.x = h10 * m0x + h01 * blend_end.first + h11 * m1x;
                    q.y = h10 * m0y + h01 * blend_end.second + h11 * m1y;
                    const float dh10 = 3 * u2 - 4 * u + 1;
                    const float dh01 = -6 * u2 + 6 * u;
                    const float dh11 = 3 * u2 - 2 * u;
                    q.heading = std::atan2(dh10 * m0y + dh01 * blend_end.second + dh11 * m1y,
                                           dh10 * m0x + dh01 * blend_end.first + dh11 * m1x);
                } else {
                    const auto point = relative(distance);
                    const auto before = relative(std::max(0.f, distance - .15f));
                    const auto after = relative(std::min(std::max(0.f, remaining_), distance + .15f));
                    q.x = point.first;
                    q.y = point.second;
                    const float dx = after.first - before.first;
                    const float dy = after.second - before.second;
                    q.heading = std::hypot(dx, dy) > 1e-5f
                        ? std::atan2(dy, dx)
                        : prev.heading;
                }
                const float bu = blend > 1e-4f ? std::clamp(distance / blend, 0.f, 1.f) : 1.f;
                const float decay =
                    1.f - bu * bu * bu * (10.f + bu * (-15.f + 6.f * bu));
                const float lv = std::clamp(distance / transition, 0.f, 1.f);
                const float lane = offset * lv * lv * lv * (10.f + lv * (-15.f + 6.f * lv));
                if (std::abs(ego_cross_ * decay + lane) + width_ * .5f > lane_ + 1e-4f) {
                    ++rejected.bounds;
                    return invalid;
                }
            } else {
                const float t = std::min(1.f, distance / transition);
                const float slope = offset * 30 * t * t * (1 - t) * (1 - t) / transition;
                q.heading = std::asin(std::clamp(slope, -1.f, 1.f));
                const float mid = .5f * (q.heading + prev.heading);
                q.x = prev.x + ds * std::cos(mid);
                q.y = prev.y + ds * std::sin(mid);
            }
            q.curvature = ds > 1e-5f ? std::remainder(q.heading - prev.heading, 2 * kPi) / ds : 0;
            const float peak = std::max(q.speed, prev.speed);
            if (std::abs(q.curvature) > 1.f / radius_ ||
                std::abs(q.curvature) * peak * peak > lateral_) {
                ++rejected.lateral;
                return invalid;
            }
            const float sag = ds * std::abs(q.heading - prev.heading) * .25f;
            bool blocked = false;
            const float left = route_.feasible ? 1e5f : lane_;
            const float right = route_.feasible ? -1e5f : -lane_;
            const bool dynamic_clear = sweep(
                grid.map, {prev.x, prev.y, prev.heading, sag}, {q.x, q.y, q.heading, sag},
                length_, width_, left, right, false, [&](size_t k) {
                    if (grid.dynamic(i, k)) {
                        blocked = true;
                        ++rejected.moving;
                        return false;
                    }
                    return true;
                });
            if (!dynamic_clear) {
                if (!blocked) ++rejected.bounds;
                return invalid;
            }
            const float path_margin = stoppingMargin(p.ego_speed);
            const float shift = .5f * path_margin;
            const auto shifted = [&](const Point& point) {
                return core::ForecastState{
                    point.x + shift * std::cos(point.heading),
                    point.y + shift * std::sin(point.heading), point.heading, sag};
            };
            float risk = 0;
            blocked = false;
            const bool static_clear = sweep(
                grid.map, shifted(prev), shifted(q), length_ + path_margin, width_, left, right,
                false, [&](size_t k) {
                    const float cost = grid.map.cost_2d[k];
                    if (cost >= grid.map.lethal_threshold) {
                        blocked = true;
                        ++rejected.stationary;
                        return false;
                    }
                    risk = std::max(risk, cost);
                    return true;
                });
            if (!static_clear) {
                if (!blocked) ++rejected.bounds;
                return invalid;
            }
            const float deviation = route_.feasible ? routeError(q, distance) : .16f * std::abs(q.y);
            const float lateral_penalty = route_.feasible ? 0.f : .1f * std::abs(q.y);
            score += p.dt * (risk * 3.f + lateral_penalty + .12f * deviation +
                             .2f * q.acceleration * q.acceleration);
            path.push_back(q);
        }
        // A finite horizon must still leave room to stop for a known static
        // obstacle. Without this check, a keep-speed profile can legally creep
        // forward forever while each individual 3 second window remains clear.
        const auto& last = path.back();
        const float stop_distance = last.speed * last.speed / (2.f * brake_);
        const float margin = stoppingMargin(p.ego_speed);
        const float c = std::cos(last.heading), s = std::sin(last.heading);
        const core::ForecastState stop_start{
            last.x + .5f * margin * c, last.y + .5f * margin * s, last.heading, 0};
        const core::ForecastState stop_end{
            stop_start.x + stop_distance * c, stop_start.y + stop_distance * s, last.heading, 0};
        if (!sweep(grid.map, stop_start, stop_end, length_ + margin, width_, 1e5f, -1e5f, true,
                   [&](size_t k) {
                       if (grid.map.cost_2d[k] >= grid.map.lethal_threshold) {
                           ++rejected.stationary;
                           return false;
                       }
                       return true;
                   }))
            return invalid;
        const float end_deviation = route_.feasible ? routeError(path.back(), distance)
                                                    : .3f * std::abs(path.back().y);
        return score - distance + .45f * end_deviation;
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
        Rejections rejected;
        const Profile profiles[] = {
            {Profile::Kind::Hold},
            {Profile::Kind::Accelerate, accel_},
            {Profile::Kind::Accelerate, accel_ * .5f},
            {Profile::Kind::Brake, brake_ * .5f},
            {Profile::Kind::Brake, brake_},
            {Profile::Kind::Stop, brake_, .4f},
            {Profile::Kind::Stop, brake_, .8f},
            {Profile::Kind::Stop, brake_, 1.2f},
            {Profile::Kind::Stop, brake_, 1.6f},
            {Profile::Kind::Stop, brake_, 2.f},
            {Profile::Kind::Stop, brake_, 2.4f},
            {Profile::Kind::StopAfterAccelerating, accel_, .4f},
            {Profile::Kind::StopAfterAccelerating, accel_, .8f},
            {Profile::Kind::StopAfterAccelerating, accel_, 1.2f},
            {Profile::Kind::StopAfterAccelerating, accel_, 1.4f},
            {Profile::Kind::StopAfterAccelerating, accel_, 1.8f},
            {Profile::Kind::StopAfterAccelerating, accel_, 2.f},
            {Profile::Kind::StopAfterAccelerating, accel_, 2.4f},
            {Profile::Kind::StopAfterAccelerating, accel_, 2.6f},
            {Profile::Kind::Wait, accel_, .6f},
            {Profile::Kind::Wait, accel_, 1.2f},
            {Profile::Kind::Wait, accel_, 2.f},
        };
        for (float y : {0.f, -1.f, 1.f, -2.f, 2.f, -3.f, 3.f}) {
            if (std::abs(y) + width_ * .5f > lane_ + 1e-4f) continue;
            const Leader leader = findLeader(p, y);
            std::vector<Profile> choices(profiles, profiles + sizeof(profiles) / sizeof(profiles[0]));
            if (leader.id != -1 || std::isfinite(leader.gap)) {
                choices.push_back({Profile::Kind::Follow, accel_, 0, headway_, false});
                choices.push_back({Profile::Kind::Follow, accel_, 0, headway_ * .65f, true});
            }
            for (const auto& profile : choices) {
                float score = evaluate(grid, p, y, profile, std::isfinite(leader.gap) ? &leader : nullptr,
                                       trial, rejected);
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
        LOG_INFO_FMT("[SpaceTime] frame={} status={} points={} distance={:.2f} lateral={:.2f} "
                     "speed={:.2f} plan_ms={:.2f} "
                     "rejected(lateral={},bounds={},limits={},static={},moving={})",
                     p.frame_id, plan->planning_status, plan->trajectory.size(),
                     plan->is_feasible ? plan->trajectory.back().x : 0.f,
                     plan->is_feasible ? plan->trajectory.back().y : 0.f,
                     plan->is_feasible ? plan->trajectory.back().speed : 0.f, ms,
                     rejected.lateral, rejected.bounds, rejected.limits, rejected.stationary,
                     rejected.moving);
        broadcast(plan);
    }

    std::unique_ptr<PerceptionRecorder> recorder_;
    navigation::GlobalRoute route_;
    navigation::Pose2D origin_;
    double progress_ = -1;
    float remaining_ = 0;
    float ego_cross_ = 0;
    float length_, width_, radius_, lane_, cruise_, accel_, brake_, lateral_;
    float standstill_, stop_margin_, headway_, comfort_;
};
view::Register<SpacetimePlanner> planner("spacetime_planner");
} // namespace
} // namespace lidar_core::nodes::dynamic
