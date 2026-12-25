#include "ocsort_adapter.h"
#include "lapjv.hpp"
#include "nodes/registry/configured_node.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "3rd_party/log_mgr/log_mgr.h"

#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <map>

namespace lidar_core::nodes {
namespace {
using Boxes = core::DetectionPacket;
using Pose = core::EgoPosePacket;

struct Position {
    float x, y;
    uint64_t ns;
};

// Independent position/velocity Kalman filters in world axes. Use sensor
// intervals even when replay is accelerated or one measurement is missed.
struct Axis {
    float x = 0, v = 0, xx = .09f, xv = 0, vv = 25;
    void correct(float observation, float dt) {
        const float t2 = dt * dt;
        const float a = xx + 2 * dt * xv + t2 * vv + t2 * t2;
        const float b = xv + dt * vv + 2 * t2 * dt;
        const float error = observation - (x + dt * v);
        const float scale = 1.f / (a + .09f);
        x += dt * v + a * scale * error;
        v += b * scale * error;
        xx = .09f * a * scale;
        xv = .09f * b * scale;
        vv = std::max(0.f, vv + 4 * t2 - b * b * scale);
    }
};

struct Track {
    Axis x, y;
    float w = 0, l = 0, angle = 0;
    int missed = 0;
    int id = -1;
    int age = 0;
    std::deque<Position> samples;

    // The short-window slope damps jumps when the visible footprint changes.
    // Keep part of the Kalman velocity to respond to acceleration.
    void smoothVelocity(core::Detection& b) const {
        if (samples.size() < 3 || samples.back().ns - samples.front().ns > 2000000000ULL) return;
        float sx = 0, sy = 0, weight = 0;
        for (size_t i = 1; i < samples.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                const float dt = (samples[i].ns - samples[j].ns) * 1e-9;
                sx += dt * (samples[i].x - samples[j].x);
                sy += dt * (samples[i].y - samples[j].y);
                weight += dt * dt;
            }
        }
        b.vx = .3f * b.vx + .7f * sx / weight;
        b.vy = .3f * b.vy + .7f * sy / weight;
        // Reversing centroid jitter must not look like sustained velocity.
        const auto& a = samples.front();
        const auto& z = samples.back();
        const float net = std::hypot(z.x - a.x, z.y - a.y) / ((z.ns - a.ns) * 1e-9);
        const float scale = std::min(1.f, (net + .15f) / std::max(.01f, std::hypot(b.vx, b.vy)));
        b.vx *= scale;
        b.vy *= scale;
    }
};

class InstanceTracker final : public core::Node {
public:
    explicit InstanceTracker(const nlohmann::json& params)
        : Node("OccupancyInstanceTracker"), iou_(params.value("iou_threshold", .12f)),
          max_missed_(params.value("max_missed", 0)), motion_(params.value("motion_association", false)) {
        if (max_missed_ < 0 || max_missed_ > 5) throw std::invalid_argument("invalid track retention");
        if (!(iou_ > 0 && iou_ < 1)) throw std::invalid_argument("invalid occupancy tracking IoU");
    }
    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override {
        running_ = false;
        pose_.reset();
        boxes_.reset();
        reset();
    }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!running_ || !packet || !packet->timestamp_ns)
            throw std::runtime_error("occupancy tracking requires sensor timestamps");
        if (auto pose = std::dynamic_pointer_cast<Pose>(packet); pose && !pose_)
            pose_ = pose;
        else if (auto boxes = std::dynamic_pointer_cast<Boxes>(packet); boxes && !boxes_)
            boxes_ = boxes;
        else
            throw std::runtime_error("unexpected or duplicate occupancy tracking input");
        if (!pose_ || !boxes_) return;
        auto pose = std::move(pose_);
        auto boxes = std::move(boxes_);
        if (pose->frame_id != boxes->frame_id || pose->timestamp_ns != boxes->timestamp_ns)
            throw std::runtime_error("misaligned occupancy tracking pose");
        if (!pose->valid || pose->degraded || !core::isFiniteTransform(pose->transform)) {
            reset();
            for (auto& box : boxes->detections) {
                box.track_id = -1;
                box.track_age = 0;
                box.track_active = false;
                box.vx = box.vy = box.speed = 0.0f;
            }
            broadcast(boxes);
            return;
        }
        if (pose->reset_map || pose->frame_id != previous_ + 1 || pose->timestamp_ns <= time_ ||
            pose->timestamp_ns - time_ > 1500000000ULL)
            reset();
        const auto start = std::chrono::steady_clock::now();
        update(*boxes, *pose);
        previous_ = pose->frame_id;
        time_ = pose->timestamp_ns;
        int tracked = 0, measured = 0;
        for (const auto& b : boxes->detections) {
            tracked += b.track_active;
            measured += b.track_age > 1;
        }
        const auto ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        LOG_INFO_FMT("[InstanceTracks] frame={} tracked={} speeds={} track_ms={:.2f}", boxes->frame_id,
                     tracked, measured, ms);
        broadcast(boxes);
    }

private:
    void reset() {
        for (auto& tracker : trackers_)
            tracker.reset();
        history_.clear();
        time_ = 0;
    }

    // Positive local OC-SORT ID, negative retained track ID, or 0 for no match.
    using Key = std::pair<int, int>;

    // Score in the world frame. OC-SORT's proposal has priority but cannot
    // authorize a large jump. A missed frame can only use motion evidence.
    static float associationCost(const Track& old, const core::Detection& d, bool same, float dt) {
        if (!(dt > 0 && dt <= 1.5f) || (old.missed && old.age < 2)) return 2;
        const float dx = d.x - old.x.x, dy = d.y - old.y.x;
        const float distance = std::hypot(dx, dy);
        const int type = d.class_id;
        // In class order: vehicles, pedestrians and two-wheelers.
        constexpr std::array<float, 3> maxSpeed{40.f, 4.f, 16.f};
        constexpr std::array<float, 3> positionGate{1.5f, .8f, 1.f};
        constexpr std::array<float, 3> initialSpeed{2.f, 1.5f, 5.f};
        if (distance > .6f + maxSpeed[type] * dt || distance > 55 * dt) return 2;

        if (!(old.w > 0 && old.l > 0 && d.w > 0 && d.l > 0)) return 2;
        const float sizeChange = std::abs(std::log(d.w / old.w)) + std::abs(std::log(d.l / old.l));
        const float error = std::hypot(dx - dt * old.x.v, dy - dt * old.y.v);
        const float base = positionGate[type];
        if (old.missed && error > base) return 2;
        if (type == 1 && !same && distance > .55f + 2.f * dt) return 2;
        // Preserve a plausible OC-SORT match even when the shape changes
        // between a partial occupancy cluster and a full detector box.
        if (same && error <= 2 * base + dt && distance <= base * 2 + dt * std::hypot(old.x.v, old.y.v))
            return .1f * std::min(1.f, error / base);

        float gate = base + std::min(1.5f, dt * dt * 3);
        if (old.age == 1) {
            gate = base + dt * initialSpeed[type];
            if (type == 0 && distance > gate) {
                // A car can move by more than its length before a second
                // measurement. Only allow long steps along both box axes.
                const auto lateral = [&](float yaw) {
                    return std::abs(dy * std::cos(yaw) - dx * std::sin(yaw));
                };
                if (sizeChange > .6f || lateral(old.angle) > 1.4f || lateral(d.rt) > 1.4f ||
                    distance > std::min(8.f, 1.f + 13.f * dt))
                    return 2;
                return .73f + .02f * distance + .1f * sizeChange;
            }
        }
        if (error > gate) return 2;
        return .35f + .38f * error / gate + std::min(.2f, .1f * sizeChange) + .04f * old.missed;
    }

    std::vector<Key> associate(int type, const std::vector<core::Detection>& world, uint64_t time) const {
        std::vector<Key> keys;
        for (const auto& [key, track] : history_)
            if (key.first == type) keys.push_back(key);
        std::vector<Key> matches(world.size(), Key{type, 0});
        if (keys.empty()) return matches;
        std::vector<std::vector<float>> cost(world.size(), std::vector<float>(keys.size(), 2));
        for (size_t col = 0; col < keys.size(); ++col) {
            const auto& track = history_.at(keys[col]);
            const float dt = (time - track.samples.back().ns) * 1e-9;
            for (size_t row = 0; row < world.size(); ++row) {
                const auto& d = world[row];
                if (d.track_id < 0) continue;
                cost[row][col] = associationCost(track, d, d.track_id == keys[col].second, dt);
            }
        }
        // LAPJV with dummy assignments allows either side to stay unmatched.
        std::vector<int> rows, cols;
        execLapjv(cost, rows, cols, true, 1.f, false);
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i] >= 0 && cost[i][rows[i]] < 1.f) matches[i] = keys[rows[i]];
        return matches;
    }

    void update(Boxes& packet, const Pose& pose) {
        // OC-SORT expects positive image coordinates and uses negative values
        // for missing observations. Keep a fixed origin throughout a sequence.
        if (!time_ || std::abs(pose.transform[3] - origin_x_) > 500 ||
            std::abs(pose.transform[7] - origin_y_) > 500) {
            reset();
            origin_x_ = pose.transform[3];
            origin_y_ = pose.transform[7];
        }
        decltype(history_) next;
        for (int type = 0; type < 3; ++type) {
            std::vector<core::Detection> world;
            std::vector<size_t> indices;
            for (size_t i = 0; i < packet.detections.size(); ++i) {
                const auto& b = packet.detections[i];
                if (b.class_id != type) continue;
                indices.push_back(i);
                auto& d = world.emplace_back(b);
                core::transformPoint(pose.transform, b.x, b.y, b.z, d.x, d.y, d.z);
                d.x += 1024.f - origin_x_;
                d.y += 1024.f - origin_y_;
                const float angle = b.rt + core::yawFromTransform(pose.transform);
                const float c = std::abs(std::cos(angle)), s = std::abs(std::sin(angle));
                // The fusion node already applied class-specific score gates.
                // Keep the raw detector score on b for reporting and prediction.
                if (b.pillar_supported) d.score = std::max(d.score, .31f);
                // OC-SORT uses world-aligned rectangles.
                if (motion_) d.rt = angle;
                d.w = c * b.w + s * b.l + .4f;
                d.l = s * b.w + c * b.l + .4f;
            }
            auto& tracker = trackers_[type];
            if (world.empty()) {
                tracker.reset();
                continue;
            }
            if (!tracker) {
                tracker = std::make_unique<OCSortAdapter>();
                tracker->init(.3f, 1, 0, iou_);
            }
            tracker->update(world);
            // Only OC-SORT uses axis-aligned extents. Compare physical dimensions
            // for the motion check so rotating the ego cannot change the score.
            if (motion_) {
                for (size_t j = 0; j < world.size(); ++j) {
                    const auto& b = packet.detections[indices[j]];
                    world[j].w = b.w;
                    world[j].l = b.l;
                }
            }
            const auto matches = motion_ ? associate(type, world, packet.timestamp_ns) : std::vector<Key>{};
            for (size_t j = 0; j < world.size(); ++j) {
                auto& b = packet.detections[indices[j]];
                const auto& d = world[j];
                if (d.track_id < 0) continue;
                const auto key = std::make_pair(type, d.track_id);
                auto& track = next[key];
                auto match = history_.find(motion_ ? matches[j] : key);
                // A class with no observations restarts OC-SORT. Recover a
                // mature track only inside a small predicted position gate.
                if (!motion_ && max_missed_ && match == history_.end()) {
                    float best = type == 0 ? 1.5f : .8f;
                    for (auto it = history_.begin(); it != history_.end(); ++it) {
                        const Track& old = it->second;
                        if (it->first.first != type || old.age < 2 || !old.missed) continue;
                        const float dt = (packet.timestamp_ns - old.samples.back().ns) * 1e-9;
                        const float error =
                            std::hypot(old.x.x + dt * old.x.v - d.x, old.y.x + dt * old.y.v - d.y);
                        if (dt <= 1.5f && error < best) {
                            best = error;
                            match = it;
                        }
                    }
                }
                if (match != history_.end()) {
                    track = std::move(match->second);
                    history_.erase(match);
                }
                if (!track.age) {
                    track.id = next_id_++;
                    track.x.x = d.x;
                    track.y.x = d.y;
                } else if (max_missed_ || motion_) {
                    float dt = (packet.timestamp_ns - track.samples.back().ns) * 1e-9;
                    track.x.correct(d.x, dt);
                    track.y.correct(d.y, dt);
                }
                track.w = d.w;
                track.l = d.l;
                track.angle = d.rt;
                track.missed = 0;
                b.track_id = track.id;
                b.track_active = true;
                b.track_age = ++track.age;
                auto& samples = track.samples;
                samples.push_back({d.x, d.y, packet.timestamp_ns});
                if (samples.size() > 4) samples.pop_front();
                if (samples.size() == 1) continue;
                const auto& first = samples.front();
                const double dt = (packet.timestamp_ns - first.ns) * 1e-9;
                b.vx = (max_missed_ || motion_) ? track.x.v : (d.x - first.x) / dt;
                b.vy = (max_missed_ || motion_) ? track.y.v : (d.y - first.y) / dt;
                if (motion_) track.smoothVelocity(b);
                b.speed = std::hypot(b.vx, b.vy);
                b.heading = std::atan2(b.vy, b.vx);
            }
        }
        for (auto& [key, track] : history_) {
            if (++track.missed <= max_missed_ &&
                packet.timestamp_ns - track.samples.back().ns < 1500000000) {
                // OC-SORT can restart its local ID counter after an empty frame.
                // Retained tracks must only be recovered by the position gate.
                next.emplace(std::make_pair(key.first, -track.id), std::move(track));
            }
        }
        history_ = std::move(next);
    }
    float iou_, origin_x_ = 0, origin_y_ = 0;
    int max_missed_;
    bool motion_;
    uint64_t previous_ = 0, time_ = 0;
    std::array<std::unique_ptr<OCSortAdapter>, 3> trackers_;
    int next_id_ = 1;
    std::map<Key, Track> history_;
    std::shared_ptr<Pose> pose_;
    std::shared_ptr<Boxes> boxes_;
};
view::Register<InstanceTracker> registration("occupancy_instance_tracker");
} // namespace
} // namespace lidar_core::nodes
