#include "frame_pair.h"

#include <algorithm>
#include <map>
#include <fstream>

namespace lidar_core::nodes::dynamic {
namespace {
struct Actor {
    core::Detection box;
    float x, y, z, yaw, turn;
    uint64_t time;
    bool moving;
};

class MotionPredictor final : public FramePair<core::DetectionPacket, core::EgoPosePacket> {
public:
    explicit MotionPredictor(const nlohmann::json& p)
        : FramePair("MotionPredictor"), dt_(p.value("dt", .2f)), steps_(p.value("steps", 15)),
          coast_(p.value("coast_seconds", .6f)), confirm_(p.value("confirm_motion", false)),
          stable_(p.value("stable_motion", false)) {
        if (!(dt_ >= .05f && dt_ <= .5f && steps_ >= 2 && steps_ <= 60 && dt_ * steps_ <= 6 &&
              coast_ >= 0 && coast_ <= 1.5f))
            throw std::invalid_argument("invalid prediction horizon");
        const auto file = p.value("evaluation_file", std::string{});
        if (!file.empty()) {
            metrics_.exceptions(std::ios::badbit | std::ios::failbit);
            metrics_.open(file);
        }
    }

private:
    void record(const core::DetectionPacket& tracks, const core::PredictionPacket& out) {
        nlohmann::json frame = {{"frame", out.frame_id},
                                {"time", out.timestamp_ns},
                                {"dt", dt_},
                                {"steps", steps_},
                                {"objects", nlohmann::json::array()}};
        for (const auto& b : tracks.detections) {
            nlohmann::json samples = nlohmann::json::array();
            for (const auto& a : out.moving)
                if (a.id == b.track_id)
                    for (const auto& q : a.samples)
                        samples.push_back({q.x, q.y});
            frame["objects"].push_back({{"id", b.track_id},
                                        {"class", b.class_id},
                                        {"center", {b.x, b.y}},
                                        {"forecast", samples},
                                        {"age", b.track_age},
                                        {"speed", b.speed},
                                        {"extent", {b.w, b.l}},
                                        {"yaw", b.rt},
                                        {"pillar_supported", b.pillar_supported}});
        }
        metrics_ << frame.dump() << '\n';
    }

    void reset() override {
        previous_ = {};
        actors_.clear();
    }

    void process(const core::DetectionPacket& tracks, const core::EgoPosePacket& pose) override {
        if (!pose.valid || pose.degraded || !core::isFiniteTransform(pose.transform)) {
            reset();
            auto out = std::make_shared<core::PredictionPacket>();
            out->frame_id = pose.frame_id;
            out->timestamp_ns = pose.timestamp_ns;
            out->dispatch_time = pose.dispatch_time;
            out->pose = pose;
            out->dt = dt_;
            out->steps = steps_;
            broadcast(out);
            return;
        }
        if (!continuous(pose, previous_)) reset();
        auto out = std::make_shared<core::PredictionPacket>();
        out->frame_id = pose.frame_id;
        out->timestamp_ns = pose.timestamp_ns;
        out->dispatch_time = pose.dispatch_time;
        out->pose = pose;
        out->dt = dt_;
        out->steps = steps_;
        const auto local = inverse(pose.transform);
        const float yaw = core::yawFromTransform(pose.transform);
        if (previous_.valid) {
            const auto delta = core::composeTransform(local, previous_.transform);
            const double seconds = (pose.timestamp_ns - previous_.timestamp_ns) * 1e-9;
            out->ego_speed = std::max(0., -delta[3] / seconds);
        }
        for (auto& b : tracks.detections) {
            if (!b.track_active || b.track_id < 0 || b.track_age < 2) continue;
            if (!(b.w > 0 && b.l > 0 && b.h > 0 && b.speed >= 0 && b.speed <= 60 &&
                  std::isfinite(b.x + b.y + b.z + b.w + b.l + b.h + b.rt + b.heading + b.score)))
                throw std::runtime_error("invalid motion sample");
            auto prev = actors_.find(b.track_id);
            const bool known = prev != actors_.end();
            // Hysteresis keeps parked objects with sub-voxel jitter in the static layer.
            const bool was_moving = known && prev->second.moving;
            bool moving = b.speed >= (was_moving ? .4f : .85f);
            // Ignore a single noisy velocity update at low speed. A fast target
            // can still enter the forecast on its first velocity observation.
            if (confirm_ && moving && !was_moving && b.speed < 3.f) {
                moving = known && prev->second.time == previous_.timestamp_ns &&
                         prev->second.box.speed >= .85f &&
                         std::cos(b.heading - prev->second.box.heading) >= .7f;
            }
            // A jump between two isolated boxes is weak evidence of motion.
            // Defer uncertain first velocity estimates for one observation.
            if (stable_ && moving && !was_moving && b.speed >= 3.f && b.track_age == 2) {
                const float transverse = std::abs(std::sin(b.heading - yaw - b.rt));
                moving = b.class_id == 0 && b.speed >= 5.f && transverse < .35f &&
                         (b.pillar_supported || (b.w >= 3 && b.w <= 6 && b.l >= 1.3f));
            }
            float heading = b.heading;
            if (stable_ && moving && b.class_id == 0 && b.w > 1.5f * b.l && b.speed >= 2.f) {
                // Blend only a consistent box axis, which is defined modulo pi.
                const float offset = std::remainder(b.rt + yaw - b.heading, float(M_PI));
                if (std::abs(offset) < .5f) heading += .35f * offset;
            }
            float turn = 0;
            if (known && b.class_id == 0 && b.speed >= 2 && prev->second.moving) {
                const auto& old = prev->second;
                const float elapsed = (pose.timestamp_ns - old.time) * 1e-9;
                const float rate = std::remainder(heading - old.box.heading, 2.f * float(M_PI)) / elapsed;
                if (std::abs(rate) < 1.f) turn = std::clamp(.5f * (rate + old.turn), -.55f, .55f);
                if (stable_) {
                    // Suppress curvature inferred from a single noisy heading.
                    const float limit = std::min(.35f, 3.f / b.speed);
                    turn = std::clamp(.25f * turn + .5f * old.turn, -limit, limit);
                }
            }
            Actor a{b, 0, 0, 0, b.rt + yaw, turn, pose.timestamp_ns, moving};
            core::transformPoint(pose.transform, b.x, b.y, b.z, a.x, a.y, a.z);
            a.box.heading = heading;
            actors_[b.track_id] = a;
        }
        for (auto it = actors_.begin(); it != actors_.end();) {
            const auto& a = it->second;
            float gap = (pose.timestamp_ns - a.time) * 1e-9;
            if (gap > coast_) {
                it = actors_.erase(it);
                continue;
            }
            ++it;
            if (!a.moving) continue;
            const auto& b = a.box;
            const float confidence =
                std::clamp(b.score, 0.f, 1.f) * std::min(1.f, b.track_age / 4.f) * std::exp(-gap);
            core::Forecast f{b.track_id, b.class_id, b.w, b.l, confidence, gap > 0, b.z, b.h, {}, b.speed};
            f.samples.reserve(steps_ + 1);
            for (int k = 0; k <= steps_; ++k) {
                const float t = k * dt_ + gap;
                // CV is the zero turn-rate limit of the circular arc integral.
                const float half = .5f * a.turn * t;
                const float travel = b.speed * t * (std::abs(half) < 1e-4f ? 1.f : std::sin(half) / half);
                const float angle = b.heading + half;
                float x, y, z;
                core::transformPoint(local, a.x + travel * std::cos(angle), a.y + travel * std::sin(angle),
                                     a.z, x, y, z);
                float margin = .15f + t * ((b.class_id == 1 ? .38f : .18f) + .2f * (1 - confidence));
                f.samples.push_back({x, y, a.yaw + a.turn * t - yaw, margin});
            }
            out->moving.push_back(std::move(f));
        }
        if (metrics_.is_open()) record(tracks, *out);
        for (const auto& box : tracks.detections) {
            if (!box.pillar_supported) continue;
            const auto it = actors_.find(box.track_id);
            if (it == actors_.end() || !it->second.moving) out->stationary.push_back(box);
        }
        previous_ = pose;
        LOG_INFO_FMT("[Prediction] frame={} moving={} ego_speed={:.2f}", pose.frame_id, out->moving.size(),
                     out->ego_speed);
        broadcast(out);
    }
    std::ofstream metrics_;
    float dt_;
    int steps_;
    float coast_;
    bool confirm_, stable_;
    core::EgoPosePacket previous_;
    std::map<int, Actor> actors_;
};
view::Register<MotionPredictor> predictor("motion_predictor");
} // namespace
} // namespace lidar_core::nodes::dynamic
