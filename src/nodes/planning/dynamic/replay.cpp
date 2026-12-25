#include "replay.h"
#include <nlohmann/json.hpp>

namespace lidar_core::nodes::dynamic {
using Json = nlohmann::json;

PerceptionRecorder::PerceptionRecorder(const std::string& path, const std::string& frame)
    : frame_(frame) {
    if (frame.empty()) throw std::invalid_argument("record_frame required for perception recording");
    output_.exceptions(std::ios::badbit | std::ios::failbit);
    output_.open(path);
}

void PerceptionRecorder::write(const Map& m, const Prediction& p) {
    const auto& t = p.pose.transform;
    if (!p.pose.valid || p.pose.degraded || p.pose.reset_map)
        throw std::runtime_error("Cannot record perception without continuous world pose");
    Json row = {{"frame", frame_}, {"id", p.frame_id}, {"time_ns", p.timestamp_ns},
                {"pose", {t[3], t[7], std::atan2(t[4], t[0])}},
                {"dt", p.dt}, {"steps", p.steps},
                {"width", m.width}, {"height", m.height}, {"resolution", m.resolution},
                {"origin", {m.origin_x, m.origin_y}}, {"threshold", m.lethal_threshold},
                {"cost", m.cost_2d}, {"stationary", Json::array()}, {"moving", Json::array()}};
    for (const auto& b : p.stationary)
        row["stationary"].push_back({b.x, b.y, b.rt, b.w, b.l});
    for (const auto& a : p.moving) {
        Json samples = Json::array();
        for (const auto& q : a.samples)
            samples.push_back({q.x, q.y, q.yaw, q.margin});
        row["moving"].push_back({{"id", a.id}, {"w", a.w}, {"l", a.l}, {"samples", std::move(samples)}});
    }
    output_ << row.dump() << '\n';
}

PerceptionReplay::PerceptionReplay(const std::string& path, const std::string& frame)
    : input_(path), frame_(frame) {
    readNext();
    if (next_.is_null()) throw std::runtime_error("Empty perception replay");
    first_ns_ = next_ns_;
}

void PerceptionReplay::readNext() {
    std::string line;
    if (!std::getline(input_, line)) {
        if (!input_.eof()) throw std::runtime_error("Cannot read perception replay");
        next_ = nullptr;
        return;
    }
    next_ = Json::parse(line);
    if (next_.at("frame") != frame_) throw std::runtime_error("Perception map frame mismatch");
    const auto& stamp = next_.at("time_ns");
    if (!stamp.is_number_unsigned() || stamp.get<uint64_t>() <= next_ns_)
        throw std::runtime_error("Invalid perception timestamp order");
    next_ns_ = stamp.get<uint64_t>();
}

void PerceptionReplay::activate() {
    auto& obs = frames_.emplace_back();
    const auto& r = next_;
    id_ = r.at("id");
    obs.x = r.at("pose").at(0);
    obs.y = r.at("pose").at(1);
    obs.yaw = r.at("pose").at(2);
    if (!std::isfinite(obs.x + obs.y + obs.yaw)) throw std::runtime_error("Invalid perception pose");
    obs.map.width = r.at("width");
    obs.map.height = r.at("height");
    obs.map.origin_x = r.at("origin").at(0);
    obs.map.origin_y = r.at("origin").at(1);
    obs.map.resolution = r.at("resolution");
    obs.map.lethal_threshold = r.at("threshold");
    r.at("cost").get_to(obs.map.cost_2d);
    obs.prediction.dt = r.at("dt");
    obs.prediction.steps = r.at("steps");
    if (!r.at("stationary").is_array() || !r.at("moving").is_array())
        throw std::runtime_error("Missing perception objects");
    for (const auto& b : r.at("stationary")) {
        auto& box = obs.prediction.stationary.emplace_back();
        box.x = b.at(0);
        box.y = b.at(1);
        box.rt = b.at(2);
        box.w = b.at(3);
        box.l = b.at(4);
    }
    for (const auto& a : r.at("moving")) {
        auto& actor = obs.prediction.moving.emplace_back();
        actor.id = a.at("id");
        actor.w = a.at("w");
        actor.l = a.at("l");
        for (const auto& q : a.at("samples"))
            actor.samples.push_back({q.at(0), q.at(1), q.at(2), q.at(3)});
    }
    obs.grid = std::make_unique<TimeGrid>(obs.map, obs.prediction);
    obs.time = (next_ns_ - first_ns_) * 1e-9;
}

double PerceptionReplay::buildWorld(Map bounds, double tail) {
    if (!frames_.empty() || world_) throw std::logic_error("Replay already started");
    world_ = std::make_unique<WorldScene>(std::move(bounds));
    while (!next_.is_null()) {
        activate();
        auto& obs = frames_.back();
        obs.grid.reset();
        world_->append(id_, obs.time, obs.x, obs.y, obs.yaw, std::move(obs.map), obs.prediction);
        frames_.clear();
        readNext();
    }
    world_->finish(tail);
    return world_->duration();
}

int PerceptionReplay::planningSteps(int requested, double dt) const {
    if (!world_) return requested;
    return int(std::clamp(std::floor((world_->remaining() + 1e-9) / dt), 0., double(requested)));
}

std::string PerceptionReplay::update(double elapsed_s, double horizon_s) {
    if (!(elapsed_s >= elapsed_ && horizon_s > 0 && std::isfinite(elapsed_s + horizon_s)))
        throw std::invalid_argument("Invalid perception replay time");
    elapsed_ = elapsed_s;
    if (world_) return world_->select(elapsed_s, id_) ? "" : "World replay ended";
    while (!next_.is_null() && (next_ns_ - first_ns_) * 1e-9 <= elapsed_s + 1e-10) {
        // Bound memory even with an unexpectedly high recording rate.
        if (frames_.size() >= 16) frames_.pop_front();
        activate();
        readNext();
    }
    while (frames_.size() > 1 && elapsed_ - frames_.front().time > history_s)
        frames_.pop_front();
    const auto& obs = frames_.back();
    const double age = elapsed_ - obs.time;
    if (age > .25)
        return next_.is_null() ? "Perception recording ended" : "Stale perception";
    if (age + horizon_s > obs.prediction.dt * obs.prediction.steps + 1e-6)
        return "Insufficient prediction horizon";
    return {};
}

State PerceptionReplay::Observation::local(double wx, double wy, double heading, double margin) const {
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {float(c * (wx - x) + s * (wy - y)), float(c * (wy - y) - s * (wx - x)),
            float(heading - yaw), float(margin)};
}

State PerceptionReplay::local(double x, double y, double yaw, double margin) const {
    if (world_) return State{float(x), float(y), float(yaw), float(margin)};
    if (frames_.empty()) throw std::logic_error("Update perception before querying sensor axes");
    return frames_.back().local(x, y, yaw, margin);
}

// Only resolve IDs on conflict. The common online TimeGrid stays byte-sized.
int PerceptionReplay::Observation::actorAt(size_t index, int interval) const {
    for (const auto& actor : prediction.moving) {
        if (!sweep(map, actor.samples[interval], actor.samples[interval + 1],
                   actor.w, actor.l, 0, 0, true, [index](size_t k) { return k != index; }))
            return actor.id;
    }
    return -1;
}

std::string Rejections::describe() const {
    return "road=" + std::to_string(road) + " coverage=" + std::to_string(coverage) +
           " occupancy=" + std::to_string(occupancy) + " objects=" + std::to_string(objects);
}

bool PerceptionReplay::clear(State a, State b, float length, float width, double begin,
                             double end, float& risk, Rejections* rejected, bool allow_history) const {
    if (world_) return world_->clear(a, b, length, width, begin, end, risk, rejected);
    if (frames_.empty() || !(begin >= 0 && end > begin)) return false;
    const auto& latest = frames_.back();
    if (elapsed_ - latest.time > .25 ||
        elapsed_ - latest.time + end > latest.prediction.dt * latest.prediction.steps + 1e-6)
        return false;
    bool blocked = false;
    auto check = [&](const Observation& obs, State from, State to, bool clip) {
        const auto& p = obs.prediction;
        const double age = elapsed_ - obs.time;
        const int first = std::max(0, int(std::floor((age + begin) / p.dt)));
        const int last = std::min(p.steps - 1, int(std::ceil((age + end) / p.dt)) - 1);
        if (first > last || end + age > p.dt * p.steps + 1e-6) return false;
        return sweep(obs.map, from, to, length, width, 1e5f, -1e5f, clip, [&](size_t index) {
            for (int i = first; i <= last; ++i) {
                const float cost = obs.grid->cost(i, index);
                if (!(cost < obs.map.lethal_threshold)) {
                    blocked = true;
                    if (rejected) {
                        const bool occupied = obs.map.cost_2d[index] >= obs.map.lethal_threshold;
                        if (occupied) ++rejected->occupancy;
                        else ++rejected->objects;
                        if (rejected->conflict_s < 0 || begin < rejected->conflict_s) {
                            rejected->conflict_s = begin;
                            rejected->object_id = occupied ? -1 : obs.actorAt(index, i);
                        }
                    }
                    return false;
                }
                risk = std::max(risk, cost);
            }
            return true;
        });
    };
    if (check(latest, a, b, false)) return true;
    if (blocked) return false;
    // A prior observation may cover the missing part of a braking sweep.
    // Always check the overlap with newer observations before relying on it.
    if (allow_history && check(latest, a, b, true)) {
        // Predictions may extend beyond the newest costmap. Check their
        // unclipped boxes on a small temporary grid around the braking sweep.
        // This grid alone cannot establish coverage.
        if (!latest.prediction.moving.empty() || !latest.prediction.stationary.empty()) {
            Observation actors;
            actors.time = latest.time;
            actors.prediction = latest.prediction;
            auto& m = actors.map;
            const float radius = std::hypot(length, width) + std::hypot(a.x - b.x, a.y - b.y) +
                                 std::max(a.margin, b.margin);
            m.resolution = latest.map.resolution;
            const int half = int(std::ceil(radius / m.resolution)) + 2;
            if (half > 512) return false;
            m.width = m.height = 2 * half;
            m.origin_x = latest.map.origin_x + m.resolution *
                (std::floor((a.x - latest.map.origin_x) / m.resolution) - half);
            m.origin_y = latest.map.origin_y + m.resolution *
                (std::floor((a.y - latest.map.origin_y) / m.resolution) - half);
            m.cost_2d.resize(size_t(m.width) * m.height);
            actors.grid = std::make_unique<TimeGrid>(m, actors.prediction);
            if (!check(actors, a, b, false)) return false;
        }
        const double c = std::cos(latest.yaw), s = std::sin(latest.yaw);
        for (auto it = frames_.rbegin() + 1; it != frames_.rend(); ++it) {
            if (elapsed_ - it->time + end > history_s + 1e-6) break;
            auto transform = [&](State q) {
                return it->local(latest.x + c * q.x - s * q.y, latest.y + s * q.x + c * q.y,
                                 latest.yaw + q.yaw, q.margin);
            };
            const auto from = transform(a), to = transform(b);
            if (check(*it, from, to, false)) {
                if (rejected) rejected->used_history = true;
                return true;
            }
            if (blocked || !check(*it, from, to, true)) return false;
        }
    }
    if (!blocked && rejected) ++rejected->coverage;
    return false;
}

} // namespace lidar_core::nodes::dynamic
