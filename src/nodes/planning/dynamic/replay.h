#pragma once

#include "world_scene.h"
#include <deque>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>

namespace lidar_core::nodes::dynamic {

// Sensor axes remain frozen at the observation time. The pose belongs to the
// recording vehicle, never to the independently simulated vehicle.
class PerceptionRecorder {
public:
    PerceptionRecorder(const std::string& path, const std::string& frame);
    void write(const Map& map, const Prediction& prediction);

private:
    std::ofstream output_;
    std::string frame_;
};

struct Rejections {
    int coverage = 0;
    int occupancy = 0;
    int objects = 0;
    int road = 0;
    int object_id = -1;
    double conflict_s = -1;
    bool used_history = false;
    std::string describe() const;
};

class PerceptionReplay {
public:
    PerceptionReplay(const std::string& path, const std::string& frame);
    // Opt-in offline mode builds a scripted scene using all observations.
    double buildWorld(Map bounds, double tail);
    int planningSteps(int requested, double dt) const;
    std::string update(double elapsed_s, double horizon_s);
    State local(double x, double y, double yaw, double margin) const;
    bool clear(State a, State b, float length, float width, double begin, double end,
               float& risk, Rejections* rejected = nullptr, bool allow_history = false) const;
    uint64_t frame_id() const { return id_; }

private:
    void readNext();
    void activate();
    std::unique_ptr<WorldScene> world_;
    std::ifstream input_;
    std::string frame_;
    nlohmann::json next_;
    uint64_t first_ns_ = 0, next_ns_ = 0, id_ = 0;
    struct Observation {
        double time = 0, x = 0, y = 0, yaw = 0;
        Map map;
        Prediction prediction;
        std::unique_ptr<TimeGrid> grid;
        State local(double wx, double wy, double heading, double margin) const;
        int actorAt(size_t index, int interval) const;
    };
    // The TimeGrid references its owning map. Deque end insertions preserve addresses.
    std::deque<Observation> frames_;
    double elapsed_ = 0;
    static constexpr double history_s = .75;
};

} // namespace lidar_core::nodes::dynamic
