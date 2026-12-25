#pragma once

#include "time_grid.h"
#include <unordered_map>

namespace lidar_core::nodes::dynamic {

struct Rejections;

// Offline scripted traffic. Unlike the causal replay, this scene has access
// to the whole recording, including the next measured position of each track.
class WorldScene {
public:
    explicit WorldScene(Map bounds);
    void append(uint64_t id, double time, double x, double y, double yaw,
                Map&& map, const Prediction& prediction);
    void finish(double tail);
    bool select(double time, uint64_t& id);
    double remaining() const { return end_ - elapsed_; }
    double duration() const { return ticks_.back().time; }
    bool clear(State a, State b, float length, float width, double begin, double end,
               float& risk, Rejections* rejected) const;

private:
    struct Actor {
        State pose;
        float length, width;
    };
    struct Tick {
        uint64_t id;
        double time, x, y, yaw;
        Map raw;
        // Cells touched by an actor over [time, next time). -1 = untracked.
        std::unordered_map<size_t, int> objects;
    };
    struct Evidence {
        unsigned views = 0, hits = 0;
        float soft = 0;
    };
    void stamp(Tick& tick, int id, Actor a, Actor b);
    void accumulate(const Tick& tick);
    Map bounds_;
    std::vector<Evidence> evidence_;
    std::vector<Tick> ticks_;
    std::unordered_map<int, Actor> previous_;
    double elapsed_ = 0, end_ = 0;
    size_t current_ = 0;
};

} // namespace lidar_core::nodes::dynamic
