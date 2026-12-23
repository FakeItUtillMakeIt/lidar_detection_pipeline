#pragma once
#include "lidar_core/messages/prediction.hpp"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"

namespace lidar_core::nodes::dynamic {

// Node::broadcast is synchronous. Each input must arrive exactly once per
// sensor frame. Never combine a previous frame with the current one.
template <class A, class B> class FramePair : public core::Node {
public:
    explicit FramePair(const char* name) : Node(name) {}
    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override {
        running_ = false;
        a_.reset();
        b_.reset();
        reset();
    }
    void pushData(std::shared_ptr<core::BasePacket> packet) final {
        if (!running_ || !packet || !packet->timestamp_ns)
            throw std::runtime_error(getName() + " requires a timestamped packet");
        if (auto a = std::dynamic_pointer_cast<A>(packet); a && !a_)
            a_ = a;
        else if (auto b = std::dynamic_pointer_cast<B>(packet); b && !b_)
            b_ = b;
        else
            throw std::runtime_error(getName() + " unexpected or duplicate input");
        if (!a_ || !b_) return;
        auto a = std::move(a_);
        auto b = std::move(b_);
        if (a->frame_id != b->frame_id || a->timestamp_ns != b->timestamp_ns)
            throw std::runtime_error(getName() + " frame mismatch");
        process(*a, *b);
    }

protected:
    virtual void process(const A&, const B&) = 0;
    virtual void reset() {}

private:
    std::shared_ptr<A> a_;
    std::shared_ptr<B> b_;
};

inline bool continuous(const core::EgoPosePacket& now, const core::EgoPosePacket& last) {
    return last.valid && !now.reset_map && now.frame_id == last.frame_id + 1 &&
           now.timestamp_ns > last.timestamp_ns && now.timestamp_ns - last.timestamp_ns <= 1500000000;
}

inline core::Transform4f inverse(const core::Transform4f& t) {
    auto out = t;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            out[4 * i + j] = t[4 * j + i];
        out[4 * i + 3] = -(t[i] * t[3] + t[4 + i] * t[7] + t[8 + i] * t[11]);
    }
    return out;
}

} // namespace lidar_core::nodes::dynamic
