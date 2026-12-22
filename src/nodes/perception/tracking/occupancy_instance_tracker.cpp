#include "ocsort_adapter.h"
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

struct Track {
    int id = -1;
    int age = 0;
    std::deque<Position> samples;
};

class InstanceTracker final : public core::Node {
public:
    explicit InstanceTracker(const nlohmann::json& params)
        : Node("OccupancyInstanceTracker"), iou_(params.value("iou_threshold",.12f)) {
        if (!(iou_ > 0 && iou_ < 1)) throw std::invalid_argument("invalid occupancy tracking IoU");
    }
    bool start() override { running_ = true; return true; }
    void stop() override {
        running_ = false;
        pose_.reset();
        boxes_.reset();
        reset();
    }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!running_ || !packet || !packet->timestamp_ns)
            throw std::runtime_error("occupancy tracking requires sensor timestamps");
        if (auto pose = std::dynamic_pointer_cast<Pose>(packet); pose && !pose_) pose_ = pose;
        else if (auto boxes = std::dynamic_pointer_cast<Boxes>(packet); boxes && !boxes_) boxes_ = boxes;
        else throw std::runtime_error("unexpected or duplicate occupancy tracking input");
        if (!pose_ || !boxes_) return;
        auto pose = std::move(pose_);
        auto boxes = std::move(boxes_);
        if (pose->frame_id != boxes->frame_id || pose->timestamp_ns != boxes->timestamp_ns ||
            !pose->valid || !core::isFiniteTransform(pose->transform))
            throw std::runtime_error("invalid or misaligned occupancy tracking pose");
        if (pose->reset_map || pose->frame_id != previous_+1 || pose->timestamp_ns <= time_ ||
            pose->timestamp_ns-time_ > 1500000000ULL) reset();
        const auto start = std::chrono::steady_clock::now();
        update(*boxes, *pose);
        previous_ = pose->frame_id;
        time_ = pose->timestamp_ns;
        int tracked = 0, measured = 0;
        for (const auto& b : boxes->detections) {
            tracked += b.track_active;
            measured += b.track_age > 1;
        }
        const auto ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        LOG_INFO_FMT("[InstanceTracks] frame={} tracked={} speeds={} track_ms={:.2f}",
                     boxes->frame_id, tracked, measured, ms);
        broadcast(boxes);
    }

private:
    void reset() {
        for (auto& tracker : trackers_) tracker.reset();
        history_.clear();
        time_ = 0;
    }

    void update(Boxes& packet, const Pose& pose) {
        // OC-SORT expects positive image coordinates and uses negative values
        // for missing observations. Keep a fixed origin throughout a sequence.
        if (!time_ || std::abs(pose.transform[3]-origin_x_) > 500 ||
                      std::abs(pose.transform[7]-origin_y_) > 500) {
            reset();
            origin_x_ = pose.transform[3];
            origin_y_ = pose.transform[7];
        }
        decltype(history_) next;
        for (int type=0; type<3; ++type) {
            std::vector<core::Detection> world;
            std::vector<size_t> indices;
            for (size_t i=0; i<packet.detections.size(); ++i) {
                const auto& b = packet.detections[i];
                if (b.class_id != type) continue;
                indices.push_back(i);
                auto& d = world.emplace_back(b);
                core::transformPoint(pose.transform,b.x,b.y,b.z,d.x,d.y,d.z);
                d.x += 1024.f-origin_x_;
                d.y += 1024.f-origin_y_;
                const float angle = b.rt + core::yawFromTransform(pose.transform);
                const float c = std::abs(std::cos(angle)), s = std::abs(std::sin(angle));
                // Association uses world-aligned extents. Keep fitted local boxes for drawing.
                d.w = c*b.w + s*b.l + .4f;
                d.l = s*b.w + c*b.l + .4f;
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
            for (size_t j=0; j<world.size(); ++j) {
                auto& b = packet.detections[indices[j]];
                const auto& d = world[j];
                if (d.track_id < 0) continue;
                // IDs from each class-specific OC-SORT are local. Allocate a
                // display ID only for consecutive observations of this track.
                const auto key = std::make_pair(type,d.track_id);
                auto& track = next[key];
                track = std::move(history_[key]);
                if (!track.age) track.id = next_id_++;
                b.track_id = track.id;
                b.track_active = true;
                b.track_age = ++track.age;
                auto& samples = track.samples;
                samples.push_back({d.x,d.y,packet.timestamp_ns});
                if (samples.size()>4) samples.pop_front();
                if (samples.size()==1) continue;
                const auto& first = samples.front();
                const double dt = (packet.timestamp_ns-first.ns)*1e-9;
                b.vx = (d.x-first.x)/dt;
                b.vy = (d.y-first.y)/dt;
                b.speed = std::hypot(b.vx,b.vy);
                b.heading = std::atan2(b.vy,b.vx);
            }
        }
        history_ = std::move(next);
    }
    float iou_, origin_x_=0, origin_y_=0;
    uint64_t previous_=0, time_=0;
    std::array<std::unique_ptr<OCSortAdapter>,3> trackers_;
    int next_id_ = 1;
    std::map<std::pair<int,int>,Track> history_;
    std::shared_ptr<Pose> pose_;
    std::shared_ptr<Boxes> boxes_;
};
view::Register<InstanceTracker> registration("occupancy_instance_tracker");
}
} // namespace lidar_core::nodes
