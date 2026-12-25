#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes {
namespace {
using Boxes = core::DetectionPacket;
using Box = core::Detection;

bool usable(const Box& b, float range) {
    return b.class_id >= 0 && b.class_id < 3 && b.w > 0 && b.w <= 15 && b.l > 0 && b.l <= 5 && b.h > 0 &&
           b.h < 6 && b.score > 0 && b.score <= 1 && std::isfinite(b.rt + b.z) &&
           std::hypot(b.x, b.y) <= range && (std::abs(b.x) >= 2.35f || std::abs(b.y) >= 1.05f);
}

// Intersection over the smaller footprint also handles partial clusters.
float overlap(const Box& a, const Box& b) {
    if (std::abs(a.z - b.z) > .5f * (a.h + b.h) ||
        2 * std::hypot(a.x - b.x, a.y - b.y) > std::hypot(a.w, a.l) + std::hypot(b.w, b.l))
        return 0;
    auto rect = [](const Box& v) {
        return cv::RotatedRect({v.x, v.y}, {v.w, v.l}, v.rt * float(180 / CV_PI));
    };
    std::vector<cv::Point2f> points;
    cv::rotatedRectangleIntersection(rect(a), rect(b), points);
    if (points.size() < 3) return 0;
    return std::min(1.f, float(cv::contourArea(points)) / std::min(a.w * a.l, b.w * b.l));
}

class InstanceFusion final : public core::Node {
public:
    explicit InstanceFusion(const nlohmann::json& params)
        : Node("InstanceFusion"), range_(params.value("range_m", 40.f)),
          limit_(params.value("max_instances", 96)),
          thresholds_(params.value("min_scores", std::array<float, 3>{.65f, .2f, .45f})) {
        if (!(range_ > 0 && range_ <= 150) || limit_ < 1 || limit_ > 512 ||
            (params.contains("min_scores") && params.at("min_scores").size() != 3))
            throw std::invalid_argument("invalid instance fusion limits");
        for (float t : thresholds_)
            if (!(t > 0 && t <= 1)) throw std::invalid_argument("invalid detector threshold");
    }
    bool start() override {
        running_ = true;
        return true;
    }
    void stop() override {
        running_ = false;
        lidar_.reset();
        occ_.reset();
    }

    void pushData(std::shared_ptr<core::BasePacket> data) override {
        auto packet = std::dynamic_pointer_cast<Boxes>(data);
        if (!running_ || !packet || !packet->timestamp_ns)
            throw std::runtime_error("instance fusion requires timestamped boxes");
        if (packet->source == Boxes::Source::Occupancy && !occ_)
            occ_ = packet;
        else if (packet->source == Boxes::Source::PointPillars && !lidar_)
            lidar_ = packet;
        else
            throw std::runtime_error("duplicate or unexpected instance input");
        if (!occ_ || !lidar_) return;
        auto occ = std::move(occ_), lidar = std::move(lidar_);
        if (occ->frame_id != lidar->frame_id || occ->timestamp_ns != lidar->timestamp_ns)
            throw std::runtime_error("misaligned instance fusion input");

        const auto start = std::chrono::steady_clock::now();
        auto out = std::make_shared<Boxes>();
        out->frame_id = occ->frame_id;
        out->timestamp_ns = occ->timestamp_ns;
        const auto no_time = std::chrono::steady_clock::time_point{};
        out->dispatch_time = occ->dispatch_time;
        if (out->dispatch_time == no_time ||
            (lidar->dispatch_time != no_time && lidar->dispatch_time < out->dispatch_time))
            out->dispatch_time = lidar->dispatch_time;
        out->source = Boxes::Source::Fused;
        auto& result = out->detections;
        for (const auto& b : occ->detections)
            if (usable(b, range_)) result.push_back(b);
        const size_t initial = result.size();
        std::vector<Box> candidates;
        for (const auto& b : lidar->detections)
            if (usable(b, range_)) candidates.push_back(b);
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](auto& a, auto& b) { return a.score > b.score; });
        int matched = 0;
        for (auto& d : candidates) {
            const float threshold = thresholds_[d.class_id];
            if (d.score < .5f * threshold) continue;
            const float gate = d.class_id == 0 ? 2.f : (d.class_id == 1 ? .65f : 1.f);
            int best = -1;
            float merit = 0;
            bool duplicate = false;
            for (size_t j = 0; j < result.size(); ++j) {
                auto& b = result[j];
                const float distance = std::hypot(d.x - b.x, d.y - b.y);
                const float fraction = overlap(d, b);
                // Cross-class conflicts never overwrite a semantic cluster.
                if (d.class_id != b.class_id) {
                    if (fraction > .65f) duplicate = true;
                    continue;
                }
                if (fraction > .45f || distance < .6f * gate) duplicate = true;
                if (b.pillar_supported || distance > gate || fraction < .15f) continue;
                const float quality = fraction + 1 - distance / gate;
                if (quality > merit) {
                    merit = quality;
                    best = int(j);
                }
            }
            if (best >= 0) {
                auto& b = result[best];
                b.pillar_supported = true;
                // Keep the measured occupancy extent for dynamic voxel masking.
                // The two scores have different meanings and are not averaged.
                if (d.score >= threshold) {
                    b.x = .5f * (d.x + b.x);
                    b.y = .5f * (d.y + b.y);
                }
                ++matched;
            } else if (!duplicate && d.score >= threshold) {
                d.pillar_supported = true;
                result.push_back(d);
            }
        }
        const size_t added = result.size() - initial;
        std::stable_sort(result.begin(), result.end(),
                         [](auto& a, auto& b) { return a.x * a.x + a.y * a.y < b.x * b.x + b.y * b.y; });
        if (result.size() > size_t(limit_)) result.resize(limit_);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        LOG_INFO_FMT("[InstanceFusion] frame={} occupancy={} matched={} added={} boxes={} merge_ms={:.2f}",
                     out->frame_id, initial, matched, added, result.size(), ms);
        broadcast(out);
    }

private:
    float range_;
    int limit_;
    std::array<float, 3> thresholds_;
    std::shared_ptr<Boxes> lidar_, occ_;
};
view::Register<InstanceFusion> registration("instance_fusion");
} // namespace
} // namespace lidar_core::nodes
