#include "frame_pair.h"
#include <algorithm>
#include <future>

namespace lidar_core::nodes::dynamic {
namespace {
using Grid = core::OccupancyPacket;
struct Landmark {
    float x, y, z;
    uint8_t label;
    uint64_t time;
};

class StaticOccupancy final : public FramePair<Grid, core::PredictionPacket> {
public:
    explicit StaticOccupancy(const nlohmann::json& p)
        : FramePair("StaticOccupancy"), ttl_(p.value("history_seconds", .75f)),
          clear_all_(p.value("clear_all_classes", false)),
          clear_margin_(p.value("moving_clear_margin_m", 0.f)) {
        if (!(ttl_ >= 0 && ttl_ <= 3 && clear_margin_ >= 0 && clear_margin_ <= 1))
            throw std::invalid_argument("invalid static retention");
    }

private:
    void reset() override {
        history_.clear();
        previous_ = {};
    }

    void process(const Grid& grid, const core::PredictionPacket& prediction) override {
        const auto& pose = prediction.pose;
        if (pose.frame_id != grid.frame_id || pose.timestamp_ns != grid.timestamp_ns ||
            !grid.gridValid() ||
            grid.classes.size() != grid.cellCount() || grid.voxel_size < .05f ||
            (!grid.evidence.empty() && grid.evidence.size() != grid.cellCount()))
            throw std::invalid_argument("invalid static occupancy input");
        auto out = std::make_shared<Grid>(grid);
        if (!pose.valid || pose.degraded || !core::isFiniteTransform(pose.transform)) {
            reset();
            broadcast(out);
            return;
        }
        if (!continuous(pose, previous_)) reset();
        int removed = 0;
        for (const auto& f : prediction.moving) {
            // Coasting tracks still own their predicted footprint in the time
            // grid. Leave only new and genuinely weak detections blocking.
            if (f.confidence < (f.coasting ? .15f : .35f) || f.samples.empty()) continue;
            const auto& b = f.samples.front();
            if (!(f.category >= 0 && f.category <= 2 && f.w > 0 && f.w <= 30 && f.l > 0 && f.l <= 15 &&
                  f.height > 0 && f.height <= 10 &&
                  std::isfinite(b.x + b.y + b.yaw + f.center_z + f.confidence)))
                throw std::invalid_argument("invalid measured object");
            const float c = std::cos(b.yaw), s = std::sin(b.yaw);
            const float r = .5f * std::hypot(f.w + 2 * clear_margin_, f.l + 2 * clear_margin_);
            const float step = grid.voxel_size;
            const int x0 = std::max(0, int((b.x - r - grid.origin_x) / step));
            const int y0 = std::max(0, int((b.y - r - grid.origin_y) / step));
            for (int i = x0; i < grid.width; ++i) {
                const float dx = grid.origin_x + (i + .5f) * step - b.x;
                if (dx > r) break;
                for (int j = y0; j < grid.height; ++j) {
                    const float dy = grid.origin_y + (j + .5f) * step - b.y;
                    if (dy > r) break;
                    if (std::abs(c * dx + s * dy) > .5f * f.w + clear_margin_ ||
                        std::abs(c * dy - s * dx) > .5f * f.l + clear_margin_)
                        continue;
                    for (int z = 0; z < grid.depth; ++z) {
                        if (std::abs(grid.origin_z + (z + .5f) * step - f.center_z) > .5f * f.height)
                            continue;
                        auto k = grid.cellIndex(i, j, z);
                        constexpr int category[] = {-1, 0, 2, 2, 0, 0, 1, 2, 2};
                        auto cls = out->classes[k];
                        const bool matched =
                            cls >= 1 && cls <= 8 && category[cls] == f.category;
                        const bool evidence = !out->evidence.empty() &&
                            out->evidence[k] != 0;
                        if (!clear_all_) {
                            if (!matched) continue;
                        } else {
                            const float along = c * dx + s * dy;
                            const float across = c * dy - s * dx;
                            const bool inside = std::abs(along) <= .5f * f.w &&
                                                std::abs(across) <= .5f * f.l;
                            // Resolve genuine semantic conflicts inside the
                            // fitted target. Outside it, only same-class and
                            // unlabelled target edges may be removed.
                            if (!inside && !matched && !(cls == 0 && evidence)) continue;
                        }
                        if (!cls && !evidence) continue;
                        out->classes[k] = 0;
                        if (!out->evidence.empty()) out->evidence[k] = 0;
                        ++removed;
                    }
                }
            }
        }

        // Retain only structural classes, in world coordinates. Never refresh
        // an old sample's TTL by reprojecting it into the next frame.
        next_.clear();
        const float step = grid.voxel_size;
        // Snapshot the cleared current frame so semantic conflicts are not
        // persisted. Reproject old landmarks concurrently, preserving order.
        auto cleared = std::make_shared<const std::vector<uint8_t>>(out->classes);
        auto collect = [&, cleared] {
            for (int x = 0; x < grid.width; ++x)
                for (int y = 0; y < grid.height; ++y) {
                    const size_t base = grid.cellIndex(x, y, 0);
                    const float px = grid.origin_x + (x + .5f) * step,
                                py = grid.origin_y + (y + .5f) * step;
                    for (int z = 0; z < grid.depth; ++z) {
                        // Never persist a structural class that was resolved
                        // as a semantic conflict inside a moving target.
                        const auto cls = (*cleared)[base + z];
                        if (cls < 13 || cls > 19 || cls == 17) continue;
                        Landmark p{0, 0, 0, cls, pose.timestamp_ns};
                        core::transformPoint(pose.transform, px, py, grid.origin_z + (z + .5f) * step, p.x,
                                             p.y, p.z);
                        next_.push_back(p);
                    }
                }
        };
        std::future<void> collecting;
        if (ttl_ > 0) {
            if (!history_.empty() && grid.cellCount() >= 100000)
                collecting = std::async(std::launch::async, collect);
            else
                collect();
        }
        retained_.clear();
        const auto local = inverse(pose.transform);
        for (const auto& p : history_) {
            if ((pose.timestamp_ns - p.time) * 1e-9 > ttl_) continue;
            float x, y, z;
            core::transformPoint(local, p.x, p.y, p.z, x, y, z);
            const float i = (x - grid.origin_x) / step, j = (y - grid.origin_y) / step;
            const float h = (z - grid.origin_z) / step;
            if (!(i >= 0 && i < grid.width && j >= 0 && j < grid.height && h >= 0 && h < grid.depth))
                continue;
            auto k = grid.cellIndex(int(i), int(j), int(h));
            if (grid.classes[k] || out->classes[k] || (!grid.evidence.empty() && grid.evidence[k]))
                continue;
            out->classes[k] = p.label;
            retained_.push_back(p);
        }
        if (collecting.valid()) collecting.get();
        next_.insert(next_.end(), retained_.begin(), retained_.end());
        previous_ = pose;
        history_.swap(next_);
        LOG_INFO_FMT("[StaticOccupancy] frame={} dynamic_voxels={} retained={}", pose.frame_id, removed,
                     retained_.size());
        broadcast(out);
    }
    float ttl_;
    bool clear_all_;
    float clear_margin_;
    core::EgoPosePacket previous_;
    std::vector<Landmark> history_, next_, retained_;
};
view::Register<StaticOccupancy> static_grid("static_occupancy");
} // namespace
} // namespace lidar_core::nodes::dynamic
