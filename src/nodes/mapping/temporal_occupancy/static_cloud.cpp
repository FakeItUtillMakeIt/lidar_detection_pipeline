#include "nodes/perception/occupancy/ground_profile.h"
#include "nodes/planning/dynamic/frame_pair.h"

namespace lidar_core::nodes {
namespace {
using Cloud = core::PointCloudPacket;
using Prediction = core::PredictionPacket;

struct ObservedBox {
    float x, y, z, c, s, half_w, half_l, half_h;

    bool contains(const core::PointXYZI& p) const {
        const float dx = p.x - x, dy = p.y - y;
        return std::abs(p.z - z) <= half_h &&
               std::abs(c * dx + s * dy) <= half_w &&
               std::abs(c * dy - s * dx) <= half_l;
    }
};

// Filter a private copy for persistent mapping. Never clear old map cells
// simply because a moving object crosses a previously observed surface.
class StaticCloud final : public dynamic::FramePair<Cloud, Prediction> {
public:
    explicit StaticCloud(const nlohmann::json& p)
        : FramePair("StaticCloud"), height_(p.value("sensor_height_m", 1.84f)),
          clearance_(p.value("ground_clearance_m", .2f)),
          vehicle_speed_(p.value("min_vehicle_speed_mps", 3.f)),
          confidence_(p.value("min_confidence", .35f)), padding_(p.value("padding_m", .12f)) {
        if (!(height_ > 0 && height_ < 5 && clearance_ > 0 && clearance_ < height_ &&
              vehicle_speed_ >= 0 && std::isfinite(vehicle_speed_) &&
              confidence_ > 0 && confidence_ <= 1 && padding_ >= 0 && padding_ <= .5f))
            throw std::invalid_argument("Invalid static cloud thresholds");
    }

private:
    void process(const Cloud& cloud, const Prediction& prediction) override {
        const auto& pose = prediction.pose;
        if (!pose.valid || pose.degraded || pose.frame_id != cloud.frame_id ||
            pose.timestamp_ns != cloud.timestamp_ns || !core::isFiniteTransform(pose.transform))
            throw std::invalid_argument("Invalid static cloud pose");

        std::vector<ObservedBox> boxes;
        for (const auto& f : prediction.moving) {
            if (f.coasting || f.samples.empty() || !(f.confidence >= confidence_)) continue;
            // Merged parked cars can shift a track centroid as the viewpoint changes.
            if (f.category == 0 && !(f.speed >= vehicle_speed_ && std::isfinite(f.speed))) continue;
            const auto& b = f.samples.front();
            if (!(f.category >= 0 && f.category <= 2 && f.w > 0 && f.w <= 30 &&
                  f.l > 0 && f.l <= 15 && f.height > 0 && f.height <= 10 &&
                  std::isfinite(b.x + b.y + b.yaw + f.center_z + f.confidence)))
                throw std::invalid_argument("Invalid moving object for static cloud");
            boxes.push_back({b.x, b.y, f.center_z, std::cos(b.yaw), std::sin(b.yaw),
                             f.w * .5f + padding_, f.l * .5f + padding_, f.height * .5f + padding_});
        }
        auto out = std::make_shared<Cloud>(cloud);
        size_t ground_kept = 0;
        if (!boxes.empty()) {
            GroundProfile ground;
            for (const auto& p : cloud.points) {
                if (!(std::abs(p.x) < 80 && std::abs(p.y) < 80 && p.z > -height_ - 2 &&
                      p.z < 5 && (std::abs(p.x) >= 2.35f || std::abs(p.y) >= 1.05f))) continue;
                ground.observe(GroundProfile::index(p.x, p.y), p.z);
            }
            ground.fit(height_);
            auto remove = [&](const core::PointXYZI& p) {
                if (!(std::abs(p.x) < 80 && std::abs(p.y) < 80)) return false;
                for (const auto& box : boxes) {
                    if (!box.contains(p)) continue;
                    if (p.z > ground[GroundProfile::index(p.x, p.y)] + clearance_) return true;
                    ++ground_kept;
                    break;
                }
                return false;
            };
            auto& points = out->points;
            points.erase(std::remove_if(points.begin(), points.end(), remove), points.end());
        }
        LOG_INFO_FMT("[StaticCloud] frame={} boxes={} removed={} ground_kept={} retained={}",
                     cloud.frame_id, boxes.size(), cloud.points.size() - out->points.size(),
                     ground_kept, out->points.size());
        broadcast(out);
    }

    float height_, clearance_, vehicle_speed_, confidence_, padding_;
};
view::Register<StaticCloud> registration("static_cloud");
} // namespace
} // namespace lidar_core::nodes
