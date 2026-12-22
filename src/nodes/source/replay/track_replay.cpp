#include "track_replay.h"
#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <fstream>

namespace lidar_core::nodes {
TrackFrames loadTrackFrames(const std::string& file) {
    std::ifstream stream(file);
    if (!stream) throw std::invalid_argument("cannot open tracks_file: "+file);
    nlohmann::json rows;
    stream >> rows;
    if (!rows.is_array() || rows.empty()) throw std::invalid_argument("expected array of frames");
    TrackFrames frames;
    for (const auto& row:rows) {
        if (!row.is_array()) throw std::invalid_argument("expected array of boxes");
        auto& boxes=frames.emplace_back();
        for (const auto& a:row) {
            if (!a.is_array() || a.size()!=8) throw std::invalid_argument("invalid track");
            auto& d=boxes.emplace_back();
            d.frame_id=frames.size()-1;
            d.track_id=a[0].get<int>();
            d.x=a[1]; d.y=a[2]; d.z=a[3];
            d.l=a[4]; d.w=a[5]; d.h=a[6]; d.rt=a[7];
            if (!(std::isfinite(d.x) && std::isfinite(d.y) && std::isfinite(d.z) &&
                  std::isfinite(d.rt) && d.l>0 && d.w>0 && d.h>0 &&
                  std::isfinite(d.l+d.w+d.h)))
                throw std::invalid_argument("invalid track geometry");
        }
    }
    return frames;
}

namespace {
class TrackReplay final:public core::Node {
public:
    explicit TrackReplay(const nlohmann::json& p)
        :Node("TrackReplay"),frames_(loadTrackFrames(p.at("tracks_file").get<std::string>())) {}
    bool start() override { running_=true; return true; }
    void stop() override { running_=false; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!running_ || !std::dynamic_pointer_cast<core::PointCloudPacket>(packet)) return;
        if (packet->frame_id>=frames_.size()) {
            LOG_ERROR_FMT("[TrackReplay] Missing annotations for frame {}",packet->frame_id);
            return;
        }
        auto out=std::make_shared<core::DetectionPacket>();
        out->frame_id=packet->frame_id;
        out->timestamp_ns=packet->timestamp_ns;
        out->detections=frames_[out->frame_id];
        broadcast(out);
    }
private:
    TrackFrames frames_;
};
view::Register<TrackReplay> registration("track_replay");
} // namespace
} // namespace lidar_core::nodes
