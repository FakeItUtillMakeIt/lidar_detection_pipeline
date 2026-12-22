#include "gaussian_map.h"
#include "multi_camera_color_projector.h"
#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {
namespace {
struct Pending {
    std::shared_ptr<core::PointCloudPacket> cloud;
    std::shared_ptr<core::EgoPosePacket> pose;
    std::shared_ptr<core::DetectionPacket> tracks;
};

// Optional offline depth supplements. Format: little-endian XYZ float32,
// then RGB and one unused byte. Raw returns take priority in shared voxels.
Points loadSupplement(const std::string& dir, uint64_t id,float radius) {
    if (dir.empty()) return {};
    const auto file=std::filesystem::path(dir)/cv::format("%06llu.bin",
        static_cast<unsigned long long>(id));
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if (!in) return {};
    const auto size=in.tellg();
    struct Sample { float xyz[3]; unsigned char rgbx[4]; };
    static_assert(sizeof(Sample)==16);
    if (size<0 || size>32000000 || size%16!=0) {
        LOG_WARN_FMT("[GaussianMap] Invalid supplement {}",file.string());
        return {};
    }
    std::vector<Sample> records(size_t(size)/16);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(records.data()),size)) return {};
    Points points;
    points.reserve(records.size());
    for (const auto& s:records)
        points.push_back({s.xyz[0],s.xyz[1],s.xyz[2],radius,s.rgbx[0],s.rgbx[1],s.rgbx[2]});
    return points;
}

// Save the requested local-map snapshot in world coordinates. Use a common
// XYZRGB vertex layout, with the splat radius retained as a custom property.
bool writePly(const std::filesystem::path& path, const Points& pts) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(),ec);
    if (ec) return false;
    std::ofstream out(path,std::ios::binary);
    if (!out) return false;
    out << "ply\nformat binary_little_endian 1.0\nelement vertex " << pts.size()
        << "\nproperty float x\nproperty float y\nproperty float z"
           "\nproperty uchar red\nproperty uchar green\nproperty uchar blue"
           "\nproperty float radius\nend_header\n";
    for (const auto& p:pts) {
        const float xyz[]={p.x,p.y,p.z};
        const unsigned char rgb[]={p.r,p.g,p.b};
        out.write(reinterpret_cast<const char*>(xyz),sizeof(xyz));
        out.write(reinterpret_cast<const char*>(rgb),sizeof(rgb));
        out.write(reinterpret_cast<const char*>(&p.radius),sizeof(p.radius));
    }
    out.close();
    return out.good();
}

class GaussianMapNode final:public core::Node {
public:
    explicit GaussianMapNode(const nlohmann::json& p)
        : Node("GaussianMap"),
          options_{p.value("voxel_m",.05f),p.value("radius_m",.085f),
                   p.value("range_m",60.f),p.value("history_frames",12),
                   p.value("object_frames",3),p.value("max_points",800000)},
          map_(options_), tracked_(p.value("use_tracks",false)),
          supplement_(p.value("depth_dir","")) {
        ply_path_=p.value("ply_path","");
        if (!ply_path_.empty()) {
            if (!p.contains("ply_frame") || !p.at("ply_frame").is_number_unsigned())
                throw std::invalid_argument("ply_path requires non-negative ply_frame");
            ply_frame_=p.at("ply_frame").get<uint64_t>();
        }
        const auto file=p.value("tracks_file","");
        if (!file.empty()) {
            if (tracked_) throw std::invalid_argument("choose use_tracks or tracks_file");
            std::ifstream stream(file);
            if (!stream) throw std::invalid_argument("cannot open tracks_file: "+file);
            nlohmann::json rows;
            stream >> rows;
            if (!rows.is_array()) throw std::invalid_argument("expected array of frames");
            for (const auto& row:rows) {
                if (!row.is_array()) throw std::invalid_argument("expected array of boxes");
                auto& boxes=replay_.emplace_back();
                for (const auto& a:row) {
                    if (!a.is_array() || a.size()!=8) throw std::invalid_argument("invalid track");
                    auto& d=boxes.emplace_back();
                    d.track_id=a[0].get<int>();
                    d.x=a[1]; d.y=a[2]; d.z=a[3];
                    d.w=a[4]; d.l=a[5]; d.h=a[6]; d.rt=a[7];
                }
            }
            if (replay_.empty()) throw std::invalid_argument("empty tracks_file");
        }
        core::CameraProjectorConfig cfg;
        cfg.manifest_path=p.at("camera_manifest").get<std::string>();
        cfg.min_depth=p.value("camera_min_depth",.2f);
        cameras_=std::make_unique<MultiCameraColorProjector>(cfg);
    }

    bool start() override {
        if (running_) return true;
        if (!cameras_->loadManifest()) return false;
        running_=true;
        return true;
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        running_=false;
        map_.clear();
        pending_.clear();
        last_.reset();
    }

    void pushData(std::shared_ptr<core::BasePacket> data) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!data || !running_) return;
        const auto id=data->frame_id;
        if (last_ && id<=*last_) return;
        if (auto cloud=std::dynamic_pointer_cast<core::PointCloudPacket>(data))
            pending_[id].cloud=cloud;
        else if (auto pose=std::dynamic_pointer_cast<core::EgoPosePacket>(data))
            pending_[id].pose=pose;
        else if (auto tracks=std::dynamic_pointer_cast<core::DetectionPacket>(data))
            pending_[id].tracks=tracks;
        else return;
        while (pending_.size()>8) {
            LOG_WARN_FMT("[GaussianMap] Missing input, dropping frame {}",pending_.begin()->first);
            pending_.erase(pending_.begin());
        }
        auto it=pending_.find(id);
        if (it==pending_.end()) return;
        auto frame=it->second;
        if (!frame.cloud || !frame.pose || (tracked_ && !frame.tracks)) return;
        pending_.erase(pending_.begin(),std::next(it));
        last_=id;
        const auto& pose=*frame.pose;
        if (pose.reset_map) map_.clear();
        if (!pose.valid || !core::isFiniteTransform(pose.transform)) return;
        std::vector<core::CameraColorObservation> cameras;
        if (!cameras_->loadFrame(id,cameras)) {
            LOG_WARN_FMT("[GaussianMap] No cameras for frame {}",id);
            return;
        }
        Points local=loadSupplement(supplement_,id,options_.radius);
        auto raw=colorCloud(frame.cloud->points,cameras,options_.radius);
        const auto extra=local.size();
        local.insert(local.end(),raw.begin(),raw.end());
        auto out=std::make_shared<GaussianPacket>();
        out->frame_id=out->pose.frame_id=id;
        out->timestamp_ns=out->pose.timestamp_ns=frame.cloud->timestamp_ns;
        out->pose.ego_x=pose.transform[3];
        out->pose.ego_y=pose.transform[7];
        out->pose.ego_z=pose.transform[11];
        out->pose.ego_yaw=core::yawFromTransform(pose.transform);
        out->pose.pose_source=pose.source;
        const std::vector<core::Detection> empty;
        if (!replay_.empty() && id>=replay_.size()) {
            LOG_ERROR_FMT("[GaussianMap] Missing annotation frame {}",id);
            return;
        }
        const auto& boxes=tracked_ ? frame.tracks->detections :
                          (replay_.empty() ? empty : replay_[id]);
        out->points=std::make_shared<Points>(map_.update(local,pose,boxes));
        LOG_INFO_FMT("[GaussianMap] frame={} cameras={} raw={} depth={} boxes={} points={}",
                     id,cameras.size(),raw.size(),extra,boxes.size(),out->points->size());
        if (!ply_path_.empty() && id==ply_frame_ && !writePly(ply_path_,*out->points))
            LOG_ERROR_FMT("[GaussianMap] Cannot write {}",ply_path_);
        lock.unlock();
        broadcast(out);
    }

private:
    MapOptions options_;
    GaussianMap map_;
    bool tracked_;
    std::string supplement_, ply_path_;
    uint64_t ply_frame_=0;
    std::unique_ptr<MultiCameraColorProjector> cameras_;
    std::mutex mutex_;
    std::map<uint64_t,Pending> pending_;
    std::optional<uint64_t> last_;
    std::vector<std::vector<core::Detection>> replay_;
};

Register<GaussianMapNode> registration("gaussian_map");
} // namespace
} // namespace lidar_core::nodes::view
