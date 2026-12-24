// src/nodes/mapping/temporal_occupancy/temporal_occupancy_map_node.cpp
#include "temporal_occupancy_map_node.h"

#include <string>
#include <utility>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"
#include "nodes/mapping/color/camera_color_projector.h"
#include "nodes/mapping/color/multi_camera_color_projector.h"
#include "nodes/registry/register_node.h"

namespace lidar_core {
namespace nodes {

TemporalOccupancyMapNode::TemporalOccupancyMapNode()
    : core::Node("TemporalOccupancyMapNode") {}

TemporalOccupancyMapNode::~TemporalOccupancyMapNode() {
    stop();
}

void TemporalOccupancyMapNode::setTemporalMapConfig(const core::TemporalMapConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_.valid()) worker_.get();
    if (map_) map_->flush();
    config_ = config;
    if (config_.max_pending_frames <= 0) {
        config_.max_pending_frames = 8;
    }
    map_ = std::make_unique<TemporalOccupancyMap>(config_);
    pending_.clear();
    has_last_processed_ = false;
    last_processed_frame_ = 0;
}

bool TemporalOccupancyMapNode::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_) return true;
    if (config_.max_pending_frames <= 0) config_.max_pending_frames = 8;
    if (!map_) {
        map_ = std::make_unique<TemporalOccupancyMap>(config_);
    } else {
        map_->reset();
    }
    pending_.clear();
    has_last_processed_ = false;
    last_processed_frame_ = 0;
    camera_projector_.reset();
    multi_camera_projector_.reset();
    if (config_.enable_color || config_.online_rgb) {
        if (!config_.camera_manifest.empty()) {
            core::CameraProjectorConfig camera_cfg;
            camera_cfg.manifest_path = config_.camera_manifest;
            camera_cfg.min_depth = config_.camera_min_depth;
            auto projector = std::make_unique<MultiCameraColorProjector>(camera_cfg);
            if (projector->loadManifest()) {
                multi_camera_projector_ = std::move(projector);
            } else {
                if (config_.online_rgb) return false;
                LOG_WARN_FMT("[TemporalOccupancyMapNode] Multi-camera manifest failed; "
                             "continuing with semantic colors only");
            }
        } else if (!config_.camera_image_dir.empty() &&
                   !config_.calib_velo_to_cam.empty() &&
                   !config_.calib_cam_to_cam.empty()) {
            core::CameraProjectorConfig camera_cfg;
            camera_cfg.image_dir = config_.camera_image_dir;
            camera_cfg.calib_velo_to_cam = config_.calib_velo_to_cam;
            camera_cfg.calib_cam_to_cam = config_.calib_cam_to_cam;
            camera_cfg.camera_index = config_.camera_index;
            camera_cfg.image_digits = config_.camera_image_digits;
            camera_cfg.min_depth = config_.camera_min_depth;
            auto projector = std::make_unique<CameraColorProjector>(camera_cfg);
            if (projector->loadCalibration()) {
                camera_projector_ = std::move(projector);
            } else {
                LOG_WARN_FMT("[TemporalOccupancyMapNode] Camera calibration failed; "
                             "continuing with semantic colors only");
            }
        } else {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] enable_color=true but camera paths are "
                         "incomplete; semantic colors only");
        }
    }
    running_ = true;
    LOG_INFO_FMT("[TemporalOccupancyMapNode] Started (map={}x{}x{}, res={}, color={}, camera={})",
                 config_.map_width, config_.map_height, config_.map_depth,
                 config_.resolution, config_.enable_color ? "on" : "off",
                 multi_camera_projector_ ? "multi-ready" :
                     (camera_projector_ ? "ready" : "off"));
    return true;
}

void TemporalOccupancyMapNode::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return;
    running_ = false;
    if (worker_.valid()) {
        try { worker_.get(); }
        catch (const std::exception& e) {
            LOG_ERROR_FMT("[TemporalOccupancyMapNode] Update failed: {}", e.what());
        }
    }
    try { map_->flush(); }
    catch (const std::exception& e) {
        LOG_ERROR_FMT("[TemporalOccupancyMapNode] Save failed: {}", e.what());
    }
    pending_.clear();
    camera_projector_.reset();
    multi_camera_projector_.reset();
    LOG_INFO_FMT("[TemporalOccupancyMapNode] Stopped");
}

bool TemporalOccupancyMapNode::keepOpen() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!worker_.valid()) {
        if (map_) map_->flush();
        return false;
    }
    // A final broadcast may have woken a sink already polled this round.
    if (worker_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        worker_.get();
    return true;
}

void TemporalOccupancyMapNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    if (!packet) {
        LOG_ERROR_FMT("[TemporalOccupancyMapNode] Null packet");
        return;
    }
    std::vector<std::shared_ptr<core::BasePacket>> outputs;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_ || !map_) {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] Node not started; dropping packet");
            return;
        }

        const auto occ = std::dynamic_pointer_cast<core::OccupancyPacket>(packet);
        const auto pose = std::dynamic_pointer_cast<core::EgoPosePacket>(packet);
        const auto cloud = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
        if (!occ && !pose && !(cloud && config_.lidar_geometry)) {
            LOG_ERROR_FMT("[TemporalOccupancyMapNode] Invalid packet type");
            return;
        }
        const auto id = packet->frame_id;
        if (has_last_processed_ && id <= last_processed_frame_) return;
        if (!pending_.count(id) && int(pending_.size()) >= config_.max_pending_frames) {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] Pending overflow; dropped frame {}",
                         pending_.begin()->first);
            pending_.erase(pending_.begin());
        }
        auto& entry = pending_[id];
        if (occ) entry.occupancy = occ;
        if (cloud) entry.cloud = cloud;
        if (pose) {
            entry.pose = *pose;
            entry.has_pose = true;
        }

        auto it = pending_.begin();
        while (it != pending_.end()) {
            if (!it->second.occupancy || !it->second.has_pose ||
                (config_.lidar_geometry && !it->second.cloud)) {
                ++it;
                continue;
            }
            const uint64_t fid = it->first;
            auto frame = std::move(it->second);
            it = pending_.erase(it);
            if (has_last_processed_ && fid <= last_processed_frame_) continue;
            if (config_.fused_static && (!frame.pose.timestamp_ns ||
                frame.pose.timestamp_ns != frame.occupancy->timestamp_ns))
                throw std::invalid_argument("rolling map timestamp mismatch");
            has_last_processed_ = true;
            last_processed_frame_ = fid;
            if (config_.async_updates) {
                // One writer owns the map. Bound backlog and keep update order.
                if (worker_.valid()) worker_.get();
                worker_ = std::async(std::launch::async, [this, frame=std::move(frame)] {
                    if (auto out = integrate(frame)) broadcast(out);
                });
            } else if (auto out = integrate(frame)) {
                outputs.push_back(out);
            }
        }
    }
    for (auto& out : outputs) broadcast(out);
}

std::shared_ptr<core::TemporalOccupancyPacket> TemporalOccupancyMapNode::integrate(
    const PendingFrame& frame) {
    const auto& occupancy = frame.occupancy;
    const auto& pose = frame.pose;
    const auto fid = occupancy->frame_id;
    core::TemporalMapStats stats;
    core::CameraColorObservation camera_observation;
    const core::CameraColorObservation* camera_ptr = nullptr;
    std::shared_ptr<const core::DecodedImages> images;
    std::vector<core::CameraColorObservation> multi_views;
    const std::vector<core::CameraColorObservation>* multi_ptr = nullptr;
    if (multi_camera_projector_ && multi_camera_projector_->loaded()) {
        if (config_.online_rgb) {
            const auto slot = frame.cloud->replay;
            images = slot ? std::atomic_load(&slot->images) : nullptr;
            if (!images || !multi_camera_projector_->borrowFrame(fid, occupancy->timestamp_ns,
                                                                 *images, multi_views))
                throw std::runtime_error("Online RGB requires six synchronized shared camera images");
            multi_ptr = &multi_views;
        } else if (multi_camera_projector_->loadFrame(fid, multi_views)) {
            multi_ptr = &multi_views;
        } else {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] Missing multi-camera frame {}; "
                         "keeping semantic colors", fid);
        }
    } else if (camera_projector_ && camera_projector_->calibrated()) {
        if (camera_projector_->loadFrame(fid, camera_observation)) {
            camera_ptr = &camera_observation;
        } else {
            LOG_WARN_FMT("[TemporalOccupancyMapNode] Missing camera image for frame {}; "
                         "keeping semantic colors", fid);
        }
    }
    auto snapshot = multi_ptr
                        ? map_->updateWithCameras(*occupancy, pose, &stats, *multi_ptr, frame.cloud.get())
                        : map_->update(*occupancy, pose, &stats, camera_ptr, frame.cloud.get());
    if (!snapshot) {
        LOG_WARN_FMT("[TemporalOccupancyMapNode] Skipping frame {} (invalid input)",
                     fid);
        return nullptr;
    }

    auto out = std::make_shared<core::TemporalOccupancyPacket>();
    out->frame_id = fid;
    out->timestamp_ns = occupancy->timestamp_ns;
    out->snapshot = snapshot;
    out->ego_x = pose.transform[3];
    out->ego_y = pose.transform[7];
    out->ego_z = pose.transform[11];
    out->ego_yaw = core::yawFromTransform(pose.transform);
    out->pose_source = pose.source;

    LOG_INFO_FMT(
        "[TemporalOccupancyMapNode] frame_id={} pose_source={} degraded={} "
        "reset_map={} ego_x={:.3f} ego_y={:.3f} ego_z={:.3f} "
        "observed_occupied={} observed_empty={} map_occupied={} "
        "retained_occupied={} recenter_count={} color_views={} color_updated={} "
        "update_ms={:.2f}",
        fid, pose.source == core::PoseSource::External ? "external" : "lidar_odometry",
        pose.degraded ? 1 : 0, pose.reset_map ? 1 : 0, out->ego_x, out->ego_y,
        out->ego_z, stats.observed_occupied, stats.observed_empty,
        stats.map_occupied, stats.retained_occupied, stats.recenter_count,
        multi_ptr ? multi_views.size() : (camera_ptr ? 1u : 0u),
        stats.color_updated, stats.update_ms);
    return out;
}

void configureNode(TemporalOccupancyMapNode& node, const nlohmann::json& params) {
    core::TemporalMapConfig map_cfg;
    map_cfg.async_updates = params.value("async_updates", false);
    map_cfg.global_map_path = params.value("global_map_path", "");
    map_cfg.map_frame = params.value("map_frame", "");
    map_cfg.lidar_geometry = params.value("lidar_geometry", false);
    map_cfg.online_rgb = params.value("online_rgb", false);
    map_cfg.optimize_splats = params.value("optimize_splats", false);
    map_cfg.photometric_fit = params.value("photometric_fit", false);
    map_cfg.photometric_cuda = params.value("photometric_cuda", false);
    map_cfg.photometric_keyframes = params.value("photometric_keyframes", 0);
    map_cfg.photometric_reference = params.value("photometric_reference", false);
    map_cfg.texture_keyframes = params.value("texture_keyframes", 0);
    map_cfg.surface_budget = params.value("surface_budget", 0);
    map_cfg.fused_static = params.value("fused_static", false);
    map_cfg.resolution = params.value("resolution", map_cfg.resolution);
    map_cfg.map_width = params.value("map_width", map_cfg.map_width);
    map_cfg.map_height = params.value("map_height", map_cfg.map_height);
    map_cfg.map_depth = params.value("map_depth", map_cfg.map_depth);
    map_cfg.recenter_threshold_cells = params.value("recenter_threshold_cells", map_cfg.recenter_threshold_cells);
    map_cfg.z_recenter_threshold_cells = params.value("z_recenter_threshold_cells", map_cfg.z_recenter_threshold_cells);
    map_cfg.hit_alpha = params.value("hit_alpha", map_cfg.hit_alpha);
    map_cfg.conflict_alpha = params.value("conflict_alpha", map_cfg.conflict_alpha);
    map_cfg.miss_alpha = params.value("miss_alpha", map_cfg.miss_alpha);
    map_cfg.occupied_threshold = params.value("occupied_threshold", map_cfg.occupied_threshold);
    map_cfg.min_confidence = params.value("min_confidence", map_cfg.min_confidence);
    map_cfg.decay_half_life_s = params.value("decay_half_life_s", map_cfg.decay_half_life_s);
    map_cfg.decay_sweep_interval_frames = params.value("decay_sweep_interval_frames", map_cfg.decay_sweep_interval_frames);
    map_cfg.nominal_frame_dt_s = params.value("nominal_frame_dt_s", map_cfg.nominal_frame_dt_s);
    map_cfg.use_free_space_clearing = params.value("use_free_space_clearing", map_cfg.use_free_space_clearing);
    map_cfg.enable_color = params.value("enable_color", map_cfg.enable_color);
    map_cfg.color_surface_only = params.value("color_surface_only", map_cfg.color_surface_only);
    map_cfg.reject_sky_colors = params.value("reject_sky_colors", map_cfg.reject_sky_colors);
    map_cfg.max_pending_frames = params.value("max_pending_frames", map_cfg.max_pending_frames);
    map_cfg.camera_image_dir = params.value("camera_image_dir", map_cfg.camera_image_dir);
    map_cfg.calib_velo_to_cam = params.value("calib_velo_to_cam", map_cfg.calib_velo_to_cam);
    map_cfg.calib_cam_to_cam = params.value("calib_cam_to_cam", map_cfg.calib_cam_to_cam);
    map_cfg.camera_index = params.value("camera_index", map_cfg.camera_index);
    map_cfg.camera_image_digits = params.value("camera_image_digits", map_cfg.camera_image_digits);
    map_cfg.camera_min_depth = params.value("camera_min_depth", map_cfg.camera_min_depth);
    map_cfg.camera_manifest = params.value("camera_manifest", map_cfg.camera_manifest);
    node.setTemporalMapConfig(map_cfg);
    LOG_INFO_FMT("[{}] Temporal map config: {}x{}x{} res={}, recenter_threshold={}, decay_half_life={}s, color={} (surface_only={}, reject_sky={}), camera_image_dir='{}', camera_manifest='{}'",
                 node.getName(), map_cfg.map_width, map_cfg.map_height, map_cfg.map_depth,
                 map_cfg.resolution, map_cfg.recenter_threshold_cells,
                 map_cfg.decay_half_life_s, map_cfg.enable_color,
                 map_cfg.color_surface_only, map_cfg.reject_sky_colors,
                 map_cfg.camera_image_dir, map_cfg.camera_manifest);
}

REGISTER_NODE("temporal_occupancy_map", TemporalOccupancyMapNode)

}  // namespace nodes
}  // namespace lidar_core
