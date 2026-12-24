// src/nodes/mapping/color/multi_camera_color_projector.cpp
#include "multi_camera_color_projector.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "3rd_party/log_mgr/log_mgr.h"

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#include "nodes/source/replay/decoded_images.h"
#endif

namespace lidar_core {
namespace nodes {

MultiCameraColorProjector::MultiCameraColorProjector(
    const core::CameraProjectorConfig& config)
    : config_(config) {
    if (!std::isfinite(config_.min_depth) || config_.min_depth < 0.0f) {
        config_.min_depth = 0.2f;
    }
}

bool MultiCameraColorProjector::loadManifest() {
    loaded_ = false;
    frames_.clear();
    max_cameras_ = 0;
    if (config_.manifest_path.empty()) {
        LOG_WARN_FMT("[MultiCameraColorProjector] Empty manifest path");
        return false;
    }
    std::ifstream file(config_.manifest_path);
    if (!file.is_open()) {
        LOG_WARN_FMT("[MultiCameraColorProjector] Cannot open manifest: {}",
                     config_.manifest_path);
        return false;
    }
    nlohmann::json root;
    try {
        file >> root;
    } catch (const std::exception& e) {
        LOG_WARN_FMT("[MultiCameraColorProjector] Invalid JSON manifest {}: {}",
                     config_.manifest_path, e.what());
        return false;
    }
    if (!root.is_object() || !root.contains("frames") || !root["frames"].is_array()) {
        LOG_WARN_FMT("[MultiCameraColorProjector] Manifest missing frames array: {}",
                     config_.manifest_path);
        return false;
    }
    const std::filesystem::path manifest_dir =
        std::filesystem::path(config_.manifest_path).parent_path();

    for (const auto& fj : root["frames"]) {
        if (!fj.is_object() || !fj.contains("frame_id") ||
            !(fj["frame_id"].is_number_unsigned() || fj["frame_id"].is_number_integer())) {
            LOG_WARN_FMT("[MultiCameraColorProjector] Skipping malformed frame entry");
            continue;
        }
        const uint64_t frame_id = fj["frame_id"].get<uint64_t>();
        FrameSpec spec;
        const auto lidar = fj.value("lidar_timestamp", uint64_t{0});
        spec.stamp = lidar * 1000;
        if (fj.contains("cameras") && fj["cameras"].is_array()) {
            for (const auto& cj : fj["cameras"]) {
                if (!cj.is_object() || !cj.contains("image") ||
                    !cj["image"].is_string() || !cj.contains("projection") ||
                    !cj["projection"].is_array() ||
                    cj["projection"].size() != 12) {
                    LOG_WARN_FMT("[MultiCameraColorProjector] Skipping malformed camera in frame {}",
                                 frame_id);
                    continue;
                }
                const auto stamp = cj.value("timestamp", uint64_t{0});
                if (std::max(stamp, lidar) - std::min(stamp, lidar) > 60000) spec.synchronized = false;
                CameraSpec cam;
                cam.name = cj.value("name", std::string("camera"));
                const std::string image = cj["image"].get<std::string>();
                const std::filesystem::path image_path(image);
                cam.image_path = image_path.is_absolute()
                                     ? image_path.string()
                                     : (manifest_dir / image_path).lexically_normal().string();
                bool finite = true;
                for (size_t i = 0; i < 12; ++i) {
                    if (!cj["projection"][i].is_number()) {
                        finite = false;
                        break;
                    }
                    cam.projection[i] = cj["projection"][i].get<float>();
                    if (!std::isfinite(cam.projection[i])) finite = false;
                }
                if (!finite) {
                    LOG_WARN_FMT("[MultiCameraColorProjector] Non-finite projection in frame {} camera {}",
                                 frame_id, cam.name);
                    continue;
                }
                spec.cameras.push_back(std::move(cam));
            }
        }
        max_cameras_ = std::max(max_cameras_, spec.cameras.size());
        frames_[frame_id] = std::move(spec);
    }
    if (frames_.empty()) {
        LOG_WARN_FMT("[MultiCameraColorProjector] Manifest has no valid frames: {}",
                     config_.manifest_path);
        return false;
    }
    loaded_ = true;
    LOG_INFO_FMT("[MultiCameraColorProjector] Loaded manifest {}: frames={}, max_cameras={}",
                 config_.manifest_path, frames_.size(), max_cameras_);
    return true;
}

bool MultiCameraColorProjector::loadFrame(
    uint64_t frame_id, std::vector<core::CameraColorObservation>& out) {
    return loadFrame(frame_id,out,image_buffers_);
}

bool MultiCameraColorProjector::loadFrame(
    uint64_t frame_id, std::vector<core::CameraColorObservation>& out, ImageBuffers& buffers,
    const core::DecodedImages* shared) const {
    out.clear();
    if (!loaded_) return false;
    auto it = frames_.find(frame_id);
    if (it == frames_.end()) {
        return false;
    }
    const FrameSpec& spec = it->second;
    buffers.resize(spec.cameras.size());
    out.reserve(spec.cameras.size());
#ifdef WITH_OPENCV
    // Decode independently, then compact missing images in manifest order.
    out.resize(spec.cameras.size());
    // OpenCV can serialize parallel_for_ during concurrent rendering.
    // Keep the six decoders independent of the render thread's parallel regions.
    const size_t workers=std::min<size_t>(6,spec.cameras.size());
    auto decode=[&](size_t start) {
        for (size_t i=start;i<spec.cameras.size();i+=workers) {
            const auto& cam=spec.cameras[i];
            cv::Mat bgr;
            if (shared && shared->frame_id == frame_id) {
                const auto found = shared->bgr.find(cam.image_path);
                if (found != shared->bgr.end()) bgr = found->second;
            }
            if (bgr.empty()) bgr=cv::imread(cam.image_path,cv::IMREAD_COLOR);
            if (bgr.empty() || bgr.channels()!=3) {
                LOG_WARN_FMT("[MultiCameraColorProjector] Failed to read frame {} camera {}",
                             frame_id,cam.name);
                continue;
            }
            auto& buf=buffers[i];
            buf.resize(bgr.total()*3);
            cv::Mat rgb(bgr.size(),CV_8UC3,buf.data());
            cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
            auto& obs=out[i];
            obs.rgb=buf.data();
            obs.width=bgr.cols;
            obs.height=bgr.rows;
            obs.projection=cam.projection;
            obs.min_depth=config_.min_depth;
        }
    };
    std::vector<std::future<void>> jobs;
    for (size_t i=1;i<workers;++i)
        jobs.push_back(std::async(std::launch::async,decode,i));
    decode(0);
    for (auto& job:jobs) job.get();
    out.erase(std::remove_if(out.begin(),out.end(),[](const auto& obs){return !obs.rgb;}),out.end());
#else
    (void)spec;
    (void)shared;
    return false;
#endif
    return !out.empty();
}

bool MultiCameraColorProjector::borrowFrame(
    uint64_t id, uint64_t stamp, const core::DecodedImages& shared,
    std::vector<core::CameraColorObservation>& out) const {
    out.clear();
#ifdef WITH_OPENCV
    auto it = frames_.find(id);
    if (it == frames_.end() || shared.frame_id != id || !stamp || stamp != it->second.stamp ||
        !it->second.synchronized || it->second.cameras.size() != 6) return false;
    for (const auto& cam : it->second.cameras) {
        auto image = shared.bgr.find(cam.image_path);
        if (image == shared.bgr.end()) return false;
        const auto& bgr = image->second;
        if (bgr.empty() || !bgr.isContinuous() || bgr.type() != CV_8UC3) return false;
        out.push_back({bgr.data, bgr.cols, bgr.rows, cam.projection, config_.min_depth, true});
    }
    return true;
#else
    return false;
#endif
}

}  // namespace nodes
}  // namespace lidar_core
