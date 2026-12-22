// src/nodes/mapping/multi_camera_color_projector.cpp
#include "multi_camera_color_projector.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "3rd_party/log_mgr/log_mgr.h"

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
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
    out.clear();
    image_buffers_.clear();
    if (!loaded_) return false;
    auto it = frames_.find(frame_id);
    if (it == frames_.end()) {
        return false;
    }
    const FrameSpec& spec = it->second;
    image_buffers_.resize(spec.cameras.size());
    out.reserve(spec.cameras.size());
#ifdef WITH_OPENCV
    for (size_t i = 0; i < spec.cameras.size(); ++i) {
        const CameraSpec& cam = spec.cameras[i];
        cv::Mat bgr = cv::imread(cam.image_path, cv::IMREAD_COLOR);
        if (bgr.empty() || bgr.channels() != 3) {
            LOG_WARN_FMT("[MultiCameraColorProjector] Failed to read frame {} camera {}: {}",
                         frame_id, cam.name, cam.image_path);
            continue;
        }
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        const size_t bytes = rgb.total() * 3u;
        auto& buf = image_buffers_[i];
        buf.resize(bytes);
        if (rgb.isContinuous()) {
            std::copy(rgb.data, rgb.data + bytes, buf.begin());
        } else {
            size_t dst = 0;
            for (int r = 0; r < rgb.rows; ++r) {
                const uint8_t* row = rgb.ptr<uint8_t>(r);
                std::copy(row, row + static_cast<size_t>(rgb.cols) * 3u,
                          buf.begin() + static_cast<long>(dst));
                dst += static_cast<size_t>(rgb.cols) * 3u;
            }
        }
        core::CameraColorObservation obs;
        obs.rgb = buf.data();
        obs.width = rgb.cols;
        obs.height = rgb.rows;
        obs.projection = cam.projection;
        obs.min_depth = config_.min_depth;
        out.push_back(obs);
    }
#else
    (void)spec;
    return false;
#endif
    return !out.empty();
}

}  // namespace nodes
}  // namespace lidar_core
