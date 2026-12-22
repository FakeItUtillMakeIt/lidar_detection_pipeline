// src/nodes/mapping/color/camera_color_projector.cpp
#include "camera_color_projector.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace lidar_core {
namespace nodes {

namespace {

std::string resolveCalibKey(const std::string& token) {
    std::string key = token;
    while (!key.empty() && key.back() == ':') key.pop_back();
    return key;
}

bool parseCalibFile(const std::string& path, std::map<std::string, std::vector<float>>& out) {
    std::ifstream file(path);
    if (!file.is_open()) {
        LOG_WARN_FMT("[CameraColorProjector] Cannot open calibration file: {}", path);
        return false;
    }
    std::string line;
    int parsed_lines = 0;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string key;
        if (!(iss >> key)) continue;
        const std::string resolved = resolveCalibKey(key);
        std::vector<float> values;
        std::string tok;
        bool ok = true;
        while (iss >> tok) {
            try {
                size_t pos = 0;
                const double v = std::stod(tok, &pos);
                if (pos != tok.size() || !std::isfinite(v)) {
                    ok = false;
                    break;
                }
                values.push_back(static_cast<float>(v));
            } catch (const std::exception&) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            LOG_WARN_FMT("[CameraColorProjector] Bad calibration token in {} key '{}'",
                         path, resolved);
            continue;
        }
        out[resolved] = values;
        parsed_lines++;
    }
    return parsed_lines > 0;
}

bool getValues(const std::map<std::string, std::vector<float>>& values,
               const std::string& key, size_t expected,
               std::vector<float>& out) {
    auto it = values.find(key);
    if (it == values.end() || it->second.size() != expected) {
        LOG_WARN_FMT("[CameraColorProjector] Calibration key '{}' missing or wrong size",
                     key);
        return false;
    }
    out = it->second;
    return true;
}

}  // namespace

CameraColorProjector::CameraColorProjector(const core::CameraProjectorConfig& config)
    : config_(config) {
    if (config_.camera_index < 0 || config_.camera_index > 99) {
        config_.camera_index = 2;
    }
    if (config_.image_digits < 1 || config_.image_digits > 18) {
        config_.image_digits = 10;
    }
    if (!std::isfinite(config_.min_depth) || config_.min_depth < 0.0f) {
        config_.min_depth = 0.5f;
    }
}

bool CameraColorProjector::loadCalibration() {
    calibrated_ = false;
    std::map<std::string, std::vector<float>> velo;
    std::map<std::string, std::vector<float>> cam;
    if (!parseCalibFile(config_.calib_velo_to_cam, velo) ||
        !parseCalibFile(config_.calib_cam_to_cam, cam)) {
        return false;
    }

    std::vector<float> Rv, Tv, Rrect, Prect;
    if (!getValues(velo, "R", 9, Rv) || !getValues(velo, "T", 3, Tv) ||
        !getValues(cam, "R_rect_00", 9, Rrect)) {
        return false;
    }
    const std::string p_rect_key =
        "P_rect_" + (config_.camera_index < 10 ? std::string("0") : std::string("")) +
        std::to_string(config_.camera_index);
    if (!getValues(cam, p_rect_key, 12, Prect)) {
        return false;
    }
    for (float v : Rv) if (!std::isfinite(v)) return false;
    for (float v : Tv) if (!std::isfinite(v)) return false;
    for (float v : Rrect) if (!std::isfinite(v)) return false;
    for (float v : Prect) if (!std::isfinite(v)) return false;

    // rect_velo = R_rect_00 * [Rv|Tv] (3x4)
    float rect_velo[12] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 3; ++k) {
                const float tv = (c < 3) ? Rv[static_cast<size_t>(k * 3 + c)]
                                         : Tv[static_cast<size_t>(k)];
                sum += Rrect[static_cast<size_t>(r * 3 + k)] * tv;
            }
            rect_velo[r * 4 + c] = sum;
        }
    }
    // P_full = P_rect_XX * [rect_velo; 0 0 0 1]
    std::array<float, 12> full{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float m = (k < 3) ? rect_velo[k * 4 + c] : (c == 3 ? 1.0f : 0.0f);
                sum += Prect[static_cast<size_t>(r * 4 + k)] * m;
            }
            full[static_cast<size_t>(r * 4 + c)] = sum;
        }
    }
    for (float v : full) {
        if (!std::isfinite(v)) {
            LOG_WARN_FMT("[CameraColorProjector] Non-finite composed projection matrix");
            return false;
        }
    }
    projection_ = full;
    calibrated_ = true;
    LOG_INFO_FMT("[CameraColorProjector] Loaded calibration: camera={}, P=[{:.3f} {:.3f} {:.3f} {:.3f}; {:.3f} {:.3f} {:.3f} {:.3f}; {:.3f} {:.3f} {:.3f} {:.3f}]",
                 config_.camera_index,
                 projection_[0], projection_[1], projection_[2], projection_[3],
                 projection_[4], projection_[5], projection_[6], projection_[7],
                 projection_[8], projection_[9], projection_[10], projection_[11]);
    return true;
}

bool CameraColorProjector::loadFrame(uint64_t frame_id,
                                     core::CameraColorObservation& out) {
    out = core::CameraColorObservation{};
    if (!calibrated_) {
        return false;
    }
#ifdef WITH_OPENCV
    if (config_.image_dir.empty()) {
        LOG_WARN_FMT("[CameraColorProjector] Empty camera image_dir");
        return false;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "%0*llu.png", config_.image_digits,
                  static_cast<unsigned long long>(frame_id));
    const std::string path = config_.image_dir + "/" + name;
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty() || bgr.channels() != 3) {
        LOG_WARN_FMT("[CameraColorProjector] Failed to read camera image: {}", path);
        return false;
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    const size_t bytes = rgb.total() * 3u;
    image_rgb_.resize(bytes);
    if (rgb.isContinuous()) {
        std::copy(rgb.data, rgb.data + bytes, image_rgb_.begin());
    } else {
        size_t dst = 0;
        for (int r = 0; r < rgb.rows; ++r) {
            const uint8_t* row = rgb.ptr<uint8_t>(r);
            std::copy(row, row + static_cast<size_t>(rgb.cols) * 3u,
                      image_rgb_.begin() + static_cast<long>(dst));
            dst += static_cast<size_t>(rgb.cols) * 3u;
        }
    }
    out.rgb = image_rgb_.data();
    out.width = rgb.cols;
    out.height = rgb.rows;
    out.projection = projection_;
    out.min_depth = config_.min_depth;
    return true;
#else
    (void)frame_id;
    return false;
#endif
}

}  // namespace nodes
}  // namespace lidar_core
