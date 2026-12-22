// src/nodes/mapping/color/camera_color_projector.h
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "lidar_core/messages/temporal_map_types.hpp"

namespace lidar_core {
namespace nodes {

// Loads KITTI rectified camera calibration and per-frame color images.
class CameraColorProjector {
public:
    explicit CameraColorProjector(const core::CameraProjectorConfig& config = {});

    bool loadCalibration();
    bool loadFrame(uint64_t frame_id, core::CameraColorObservation& out);
    bool calibrated() const { return calibrated_; }

private:
    core::CameraProjectorConfig config_;
    std::array<float, 12> projection_{};
    bool calibrated_ = false;
    std::vector<uint8_t> image_rgb_;
};

}  // namespace nodes
}  // namespace lidar_core
