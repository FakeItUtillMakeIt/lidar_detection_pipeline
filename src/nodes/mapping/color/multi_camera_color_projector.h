// src/nodes/mapping/color/multi_camera_color_projector.h
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "lidar_core/messages/temporal_map_types.hpp"

namespace lidar_core {
namespace core { struct DecodedImages; }
namespace nodes {

// Loads multi-camera projections/images from a prepared manifest
// (e.g. nuScenes mini prepared by tools/nuscenes/prepare_nuscenes_mini.py).
class MultiCameraColorProjector {
public:
    explicit MultiCameraColorProjector(const core::CameraProjectorConfig& config = {});

    bool loadManifest();
    bool loadFrame(uint64_t frame_id, std::vector<core::CameraColorObservation>& out);
    // The caller can keep a frame alive while decoding the next one.
    using ImageBuffers = std::vector<std::vector<uint8_t>>;
    bool loadFrame(uint64_t frame_id, std::vector<core::CameraColorObservation>& out,
                   ImageBuffers& buffers, const core::DecodedImages* shared = nullptr) const;
    // Borrow decoded buffers only for the lifetime of the shared frame.
    bool borrowFrame(uint64_t id, uint64_t stamp, const core::DecodedImages& shared,
                     std::vector<core::CameraColorObservation>& out) const;
    bool loaded() const { return loaded_; }
    size_t frameCount() const { return frames_.size(); }
    size_t cameraCount() const { return max_cameras_; }

private:
    struct CameraSpec {
        std::string name;
        std::string image_path;
        std::array<float, 12> projection{};
    };
    struct FrameSpec {
        uint64_t stamp = 0;
        bool synchronized = true;
        std::vector<CameraSpec> cameras;
    };

    core::CameraProjectorConfig config_;
    bool loaded_ = false;
    std::unordered_map<uint64_t, FrameSpec> frames_;
    size_t max_cameras_ = 0;
    ImageBuffers image_buffers_;
};

}  // namespace nodes
}  // namespace lidar_core
