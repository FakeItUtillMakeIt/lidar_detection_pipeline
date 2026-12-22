#pragma once

#include "engine.h"
#include <filesystem>
#include <map>
#include "lidar_core/messages/packet.h"

namespace lidar_core::nodes::flashocc {
struct Frame {
    std::array<std::string, kViews> paths;
    Rays rays;
    std::array<float, 3> reference_translation;
    uint64_t timestamp_ns = 0;
};
using Manifest = std::map<uint64_t, Frame>;

// Image paths and calibration travel together. Decoding stays in the inference thread.
struct CameraFramePacket final : core::BasePacket {
    Frame frame;
    std::shared_ptr<core::BasePacket> clone() const override {
        return std::make_shared<CameraFramePacket>(*this);
    }
};

Manifest loadManifest(const std::filesystem::path& path, int max_camera_skew_ms = 0);
} // namespace lidar_core::nodes::flashocc
