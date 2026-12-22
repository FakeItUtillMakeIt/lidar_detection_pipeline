#pragma once

#include "engine.h"
#include <filesystem>
#include <unordered_map>

namespace lidar_core::nodes::flashocc {
struct Frame {
    std::array<std::string, kViews> paths;
    Rays rays;
    std::array<float, 3> lidar_translation;
};
using Manifest = std::unordered_map<uint64_t, Frame>;

Manifest loadManifest(const std::filesystem::path& path);
} // namespace lidar_core::nodes::flashocc
