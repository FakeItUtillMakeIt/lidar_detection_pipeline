#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <opencv2/core.hpp>

namespace lidar_core::core {

// Read-only after FlashOCC publishes the frame. Mat headers retain the pixels.
struct DecodedImages {
    uint64_t frame_id;
    std::unordered_map<std::string, cv::Mat> bgr;
};

} // namespace lidar_core::core
