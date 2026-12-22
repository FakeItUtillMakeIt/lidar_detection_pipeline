#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace lidar_core::nodes::view {

// Static six-camera Depth Anything V2 engine. One producer owns the CUDA stream.
class DepthTrt {
public:
    using Images = std::array<const uint8_t*,6>;
    explicit DepthTrt(const std::string& plan);
    ~DepthTrt();
    int width() const;
    int height() const;
    // Returned [6,H,W] relative disparities are valid until the next call.
    float* predict(const Images& images, int width, int height);
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace lidar_core::nodes::view
