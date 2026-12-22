#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lidar_core::nodes::flashocc {

constexpr int kViews = 6, kWidth = 1600, kHeight = 900;
constexpr int kSide = 200, kLevels = 16, kVoxels = kSide * kSide * kLevels;
constexpr float kResolution = 0.4f;

// Each row-major 3x4 matrix maps [u*d, v*d, d, 1] to key ego coordinates.
using Rays = std::array<std::array<float, 12>, kViews>;
using Images = std::array<const uint8_t*, kViews>;  // contiguous BGR8

class Engine {
public:
    Engine(const std::string& camera, const std::string& occupancy);
    ~Engine();
    void infer(const Images& images, const Rays& rays, std::vector<uint8_t>& classes,
               std::vector<uint8_t>* confidence = nullptr);

private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace lidar_core::nodes::flashocc
