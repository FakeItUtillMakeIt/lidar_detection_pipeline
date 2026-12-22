#pragma once

#include <cstddef>

namespace lidar_core::nodes::view {

// Screen-space footprint of an isotropic 3D Gaussian. Values are in pixel
// coordinates except depth and tolerance, which are in metres.
struct Projected {
    float u, v, depth, tolerance, inv_variance;
    int x0, x1, y0, y1;
    unsigned char b, g, r;
};

bool cudaAvailable();
bool rasterCuda(const Projected* points, std::size_t count, int width, int height,
                unsigned char* bgr);

} // namespace lidar_core::nodes::view
