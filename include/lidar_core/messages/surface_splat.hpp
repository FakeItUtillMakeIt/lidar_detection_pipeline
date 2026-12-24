#pragma once

namespace lidar_core::core {
struct SurfaceSplat {
    float x, y, z, radius;
    unsigned char r, g, b;
    // World-space unit normal scaled by 127. Zero means unconstrained.
    signed char nx = 0, ny = 0, nz = 0;
    unsigned char opacity = 255;
    // Fitted normal / tangent standard deviation. Zero selects the legacy footprint.
    float normal_scale = 0;
    // Quantized first-order directional RGB, centred on the observed directions.
    signed char sh[9]{};
    signed char mean_direction[3]{};
    unsigned char dense_support = 0;
};
}  // namespace lidar_core::core
