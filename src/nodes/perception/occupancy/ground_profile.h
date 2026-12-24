#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace lidar_core::nodes {
class GroundProfile {
    static constexpr int sectors = 120, ranges = 80;
    std::vector<float> heights_ = std::vector<float>(sectors*ranges, INFINITY);

public:
    static int index(float x, float y) {
        const int sector = std::clamp(int(std::atan2(y,x)*(sectors/6.2831853f)+sectors/2),0,sectors-1);
        const int range = std::min(int(std::sqrt(x*x+y*y)),ranges-1);
        return sector*ranges+range;
    }
    void observe(int index, float z) {
        heights_[index] = std::min(heights_[index], z);
    }
    void fit(float height) {
        for (int sector=0; sector<sectors; ++sector) {
            float ground = -height;
            int prev = 0;
            for (int r=0; r<ranges; ++r) {
                auto& z = heights_[sector*ranges+r];
                // Bridge gaps between laser rings, limiting rise across occlusions.
                const float limit = .05f + .09f*std::min(r-prev, 7);
                if (std::abs(z-ground) <= limit) {
                    ground = z;
                    prev = r;
                }
                z = ground;
            }
        }
    }
    float operator[](int index) const { return heights_[index]; }
};

} // namespace lidar_core::nodes
