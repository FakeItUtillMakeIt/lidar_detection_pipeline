// include/lidar_core/messages/costmap_types.hpp
#pragma once

#include <array>

namespace lidar_core {
namespace core {

struct CostmapConfig {
    float resolution = 0.2f;          // 2D BEV cell size (m)
    float inflation_radius = 0.5f;    // hard lethal inflation around obstacles (m)
    float influence_dist = 2.0f;      // soft cost falloff distance (m)
    float min_obstacle_z = -2.0f;     // 2D projection z band (m)
    float max_obstacle_z = 1.0f;
    float lethal_cost = 1.0f;
    float lethal_threshold = 0.5f;
    std::array<float, 20> class_costs = {
        0.0f,  // 0 empty/unlabeled
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,  // 1..8 vehicles/people
        0.0f,  // 9 road
        0.0f,  // 10 parking
        0.25f, // 11 sidewalk
        0.15f, // 12 other-ground
        1.0f,  // 13 building
        1.0f,  // 14 fence
        1.0f,  // 15 vegetation
        1.0f,  // 16 trunk
        0.15f, // 17 terrain
        1.0f,  // 18 pole
        1.0f   // 19 traffic-sign
    };
};

}  // namespace core
}  // namespace lidar_core
