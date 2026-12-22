#pragma once

#include "lidar_core/core/temporal_map_types.hpp"
#include "nodes/mapping/gaussian_packet.h"
#include <unordered_map>

namespace lidar_core::nodes::view {

struct MapOptions {
    float voxel = .05f;
    float radius = .085f;
    float range = 60.f;
    int history = 12;
    int object_history = 3;
    int max_points = 800000;
};

// The camera observations are borrowed only during this call.
Points colorCloud(const std::vector<core::PointXYZI>& cloud,
                  const std::vector<core::CameraColorObservation>& cameras, float radius);

class GaussianMap {
public:
    explicit GaussianMap(MapOptions options);
    Points update(const Points& local, const core::EgoPosePacket& pose,
                  const std::vector<core::Detection>& boxes);
    void clear();
private:
    struct Cell { Splat point; uint64_t frame; };
    using Grid = std::unordered_map<uint64_t, Cell>;
    MapOptions options_;
    Grid world_;
    std::unordered_map<int,Grid> objects_;
};

} // namespace lidar_core::nodes::view
