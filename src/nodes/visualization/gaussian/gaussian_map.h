#pragma once

#include "lidar_core/messages/temporal_map_types.hpp"
#include "gaussian_packet.h"
#include <unordered_map>

namespace lidar_core::nodes::view {

struct MapOptions {
    float voxel = .05f;
    float radius = .085f;
    float range = 60.f;
    int history = 12;
    int object_history = 3;
    int max_points = 800000;
    bool refine_tracks = false;
};

// Metric anchors from occupied cells bordering free space toward the rig.
std::vector<core::PointXYZI> occupancyAnchors(const core::OccupancyPacket& grid, float height);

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
    // Compact static cells in one pass each update. Bucket chains hold indices
    // rather than pointers, so vector growth cannot invalidate the index.
    struct WorldCell {
        uint64_t key, frame;
        Splat point;
        int next;
    };
    std::vector<WorldCell> world_;
    std::vector<int> heads_;
    struct Object {
        Grid cells;
        float yaw=0, w=0, l=0, h=0;
        int category=-1;
        uint64_t last=0;
    };
    std::unordered_map<int,Object> objects_;
};

} // namespace lidar_core::nodes::view
