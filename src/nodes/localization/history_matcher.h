#pragma once
#include "submap_odometry.h"

namespace lidar_core::nodes {

// Read-only, same-direction revisit matching. Never changes the odometry origin.
class HistoryMatcher {
public:
    HistoryMatcher(const std::string& database, const std::string& clouds);
    void match(const std::vector<core::PointXYZI>& scan, core::EgoPosePacket& pose);

private:
    using Descriptor = std::array<float, 240>;
    struct Keyframe {
        std::string path;
        core::Transform4f transform;
        Descriptor descriptor;
        bool road;
    };
    static Descriptor describe(const std::vector<core::PointXYZI>& points);
    std::vector<Keyframe> history_;
    core::Transform4f last_alignment_{};
    uint64_t last_frame_ = 0;
    bool pending_ = false;
};
}  // namespace lidar_core::nodes
