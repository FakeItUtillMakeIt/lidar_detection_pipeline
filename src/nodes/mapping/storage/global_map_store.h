#pragma once

#include "lidar_core/messages/temporal_map_types.hpp"
#include <functional>
#include <memory>
#include <string>

namespace lidar_core::nodes {

// A single map worker owns the store. Only the latest immutable window and
// uncommitted poses are retained in memory, regardless of travel distance.
class GlobalMapStore {
public:
    using Snapshot = core::TemporalOccupancySnapshot;
    using Restore = std::function<void(size_t, uint8_t)>;

    static std::unique_ptr<GlobalMapStore> open(const std::string& path,
                                               const std::string& frame, float resolution,
                                               bool require_new = false);
    virtual ~GlobalMapStore() = default;
    virtual size_t enter(const Snapshot& window, const Restore& restore) = 0;
    virtual void integrateGeometry(Snapshot& window, const core::EgoPosePacket& pose,
                                   const std::vector<core::PointXYZI>& points,
                                   const std::vector<core::CameraColorObservation>* cameras,
                                   const core::TemporalMapConfig& config) = 0;
    virtual void record(std::shared_ptr<const Snapshot> snapshot, const core::EgoPosePacket& pose) = 0;
    virtual void flush() = 0;
};

} // namespace lidar_core::nodes
