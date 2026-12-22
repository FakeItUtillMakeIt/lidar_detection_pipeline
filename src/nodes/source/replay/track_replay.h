#pragma once
#include "lidar_core/messages/packet.h"

namespace lidar_core::nodes {
using TrackFrames=std::vector<std::vector<core::Detection>>;
// Source rows are [id,x,y,z,dx,dy,dz,yaw]. Return length along local X.
TrackFrames loadTrackFrames(const std::string& file);
} // namespace lidar_core::nodes
