#pragma once
#include "scene.h"
#include <algorithm>
#include <deque>

namespace lidar_core::nodes::view {

using History = std::deque<std::shared_ptr<const Scene>>;
using RenderClock = std::chrono::steady_clock;

// Geometry stays in world coordinates. Copy only the snapshot handles and
// interpolate the camera anchor and vehicle, never the map or its depth grid.
inline Scene sampleScene(const History& frames, RenderClock::time_point at,
                         bool& interpolated) {
    interpolated=false;
    if (frames.empty()) throw std::invalid_argument("empty scene history");
    auto next=std::upper_bound(frames.begin(),frames.end(),at,
        [](auto time,const auto& frame){return time<frame->sample_time;});
    if (next==frames.begin()) return **next;
    const auto& a=**std::prev(next);
    // Nominally coincident 10 Hz and 30 Hz ticks can differ by nanoseconds.
    constexpr auto epsilon=std::chrono::microseconds(1);
    if (next==frames.end() || at-a.sample_time<epsilon) return a;
    const auto& b=**next;
    if (b.sample_time-at<epsilon) return b;
    const auto span=b.sample_time-a.sample_time;
    if (b.reset_map || b.pose.frame_id!=a.pose.frame_id+1 ||
        a.pose.pose_source!=b.pose.pose_source || span>std::chrono::seconds(1)) return a;
    const float f=std::chrono::duration<float>(at-a.sample_time).count()/
                  std::chrono::duration<float>(span).count();
    interpolated=true;
    Scene out=f<.5f ? a : b;
    auto mix=[f](float x,float y){return x+f*(y-x);};
    out.pose.ego_x=mix(a.pose.ego_x,b.pose.ego_x);
    out.pose.ego_y=mix(a.pose.ego_y,b.pose.ego_y);
    out.pose.ego_z=mix(a.pose.ego_z,b.pose.ego_z);
    out.pose.ego_yaw=a.pose.ego_yaw+f*std::remainder(b.pose.ego_yaw-a.pose.ego_yaw,float(2*CV_PI));
    out.sample_time=at;
    return out;
}
} // namespace lidar_core::nodes::view
