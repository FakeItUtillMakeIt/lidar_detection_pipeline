#pragma once

#include "camera_surface.h"
#include "splat.h"
#include <unordered_map>

namespace lidar_core::nodes::view {

// Keep measured colours separate from the depth network's supplemental points.
// Local metric coordinates follow a track, never a persistent map tile.
class VehicleTextureMemory {
    struct Cell {
        cv::Vec3f local;
        cv::Vec3b bgr;
        uint64_t frame;
    };
    struct Track {
        std::unordered_map<int,Cell> samples;
        cv::Vec3f center, size;
        float yaw = 0;
    };
    std::unordered_map<int,Track> tracks_;
    core::EgoPosePacket previous_;

public:
    size_t update(CameraSurfaces& surfaces, const core::EgoPosePacket& pose,
                  const std::vector<Splat>& measured, int frames) {
        if (!pose.valid || pose.degraded || pose.reset_map || !previous_.valid ||
            previous_.source != pose.source || pose.frame_id != previous_.frame_id+1 ||
            pose.timestamp_ns <= previous_.timestamp_ns ||
            pose.timestamp_ns - previous_.timestamp_ns > 750000000)
            tracks_.clear();
        previous_ = pose;
        if (!pose.valid || pose.degraded || frames <= 0) return 0;
        std::unordered_map<int,Track> next;
        size_t reused = 0;
        for (auto& object : surfaces.occluders) {
            const auto& b = object.box;
            if (b.class_id != 0 || b.w > 16 || b.l > 16 || b.h > 8 ||
                next.count(b.track_id)) continue;
            const auto center = .5f*(object.corners[0]+object.corners[7]);
            const cv::Vec3f size(b.w,b.l,b.h);
            float yaw = b.rt + core::yawFromTransform(pose.transform);
            float c = std::cos(b.rt), s = std::sin(b.rt);
            auto& track = next[b.track_id];
            const auto it = tracks_.find(b.track_id);
            if (it != tracks_.end()) {
                const auto& old = it->second;
                const float cosine = std::cos(yaw-old.yaw);
                bool match = std::abs(cosine) > .7f && cv::norm(center-old.center) < 6;
                for (int k=0; k<3; ++k)
                    match &= std::max(size[k],old.size[k]) <= 1.5f*std::min(size[k],old.size[k]);
                if (match) {
                    if (cosine < 0) {
                        c = -c;
                        s = -s;
                        yaw += float(CV_PI);
                    }
                    track.samples = std::move(it->second.samples);
                }
            }
            track.yaw = yaw;
            track.size = size;
            track.center = center;
            auto& cells = track.samples;
            for (auto pos=cells.begin(); pos!=cells.end();) {
                if (pose.frame_id-pos->second.frame >= uint64_t(frames)) pos=cells.erase(pos);
                else ++pos;
            }
            const auto inside = [&](const cv::Vec3f& q) {
                return std::abs(q[0]) <= b.w*.5f && std::abs(q[1]) <= b.l*.5f &&
                       q[2] > -.35f*b.h && q[2] <= .5f*b.h;
            };
            for (const auto& p : measured) {
                const float dx=p.x-b.x, dy=p.y-b.y;
                const cv::Vec3f q(c*dx+s*dy, c*dy-s*dx, p.z-b.z);
                if (!inside(q)) continue;
                // At most 16 m per axis, at 8 cm resolution.
                int key = 0;
                for (float value : q.val) key = key*256 + int((value+8)*12.5f);
                auto pos = cells.find(key);
                if (pos == cells.end()) {
                    if (cells.size() < 1024) cells.emplace(key,Cell{q,{p.b,p.g,p.r},pose.frame_id});
                    continue;
                }
                auto& cell = pos->second;
                if (cell.frame == pose.frame_id) continue;
                cv::Vec3b color(p.b,p.g,p.r);
                if (cv::norm(color,cell.bgr,cv::NORM_INF) < 48)
                    for (int k=0; k<3; ++k) color[k] = (2*color[k]+cell.bgr[k]+1)/3;
                cell = {q,color,pose.frame_id};
            }
            auto& samples = object.texture;
            samples.reserve(cells.size());
            for (const auto& entry : cells) {
                const auto& cell = entry.second;
                const auto& q = cell.local;
                if (!inside(q)) continue;
                cv::Vec3f world;
                core::transformPoint(pose.transform,b.x+c*q[0]-s*q[1],b.y+s*q[0]+c*q[1],b.z+q[2],
                                     world[0],world[1],world[2]);
                const auto age = pose.frame_id-cell.frame;
                samples.push_back({world,cell.bgr,1.f-float(age)/frames});
                reused += age > 0;
            }
        }
        tracks_ = std::move(next);
        return reused;
    }
};

} // namespace lidar_core::nodes::view
