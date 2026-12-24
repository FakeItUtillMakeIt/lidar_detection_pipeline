#pragma once

#include "scene.h"
#include <deque>
#include <map>
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {

// The two map workers finish independently. Pair the actual sensor frames
// before pose interpolation so replay never paints another frame's map.
class LocalMap {
    struct Pair {
        std::shared_ptr<Scene> scene;
        std::shared_ptr<const core::TemporalOccupancyPacket> map;
    };
    std::map<uint64_t, Pair> pending_;
    std::deque<cv::Point2f> trail_;

    cv::Mat paint(const core::TemporalOccupancyPacket& packet, int size) {
        const auto& grid = *packet.snapshot;
        if (grid.width <= 0 || grid.height <= 0 || grid.depth <= 0 || !(grid.resolution > 0) ||
            (!grid.lidar_support.empty() && grid.lidar_support.size()!=grid.classes.size()) ||
            grid.classes.size() != size_t(grid.width)*grid.height*grid.depth)
            throw std::invalid_argument("Invalid local map snapshot");
        // World +X points up, +Y left. Keep the aspect ratio in rectangular maps.
        const int span = std::max(grid.width, grid.height);
        cv::Mat3b bev(span,span,cv::Vec3b(32,24,19));
        for (int x=0; x<grid.width; ++x) {
            for (int y=0; y<grid.height; ++y) {
                const auto base = grid.index(x,y,0);
                auto& color = bev(span-1-x,span-1-y);
                for (int z=0; z<grid.depth; ++z) {
                    const auto c = grid.classes[base+z];
                    if (!c) continue;
                    if (!grid.lidar_support.empty()) {
                        if (!grid.lidar_support[base+z]) continue;
                        const float dz=grid.origin_z+(z+.5f)*grid.resolution-packet.ego_z;
                        if ((c>=13 && c!=17) ? (dz < -1.4f || dz > .8f) : dz > -.8f)
                            continue;
                    }
                    if (c>=13 && c!=17) {
                        color = c==15 ? cv::Vec3b(87,145,96) : cv::Vec3b(194,187,170);
                        break;
                    }
                    color = c==9 ? cv::Vec3b(107,92,65) : cv::Vec3b(73,65,54);
                }
            }
        }
        cv::Mat3b panel(size+24,size,cv::Vec3b(32,24,19));
        auto area = panel.rowRange(24,size+24);
        cv::resize(bev,area,area.size(),0,0,cv::INTER_AREA);
        const float scale = size/(span*grid.resolution);
        auto pixel = [&](cv::Point2f p) {
            return cv::Point(size-1-cvRound((p.y-grid.origin_y)*scale),
                             size-1-cvRound((p.x-grid.origin_x)*scale));
        };
        if (!trail_.empty() && std::hypot(trail_.back().x-packet.ego_x,trail_.back().y-packet.ego_y)
                                  > span*grid.resolution*.5f) trail_.clear();
        trail_.emplace_back(packet.ego_x,packet.ego_y);
        if (trail_.size()>128) trail_.pop_front();
        for (size_t i=1;i<trail_.size();++i)
            cv::line(area,pixel(trail_[i-1]),pixel(trail_[i]),{244,191,36},2,cv::LINE_AA);
        const auto ego=pixel(trail_.back());
        const cv::Point forward(cvRound(-10*std::sin(packet.ego_yaw)),cvRound(-10*std::cos(packet.ego_yaw)));
        cv::circle(area,ego,5,{251,172,12},-1,cv::LINE_AA);
        cv::circle(area,ego,5,{255,255,255},1,cv::LINE_AA);
        cv::arrowedLine(area,ego,ego+forward,{255,255,255},2,cv::LINE_AA,0,.5);
        cv::putText(panel,cv::format("LOCAL MAP   %.0f m",span*grid.resolution),{9,17},
                    cv::FONT_HERSHEY_SIMPLEX,.42,{241,238,232},1,cv::LINE_AA);
        cv::rectangle(panel,{0,0,size,size+24},{127,113,96});
        return panel;
    }
public:
    bool measured_only = false;
    std::shared_ptr<Scene> pair(uint64_t id, std::shared_ptr<Scene> scene,
                               std::shared_ptr<const core::TemporalOccupancyPacket> map, int size) {
        auto& pair = pending_[id];
        if (scene) pair.scene = std::move(scene);
        if (map) pair.map = std::move(map);
        if (pending_.size()>8) throw std::runtime_error("Missing local map or Gaussian frame");
        if (!pair.scene || !pair.map) return {};
        auto ready = std::move(pair);
        pending_.erase(id);
        if (!ready.map->snapshot || ready.scene->pose.timestamp_ns!=ready.map->timestamp_ns ||
            ready.scene->pose.pose_source!=ready.map->pose_source)
            throw std::runtime_error("Local map and Gaussian pose mismatch");
        if (ready.scene->reset_map) trail_.clear();
        ready.scene->texture_tiles = ready.map->snapshot->texture_tiles;
        const auto& anchors = ready.map->snapshot->surface_splats;
        const auto& reference = ready.map->snapshot->reference_splats;
        if (!reference.empty()) {
            auto points=std::make_shared<Points>(reference.begin(),reference.end());
            if (!measured_only) {
                const auto& recent=*ready.scene->points;
                points->insert(points->end(),recent.begin(),recent.end());
            }
            ready.scene->reference=std::move(points);
        }
        const auto& dense=ready.scene->dense;
        if (measured_only || !anchors.empty() || dense) {
            auto combined=std::make_shared<Points>();
            const auto& recent=*ready.scene->points;
            combined->reserve(anchors.size()+(measured_only?0:recent.size())+(dense?dense->size():0));
            combined->insert(combined->end(),anchors.begin(),anchors.end());
            if (dense) combined->insert(combined->end(),dense->begin(),dense->end());
            if (measured_only) {
                ready.scene->surfaces.reset();
                ready.scene->texture_tiles.clear();
            } else combined->insert(combined->end(),recent.begin(),recent.end());
            ready.scene->points=std::move(combined);
            ready.scene->dense.reset();
        }
        ready.scene->inset = paint(*ready.map,size);
        return ready.scene;
    }
};

} // namespace lidar_core::nodes::view
