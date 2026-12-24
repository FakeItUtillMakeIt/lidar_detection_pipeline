#include "gaussian_map.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lidar_core::nodes::view {

std::vector<core::PointXYZI> occupancyAnchors(const core::OccupancyPacket& grid, float height) {
    if (!grid.gridValid() || grid.classes.size() != grid.cellCount())
        throw std::invalid_argument("invalid occupancy geometry");
    std::vector<core::PointXYZI> points;
    const float step = grid.voxel_size;
    auto groundClass = [](uint8_t cls) {
        return cls==9 || cls==10 || cls==11 || cls==12 || cls==17;
    };
    // Sample the line of sight from the rig through the voxel grid. Hidden
    // surfaces give incorrect depth correspondences at the same image pixel.
    const float ox = -grid.origin_x / step, oy = -grid.origin_y / step, oz = -grid.origin_z / step;
    if (!(ox>=0 && ox<grid.width && oy>=0 && oy<grid.height && oz>=0 && oz<grid.depth))
        throw std::invalid_argument("occupancy grid must contain the camera rig");
    auto visible = [&](int i, int j, int k) {
        const float dx = i+.5f-ox, dy = j+.5f-oy, dz = k+.5f-oz;
        const float n = std::max({std::abs(dx), std::abs(dy), std::abs(dz)});
        for (float t = n-1; t > 0; t -= 1.f) {
            const float ratio = t/n;
            const int a = int(ox+dx*ratio), b = int(oy+dy*ratio), c = int(oz+dz*ratio);
            if (a<0 || a>=grid.width || b<0 || b>=grid.height || c<0 || c>=grid.depth) break;
            const auto cls = grid.classes[grid.cellIndex(a,b,c)];
            if (cls && !groundClass(cls)) return false;
        }
        return true;
    };
    for (int i = 0; i < grid.width; ++i) {
        const float x = grid.origin_x + (i + .5f)*step;
        const int nx = i + (x > 0 ? -1 : 1);
        for (int j = 0; j < grid.height; ++j) {
            const float y = grid.origin_y + (j + .5f)*step;
            const int ny = j + (y > 0 ? -1 : 1);
            for (int k = 0; k < grid.depth; ++k) {
                const auto cls = grid.classes[grid.cellIndex(i,j,k)];
                if (!cls) continue;
                const float z = grid.origin_z + (k + .5f)*step;
                const int nz = k + (z > 0 ? -1 : 1);
                if (groundClass(cls)) {
                    // Ground occupies several vertical bins. Refine nearby road
                    // heights using the calibrated rig height on level pavement.
                    if (k+1 >= grid.depth || grid.classes[grid.cellIndex(i,j,k+1)] ||
                        !visible(i,j,k)) continue;
                    if (cls == 9 && std::abs(z+height) < 1.5f*step && x*x+y*y < 15*15) {
                        // Near road cells subtend many pixels. Sample their footprint
                        // to constrain scale even in mostly occluded side views.
                        for (int u=-1; u<=1; ++u) for (int v=-1; v<=1; ++v)
                            points.push_back({x+u*step/3, y+v*step/3, -height, 0});
                    } else {
                        points.push_back({x,y,z,0});
                    }
                    continue;
                }
                if (((nx >= 0 && nx < grid.width && !grid.classes[grid.cellIndex(nx,j,k)]) ||
                    (ny >= 0 && ny < grid.height && !grid.classes[grid.cellIndex(i,ny,k)]) ||
                    (nz >= 0 && nz < grid.depth && !grid.classes[grid.cellIndex(i,j,nz)])) && visible(i,j,k))
                    points.push_back({x,y,z,0});
            }
        }
    }
    return points;
}

Points colorCloud(const std::vector<core::PointXYZI>& cloud,
                  const std::vector<core::CameraColorObservation>& cameras, float radius) {
    Points output;
    std::vector<float> best(cloud.size(),std::numeric_limits<float>::infinity());
    Points candidates(cloud.size());
    // Only clear pixels hit in this view. A six-camera scan touches a small
    // fraction of the full-resolution buffer.
    thread_local std::vector<float> front;
    struct Hit { size_t index,pixel; float depth,score; };
    std::vector<Hit> hits;
    hits.reserve(cloud.size()/3);
    for (const auto& camera : cameras) {
        const int w=camera.width, h=camera.height;
        if (!camera.rgb || w<=0 || h<=0) continue;
        if (front.size()<size_t(w)*h)
            front.resize(size_t(w)*h,std::numeric_limits<float>::infinity());
        hits.clear();
        for (size_t i=0;i<cloud.size();++i) {
            const auto& p=cloud[i];
            float u,v,z;
            if (!core::projectLidarPoint(camera.projection,p.x,p.y,p.z,u,v,z) ||
                z<camera.min_depth || !(u>=0 && u<w && v>=0 && v<h)) continue;
            const size_t pixel=size_t(v)*w+size_t(u);
            front[pixel]=std::min(front[pixel],z);
            const float dx=u/w-.5f, dy=v/h-.5f;
            hits.push_back({i,pixel,z,dx*dx+dy*dy});
        }
        for (auto hit:hits) {
            if (hit.depth>front[hit.pixel]+.05f || hit.score>=best[hit.index]) continue;
            const auto& p=cloud[hit.index];
            auto rgb=camera.rgb+3*hit.pixel;
            best[hit.index]=hit.score;
            candidates[hit.index]={p.x,p.y,p.z,radius,rgb[0],rgb[1],rgb[2]};
        }
        for (const auto& hit:hits) front[hit.pixel]=std::numeric_limits<float>::infinity();
    }
    output.reserve(cloud.size());
    for (size_t i=0;i<cloud.size();++i)
        if (std::isfinite(best[i])) output.push_back(candidates[i]);
    return output;
}

namespace {
struct Box {
    const core::Detection& d;
    float c,s;
    explicit Box(const core::Detection& det):d(det),c(std::cos(d.rt)),s(std::sin(d.rt)) {}
    bool localize(Splat& p) const {
        const float dx=p.x-d.x, dy=p.y-d.y, z=p.z-d.z;
        const float x=c*dx+s*dy, y=-s*dx+c*dy;
        // PointPillars stores dx,dy in w,l (same convention as the BEV output).
        if (!(std::abs(x)<=d.w*.5f && std::abs(y)<=d.l*.5f && std::abs(z)<=d.h*.5f))
            return false;
        p.x=x; p.y=y; p.z=z;
        return true;
    }
    Splat restore(Splat p) const {
        const float x=p.x,y=p.y;
        p.x=d.x+c*x-s*y; p.y=d.y+s*x+c*y; p.z+=d.z;
        return p;
    }
};

Splat transform(Splat p,const core::Transform4f& t) {
    core::transformPoint(t,p.x,p.y,p.z,p.x,p.y,p.z);
    return p;
}

// Pack three signed 21-bit voxel coordinates without aliasing out-of-range points.
bool keyOf(const Splat& p,float voxel,uint64_t& key) {
    key=0;
    for (float x:{p.x,p.y,p.z}) {
        const double cell=std::floor(x/voxel)+1048576.;
        if (!(cell>=0 && cell<2097152.)) return false;
        key=(key<<21)|static_cast<uint64_t>(cell);
    }
    return true;
}
} // namespace

GaussianMap::GaussianMap(MapOptions o):options_(o) {
    if (!(o.voxel>=.005f && o.voxel<=2 && o.radius>0 && o.radius<=2 &&
          o.range>0 && o.range<=1000 && o.history>=1 && o.object_history>=1 &&
          o.max_points>=1 && o.max_points<=5000000))
        throw std::invalid_argument("invalid gaussian_map limits");
}

void GaussianMap::clear() {
    world_.clear();
    objects_.clear();
}

Points GaussianMap::update(const Points& local,const core::EgoPosePacket& pose,
                           const std::vector<core::Detection>& boxes) {
    if (pose.reset_map) clear();
    if (!pose.valid || !core::isFiniteTransform(pose.transform)) return {};
    const auto frame=pose.frame_id;
    const auto& t=pose.transform;
    const float range2=options_.range*options_.range;
    auto outside=[&](const Splat& p) {
        const float x=p.x-t[3],y=p.y-t[7],z=p.z-t[11];
        return !(x*x+y*y+z*z<=range2);
    };
    // Iterating a half-million node-based hash entries twice per frame is
    // expensive. Rebuild a compact index while expiring the static cells.
    const size_t cap=options_.max_points;
    size_t buckets=1024;
    while (buckets<std::min(cap,world_.size()+local.size())) buckets*=2;
    heads_.assign(buckets,-1);
    auto bucket=[&](uint64_t k) -> int& {
        k=(k^(k>>30))*0xbf58476d1ce4e5b9ULL;
        k=(k^(k>>27))*0x94d049bb133111ebULL;
        return heads_[(k^(k>>31)) & (buckets-1)];
    };
    int kept=0;
    for (const auto& cell:world_) {
        if (frame-cell.frame>=uint64_t(options_.history) || outside(cell.point)) continue;
        int& head=bucket(cell.key);
        world_[kept]=cell;
        world_[kept].next=head;
        head=kept++;
    }
    world_.resize(kept);
    size_t used=world_.size();
    for (auto it=objects_.begin();it!=objects_.end();) {
        auto& grid=it->second.cells;
        for (auto pos=grid.begin();pos!=grid.end();) {
            if (frame-pos->second.frame>=uint64_t(options_.object_history))
                pos=grid.erase(pos);
            else ++pos;
        }
        used+=grid.size();
        if (grid.empty()) it=objects_.erase(it);
        else ++it;
    }
    std::vector<Box> active;
    for (const auto& d:boxes)
        if (d.w>0 && d.l>0 && d.h>0 && std::isfinite(d.rt+d.x+d.y+d.z+d.w+d.l+d.h))
            active.emplace_back(d);
    if (options_.refine_tracks) {
        for (auto& box:active) {
            const auto& d=box.d;
            if (d.track_id<0) continue;
            auto& o=objects_[d.track_id];
            float yaw=d.rt+core::yawFromTransform(t);
            auto changed=[](float a,float b){return std::max(a,b)>1.5f*std::min(a,b);};
            if (o.category!=d.class_id || frame!=o.last+1 || changed(o.w,d.w) ||
                changed(o.l,d.l) || changed(o.h,d.h)) {
                used-=o.cells.size();
                o.cells.clear();
            } else if (std::cos(yaw-o.yaw)<0) {
                // Rectangular heading estimates are ambiguous modulo pi.
                box.c=-box.c;
                box.s=-box.s;
                yaw+=float(M_PI);
            }
            o.yaw=yaw; o.last=frame; o.category=d.class_id;
            o.w=d.w; o.l=d.l; o.h=d.h;
        }
    }
    Points result;
    result.reserve(std::min(cap,used+local.size()));
    auto storeWorld=[&](const Splat& p) {
        uint64_t key;
        if (!keyOf(p,options_.voxel,key)) return;
        int& head=bucket(key);
        for (int i=head;i>=0;i=world_[i].next) {
            auto& cell=world_[i];
            if (cell.key!=key) continue;
            cell.point=p;
            cell.frame=frame;
            return;
        }
        if (used>=cap) return;
        world_.push_back({key,frame,p,head});
        head=int(world_.size())-1;
        ++used;
    };
    auto store=[&](Grid& grid,Splat p) {
        uint64_t key;
        if (!keyOf(p,options_.voxel,key)) return;
        if (used>=cap && !grid.count(key)) return;
        auto [it,added]=grid.try_emplace(key,Cell{p,frame});
        if (added) { ++used; return; }
        auto& cell=it->second;
        if (options_.refine_tracks && cell.frame<frame) {
            // One bounded update in object coordinates. Keep a sharp colour
            // boundary when a newly exposed face replaces an old observation.
            const auto& old=cell.point;
            const int diff=std::max({std::abs(p.r-old.r),std::abs(p.g-old.g),std::abs(p.b-old.b)});
            if (diff<60) {
                p.x+=.35f*(old.x-p.x);
                p.y+=.35f*(old.y-p.y);
                p.z+=.35f*(old.z-p.z);
                p.r=(2*p.r+old.r+1)/3;
                p.g=(2*p.g+old.g+1)/3;
                p.b=(2*p.b+old.b+1)/3;
            }
        }
        cell={p,frame};
    };
    for (auto p:local) {
        const auto world=transform(p,t);
        if (outside(world)) continue;
        bool object=false;
        for (const auto& b:active) {
            if (!b.localize(p)) continue;
            if (b.d.track_id>=0) store(objects_[b.d.track_id].cells,p);
            else if (result.size()<cap) result.push_back(world);
            object=true;
            break;
        }
        if (!object) storeWorld(world);
    }
    // Missing tracks are hidden immediately. Refined tracks require continuous observations.
    for (const auto& box:active) {
        auto it=objects_.find(box.d.track_id);
        if (it==objects_.end()) continue;
        for (const auto& entry:it->second.cells) {
            if (result.size()==cap) return result;
            auto localPoint=entry.second.point;
            if (options_.refine_tracks && entry.second.frame<frame) {
                if (std::abs(localPoint.x)>box.d.w*.5f || std::abs(localPoint.y)>box.d.l*.5f ||
                    std::abs(localPoint.z)>box.d.h*.5f) continue;
                const float freshness=1-float(frame-entry.second.frame)/options_.object_history;
                localPoint.radius*=.5f+.5f*freshness;
                localPoint.opacity=static_cast<unsigned char>(255*freshness);
            }
            auto p=transform(box.restore(localPoint),t);
            if (!outside(p)) result.push_back(p);
        }
    }
    for (const auto& entry:world_) {
        if (result.size()==cap) break;
        result.push_back(entry.point);
    }
    return result;
}
} // namespace lidar_core::nodes::view
