#include "gaussian_map.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lidar_core::nodes::view {

Points colorCloud(const std::vector<core::PointXYZI>& cloud,
                  const std::vector<core::CameraColorObservation>& cameras, float radius) {
    Points output;
    std::vector<float> best(cloud.size(),std::numeric_limits<float>::infinity());
    Points candidates(cloud.size());
    for (const auto& camera : cameras) {
        const int w=camera.width, h=camera.height;
        if (!camera.rgb || w<=0 || h<=0) continue;
        std::vector<float> front(size_t(w)*h,std::numeric_limits<float>::infinity());
        struct Hit { size_t index,pixel; float depth,score; };
        std::vector<Hit> hits;
        hits.reserve(cloud.size()/3);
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
        auto& grid=it->second;
        for (auto pos=grid.begin();pos!=grid.end();) {
            if (frame-pos->second.frame>=uint64_t(options_.object_history))
                pos=grid.erase(pos);
            else ++pos;
        }
        used+=grid.size();
        if (it->second.empty()) it=objects_.erase(it);
        else ++it;
    }
    std::vector<Box> active;
    for (const auto& d:boxes)
        if (d.w>0 && d.l>0 && d.h>0 && std::isfinite(d.rt+d.x+d.y+d.z+d.w+d.l+d.h))
            active.emplace_back(d);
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
    auto store=[&](Grid& grid,const Splat& p) {
        uint64_t key;
        if (!keyOf(p,options_.voxel,key)) return;
        if (used>=cap && !grid.count(key)) return;
        if (grid.insert_or_assign(key,Cell{p,frame}).second) ++used;
    };
    for (auto p:local) {
        const auto world=transform(p,t);
        if (outside(world)) continue;
        bool object=false;
        for (const auto& b:active) {
            if (!b.localize(p)) continue;
            if (b.d.track_id>=0) store(objects_[b.d.track_id],p);
            else if (result.size()<cap) result.push_back(world);
            object=true;
            break;
        }
        if (!object) storeWorld(world);
    }
    // Missing tracks are hidden immediately. Their local history can be reused
    // if the same ID returns before the object timeout.
    for (const auto& box:active) {
        auto it=objects_.find(box.d.track_id);
        if (it==objects_.end()) continue;
        for (const auto& entry:it->second) {
            if (result.size()==cap) return result;
            auto p=transform(box.restore(entry.second.point),t);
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
