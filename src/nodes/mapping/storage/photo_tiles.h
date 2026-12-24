#pragma once
#include "photo_raster.h"
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace lidar_core::nodes::storage::photo {
using Key = std::array<int,3>;
struct Hash {
    size_t operator()(const Key& k) const {
        return unsigned(k[0])*73856093u ^ unsigned(k[1])*19349663u ^ unsigned(k[2])*83492791u;
    }
};
inline Key key(const Splat& s) {
    return {int(std::floor(double(s.x)*10)), int(std::floor(double(s.y)*10)),
            int(std::floor(double(s.z)*10))};
}
inline Key block(const Key& cell) {
    auto div = [](int v,int n) { return v/n-(v%n < 0); };
    return {div(cell[0],128),div(cell[1],128),div(cell[2],64)};
}

inline void applyColor(Splat& s, const RGB& d) {
    auto add = [](float c) { return uint8_t(std::clamp(c+.5f,0.f,255.f)); };
    s.r = add(s.r+d[0]);
    s.g = add(s.g+d[1]);
    s.b = add(s.b+d[2]);
}

using Vec = std::array<float,3>;
inline float dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline Vec mul(Vec a,float k) { return {a[0]*k,a[1]*k,a[2]*k}; }
inline Vec add(Vec a,Vec b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
inline float length(Vec a) { return std::sqrt(dot(a,a)); }
inline Vec unit(Vec a) { return mul(a,1/std::max(1.e-8f,length(a))); }
inline Vec normal(const Splat& s) { return unit({float(s.nx),float(s.ny),float(s.nz)}); }
inline Vec tangent(Vec a, Vec n) { return add(a,mul(n,-dot(a,n))); }
inline void move(Splat& s,Vec d) { s.x+=d[0]; s.y+=d[1]; s.z+=d[2]; }

struct Change {
    RGB rgb{};
    Vec shift{}, tilt{};
    float scale = 0, opacity = 0;
    bool split = false;
};
using Corrections = std::unordered_map<Key,Change,Hash>;

// Steps are relative to the measured anchor. Never integrate a position
// offset into the next LiDAR sample, even across a voxel boundary.
inline Change refine(const Splat& base, const Gradient& g, RGB prior) {
    Change d;
    for (int c=0; c<3; ++c)
        d.rgb[c]=std::round(std::clamp(.85f*prior[c]+.3f*g.sum[c]/g.weight,-16.f,16.f));
    float gain=1.f/(500.f*std::max(1.f,g.weight));
    d.opacity=std::round(12*std::tanh(g.opacity*gain));
    Vec n=normal(base);
    if (base.normal_scale>=1 || length(n)<.9f) return d;
    d.scale=.10f*std::tanh(g.scale*gain);
    auto bound=[&](Vec v,float limit,float k) {
        v=tangent(v,n);
        return mul(unit(v),limit*std::tanh(length(v)*k));
    };
    d.shift=bound(g.position,.015f,gain*base.radius);
    d.tilt=bound(g.normal,.06f,gain);
    d.split=base.radius>=.075f && g.weight>=.65f && g.error>14*g.weight && length(d.shift)>.004f;
    return d;
}

struct Anchors {
    Cloud raw;
    std::vector<unsigned> parents;  // appended child -> original point
};

struct Applied { size_t colored=0, opacity=0, shape=0, splits=0, pruned=0; };
class Tiles {
    struct Tile { Corrections cells; uint64_t stamp=0; };
    std::unordered_map<Key,Tile,Hash> tiles_;
    std::unordered_set<Key,Hash> children_;
public:
    size_t size() const { return tiles_.size(); }
    void merge(const Corrections& updates,uint64_t scan) {
        for (const auto& [id,d] : updates) {
            auto& t=tiles_[block(id)];
            if (t.stamp!=scan) {
                t.cells.clear();
                t.stamp=scan;
            }
            t.cells.emplace(id,d);
        }
        // Short-lived cache for revisited blocks. Drop oldest first.
        for (auto it=tiles_.begin(); it!=tiles_.end();)
            if (scan-it->second.stamp>30) it=tiles_.erase(it);
            else ++it;
        while (tiles_.size()>512)
            tiles_.erase(std::min_element(tiles_.begin(),tiles_.end(),[](auto& a,auto& b) {
                return a.second.stamp<b.second.stamp;
            }));
    }

    Applied apply(Cloud& cloud, Anchors& anchors, size_t budget,uint64_t scan) {
        anchors.raw=cloud;
        anchors.parents.clear();
        Applied stats;
        std::unordered_set<Key,Hash> active;
        const size_t cap=std::min(budget,cloud.size()+budget/20);
        cloud.reserve(cap);
        Key last{};
        Tile* tile=nullptr;
        for (size_t i=0; i<anchors.raw.size(); ++i) {
            const auto& base=anchors.raw[i];
            auto cell=key(base), id=block(cell);
            if (!i || id!=last) {
                last=id;
                auto it=tiles_.find(id);
                tile=it==tiles_.end() ? nullptr : &it->second;
            }
            if (!tile || scan-tile->stamp>30) continue;
            auto it=tile->cells.find(cell);
            if (it==tile->cells.end()) continue;
            const auto& d=it->second;
            auto& s=cloud[i];
            applyColor(s,d.rgb);
            stats.colored+=s.r!=base.r || s.g!=base.g || s.b!=base.b;
            s.opacity=uint8_t(std::clamp(base.opacity+d.opacity,1.f,255.f));
            stats.opacity+=s.opacity!=base.opacity;
            Vec n=normal(base);
            if (base.normal_scale>=1 || length(n)<.9f) continue;
            s.radius*=1+d.scale;
            Vec shift=tangent(d.shift,n);
            move(s,shift);
            Vec axis=mul(unit(add(n,tangent(d.tilt,n))),127.f);
            s.nx=std::lround(axis[0]); s.ny=std::lround(axis[1]); s.nz=std::lround(axis[2]);
            stats.shape+=length(shift)>.0001f || std::abs(d.scale)>.001f || length(d.tilt)>.005f;
            if (!d.split || scan-tile->stamp>3 || cloud.size()>=cap || length(shift)<.004f) continue;
            // Symmetric tangent split keeps the centre of mass on the plane.
            Vec offset=mul(unit(shift),std::min(.045f,.45f*s.radius));
            s.radius*=.83f;
            s.opacity=uint8_t(std::round(255*(1-std::sqrt(1-s.opacity/255.f))));
            Splat child=s;
            move(s,mul(offset,-1));
            move(child,offset);
            anchors.parents.push_back(i);
            cloud.push_back(child);
            active.insert(cell);
            ++stats.splits;
        }
        for (const auto& old : children_) stats.pruned+=!active.count(old);
        children_=std::move(active);
        return stats;
    }
};
}  // namespace lidar_core::nodes::storage::photo
