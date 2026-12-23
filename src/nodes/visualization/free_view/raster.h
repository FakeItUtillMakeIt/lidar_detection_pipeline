#pragma once

#include "nodes/visualization/gaussian/splat.h"
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace lidar_core::nodes::view {

// Screen-space footprint of an isotropic 3D Gaussian. Values are in pixel
// coordinates except depth and tolerance, which are in metres.
struct Projected {
    float u, v, depth, tolerance, inv_variance;
    int x0, x1, y0, y1;
    unsigned char b, g, r;
};

struct GridVertex {
    float x,y,z,camera_z;
    unsigned char b,g,r,pad;
};
struct MeshView {
    int width,height;
    float focal,far_plane,eye[3],axes[9],road[9];
};

// Share clipping and footprint rules between the reference and device paths.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool projectSplat(const Splat& point,const MeshView& view,bool textured,Projected& result) {
    const float x=point.x-view.eye[0],y=point.y-view.eye[1],z=point.z-view.eye[2];
    const auto* a=view.axes;
    const float depth=x*a[6]+y*a[7]+z*a[8];
    if (!(depth>(textured ? 1.5f : .1f) && depth<=view.far_plane && point.radius>0)) return false;
    const float u=(view.width-1)*.5f+(x*a[0]+y*a[1]+z*a[2])*view.focal/depth;
    const float v=(view.height-1)*.5f-(x*a[3]+y*a[4]+z*a[5])*view.focal/depth;
    const float max_sigma=textured ? fmaxf(.75f,view.height/540.f) : 10.f;
    const float sigma=fminf(max_sigma,fmaxf(.55f,point.radius*view.focal/depth));
    const float r=2.5f*sigma;
    if (!(u>=-r && u<view.width+r && v>=-r && v<view.height+r)) return false;
    result={u,v,depth,1.5f*point.radius,1.f/(sigma*sigma),
            int(fmaxf(0,ceilf(u-r))),int(fminf(view.width-1,u+r)),
            int(fmaxf(0,ceilf(v-r))),int(fminf(view.height-1,v+r)),
            point.b,point.g,point.r};
    return true;
}

struct TextureInput {
    const void* const* grids;
    int cameras,width,height;
    const unsigned char* road;
    int road_width,road_height;
};

bool cudaAvailable();
bool prepareCuda();
bool rasterCuda(const Splat* points,std::size_t count,const MeshView& view,
                const TextureInput* texture,std::uint64_t upload_id,
                unsigned char* bgr,float* depth_out,unsigned char* from_map);

} // namespace lidar_core::nodes::view
