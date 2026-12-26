#pragma once

#include "nodes/visualization/gaussian/splat.h"
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace lidar_core::nodes::view {

// Screen-space footprint of a 3D Gaussian. Values are in pixel
// coordinates except depth and tolerance, which are in metres.
struct Projected {
    float u, v, depth, tolerance;
    float xx, xy, yy;  // symmetric inverse covariance
    int x0, x1, y0, y1;
    unsigned char b, g, r;
    float opacity, cutoff;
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
    if (!point.opacity) return false;
    const float x=point.x-view.eye[0],y=point.y-view.eye[1],z=point.z-view.eye[2];
    const auto* a=view.axes;
    const float depth=x*a[6]+y*a[7]+z*a[8];
    if (!(depth>(textured ? 1.5f : .1f) && depth<=view.far_plane && point.radius>0)) return false;
    const float u=(view.width-1)*.5f+(x*a[0]+y*a[1]+z*a[2])*view.focal/depth;
    const float v=(view.height-1)*.5f-(x*a[3]+y*a[4]+z*a[5])*view.focal/depth;
    const float max_sigma=textured ? fmaxf(.75f,view.height/540.f) : 10.f;
    // Expand isotropic returns only with repeated geometric and colour support.
    const float confidence=point.opacity/255.f;
    const float support=textured && point.normal_scale==1
        ? 1.f+fmaxf(0.f,confidence-.5f)*2.2f : 1.f;
    const float sigma=fminf(max_sigma*support,fmaxf(.55f,point.radius*view.focal/depth));
    float xx=1.f/(sigma*sigma), xy=0, yy=xx;
    float r=2.5f*sigma;
    if (point.nx || point.ny || point.nz) {
        // Rotate the fitted normal into the camera frame. Project a thin
        // Gaussian with covariance I - (1-thickness²)*n*n' through the pinhole Jacobian.
        const float nx=point.nx, ny=point.ny, nz=point.nz;
        const float thickness=point.normal_scale>0 ? point.normal_scale : .2f;
        const float k=(1-thickness*thickness)/(nx*nx+ny*ny+nz*nz);
        const float right=nx*a[0]+ny*a[1]+nz*a[2];
        const float up=nx*a[3]+ny*a[4]+nz*a[5];
        const float forward=nx*a[6]+ny*a[7]+nz*a[8];
        const float sx=(u-(view.width-1)*.5f)/view.focal;
        const float sy=(v-(view.height-1)*.5f)/view.focal;
        const float du=right-sx*forward, dv=-up-sy*forward;
        const float cap=point.normal_scale>0 ? 1.6f+2.1f*confidence : 2.8f;
        const float limit=textured ? cap*view.height/540.f : max_sigma;
        const float scale=fminf(point.radius*view.focal/depth,
                                limit/sqrtf(1+sx*sx+sy*sy));
        const float variance=scale*scale;
        // A half-pixel reconstruction filter keeps grazing views invertible.
        const float a00=.25f+variance*(1+sx*sx-k*du*du);
        const float a01=variance*(sx*sy-k*du*dv);
        const float a11=.25f+variance*(1+sy*sy-k*dv*dv);
        const float inv=1.f/(a00*a11-a01*a01);
        xx=a11*inv;
        xy=-a01*inv;
        yy=a00*inv;
        r=2.5f*sqrtf(fmaxf(a00,a11));
    }
    if (!(u>=-r && u<view.width+r && v>=-r && v<view.height+r)) return false;
    // Use the same minimum contribution as a full-opacity Gaussian at
    // 2.5 sigma. Faint tails should not win the depth pass.
    const float cutoff=point.normal_scale>0 ? 6.25f+2.f*logf(confidence) : 6.25f;
    if (cutoff<=0) return false;
    result={u,v,depth,1.5f*point.radius,xx,xy,yy,
            int(fmaxf(0,ceilf(u-r))),int(fminf(view.width-1,u+r)),
            int(fmaxf(0,ceilf(v-r))),int(fminf(view.height-1,v+r)),
            point.b,point.g,point.r,confidence,cutoff};
    if (point.dense_support>=3) {
        const float inv=1.f/sqrtf(x*x+y*y+z*z);
        const float dx=-x*inv-point.mean_direction[0]/127.f;
        const float dy=-y*inv-point.mean_direction[1]/127.f;
        const float dz=-z*inv-point.mean_direction[2]/127.f;
        unsigned char* channels[]={&result.r,&result.g,&result.b};
        for (int c=0;c<3;++c) {
            const auto* sh=point.sh+c*3;
            float change=fmaxf(-12.f,fminf(12.f,sh[0]*dx+sh[1]*dy+sh[2]*dz));
            *channels[c]=static_cast<unsigned char>(fminf(255.f,fmaxf(0.f,*channels[c]+change+.5f)));
        }
    }
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float gaussianDistance(const Projected& p,float dx,float dy) {
    return dx*(p.xx*dx+2*p.xy*dy)+p.yy*dy*dy;
}

// A fixed diagonal can connect opposite sides of a silhouette, losing
// both triangles even though three corners lie on the same surface.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool flipDiagonal(float leftTop,float rightTop,float leftBottom,float rightBottom) {
    if (!(rightTop>0 && leftBottom>0)) return false;
    if (!(leftTop>0 && rightBottom>0)) return true;
    const float original=fabsf(leftTop-rightBottom);
    return original>.025f*fminf(leftTop,rightBottom) &&
           fabsf(rightTop-leftBottom)<.75f*original;
}

// Check every edge, including the two legs of a nearly folded triangle.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool stretched(float a,float b,float c,float span) {
    return fmaxf(a,fmaxf(b,c))-fminf(a,fminf(b,c))>span;
}

// Reject elongated foreground/background bridges while allowing smooth sloped roads.
// Spans are in output pixels, depths in the source camera coordinate system.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool badBridge(float lo,float hi,float span,float focal,
                      int a=0,int b=0,int c=0) {
    // SurfaceVertex::Class is packed in byte 19 on both CPU and CUDA.
    if ((a==3 || b==3 || c==3) && (hi-lo>.06f+.012f*lo ||
        span>fmaxf(4.f,.007f*focal))) return true;
    if ((a==4 || b==4 || c==4) && (a==1 || b==1 || c==1)) return true;
    if (a==1 && b==1 && c==1 && hi<lo*1.05f) return false;
    const float jump=hi-lo;
    const float extent=fmaxf(5.f,focal*.009f);
    // A large depth change alone is normal on a distant road at grazing incidence.
    return (span>extent && jump>.035f+.009f*lo) ||
           (span>.68f*extent && jump>.09f+.045f*lo);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float lensWeight(int x,int width) {
    const float u=(2.f*x+1.f)/width-1.f;
    return .05f+.95f*(1.f-u*u)*(1.f-u*u);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float surfaceWeight(float z,float nearest,float quality) {
    const float delta=fabsf(z-nearest)/(.075f+.012f*nearest);
    return quality*fmaxf(0.f,1.f-delta*delta);
}

struct TextureInput {
    const void* const* grids;
    int cameras,width,height;
    const unsigned char* road;
    int road_width,road_height;
    bool reality=false;
};

bool cudaAvailable();
bool prepareCuda();
bool rasterCuda(const Splat* points,std::size_t count,const MeshView& view,
                const TextureInput* texture,std::uint64_t upload_id,
                unsigned char* bgr,float* depth_out,unsigned char* from_map);

} // namespace lidar_core::nodes::view
