#include "raster.h"
#include <cuda_runtime.h>
#include <limits>

namespace lidar_core::nodes::view {
namespace {

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t capacity=0;
    Buffer() = default;
    bool resize(size_t count) {
        if (count<=capacity) return true;
        if (ptr) cudaFree(ptr);
        ptr=nullptr;
        capacity=0;
        const size_t wanted=count+count/8;
        if (cudaMalloc(&ptr,wanted*sizeof(T))!=cudaSuccess) return false;
        capacity=wanted;
        return true;
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

__global__ void initialize(float* depth, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) depth[i] = 1.e30f;
}

// Positive IEEE float depths are ordered like their unsigned bit patterns.
// The second pass blends only contributors close to the front surface.
template<bool blend>
__global__ void splat(const Splat* points,int count,MeshView view,bool textured,float* depth,float4* sum) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    Projected p;
    if (!projectSplat(points[i],view,textured,p)) return;
    for (int y=p.y0; y<=p.y1; ++y) {
        for (int x=p.x0; x<=p.x1; ++x) {
            const float dx=x-p.u, dy=y-p.v;
            const float d=(dx*dx+dy*dy)*p.inv_variance;
            if (d > 6.25f) continue;
            const int k=y*view.width+x;
            if constexpr (!blend) {
                atomicMin(reinterpret_cast<unsigned*>(depth+k), __float_as_uint(p.depth));
            } else if (p.depth <= depth[k]+p.tolerance) {
                const float a=expf(-.5f*d);
                atomicAdd(&sum[k].x, a*p.b);
                atomicAdd(&sum[k].y, a*p.g);
                atomicAdd(&sum[k].z, a*p.r);
                atomicAdd(&sum[k].w, a);
            }
        }
    }
}

__global__ void resolve(const float4* sum, int n, uchar3* image) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 s=sum[i];
    image[i] = s.w>0 ? make_uchar3(fminf(255,s.x/s.w+.5f),fminf(255,s.y/s.w+.5f),
                                    fminf(255,s.z/s.w+.5f)) : make_uchar3(16,12,12);
}

// Positive depth in the high word makes atomicMin select one complete
// fragment. Keep the colour in the same atomic operation to avoid races.
using Fragment = unsigned long long;
struct Screen { float x,y,z,source_z; uchar4 color; };

__global__ void projectGrid(const GridVertex* vertices, const uchar4* road, int offset,
                            int w, int h, MeshView view, Screen* screen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w*h) return;
    const int x=i%w,y=i/w;
    float position[3],source_z;
    uchar4 color;
    if (road) {
        for (int j=0;j<3;++j)
            position[j]=view.road[3*j]*x+view.road[3*j+1]*y+view.road[3*j+2];
        color=road[i];
        source_z=color.w;
    } else {
        const auto& v=vertices[i+offset];
        position[0]=v.x; position[1]=v.y; position[2]=v.z;
        color=make_uchar4(v.b,v.g,v.r,0);
        source_z=v.camera_z;
    }
    float uvz[3]={};
    for (int j=0;j<3;++j) {
        const float value=position[j]-view.eye[j];
        for (int k=0;k<3;++k) uvz[k]+=value*view.axes[k*3+j];
    }
    const float z=uvz[2];
    auto& p=screen[i+offset];
    if (!(source_z>0 && z>.1f && z<=view.far_plane)) { p={}; return; }
    const float lateral=(x+.5f)/w-.5f;
    p={(view.width-1)*.5f+uvz[0]*view.focal/z,(view.height-1)*.5f-uvz[1]*view.focal/z,
       z*(road ? .995f : 1.f+.006f*lateral*lateral),source_z,color};
}

__device__ unsigned channel(float x) {
    return __float2uint_rn(fminf(255.f,fmaxf(0.f,x)));
}

__global__ void triangles(const Screen* screen,int w,int h,int count,bool road,
                          MeshView view, Fragment* fragments) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=id/2;
    if (i>=count || i%w==0 || (i/w)%h==0) return;
    const auto a=screen[i-w-1], b=screen[(id&1)?i-1:i-w], c=screen[i];
    if (!a.z || !b.z || !c.z) return;
    if (!road) {
        const float nearest=fminf(a.source_z,fminf(b.source_z,c.source_z));
        if (fmaxf(a.source_z,fmaxf(b.source_z,c.source_z))>
            nearest*(nearest>20.f?1.2f:1.085f)) return;
        const float span=fmaxf(12.f,view.focal*.02f);
        if (w>64 && (fabsf(a.x-c.x)>span || fabsf(a.y-c.y)>span)) return;
    }
    const int left=__float2int_ru(fmaxf(0,fminf(a.x,fminf(b.x,c.x))));
    const int top=__float2int_ru(fmaxf(0,fminf(a.y,fminf(b.y,c.y))));
    const int right=__float2int_rd(fminf(view.width-1,fmaxf(a.x,fmaxf(b.x,c.x))));
    const int bottom=__float2int_rd(fminf(view.height-1,fmaxf(a.y,fmaxf(b.y,c.y))));
    if (left>right || top>bottom) return;
    const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
    const float det=bx*cy-by*cx;
    if (fabsf(det)<1.e-5f) return;
    for (int y=top;y<=bottom;++y) for (int x=left;x<=right;++x) {
        const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
        const float v=((y-a.y)*bx-(x-a.x)*by)/det;
        if (u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
        const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
        const float z=1/(wa+wb+wc);
        const unsigned rgb=channel((a.color.x*wa+b.color.x*wb+c.color.x*wc)*z) |
            (channel((a.color.y*wa+b.color.y*wb+c.color.y*wc)*z)<<8) |
            (channel((a.color.z*wa+b.color.z*wb+c.color.z*wc)*z)<<16);
        atomicMin(fragments+y*view.width+x,(Fragment(__float_as_uint(z))<<32)|rgb);
    }
}

__global__ void overlay(const Fragment* fragments,int n,float* front,uchar3* image) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Fragment f=fragments[i];
    const float z=__uint_as_float(unsigned(f>>32));
    if (z<front[i]) {
        front[i]=z;
        image[i]=make_uchar3(f,f>>8,f>>16);
    }
}

} // namespace

bool textureCuda(const MeshView& view, const void* const* grids, int cameras,
                 int w, int h, const unsigned char* road, int rw, int rh,
                 unsigned char* bgr,float* front) {
    const int n=view.width*view.height;
    const int area=w*h,count=area*cameras, road_count=rw*rh;
    if (count<=0 || n<=0) return false;
    // One workspace per render thread, reused between frames.
    static thread_local Buffer<GridVertex> vertices;
    static thread_local Buffer<uchar4> road_map;
    static thread_local Buffer<Screen> screen;
    static thread_local Buffer<Fragment> pixels;
    static thread_local Buffer<uchar3> image;
    static thread_local Buffer<float> limits;
    if (!vertices.resize(count) || !screen.resize(max(count,road_count)) ||
        !pixels.resize(n) || !image.resize(n) || !limits.resize(n) ||
        cudaMemset(pixels.ptr,0xff,n*sizeof(Fragment))!=cudaSuccess) return false;
    for (int k=0;k<cameras;++k) {
        if (cudaMemcpy(vertices.ptr+k*area,grids[k],area*sizeof(GridVertex),
                       cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        projectGrid<<<(area+255)/256,256>>>(vertices.ptr,nullptr,k*area,w,h,view,screen.ptr);
    }
    triangles<<<(2*count+127)/128,128>>>(screen.ptr,w,h,count,false,view,pixels.ptr);
    if (road_count) {
        if (!road_map.resize(road_count) || cudaMemcpy(road_map.ptr,road,road_count*sizeof(uchar4),
            cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        projectGrid<<<(road_count+255)/256,256>>>(nullptr,road_map.ptr,0,rw,rh,view,screen.ptr);
        triangles<<<(2*road_count+127)/128,128>>>(screen.ptr,rw,rh,road_count,true,view,pixels.ptr);
    }
    if (cudaGetLastError()!=cudaSuccess ||
        cudaMemcpy(limits.ptr,front,n*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaMemcpy(image.ptr,bgr,n*sizeof(uchar3),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    overlay<<<(n+255)/256,256>>>(pixels.ptr,n,limits.ptr,image.ptr);
    return cudaGetLastError()==cudaSuccess &&
        cudaMemcpy(front,limits.ptr,n*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess &&
        cudaMemcpy(bgr,image.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost)==cudaSuccess;
}

bool prepareCuda() {
    // Trigger lazy context creation and PTX compilation before replay starts.
    cudaFuncAttributes attrs;
    return cudaFuncGetAttributes(&attrs,triangles)==cudaSuccess &&
           cudaFuncGetAttributes(&attrs,splat<true>)==cudaSuccess;
}

bool cudaAvailable() {
    int n=0;
    return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}

bool rasterCuda(const Splat* points,size_t count,const MeshView& view,bool textured,
                unsigned char* bgr,float* depth_out) {
    if (!count || count > 10000000 || !points || !bgr) return false;
    const int n=view.width*view.height;
    static thread_local Buffer<Splat> src;
    static thread_local Buffer<float4> sum;
    static thread_local Buffer<float> depth;
    static thread_local Buffer<uchar3> out;
    if (!src.resize(count) || !sum.resize(n) || !depth.resize(n) || !out.resize(n) ||
        cudaMemcpy(src.ptr,points,sizeof(Splat)*count,cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaMemset(sum.ptr,0,n*sizeof(float4))!=cudaSuccess) return false;
    initialize<<<(n+255)/256,256>>>(depth.ptr,n);
    if (cudaGetLastError()!=cudaSuccess) return false;
    splat<false><<<(count+127)/128,128>>>(src.ptr,count,view,textured,depth.ptr,sum.ptr);
    if (cudaGetLastError()!=cudaSuccess) return false;
    splat<true><<<(count+127)/128,128>>>(src.ptr,count,view,textured,depth.ptr,sum.ptr);
    if (cudaGetLastError()!=cudaSuccess) return false;
    resolve<<<(n+255)/256,256>>>(sum.ptr,n,out.ptr);
    return cudaGetLastError()==cudaSuccess &&
           (!depth_out || cudaMemcpy(depth_out,depth.ptr,n*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess) &&
           cudaMemcpy(bgr,out.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost)==cudaSuccess;
}

} // namespace lidar_core::nodes::view
