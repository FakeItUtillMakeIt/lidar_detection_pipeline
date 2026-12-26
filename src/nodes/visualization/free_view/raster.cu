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
__global__ void splat(const Splat* points,int count,MeshView view,bool textured,float* depth,float4* sum,float* support) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    Projected p;
    if (!projectSplat(points[i],view,textured,p)) return;
    for (int y=p.y0; y<=p.y1; ++y) {
        for (int x=p.x0; x<=p.x1; ++x) {
            const float dx=x-p.u, dy=y-p.v;
            const float d=gaussianDistance(p,dx,dy);
            if (d > p.cutoff) continue;
            const int k=y*view.width+x;
            if constexpr (!blend) {
                atomicMin(reinterpret_cast<unsigned*>(depth+k), __float_as_uint(p.depth));
            } else if (p.depth <= depth[k]+p.tolerance) {
                const float a=p.opacity*expf(-.5f*d);
                atomicAdd(&sum[k].x, a*p.b);
                atomicAdd(&sum[k].y, a*p.g);
                atomicAdd(&sum[k].z, a*p.r);
                atomicAdd(&sum[k].w, a);
                if (textured && points[i].dense_support>=2)
                    atomicAdd(support+k,a*fminf(1.f,points[i].dense_support*.25f)*
                              (abs(int(points[i].nz))>115 ? .25f : 1.f));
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
        color=make_uchar4(v.b,v.g,v.r,v.pad);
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
                          MeshView view, Fragment* fragments, bool reality=false) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=id/2;
    if (i>=count || i%w==0 || (i/w)%h==0) return;
    const bool flip=!road && flipDiagonal(screen[i-w-1].source_z,screen[i-w].source_z,
                                          screen[i-1].source_z,screen[i].source_z);
    const auto a=screen[flip?i-w:i-w-1], c=screen[flip?i-1:i];
    const auto b=screen[flip?((id&1)?i:i-w-1):((id&1)?i-1:i-w)];
    if (!a.z || !b.z || !c.z) return;
    if (!road) {
        const float nearest=fminf(a.source_z,fminf(b.source_z,c.source_z));
        if (fmaxf(a.source_z,fmaxf(b.source_z,c.source_z))>
            nearest*(nearest>20.f?1.2f:1.085f)) return;
        const float span=fmaxf(12.f,view.focal*.02f);
        if (w>64 && (stretched(a.x,b.x,c.x,span) || stretched(a.y,b.y,c.y,span))) return;
    }
    if (reality && !road && w>64) {
        const float dx=fmaxf(a.x,fmaxf(b.x,c.x))-fminf(a.x,fminf(b.x,c.x));
        const float dy=fmaxf(a.y,fmaxf(b.y,c.y))-fminf(a.y,fminf(b.y,c.y));
        if (badBridge(fminf(a.source_z,fminf(b.source_z,c.source_z)),
                      fmaxf(a.source_z,fmaxf(b.source_z,c.source_z)),fmaxf(dx,dy),view.focal,
                      a.color.w,b.color.w,c.color.w)) return;
    }
    const int left=__float2int_ru(fmaxf(0,fminf(a.x,fminf(b.x,c.x))));
    const int top=__float2int_ru(fmaxf(0,fminf(a.y,fminf(b.y,c.y))));
    const int right=__float2int_rd(fminf(view.width-1,fmaxf(a.x,fmaxf(b.x,c.x))));
    const int bottom=__float2int_rd(fminf(view.height-1,fmaxf(a.y,fmaxf(b.y,c.y))));
    if (left>right || top>bottom) return;
    const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
    const float det=bx*cy-by*cx;
    if (fabsf(det)<1.e-5f) return;
    unsigned quality=0;
    if (reality && !road) {
        fragments+=(i/(w*h))*view.width*view.height;
        quality=channel(255.f*lensWeight(i%w,w))<<24;
    }
    for (int y=top;y<=bottom;++y) for (int x=left;x<=right;++x) {
        const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
        const float v=((y-a.y)*bx-(x-a.x)*by)/det;
        if (u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
        const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
        const float z=1/(wa+wb+wc);
        const unsigned rgb=channel((a.color.x*wa+b.color.x*wb+c.color.x*wc)*z) |
            (channel((a.color.y*wa+b.color.y*wb+c.color.y*wc)*z)<<8) |
            (channel((a.color.z*wa+b.color.z*wb+c.color.z*wc)*z)<<16);
        atomicMin(fragments+y*view.width+x,(Fragment(__float_as_uint(z))<<32)|quality|rgb);
    }
}

// Resolve each camera independently first. Only fragments on the nearest
// surface may blend. A foreground silhouette must never borrow background colour.
__global__ void fuseCameras(Fragment* layers,int n,int cameras) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Fragment best=~Fragment(0);
    for (int k=0;k<cameras;++k) {
        const Fragment f=layers[k*n+i];
        if (f<best) best=f;
    }
    if (best==~Fragment(0)) return;
    const float nearest=__uint_as_float(unsigned(best>>32));
    float b=0,g=0,r=0,weight=0;
    for (int k=0;k<cameras;++k) {
        const Fragment f=layers[k*n+i];
        if (f==~Fragment(0)) continue;
        const float w=surfaceWeight(__uint_as_float(unsigned(f>>32)),nearest,float((f>>24)&255));
        b+=(f&255)*w; g+=((f>>8)&255)*w; r+=((f>>16)&255)*w; weight+=w;
    }
    if (weight>0)
        layers[i]=(best&0xffffffff00000000ULL)|channel(b/weight)|
                  (channel(g/weight)<<8)|(channel(r/weight)<<16);
}

__global__ void overlay(const Fragment* fragments,int n,float* front,uchar3* image,
                        unsigned char* from_map,const float4* sum,const float* support) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Fragment f=fragments[i];
    const float z=__uint_as_float(unsigned(f>>32));
    const bool visible=z<front[i]*1.65f+.45f;
    from_map[i]=visible ? 0 : 255;
    if (visible) {
        uchar3 tex=make_uchar3(f,f>>8,f>>16);
        // Repeated observations dominate only on depth-consistent surfaces.
        // Across silhouettes or inconsistent colours retain the camera texture.
        if (support[i]>.15f && fabsf(front[i]-z)<.12f+.012f*z) {
            const auto map=image[i];
            float diff=fmaxf(fabsf(float(map.x)-tex.x),fmaxf(fabsf(float(map.y)-tex.y),fabsf(float(map.z)-tex.z)));
            float weight=fminf(.78f,support[i]/fmaxf(1.f,sum[i].w));
            weight*=fminf(1.f,fmaxf(0.f,(60.f-diff)/28.f));
            tex=make_uchar3(channel(tex.x+weight*(map.x-tex.x)),channel(tex.y+weight*(map.y-tex.y)),
                            channel(tex.z+weight*(map.z-tex.z)));
        }
        front[i]=z;
        image[i]=tex;
    }
}

// Each render thread owns its buffers. Only world geometry survives a change
// of viewpoint. Projected coordinates and visibility are recomputed every tick.
struct Workspace {
    cudaStream_t stream=nullptr;
    std::uint64_t cached_id=0;
    Buffer<Splat> src;
    Buffer<float4> sum;
    Buffer<float> depth,support;
    Buffer<uchar3> image;
    Buffer<GridVertex> vertices;
    Buffer<uchar4> road;
    Buffer<Screen> screen;
    Buffer<Fragment> pixels;
    Buffer<unsigned char> mask;

    ~Workspace() { if (stream) cudaStreamDestroy(stream); }

    bool drawTexture(const MeshView& view,const TextureInput& t,bool upload) {
        const int n=view.width*view.height;
        const int area=t.width*t.height,count=area*t.cameras,road_count=t.road_width*t.road_height;
        const size_t pixels_count=size_t(n)*(t.reality?t.cameras:1);
        if (count<=0 || !vertices.resize(count) || !screen.resize(max(count,road_count)) ||
            !pixels.resize(pixels_count) || !mask.resize(n) || !road.resize(road_count) ||
            cudaMemsetAsync(pixels.ptr,0xff,pixels_count*sizeof(Fragment),stream)!=cudaSuccess) return false;
        for (int k=0;k<t.cameras;++k) {
            if (upload && cudaMemcpyAsync(vertices.ptr+k*area,t.grids[k],area*sizeof(GridVertex),
                                           cudaMemcpyHostToDevice,stream)!=cudaSuccess) return false;
            projectGrid<<<(area+255)/256,256,0,stream>>>(vertices.ptr,nullptr,k*area,t.width,t.height,
                                                       view,screen.ptr);
        }
        triangles<<<(2*count+127)/128,128,0,stream>>>(screen.ptr,t.width,t.height,count,false,
                                                      view,pixels.ptr,t.reality);
        if (t.reality)
            fuseCameras<<<(n+255)/256,256,0,stream>>>(pixels.ptr,n,t.cameras);
        if (road_count) {
            if (upload && cudaMemcpyAsync(road.ptr,t.road,road_count*sizeof(uchar4),
                                           cudaMemcpyHostToDevice,stream)!=cudaSuccess) return false;
            projectGrid<<<(road_count+255)/256,256,0,stream>>>(nullptr,road.ptr,0,t.road_width,
                                                               t.road_height,view,screen.ptr);
            triangles<<<(2*road_count+127)/128,128,0,stream>>>(screen.ptr,t.road_width,t.road_height,
                                                               road_count,true,view,pixels.ptr);
        }
        overlay<<<(n+255)/256,256,0,stream>>>(pixels.ptr,n,depth.ptr,image.ptr,mask.ptr,sum.ptr,support.ptr);
        return cudaGetLastError()==cudaSuccess;
    }

    bool draw(const Splat* points,size_t count,const MeshView& view,const TextureInput* texture,
              bool upload,unsigned char* bgr,float* depth_out,unsigned char* from_map) {
        const int n=view.width*view.height;
        if (!src.resize(count) || !sum.resize(n) || !depth.resize(n) || !image.resize(n) ||
            cudaMemsetAsync(sum.ptr,0,n*sizeof(float4),stream)!=cudaSuccess) return false;
        if (texture && (!support.resize(n) ||
            cudaMemsetAsync(support.ptr,0,n*sizeof(float),stream)!=cudaSuccess)) return false;
        initialize<<<(n+255)/256,256,0,stream>>>(depth.ptr,n);
        if (count) {
            if (upload && cudaMemcpyAsync(src.ptr,points,sizeof(Splat)*count,cudaMemcpyHostToDevice,
                                          stream)!=cudaSuccess) return false;
            splat<false><<<(count+127)/128,128,0,stream>>>(src.ptr,count,view,texture!=nullptr,
                                                           depth.ptr,sum.ptr,support.ptr);
            splat<true><<<(count+127)/128,128,0,stream>>>(src.ptr,count,view,texture!=nullptr,
                                                          depth.ptr,sum.ptr,support.ptr);
        }
        resolve<<<(n+255)/256,256,0,stream>>>(sum.ptr,n,image.ptr);
        if (cudaGetLastError()!=cudaSuccess) return false;
        if (texture && (!drawTexture(view,*texture,upload) ||
            cudaMemcpyAsync(from_map,mask.ptr,n,cudaMemcpyDeviceToHost,stream)!=cudaSuccess)) return false;
        return (!depth_out || cudaMemcpyAsync(depth_out,depth.ptr,n*sizeof(float),
                                              cudaMemcpyDeviceToHost,stream)==cudaSuccess) &&
               cudaMemcpyAsync(bgr,image.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost,stream)==cudaSuccess;
    }
};

} // namespace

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

bool rasterCuda(const Splat* points,size_t count,const MeshView& view,const TextureInput* texture,
                std::uint64_t upload_id,unsigned char* bgr,float* depth_out,unsigned char* from_map) {
    if (count>10000000 || (count && !points) || !bgr || (texture && !from_map)) return false;
    static thread_local Workspace gpu;
    if (!gpu.stream && cudaStreamCreateWithFlags(&gpu.stream,cudaStreamNonBlocking)!=cudaSuccess)
        return false;
    const bool upload=!upload_id || upload_id!=gpu.cached_id;
    gpu.cached_id=0;
    const bool ok=gpu.draw(points,count,view,texture,upload,bgr,depth_out,from_map);
    // Drain pending host transfers on error, too, before callers release their images.
    if (cudaStreamSynchronize(gpu.stream)!=cudaSuccess || !ok) return false;
    gpu.cached_id=upload_id;
    return true;
}

} // namespace lidar_core::nodes::view
