#include "raster.h"
#include <cuda_runtime.h>
#include <limits>

namespace lidar_core::nodes::view {
namespace {

template<class T>
struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t count) {
        if (cudaMalloc(&ptr, count*sizeof(T)) != cudaSuccess) ptr = nullptr;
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
__global__ void splat(const Projected* points, int count, int width, float* depth, float4* sum) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Projected p = points[i];
    for (int y=p.y0; y<=p.y1; ++y) {
        for (int x=p.x0; x<=p.x1; ++x) {
            const float dx=x-p.u, dy=y-p.v;
            const float d=(dx*dx+dy*dy)*p.inv_variance;
            if (d > 6.25f) continue;
            const int k=y*width+x;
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

} // namespace

bool cudaAvailable() {
    int n=0;
    return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}

bool rasterCuda(const Projected* points, size_t count, int width, int height, unsigned char* bgr) {
    if (!count || count > 10000000 || !points || !bgr) return false;
    const int n=width*height;
    Buffer<Projected> src(count);
    Buffer<float4> sum(n);
    Buffer<float> depth(n);
    Buffer<uchar3> out(n);
    if (!src.ptr || !sum.ptr || !depth.ptr || !out.ptr ||
        cudaMemcpy(src.ptr,points,sizeof(Projected)*count,cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaMemset(sum.ptr,0,n*sizeof(float4))!=cudaSuccess) return false;
    initialize<<<(n+255)/256,256>>>(depth.ptr,n);
    if (cudaGetLastError()!=cudaSuccess) return false;
    splat<false><<<(count+127)/128,128>>>(src.ptr,count,width,depth.ptr,sum.ptr);
    if (cudaGetLastError()!=cudaSuccess) return false;
    splat<true><<<(count+127)/128,128>>>(src.ptr,count,width,depth.ptr,sum.ptr);
    if (cudaGetLastError()!=cudaSuccess) return false;
    resolve<<<(n+255)/256,256>>>(sum.ptr,n,out.ptr);
    return cudaGetLastError()==cudaSuccess &&
           cudaMemcpy(bgr,out.ptr,n*sizeof(uchar3),cudaMemcpyDeviceToHost)==cudaSuccess;
}

} // namespace lidar_core::nodes::view
