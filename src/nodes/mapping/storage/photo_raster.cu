#include <cuda_runtime.h>
#include "photo_raster.h"
#include <algorithm>
#include <stdexcept>

namespace lidar_core::nodes::storage::photo {
namespace {
using Rank = unsigned long long;
struct Slots { Rank keys[4]; };
struct Counts { unsigned train, held; };

// Positive depth is ordered by its IEEE bits. Break ties by source index,
// matching the stable CPU insertion order. Each displaced key moves on.
__global__ void project(const Splat* cloud, unsigned n, Projection projection,
                        int width, int height, int w, int h, const Ray* rays,
                        Slots* slots, Ellipse* ellipses) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    Ellipse e;
    if (!e.project(projection,cloud[i],width,height)) return;
    ellipses[i] = e;
    for (int y = max(0,int(e.v-e.ry)/step); y <= min(h-1,int(e.v+e.ry)/step); ++y)
        for (int x = max(0,int(e.u-e.rx)/step); x <= min(w-1,int(e.u+e.rx)/step); ++x) {
            int j = y*w+x;
            if (!(e.alpha(rays[j],cloud[i]) > 0)) continue;
            Rank key = (Rank(__float_as_uint(e.z)) << 32) | i;
            for (int k = 0; k < 4; ++k) {
                Rank old = atomicMin(&slots[j].keys[k],key);
                if (old == ~Rank(0)) break;
                if (old > key) key = old;
            }
        }
}

__global__ void backward(const Splat* cloud, const Ellipse* ellipses, const Ray* rays,
                         const Slots* slots, int w, int n, Projection projection, Gradient* gradients,
                         Counts* counts, Pixel* held, unsigned* total) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j >= n || !rays[j].depth) return;
    Pixel pixel{};
    pixel.ray = rays[j];
    for (int i = 0; i < 4; ++i) {
        Rank key = slots[j].keys[i];
        if (key == ~Rank(0)) break;
        unsigned id = unsigned(key);
        const auto& e = ellipses[id];
        pixel.hits[i] = {id,e.z,e.alpha(pixel.ray,cloud[id])};
        ++pixel.count;
    }
    if (!pixel.composite()) return;
    if ((j%w + j/w)%4 == 0) {
        held[atomicAdd(total,1u)] = pixel;
        atomicAdd(&counts->held,1u);
        return;
    }
    atomicAdd(&counts->train,1u);
    differentiate(pixel,cloud,projection,gradients);

}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Stream-ordered allocation avoids synchronizing other inference/render streams.
struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle,cudaStreamNonBlocking)); }
    ~Stream() {
        cudaStreamSynchronize(handle);
        cudaStreamDestroy(handle);
    }
    operator cudaStream_t() const { return handle; }
};
template<class T> struct Buffer {
    cudaStream_t stream;
    T* ptr = nullptr;
    size_t capacity = 0;
    explicit Buffer(cudaStream_t s) : stream(s) {}
    void reserve(size_t n) {
        if (n <= capacity) return;
        if (ptr) check(cudaFreeAsync(ptr,stream));
        ptr = nullptr;
        capacity = 0;
        const size_t next = (n+4095)/4096*4096;
        check(cudaMallocAsync(&ptr,next*sizeof(T),stream));
        capacity = next;
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFreeAsync(ptr,stream); }
    void upload(const std::vector<T>& host) {
        check(cudaMemcpyAsync(ptr,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
    }
    void download(std::vector<T>& host) {
        check(cudaMemcpyAsync(host.data(),ptr,host.size()*sizeof(T),cudaMemcpyDeviceToHost,stream));
    }
};
}  // namespace

// Each online map owns one workspace, used by at most one background job.
struct CudaBackend::State {
    Stream stream;
    Buffer<Splat> samples{stream};
    Buffer<Gradient> gradients{stream};
    Buffer<Ellipse> ellipses{stream};
    Buffer<Slots> slots{stream};
    Buffer<Ray> rays{stream};
    Buffer<Pixel> held{stream};
    Buffer<Counts> stats{stream};
    Buffer<unsigned> total{stream};
    std::vector<Ray> grid;

    Batch compute(const Cloud& cloud, const std::vector<View>& views);
};

Batch CudaBackend::run(const Cloud& cloud, const std::vector<View>& views) {
    if (!state_) state_ = std::make_shared<State>();
    return state_->compute(cloud,views);
}

Batch CudaBackend::State::compute(const Cloud& cloud, const std::vector<View>& views) {
    Batch result;
    result.gradients.resize(cloud.size());
    size_t largest = 0, capacity = 0, cellsTotal = 0;
    for (const auto& view : views) {
        size_t n = size_t(cells(view.width))*cells(view.height);
        largest = std::max(largest,n);
        cellsTotal += n;
        capacity += std::min(n,view.rays.size());
    }
    if (!capacity || cloud.empty()) return result;
    std::vector<Counts> counts(views.size());
    samples.reserve(cloud.size());
    gradients.reserve(cloud.size());
    ellipses.reserve(cloud.size());
    slots.reserve(largest);
    rays.reserve(cellsTotal);
    held.reserve(capacity);
    stats.reserve(views.size());
    total.reserve(1);
    grid.assign(cellsTotal,Ray{});
    size_t offset = 0;
    for (const auto& view : views) {
        nearestRays(view,[&](int j) -> Ray& { return grid[offset+j]; });
        offset += size_t(cells(view.width))*cells(view.height);
    }
    rays.upload(grid);
    samples.upload(cloud);
    check(cudaMemsetAsync(stats.ptr,0,counts.size()*sizeof(Counts),stream));
    offset = 0;
    check(cudaMemsetAsync(total.ptr,0,sizeof(unsigned),stream));
    check(cudaMemsetAsync(gradients.ptr,0,cloud.size()*sizeof(Gradient),stream));
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        int w = cells(v.width), h = cells(v.height), n = w*h;
        auto* input = rays.ptr+offset;
        offset += n;
        if (v.rays.empty()) continue;
        check(cudaMemsetAsync(slots.ptr,255,n*sizeof(Slots),stream));
        project<<<(cloud.size()+127)/128,128,0,stream>>>(samples.ptr,cloud.size(),v.projection,
            v.width,v.height,w,h,input,slots.ptr,ellipses.ptr);
        check(cudaGetLastError());
        backward<<<(n+127)/128,128,0,stream>>>(samples.ptr,ellipses.ptr,input,slots.ptr,w,n,v.projection,
            gradients.ptr,stats.ptr+i,held.ptr,total.ptr);
        check(cudaGetLastError());
    }
    stats.download(counts);
    gradients.download(result.gradients);
    check(cudaStreamSynchronize(stream));
    size_t size = 0;
    for (const auto& c : counts) {
        result.views += c.train || c.held;
        result.train += c.train;
        size += c.held;
    }
    if (size) {
        result.held.resize(size);
        held.download(result.held);
        check(cudaStreamSynchronize(stream));
    }
    return result;
}
}  // namespace lidar_core::nodes::storage::photo
