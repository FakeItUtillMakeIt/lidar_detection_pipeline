#include "engine.h"
#include "common/cuda/device_buffer.hpp"
#include "common/tensorrt/tensorrt.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace lidar_core::nodes::flashocc {
namespace {
constexpr int kW = 704, kH = 256, kCrop = 140;
constexpr int kPixels = kW * kH, kFeaturePixels = 16 * 44;
constexpr int kDepths = 88, kChannels = 64, kClasses = 18;
constexpr float kScale = float(kW) / kWidth;

// FlashOCC's free label is 17. The pipeline reserves 0 for free.
__constant__ uint8_t labels[kClasses] =
    {5, 14, 2, 5, 1, 5, 3, 6, 19, 4, 4, 9, 12, 11, 17, 13, 15, 0};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Match PIL's antialiased bicubic resize to 704x396 and bottom crop to 704x256.
// Each pass rounds to uint8. PIL RGB followed by mmcv's channel swap yields BGR.
__device__ float cubic(float x) {
    x = fabsf(x);
    if (x >= 2) return 0;
    return x < 1 ? (1.5f*x - 2.5f)*x*x + 1 : ((-.5f*x + 2.5f)*x - 4)*x + 2;
}

__device__ uchar3 resample(const uchar3* src, int stride, int size, int dst) {
    const float center = (dst + .5f) / kScale - .5f;
    int start = __float2int_rd(center) - 4;
    float b = 0, g = 0, r = 0, total = 0;
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        int i = start + j;
        if (i < 0 || i >= size) continue;
        float w = cubic((i-center)*kScale);
        uchar3 p = src[i*stride];
        b += p.x*w; g += p.y*w; r += p.z*w;
        total += w;
    }
    return make_uchar3(__saturatef(b/(255*total))*255+.5f,
                       __saturatef(g/(255*total))*255+.5f,
                       __saturatef(r/(255*total))*255+.5f);
}

__global__ void horizontal(const uchar3* src, uchar3* dst) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y + blockIdx.z*kHeight;
    if (x < kW) dst[row*kW+x] = resample(src+row*kWidth, 1, kWidth, x);
}

__global__ void vertical(const uchar3* src, float* dst) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= kW) return;
    auto p = resample(src+blockIdx.z*kHeight*kW+x, kW, kHeight, y+kCrop);
    int index = blockIdx.z*3*kPixels + y*kW + x;
    dst[index] = (p.x-123.675f)/58.395f;
    dst[index+kPixels] = (p.y-116.28f)/57.12f;
    dst[index+2*kPixels] = (p.z-103.53f)/57.375f;
}

// Lift each camera feature along its depth distribution and pool into [Y,X,C].
// The pretrained view transformer truncates grid coordinates toward zero.
__global__ void pool(const float* depth, const float* features, const float* rays, float* bev) {
    int pixel = blockIdx.x, bin = blockIdx.y, camera = blockIdx.z;
    float d = 1.f + .5f*bin;
    float u = (pixel%44)*(703.f/43.f) / kScale;
    float v = ((pixel/44)*(255.f/15.f)+kCrop) / kScale;
    const float* a = rays + camera*12;
    int x = int((a[0]*(u*d) + a[1]*(v*d) + a[2]*d + a[3] + 40)/kResolution);
    int y = int((a[4]*(u*d) + a[5]*(v*d) + a[6]*d + a[7] + 40)/kResolution);
    int z = int((a[8]*(u*d) + a[9]*(v*d) + a[10]*d + a[11] + 1)/6.4f);
    if (x<0 || x>=kSide || y<0 || y>=kSide || z!=0) return;
    float probability = depth[(camera*kDepths + bin)*kFeaturePixels + pixel];
    float feature = features[(camera*kFeaturePixels + pixel)*kChannels + threadIdx.x];
    atomicAdd(bev+(y*kSide+x)*kChannels+threadIdx.x, feature*probability);
}

__global__ void classify(const float* logits, uint8_t* out, uint8_t* confidence) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= kVoxels) return;
    const float* scores = logits + i*kClasses;
    int best = 0;
    for (int c = 0; c < kClasses; ++c) {
        if (!isfinite(scores[c])) {
            out[i] = 255;
            return;
        }
        if (scores[c] > scores[best]) best = c;
    }
    out[i] = labels[best];
    if (confidence) {
        float sum = 0;
        for (int c = 0; c < kClasses; ++c) sum += expf(scores[c] - scores[best]);
        confidence[i] = static_cast<uint8_t>(255.f / sum + 0.5f);
    }
}

struct Network {
    std::shared_ptr<TensorRT::Engine> engine;
    std::vector<const void*> bindings;

    Network(const std::string& path, int count): engine(TensorRT::load(path)), bindings(count) {
        if (!engine || engine->num_bindings() != count)
            throw std::runtime_error("invalid FlashOCC engine: " + path);
    }
    void bind(const std::string& name, bool input, std::vector<int> shape, float* buffer) {
        int idx = engine->findIndex(name);
        if (idx < 0 || engine->is_input(idx) != input ||
            engine->dtype(idx) != TensorRT::DType::FLOAT || engine->static_dims(idx) != shape)
            throw std::runtime_error("unexpected FlashOCC binding: " + name);
        bindings.at(idx) = buffer;
    }
    void enqueue(cudaStream_t stream) {
        if (!engine->forward(bindings, stream)) throw std::runtime_error("FlashOCC enqueue failed");
    }
};
} // namespace

struct Engine::State {
    Network camera, occupancy;
    cuda::DeviceBuffer<uchar3> raw{kViews*kWidth*kHeight}, resized{kViews*kW*kHeight};
    cuda::DeviceBuffer<float> images{kViews*3*kPixels}, rays{kViews*12};
    cuda::DeviceBuffer<float> depth{kViews*kDepths*kFeaturePixels};
    cuda::DeviceBuffer<float> features{kViews*kFeaturePixels*kChannels};
    cuda::DeviceBuffer<float> bev{kSide*kSide*kChannels}, logits{kVoxels*kClasses};
    cuda::DeviceBuffer<uint8_t> classes{kVoxels}, confidence{kVoxels};
    cudaStream_t stream = nullptr;

    State(const std::string& front, const std::string& head): camera(front, 3), occupancy(head, 2) {
        camera.bind("images", true, {6,3,256,704}, images.data());
        camera.bind("depth", false, {6,88,16,44}, depth.data());
        camera.bind("features", false, {6,16,44,64}, features.data());
        occupancy.bind("bev", true, {1,200,200,64}, bev.data());
        occupancy.bind("logits", false, {1,200,200,16,18}, logits.data());
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~State() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
};

Engine::Engine(const std::string& front, const std::string& head):
    state_(std::make_unique<State>(front, head)) {
    // Resolve lazy TensorRT kernels before the first sensor frame.
    auto& s = *state_;
    check(cudaMemsetAsync(s.images.data(), 0, s.images.size()*sizeof(float), s.stream));
    s.camera.enqueue(s.stream);
    check(cudaMemsetAsync(s.bev.data(), 0, s.bev.size()*sizeof(float), s.stream));
    s.occupancy.enqueue(s.stream);
    check(cudaStreamSynchronize(s.stream));
}
Engine::~Engine() = default;

void Engine::infer(const Images& images, const Rays& rays, std::vector<uint8_t>& classes,
                   std::vector<uint8_t>* confidence) {
    auto& s = *state_;
    auto stream = s.stream;
    classes.resize(kVoxels);
    if (confidence) confidence->resize(kVoxels);
    for (int i = 0; i < kViews; ++i) {
        check(cudaMemcpyAsync(s.raw.data()+i*kWidth*kHeight, images[i], kWidth*kHeight*3,
                              cudaMemcpyHostToDevice, stream));
    }
    check(cudaMemcpyAsync(s.rays.data(), rays.data(), sizeof(rays), cudaMemcpyHostToDevice, stream));
    horizontal<<<dim3((kW+127)/128,kHeight,kViews),128,0,stream>>>(s.raw.data(), s.resized.data());
    vertical<<<dim3((kW+127)/128,kH,kViews),128,0,stream>>>(s.resized.data(), s.images.data());
    check(cudaGetLastError());
    s.camera.enqueue(stream);
    check(cudaMemsetAsync(s.bev.data(), 0, s.bev.size()*sizeof(float), stream));
    pool<<<dim3(kFeaturePixels,kDepths,kViews),kChannels,0,stream>>>(
        s.depth.data(), s.features.data(), s.rays.data(), s.bev.data());
    check(cudaGetLastError());
    s.occupancy.enqueue(stream);
    classify<<<(kVoxels+255)/256,256,0,stream>>>(s.logits.data(), s.classes.data(),
                                                confidence ? s.confidence.data() : nullptr);
    check(cudaGetLastError());
    if (confidence)
        check(cudaMemcpyAsync(confidence->data(), s.confidence.data(), kVoxels, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(classes.data(), s.classes.data(), kVoxels, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (std::find(classes.begin(), classes.end(), uint8_t(255)) != classes.end())
        throw std::runtime_error("non-finite FlashOCC logits");
}
} // namespace lidar_core::nodes::flashocc
