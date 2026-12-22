#include "depth_trt.h"
#include "nodes/infer/common/tensorrt.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace lidar_core::nodes::view {
namespace {
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Bicubic interpolation with half-pixel centers, followed by RGB normalization.
__device__ float cubic(float x) {
    x=fabsf(x);
    constexpr float a=-.75f;
    return x<=1 ? ((a+2)*x-(a+3))*x*x+1 : a*(((x-5)*x+8)*x-4);
}

__global__ void preprocess(const uchar3* rgb, int w, int h, float* input, int dw, int dh) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x;
    const int y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=dw || y>=dh) return;
    const float u=(x+.5f)*w/dw-.5f, v=(y+.5f)*h/dh-.5f;
    const int col=__float2int_rd(u), row=__float2int_rd(v);
    float r=0,g=0,b=0;
    #pragma unroll
    for (int j=-1;j<=2;++j) {
        const int offset=(blockIdx.z*h+min(max(row+j,0),h-1))*w;
        const float wy=cubic(v-row-j);
        #pragma unroll
        for (int i=-1;i<=2;++i) {
            const auto p=rgb[offset+min(max(col+i,0),w-1)];
            const float weight=wy*cubic(u-col-i);
            r+=p.x*weight; g+=p.y*weight; b+=p.z*weight;
        }
    }
    const int area=dw*dh, index=blockIdx.z*3*area+y*dw+x;
    input[index]=(__saturatef(r/255.f)-.485f)/.229f;
    input[index+area]=(__saturatef(g/255.f)-.456f)/.224f;
    input[index+2*area]=(__saturatef(b/255.f)-.406f)/.225f;
}
} // namespace

struct DepthTrt::State {
    std::shared_ptr<TensorRT::Engine> engine;
    cudaStream_t stream=nullptr;
    uchar3* rgb=nullptr;
    size_t capacity=0;
    float *input=nullptr, *output=nullptr, *host=nullptr;
    int w=0,h=0;
    std::vector<const void*> bindings;
    ~State() {
        if (stream) cudaStreamSynchronize(stream);
        engine.reset();
        if (rgb) cudaFree(rgb);
        if (input) cudaFree(input);
        if (output) cudaFree(output);
        if (host) cudaFreeHost(host);
        if (stream) cudaStreamDestroy(stream);
    }
};

DepthTrt::DepthTrt(const std::string& plan):state_(std::make_unique<State>()) {
    auto& s=*state_;
    s.engine=TensorRT::load(plan);
    if (!s.engine) throw std::runtime_error("Cannot load TensorRT depth engine "+plan);
    auto& engine=*s.engine;
    const int in=engine.findIndex("images"),out=engine.findIndex("depth");
    if (engine.num_bindings()!=2 || in<0 || out<0 || !engine.is_input(in) || engine.is_input(out) ||
        engine.dtype(in)!=TensorRT::DType::FLOAT || engine.dtype(out)!=TensorRT::DType::FLOAT)
        throw std::runtime_error("Depth engine requires float32 images and depth bindings");
    const auto dims=engine.static_dims(in);
    if (dims.size()!=4 || dims[0]!=6 || dims[1]!=3 ||
        !((dims[2]==518 && dims[3]==924) || (dims[2]==294 && dims[3]==518)) ||
        engine.static_dims(out)!=std::vector<int>{6,dims[2],dims[3]})
        throw std::runtime_error("Expected static depth input [6,3,518,924] or [6,3,294,518]");
    s.h=dims[2]; s.w=dims[3];
    const size_t bytes=6*s.h*s.w*sizeof(float);
    check(cudaStreamCreateWithFlags(&s.stream,cudaStreamNonBlocking));
    check(cudaMalloc(&s.input,3*bytes));
    check(cudaMalloc(&s.output,bytes));
    check(cudaMallocHost(&s.host,bytes));
    s.bindings.resize(2);
    s.bindings[in]=s.input;
    s.bindings[out]=s.output;
    // Force lazy kernel initialization before starting the replay clock.
    check(cudaMemsetAsync(s.input,0,3*bytes,s.stream));
    if (!engine.forward(s.bindings,s.stream)) throw std::runtime_error("Depth warmup failed");
    check(cudaStreamSynchronize(s.stream));
}

DepthTrt::~DepthTrt()=default;
int DepthTrt::width() const { return state_->w; }
int DepthTrt::height() const { return state_->h; }

float* DepthTrt::predict(const Images& images, int width, int height) {
    auto& s=*state_;
    if (width<=0 || height<=0 || width>8192 || height>8192)
        throw std::invalid_argument("Invalid depth camera size");
    const size_t pixels=size_t(width)*height;
    const size_t bytes=pixels*images.size()*sizeof(uchar3);
    if (bytes>s.capacity) {
        if (s.rgb) check(cudaFree(s.rgb));
        s.rgb=nullptr;
        s.capacity=0;
        check(cudaMalloc(&s.rgb,bytes));
        s.capacity=bytes;
    }
    for (size_t i=0;i<images.size();++i)
        check(cudaMemcpyAsync(s.rgb+i*pixels,images[i],pixels*sizeof(uchar3),
                              cudaMemcpyHostToDevice,s.stream));
    preprocess<<<dim3((s.w+31)/32,(s.h+7)/8,6),dim3(32,8),0,s.stream>>>(
        s.rgb,width,height,s.input,s.w,s.h);
    check(cudaGetLastError());
    if (!s.engine->forward(s.bindings,s.stream)) throw std::runtime_error("Depth inference failed");
    check(cudaMemcpyAsync(s.host,s.output,6*s.w*s.h*sizeof(float),cudaMemcpyDeviceToHost,s.stream));
    check(cudaStreamSynchronize(s.stream));
    return s.host;
}

} // namespace lidar_core::nodes::view
