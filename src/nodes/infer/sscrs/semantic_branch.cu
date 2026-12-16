#include "nodes/infer/sscrs/semantic_branch.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "nodes/infer/sscrs/sparse_conv.hpp"

namespace sscrs {

namespace {

constexpr int kBlockSize = 256;
constexpr float kBatchNormEps = 1e-5f;
constexpr float kLeakySlope = 0.1f;

constexpr size_t kBevDenseNumel = 32u * 256u * 256u;
constexpr size_t kSemBevNumel[3] = {
    64u * 128u * 128u,
    128u * 64u * 64u,
    256u * 32u * 32u,
};

// Upstream SGFE default pooling_scale = [2, 4, 6, 8].
constexpr int kPoolingScales[4] = {2, 4, 6, 8};

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void logError(const std::string& message) {
    std::fprintf(stderr, "[semanticBranchForward] %s\n", message.c_str());
}

unsigned int gridFor(size_t n) {
    if (n == 0) {
        return 0;
    }
    return static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
}

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void divCoordsKernel(const int* __restrict__ coords, int num, int div,
                                int* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    const int* c = coords + static_cast<size_t>(i) * 3;
    int* o = out + static_cast<size_t>(i) * 3;
    // Coordinates are non-negative grid indices; truncating division equals the
    // upstream integer floor division by the pooling scale.
    o[0] = c[0] / div;
    o[1] = c[1] / div;
    o[2] = c[2] / div;
}

// Raw per-point [b, x, y, z] -> internal (x, y, z) rows.
__global__ void bxyzToXyzKernel(const int* __restrict__ bxyz, int num,
                                int* __restrict__ xyz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    const int* src = bxyz + static_cast<size_t>(i) * 4;
    int* dst = xyz + static_cast<size_t>(i) * 3;
    dst[0] = src[1];
    dst[1] = src[2];
    dst[2] = src[3];
}

// Internal (x, y, z) rows -> BEV unique key (y, x, 0) rows. Upstream
// bev_projection drops z via torch.unique([b, y, x]) and spconv dense layout
// is [B, C, H=y, W=x].
__global__ void packYxCoordsKernel(const int* __restrict__ coords, int num,
                                   int* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    const int* c = coords + static_cast<size_t>(i) * 3;
    int* o = out + static_cast<size_t>(i) * 3;
    o[0] = c[1];  // y (H index)
    o[1] = c[0];  // x (W index)
    o[2] = 0;
}

template <bool LEAKY>
__global__ void batchNormInPlaceKernel(float* data, const float* gamma,
                                       const float* beta, const float* mean,
                                       const float* var, int channels,
                                       size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int c = static_cast<int>(i % static_cast<size_t>(channels));
    const float scale = gamma[c] * rsqrtf(var[c] + kBatchNormEps);
    float value = (data[i] - mean[c]) * scale + beta[c];
    if (LEAKY && value < 0.0f) {
        value *= kLeakySlope;
    }
    data[i] = value;
}

__global__ void addLeakyInPlaceKernel(float* a, const float* b, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    float value = a[i] + b[i];
    if (value < 0.0f) {
        value *= kLeakySlope;
    }
    a[i] = value;
}

enum class Activation { NONE, RELU, SIGMOID };

template <Activation ACT>
__device__ __forceinline__ float applyActivation(float value) {
    if (ACT == Activation::RELU) {
        return value > 0.0f ? value : 0.0f;
    }
    if (ACT == Activation::SIGMOID) {
        return 1.0f / (1.0f + expf(-value));
    }
    return value;
}

// Tiled row-wise linear: y[row, out] = sum_in x[row, in] * w[out, in] + bias[out].
// PyTorch linear weight layout is [out_channels, in_channels].
template <Activation ACT>
__global__ __launch_bounds__(kBlockSize) void linearKernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ y, int rows, int in_channels,
    int out_channels) {
    constexpr int kTile = 16;
    __shared__ float sX[kTile][kTile + 1];
    __shared__ float sW[kTile][kTile + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % kTile;  // output local
    const int ty = tid / kTile;  // row local
    const int load_row = tid / kTile;
    const int load_k = tid % kTile;

    const int row = static_cast<int>(blockIdx.x) * kTile + ty;
    const int out = static_cast<int>(blockIdx.y) * kTile + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < in_channels; k0 += kTile) {
        const int k = k0 + load_k;
        const int x_row = static_cast<int>(blockIdx.x) * kTile + load_row;
        const int w_row = static_cast<int>(blockIdx.y) * kTile + load_row;

        float xv = 0.0f;
        if (x_row < rows && k < in_channels) {
            xv = x[static_cast<size_t>(x_row) * in_channels + k];
        }
        float wv = 0.0f;
        if (w_row < out_channels && k < in_channels) {
            wv = w[static_cast<size_t>(w_row) * in_channels + k];
        }
        sX[load_row][load_k] = xv;
        sW[load_row][load_k] = wv;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(sX[ty][kk], sW[tx][kk], acc);
        }
        __syncthreads();
    }

    if (row < rows && out < out_channels) {
        if (bias != nullptr) {
            acc += bias[out];
        }
        acc = applyActivation<ACT>(acc);
        y[static_cast<size_t>(row) * out_channels + out] = acc;
    }
}

__global__ void sum4RowsKernel(const float* __restrict__ a, const float* __restrict__ b,
                               const float* __restrict__ c, const float* __restrict__ d,
                               float* __restrict__ out, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    out[i] = (a[i] + b[i]) + (c[i] + d[i]);
}

__global__ void mulAccumKernel(float* __restrict__ accum, const float* __restrict__ a,
                               const float* __restrict__ b, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    accum[i] += a[i] * b[i];
}

__global__ void concatRowsKernel(const float* __restrict__ a,
                                 const float* __restrict__ b, int rows, int channels,
                                 float* __restrict__ out) {
    const size_t total = static_cast<size_t>(rows) * 2u * static_cast<size_t>(channels);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const size_t row_width = static_cast<size_t>(channels) * 2u;
    const size_t row = i / row_width;
    const size_t col = i - row * row_width;
    if (col < static_cast<size_t>(channels)) {
        out[i] = a[row * channels + col];
    } else {
        out[i] = b[row * channels + (col - static_cast<size_t>(channels))];
    }
}

__global__ void fillNegInfKernel(float* dst, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    dst[i] = __int_as_float(static_cast<int>(0xff800000u));
}

__device__ __forceinline__ void atomicMaxFloatDevice(float* address, float value) {
    int* address_as_int = reinterpret_cast<int*>(address);
    int old = *address_as_int;
    int assumed;
    do {
        assumed = old;
        if (!(value > __int_as_float(assumed))) {
            return;
        }
        old = atomicCAS(address_as_int, assumed, __float_as_int(value));
    } while (assumed != old);
}

// Fused gather(proj, input_coords_inv) + scatter_max(..., out_inv). Equivalent
// to materializing per-point features then reducing into output voxels.
__global__ void scatterMaxGatherKernel(const float* __restrict__ proj_voxel,
                                       const int* __restrict__ input_inv,
                                       const int* __restrict__ out_inv, int num_points,
                                       int num_in, int num_out, int channels,
                                       float* __restrict__ dst) {
    const size_t total = static_cast<size_t>(num_points) * static_cast<size_t>(channels);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int point = static_cast<int>(i / static_cast<size_t>(channels));
    const int c = static_cast<int>(i - static_cast<size_t>(point) * channels);
    const int out_row = out_inv[point];
    if (out_row < 0 || out_row >= num_out) {
        return;
    }
    const int in_row = input_inv[point];
    if (in_row < 0 || in_row >= num_in) {
        return;
    }
    const float value = proj_voxel[static_cast<size_t>(in_row) * channels + c];
    atomicMaxFloatDevice(dst + static_cast<size_t>(out_row) * channels + c, value);
}

__global__ void denseScatterKernel(const float* __restrict__ sparse_features,
                                   const int* __restrict__ yx_coords, int num_cells,
                                   int channels, int height, int width,
                                   float* __restrict__ dense) {
    const size_t total = static_cast<size_t>(num_cells) * static_cast<size_t>(channels);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int cell = static_cast<int>(i / static_cast<size_t>(channels));
    const int c = static_cast<int>(i - static_cast<size_t>(cell) * channels);
    const int y = yx_coords[static_cast<size_t>(cell) * 3 + 0];
    const int x = yx_coords[static_cast<size_t>(cell) * 3 + 1];
    if (y < 0 || y >= height || x < 0 || x >= width) {
        return;
    }
    dense[(static_cast<size_t>(c) * height + y) * width + x] =
        sparse_features[i];
}

// ---------------------------------------------------------------------------
// Kernel launchers
// ---------------------------------------------------------------------------

void launchDivCoords(const int* coords, int num, int div, int* out,
                     cudaStream_t stream) {
    if (num <= 0) {
        return;
    }
    divCoordsKernel<<<gridFor(num), kBlockSize, 0, stream>>>(coords, num, div, out);
    checkCuda(cudaGetLastError(), "divCoordsKernel launch");
}

void launchBxyzToXyz(const int* bxyz, int num, int* xyz, cudaStream_t stream) {
    if (num <= 0) {
        return;
    }
    bxyzToXyzKernel<<<gridFor(num), kBlockSize, 0, stream>>>(bxyz, num, xyz);
    checkCuda(cudaGetLastError(), "bxyzToXyzKernel launch");
}

void launchPackYxCoords(const int* coords, int num, int* out, cudaStream_t stream) {
    if (num <= 0) {
        return;
    }
    packYxCoordsKernel<<<gridFor(num), kBlockSize, 0, stream>>>(coords, num, out);
    checkCuda(cudaGetLastError(), "packYxCoordsKernel launch");
}

struct BatchNormWeights {
    const float* gamma = nullptr;
    const float* beta = nullptr;
    const float* mean = nullptr;
    const float* var = nullptr;
};

void launchBatchNormInPlace(float* data, int rows, int channels,
                            const BatchNormWeights& bn, bool leaky,
                            cudaStream_t stream) {
    if (rows <= 0 || channels <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(channels);
    if (leaky) {
        batchNormInPlaceKernel<true><<<gridFor(total), kBlockSize, 0, stream>>>(
            data, bn.gamma, bn.beta, bn.mean, bn.var, channels, total);
    } else {
        batchNormInPlaceKernel<false><<<gridFor(total), kBlockSize, 0, stream>>>(
            data, bn.gamma, bn.beta, bn.mean, bn.var, channels, total);
    }
    checkCuda(cudaGetLastError(), "batchNormInPlaceKernel launch");
}

void launchAddLeakyInPlace(float* a, const float* b, size_t total,
                           cudaStream_t stream) {
    if (total == 0) {
        return;
    }
    addLeakyInPlaceKernel<<<gridFor(total), kBlockSize, 0, stream>>>(a, b, total);
    checkCuda(cudaGetLastError(), "addLeakyInPlaceKernel launch");
}

void launchLinear(const float* x, int rows, int in_channels, int out_channels,
                  const float* w, const float* bias, Activation activation, float* y,
                  cudaStream_t stream) {
    if (rows <= 0 || in_channels <= 0 || out_channels <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>((rows + 15) / 16),
                    static_cast<unsigned int>((out_channels + 15) / 16));
    const dim3 block(kBlockSize);
    switch (activation) {
        case Activation::NONE:
            linearKernel<Activation::NONE><<<grid, block, 0, stream>>>(
                x, w, bias, y, rows, in_channels, out_channels);
            break;
        case Activation::RELU:
            linearKernel<Activation::RELU><<<grid, block, 0, stream>>>(
                x, w, bias, y, rows, in_channels, out_channels);
            break;
        case Activation::SIGMOID:
            linearKernel<Activation::SIGMOID><<<grid, block, 0, stream>>>(
                x, w, bias, y, rows, in_channels, out_channels);
            break;
    }
    checkCuda(cudaGetLastError(), "linearKernel launch");
}

void launchSum4(const float* a, const float* b, const float* c, const float* d,
                float* out, size_t total, cudaStream_t stream) {
    if (total == 0) {
        return;
    }
    sum4RowsKernel<<<gridFor(total), kBlockSize, 0, stream>>>(a, b, c, d, out, total);
    checkCuda(cudaGetLastError(), "sum4RowsKernel launch");
}

void launchMulAccum(float* accum, const float* a, const float* b, size_t total,
                    cudaStream_t stream) {
    if (total == 0) {
        return;
    }
    mulAccumKernel<<<gridFor(total), kBlockSize, 0, stream>>>(accum, a, b, total);
    checkCuda(cudaGetLastError(), "mulAccumKernel launch");
}

void launchConcatRows(const float* a, const float* b, int rows, int channels,
                      float* out, cudaStream_t stream) {
    if (rows <= 0 || channels <= 0) {
        return;
    }
    const size_t total =
        static_cast<size_t>(rows) * 2u * static_cast<size_t>(channels);
    concatRowsKernel<<<gridFor(total), kBlockSize, 0, stream>>>(a, b, rows, channels, out);
    checkCuda(cudaGetLastError(), "concatRowsKernel launch");
}

void launchScatterMaxGather(const float* proj_voxel, const int* input_inv,
                            const int* out_inv, int num_points, int num_in, int num_out,
                            int channels, float* dst, cudaStream_t stream) {
    const size_t total_dst = static_cast<size_t>(num_out) * channels;
    fillNegInfKernel<<<gridFor(total_dst), kBlockSize, 0, stream>>>(dst, total_dst);
    checkCuda(cudaGetLastError(), "fillNegInfKernel launch");
    const size_t total = static_cast<size_t>(num_points) * channels;
    scatterMaxGatherKernel<<<gridFor(total), kBlockSize, 0, stream>>>(
        proj_voxel, input_inv, out_inv, num_points, num_in, num_out, channels, dst);
    checkCuda(cudaGetLastError(), "scatterMaxGatherKernel launch");
}

void launchDenseScatter(const float* sparse_features, const int* yx_coords, int num_cells,
                        int channels, int height, int width, float* dense,
                        cudaStream_t stream) {
    if (num_cells <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(num_cells) * channels;
    denseScatterKernel<<<gridFor(total), kBlockSize, 0, stream>>>(
        sparse_features, yx_coords, num_cells, channels, height, width, dense);
    checkCuda(cudaGetLastError(), "denseScatterKernel launch");
}

int copyCountToHost(const int* d_count, cudaStream_t stream) {
    int count = 0;
    checkCuda(cudaMemcpyAsync(&count, d_count, sizeof(int), cudaMemcpyDeviceToHost,
                              stream),
              "copy count to host");
    checkCuda(cudaStreamSynchronize(stream), "sync count");
    if (count < 0) {
        throw std::runtime_error("negative unique coordinate count");
    }
    return count;
}

// ---------------------------------------------------------------------------
// Weight pointer extraction (shapes validated up-front)
// ---------------------------------------------------------------------------

const float* tensorPtr(const WeightStore& weights, const std::string& name) {
    const float* ptr = weights.getDevicePtr(name);
    if (ptr == nullptr) {
        throw std::runtime_error("missing weight tensor: " + name);
    }
    return ptr;
}

BatchNormWeights loadBatchNorm(const WeightStore& weights, const std::string& prefix) {
    BatchNormWeights bn;
    bn.gamma = tensorPtr(weights, prefix + "weight");
    bn.beta = tensorPtr(weights, prefix + "bias");
    bn.mean = tensorPtr(weights, prefix + "running_mean");
    bn.var = tensorPtr(weights, prefix + "running_var");
    return bn;
}

struct BasicBlockWeights {
    const float* conv1_weight = nullptr;
    BatchNormWeights bn1;
    const float* conv3a_weight = nullptr;
    BatchNormWeights bn3a;
    const float* conv3b_weight = nullptr;
    BatchNormWeights bn3b;
};

BasicBlockWeights loadBasicBlockWeights(const WeightStore& weights,
                                        const std::string& prefix) {
    BasicBlockWeights w;
    w.conv1_weight = tensorPtr(weights, prefix + "layers_in.0.weight");
    w.bn1 = loadBatchNorm(weights, prefix + "layers_in.1.");
    w.conv3a_weight = tensorPtr(weights, prefix + "layers.0.weight");
    w.bn3a = loadBatchNorm(weights, prefix + "layers.1.");
    w.conv3b_weight = tensorPtr(weights, prefix + "layers.3.weight");
    w.bn3b = loadBatchNorm(weights, prefix + "layers.4.");
    return w;
}

struct SgfeWeights {
    const float* feature_reduce_weight = nullptr;
    const float* feature_reduce_bias = nullptr;
    const float* fc_list_weight[4] = {nullptr, nullptr, nullptr, nullptr};
    const float* fc_list_bias[4] = {nullptr, nullptr, nullptr, nullptr};
    const float* fcs_weight[4] = {nullptr, nullptr, nullptr, nullptr};
    const float* fcs_bias[4] = {nullptr, nullptr, nullptr, nullptr};
    const float* fc_weight = nullptr;
    const float* out_fc_weight = nullptr;
    const float* linear0_weight = nullptr;
    const float* linear2_weight = nullptr;
    const float* linear2_bias = nullptr;
};

SgfeWeights loadSgfeWeights(const WeightStore& weights, const std::string& prefix) {
    SgfeWeights w;
    w.feature_reduce_weight = tensorPtr(weights, prefix + "feature_reduce.weight");
    w.feature_reduce_bias = tensorPtr(weights, prefix + "feature_reduce.bias");
    for (int j = 0; j < 4; ++j) {
        const std::string index = std::to_string(j);
        w.fc_list_weight[j] =
            tensorPtr(weights, prefix + "fc_list." + index + ".0.weight");
        w.fc_list_bias[j] =
            tensorPtr(weights, prefix + "fc_list." + index + ".0.bias");
        w.fcs_weight[j] = tensorPtr(weights, prefix + "fcs." + index + ".0.weight");
        w.fcs_bias[j] = tensorPtr(weights, prefix + "fcs." + index + ".0.bias");
    }
    w.fc_weight = tensorPtr(weights, prefix + "fc.0.weight");
    w.out_fc_weight = tensorPtr(weights, prefix + "out_fc.weight");
    w.linear0_weight = tensorPtr(weights, prefix + "linear_output.0.weight");
    w.linear2_weight = tensorPtr(weights, prefix + "linear_output.2.weight");
    w.linear2_bias = tensorPtr(weights, prefix + "linear_output.2.bias");
    return w;
}

// ---------------------------------------------------------------------------
// Module implementations
// ---------------------------------------------------------------------------

bool applyBasicBlock(const SparseFeaturesGpu& in, const BasicBlockWeights& w,
                     int channels, SparseFeaturesGpu& out, cudaStream_t stream) {
    SparseFeaturesGpu identity;
    if (!submanifoldConv3d(in, w.conv1_weight, nullptr, channels, 1, identity,
                           stream)) {
        return false;
    }
    launchBatchNormInPlace(identity.features.data(), identity.num_voxels, channels,
                           w.bn1, /*leaky=*/false, stream);

    SparseFeaturesGpu branch;
    if (!submanifoldConv3d(in, w.conv3a_weight, nullptr, channels, 3, branch,
                           stream)) {
        return false;
    }
    launchBatchNormInPlace(branch.features.data(), branch.num_voxels, channels,
                           w.bn3a, /*leaky=*/true, stream);

    SparseFeaturesGpu branch2;
    if (!submanifoldConv3d(branch, w.conv3b_weight, nullptr, channels, 3, branch2,
                           stream)) {
        return false;
    }
    launchBatchNormInPlace(branch2.features.data(), branch2.num_voxels, channels,
                           w.bn3b, /*leaky=*/false, stream);

    const size_t total =
        static_cast<size_t>(identity.num_voxels) * static_cast<size_t>(channels);
    launchAddLeakyInPlace(identity.features.data(), branch2.features.data(), total,
                          stream);
    out = std::move(identity);
    return true;
}

struct SgfeResult {
    SparseFeaturesGpu sparse;
    DeviceBuffer<int> point_inv;  // [num_points] point -> sparse row
};

bool applySgfe(const SparseFeaturesGpu& in, const int* d_input_coords_inv,
               const int* d_scale_bxyz, int num_points, int reduce_channels,
               int output_channels, const SgfeWeights& w, SgfeResult& result,
               cudaStream_t stream) {
    const int num_rows = in.num_voxels;
    if (num_rows <= 0 || in.channels != reduce_channels || num_points <= 0) {
        logError("invalid SGFE input dimensions");
        return false;
    }
    const int half = reduce_channels / 2;
    const size_t rows = static_cast<size_t>(num_rows);
    const size_t points = static_cast<size_t>(num_points);

    DeviceBuffer<float> reduced(rows * reduce_channels);
    DeviceBuffer<int> pool_coords(rows * 3u);
    DeviceBuffer<int> pool_unique(rows * 3u);
    DeviceBuffer<int> pool_inv(rows);
    DeviceBuffer<int> d_num_pool(1);
    DeviceBuffer<float> fkm(rows * reduce_channels);
    DeviceBuffer<float> fc_tmp(rows * half);
    DeviceBuffer<float> scale_j[4];
    for (int j = 0; j < 4; ++j) {
        scale_j[j].resize(rows * half);
    }
    DeviceBuffer<float> feat_s(rows * half);
    DeviceBuffer<float> feat_z(rows * half);
    DeviceBuffer<float> attention(rows * half);
    DeviceBuffer<float> accum(rows * half);
    DeviceBuffer<float> scale_out(rows * reduce_channels);
    DeviceBuffer<float> concat(rows * 2u * reduce_channels);
    DeviceBuffer<float> linear0(rows * reduce_channels);
    DeviceBuffer<float> proj_voxel(rows * output_channels);

    launchLinear(in.features.data(), num_rows, reduce_channels, reduce_channels,
                 w.feature_reduce_weight, w.feature_reduce_bias, Activation::RELU,
                 reduced.data(), stream);

    for (int j = 0; j < 4; ++j) {
        launchDivCoords(in.coords.data(), num_rows, kPoolingScales[j],
                        pool_coords.data(), stream);
        uniqueCoords(pool_coords.data(), num_rows, pool_unique.data(),
                     d_num_pool.data(), pool_inv.data(), stream);
        const int num_pool = copyCountToHost(d_num_pool.data(), stream);
        if (num_pool <= 0) {
            logError("SGFE pooling produced zero coordinates");
            return false;
        }
        scatterMeanRows(reduced.data(), pool_inv.data(), num_rows, num_pool,
                        reduce_channels, fkm.data(), stream);
        checkCuda(cudaGetLastError(), "scatterMeanRows launch");
        launchLinear(fkm.data(), num_pool, reduce_channels, half,
                     w.fc_list_weight[j], w.fc_list_bias[j], Activation::RELU,
                     fc_tmp.data(), stream);
        gatherRows(fc_tmp.data(), pool_inv.data(), num_rows, half, scale_j[j].data(),
                   stream);
        checkCuda(cudaGetLastError(), "gatherRows launch");
    }

    launchSum4(scale_j[0].data(), scale_j[1].data(), scale_j[2].data(),
               scale_j[3].data(), feat_s.data(), rows * half, stream);
    launchLinear(feat_s.data(), num_rows, half, half, w.fc_weight, nullptr,
                 Activation::RELU, feat_z.data(), stream);

    const size_t half_total = rows * half;
    checkCuda(cudaMemsetAsync(accum.data(), 0, half_total * sizeof(float), stream),
              "memset accum");
    for (int j = 0; j < 4; ++j) {
        launchLinear(feat_z.data(), num_rows, half, half, w.fcs_weight[j],
                     w.fcs_bias[j], Activation::SIGMOID, attention.data(), stream);
        launchMulAccum(accum.data(), attention.data(), scale_j[j].data(), half_total,
                       stream);
    }

    launchLinear(accum.data(), num_rows, half, reduce_channels, w.out_fc_weight,
                 nullptr, Activation::NONE, scale_out.data(), stream);
    launchConcatRows(reduced.data(), scale_out.data(), num_rows, reduce_channels,
                     concat.data(), stream);
    launchLinear(concat.data(), num_rows, 2 * reduce_channels, reduce_channels,
                 w.linear0_weight, nullptr, Activation::RELU, linear0.data(), stream);
    launchLinear(linear0.data(), num_rows, reduce_channels, output_channels,
                 w.linear2_weight, w.linear2_bias, Activation::NONE,
                 proj_voxel.data(), stream);

    // Output projection: unique per-point coordinates at output_scale (from raw
    // [b, x, y, z] bxyz), scatter max over per-point gathered proj features.
    DeviceBuffer<int> point_xyz(points * 3u);
    DeviceBuffer<int> out_unique(points * 3u);
    DeviceBuffer<int> out_inv(points);
    DeviceBuffer<int> d_num_out(1);
    launchBxyzToXyz(d_scale_bxyz, num_points, point_xyz.data(), stream);
    uniqueCoords(point_xyz.data(), num_points, out_unique.data(), d_num_out.data(),
                 out_inv.data(), stream);
    const int num_out = copyCountToHost(d_num_out.data(), stream);
    if (num_out <= 0) {
        logError("SGFE output projection produced zero coordinates");
        return false;
    }

    result.sparse.channels = output_channels;
    result.sparse.num_voxels = num_out;
    result.sparse.features.resize(static_cast<size_t>(num_out) * output_channels);
    result.sparse.coords = std::move(out_unique);
    result.point_inv = std::move(out_inv);

    launchScatterMaxGather(proj_voxel.data(), d_input_coords_inv,
                           result.point_inv.data(), num_points, num_rows, num_out,
                           output_channels, result.sparse.features.data(), stream);
    return true;
}

bool bevProjection(const SparseFeaturesGpu& in, int height, int width,
                   DeviceBuffer<float>& out, cudaStream_t stream) {
    if (in.num_voxels <= 0 || in.channels <= 0) {
        out.resize(static_cast<size_t>(height > 0 ? height : 0) *
                   static_cast<size_t>(width > 0 ? width : 0) *
                   static_cast<size_t>(in.channels > 0 ? in.channels : 0));
        if (!out.size()) {
            return true;
        }
        checkCuda(cudaMemsetAsync(out.data(), 0, out.size() * sizeof(float), stream),
                  "memset empty bev");
        return true;
    }

    const int num_cells = in.num_voxels;
    const int channels = in.channels;
    DeviceBuffer<int> yx_coords(static_cast<size_t>(num_cells) * 3u);
    DeviceBuffer<int> yx_unique(static_cast<size_t>(num_cells) * 3u);
    DeviceBuffer<int> yx_inv(static_cast<size_t>(num_cells));
    DeviceBuffer<int> d_num_cells(1);

    launchPackYxCoords(in.coords.data(), num_cells, yx_coords.data(), stream);
    uniqueCoords(yx_coords.data(), num_cells, yx_unique.data(), d_num_cells.data(),
                 yx_inv.data(), stream);
    const int num_cells_out = copyCountToHost(d_num_cells.data(), stream);
    if (num_cells_out <= 0) {
        logError("bevProjection produced zero cells");
        return false;
    }

    DeviceBuffer<float> sparse(static_cast<size_t>(num_cells_out) * channels);
    scatterMaxRows(in.features.data(), yx_inv.data(), num_cells, num_cells_out,
                   channels, sparse.data(), stream);
    checkCuda(cudaGetLastError(), "scatterMaxRows launch");

    out.resize(static_cast<size_t>(channels) * height * width);
    checkCuda(cudaMemsetAsync(out.data(), 0, out.size() * sizeof(float), stream),
              "memset dense bev");
    launchDenseScatter(sparse.data(), yx_unique.data(), num_cells_out, channels, height,
                       width, out.data(), stream);
    return true;
}

bool fillZeroOutputs(SemanticOutputs& out, cudaStream_t stream) {
    DeviceBuffer<float>* buffers[4] = {
        &out.bev_dense,
        &out.sem_bev[0],
        &out.sem_bev[1],
        &out.sem_bev[2],
    };
    const size_t sizes[4] = {
        kBevDenseNumel,
        kSemBevNumel[0],
        kSemBevNumel[1],
        kSemBevNumel[2],
    };
    for (int i = 0; i < 4; ++i) {
        buffers[i]->resize(sizes[i]);
        checkCuda(cudaMemsetAsync(buffers[i]->data(), 0, sizes[i] * sizeof(float),
                                  stream),
                  "memset empty outputs");
    }
    checkCuda(cudaStreamSynchronize(stream), "sync empty outputs");
    checkCuda(cudaGetLastError(), "final empty error");
    return true;
}

}  // namespace

bool semanticBranchForward(const SemanticInputs& in, const WeightStore& weights,
                           SemanticOutputs& out, cudaStream_t stream) {
    try {
        if (!detail::validateSemanticBranchWeights(weights)) {
            return false;
        }
        if (in.num_points < 0) {
            logError("num_points must be non-negative");
            return false;
        }
        if (in.vfe == nullptr && in.num_points > 0) {
            logError("null vfe pointer with non-zero num_points");
            return false;
        }
        const bool empty = in.num_points == 0 || in.vfe == nullptr ||
                           in.vfe->num_voxels == 0;
        if (empty) {
            return fillZeroOutputs(out, stream);
        }
        if (in.vfe->channels != 32) {
            logError("vfe.channels must be 32, got " +
                     std::to_string(in.vfe->channels));
            return false;
        }
        const size_t num_voxels = static_cast<size_t>(in.vfe->num_voxels);
        if (in.vfe->features.size() < num_voxels * 32u ||
            in.vfe->coords.size() < num_voxels * 3u ||
            in.vfe->features.data() == nullptr || in.vfe->coords.data() == nullptr) {
            logError("vfe buffers are smaller than num_voxels requires");
            return false;
        }
        if (in.d_full_coord == nullptr) {
            logError("null d_full_coord");
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (in.d_scale_bxyz[i] == nullptr) {
                logError("null d_scale_bxyz[" + std::to_string(i) + "]");
                return false;
            }
        }

        const BasicBlockWeights w_conv1 = loadBasicBlockWeights(
            weights, "sem_branch.conv1_block.spconv_layers.0.");
        const BasicBlockWeights w_conv2 = loadBasicBlockWeights(
            weights, "sem_branch.conv2_block.spconv_layers.0.");
        const BasicBlockWeights w_conv3 = loadBasicBlockWeights(
            weights, "sem_branch.conv3_block.spconv_layers.0.");
        const SgfeWeights w_proj1 = loadSgfeWeights(weights, "sem_branch.proj1_block.");
        const SgfeWeights w_proj2 = loadSgfeWeights(weights, "sem_branch.proj2_block.");
        const SgfeWeights w_proj3 = loadSgfeWeights(weights, "sem_branch.proj3_block.");

        if (!bevProjection(*in.vfe, 256, 256, out.bev_dense, stream)) {
            return false;
        }

        SparseFeaturesGpu conv1;
        if (!applyBasicBlock(*in.vfe, w_conv1, 32, conv1, stream)) {
            return false;
        }
        SgfeResult proj1;
        if (!applySgfe(conv1, in.d_full_coord, in.d_scale_bxyz[0], in.num_points, 32,
                       64, w_proj1, proj1, stream)) {
            return false;
        }
        if (!bevProjection(proj1.sparse, 128, 128, out.sem_bev[0], stream)) {
            return false;
        }

        SparseFeaturesGpu conv2;
        if (!applyBasicBlock(proj1.sparse, w_conv2, 64, conv2, stream)) {
            return false;
        }
        SgfeResult proj2;
        if (!applySgfe(conv2, proj1.point_inv.data(), in.d_scale_bxyz[1],
                       in.num_points, 64, 128, w_proj2, proj2, stream)) {
            return false;
        }
        if (!bevProjection(proj2.sparse, 64, 64, out.sem_bev[1], stream)) {
            return false;
        }

        SparseFeaturesGpu conv3;
        if (!applyBasicBlock(proj2.sparse, w_conv3, 128, conv3, stream)) {
            return false;
        }
        SgfeResult proj3;
        if (!applySgfe(conv3, proj2.point_inv.data(), in.d_scale_bxyz[2],
                       in.num_points, 128, 256, w_proj3, proj3, stream)) {
            return false;
        }
        if (!bevProjection(proj3.sparse, 32, 32, out.sem_bev[2], stream)) {
            return false;
        }

        checkCuda(cudaStreamSynchronize(stream), "sync final outputs");
        checkCuda(cudaGetLastError(), "final error");
        return true;
    } catch (const std::exception& e) {
        logError(e.what());
        return false;
    }
}

}  // namespace sscrs
