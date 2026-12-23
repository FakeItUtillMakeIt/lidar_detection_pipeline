#include "preprocess.hpp"

#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sscrs {

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpsPerBlock = kBlockSize / 32;

constexpr int kOccX = 256;
constexpr int kOccY = 256;
constexpr int kOccZ = 32;
constexpr size_t kOccNumel = static_cast<size_t>(kOccX) * kOccY * kOccZ;

// Upstream LIMS = [[0, 51.2], [-25.6, 25.6], [-2, 4.4]], SIZES = [256, 256, 32].
__device__ constexpr float kLimMin[3] = {0.0f, -25.6f, -2.0f};
__device__ constexpr float kLimMax[3] = {51.2f, 25.6f, 4.4f};
// 1 / (lim_max - lim_min) evaluated as float32. The ranges are 256/5, 256/5,
// 32/5, so these reciprocals (5/256 and 5/32) are exactly representable.
__device__ constexpr float kInvRange[3] = {0.01953125f, 0.01953125f, 0.15625f};
__device__ constexpr float kGridMeters[3] = {0.2f, 0.2f, 0.2f};
constexpr float kGridOffset = 0.5f;
constexpr float kMaskEps = 0.0001f;
__device__ constexpr float kMaskLo[3] = {kLimMin[0] + kMaskEps, kLimMin[1] + kMaskEps,
                                         kLimMin[2] + kMaskEps};
__device__ constexpr float kMaskHi[3] = {kLimMax[0] - kMaskEps, kLimMax[1] - kMaskEps,
                                         kLimMax[2] - kMaskEps};

constexpr int kFeatureInChannels = 10;
constexpr int kMeanInChannels = 6;
constexpr int kVfeHalfChannels = 16;
constexpr int kVfeChannels = 32;

static_assert(sizeof(core::PointXYZI) == 4 * sizeof(float),
              "PointXYZI must be a tightly packed x,y,z,intensity struct");

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

unsigned int gridFor(size_t n) {
    if (n == 0) {
        return 0;
    }
    return static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
}

unsigned int cappedBlocks(int rows, unsigned int max_blocks = 1024u) {
    if (rows <= 0) {
        return 0;
    }
    unsigned int blocks = static_cast<unsigned int>(
        (static_cast<long long>(rows) + kWarpsPerBlock - 1) / kWarpsPerBlock);
    if (blocks > max_blocks) {
        blocks = max_blocks;
    }
    return blocks;
}

const float* requireTensor(const WeightStore& weights, const std::string& name,
                           const std::vector<int>& expected_shape) {
    const float* ptr = weights.getDevicePtr(name);
    if (ptr == nullptr) {
        throw std::runtime_error("missing weight tensor: " + name);
    }
    const std::vector<int> shape = weights.shape(name);
    if (shape != expected_shape) {
        throw std::runtime_error("unexpected shape for weight tensor: " + name);
    }
    return ptr;
}

struct ScaleWeightPtrs {
    const float* linear_weight = nullptr;         // [16, 10]
    const float* linear_bias = nullptr;           // [16]
    const float* weight_linear_weight = nullptr;  // [16, 6]
    const float* weight_linear_bias = nullptr;    // [16]
};

struct PreprocessWeightPtrs {
    ScaleWeightPtrs scale05;
    ScaleWeightPtrs scale1;
    const float* agg_mean_weight = nullptr;  // [32, 6]
    const float* agg_mean_bias = nullptr;    // [32]
    const float* agg_proj_weight = nullptr;  // [32, 64]
    const float* agg_proj_bias = nullptr;    // [32]
    const float* agg_fusion_weight = nullptr;  // [32, 32]
    const float* agg_fusion_bias = nullptr;    // [32]
};

ScaleWeightPtrs loadScaleWeights(const WeightStore& weights, const char* suffix) {
    const std::string prefix =
        std::string("preprocess.multi_scale_top_layers.") + suffix + ".";
    ScaleWeightPtrs out;
    out.linear_weight =
        requireTensor(weights, prefix + "linear.weight", {kVfeHalfChannels, kFeatureInChannels});
    out.linear_bias = requireTensor(weights, prefix + "linear.bias", {kVfeHalfChannels});
    out.weight_linear_weight = requireTensor(
        weights, prefix + "weight_linear.weight", {kVfeHalfChannels, kMeanInChannels});
    out.weight_linear_bias =
        requireTensor(weights, prefix + "weight_linear.bias", {kVfeHalfChannels});
    return out;
}

PreprocessWeightPtrs loadPreprocessWeights(const WeightStore& weights) {
    PreprocessWeightPtrs out;
    out.scale05 = loadScaleWeights(weights, "5");
    out.scale1 = loadScaleWeights(weights, "1");
    out.agg_mean_weight =
        requireTensor(weights, "preprocess.aggtopmeanproj.weight", {32, 6});
    out.agg_mean_bias =
        requireTensor(weights, "preprocess.aggtopmeanproj.bias", {32});
    out.agg_proj_weight =
        requireTensor(weights, "preprocess.aggtopproj.weight", {32, 64});
    out.agg_proj_bias =
        requireTensor(weights, "preprocess.aggtopproj.bias", {32});
    out.agg_fusion_weight =
        requireTensor(weights, "preprocess.aggfusion.weight", {32, 32});
    out.agg_fusion_bias =
        requireTensor(weights, "preprocess.aggfusion.bias", {32});
    return out;
}

__device__ __forceinline__ int quantizeTrunc(float value, int axis, float size_f) {
    // Same float32 operation sequence as upstream quantitize on CUDA:
    // ((data - lim_min) * (1 / (lim_max - lim_min))) * size.float(), followed
    // by a truncating integer cast (torch LongTensor cast). Explicit rounded
    // intrinsics avoid FMA/contraction differences.
    const float shifted = __fsub_rn(value, kLimMin[axis]);
    const float scaled = __fmul_rn(shifted, kInvRange[axis]);
    const float idx_f = __fmul_rn(scaled, size_f);
    return static_cast<int>(idx_f);
}

__device__ __forceinline__ int quantizeFloorClamped(float value, int axis, float size_f,
                                                    int size_i) {
    const float shifted = __fsub_rn(value, kLimMin[axis]);
    const float scaled = __fmul_rn(shifted, kInvRange[axis]);
    const float idx_f = __fmul_rn(scaled, size_f);
    int idx = static_cast<int>(floorf(idx_f));
    if (idx < 0) {
        idx = 0;
    } else if (idx >= size_i) {
        idx = size_i - 1;
    }
    return idx;
}

__global__ void filterFlagsKernel(const float* src, int num_points, int* flags) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = src + static_cast<size_t>(i) * 4;
        const float x = p[0];
        const float y = p[1];
        const float z = p[2];
        const float intensity = p[3];
        const bool finite = isfinite(x) && isfinite(y) && isfinite(z) &&
                            isfinite(intensity);
        const bool in_range = x > kMaskLo[0] && x < kMaskHi[0] &&
                              y > kMaskLo[1] && y < kMaskHi[1] &&
                              z > kMaskLo[2] && z < kMaskHi[2];
        flags[i] = (finite && in_range) ? 1 : 0;
    }
}

__global__ void compactFilteredKernel(const float* src, const int* flags,
                                      const int* offsets, int num_points, float* dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        if (flags[i] != 0) {
            const int pos = offsets[i] - 1;
            const float* in = src + static_cast<size_t>(i) * 4;
            float* out = dst + static_cast<size_t>(pos) * 4;
            out[0] = in[0];
            out[1] = in[1];
            out[2] = in[2];
            out[3] = in[3];
        }
    }
}

__global__ void markOccupancyKernel(const float* points, int num_points, float* occupancy) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = points + static_cast<size_t>(i) * 4;
        const int ix = quantizeFloorClamped(p[0], 0, static_cast<float>(kOccX), kOccX);
        const int iy = quantizeFloorClamped(p[1], 1, static_cast<float>(kOccY), kOccY);
        const int iz = quantizeFloorClamped(p[2], 2, static_cast<float>(kOccZ), kOccZ);
        const size_t index =
            (static_cast<size_t>(ix) * kOccY + static_cast<size_t>(iy)) * kOccZ +
            static_cast<size_t>(iz);
        occupancy[index] = 1.0f;
    }
}

__global__ void quantizeCoordsKernel(const float* points, int num_points, float size_x,
                                     float size_y, float size_z, int* coords) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = points + static_cast<size_t>(i) * 4;
        int* c = coords + static_cast<size_t>(i) * 3;
        c[0] = quantizeTrunc(p[0], 0, size_x);
        c[1] = quantizeTrunc(p[1], 1, size_y);
        c[2] = quantizeTrunc(p[2], 2, size_z);
    }
}

// Builds upstream info[scale]['bxyz_indx'] as int32 [num_points, 4] columns
// [b, x, y, z] for batch 0, using sizes // scale passed as float sizes.
__global__ void buildScaleBxyzKernel(const float* points, int num_points,
                                     float size_x, float size_y, float size_z,
                                     int* bxyz) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = points + static_cast<size_t>(i) * 4;
        int* out = bxyz + static_cast<size_t>(i) * 4;
        out[0] = 0;
        out[1] = quantizeTrunc(p[0], 0, size_x);
        out[2] = quantizeTrunc(p[1], 1, size_y);
        out[3] = quantizeTrunc(p[2], 2, size_z);
    }
}

__global__ void packXyzKernel(const float* points, int num_points, float* xyz) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = points + static_cast<size_t>(i) * 4;
        float* out = xyz + static_cast<size_t>(i) * 3;
        out[0] = p[0];
        out[1] = p[1];
        out[2] = p[2];
    }
}

__global__ void buildMeanSortKeysKernel(const int* inverse, int num_points,
                                        uint64_t* keys) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        keys[i] = (static_cast<uint64_t>(static_cast<uint32_t>(inverse[i])) << 32) |
                  static_cast<uint64_t>(static_cast<uint32_t>(i));
    }
}

// Reproduces torch_scatter.scatter_mean under torch.use_deterministic_algorithms:
// per-voxel sums accumulate float32 values sequentially in original point order,
// then divide by the count in float32. Keys are sorted by (voxel, point index),
// so each voxel's points appear in ascending original point order.
__global__ void deterministicVoxelMeanKernel(const uint64_t* sorted_keys,
                                             const float* xyz, int num_points,
                                             int num_voxels, float* mean) {
    for (int group = blockIdx.x * blockDim.x + threadIdx.x; group < num_voxels;
         group += blockDim.x * gridDim.x) {
        const uint64_t lower = static_cast<uint64_t>(static_cast<uint32_t>(group)) << 32;
        int lo = 0;
        int hi = num_points;
        while (lo < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (sorted_keys[mid] < lower) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int start = lo;
        int end = start;
        while (end < num_points &&
               static_cast<uint32_t>(sorted_keys[end] >> 32) ==
                   static_cast<uint32_t>(group)) {
            ++end;
        }
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        for (int p = start; p < end; ++p) {
            const int point_idx = static_cast<int>(static_cast<uint32_t>(sorted_keys[p]));
            const float* q = xyz + static_cast<size_t>(point_idx) * 3;
            sx = __fadd_rn(sx, q[0]);
            sy = __fadd_rn(sy, q[1]);
            sz = __fadd_rn(sz, q[2]);
        }
        const int count = end - start;
        const float count_f = static_cast<float>(count);
        mean[static_cast<size_t>(group) * 3 + 0] = __fdiv_rn(sx, count_f);
        mean[static_cast<size_t>(group) * 3 + 1] = __fdiv_rn(sy, count_f);
        mean[static_cast<size_t>(group) * 3 + 2] = __fdiv_rn(sz, count_f);
    }
}

__global__ void buildFeaturesKernel(const float* points, const float* voxel_mean,
                                    const int* inverse, const int* coords,
                                    int num_points, float* feature10, float* mean6) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_points;
         i += blockDim.x * gridDim.x) {
        const float* p = points + static_cast<size_t>(i) * 4;
        const int voxel = inverse[i];
        const float* pc_m = voxel_mean + static_cast<size_t>(voxel) * 3;
        const int* c = coords + static_cast<size_t>(i) * 3;
        float* feat = feature10 + static_cast<size_t>(i) * kFeatureInChannels;
        float* mn = mean6 + static_cast<size_t>(i) * kMeanInChannels;
        feat[0] = p[0];
        feat[1] = p[1];
        feat[2] = p[2];
        feat[3] = p[3];
        for (int axis = 0; axis < 3; ++axis) {
            const float mean_minus = __fsub_rn(p[axis], pc_m[axis]);
            const float idx_f = static_cast<float>(c[axis]);
            const float grid_center =
                __fadd_rn(__fmul_rn(__fadd_rn(idx_f, kGridOffset), kGridMeters[axis]),
                          kLimMin[axis]);
            const float grid_minus = __fsub_rn(p[axis], grid_center);
            feat[4 + axis] = mean_minus;
            feat[7 + axis] = grid_minus;
            mn[axis] = mean_minus;
            mn[3 + axis] = grid_minus;
        }
    }
}

// VFELayerMinus: x = linear(feature10) * weight_linear(mean6) (no ReLU because
// upstream calls the layer with activate=False). One warp handles one point:
// lanes 0..15 compute linear outputs, lanes 16..31 compute weight_linear
// outputs, then they are multiplied via a shuffle.
__global__ void vfeLinearKernel(const float* feature10, const float* mean6,
                                int num_points, const float* linear_weight,
                                const float* linear_bias, const float* weight_linear_weight,
                                const float* weight_linear_bias, float* x_out) {
    __shared__ float s_linear_w[kFeatureInChannels * kVfeHalfChannels];
    __shared__ float s_linear_b[kVfeHalfChannels];
    __shared__ float s_weight_w[kMeanInChannels * kVfeHalfChannels];
    __shared__ float s_weight_b[kVfeHalfChannels];

    for (int idx = threadIdx.x; idx < kFeatureInChannels * kVfeHalfChannels;
         idx += blockDim.x) {
        const int out_ch = idx / kFeatureInChannels;
        const int in_ch = idx % kFeatureInChannels;
        s_linear_w[in_ch * kVfeHalfChannels + out_ch] = linear_weight[idx];
    }
    for (int idx = threadIdx.x; idx < kVfeHalfChannels; idx += blockDim.x) {
        s_linear_b[idx] = linear_bias[idx];
    }
    for (int idx = threadIdx.x; idx < kMeanInChannels * kVfeHalfChannels;
         idx += blockDim.x) {
        const int out_ch = idx / kMeanInChannels;
        const int in_ch = idx % kMeanInChannels;
        s_weight_w[in_ch * kVfeHalfChannels + out_ch] = weight_linear_weight[idx];
    }
    for (int idx = threadIdx.x; idx < kVfeHalfChannels; idx += blockDim.x) {
        s_weight_b[idx] = weight_linear_bias[idx];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_in_block = blockDim.x >> 5;
    for (int row = blockIdx.x * warps_in_block + warp; row < num_points;
         row += gridDim.x * warps_in_block) {
        float acc = 0.0f;
        if (lane < kVfeHalfChannels) {
            acc = s_linear_b[lane];
            const float* feat =
                feature10 + static_cast<size_t>(row) * kFeatureInChannels;
            for (int k = 0; k < kFeatureInChannels; ++k) {
                acc = fmaf(feat[k], s_linear_w[k * kVfeHalfChannels + lane], acc);
            }
        } else {
            const int col = lane - kVfeHalfChannels;
            acc = s_weight_b[col];
            const float* mn = mean6 + static_cast<size_t>(row) * kMeanInChannels;
            for (int k = 0; k < kMeanInChannels; ++k) {
                acc = fmaf(mn[k], s_weight_w[k * kVfeHalfChannels + col], acc);
            }
        }
        const float partner = __shfl_sync(0xffffffffu, acc, (lane + 16) & 31);
        if (lane < kVfeHalfChannels) {
            x_out[static_cast<size_t>(row) * kVfeHalfChannels + lane] = acc * partner;
        }
    }
}

__global__ void concatVfeKernel(const float* x, const float* voxel_max,
                                const int* inverse, long long total, float* out) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(i / kVfeChannels);
        const int ch = static_cast<int>(i % kVfeChannels);
        if (ch < kVfeHalfChannels) {
            out[i] = x[static_cast<size_t>(row) * kVfeHalfChannels + ch];
        } else {
            const int voxel = inverse[row];
            out[i] = voxel_max[static_cast<size_t>(voxel) * kVfeHalfChannels +
                               (ch - kVfeHalfChannels)];
        }
    }
}

// Aggregation: relu(aggtopmeanproj(mean_scale1)) *
//              relu(aggtopproj(cat(feat_scale0.5, feat_scale1))) -> aggfusion.
// One warp handles one point, one lane per output channel.
__global__ void aggregateKernel(const float* feat05, const float* feat1,
                                const float* mean1, int num_points,
                                const float* agg_mean_weight, const float* agg_mean_bias,
                                const float* agg_proj_weight, const float* agg_proj_bias,
                                const float* agg_fusion_weight,
                                const float* agg_fusion_bias, float* out) {
    __shared__ float s_mean_w[kMeanInChannels * 32];
    __shared__ float s_mean_b[32];
    __shared__ float s_proj_w[64 * 32];
    __shared__ float s_proj_b[32];
    __shared__ float s_fusion_w[32 * 32];
    __shared__ float s_fusion_b[32];

    for (int idx = threadIdx.x; idx < kMeanInChannels * 32; idx += blockDim.x) {
        const int out_ch = idx / kMeanInChannels;
        const int in_ch = idx % kMeanInChannels;
        s_mean_w[in_ch * 32 + out_ch] = agg_mean_weight[idx];
    }
    for (int idx = threadIdx.x; idx < 32; idx += blockDim.x) {
        s_mean_b[idx] = agg_mean_bias[idx];
    }
    for (int idx = threadIdx.x; idx < 64 * 32; idx += blockDim.x) {
        const int out_ch = idx / 64;
        const int in_ch = idx % 64;
        s_proj_w[in_ch * 32 + out_ch] = agg_proj_weight[idx];
    }
    for (int idx = threadIdx.x; idx < 32; idx += blockDim.x) {
        s_proj_b[idx] = agg_proj_bias[idx];
    }
    for (int idx = threadIdx.x; idx < 32 * 32; idx += blockDim.x) {
        const int out_ch = idx / 32;
        const int in_ch = idx % 32;
        s_fusion_w[in_ch * 32 + out_ch] = agg_fusion_weight[idx];
    }
    for (int idx = threadIdx.x; idx < 32; idx += blockDim.x) {
        s_fusion_b[idx] = agg_fusion_bias[idx];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_in_block = blockDim.x >> 5;
    for (int row = blockIdx.x * warps_in_block + warp; row < num_points;
         row += gridDim.x * warps_in_block) {
        const float* mn = mean1 + static_cast<size_t>(row) * kMeanInChannels;
        float a = s_mean_b[lane];
        for (int k = 0; k < kMeanInChannels; ++k) {
            a = fmaf(mn[k], s_mean_w[k * 32 + lane], a);
        }
        a = a > 0.0f ? a : 0.0f;

        const float* f05 = feat05 + static_cast<size_t>(row) * 32;
        const float* f1 = feat1 + static_cast<size_t>(row) * 32;
        float b = s_proj_b[lane];
        for (int k = 0; k < 64; ++k) {
            const float value = (k < 32) ? f05[k] : f1[k - 32];
            b = fmaf(value, s_proj_w[k * 32 + lane], b);
        }
        b = b > 0.0f ? b : 0.0f;

        const float prod = a * b;  // lane holds fused input channel `lane`
        float acc = s_fusion_b[lane];
        for (int k = 0; k < 32; ++k) {
            const float pk = __shfl_sync(0xffffffffu, prod, k);
            acc = fmaf(pk, s_fusion_w[k * 32 + lane], acc);
        }
        out[static_cast<size_t>(row) * 32 + lane] = acc;
    }
}

struct ScaleResult {
    int num_unique = 0;
    DeviceBuffer<float> point_features;  // [M, 32]
    DeviceBuffer<float> mean;            // [M, 6]
    DeviceBuffer<int> inverse;           // [M]
    DeviceBuffer<int> unique_coords;     // [M, 3] storage, first U*3 valid
};

ScaleResult computeScaleFeatures(const float* d_points, int num_points, float size_x,
                                 float size_y, float size_z, const ScaleWeightPtrs& w,
                                 cudaStream_t stream) {
    ScaleResult result;
    const int n = num_points;

    DeviceBuffer<int> d_coords(static_cast<size_t>(n) * 3);
    quantizeCoordsKernel<<<gridFor(static_cast<size_t>(n)), kBlockSize, 0, stream>>>(
        d_points, n, size_x, size_y, size_z, d_coords.data());
    checkCuda(cudaGetLastError(), "quantizeCoordsKernel launch");

    result.unique_coords.resize(static_cast<size_t>(n) * 3);
    result.inverse.resize(static_cast<size_t>(n));
    DeviceBuffer<int> d_out_num(1);
    uniqueCoords(d_coords.data(), n, result.unique_coords.data(), d_out_num.data(),
                 result.inverse.data(), stream);
    int num_unique = 0;
    checkCuda(cudaMemcpyAsync(&num_unique, d_out_num.data(), sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "copy unique count");
    checkCuda(cudaStreamSynchronize(stream), "sync unique count");
    if (num_unique <= 0 || num_unique > n) {
        throw std::runtime_error("uniqueCoords returned an invalid count");
    }
    result.num_unique = num_unique;
    const int u = num_unique;

    DeviceBuffer<float> d_xyz(static_cast<size_t>(n) * 3);
    packXyzKernel<<<gridFor(static_cast<size_t>(n)), kBlockSize, 0, stream>>>(
        d_points, n, d_xyz.data());
    checkCuda(cudaGetLastError(), "packXyzKernel launch");

    DeviceBuffer<uint64_t> d_mean_keys(static_cast<size_t>(n));
    buildMeanSortKeysKernel<<<gridFor(static_cast<size_t>(n)), kBlockSize, 0, stream>>>(
        result.inverse.data(), n, d_mean_keys.data());
    checkCuda(cudaGetLastError(), "buildMeanSortKeysKernel launch");
    thrust::device_ptr<uint64_t> keys_begin(d_mean_keys.data());
    thrust::sort(thrust::cuda::par_nosync(StreamAllocator::current).on(stream), keys_begin, keys_begin + n);
    checkCuda(cudaGetLastError(), "mean key sort");

    DeviceBuffer<float> d_voxel_mean(static_cast<size_t>(u) * 3);
    deterministicVoxelMeanKernel<<<gridFor(static_cast<size_t>(u)), kBlockSize, 0, stream>>>(
        d_mean_keys.data(), d_xyz.data(), n, u, d_voxel_mean.data());
    checkCuda(cudaGetLastError(), "deterministicVoxelMeanKernel launch");

    DeviceBuffer<float> d_feature(static_cast<size_t>(n) * kFeatureInChannels);
    result.mean.resize(static_cast<size_t>(n) * kMeanInChannels);
    buildFeaturesKernel<<<gridFor(static_cast<size_t>(n)), kBlockSize, 0, stream>>>(
        d_points, d_voxel_mean.data(), result.inverse.data(), d_coords.data(), n,
        d_feature.data(), result.mean.data());
    checkCuda(cudaGetLastError(), "buildFeaturesKernel launch");

    DeviceBuffer<float> d_x(static_cast<size_t>(n) * kVfeHalfChannels);
    const unsigned int vfe_blocks = cappedBlocks(n);
    vfeLinearKernel<<<vfe_blocks, kBlockSize, 0, stream>>>(
        d_feature.data(), result.mean.data(), n, w.linear_weight, w.linear_bias,
        w.weight_linear_weight, w.weight_linear_bias, d_x.data());
    checkCuda(cudaGetLastError(), "vfeLinearKernel launch");

    DeviceBuffer<float> d_voxel_max(static_cast<size_t>(u) * kVfeHalfChannels);
    scatterMaxRows(d_x.data(), result.inverse.data(), n, u, kVfeHalfChannels,
                   d_voxel_max.data(), stream);

    result.point_features.resize(static_cast<size_t>(n) * kVfeChannels);
    const long long concat_total = static_cast<long long>(n) * kVfeChannels;
    concatVfeKernel<<<gridFor(static_cast<size_t>(concat_total)), kBlockSize, 0, stream>>>(
        d_x.data(), d_voxel_max.data(), result.inverse.data(), concat_total,
        result.point_features.data());
    checkCuda(cudaGetLastError(), "concatVfeKernel launch");

    // Local temporaries are freed when this function returns; ensure all queued
    // work using them has completed first.
    checkCuda(cudaStreamSynchronize(stream), "sync scale features");
    return result;
}

}  // namespace

bool preprocessPointCloud(const core::PointXYZI* points, int num_points,
                          const WeightStore& weights, PreprocessOutput& out,
                          cudaStream_t stream) {
    try {
        out.num_filtered = 0;
        out.full_coord.resize(0);
        for (int i = 0; i < 3; ++i) {
            out.scale_bxyz[i].resize(0);
        }
        out.occupancy.resize(kOccNumel);
        checkCuda(cudaMemsetAsync(out.occupancy.data(), 0, kOccNumel * sizeof(float),
                                  stream),
                  "zero occupancy");
        out.vfe.channels = kVfeChannels;
        out.vfe.num_voxels = 0;
        out.vfe.features.resize(0);
        out.vfe.coords.resize(0);

        if (num_points <= 0) {
            out.vfe.features.resize(0);
            out.vfe.coords.resize(0);
            checkCuda(cudaStreamSynchronize(stream), "sync empty input");
            return true;
        }
        if (points == nullptr) {
            checkCuda(cudaStreamSynchronize(stream), "sync null input");
            return false;
        }

        DeviceBuffer<float> d_raw(static_cast<size_t>(num_points) * 4);
        checkCuda(cudaMemcpyAsync(d_raw.data(), static_cast<const void*>(points),
                                  static_cast<size_t>(num_points) * sizeof(core::PointXYZI),
                                  cudaMemcpyHostToDevice, stream),
                  "copy input points");
        DeviceBuffer<int> d_filter_flags(static_cast<size_t>(num_points));
        DeviceBuffer<int> d_filter_offsets(static_cast<size_t>(num_points));
        filterFlagsKernel<<<gridFor(static_cast<size_t>(num_points)), kBlockSize, 0,
                            stream>>>(d_raw.data(), num_points, d_filter_flags.data());
        checkCuda(cudaGetLastError(), "filterFlagsKernel launch");
        thrust::device_ptr<int> flags_begin(d_filter_flags.data());
        thrust::device_ptr<int> offsets_begin(d_filter_offsets.data());
        thrust::inclusive_scan(thrust::cuda::par_nosync(StreamAllocator::current).on(stream), flags_begin,
                               flags_begin + num_points, offsets_begin);
        checkCuda(cudaGetLastError(), "filter prefix scan");

        DeviceBuffer<float> d_filtered(static_cast<size_t>(num_points) * 4);
        compactFilteredKernel<<<gridFor(static_cast<size_t>(num_points)), kBlockSize, 0,
                                stream>>>(d_raw.data(), d_filter_flags.data(),
                                          d_filter_offsets.data(), num_points,
                                          d_filtered.data());
        checkCuda(cudaGetLastError(), "compactFilteredKernel launch");

        int filtered_count = 0;
        checkCuda(cudaMemcpyAsync(&filtered_count, d_filter_offsets.data() + num_points - 1,
                                  sizeof(int), cudaMemcpyDeviceToHost, stream),
                  "copy filtered count");
        checkCuda(cudaStreamSynchronize(stream), "sync filtered count");

        if (filtered_count <= 0) {
            out.vfe.features.resize(0);
            out.vfe.coords.resize(0);
            return true;
        }
        const int m = filtered_count;

        const PreprocessWeightPtrs w = loadPreprocessWeights(weights);

        markOccupancyKernel<<<gridFor(static_cast<size_t>(m)), kBlockSize, 0, stream>>>(
            d_filtered.data(), m, out.occupancy.data());
        checkCuda(cudaGetLastError(), "markOccupancyKernel launch");

        // Upstream info[scale]['bxyz_indx'] for output scales 2/4/8:
        // sizes // scale = [128,128,16], [64,64,8], [32,32,4].
        const unsigned int aux_blocks = gridFor(static_cast<size_t>(m));
        for (int i = 0; i < 3; ++i) {
            out.scale_bxyz[i].resize(static_cast<size_t>(m) * 4);
        }
        buildScaleBxyzKernel<<<aux_blocks, kBlockSize, 0, stream>>>(
            d_filtered.data(), m, 128.0f, 128.0f, 16.0f, out.scale_bxyz[0].data());
        checkCuda(cudaGetLastError(), "buildScaleBxyzKernel scale2 launch");
        buildScaleBxyzKernel<<<aux_blocks, kBlockSize, 0, stream>>>(
            d_filtered.data(), m, 64.0f, 64.0f, 8.0f, out.scale_bxyz[1].data());
        checkCuda(cudaGetLastError(), "buildScaleBxyzKernel scale4 launch");
        buildScaleBxyzKernel<<<aux_blocks, kBlockSize, 0, stream>>>(
            d_filtered.data(), m, 32.0f, 32.0f, 4.0f, out.scale_bxyz[2].data());
        checkCuda(cudaGetLastError(), "buildScaleBxyzKernel scale8 launch");

        // Scale 0.5 uses sizes // 0.5 = [512, 512, 64]; scale 1 uses [256, 256, 32].
        ScaleResult scale05 =
            computeScaleFeatures(d_filtered.data(), m, 512.0f, 512.0f, 64.0f,
                                 w.scale05, stream);
        ScaleResult scale1 =
            computeScaleFeatures(d_filtered.data(), m, 256.0f, 256.0f, 32.0f,
                                 w.scale1, stream);
        // scale1.inverse maps each filtered point to its lexicographically
        // sorted unique scale-1 coord row, identical to upstream full_coord.
        out.full_coord.resize(static_cast<size_t>(m));
        checkCuda(cudaMemcpyAsync(out.full_coord.data(), scale1.inverse.data(),
                                  static_cast<size_t>(m) * sizeof(int),
                                  cudaMemcpyDeviceToDevice, stream),
                  "copy full_coord");

        DeviceBuffer<float> d_agg(static_cast<size_t>(m) * 32);
        const unsigned int agg_blocks = cappedBlocks(m);
        aggregateKernel<<<agg_blocks, kBlockSize, 0, stream>>>(
            scale05.point_features.data(), scale1.point_features.data(),
            scale1.mean.data(), m, w.agg_mean_weight, w.agg_mean_bias,
            w.agg_proj_weight, w.agg_proj_bias, w.agg_fusion_weight,
            w.agg_fusion_bias, d_agg.data());
        checkCuda(cudaGetLastError(), "aggregateKernel launch");

        const int num_voxels = scale1.num_unique;
        out.vfe.features.resize(static_cast<size_t>(num_voxels) * 32);
        scatterMaxRows(d_agg.data(), scale1.inverse.data(), m, num_voxels, 32,
                       out.vfe.features.data(), stream);
        out.vfe.coords.resize(static_cast<size_t>(num_voxels) * 3);
        checkCuda(cudaMemcpyAsync(out.vfe.coords.data(), scale1.unique_coords.data(),
                                  static_cast<size_t>(num_voxels) * 3 * sizeof(int),
                                  cudaMemcpyDeviceToDevice, stream),
                  "copy final coords");
        out.vfe.num_voxels = num_voxels;
        out.vfe.channels = kVfeChannels;
        out.num_filtered = m;

        checkCuda(cudaStreamSynchronize(stream), "sync final output");
        checkCuda(cudaGetLastError(), "preprocess final error");
        return true;
    } catch (const std::exception& e) {
        out.num_filtered = 0;
        out.full_coord.resize(0);
        for (int i = 0; i < 3; ++i) {
            out.scale_bxyz[i].resize(0);
        }
        out.vfe.num_voxels = 0;
        out.vfe.features.resize(0);
        out.vfe.coords.resize(0);
        std::fprintf(stderr, "[preprocessPointCloud] %s\n", e.what());
        return false;
    }
}

}  // namespace sscrs
