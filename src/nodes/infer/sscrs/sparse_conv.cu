#include "nodes/infer/sscrs/sparse_conv.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace sscrs {

namespace {

constexpr int kBlockThreads = 256;

// Output tile dimensions and input-channel tile for the implicit GEMM.
constexpr int kBM = 128;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kThreadsX = 16;  // columns groups
constexpr int kThreadsY = 16;  // row groups
constexpr int kTM = kBM / kThreadsY;  // 8 rows per thread
constexpr int kTN = kBN / kThreadsX;  // 4 cols per thread

static_assert(kThreadsX * kThreadsY == kBlockThreads, "thread layout mismatch");
static_assert(kBM % kThreadsY == 0 && kBN % kThreadsX == 0, "tile layout mismatch");
static_assert((kBM * kBK) % kBlockThreads == 0, "sA load mismatch");
static_assert((kBN * kBK) % kBlockThreads == 0, "sB load mismatch");

constexpr uint32_t kGridForbidden = 0x7fffffff;
constexpr uint32_t kGridForbiddenY = 0xffff;  // 65535

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void logError(const std::string& message) {
    std::fprintf(stderr, "[submanifoldConv3d] %s\n", message.c_str());
}

unsigned int gridFor(size_t n) {
    if (n == 0) {
        return 0;
    }
    return static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
}

// Lexicographic lower-bound search for (x, y, z) in coords [num, 3] sorted by
// (x, y, z). Returns the row index when the coordinate exists, otherwise -1.
__device__ __forceinline__ int findCoord(const int* __restrict__ coords, int num,
                                         long long x, long long y, long long z) {
    int lo = 0;
    int hi = num - 1;
    while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int* c = coords + static_cast<size_t>(mid) * 3;
        const long long cx = c[0];
        const long long cy = c[1];
        const long long cz = c[2];
        if (cx == x && cy == y && cz == z) {
            return mid;
        }
        bool less;
        if (cx != x) {
            less = cx < x;
        } else if (cy != y) {
            less = cy < y;
        } else {
            less = cz < z;
        }
        if (less) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return -1;
}

// Output layout is [offset][voxel] so the GEMM loads contiguous neighbor row
// indices for a tile of voxels.
__global__ void buildNeighborIndicesKernel(const int* __restrict__ coords,
                                           int num_voxels, int* __restrict__ nbr) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_voxels) * 27u;
    if (idx >= total) {
        return;
    }
    const int off = static_cast<int>(idx / static_cast<size_t>(num_voxels));
    const int m = static_cast<int>(idx - static_cast<size_t>(off) * num_voxels);
    const int kd = off / 9;
    const int rem = off - kd * 9;
    const int kh = rem / 3;
    const int kw = rem - kh * 3;
    const int* c = coords + static_cast<size_t>(m) * 3;
    const long long tx = static_cast<long long>(c[0]) + (kw - 1);
    const long long ty = static_cast<long long>(c[1]) + (kh - 1);
    const long long tz = static_cast<long long>(c[2]) + (kd - 1);
    nbr[idx] = findCoord(coords, num_voxels, tx, ty, tz);
}

// Implicit-GEMM submanifold convolution.
//   KERNEL_SIZE == 1: single offset, no neighbor table; out = A * B_fast with
//                     B_fast[ci, co] = weight[ci * out_channels + co].
//   KERNEL_SIZE == 3: sum over all 27 offsets, gathering neighbor features.
template <int KERNEL_SIZE>
__global__ __launch_bounds__(kBlockThreads)
void submanifoldConvKernel(const float* __restrict__ features,
                           const int* __restrict__ nbr,
                           const float* __restrict__ weight,
                           const float* __restrict__ bias, int num_voxels,
                           int in_channels, int out_channels, float* __restrict__ out) {
    constexpr int kNumOffsets = (KERNEL_SIZE == 1) ? 1 : 27;

    __shared__ float sA[kBM][kBK + 1];
    __shared__ float sB[kBN][kBK + 1];

    const int row_base = static_cast<int>(blockIdx.x) * kBM;
    const int col_base = static_cast<int>(blockIdx.y) * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % kThreadsX;
    const int ty = tid / kThreadsX;

    float acc[kTM][kTN];
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
#pragma unroll
        for (int c = 0; c < kTN; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (int off = 0; off < kNumOffsets; ++off) {
        for (int ci_base = 0; ci_base < in_channels; ci_base += kBK) {
            __syncthreads();

            // Load gathered input tile sA [BM, BK]. For k=3 each row is the
            // neighbor feature row for this offset (or zero when absent).
#pragma unroll
            for (int load = 0; load < (kBM * kBK) / kBlockThreads; ++load) {
                const int linear = tid + load * kBlockThreads;
                const int row_local = linear / kBK;
                const int col_local = linear - row_local * kBK;
                const int row = row_base + row_local;
                const int ci = ci_base + col_local;
                float value = 0.0f;
                if (row < num_voxels && ci < in_channels) {
                    int src = row;
                    if (KERNEL_SIZE == 3) {
                        src = nbr[static_cast<size_t>(off) * num_voxels + row];
                    }
                    if (src >= 0) {
                        value = features[static_cast<size_t>(src) * in_channels + ci];
                    }
                }
                sA[row_local][col_local] = value;
            }

            // Load weight tile sB [BN, BK].
            if (KERNEL_SIZE == 1) {
                // Read flat [ci, co] contiguously along co for coalescing, then
                // transpose into sB[co][ci].
#pragma unroll
                for (int load = 0; load < (kBN * kBK) / kBlockThreads; ++load) {
                    const int linear = tid + load * kBlockThreads;
                    const int col_local = linear % kBN;
                    const int row_local = linear / kBN;
                    const int co = col_base + col_local;
                    const int ci = ci_base + row_local;
                    float value = 0.0f;
                    if (co < out_channels && ci < in_channels) {
                        value = weight[static_cast<size_t>(ci) * out_channels + co];
                    }
                    sB[col_local][row_local] = value;
                }
            } else {
#pragma unroll
                for (int load = 0; load < (kBN * kBK) / kBlockThreads; ++load) {
                    const int linear = tid + load * kBlockThreads;
                    const int row_local = linear / kBK;
                    const int col_local = linear - row_local * kBK;
                    const int co = col_base + row_local;
                    const int ci = ci_base + col_local;
                    float value = 0.0f;
                    if (co < out_channels && ci < in_channels) {
                        const size_t base =
                            (static_cast<size_t>(co) * 27u + static_cast<size_t>(off)) *
                            in_channels;
                        value = weight[base + ci];
                    }
                    sB[row_local][col_local] = value;
                }
            }

            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < kBK; ++kk) {
                float a[kTM];
                float b[kTN];
#pragma unroll
                for (int r = 0; r < kTM; ++r) {
                    a[r] = sA[ty + r * kThreadsY][kk];
                }
#pragma unroll
                for (int c = 0; c < kTN; ++c) {
                    b[c] = sB[tx + c * kThreadsX][kk];
                }
#pragma unroll
                for (int r = 0; r < kTM; ++r) {
#pragma unroll
                    for (int c = 0; c < kTN; ++c) {
                        acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kTM; ++r) {
        const int row = row_base + ty + r * kThreadsY;
        if (row >= num_voxels) {
            continue;
        }
#pragma unroll
        for (int c = 0; c < kTN; ++c) {
            const int co = col_base + tx + c * kThreadsX;
            if (co >= out_channels) {
                continue;
            }
            float value = acc[r][c];
            if (bias != nullptr) {
                value += bias[co];
            }
            out[static_cast<size_t>(row) * out_channels + co] = value;
        }
    }
}

}  // namespace

bool submanifoldConv3d(const SparseFeaturesGpu& in, const float* d_weight,
                       const float* d_bias, int out_channels, int kernel_size,
                       SparseFeaturesGpu& out, cudaStream_t stream) {
    try {
        if (&in == &out) {
            logError("input and output must be distinct objects");
            return false;
        }
        if (out_channels <= 0) {
            logError("out_channels must be positive");
            return false;
        }
        if (kernel_size != 1 && kernel_size != 3) {
            logError("kernel_size must be 1 or 3, got " + std::to_string(kernel_size));
            return false;
        }
        if (in.num_voxels < 0) {
            logError("negative num_voxels");
            return false;
        }
        if (in.num_voxels == 0) {
            out.channels = out_channels;
            out.num_voxels = 0;
            out.features.resize(0);
            out.coords.resize(0);
            return true;
        }
        if (in.channels <= 0) {
            logError("in.channels must be positive");
            return false;
        }
        if (d_weight == nullptr || in.features.data() == nullptr ||
            in.coords.data() == nullptr) {
            logError("null weight or input buffer");
            return false;
        }

        const int num_voxels = in.num_voxels;
        const int in_channels = in.channels;
        const size_t m = static_cast<size_t>(num_voxels);
        if (in.features.size() < m * static_cast<size_t>(in_channels) ||
            in.coords.size() < m * 3u) {
            logError("input buffer smaller than num_voxels requires");
            return false;
        }

        const long long grid_x_ll =
            (static_cast<long long>(num_voxels) + kBM - 1) / kBM;
        const long long grid_y_ll =
            (static_cast<long long>(out_channels) + kBN - 1) / kBN;
        if (grid_x_ll <= 0 || grid_y_ll <= 0 ||
            static_cast<uint64_t>(grid_x_ll) > kGridForbidden ||
            static_cast<uint64_t>(grid_y_ll) > kGridForbiddenY) {
            logError("grid dimensions out of range");
            return false;
        }
        const int grid_x = static_cast<int>(grid_x_ll);
        const int grid_y = static_cast<int>(grid_y_ll);

        out.channels = out_channels;
        out.num_voxels = num_voxels;
        out.features.resize(m * static_cast<size_t>(out_channels));
        out.coords.resize(m * 3u);
        checkCuda(cudaMemcpyAsync(out.coords.data(), in.coords.data(),
                                  m * 3u * sizeof(int), cudaMemcpyDeviceToDevice, stream),
                  "copy coords");

        DeviceBuffer<int> d_nbr;
        if (kernel_size == 3) {
            d_nbr.resize(m * 27u);
            const size_t total = m * 27u;
            buildNeighborIndicesKernel<<<gridFor(total), kBlockThreads, 0, stream>>>(
                in.coords.data(), num_voxels, d_nbr.data());
            checkCuda(cudaGetLastError(), "buildNeighborIndicesKernel launch");
        }

        const dim3 grid(static_cast<unsigned int>(grid_x),
                        static_cast<unsigned int>(grid_y));
        if (kernel_size == 1) {
            submanifoldConvKernel<1><<<grid, kBlockThreads, 0, stream>>>(
                in.features.data(), nullptr, d_weight, d_bias, num_voxels, in_channels,
                out_channels, out.features.data());
        } else {
            submanifoldConvKernel<3><<<grid, kBlockThreads, 0, stream>>>(
                in.features.data(), d_nbr.data(), d_weight, d_bias, num_voxels,
                in_channels, out_channels, out.features.data());
        }
        checkCuda(cudaGetLastError(), "submanifoldConvKernel launch");

        // Synchronize so local neighbor storage can be freed safely and CUDA
        // errors are reported to the caller.
        checkCuda(cudaStreamSynchronize(stream), "sync");
        checkCuda(cudaGetLastError(), "final error");
        return true;
    } catch (const std::exception& e) {
        logError(e.what());
        return false;
    }
}

}  // namespace sscrs
