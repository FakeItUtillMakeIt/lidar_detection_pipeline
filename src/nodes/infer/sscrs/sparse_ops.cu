#include "nodes/infer/sscrs/sparse_ops.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace sscrs {

namespace {

constexpr int kBlockSize = 256;

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ bool lexLess(const int* a, const int* b) {
    if (a[0] != b[0]) {
        return a[0] < b[0];
    }
    if (a[1] != b[1]) {
        return a[1] < b[1];
    }
    return a[2] < b[2];
}

__device__ __forceinline__ bool lexEqual(const int* a, const int* b) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

__global__ void computeRankKernel(const int* coords, int num, int* sorted_coords,
                                  int* sorted_idx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    const int* ci = coords + static_cast<size_t>(i) * 3;
    int rank = 0;
    for (int j = 0; j < num; ++j) {
        const int* cj = coords + static_cast<size_t>(j) * 3;
        if (lexLess(cj, ci) || (lexEqual(cj, ci) && j < i)) {
            ++rank;
        }
    }
    int* dst = sorted_coords + static_cast<size_t>(rank) * 3;
    dst[0] = ci[0];
    dst[1] = ci[1];
    dst[2] = ci[2];
    sorted_idx[rank] = i;
}

__global__ void dedupSortedCoordsKernel(const int* sorted_coords, const int* sorted_idx,
                                        int num, int* unique_coords, int* inverse,
                                        int* out_num) {
    int count = 0;
    for (int p = 0; p < num; ++p) {
        const int* cur = sorted_coords + static_cast<size_t>(p) * 3;
        const bool is_new =
            (p == 0) || !lexEqual(cur, sorted_coords + static_cast<size_t>(p - 1) * 3);
        if (is_new) {
            int* dst = unique_coords + static_cast<size_t>(count) * 3;
            dst[0] = cur[0];
            dst[1] = cur[1];
            dst[2] = cur[2];
            ++count;
        }
        inverse[sorted_idx[p]] = count - 1;
    }
    *out_num = count;
}

__global__ void fillNegInfKernel(float* dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __int_as_float(static_cast<int>(0xff800000u));
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* address, float value) {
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

__global__ void scatterMaxRowsKernel(const float* src, const int* idx, int num_src,
                                     int num_dst, int channels, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(num_src) * channels;
    if (i >= total) {
        return;
    }
    const int row = i / channels;
    const int c = i - row * channels;
    const int dst_row = idx[row];
    if (dst_row < 0 || dst_row >= num_dst) {
        return;
    }
    atomicMaxFloat(dst + static_cast<size_t>(dst_row) * channels + c, src[i]);
}

__global__ void scatterMeanAccumKernel(const float* src, const int* idx, int num_src,
                                       int num_dst, int channels, float* dst, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(num_src) * channels;
    if (i >= total) {
        return;
    }
    const int row = i / channels;
    const int c = i - row * channels;
    const int dst_row = idx[row];
    if (dst_row < 0 || dst_row >= num_dst) {
        return;
    }
    atomicAdd(dst + static_cast<size_t>(dst_row) * channels + c, src[i]);
    if (c == 0) {
        atomicAdd(counts + dst_row, 1);
    }
}

__global__ void scatterMeanFinalizeKernel(float* dst, const int* counts, int num_dst,
                                          int channels) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_dst) * channels;
    if (i >= total) {
        return;
    }
    const int row = static_cast<int>(i / channels);
    const int count = counts[row];
    dst[i] = (count > 0) ? (dst[i] / static_cast<float>(count)) : 0.0f;
}

__global__ void gatherRowsKernel(const float* src, const int* idx, int num_rows,
                                 int channels, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(num_rows) * channels;
    if (i >= total) {
        return;
    }
    const int row = i / channels;
    const int c = i - row * channels;
    const int src_row = idx[row];
    if (src_row < 0) {
        return;
    }
    dst[i] = src[static_cast<size_t>(src_row) * channels + c];
}

unsigned int gridFor(size_t n) {
    return static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
}

}  // namespace

void uniqueCoords(const int* d_coords, int num, int* d_sorted_coords, int* d_out_num,
                  int* d_inverse, cudaStream_t stream) {
    if (d_out_num == nullptr) {
        throw std::invalid_argument("uniqueCoords: d_out_num must not be null");
    }
    if (num <= 0) {
        checkCuda(cudaMemsetAsync(d_out_num, 0, sizeof(int), stream),
                  "uniqueCoords memset out_num");
        return;
    }
    if (d_coords == nullptr || d_sorted_coords == nullptr || d_inverse == nullptr) {
        throw std::invalid_argument("uniqueCoords: output/input pointers must not be null");
    }

    DeviceBuffer<int> sorted_coords(static_cast<size_t>(num) * 3);
    DeviceBuffer<int> sorted_idx(static_cast<size_t>(num));

    computeRankKernel<<<gridFor(num), kBlockSize, 0, stream>>>(
        d_coords, num, sorted_coords.data(), sorted_idx.data());
    checkCuda(cudaGetLastError(), "uniqueCoords computeRank launch");

    dedupSortedCoordsKernel<<<1, 1, 0, stream>>>(
        sorted_coords.data(), sorted_idx.data(), num, d_sorted_coords, d_inverse,
        d_out_num);
    checkCuda(cudaGetLastError(), "uniqueCoords dedup launch");
}

void scatterMaxRows(const float* d_src, const int* d_idx, int num_src, int num_dst,
                    int channels, float* d_dst, cudaStream_t stream) {
    if (num_dst <= 0 || channels <= 0) {
        return;
    }
    if (d_dst == nullptr) {
        throw std::invalid_argument("scatterMaxRows: d_dst must not be null");
    }
    const size_t total_dst = static_cast<size_t>(num_dst) * channels;
    fillNegInfKernel<<<gridFor(total_dst), kBlockSize, 0, stream>>>(d_dst, total_dst);
    checkCuda(cudaGetLastError(), "scatterMaxRows fill launch");

    if (num_src <= 0) {
        return;
    }
    if (d_src == nullptr || d_idx == nullptr) {
        throw std::invalid_argument("scatterMaxRows: src/idx must not be null");
    }
    const size_t total_src = static_cast<size_t>(num_src) * channels;
    scatterMaxRowsKernel<<<gridFor(total_src), kBlockSize, 0, stream>>>(
        d_src, d_idx, num_src, num_dst, channels, d_dst);
    checkCuda(cudaGetLastError(), "scatterMaxRows scatter launch");
}

void scatterMeanRows(const float* d_src, const int* d_idx, int num_src, int num_dst,
                     int channels, float* d_dst, cudaStream_t stream) {
    if (num_dst <= 0 || channels <= 0) {
        return;
    }
    if (d_dst == nullptr) {
        throw std::invalid_argument("scatterMeanRows: d_dst must not be null");
    }
    const size_t total_dst = static_cast<size_t>(num_dst) * channels;
    checkCuda(cudaMemsetAsync(d_dst, 0, total_dst * sizeof(float), stream),
              "scatterMeanRows memset dst");

    DeviceBuffer<int> counts(static_cast<size_t>(num_dst));
    checkCuda(cudaMemsetAsync(counts.data(), 0, static_cast<size_t>(num_dst) * sizeof(int),
                              stream),
              "scatterMeanRows memset counts");

    if (num_src > 0) {
        if (d_src == nullptr || d_idx == nullptr) {
            throw std::invalid_argument("scatterMeanRows: src/idx must not be null");
        }
        const size_t total_src = static_cast<size_t>(num_src) * channels;
        scatterMeanAccumKernel<<<gridFor(total_src), kBlockSize, 0, stream>>>(
            d_src, d_idx, num_src, num_dst, channels, d_dst, counts.data());
        checkCuda(cudaGetLastError(), "scatterMeanRows accum launch");
    }

    scatterMeanFinalizeKernel<<<gridFor(total_dst), kBlockSize, 0, stream>>>(
        d_dst, counts.data(), num_dst, channels);
    checkCuda(cudaGetLastError(), "scatterMeanRows finalize launch");
}

void gatherRows(const float* d_src, const int* d_idx, int num_rows, int channels,
                float* d_dst, cudaStream_t stream) {
    if (num_rows <= 0 || channels <= 0) {
        return;
    }
    if (d_src == nullptr || d_idx == nullptr || d_dst == nullptr) {
        throw std::invalid_argument("gatherRows: pointers must not be null");
    }
    const size_t total = static_cast<size_t>(num_rows) * channels;
    gatherRowsKernel<<<gridFor(total), kBlockSize, 0, stream>>>(d_src, d_idx, num_rows,
                                                                 channels, d_dst);
    checkCuda(cudaGetLastError(), "gatherRows launch");
}

}  // namespace sscrs
