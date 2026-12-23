#include "sparse_ops.hpp"

#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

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

// One coordinate row plus its original input index. Sorting a single struct array
// keeps the full 32-bit signed coordinates intact (no packed-key bit overflow) and
// carries the payload index through the sort.
struct CoordEntry {
    int x;
    int y;
    int z;
    int idx;
};

struct CoordLess {
    __host__ __device__ bool operator()(const CoordEntry& a, const CoordEntry& b) const {
        if (a.x != b.x) {
            return a.x < b.x;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        if (a.z != b.z) {
            return a.z < b.z;
        }
        // Stable tie-break by input index (matches previous rank semantics).
        return a.idx < b.idx;
    }
};

__global__ void packCoordsKernel(const int* coords, int num, CoordEntry* entries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    const int* c = coords + static_cast<size_t>(i) * 3;
    entries[i] = CoordEntry{c[0], c[1], c[2], i};
}

__global__ void markUniqueFlagsKernel(const CoordEntry* sorted, int num, int* flags) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num) {
        return;
    }
    bool is_new = (p == 0);
    if (!is_new) {
        const CoordEntry& cur = sorted[p];
        const CoordEntry& prev = sorted[p - 1];
        is_new = (cur.x != prev.x || cur.y != prev.y || cur.z != prev.z);
    }
    flags[p] = is_new ? 1 : 0;
}

__global__ void compactUniqueCoordsKernel(const CoordEntry* sorted, const int* flags,
                                          const int* group_ids, int num,
                                          int* unique_coords, int* inverse,
                                          int* out_num) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num) {
        return;
    }
    const CoordEntry& e = sorted[p];
    // group_ids[p] is the inclusive prefix sum of new-group flags, so it is
    // 1-based; subtracting one yields the unique-row index for every duplicate.
    const int unique_idx = group_ids[p] - 1;
    if (flags[p]) {
        int* dst = unique_coords + static_cast<size_t>(unique_idx) * 3;
        dst[0] = e.x;
        dst[1] = e.y;
        dst[2] = e.z;
    }
    inverse[e.idx] = unique_idx;
    if (p == num - 1) {
        *out_num = group_ids[p];
    }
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

struct MeanEntry {
    int dst;
    int src;
};

struct MeanEntryLess {
    __host__ __device__ bool operator()(const MeanEntry& a, const MeanEntry& b) const {
        if (a.dst != b.dst) {
            return a.dst < b.dst;
        }
        return a.src < b.src;
    }
};

__global__ void packMeanEntriesKernel(const int* idx, int num_src, MeanEntry* entries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_src) {
        return;
    }
    entries[i] = MeanEntry{idx[i], i};
}

// Each thread owns one (dst row, channel) and sums matching rows sequentially in
// ascending source-row order, making the result bitwise deterministic (unlike
// atomicAdd accumulation whose order depends on thread scheduling).
__global__ void scatterMeanSortedKernel(const float* src, const MeanEntry* entries,
                                        int num_src, int num_dst, int channels,
                                        float* dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_dst) * channels;
    if (i >= total) {
        return;
    }
    const int row = static_cast<int>(i / channels);
    const int c = static_cast<int>(i % channels);

    int lo = 0;
    int hi = num_src;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (entries[mid].dst < row) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int start = lo;
    hi = num_src;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (entries[mid].dst <= row) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int end = lo;
    if (start == end) {
        dst[i] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int p = start; p < end; ++p) {
        sum += src[static_cast<size_t>(entries[p].src) * channels + c];
    }
    dst[i] = sum / static_cast<float>(end - start);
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

    DeviceBuffer<CoordEntry> entries(static_cast<size_t>(num));
    DeviceBuffer<int> flags(static_cast<size_t>(num));
    DeviceBuffer<int> group_ids(static_cast<size_t>(num));

    const unsigned int grid = gridFor(num);
    packCoordsKernel<<<grid, kBlockSize, 0, stream>>>(d_coords, num, entries.data());
    checkCuda(cudaGetLastError(), "uniqueCoords pack launch");

    thrust::device_ptr<CoordEntry> entries_begin(entries.data());
    thrust::sort(thrust::cuda::par_nosync(StreamAllocator::current).on(stream), entries_begin, entries_begin + num,
                 CoordLess());
    checkCuda(cudaGetLastError(), "uniqueCoords sort");

    markUniqueFlagsKernel<<<grid, kBlockSize, 0, stream>>>(entries.data(), num,
                                                           flags.data());
    checkCuda(cudaGetLastError(), "uniqueCoords mark flags launch");

    thrust::device_ptr<int> flags_begin(flags.data());
    thrust::device_ptr<int> group_ids_begin(group_ids.data());
    thrust::inclusive_scan(thrust::cuda::par_nosync(StreamAllocator::current).on(stream), flags_begin, flags_begin + num,
                           group_ids_begin);
    checkCuda(cudaGetLastError(), "uniqueCoords scan");

    compactUniqueCoordsKernel<<<grid, kBlockSize, 0, stream>>>(
        entries.data(), flags.data(), group_ids.data(), num, d_sorted_coords, d_inverse,
        d_out_num);
    checkCuda(cudaGetLastError(), "uniqueCoords compact launch");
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
    if (num_src <= 0) {
        checkCuda(cudaMemsetAsync(d_dst, 0, total_dst * sizeof(float), stream),
                  "scatterMeanRows memset dst");
        return;
    }
    if (d_src == nullptr || d_idx == nullptr) {
        throw std::invalid_argument("scatterMeanRows: src/idx must not be null");
    }

    DeviceBuffer<MeanEntry> entries(static_cast<size_t>(num_src));
    packMeanEntriesKernel<<<gridFor(num_src), kBlockSize, 0, stream>>>(
        d_idx, num_src, entries.data());
    checkCuda(cudaGetLastError(), "scatterMeanRows pack launch");

    thrust::device_ptr<MeanEntry> entries_begin(entries.data());
    thrust::sort(thrust::cuda::par_nosync(StreamAllocator::current).on(stream), entries_begin, entries_begin + num_src,
                 MeanEntryLess());
    checkCuda(cudaGetLastError(), "scatterMeanRows sort");

    scatterMeanSortedKernel<<<gridFor(total_dst), kBlockSize, 0, stream>>>(
        d_src, entries.data(), num_src, num_dst, channels, d_dst);
    checkCuda(cudaGetLastError(), "scatterMeanRows reduce launch");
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
