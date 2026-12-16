#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sscrs {

namespace {

constexpr int kX = 256;
constexpr int kY = 256;
constexpr int kZ = 32;
constexpr size_t kSpatialNumel =
    static_cast<size_t>(kX) * kY * kZ;
constexpr int kBlockSize = 256;
constexpr int kNumClasses = 20;

// occupancy source is x,y,z C-order: (x*256 + y)*32 + z, values 0/1.
// DenseHead expects [1,1,32,256,256] z,y,x layout values 0/1.
__global__ void occupancyToDenseKernel(const float* __restrict__ occupancy_xyz,
                                       float* __restrict__ dense_zyx) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= kSpatialNumel) {
        return;
    }
    const int x = static_cast<int>(idx / (static_cast<size_t>(kY) * kZ));
    const size_t rem = idx % (static_cast<size_t>(kY) * kZ);
    const int y = static_cast<int>(rem / kZ);
    const int z = static_cast<int>(rem % kZ);
    const size_t dense_idx =
        (static_cast<size_t>(z) * kY + static_cast<size_t>(y)) * kX +
        static_cast<size_t>(x);
    dense_zyx[dense_idx] = occupancy_xyz[idx];
}

// One thread per spatial voxel. Logits layout: [1,20,256,256,32] contiguous,
// so class c for spatial voxel s is logits[c * kSpatialNumel + s].
__global__ void argmaxKernel(const float* __restrict__ logits,
                             uint8_t* __restrict__ classes) {
    const size_t s =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= kSpatialNumel) {
        return;
    }
    float best_val = logits[s];
    int best_class = 0;
    for (int c = 1; c < kNumClasses; ++c) {
        const float val =
            logits[static_cast<size_t>(c) * kSpatialNumel + s];
        if (!isfinite(val)) {
            continue;
        }
        if (val > best_val) {
            best_val = val;
            best_class = c;
        }
    }
    classes[s] = static_cast<uint8_t>(best_class);
}

}  // namespace

cudaError_t launchOccupancyToDenseKernel(const float* occupancy_xyz,
                                         float* dense_zyx,
                                         cudaStream_t stream) {
    if (occupancy_xyz == nullptr || dense_zyx == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (kSpatialNumel + kBlockSize - 1) / kBlockSize);
    occupancyToDenseKernel<<<blocks, kBlockSize, 0, stream>>>(occupancy_xyz,
                                                              dense_zyx);
    return cudaGetLastError();
}

cudaError_t launchArgmaxKernel(const float* logits, uint8_t* classes,
                               cudaStream_t stream) {
    if (logits == nullptr || classes == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (kSpatialNumel + kBlockSize - 1) / kBlockSize);
    argmaxKernel<<<blocks, kBlockSize, 0, stream>>>(logits, classes);
    return cudaGetLastError();
}

}  // namespace sscrs
