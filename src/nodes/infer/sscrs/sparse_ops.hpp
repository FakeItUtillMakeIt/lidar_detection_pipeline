#pragma once

#include <cuda_runtime.h>

#include "nodes/infer/sscrs/device_buffer.hpp"

namespace sscrs {

struct SparseFeaturesGpu {
    int channels = 0;
    int num_voxels = 0;
    DeviceBuffer<float> features;
    DeviceBuffer<int> coords;
};

// Sorts coords (num rows of 3 ints) lexicographically by (x, y, z) and writes
// the unique rows to d_sorted_coords in sorted order, the number of unique rows
// to d_out_num, and for each input row i its unique-row index to d_inverse[i].
void uniqueCoords(const int* d_coords, int num, int* d_sorted_coords, int* d_out_num,
                  int* d_inverse, cudaStream_t stream = 0);

// Reduces d_src [num_src, channels] into d_dst [num_dst, channels] by d_idx using
// max, initializing empty destinations to -inf.
void scatterMaxRows(const float* d_src, const int* d_idx, int num_src, int num_dst,
                    int channels, float* d_dst, cudaStream_t stream = 0);

// Reduces d_src [num_src, channels] into d_dst [num_dst, channels] by d_idx using
// mean over counts, with empty destinations set to 0.
void scatterMeanRows(const float* d_src, const int* d_idx, int num_src, int num_dst,
                     int channels, float* d_dst, cudaStream_t stream = 0);

// Copies rows from d_src by d_idx: d_dst[i, :] = d_src[d_idx[i], :].
void gatherRows(const float* d_src, const int* d_idx, int num_rows, int channels,
                float* d_dst, cudaStream_t stream = 0);

}  // namespace sscrs
