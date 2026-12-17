#pragma once

#include <cuda_runtime.h>

#include "nodes/infer/sscrs/sparse_ops.hpp"

namespace sscrs {

// Submanifold 3D sparse convolution (spconv2 SubMConv3d semantics).
//
// Input features are [in.num_voxels, in.channels]; input coords are sorted unique
// lexicographic (x, y, z) rows [in.num_voxels, 3]. The output has the same
// coordinates in the same order as the input, with channels == out_channels.
// Output at an occupied coordinate sums over the k x k x k neighborhood; missing
// neighbors contribute zero. d_weight uses canonical KRSC layout
// [out_channels, kD, kH, kW, in.channels] with kD <- z, kH <- y, kW <- x.
// For kernel_size == 1 this computes the standard 1x1x1 cross-correlation
// out[m, o] = sum_c features[m, c] * weight[o * in_channels + c] (+ bias[o]),
// i.e. features @ weight.reshape(out_channels, in_channels).T. d_bias is
// optional (may be nullptr).
//
// Returns false on invalid arguments or CUDA errors (logged to stderr). For
// empty input (in.num_voxels == 0) sets out.channels = out_channels,
// out.num_voxels = 0 and returns true without launching kernels.
bool submanifoldConv3d(const SparseFeaturesGpu& in, const float* d_weight,
                       const float* d_bias, int out_channels, int kernel_size,
                       SparseFeaturesGpu& out, cudaStream_t stream = 0);

}  // namespace sscrs
