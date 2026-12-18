#pragma once

#include <cuda_runtime.h>

#include "nodes/infer/sscrs/device_buffer.hpp"
#include "nodes/infer/sscrs/sparse_ops.hpp"
#include "nodes/infer/sscrs/weights.hpp"

namespace sscrs {

struct SemanticInputs {
    const SparseFeaturesGpu* vfe = nullptr;
    const int* d_full_coord = nullptr;  // [num_points] point -> vfe row
    // Scales 2, 4, 8: [num_points * 4] int32 raw [b, x, y, z] per point.
    const int* d_scale_bxyz[3] = {nullptr, nullptr, nullptr};
    int num_points = 0;
};

struct SemanticOutputs {
    DeviceBuffer<float> bev_dense;   // [1, 32, 256, 256] contiguous
    DeviceBuffer<float> sem_bev[3];  // [1, 64, 128, 128], [1, 128, 64, 64], [1, 256, 32, 32]
};

// Reproduces upstream SSC-RS SemanticBranch (SFE/BasicBlock + SGFE, no RWKV) for
// a single frame (batch size 1). `in.vfe` must carry sorted unique (x, y, z)
// coordinates. `in.d_full_coord` and `in.d_scale_bxyz[0..2]` are per-point
// device arrays as produced by preprocessPointCloud. Outputs are dense
// contiguous [1, C, H, W] buffers. Empty input (num_points == 0 or
// vfe.num_voxels == 0) yields zero-filled outputs of the documented sizes.
// Validates all required `sem_branch.*` weight keys/shapes up front; missing or
// malformed weights log an error and return false.
bool semanticBranchForward(const SemanticInputs& in, const WeightStore& weights,
                           SemanticOutputs& out, cudaStream_t stream = 0);

namespace detail {

// Host-only validation of the `sem_branch.*` weight tensors used by
// semanticBranchForward. Logs the first missing/mismatched key and returns false.
bool validateSemanticBranchWeights(const WeightStore& weights);

}  // namespace detail

}  // namespace sscrs
