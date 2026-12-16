#pragma once

#include <cuda_runtime.h>

#include "lidar_core/core/packet.h"
#include "nodes/infer/sscrs/device_buffer.hpp"
#include "nodes/infer/sscrs/sparse_ops.hpp"
#include "nodes/infer/sscrs/weights.hpp"

namespace sscrs {

// The brief/spec signature spells the point type as core::PointXYZI; expose the
// project's lidar_core::core namespace under that short name inside sscrs.
namespace core = ::lidar_core::core;

struct PreprocessOutput {
    DeviceBuffer<float> occupancy;  // 256*256*32, x,y,z C-order (index=(x*256+y)*32+z), 0/1
    SparseFeaturesGpu vfe;          // channels=32, coords lexicographically sorted (x,y,z)
    int num_filtered = 0;
    DeviceBuffer<int> full_coord;      // size num_filtered: point -> vfe row (sorted coord_ind)
    DeviceBuffer<int> scale_bxyz[3];   // scales 2,4,8: size num_filtered*4, columns [b,x,y,z]
};

// Host point cloud in -> GPU filtering/voxelization + multi-scale VFE preprocessing.
// Accepts core::PointXYZI (x,y,z,intensity) points, filters non-finite and
// out-of-LIMS points, and writes occupancy plus target-scale (1.0) VFE features.
// Synchronizes stream before returning so output buffers are ready to use.
bool preprocessPointCloud(const core::PointXYZI* points, int num_points,
                          const WeightStore& weights, PreprocessOutput& out,
                          cudaStream_t stream = 0);

}  // namespace sscrs
