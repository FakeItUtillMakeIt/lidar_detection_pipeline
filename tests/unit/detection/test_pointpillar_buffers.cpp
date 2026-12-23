#include "nodes/perception/detection/pointpillar/lidar-postprocess.hpp"
#include "nodes/perception/detection/pointpillar/lidar-voxelization.hpp"
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <vector>

namespace {
using namespace pointpillar::lidar;

TEST(PointPillars, SparsePassClearsPriorCoordinatesAndFeatures) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
    VoxelizationParameter p{{0, 0, 0}, {8, 8, 1}, {1, 1, 1}, {8, 8, 1}, 4, 32, 32, 4};
    auto voxels = create_voxelization(p);
    ASSERT_TRUE(voxels);
    const float host[] = {1, 1, .5f, 1, 2, 2, .5f, 1, 3, 3, .5f, 1, 4, 4, .5f, 1, 5, 5, .5f, 1};
    float* points = nullptr;
    ASSERT_EQ(cudaMalloc(&points, sizeof(host)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(points, host, sizeof(host), cudaMemcpyHostToDevice), cudaSuccess);
    // More nonempty pillars than capacity, then only one pillar.
    voxels->forward(points, 5);
    unsigned count = 0;
    ASSERT_EQ(cudaMemcpy(&count, voxels->params(), sizeof(count), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(count, 4u);
    voxels->forward(points, 1);
    std::vector<unsigned> coords(4 * 4);
    std::vector<unsigned short> data(4 * 32 * 10);
    ASSERT_EQ(cudaMemcpy(coords.data(), voxels->coords(), coords.size() * sizeof(unsigned),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(data.data(), voxels->features(), data.size() * sizeof(unsigned short),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(coords[2], 1u);
    EXPECT_EQ(coords[3], 1u);
    EXPECT_NE(data[0], 0);
    EXPECT_TRUE(std::all_of(coords.begin() + 4, coords.end(), [](auto x) { return !x; }));
    EXPECT_TRUE(std::all_of(data.begin() + 320, data.end(), [](auto x) { return !x; }));
    EXPECT_EQ(cudaFree(points), cudaSuccess);
}

TEST(PointPillars, NmsMaskHandlesChangingRowStridesAndEmptyFrames) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
    PostProcessParameter p;
    p.feature_size = {33, 32};
    p.min_range = {0, 0, 0};
    p.max_range = {320, 310, 1};
    auto post = create_postprocess(p);
    ASSERT_TRUE(post);
    // Two overlapping anchors at each location, ten metres between locations.
    const int anchors = p.feature_size.x * p.feature_size.y * p.num_anchors;
    float* input = nullptr;
    const auto bytes = anchors * 12 * sizeof(float);
    ASSERT_EQ(cudaMalloc(&input, bytes), cudaSuccess);
    std::vector<float> values(anchors * 12);
    for (int cells : {1, 1056, 33, 0, 32}) {
        std::fill_n(values.begin(), anchors * 3, -20.f);
        for (int i = 0; i < cells; ++i) {
            values[i * 18] = 10;
            values[i * 18 + 3] = 8;
        }
        ASSERT_EQ(cudaMemcpy(input, values.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        post->forward(input, input + anchors * 3, input + anchors * 10, nullptr);
        EXPECT_EQ(post->bndBoxVec().size(), size_t(cells));
    }
    EXPECT_EQ(cudaFree(input), cudaSuccess);
}
} // namespace
