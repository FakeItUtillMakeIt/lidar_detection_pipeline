#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "fixture_io.hpp"
#include "nodes/infer/sscrs/device_buffer.hpp"
#include "nodes/infer/sscrs/sparse_ops.hpp"

namespace {

constexpr const char* kSparseOpsFixtureDir = "op_sparse_ops";

}  // namespace

TEST(SparseOps, UniqueCoordsMatchesReference) {
    const std::string dir = kSparseOpsFixtureDir;
    const std::vector<int32_t> coords = readIntBin(fixturePath(dir + "/coords.bin"));
    const std::vector<int32_t> unique_coords =
        readIntBin(fixturePath(dir + "/unique_coords.bin"));
    const std::vector<int32_t> unique_inverse =
        readIntBin(fixturePath(dir + "/unique_inverse.bin"));

    ASSERT_FALSE(coords.empty());
    ASSERT_EQ(coords.size() % 3, 0u);
    ASSERT_EQ(unique_coords.size() % 3, 0u);

    const int num = static_cast<int>(coords.size() / 3);
    const int num_unique = static_cast<int>(unique_coords.size() / 3);

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<int> d_sorted(unique_coords.size());
    sscrs::DeviceBuffer<int> d_inverse(num);
    sscrs::DeviceBuffer<int> d_out_num(1);
    d_coords.copyFromHost(coords.data(), coords.size());

    sscrs::uniqueCoords(d_coords.data(), num, d_sorted.data(), d_out_num.data(),
                        d_inverse.data());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    int out_num = -1;
    d_out_num.copyToHost(&out_num, 1);
    EXPECT_EQ(out_num, num_unique);

    std::vector<int32_t> host_sorted(unique_coords.size(), 0);
    std::vector<int32_t> host_inverse(unique_inverse.size(), 0);
    d_sorted.copyToHost(host_sorted.data(), host_sorted.size());
    d_inverse.copyToHost(host_inverse.data(), host_inverse.size());
    EXPECT_EQ(host_sorted, unique_coords);
    EXPECT_EQ(host_inverse, unique_inverse);
}

TEST(SparseOps, ScatterMaxMeanMatchReference) {
    const std::string dir = kSparseOpsFixtureDir;
    const std::vector<int32_t> idx = readIntBin(fixturePath(dir + "/idx.bin"));
    const std::vector<float> src = readFloatBin(fixturePath(dir + "/src.bin"));
    const std::vector<float> max_ref = readFloatBin(fixturePath(dir + "/max.bin"));
    const std::vector<float> mean_ref = readFloatBin(fixturePath(dir + "/mean.bin"));

    ASSERT_FALSE(idx.empty());
    ASSERT_EQ(src.size(), idx.size() * 8u);

    const int num_src = static_cast<int>(idx.size());
    const int channels = 8;
    const int num_dst = static_cast<int>(max_ref.size() / channels);
    ASSERT_EQ(max_ref.size(), mean_ref.size());

    sscrs::DeviceBuffer<float> d_src(src.size());
    sscrs::DeviceBuffer<int> d_idx(idx.size());
    sscrs::DeviceBuffer<float> d_max(max_ref.size());
    sscrs::DeviceBuffer<float> d_mean(mean_ref.size());
    d_src.copyFromHost(src.data(), src.size());
    d_idx.copyFromHost(idx.data(), idx.size());

    sscrs::scatterMaxRows(d_src.data(), d_idx.data(), num_src, num_dst, channels,
                          d_max.data());
    sscrs::scatterMeanRows(d_src.data(), d_idx.data(), num_src, num_dst, channels,
                           d_mean.data());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> host_max(max_ref.size(), 0.0f);
    std::vector<float> host_mean(mean_ref.size(), 0.0f);
    d_max.copyToHost(host_max.data(), host_max.size());
    d_mean.copyToHost(host_mean.data(), host_mean.size());

    EXPECT_LE(maxAbsDiff(host_max, max_ref), 1e-4f);
    EXPECT_LE(maxAbsDiff(host_mean, mean_ref), 1e-4f);
}

TEST(SparseOps, GatherRowsMatchesReference) {
    const std::string dir = kSparseOpsFixtureDir;
    const std::vector<int32_t> idx = readIntBin(fixturePath(dir + "/idx.bin"));
    const std::vector<float> src = readFloatBin(fixturePath(dir + "/src.bin"));
    const std::vector<float> gather_ref = readFloatBin(fixturePath(dir + "/gather.bin"));

    ASSERT_FALSE(idx.empty());
    const int channels = 8;
    const int num_rows = static_cast<int>(idx.size());
    ASSERT_EQ(src.size(), static_cast<size_t>(num_rows) * channels);
    ASSERT_EQ(gather_ref.size(), src.size());

    sscrs::DeviceBuffer<float> d_src(src.size());
    sscrs::DeviceBuffer<int> d_idx(idx.size());
    sscrs::DeviceBuffer<float> d_dst(gather_ref.size());
    d_src.copyFromHost(src.data(), src.size());
    d_idx.copyFromHost(idx.data(), idx.size());

    sscrs::gatherRows(d_src.data(), d_idx.data(), num_rows, channels, d_dst.data());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> host_dst(gather_ref.size(), 0.0f);
    d_dst.copyToHost(host_dst.data(), host_dst.size());
    EXPECT_LE(maxAbsDiff(host_dst, gather_ref), 1e-6f);
}

TEST(SparseOps, EmptyInputIsSafe) {
    sscrs::DeviceBuffer<int> d_out_num(1);
    const int sentinel = 12345;
    d_out_num.copyFromHost(&sentinel, 1);
    sscrs::uniqueCoords(nullptr, 0, nullptr, d_out_num.data(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    int out_num = -1;
    d_out_num.copyToHost(&out_num, 1);
    EXPECT_EQ(out_num, 0);

    const int num_dst = 2;
    const int channels = 3;
    const size_t dst_elems = static_cast<size_t>(num_dst) * channels;
    sscrs::DeviceBuffer<float> d_max(dst_elems);
    sscrs::DeviceBuffer<float> d_mean(dst_elems);
    const std::vector<float> init(dst_elems, 7.0f);
    d_max.copyFromHost(init.data(), init.size());
    d_mean.copyFromHost(init.data(), init.size());

    sscrs::scatterMaxRows(nullptr, nullptr, 0, num_dst, channels, d_max.data());
    sscrs::scatterMeanRows(nullptr, nullptr, 0, num_dst, channels, d_mean.data());
    sscrs::gatherRows(nullptr, nullptr, 0, channels, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> host_max(dst_elems, 0.0f);
    std::vector<float> host_mean(dst_elems, 0.0f);
    d_max.copyToHost(host_max.data(), host_max.size());
    d_mean.copyToHost(host_mean.data(), host_mean.size());
    for (size_t i = 0; i < dst_elems; ++i) {
        EXPECT_TRUE(std::isinf(host_max[i]) && host_max[i] < 0.0f)
            << "dst[" << i << "] = " << host_max[i];
        EXPECT_EQ(host_mean[i], 0.0f);
    }

    // Scatter with empty destination is also a safe no-op.
    sscrs::scatterMaxRows(nullptr, nullptr, 0, 0, channels, nullptr);
    sscrs::scatterMeanRows(nullptr, nullptr, 0, 0, channels, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(SparseOps, DeviceBufferCopyRoundTripAndZeroSize) {
    sscrs::DeviceBuffer<float> empty;
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_EQ(empty.data(), nullptr);
    empty.resize(0);
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_EQ(empty.data(), nullptr);
    empty.copyFromHost(nullptr, 0);
    empty.copyToHost(nullptr, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    const std::vector<float> input = {-3.5f, 0.0f, 1.25f, 42.0f};
    sscrs::DeviceBuffer<float> buffer(input.size());
    EXPECT_EQ(buffer.size(), input.size());
    ASSERT_NE(buffer.data(), nullptr);
    buffer.copyFromHost(input.data(), input.size());

    std::vector<float> output(input.size(), 0.0f);
    buffer.copyToHost(output.data(), output.size());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(output, input);

    sscrs::DeviceBuffer<float> moved(std::move(buffer));
    EXPECT_EQ(buffer.size(), 0u);
    EXPECT_EQ(buffer.data(), nullptr);
    EXPECT_EQ(moved.size(), input.size());
    ASSERT_NE(moved.data(), nullptr);
    std::vector<float> moved_out(input.size(), 0.0f);
    moved.copyToHost(moved_out.data(), moved_out.size());
    EXPECT_EQ(moved_out, input);

    sscrs::DeviceBuffer<float> assigned;
    assigned = std::move(moved);
    EXPECT_EQ(moved.size(), 0u);
    EXPECT_EQ(moved.data(), nullptr);
    EXPECT_EQ(assigned.size(), input.size());
    std::vector<float> assigned_out(input.size(), 0.0f);
    assigned.copyToHost(assigned_out.data(), assigned_out.size());
    EXPECT_EQ(assigned_out, input);

    assigned.resize(0);
    EXPECT_EQ(assigned.size(), 0u);
    EXPECT_EQ(assigned.data(), nullptr);
}
