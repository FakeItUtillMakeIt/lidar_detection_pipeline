#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "fixture_io.hpp"
#include "nodes/perception/occupancy/sscrs/device_buffer.hpp"
#include "nodes/perception/occupancy/sscrs/sparse_ops.hpp"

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

TEST(SparseOps, UniqueCoordsLargeInputMatchesReference) {
    constexpr int kNum = 20000;
    std::vector<int32_t> coords(static_cast<size_t>(kNum) * 3);

    uint32_t state = 0x9e3779b9u;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (int i = 0; i < kNum; ++i) {
        if (i > 0 && (next() % 5u) == 0u) {
            // Duplicate a previously emitted row to exercise dedup/inverse.
            const int src = static_cast<int>(next() % static_cast<uint32_t>(i));
            coords[3 * i + 0] = coords[3 * src + 0];
            coords[3 * i + 1] = coords[3 * src + 1];
            coords[3 * i + 2] = coords[3 * src + 2];
        } else {
            // Full signed 32-bit range (beyond 9-bit voxel keys).
            coords[3 * i + 0] = static_cast<int32_t>(next());
            coords[3 * i + 1] = static_cast<int32_t>(next());
            coords[3 * i + 2] = static_cast<int32_t>(next());
        }
    }
    // Ensure signed extrema ordering is included.
    coords[0] = std::numeric_limits<int32_t>::min();
    coords[1] = std::numeric_limits<int32_t>::max();
    coords[2] = 0;

    struct HostEntry {
        int32_t x;
        int32_t y;
        int32_t z;
        int idx;
    };
    std::vector<HostEntry> ref(kNum);
    for (int i = 0; i < kNum; ++i) {
        ref[i] = HostEntry{coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2], i};
    }
    std::sort(ref.begin(), ref.end(), [](const HostEntry& a, const HostEntry& b) {
        if (a.x != b.x) {
            return a.x < b.x;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        if (a.z != b.z) {
            return a.z < b.z;
        }
        return a.idx < b.idx;
    });

    std::vector<int32_t> ref_unique;
    ref_unique.reserve(ref.size() * 3);
    std::vector<int32_t> ref_inverse(kNum, -1);
    for (int p = 0; p < kNum; ++p) {
        const bool is_new =
            (p == 0) || ref[p].x != ref[p - 1].x || ref[p].y != ref[p - 1].y ||
            ref[p].z != ref[p - 1].z;
        if (is_new) {
            ref_unique.push_back(ref[p].x);
            ref_unique.push_back(ref[p].y);
            ref_unique.push_back(ref[p].z);
        }
        ref_inverse[ref[p].idx] = static_cast<int32_t>(ref_unique.size() / 3 - 1);
    }
    const int ref_num = static_cast<int>(ref_unique.size() / 3);
    ASSERT_GT(ref_num, 0);
    ASSERT_LT(ref_num, kNum);

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<int> d_sorted(ref_unique.size());
    sscrs::DeviceBuffer<int> d_inverse(kNum);
    sscrs::DeviceBuffer<int> d_out_num(1);
    d_coords.copyFromHost(coords.data(), coords.size());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    sscrs::uniqueCoords(d_coords.data(), kNum, d_sorted.data(), d_out_num.data(),
                        d_inverse.data(), stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    int out_num = -1;
    d_out_num.copyToHost(&out_num, 1);
    std::vector<int32_t> host_sorted(ref_unique.size(), 0);
    std::vector<int32_t> host_inverse(kNum, -1);
    d_sorted.copyToHost(host_sorted.data(), host_sorted.size());
    d_inverse.copyToHost(host_inverse.data(), host_inverse.size());
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    EXPECT_EQ(out_num, ref_num);
    EXPECT_EQ(host_sorted, ref_unique);
    EXPECT_EQ(host_inverse, ref_inverse);

    // Explicitly verify unique rows are strictly increasing and inverse rows map
    // back to their original input coordinates.
    for (int u = 1; u < out_num; ++u) {
        const int* prev = host_sorted.data() + static_cast<size_t>(u - 1) * 3;
        const int* cur = host_sorted.data() + static_cast<size_t>(u) * 3;
        const bool strictly_less =
            (prev[0] != cur[0]) ? (prev[0] < cur[0])
            : (prev[1] != cur[1]) ? (prev[1] < cur[1])
                                  : (prev[2] < cur[2]);
        ASSERT_TRUE(strictly_less) << "unique row " << (u - 1) << " not < row " << u;
    }
    for (int i = 0; i < kNum; ++i) {
        ASSERT_GE(host_inverse[i], 0);
        ASSERT_LT(host_inverse[i], out_num);
        const int* mapped =
            host_sorted.data() + static_cast<size_t>(host_inverse[i]) * 3;
        ASSERT_EQ(mapped[0], coords[3 * i + 0]) << "row " << i;
        ASSERT_EQ(mapped[1], coords[3 * i + 1]) << "row " << i;
        ASSERT_EQ(mapped[2], coords[3 * i + 2]) << "row " << i;
    }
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
