#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "fixture_io.hpp"
#include "nodes/perception/occupancy/sscrs/device_buffer.hpp"
#include "nodes/perception/occupancy/sscrs/sparse_conv.hpp"

namespace {

void runFixtureCase(const std::string& dir, int kernel_size) {
    const std::vector<int32_t> coords = readIntBin(fixturePath(dir + "/coords.bin"));
    const std::vector<float> features = readFloatBin(fixturePath(dir + "/features.bin"));
    const std::vector<float> weight = readFloatBin(fixturePath(dir + "/weight.bin"));
    const std::vector<int32_t> out_coords_ref =
        readIntBin(fixturePath(dir + "/out_coords.bin"));
    const std::vector<float> out_features_ref =
        readFloatBin(fixturePath(dir + "/out_features.bin"));

    ASSERT_FALSE(coords.empty());
    ASSERT_EQ(coords.size() % 3u, 0u);
    ASSERT_FALSE(features.empty());
    ASSERT_FALSE(out_features_ref.empty());

    const int num_voxels = static_cast<int>(coords.size() / 3u);
    ASSERT_EQ(features.size() % static_cast<size_t>(num_voxels), 0u);
    const int in_channels =
        static_cast<int>(features.size() / static_cast<size_t>(num_voxels));
    ASSERT_GT(in_channels, 0);
    ASSERT_EQ(out_features_ref.size() % static_cast<size_t>(num_voxels), 0u);
    const int out_channels =
        static_cast<int>(out_features_ref.size() / static_cast<size_t>(num_voxels));
    ASSERT_GT(out_channels, 0);
    const size_t k3 = static_cast<size_t>(kernel_size) * kernel_size * kernel_size;
    ASSERT_EQ(weight.size(), static_cast<size_t>(out_channels) * k3 *
                                static_cast<size_t>(in_channels));
    ASSERT_EQ(out_coords_ref.size(), coords.size());

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<float> d_features(features.size());
    sscrs::DeviceBuffer<float> d_weight(weight.size());
    d_coords.copyFromHost(coords.data(), coords.size());
    d_features.copyFromHost(features.data(), features.size());
    d_weight.copyFromHost(weight.data(), weight.size());

    sscrs::SparseFeaturesGpu in;
    in.channels = in_channels;
    in.num_voxels = num_voxels;
    in.features = std::move(d_features);
    in.coords = std::move(d_coords);

    sscrs::SparseFeaturesGpu out;
    ASSERT_TRUE(sscrs::submanifoldConv3d(in, d_weight.data(), nullptr, out_channels,
                                         kernel_size, out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    EXPECT_EQ(out.channels, out_channels);
    EXPECT_EQ(out.num_voxels, num_voxels);
    ASSERT_EQ(out.coords.size(), out_coords_ref.size());
    ASSERT_EQ(out.features.size(), out_features_ref.size());

    std::vector<int32_t> out_coords(out_coords_ref.size(), 0);
    std::vector<float> out_features(out_features_ref.size(), 0.0f);
    out.coords.copyToHost(out_coords.data(), out_coords.size());
    out.features.copyToHost(out_features.data(), out_features.size());

    EXPECT_EQ(out_coords, out_coords_ref);
    const float max_diff = maxAbsDiff(out_features, out_features_ref);
    EXPECT_LE(max_diff, 1e-3f) << dir << " features maxAbsDiff " << max_diff;
}

void runSyntheticKernel1NonSquareWithBias() {
    // Non-square Cin=2, Cout=3 catches KRSC orientation regressions that a
    // square fixture cannot distinguish. k=1 ignores neighbor coordinates.
    const std::vector<int32_t> coords = {
        0, 0, 0,  // 0
        1, 2, 3,  // 1
        4, 5, 6,  // 2
    };
    constexpr int kNumVoxels = 3;
    constexpr int kCin = 2;
    constexpr int kCout = 3;
    const std::vector<float> features = {
        1.0f,  2.0f,
        3.0f, -4.0f,
        -1.5f, 0.5f,
    };
    // Canonical KRSC layout [Cout, 1, 1, 1, Cin]:
    //   out channel 0: [1, 2], channel 1: [3, 4], channel 2: [5, -6].
    const std::vector<float> weight = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, -6.0f,
    };
    const std::vector<float> bias = {0.5f, -1.0f, 2.0f};

    // Standard 1x1x1 cross-correlation: out[m, o] = sum_c f[m,c]*W[o,c] + b[o].
    std::vector<float> ref(static_cast<size_t>(kNumVoxels) * kCout, 0.0f);
    for (int i = 0; i < kNumVoxels; ++i) {
        for (int co = 0; co < kCout; ++co) {
            float acc = bias[static_cast<size_t>(co)];
            for (int ci = 0; ci < kCin; ++ci) {
                acc += features[static_cast<size_t>(i) * kCin + ci] *
                       weight[static_cast<size_t>(co) * kCin + ci];
            }
            ref[static_cast<size_t>(i) * kCout + co] = acc;
        }
    }
    // Explicit spot checks independent of the reference loop above.
    EXPECT_NEAR(ref[0], 5.5f, 1e-6f);
    EXPECT_NEAR(ref[1], 10.0f, 1e-6f);
    EXPECT_NEAR(ref[2], -5.0f, 1e-6f);
    EXPECT_NEAR(ref[5], 41.0f, 1e-6f);

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<float> d_features(features.size());
    sscrs::DeviceBuffer<float> d_weight(weight.size());
    sscrs::DeviceBuffer<float> d_bias(bias.size());
    d_coords.copyFromHost(coords.data(), coords.size());
    d_features.copyFromHost(features.data(), features.size());
    d_weight.copyFromHost(weight.data(), weight.size());
    d_bias.copyFromHost(bias.data(), bias.size());

    sscrs::SparseFeaturesGpu in;
    in.channels = kCin;
    in.num_voxels = kNumVoxels;
    in.features = std::move(d_features);
    in.coords = std::move(d_coords);

    sscrs::SparseFeaturesGpu out;
    ASSERT_TRUE(sscrs::submanifoldConv3d(in, d_weight.data(), d_bias.data(), kCout, 1,
                                         out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(out.channels, kCout);
    ASSERT_EQ(out.num_voxels, kNumVoxels);
    ASSERT_EQ(out.features.size(), ref.size());

    std::vector<float> got(ref.size(), 0.0f);
    out.features.copyToHost(got.data(), got.size());
    const float max_diff = maxAbsDiff(got, ref);
    EXPECT_LE(max_diff, 1e-5f) << "features maxAbsDiff " << max_diff;

    std::vector<int32_t> got_coords(coords.size(), 0);
    out.coords.copyToHost(got_coords.data(), got_coords.size());
    EXPECT_EQ(got_coords, coords);
}

void runSyntheticKernel3WithBias() {
    // Lexicographically sorted unique (x,y,z) coords with several occupied
    // neighbors and some missing ones (including at the grid boundary).
    const std::vector<int32_t> coords = {
        0, 0, 0,  // 0
        0, 0, 1,  // 1
        0, 1, 0,  // 2
        1, 0, 0,  // 3
        1, 0, 1,  // 4
        2, 2, 2,  // 5
    };
    constexpr int kNumVoxels = 6;
    constexpr int kCin = 2;
    constexpr int kCout = 3;

    std::vector<float> features(static_cast<size_t>(kNumVoxels) * kCin);
    for (int i = 0; i < kNumVoxels; ++i) {
        features[static_cast<size_t>(i) * kCin + 0] = 0.5f * static_cast<float>(i + 1);
        features[static_cast<size_t>(i) * kCin + 1] = -0.25f * static_cast<float>(i);
    }

    const size_t weight_elems =
        static_cast<size_t>(kCout) * 27u * static_cast<size_t>(kCin);
    std::vector<float> weight(weight_elems);
    for (size_t i = 0; i < weight_elems; ++i) {
        weight[i] = std::sin(static_cast<float>(i) * 0.37f) * 0.1f;
    }
    const std::vector<float> bias = {0.125f, -0.5f, 1.0f};

    // Direct host reference using the documented spconv2 layout
    // [Cout,kD(z),kH(y),kW(x),Cin].
    std::vector<float> ref(static_cast<size_t>(kNumVoxels) * kCout, 0.0f);
    for (int i = 0; i < kNumVoxels; ++i) {
        const int cx = coords[3 * i + 0];
        const int cy = coords[3 * i + 1];
        const int cz = coords[3 * i + 2];
        for (int co = 0; co < kCout; ++co) {
            float acc = bias[static_cast<size_t>(co)];
            for (int kd = 0; kd < 3; ++kd) {
                for (int kh = 0; kh < 3; ++kh) {
                    for (int kw = 0; kw < 3; ++kw) {
                        const int tx = cx + (kw - 1);
                        const int ty = cy + (kh - 1);
                        const int tz = cz + (kd - 1);
                        int nbr = -1;
                        for (int j = 0; j < kNumVoxels; ++j) {
                            if (coords[3 * j + 0] == tx && coords[3 * j + 1] == ty &&
                                coords[3 * j + 2] == tz) {
                                nbr = j;
                                break;
                            }
                        }
                        if (nbr < 0) {
                            continue;
                        }
                        for (int ci = 0; ci < kCin; ++ci) {
                            const size_t w_index =
                                (((static_cast<size_t>(co) * 3u + kd) * 3u + kh) * 3u +
                                 kw) *
                                    kCin +
                                ci;
                            acc += features[static_cast<size_t>(nbr) * kCin + ci] *
                                   weight[w_index];
                        }
                    }
                }
            }
            ref[static_cast<size_t>(i) * kCout + co] = acc;
        }
    }

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<float> d_features(features.size());
    sscrs::DeviceBuffer<float> d_weight(weight.size());
    sscrs::DeviceBuffer<float> d_bias(bias.size());
    d_coords.copyFromHost(coords.data(), coords.size());
    d_features.copyFromHost(features.data(), features.size());
    d_weight.copyFromHost(weight.data(), weight.size());
    d_bias.copyFromHost(bias.data(), bias.size());

    sscrs::SparseFeaturesGpu in;
    in.channels = kCin;
    in.num_voxels = kNumVoxels;
    in.features = std::move(d_features);
    in.coords = std::move(d_coords);

    sscrs::SparseFeaturesGpu out;
    ASSERT_TRUE(sscrs::submanifoldConv3d(in, d_weight.data(), d_bias.data(), kCout, 3,
                                         out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(out.channels, kCout);
    ASSERT_EQ(out.num_voxels, kNumVoxels);
    ASSERT_EQ(out.features.size(), ref.size());

    std::vector<float> got(ref.size(), 0.0f);
    out.features.copyToHost(got.data(), got.size());
    const float max_diff = maxAbsDiff(got, ref);
    EXPECT_LE(max_diff, 1e-5f) << "features maxAbsDiff " << max_diff;

    std::vector<int32_t> got_coords(coords.size(), 0);
    out.coords.copyToHost(got_coords.data(), got_coords.size());
    EXPECT_EQ(got_coords, coords);
}

}  // namespace

TEST(SparseConv, MatchesKernel1Reference) {
    runFixtureCase("op_sparseconv_k1", 1);
}

TEST(SparseConv, MatchesKernel3Reference) {
    runFixtureCase("op_sparseconv_k3", 3);
}

TEST(SparseConv, EmptyInputIsSafe) {
    sscrs::DeviceBuffer<float> d_weight(8u * 1u * 1u * 1u * 8u);
    for (int kernel_size : {1, 3}) {
        const int out_channels = 16;
        sscrs::SparseFeaturesGpu in;
        in.channels = 8;
        in.num_voxels = 0;
        // Pre-populate out to ensure the empty path clears stale buffers.
        sscrs::SparseFeaturesGpu out;
        out.channels = 123;
        out.num_voxels = 7;
        out.features.resize(7u * 123u);
        out.coords.resize(7u * 3u);

        ASSERT_TRUE(sscrs::submanifoldConv3d(in, d_weight.data(), nullptr, out_channels,
                                            kernel_size, out))
            << "kernel_size=" << kernel_size;
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(out.channels, out_channels);
        EXPECT_EQ(out.num_voxels, 0);
        EXPECT_EQ(out.features.size(), 0u);
        EXPECT_EQ(out.coords.size(), 0u);
    }
}

TEST(SparseConv, SyntheticKernel1NonSquareWithBias) {
    runSyntheticKernel1NonSquareWithBias();
}

TEST(SparseConv, SyntheticKernel3WithBias) {
    runSyntheticKernel3WithBias();
}

TEST(SparseConv, RejectsInvalidArguments) {
    const std::vector<int32_t> coords = {0, 0, 0};
    const std::vector<float> features = {1.0f, 2.0f};
    const std::vector<float> weight(3u * 27u * 2u, 0.0f);

    sscrs::DeviceBuffer<int> d_coords(coords.size());
    sscrs::DeviceBuffer<float> d_features(features.size());
    sscrs::DeviceBuffer<float> d_weight(weight.size());
    d_coords.copyFromHost(coords.data(), coords.size());
    d_features.copyFromHost(features.data(), features.size());
    d_weight.copyFromHost(weight.data(), weight.size());

    sscrs::SparseFeaturesGpu in;
    in.channels = 2;
    in.num_voxels = 1;
    in.coords = std::move(d_coords);
    in.features = std::move(d_features);

    sscrs::SparseFeaturesGpu out;
    EXPECT_FALSE(sscrs::submanifoldConv3d(in, d_weight.data(), nullptr, 3, 2, out));
    EXPECT_FALSE(sscrs::submanifoldConv3d(in, d_weight.data(), nullptr, 0, 3, out));
    EXPECT_FALSE(sscrs::submanifoldConv3d(in, nullptr, nullptr, 3, 3, out));
    in.channels = 0;
    EXPECT_FALSE(sscrs::submanifoldConv3d(in, d_weight.data(), nullptr, 3, 3, out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}
