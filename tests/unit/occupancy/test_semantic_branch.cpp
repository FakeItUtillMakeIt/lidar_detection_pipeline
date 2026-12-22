#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/messages/packet.h"
#include "nodes/perception/occupancy/sscrs/preprocess.hpp"
#include "nodes/perception/occupancy/sscrs/semantic_branch.hpp"
#include "nodes/perception/occupancy/sscrs/weights.hpp"

namespace {

using PointT = lidar_core::core::PointXYZI;

constexpr size_t kBevDenseNumel = 32u * 256u * 256u;
constexpr size_t kSemBevNumel[3] = {
    64u * 128u * 128u,
    128u * 64u * 64u,
    256u * 32u * 32u,
};

bool ensureWeightsLoaded() {
    static const bool loaded = []() {
        sscrs::WeightStore& store = sscrs::WeightStore::global();
        if (store.has("sem_branch.proj1_block.feature_reduce.weight")) {
            return true;
        }
        return store.load(assetPath("export/sscrs_weights.bin"));
    }();
    return loaded;
}

std::vector<PointT> loadFramePoints(const std::string& frame) {
    const std::vector<float> raw = readFloatBin(fixturePath(frame + "/points.bin"));
    if (raw.size() % 4u != 0u) {
        throw std::runtime_error("points.bin size is not a multiple of 4 floats");
    }
    const size_t count = raw.size() / 4u;
    std::vector<PointT> points(count);
    for (size_t i = 0; i < count; ++i) {
        points[i].x = raw[4u * i + 0u];
        points[i].y = raw[4u * i + 1u];
        points[i].z = raw[4u * i + 2u];
        points[i].intensity = raw[4u * i + 3u];
    }
    return points;
}

std::vector<float> copyFloats(const sscrs::DeviceBuffer<float>& buffer) {
    std::vector<float> host(buffer.size(), 0.0f);
    if (!host.empty()) {
        buffer.copyToHost(host.data(), host.size());
    }
    return host;
}

void expectOutputMatches(const sscrs::DeviceBuffer<float>& output,
                         const std::string& fixture_file, size_t expected_numel) {
    EXPECT_EQ(output.size(), expected_numel) << fixture_file << " element count";
    ASSERT_EQ(output.size(), expected_numel) << fixture_file << " element count";

    const std::vector<float> got = copyFloats(output);
    const std::vector<float> ref = readFloatBin(fixturePath(fixture_file));
    ASSERT_EQ(ref.size(), expected_numel) << fixture_file << " fixture element count";
    ASSERT_EQ(got.size(), ref.size()) << fixture_file;

    float max_abs_ref = 0.0f;
    for (float value : ref) {
        max_abs_ref = std::max(max_abs_ref, std::fabs(value));
    }
    const float max_diff = maxAbsDiff(got, ref);
    const float tolerance = 1e-2f * std::max(1.0f, max_abs_ref);
    EXPECT_LE(max_diff, tolerance)
        << fixture_file << " maxAbsDiff=" << max_diff << " tolerance=" << tolerance
        << " maxAbs(reference)=" << max_abs_ref;
}

void expectZeroOutputs(const sscrs::SemanticOutputs& out) {
    const sscrs::DeviceBuffer<float>* buffers[4] = {
        &out.bev_dense,
        &out.sem_bev[0],
        &out.sem_bev[1],
        &out.sem_bev[2],
    };
    const size_t expected_numel[4] = {
        kBevDenseNumel,
        kSemBevNumel[0],
        kSemBevNumel[1],
        kSemBevNumel[2],
    };
    const char* names[4] = {"bev_dense", "sem_bev[0]", "sem_bev[1]", "sem_bev[2]"};
    for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(buffers[i]->size(), expected_numel[i]) << names[i] << " element count";
        const std::vector<float> host = copyFloats(*buffers[i]);
        size_t nonfinite = 0;
        size_t nonzero = 0;
        for (float value : host) {
            if (!std::isfinite(value)) {
                ++nonfinite;
            }
            if (value != 0.0f) {
                ++nonzero;
            }
        }
        EXPECT_EQ(nonfinite, 0u) << names[i] << " contains NaN/Inf";
        EXPECT_EQ(nonzero, 0u) << names[i] << " is not all zeros";
    }
}

}  // namespace

TEST(SemanticBranch, MatchesGoldenFrameStages) {
    ASSERT_TRUE(ensureWeightsLoaded())
        << "Failed to load weights: " << assetPath("export/sscrs_weights.bin");
    const sscrs::WeightStore& weights = sscrs::WeightStore::global();

    const std::string frame = "frame_000000";
    const std::vector<PointT> points = loadFramePoints(frame);
    ASSERT_FALSE(points.empty());

    sscrs::PreprocessOutput pre;
    ASSERT_TRUE(sscrs::preprocessPointCloud(
        points.data(), static_cast<int>(points.size()), weights, pre));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_GT(pre.num_filtered, 0);
    ASSERT_GT(pre.vfe.num_voxels, 0);

    const sscrs::SemanticInputs in = [&]() {
        sscrs::SemanticInputs inputs;
        inputs.vfe = &pre.vfe;
        inputs.d_full_coord = pre.full_coord.data();
        for (int i = 0; i < 3; ++i) {
            inputs.d_scale_bxyz[i] = pre.scale_bxyz[i].data();
        }
        inputs.num_points = pre.num_filtered;
        return inputs;
    }();

    sscrs::SemanticOutputs out;
    ASSERT_TRUE(sscrs::semanticBranchForward(in, weights, out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    expectOutputMatches(out.bev_dense, frame + "/bev_dense.bin", kBevDenseNumel);
    expectOutputMatches(out.sem_bev[0], frame + "/sem_bev_0.bin", kSemBevNumel[0]);
    expectOutputMatches(out.sem_bev[1], frame + "/sem_bev_1.bin", kSemBevNumel[1]);
    expectOutputMatches(out.sem_bev[2], frame + "/sem_bev_2.bin", kSemBevNumel[2]);
}

TEST(SemanticBranch, RejectsMissingWeights) {
    sscrs::WeightStore empty_weights;
    sscrs::SemanticInputs in;
    sscrs::SemanticOutputs out;
    EXPECT_FALSE(sscrs::semanticBranchForward(in, empty_weights, out));
    EXPECT_EQ(out.bev_dense.size(), 0u);
    EXPECT_EQ(out.sem_bev[0].size(), 0u);
}

TEST(SemanticBranch, EmptyInputProducesZeros) {
    ASSERT_TRUE(ensureWeightsLoaded())
        << "Failed to load weights: " << assetPath("export/sscrs_weights.bin");
    const sscrs::WeightStore& weights = sscrs::WeightStore::global();

    // num_points == 0 and vfe.num_voxels == 0 from empty preprocessing.
    {
        sscrs::PreprocessOutput pre;
        ASSERT_TRUE(sscrs::preprocessPointCloud(nullptr, 0, weights, pre));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(pre.num_filtered, 0);
        EXPECT_EQ(pre.vfe.num_voxels, 0);

        sscrs::SemanticInputs in;
        in.vfe = &pre.vfe;
        in.d_full_coord = pre.full_coord.data();
        for (int i = 0; i < 3; ++i) {
            in.d_scale_bxyz[i] = pre.scale_bxyz[i].data();
        }
        in.num_points = pre.num_filtered;

        sscrs::SemanticOutputs out;
        ASSERT_TRUE(sscrs::semanticBranchForward(in, weights, out));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        expectZeroOutputs(out);
    }

    // vfe.num_voxels == 0 even with non-zero num_points and auxiliary pointers.
    {
        sscrs::SparseFeaturesGpu empty_vfe;
        empty_vfe.channels = 32;
        empty_vfe.num_voxels = 0;

        sscrs::DeviceBuffer<int> full_coord(1);
        const int zero = 0;
        full_coord.copyFromHost(&zero, 1);
        sscrs::DeviceBuffer<int> scale_bxyz[3];
        for (int i = 0; i < 3; ++i) {
            scale_bxyz[i].resize(4);
            const int zeros[4] = {0, 0, 0, 0};
            scale_bxyz[i].copyFromHost(zeros, 4);
        }

        sscrs::SemanticInputs in;
        in.vfe = &empty_vfe;
        in.d_full_coord = full_coord.data();
        for (int i = 0; i < 3; ++i) {
            in.d_scale_bxyz[i] = scale_bxyz[i].data();
        }
        in.num_points = 1;

        sscrs::SemanticOutputs out;
        ASSERT_TRUE(sscrs::semanticBranchForward(in, weights, out));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        expectZeroOutputs(out);
    }
}
