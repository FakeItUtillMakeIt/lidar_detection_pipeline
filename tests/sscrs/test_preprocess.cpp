#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/core/packet.h"
#include "nodes/infer/sscrs/preprocess.hpp"
#include "nodes/infer/sscrs/weights.hpp"

namespace {

using PointT = lidar_core::core::PointXYZI;

constexpr size_t kOccupancyNumel = 256u * 256u * 32u;

bool ensureWeightsLoaded() {
    static const bool loaded = []() {
        sscrs::WeightStore& store = sscrs::WeightStore::global();
        if (store.has("preprocess.aggfusion.weight")) {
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

std::vector<float> copyOccupancy(const sscrs::PreprocessOutput& out) {
    std::vector<float> host(kOccupancyNumel, 0.0f);
    EXPECT_EQ(out.occupancy.size(), kOccupancyNumel);
    if (out.occupancy.size() == kOccupancyNumel) {
        out.occupancy.copyToHost(host.data(), host.size());
    }
    return host;
}

void checkFrameParity(const std::string& frame, bool requireBoundaryPoint) {
    ASSERT_TRUE(ensureWeightsLoaded())
        << "Failed to load weights: " << assetPath("export/sscrs_weights.bin");

    std::vector<PointT> points = loadFramePoints(frame);
    if (requireBoundaryPoint) {
        bool found_boundary = false;
        for (const PointT& p : points) {
            if (p.x == 30.19999885559082f) {
                found_boundary = true;
                break;
            }
        }
        EXPECT_TRUE(found_boundary)
            << "frame " << frame << " is missing boundary point x=30.19999885559082";
    }

    sscrs::PreprocessOutput out;
    ASSERT_TRUE(sscrs::preprocessPointCloud(
        points.empty() ? nullptr : points.data(), static_cast<int>(points.size()),
        sscrs::WeightStore::global(), out));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    ASSERT_EQ(out.vfe.channels, 32);
    ASSERT_EQ(out.occupancy.size(), kOccupancyNumel);

    const std::vector<float> occ_host = copyOccupancy(out);
    const std::vector<uint8_t> occ_ref =
        readU8Bin(fixturePath(frame + "/occupancy_voxelized.bin"));
    ASSERT_EQ(occ_ref.size(), kOccupancyNumel);
    size_t occ_mismatch = 0;
    size_t first_occ_mismatch = 0;
    for (size_t i = 0; i < kOccupancyNumel; ++i) {
        const float expected = (occ_ref[i] != 0u) ? 1.0f : 0.0f;
        if (occ_host[i] != expected) {
            if (occ_mismatch == 0) {
                first_occ_mismatch = i;
            }
            ++occ_mismatch;
        }
    }
    EXPECT_EQ(occ_mismatch, 0u) << "frame " << frame << " first occupancy mismatch at index "
                                << first_occ_mismatch;

    const std::vector<int32_t> coords_ref =
        readIntBin(fixturePath(frame + "/vfe_coords.bin"));
    ASSERT_EQ(coords_ref.size() % 3u, 0u);
    const int num_voxels_ref = static_cast<int>(coords_ref.size() / 3u);
    EXPECT_EQ(out.vfe.num_voxels, num_voxels_ref);
    EXPECT_EQ(out.vfe.coords.size(), coords_ref.size());
    ASSERT_EQ(out.vfe.coords.size(), coords_ref.size());

    std::vector<int32_t> coords_host(coords_ref.size(), 0);
    out.vfe.coords.copyToHost(coords_host.data(), coords_host.size());
    size_t coord_mismatch = 0;
    size_t first_coord_mismatch = 0;
    for (size_t i = 0; i < coords_ref.size(); ++i) {
        if (coords_host[i] != coords_ref[i]) {
            if (coord_mismatch == 0) {
                first_coord_mismatch = i;
            }
            ++coord_mismatch;
        }
    }
    EXPECT_EQ(coord_mismatch, 0u) << "frame " << frame << " first vfe_coords mismatch at "
                                  << first_coord_mismatch << " (got " << coords_host[first_coord_mismatch]
                                  << ", expected " << coords_ref[first_coord_mismatch] << ")";

    const std::vector<float> features_ref =
        readFloatBin(fixturePath(frame + "/vfe_features.bin"));
    ASSERT_EQ(features_ref.size(),
              static_cast<size_t>(num_voxels_ref) * 32u);
    EXPECT_EQ(out.vfe.features.size(), features_ref.size());
    ASSERT_EQ(out.vfe.features.size(), features_ref.size());
    std::vector<float> features_host(features_ref.size(), 0.0f);
    out.vfe.features.copyToHost(features_host.data(), features_host.size());
    const float max_diff = maxAbsDiff(features_host, features_ref);
    EXPECT_LE(max_diff, 1e-4f) << "frame " << frame << " vfe_features maxAbsDiff " << max_diff;
}

void checkEmptyOutput(const sscrs::PreprocessOutput& out) {
    EXPECT_EQ(out.vfe.channels, 32);
    EXPECT_EQ(out.vfe.num_voxels, 0);
    EXPECT_EQ(out.vfe.features.size(), 0u);
    EXPECT_EQ(out.vfe.coords.size(), 0u);
    ASSERT_EQ(out.occupancy.size(), kOccupancyNumel);
    const std::vector<float> occ_host = copyOccupancy(out);
    size_t nonzero = 0;
    for (float value : occ_host) {
        if (value != 0.0f) {
            ++nonzero;
        }
    }
    EXPECT_EQ(nonzero, 0u);
}

}  // namespace

TEST(Preprocess, MatchesGoldenFrame) {
    checkFrameParity("frame_000000", false);
}

TEST(Preprocess, MatchesGoldenFrameBoundaryFrame000001) {
    checkFrameParity("frame_000001", true);
}

TEST(Preprocess, HandlesEmptyOutOfRangeAndNaN) {
    ASSERT_TRUE(ensureWeightsLoaded())
        << "Failed to load weights: " << assetPath("export/sscrs_weights.bin");
    const sscrs::WeightStore& weights = sscrs::WeightStore::global();

    // num_points == 0
    {
        sscrs::PreprocessOutput out;
        ASSERT_TRUE(sscrs::preprocessPointCloud(nullptr, 0, weights, out));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        checkEmptyOutput(out);
    }

    // All points outside the strict get_mask bounds (including exact limits).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const std::vector<PointT> points = {
            {0.0f, 0.0f, 0.0f, 1.0f},
            {51.2f, 0.0f, 0.0f, 1.0f},
            {10.0f, -25.6f, 0.0f, 1.0f},
            {10.0f, 25.6f, 0.0f, 1.0f},
            {10.0f, 0.0f, -2.0f, 1.0f},
            {10.0f, 0.0f, 4.4f, 1.0f},
            {100.0f, 0.0f, 0.0f, 1.0f},
            {-1.0f, 0.0f, 0.0f, 1.0f},
            {10.0f, 40.0f, 0.0f, 1.0f},
            {10.0f, 0.0f, 10.0f, 1.0f},
            {nan, 0.0f, 0.0f, 1.0f},
            {10.0f, inf, 0.0f, 1.0f},
            {10.0f, 0.0f, -inf, 1.0f},
        };
        sscrs::PreprocessOutput out;
        ASSERT_TRUE(sscrs::preprocessPointCloud(
            points.data(), static_cast<int>(points.size()), weights, out));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        checkEmptyOutput(out);
    }

    // NaN/Inf points are ignored; the remaining valid points still voxelize.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const std::vector<PointT> points = {
            {10.11f, 0.11f, 0.11f, 0.5f},    // -> (50, 128, 10)
            {20.11f, -10.11f, 1.11f, 1.5f},  // -> (100, 77, 15)
            {30.11f, 10.11f, -0.11f, 2.5f},  // -> (150, 178, 9)
            {nan, 0.0f, 0.0f, 1.0f},
            {10.0f, inf, 0.0f, 1.0f},
            {10.0f, 0.0f, -inf, 1.0f},
            {40.11f, 0.11f, 0.11f, nan},  // non-finite intensity rejected
            {100.0f, 0.0f, 0.0f, 1.0f},
        };
        sscrs::PreprocessOutput out;
        ASSERT_TRUE(sscrs::preprocessPointCloud(
            points.data(), static_cast<int>(points.size()), weights, out));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        EXPECT_EQ(out.vfe.channels, 32);
        EXPECT_EQ(out.vfe.num_voxels, 3);
        ASSERT_EQ(out.vfe.coords.size(), 9u);
        std::vector<int32_t> coords_host(9, -1);
        out.vfe.coords.copyToHost(coords_host.data(), coords_host.size());
        const std::vector<int32_t> expected_coords = {
            50, 128, 10,
            100, 77, 15,
            150, 178, 9,
        };
        EXPECT_EQ(coords_host, expected_coords);

        ASSERT_EQ(out.vfe.features.size(), 3u * 32u);
        std::vector<float> features_host(3u * 32u, 0.0f);
        out.vfe.features.copyToHost(features_host.data(), features_host.size());
        size_t nonfinite = 0;
        for (float value : features_host) {
            if (!std::isfinite(value)) {
                ++nonfinite;
            }
        }
        EXPECT_EQ(nonfinite, 0u);

        const std::vector<float> occ_host = copyOccupancy(out);
        size_t nonzero = 0;
        for (size_t i = 0; i < occ_host.size(); ++i) {
            ASSERT_TRUE(occ_host[i] == 0.0f || occ_host[i] == 1.0f)
                << "occupancy[" << i << "] = " << occ_host[i];
            if (occ_host[i] != 0.0f) {
                ++nonzero;
            }
        }
        EXPECT_EQ(nonzero, 3u);
        for (const int32_t* xyz : {expected_coords.data(),
                                   expected_coords.data() + 3,
                                   expected_coords.data() + 6}) {
            const size_t index =
                (static_cast<size_t>(xyz[0]) * 256u + static_cast<size_t>(xyz[1])) * 32u +
                static_cast<size_t>(xyz[2]);
            EXPECT_EQ(occ_host[index], 1.0f) << "expected occupied voxel at ("
                                              << xyz[0] << "," << xyz[1] << "," << xyz[2] << ")";
        }
    }
}
