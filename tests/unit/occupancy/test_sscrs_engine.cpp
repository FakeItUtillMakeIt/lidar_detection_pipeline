#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "lidar_core/messages/packet.h"
#include "common/tensorrt/tensorrt.hpp"
#include "nodes/perception/occupancy/sscrs/sscrs_engine.hpp"

namespace {

using PointT = lidar_core::core::PointXYZI;
using lidar_core::core::OccupancyPacket;

constexpr size_t kSpatialNumel = 256u * 256u * 32u;

std::vector<PointT> loadFramePoints(const std::string& frame) {
    const std::vector<float> raw =
        readFloatBin(fixturePath(frame + "/points.bin"));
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

nlohmann::json loadMeta(const std::string& frame) {
    const std::string path = fixturePath(frame + "/meta.json");
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open meta.json: " + path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return nlohmann::json::parse(buffer.str());
}

struct MiouStats {
    double miou = 0.0;
    size_t valid = 0;
    size_t invalid_pred = 0;
    size_t invalid_target = 0;
};

// Matches upstream compute_reference_miou/iouEval protocol:
// valid voxels have target != 255; 20x20 confusion matrix (pred rows, target
// cols); IoU = tp / (tp + fp + fn + 1e-15); mean over classes 1..19.
MiouStats computeMiou(const std::vector<uint8_t>& pred,
                      const std::vector<uint8_t>& target) {
    if (pred.size() != target.size()) {
        throw std::runtime_error("pred/target size mismatch");
    }
    uint64_t confusion[20][20] = {};
    MiouStats stats;
    for (size_t i = 0; i < pred.size(); ++i) {
        const uint8_t t = target[i];
        if (t == 255) {
            continue;
        }
        const uint8_t p = pred[i];
        if (t >= 20) {
            ++stats.invalid_target;
            continue;
        }
        if (p >= 20) {
            ++stats.invalid_pred;
            continue;
        }
        ++confusion[p][t];
        ++stats.valid;
    }

    double iou_sum = 0.0;
    for (int c = 1; c < 20; ++c) {
        const double tp = static_cast<double>(confusion[c][c]);
        double row_sum = 0.0;
        double col_sum = 0.0;
        for (int j = 0; j < 20; ++j) {
            row_sum += static_cast<double>(confusion[c][j]);
            col_sum += static_cast<double>(confusion[j][c]);
        }
        const double fp = row_sum - tp;
        const double fn = col_sum - tp;
        const double iou = tp / (tp + fp + fn + 1e-15);
        iou_sum += iou;
    }
    stats.miou = iou_sum / 19.0;
    return stats;
}

sscrs::SscRsConfig validConfig() {
    sscrs::SscRsConfig config;
    config.dense_engine_path = assetPath("export/dense_head.engine");
    config.weights_path = assetPath("export/sscrs_weights.bin");
    return config;
}

std::string pointpillarsEnginePath() {
    const std::string candidates[] = {
        assetPath("../../model/pointpillar/pointpillar_7728.engine"),
        "../model/pointpillar/pointpillar_7728.engine",
        "model/pointpillar/pointpillar_7728.engine",
    };
    for (const std::string& path : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(path, ec)) {
            return path;
        }
    }
    return "";
}

}  // namespace

TEST(SscRsEngine, MatchesGoldenFrames) {
    sscrs::SscRsEngine engine(validConfig());
    ASSERT_TRUE(engine.init());

    for (int frame_idx = 0; frame_idx < 3; ++frame_idx) {
        const std::string frame = "frame_00000" + std::to_string(frame_idx);
        const std::vector<PointT> points = loadFramePoints(frame);
        const std::vector<uint8_t> ref_pred =
            readU8Bin(fixturePath(frame + "/pred_argmax.bin"));
        const std::vector<uint8_t> target =
            readU8Bin(fixturePath(frame + "/target_labels.bin"));
        ASSERT_EQ(ref_pred.size(), kSpatialNumel) << frame;
        ASSERT_EQ(target.size(), kSpatialNumel) << frame;

        const nlohmann::json meta = loadMeta(frame);
        const double reference_miou = meta.at("reference_miou").get<double>();

        OccupancyPacket out;
        const uint64_t frame_id = 1000u + static_cast<uint64_t>(frame_idx);
        const uint64_t timestamp_ns = 123456789ull + static_cast<uint64_t>(frame_idx);
        sscrs::SscRsProfile profile;
        ASSERT_TRUE(engine.infer(points.data(), static_cast<int>(points.size()),
                                 frame_id, timestamp_ns, out, &profile))
            << frame;
        ASSERT_EQ(out.classes.size(), kSpatialNumel) << frame;
        EXPECT_EQ(out.frame_id, frame_id) << frame;
        EXPECT_EQ(out.timestamp_ns, timestamp_ns) << frame;

        size_t matches = 0;
        for (size_t i = 0; i < kSpatialNumel; ++i) {
            if (out.classes[i] == ref_pred[i]) {
                ++matches;
            }
        }
        const double agreement =
            static_cast<double>(matches) / static_cast<double>(kSpatialNumel);

        const MiouStats miou = computeMiou(out.classes, target);
        std::cout << "[sscrs_engine] " << frame
                  << ": agreement=" << agreement << " (" << matches << "/"
                  << kSpatialNumel << "), miou=" << miou.miou
                  << ", reference_miou=" << reference_miou
                  << ", valid=" << miou.valid
                  << ", profile_ms{pre=" << profile.preprocess_ms
                  << ", sem=" << profile.semantic_ms
                  << ", dense=" << profile.dense_ms
                  << ", argmax=" << profile.argmax_ms
                  << ", total=" << profile.total_ms << "}" << std::endl;

        EXPECT_GE(agreement, 0.99) << frame;
        EXPECT_EQ(miou.invalid_pred, 0u) << frame;
        EXPECT_EQ(miou.invalid_target, 0u) << frame;
        EXPECT_TRUE(std::isfinite(miou.miou)) << frame;
        EXPECT_GE(miou.miou, reference_miou - 0.002) << frame;
    }

    engine.shutdown();
}

TEST(SscRsEngine, FindIndexReturnsNegativeForMissingBinding) {
    const std::string engine_path = assetPath("export/dense_head.engine");
    std::shared_ptr<TensorRT::Engine> engine = TensorRT::load(engine_path);
    ASSERT_NE(engine, nullptr) << "Failed to load engine: " << engine_path;
    EXPECT_GE(engine->findIndex("occupancy"), 0);
    EXPECT_GE(engine->findIndex("logits"), 0);
    EXPECT_EQ(engine->findIndex("__missing_binding__"), -1);
}

TEST(SscRsEngine, MismatchedEngineBindingsFailInitCleanly) {
    const std::string mismatch_engine = pointpillarsEnginePath();
    ASSERT_FALSE(mismatch_engine.empty())
        << "PointPillars engine not found for binding mismatch test";

    sscrs::SscRsConfig config = validConfig();
    config.dense_engine_path = mismatch_engine;
    sscrs::SscRsEngine engine(config);
    EXPECT_FALSE(engine.init());
    OccupancyPacket out;
    EXPECT_FALSE(engine.infer(nullptr, 0, 0, 0, out));
    engine.shutdown();
}

TEST(SscRsEngine, MissingAssetsFailInit) {
    {
        sscrs::SscRsConfig config = validConfig();
        config.weights_path = assetPath("export/__missing_sscrs_weights__.bin");
        sscrs::SscRsEngine engine(config);
        EXPECT_FALSE(engine.init());
        OccupancyPacket out;
        EXPECT_FALSE(engine.infer(nullptr, 0, 0, 0, out));
        engine.shutdown();
    }
    {
        sscrs::SscRsConfig config = validConfig();
        config.dense_engine_path = assetPath("export/__missing_dense_head__.engine");
        sscrs::SscRsEngine engine(config);
        EXPECT_FALSE(engine.init());
        OccupancyPacket out;
        EXPECT_FALSE(engine.infer(nullptr, 0, 0, 0, out));
        engine.shutdown();
    }
}

TEST(SscRsEngine, RepeatedInferIsStable) {
    sscrs::SscRsEngine engine(validConfig());
    ASSERT_TRUE(engine.init());

    const std::string frame = "frame_000000";
    const std::vector<PointT> points = loadFramePoints(frame);
    const uint64_t frame_id = 4242;
    const uint64_t timestamp_ns = 9876543210123ull;

    std::vector<uint8_t> first;
    for (int run = 0; run < 3; ++run) {
        OccupancyPacket out;
        ASSERT_TRUE(engine.infer(points.data(), static_cast<int>(points.size()),
                                 frame_id, timestamp_ns, out))
            << "run " << run;
        ASSERT_EQ(out.classes.size(), kSpatialNumel) << "run " << run;
        EXPECT_EQ(out.frame_id, frame_id) << "run " << run;
        EXPECT_EQ(out.timestamp_ns, timestamp_ns) << "run " << run;
        if (run == 0) {
            first = out.classes;
        } else {
            EXPECT_TRUE(out.classes == first) << "run " << run << " differs";
        }
    }

    engine.shutdown();
    engine.shutdown();
    // Recreating the engine must not reuse allocations from a destroyed pool.
    ASSERT_TRUE(engine.init());
    OccupancyPacket again;
    ASSERT_TRUE(engine.infer(points.data(), static_cast<int>(points.size()),
                             frame_id, timestamp_ns, again));
    EXPECT_TRUE(again.classes == first);
    EXPECT_EQ(sscrs::StreamAllocator::current.pool, nullptr);
    EXPECT_EQ(sscrs::StreamAllocator::current.stream, nullptr);
}

TEST(SscRsEngine, EmptyPointCloudProducesValidOutput) {
    sscrs::SscRsEngine engine(validConfig());
    ASSERT_TRUE(engine.init());

    OccupancyPacket out;
    ASSERT_TRUE(engine.infer(nullptr, 0, 111, 222, out));
    ASSERT_EQ(out.classes.size(), kSpatialNumel);
    EXPECT_EQ(out.frame_id, 111u);
    EXPECT_EQ(out.timestamp_ns, 222u);
    bool all_valid = true;
    for (uint8_t value : out.classes) {
        if (value >= 20u) {
            all_valid = false;
            break;
        }
    }
    EXPECT_TRUE(all_valid);

    engine.shutdown();
}

TEST(SscRsEngine, ProfileFieldsAreValid) {
    sscrs::SscRsEngine engine(validConfig());
    ASSERT_TRUE(engine.init());

    const std::string frame = "frame_000000";
    const std::vector<PointT> points = loadFramePoints(frame);
    OccupancyPacket out;
    sscrs::SscRsProfile profile;
    ASSERT_TRUE(engine.infer(points.data(), static_cast<int>(points.size()),
                             7, 8, out, &profile));
    EXPECT_EQ(out.classes.size(), kSpatialNumel);

    const float fields[5] = {profile.preprocess_ms, profile.semantic_ms,
                             profile.dense_ms, profile.argmax_ms,
                             profile.total_ms};
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(std::isfinite(fields[i])) << "profile field " << i;
        EXPECT_GE(fields[i], 0.0f) << "profile field " << i;
    }
    EXPECT_GE(profile.total_ms, 0.0f);

    engine.shutdown();
}
