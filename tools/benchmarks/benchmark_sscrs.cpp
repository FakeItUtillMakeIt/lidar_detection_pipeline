#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/unit/occupancy/fixture_io.hpp"
#include "lidar_core/messages/packet.h"
#include "nodes/perception/occupancy/sscrs/sscrs_engine.hpp"

namespace {

using PointT = lidar_core::core::PointXYZI;
using lidar_core::core::OccupancyPacket;

constexpr size_t kExpectedSpatialNumel = 256u * 256u * 32u;
constexpr int kWarmupIterations = 3;
constexpr int kTimedIterations = 20;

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

bool verifyOutput(const OccupancyPacket& out, uint64_t frame_id,
                  uint64_t timestamp_ns, const char* phase, int iteration) {
    if (out.classes.size() != kExpectedSpatialNumel) {
        std::cerr << "benchmark: " << phase << " iteration " << iteration
                  << " output size mismatch: got " << out.classes.size()
                  << ", expected " << kExpectedSpatialNumel << "\n";
        return false;
    }
    if (out.frame_id != frame_id || out.timestamp_ns != timestamp_ns) {
        std::cerr << "benchmark: " << phase << " iteration " << iteration
                  << " packet metadata mismatch\n";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    try {
        sscrs::SscRsConfig config;
        config.dense_engine_path = assetPath("export/dense_head.engine");
        config.weights_path = assetPath("export/sscrs_weights.bin");

        sscrs::SscRsEngine engine(config);
        if (!engine.init()) {
            std::cerr << "benchmark: SscRsEngine init failed (assets root: "
                      << sscrsAssetsRoot() << ")\n";
            return 1;
        }

        const std::string frame = "frame_000000";
        const std::vector<PointT> points = loadFramePoints(frame);
        if (points.empty()) {
            std::cerr << "benchmark: " << frame << "/points.bin is empty\n";
            return 1;
        }
        const int num_points = static_cast<int>(points.size());

        OccupancyPacket out;
        sscrs::SscRsProfile profile;

        uint64_t timestamp_ns = 1000000ull;
        for (int i = 0; i < kWarmupIterations; ++i) {
            const uint64_t frame_id = static_cast<uint64_t>(i);
            if (!engine.infer(points.data(), num_points, frame_id, timestamp_ns,
                              out, &profile)) {
                std::cerr << "benchmark: warmup infer failed at iteration " << i
                          << "\n";
                return 1;
            }
            if (!verifyOutput(out, frame_id, timestamp_ns, "warmup", i)) {
                return 1;
            }
            timestamp_ns += 1000000ull;
        }

        double preprocess_sum = 0.0;
        double semantic_sum = 0.0;
        double dense_sum = 0.0;
        double argmax_sum = 0.0;
        double total_sum = 0.0;

        for (int i = 0; i < kTimedIterations; ++i) {
            const uint64_t frame_id = static_cast<uint64_t>(1000 + i);
            profile = sscrs::SscRsProfile{};
            if (!engine.infer(points.data(), num_points, frame_id, timestamp_ns,
                              out, &profile)) {
                std::cerr << "benchmark: timed infer failed at iteration " << i
                          << "\n";
                return 1;
            }
            if (!verifyOutput(out, frame_id, timestamp_ns, "timed", i)) {
                return 1;
            }
            preprocess_sum += profile.preprocess_ms;
            semantic_sum += profile.semantic_ms;
            dense_sum += profile.dense_ms;
            argmax_sum += profile.argmax_ms;
            total_sum += profile.total_ms;
            timestamp_ns += 1000000ull;
        }

        const double preprocess_avg = preprocess_sum / kTimedIterations;
        const double semantic_avg = semantic_sum / kTimedIterations;
        const double dense_avg = dense_sum / kTimedIterations;
        const double argmax_avg = argmax_sum / kTimedIterations;
        const double total_avg = total_sum / kTimedIterations;

        if (!(total_avg > 0.0)) {
            std::cerr << "benchmark: invalid average total latency "
                      << total_avg << "\n";
            return 1;
        }
        const double fps = 1000.0 / total_avg;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "stage=preprocess ms=" << preprocess_avg << "\n";
        std::cout << "stage=semantic ms=" << semantic_avg << "\n";
        std::cout << "stage=dense ms=" << dense_avg << "\n";
        std::cout << "stage=argmax ms=" << argmax_avg << "\n";
        std::cout << "stage=total ms=" << total_avg << "\n";
        std::cout << "FPS: " << fps << "\n";

        engine.shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "benchmark: exception: " << e.what() << "\n";
        return 1;
    }
}
