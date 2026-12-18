#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "lidar_core/core/packet.h"
#include "nodes/infer/common/tensorrt.hpp"
#include "nodes/infer/sscrs/device_buffer.hpp"
#include "nodes/infer/sscrs/preprocess.hpp"
#include "nodes/infer/sscrs/semantic_branch.hpp"

namespace sscrs {

struct SscRsConfig {
    std::string dense_engine_path;
    std::string weights_path;
};

struct SscRsProfile {
    float preprocess_ms = 0;
    float semantic_ms = 0;
    float dense_ms = 0;
    float argmax_ms = 0;
    float total_ms = 0;
};

// End-to-end SSC-RS inference engine: point cloud -> preprocess -> semantic
// branch -> DenseHead TensorRT engine -> per-voxel class labels.
class SscRsEngine {
  public:
    explicit SscRsEngine(const SscRsConfig& config);
    ~SscRsEngine();

    SscRsEngine(const SscRsEngine&) = delete;
    SscRsEngine& operator=(const SscRsEngine&) = delete;

    bool init();
    bool infer(const core::PointXYZI* points, int num_points,
               uint64_t frame_id, uint64_t timestamp_ns,
               core::OccupancyPacket& out, SscRsProfile* profile = nullptr);
    void shutdown();

  private:
    bool validateEngineBindings();

    SscRsConfig config_;
    std::shared_ptr<TensorRT::Engine> engine_;
    bool initialized_ = false;

    cudaStream_t stream_ = nullptr;
    cudaEvent_t events_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    int num_bindings_ = 0;
    int occupancy_idx_ = -1;
    int bev_dense_idx_ = -1;
    int sem_bev_idx_[3] = {-1, -1, -1};
    int logits_idx_ = -1;

    DeviceBuffer<float> dense_occupancy_;
    DeviceBuffer<float> logits_;
    DeviceBuffer<uint8_t> argmax_classes_;

    PreprocessOutput preprocess_out_;
    SemanticOutputs semantic_out_;
};

}  // namespace sscrs
