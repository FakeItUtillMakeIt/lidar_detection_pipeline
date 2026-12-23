#include "sscrs_engine.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sscrs {

thread_local StreamAllocator StreamAllocator::current{};

// Implemented in sscrs_engine_kernels.cu.
cudaError_t launchOccupancyToDenseKernel(const float* occupancy_xyz,
                                         float* dense_zyx,
                                         cudaStream_t stream);
cudaError_t launchArgmaxKernel(const float* logits, uint8_t* classes,
                               cudaStream_t stream);

namespace {

constexpr int kOccX = 256;
constexpr int kOccY = 256;
constexpr int kOccZ = 32;
constexpr size_t kSpatialNumel =
    static_cast<size_t>(kOccX) * kOccY * kOccZ;
constexpr size_t kOccupancyInputNumel =
    1u * 1u * kOccZ * kOccX * kOccY;
constexpr int kNumClasses = 20;
constexpr size_t kLogitsNumel =
    static_cast<size_t>(kNumClasses) * kSpatialNumel;
constexpr size_t kBevDenseNumel = 1u * 32u * 256u * 256u;
constexpr size_t kSemBevNumel[3] = {
    1u * 64u * 128u * 128u,
    1u * 128u * 64u * 64u,
    1u * 256u * 32u * 32u,
};

void logError(const std::string& message) {
    std::fprintf(stderr, "[SscRsEngine] %s\n", message.c_str());
}

bool fileExists(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    return file.good();
}

struct BindingSpec {
    const char* name;
    bool input;
    std::vector<int> dims;
    int numel;
    int* out_index;
};

}  // namespace

SscRsEngine::SscRsEngine(const SscRsConfig& config) : config_(config) {}

SscRsEngine::~SscRsEngine() { shutdown(); }

bool SscRsEngine::validateEngineBindings() {
    if (!engine_) {
        logError("engine is not loaded");
        return false;
    }
    const int num_bindings = engine_->num_bindings();
    if (num_bindings != 6) {
        logError("unexpected engine binding count: " + std::to_string(num_bindings) +
                 " (expected 6)");
        return false;
    }
    if (engine_->has_dynamic_dim()) {
        logError("engine has dynamic input dimensions; expected static shapes");
        return false;
    }

    BindingSpec specs[6] = {
        {"occupancy", true, {1, 1, 32, 256, 256},
         static_cast<int>(kOccupancyInputNumel), &occupancy_idx_},
        {"bev_dense", true, {1, 32, 256, 256},
         static_cast<int>(kBevDenseNumel), &bev_dense_idx_},
        {"sem_bev_0", true, {1, 64, 128, 128},
         static_cast<int>(kSemBevNumel[0]), &sem_bev_idx_[0]},
        {"sem_bev_1", true, {1, 128, 64, 64},
         static_cast<int>(kSemBevNumel[1]), &sem_bev_idx_[1]},
        {"sem_bev_2", true, {1, 256, 32, 32},
         static_cast<int>(kSemBevNumel[2]), &sem_bev_idx_[2]},
        {"logits", false, {1, 20, 256, 256, 32},
         static_cast<int>(kLogitsNumel), &logits_idx_},
    };

    std::vector<bool> seen(static_cast<size_t>(num_bindings), false);
    for (const BindingSpec& spec : specs) {
        const int idx = engine_->findIndex(spec.name);
        if (idx < 0) {
            logError(std::string("Missing binding: ") + spec.name);
            return false;
        }
        if (idx >= num_bindings) {
            logError(std::string("invalid binding index for ") + spec.name + ": " +
                     std::to_string(idx));
            return false;
        }
        if (seen[static_cast<size_t>(idx)]) {
            logError(std::string("duplicate binding index for ") + spec.name);
            return false;
        }
        seen[static_cast<size_t>(idx)] = true;
        if (engine_->is_input(idx) != spec.input) {
            logError(std::string("binding direction mismatch for ") + spec.name);
            return false;
        }
        if (engine_->dtype(idx) != TensorRT::DType::FLOAT) {
            logError(std::string("binding dtype mismatch for ") + spec.name);
            return false;
        }
        if (engine_->static_dims(idx) != spec.dims ||
            engine_->run_dims(idx) != spec.dims) {
            logError(std::string("binding shape mismatch for ") + spec.name);
            return false;
        }
        if (engine_->numel(idx) != spec.numel) {
            logError(std::string("binding numel mismatch for ") + spec.name);
            return false;
        }
        *spec.out_index = idx;
    }
    for (int i = 0; i < num_bindings; ++i) {
        if (!seen[static_cast<size_t>(i)]) {
            logError("unexpected extra engine binding at index " +
                     std::to_string(i));
            return false;
        }
    }
    num_bindings_ = num_bindings;
    return true;
}

bool SscRsEngine::init() {
    // Start from a clean state so repeated init()/shutdown() calls and retries
    // after failure are safe and never inherit stale engine state.
    shutdown();

    if (!fileExists(config_.weights_path)) {
        logError("weights file not found: " + config_.weights_path);
        return false;
    }
    if (!fileExists(config_.dense_engine_path)) {
        logError("dense engine file not found: " + config_.dense_engine_path);
        return false;
    }

    try {
        if (!WeightStore::global().load(config_.weights_path)) {
            logError("failed to load weights: " + config_.weights_path);
            return false;
        }

        engine_ = TensorRT::load(config_.dense_engine_path);
        if (!engine_) {
            logError("failed to load dense engine: " + config_.dense_engine_path);
            shutdown();
            return false;
        }

        if (!validateEngineBindings()) {
            shutdown();
            return false;
        }

        cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            logError(std::string("cudaStreamCreate failed: ") +
                     cudaGetErrorString(err));
            shutdown();
            return false;
        }

        // A private pool keeps the device-wide default pool policy untouched.
        int device = 0, supported = 0;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) == cudaSuccess &&
            supported) {
            cudaMemPoolProps props{};
            props.allocType = cudaMemAllocationTypePinned;
            props.location = {cudaMemLocationTypeDevice, device};
            uint64_t retain = 128ULL << 20;
            if (cudaMemPoolCreate(&pool_, &props) != cudaSuccess ||
                cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &retain) != cudaSuccess) {
                if (pool_) cudaMemPoolDestroy(pool_);
                pool_ = nullptr;
                (void)cudaGetLastError();
            }
        }

        for (int i = 0; i < 5; ++i) {
            err = cudaEventCreate(&events_[i]);
            if (err != cudaSuccess) {
                logError(std::string("cudaEventCreate failed: ") +
                         cudaGetErrorString(err));
                shutdown();
                return false;
            }
        }

        dense_occupancy_.resize(kOccupancyInputNumel);
        logits_.resize(kLogitsNumel);
        argmax_classes_.resize(kSpatialNumel);
        preprocess_out_.occupancy.resize(kSpatialNumel);
        semantic_out_.bev_dense.resize(kBevDenseNumel);
        semantic_out_.sem_bev[0].resize(kSemBevNumel[0]);
        semantic_out_.sem_bev[1].resize(kSemBevNumel[1]);
        semantic_out_.sem_bev[2].resize(kSemBevNumel[2]);

        initialized_ = true;
        return true;
    } catch (const std::exception& e) {
        logError(std::string("init failed: ") + e.what());
        shutdown();
        return false;
    }
}

void SscRsEngine::shutdown() {
    initialized_ = false;
    if (stream_) (void)cudaStreamSynchronize(stream_);
    engine_.reset();

    for (int i = 0; i < 5; ++i) {
        if (events_[i] != nullptr) {
            (void)cudaEventDestroy(events_[i]);
            events_[i] = nullptr;
        }
    }

    dense_occupancy_.resize(0);
    logits_.resize(0);
    argmax_classes_.resize(0);

    preprocess_out_.occupancy.resize(0);
    preprocess_out_.vfe.channels = 0;
    preprocess_out_.vfe.num_voxels = 0;
    preprocess_out_.vfe.features.resize(0);
    preprocess_out_.vfe.coords.resize(0);
    preprocess_out_.num_filtered = 0;
    preprocess_out_.full_coord.resize(0);
    for (int i = 0; i < 3; ++i) {
        preprocess_out_.scale_bxyz[i].resize(0);
    }

    semantic_out_.bev_dense.resize(0);
    for (int i = 0; i < 3; ++i) {
        semantic_out_.sem_bev[i].resize(0);
    }

    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
        const cudaError_t err = cudaStreamDestroy(stream_);
        if (err != cudaSuccess) {
            logError(std::string("cudaStreamDestroy failed: ") +
                     cudaGetErrorString(err));
        }
        stream_ = nullptr;
    }
    if (pool_) {
        cudaMemPoolDestroy(pool_);
        pool_ = nullptr;
    }

    num_bindings_ = 0;
    occupancy_idx_ = -1;
    bev_dense_idx_ = -1;
    sem_bev_idx_[0] = -1;
    sem_bev_idx_[1] = -1;
    sem_bev_idx_[2] = -1;
    logits_idx_ = -1;
}

bool SscRsEngine::infer(const core::PointXYZI* points, int num_points,
                        uint64_t frame_id, uint64_t timestamp_ns,
                        core::OccupancyPacket& out, SscRsProfile* profile) {
    if (!initialized_ || !engine_ || stream_ == nullptr) {
        logError("infer called before successful init");
        return false;
    }
    if (profile != nullptr) {
        *profile = SscRsProfile{};
    }
    const bool profiling = profile != nullptr;

    auto recordEvent = [&](int index) -> bool {
        if (!profiling) {
            return true;
        }
        const cudaError_t err = cudaEventRecord(events_[index], stream_);
        if (err != cudaSuccess) {
            logError(std::string("cudaEventRecord failed: ") +
                     cudaGetErrorString(err));
            return false;
        }
        return true;
    };

    try {
        AllocationScope allocations(stream_, pool_);
        if (!recordEvent(0)) {
            return false;
        }

        if (!preprocessPointCloud(points, num_points, WeightStore::global(),
                                  preprocess_out_, stream_)) {
            logError("preprocessPointCloud failed");
            return false;
        }
        if (!recordEvent(1)) {
            return false;
        }

        SemanticInputs semantic_inputs;
        semantic_inputs.vfe = &preprocess_out_.vfe;
        semantic_inputs.d_full_coord = preprocess_out_.full_coord.data();
        for (int i = 0; i < 3; ++i) {
            semantic_inputs.d_scale_bxyz[i] = preprocess_out_.scale_bxyz[i].data();
        }
        semantic_inputs.num_points = preprocess_out_.num_filtered;

        if (!semanticBranchForward(semantic_inputs, WeightStore::global(),
                                   semantic_out_, stream_)) {
            logError("semanticBranchForward failed");
            return false;
        }
        if (!recordEvent(2)) {
            return false;
        }

        if (preprocess_out_.occupancy.size() != kSpatialNumel ||
            preprocess_out_.occupancy.data() == nullptr) {
            logError("preprocess occupancy buffer is not allocated");
            return false;
        }
        if (semantic_out_.bev_dense.size() != kBevDenseNumel ||
            semantic_out_.bev_dense.data() == nullptr) {
            logError("semantic bev_dense buffer size mismatch");
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (semantic_out_.sem_bev[i].size() != kSemBevNumel[i] ||
                semantic_out_.sem_bev[i].data() == nullptr) {
                logError("semantic sem_bev[" + std::to_string(i) +
                         "] buffer size mismatch");
                return false;
            }
        }
        if (dense_occupancy_.size() != kOccupancyInputNumel ||
            logits_.size() != kLogitsNumel ||
            argmax_classes_.size() != kSpatialNumel) {
            logError("engine working buffers are not allocated");
            return false;
        }

        cudaError_t err = launchOccupancyToDenseKernel(
            preprocess_out_.occupancy.data(), dense_occupancy_.data(), stream_);
        if (err != cudaSuccess) {
            logError(std::string("occupancy conversion kernel launch failed: ") +
                     cudaGetErrorString(err));
            return false;
        }

        std::vector<const void*> bindings(static_cast<size_t>(num_bindings_),
                                          nullptr);
        bindings[static_cast<size_t>(occupancy_idx_)] = dense_occupancy_.data();
        bindings[static_cast<size_t>(bev_dense_idx_)] =
            semantic_out_.bev_dense.data();
        for (int i = 0; i < 3; ++i) {
            bindings[static_cast<size_t>(sem_bev_idx_[i])] =
                semantic_out_.sem_bev[i].data();
        }
        bindings[static_cast<size_t>(logits_idx_)] = logits_.data();

        if (!engine_->forward(bindings, stream_)) {
            logError("TensorRT engine forward failed");
            (void)cudaStreamSynchronize(stream_);
            return false;
        }
        if (!recordEvent(3)) {
            return false;
        }

        err = launchArgmaxKernel(logits_.data(), argmax_classes_.data(), stream_);
        if (err != cudaSuccess) {
            logError(std::string("argmax kernel launch failed: ") +
                     cudaGetErrorString(err));
            return false;
        }

        out.classes.resize(kSpatialNumel);
        err = cudaMemcpyAsync(out.classes.data(), argmax_classes_.data(),
                              kSpatialNumel * sizeof(uint8_t),
                              cudaMemcpyDeviceToHost, stream_);
        if (err != cudaSuccess) {
            logError(std::string("class D2H copy failed: ") +
                     cudaGetErrorString(err));
            return false;
        }
        if (!recordEvent(4)) {
            return false;
        }

        err = cudaStreamSynchronize(stream_);
        if (err != cudaSuccess) {
            logError(std::string("infer stream synchronize failed: ") +
                     cudaGetErrorString(err));
            return false;
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            logError(std::string("infer CUDA error: ") + cudaGetErrorString(err));
            return false;
        }

        out.frame_id = frame_id;
        out.timestamp_ns = timestamp_ns;

        if (profiling) {
            float preprocess_ms = 0.0f;
            float semantic_ms = 0.0f;
            float dense_ms = 0.0f;
            float argmax_ms = 0.0f;
            float total_ms = 0.0f;
            err = cudaEventElapsedTime(&preprocess_ms, events_[0], events_[1]);
            if (err == cudaSuccess) {
                err = cudaEventElapsedTime(&semantic_ms, events_[1], events_[2]);
            }
            if (err == cudaSuccess) {
                err = cudaEventElapsedTime(&dense_ms, events_[2], events_[3]);
            }
            if (err == cudaSuccess) {
                err = cudaEventElapsedTime(&argmax_ms, events_[3], events_[4]);
            }
            if (err == cudaSuccess) {
                err = cudaEventElapsedTime(&total_ms, events_[0], events_[4]);
            }
            if (err != cudaSuccess) {
                logError(std::string("cudaEventElapsedTime failed: ") +
                         cudaGetErrorString(err));
                return false;
            }
            profile->preprocess_ms = preprocess_ms;
            profile->semantic_ms = semantic_ms;
            profile->dense_ms = dense_ms;
            profile->argmax_ms = argmax_ms;
            profile->total_ms = total_ms;
        }
        return true;
    } catch (const std::exception& e) {
        logError(std::string("infer failed: ") + e.what());
        (void)cudaStreamSynchronize(stream_);
        return false;
    }
}

}  // namespace sscrs
