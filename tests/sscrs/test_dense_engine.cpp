#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "nodes/infer/common/tensorrt.hpp"

namespace {

constexpr size_t kOccupancyNumel = 1u * 1u * 32u * 256u * 256u;
constexpr size_t kBevDenseNumel = 1u * 32u * 256u * 256u;
constexpr size_t kSemBev0Numel = 1u * 64u * 128u * 128u;
constexpr size_t kSemBev1Numel = 1u * 128u * 64u * 64u;
constexpr size_t kSemBev2Numel = 1u * 256u * 32u * 32u;
constexpr size_t kLogitsNumel = 1u * 20u * 256u * 256u * 32u;
constexpr size_t kPredSpatialNumel = 256u * 256u * 32u;

class DeviceBuffer {
 public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
        const cudaError_t err = cudaMalloc(&ptr_, bytes_);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void copyFromHost(const void* src) {
        const cudaError_t err =
            cudaMemcpy(ptr_, src, bytes_, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(err));
        }
    }

    void copyToHost(void* dst) {
        const cudaError_t err =
            cudaMemcpy(dst, ptr_, bytes_, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(err));
        }
    }

    void* get() const { return ptr_; }

 private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

std::vector<float> loadFloatFixture(const std::string& rel_path, size_t expected_numel) {
    const std::vector<float> data = readFloatBin(fixturePath(rel_path));
    if (data.size() != expected_numel) {
        throw std::runtime_error(
            rel_path + " element count mismatch: got " + std::to_string(data.size()) +
            ", expected " + std::to_string(expected_numel));
    }
    return data;
}

void expectTensor(const std::shared_ptr<TensorRT::Engine>& engine,
                  const std::string& name,
                  bool expect_input,
                  const std::vector<int>& expected_dims,
                  int expected_numel) {
    ASSERT_NE(engine, nullptr);
    const int idx = engine->index(name);
    EXPECT_EQ(engine->is_input(idx), expect_input) << name;
    EXPECT_EQ(engine->dtype(idx), TensorRT::DType::FLOAT) << name;
    EXPECT_EQ(engine->static_dims(idx), expected_dims) << name;
    EXPECT_EQ(engine->run_dims(idx), expected_dims) << name;
    EXPECT_EQ(engine->numel(idx), expected_numel) << name;
}

}  // namespace

TEST(DenseHeadEngine, MatchesGoldenArgmax) {
    const std::string engine_path = assetPath("export/dense_head.engine");
    std::shared_ptr<TensorRT::Engine> engine = TensorRT::load(engine_path);
    ASSERT_NE(engine, nullptr) << "Failed to load engine: " << engine_path;

    ASSERT_EQ(engine->num_bindings(), 6);
    EXPECT_FALSE(engine->has_dynamic_dim());

    expectTensor(engine, "occupancy", true, {1, 1, 32, 256, 256},
                 static_cast<int>(kOccupancyNumel));
    expectTensor(engine, "bev_dense", true, {1, 32, 256, 256},
                 static_cast<int>(kBevDenseNumel));
    expectTensor(engine, "sem_bev_0", true, {1, 64, 128, 128},
                 static_cast<int>(kSemBev0Numel));
    expectTensor(engine, "sem_bev_1", true, {1, 128, 64, 64},
                 static_cast<int>(kSemBev1Numel));
    expectTensor(engine, "sem_bev_2", true, {1, 256, 32, 32},
                 static_cast<int>(kSemBev2Numel));
    expectTensor(engine, "logits", false, {1, 20, 256, 256, 32},
                 static_cast<int>(kLogitsNumel));

    const std::string frame = "frame_000000/dense_inputs/";
    const std::vector<float> occupancy =
        loadFloatFixture(frame + "occupancy_input.bin", kOccupancyNumel);
    const std::vector<float> bev_dense =
        loadFloatFixture(frame + "bev_dense_input.bin", kBevDenseNumel);
    const std::vector<float> sem_bev_0 =
        loadFloatFixture(frame + "sem_bev_0_input.bin", kSemBev0Numel);
    const std::vector<float> sem_bev_1 =
        loadFloatFixture(frame + "sem_bev_1_input.bin", kSemBev1Numel);
    const std::vector<float> sem_bev_2 =
        loadFloatFixture(frame + "sem_bev_2_input.bin", kSemBev2Numel);

    DeviceBuffer d_occupancy(kOccupancyNumel * sizeof(float));
    DeviceBuffer d_bev_dense(kBevDenseNumel * sizeof(float));
    DeviceBuffer d_sem_bev_0(kSemBev0Numel * sizeof(float));
    DeviceBuffer d_sem_bev_1(kSemBev1Numel * sizeof(float));
    DeviceBuffer d_sem_bev_2(kSemBev2Numel * sizeof(float));
    DeviceBuffer d_logits(kLogitsNumel * sizeof(float));

    d_occupancy.copyFromHost(occupancy.data());
    d_bev_dense.copyFromHost(bev_dense.data());
    d_sem_bev_0.copyFromHost(sem_bev_0.data());
    d_sem_bev_1.copyFromHost(sem_bev_1.data());
    d_sem_bev_2.copyFromHost(sem_bev_2.data());

    std::vector<const void*> bindings(static_cast<size_t>(engine->num_bindings()),
                                      nullptr);
    bindings[static_cast<size_t>(engine->index("occupancy"))] = d_occupancy.get();
    bindings[static_cast<size_t>(engine->index("bev_dense"))] = d_bev_dense.get();
    bindings[static_cast<size_t>(engine->index("sem_bev_0"))] = d_sem_bev_0.get();
    bindings[static_cast<size_t>(engine->index("sem_bev_1"))] = d_sem_bev_1.get();
    bindings[static_cast<size_t>(engine->index("sem_bev_2"))] = d_sem_bev_2.get();
    bindings[static_cast<size_t>(engine->index("logits"))] = d_logits.get();

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    const bool ok = engine->forward(bindings, stream);
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    const cudaError_t launch_err = cudaGetLastError();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    ASSERT_TRUE(ok) << "TensorRT engine forward returned false";
    ASSERT_EQ(sync_err, cudaSuccess) << cudaGetErrorString(sync_err);
    ASSERT_EQ(launch_err, cudaSuccess) << cudaGetErrorString(launch_err);

    std::vector<float> logits(kLogitsNumel);
    d_logits.copyToHost(logits.data());

    const std::vector<uint8_t> ref_argmax =
        readU8Bin(fixturePath("frame_000000/pred_argmax.bin"));
    ASSERT_EQ(ref_argmax.size(), kPredSpatialNumel);

    size_t matches = 0;
    size_t nonfinite = 0;
    for (size_t s = 0; s < kPredSpatialNumel; ++s) {
        int best_class = 0;
        float best_val = logits[s];
        bool row_finite = std::isfinite(best_val);
        for (int c = 1; c < 20; ++c) {
            const float val = logits[static_cast<size_t>(c) * kPredSpatialNumel + s];
            if (!std::isfinite(val)) {
                row_finite = false;
                continue;
            }
            if (val > best_val) {
                best_val = val;
                best_class = c;
            }
        }
        if (!row_finite) {
            ++nonfinite;
        }
        if (best_class == static_cast<int>(ref_argmax[s])) {
            ++matches;
        }
    }

    const double agreement =
        static_cast<double>(matches) / static_cast<double>(kPredSpatialNumel);
    std::cout << "[dense_engine] argmax agreement = " << agreement << " ("
              << matches << "/" << kPredSpatialNumel
              << "), nonfinite logits rows = " << nonfinite << std::endl;
    EXPECT_EQ(nonfinite, 0u);
    EXPECT_GE(agreement, 0.99);
}

TEST(DenseHeadEngine, MissingEngineFails) {
    const std::string missing_path =
        assetPath("export/__missing_dense_head_engine__.engine");
    std::shared_ptr<TensorRT::Engine> engine = TensorRT::load(missing_path);
    EXPECT_EQ(engine, nullptr);
}
