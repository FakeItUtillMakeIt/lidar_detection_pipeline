#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "fixture_io.hpp"
#include "nodes/perception/occupancy/sscrs/weights.hpp"

namespace {

namespace fs = std::filesystem;

struct TensorSpec {
    std::string name;
    std::vector<uint32_t> dims;
    std::vector<float> data;
};

void appendU32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void appendU64(std::vector<uint8_t>& out, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFFu));
    }
}

std::vector<uint8_t> makeWeightsBytes(const std::vector<TensorSpec>& tensors,
                                      const char magic[4] = "SSCR",
                                      uint32_t version = 1) {
    std::vector<uint8_t> out;
    out.insert(out.end(), magic, magic + 4);
    appendU32(out, version);
    appendU32(out, static_cast<uint32_t>(tensors.size()));
    for (const TensorSpec& tensor : tensors) {
        appendU32(out, static_cast<uint32_t>(tensor.name.size()));
        out.insert(out.end(), tensor.name.begin(), tensor.name.end());
        appendU32(out, static_cast<uint32_t>(tensor.dims.size()));
        for (uint32_t dim : tensor.dims) {
            appendU32(out, dim);
        }
        appendU64(out, static_cast<uint64_t>(tensor.data.size()));
        const size_t offset = out.size();
        out.resize(offset + tensor.data.size() * sizeof(float));
        if (!tensor.data.empty()) {
            std::memcpy(out.data() + offset, tensor.data.data(),
                        tensor.data.size() * sizeof(float));
        }
    }
    return out;
}

class TempDir {
  public:
    TempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t stamp = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const uint64_t id = counter.fetch_add(1);
        path_ = fs::temp_directory_path() /
                ("sscrs_test_weights_" + std::to_string(stamp) + "_" + std::to_string(id));
        fs::create_directories(path_);
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    const fs::path& path() const { return path_; }

  private:
    fs::path path_;
};

std::string writeBytes(const fs::path& dir, const std::string& name,
                       const std::vector<uint8_t>& bytes) {
    const fs::path file_path = dir / name;
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(out.is_open()) << "Failed to open " << file_path;
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.close();
    EXPECT_TRUE(out.good()) << "Failed to write " << file_path;
    return file_path.string();
}

}  // namespace

TEST(WeightStore, LoadsTinyFileRoundTrip) {
    TempDir dir;
    const std::vector<float> a_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> b_data = {-1.5f, 0.0f, 0.25f, 42.0f};
    const std::vector<TensorSpec> tensors = {
        {"a.weight", {2, 3}, a_data},
        {"b.bias", {4}, b_data},
    };
    const std::string path = writeBytes(dir.path(), "tiny.bin", makeWeightsBytes(tensors));

    sscrs::WeightStore store;
    ASSERT_TRUE(store.load(path));
    EXPECT_TRUE(store.has("a.weight"));
    EXPECT_TRUE(store.has("b.bias"));
    EXPECT_FALSE(store.has("missing.weight"));

    EXPECT_EQ(store.shape("a.weight"), (std::vector<int>{2, 3}));
    EXPECT_EQ(store.shape("b.bias"), (std::vector<int>{4}));
    EXPECT_EQ(store.numel("a.weight"), 6);
    EXPECT_EQ(store.numel("b.bias"), 4);

    EXPECT_EQ(store.getDevicePtr("missing.weight"), nullptr);
    EXPECT_TRUE(store.shape("missing.weight").empty());
    EXPECT_EQ(store.numel("missing.weight"), 0);

    const float* d_a = store.getDevicePtr("a.weight");
    const float* d_b = store.getDevicePtr("b.bias");
    ASSERT_NE(d_a, nullptr);
    ASSERT_NE(d_b, nullptr);
    EXPECT_NE(d_a, d_b);

    std::vector<float> host_a(a_data.size(), 0.0f);
    std::vector<float> host_b(b_data.size(), 0.0f);
    ASSERT_EQ(cudaMemcpy(host_a.data(), d_a, a_data.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(host_b.data(), d_b, b_data.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(host_a, a_data);
    EXPECT_EQ(host_b, b_data);
}

TEST(WeightStore, RejectsBadFiles) {
    TempDir dir;
    const std::vector<TensorSpec> valid_tensors = {
        {"a.weight", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}},
    };
    const std::vector<uint8_t> valid_bytes = makeWeightsBytes(valid_tensors);
    const std::string valid_path = writeBytes(dir.path(), "valid.bin", valid_bytes);

    sscrs::WeightStore store;
    ASSERT_TRUE(store.load(valid_path));
    ASSERT_TRUE(store.has("a.weight"));

    std::vector<uint8_t> bad_magic = valid_bytes;
    bad_magic[0] = 'X';
    const std::string bad_magic_path = writeBytes(dir.path(), "bad_magic.bin", bad_magic);
    EXPECT_FALSE(store.load(bad_magic_path));
    EXPECT_TRUE(store.has("a.weight"));

    std::vector<uint8_t> truncated = valid_bytes;
    truncated.resize(truncated.size() - 4);
    const std::string truncated_path = writeBytes(dir.path(), "truncated.bin", truncated);
    EXPECT_FALSE(store.load(truncated_path));
    EXPECT_TRUE(store.has("a.weight"));

    std::vector<uint8_t> short_header = valid_bytes;
    short_header.resize(8);
    const std::string short_header_path = writeBytes(dir.path(), "short_header.bin", short_header);
    EXPECT_FALSE(store.load(short_header_path));
    EXPECT_TRUE(store.has("a.weight"));

    const std::vector<TensorSpec> duplicate_tensors = {
        {"dup.weight", {2}, {1.0f, 2.0f}},
        {"dup.weight", {2}, {3.0f, 4.0f}},
    };
    const std::string duplicate_path =
        writeBytes(dir.path(), "duplicate.bin", makeWeightsBytes(duplicate_tensors));
    EXPECT_FALSE(store.load(duplicate_path));
    EXPECT_FALSE(store.has("dup.weight"));
    EXPECT_TRUE(store.has("a.weight"));

    const std::string missing_path = (dir.path() / "does_not_exist.bin").string();
    EXPECT_FALSE(store.load(missing_path));
    EXPECT_TRUE(store.has("a.weight"));
}

TEST(WeightStore, LoadsRealWeights) {
    const std::string path = assetPath("export/sscrs_weights.bin");
    ASSERT_TRUE(fs::exists(path))
        << "Missing exported weights file: " << path
        << "\nGenerate it with:\n"
        << "  external/sscrs_ref/venv/bin/python tools/export/sscrs_export.py \\\n"
        << "    --weights assets/sscrs_assets/weights/weights_epoch_035.pth \\\n"
        << "    --out assets/sscrs_assets/export/sscrs_weights.bin";

    sscrs::WeightStore& store = sscrs::WeightStore::global();
    ASSERT_TRUE(store.load(path)) << "Failed to load real weights: " << path;

    struct Expected {
        const char* name;
        std::vector<int> shape;
        int64_t numel;
    };
    const std::vector<Expected> expected = {
        {"preprocess.aggfusion.weight", {32, 32}, 32 * 32},
        {"preprocess.aggtopmeanproj.weight", {32, 6}, 32 * 6},
        {"sem_branch.conv1_block.spconv_layers.0.layers_in.0.weight",
         {32, 1, 1, 1, 32},
         32 * 1 * 1 * 1 * 32},
        {"com_branch.in_layer.weight", {16, 1, 7, 7, 7}, 16 * 1 * 7 * 7 * 7},
    };

    for (const Expected& item : expected) {
        EXPECT_TRUE(store.has(item.name)) << "Missing weight: " << item.name;
        EXPECT_EQ(store.shape(item.name), item.shape) << "Shape mismatch for " << item.name;
        EXPECT_EQ(store.numel(item.name), item.numel) << "Numel mismatch for " << item.name;
        EXPECT_NE(store.getDevicePtr(item.name), nullptr) << "Null device ptr for " << item.name;
    }
    EXPECT_FALSE(store.has("definitely.not.a.weight"));
}
