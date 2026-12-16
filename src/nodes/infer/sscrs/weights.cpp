#include "nodes/infer/sscrs/weights.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <utility>

namespace sscrs {

namespace {

void logError(const std::string& message) {
    std::fprintf(stderr, "[WeightStore] %s\n", message.c_str());
}

class ByteReader {
  public:
    ByteReader(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}

    size_t remaining() const { return size_ - pos_; }
    size_t pos() const { return pos_; }

    bool readU32(uint32_t& out) {
        if (remaining() < sizeof(uint32_t)) {
            return false;
        }
        const uint8_t* p = data_ + pos_;
        out = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
              (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        pos_ += sizeof(uint32_t);
        return true;
    }

    bool readU64(uint64_t& out) {
        if (remaining() < sizeof(uint64_t)) {
            return false;
        }
        const uint8_t* p = data_ + pos_;
        uint64_t value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= static_cast<uint64_t>(p[i]) << (8 * i);
        }
        out = value;
        pos_ += sizeof(uint64_t);
        return true;
    }

    bool readBytes(void* dst, size_t count) {
        if (remaining() < count) {
            return false;
        }
        if (count > 0) {
            std::memcpy(dst, data_ + pos_, count);
            pos_ += count;
        }
        return true;
    }

    bool skip(size_t count) {
        if (remaining() < count) {
            return false;
        }
        pos_ += count;
        return true;
    }

  private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
};

struct ParsedTensor {
    std::string name;
    std::vector<int> shape;
    int64_t numel = 0;
    size_t data_offset = 0;
};

}  // namespace

WeightStore::WeightStore() = default;

WeightStore::~WeightStore() {
    std::lock_guard<std::mutex> lock(mutex_);
    freeEntries(entries_);
}

WeightStore& WeightStore::global() {
    static WeightStore instance;
    return instance;
}

void WeightStore::freeEntries(EntryMap& entries) {
    for (auto& item : entries) {
        if (item.second.device_ptr != nullptr) {
            cudaFree(item.second.device_ptr);
            item.second.device_ptr = nullptr;
        }
    }
    entries.clear();
}

bool WeightStore::load(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        logError("Failed to open weights file: " + path);
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff end_pos = file.tellg();
    if (end_pos < 0) {
        logError("Failed to determine weights file size: " + path);
        return false;
    }
    file.seekg(0, std::ios::beg);
    if (!file.good()) {
        logError("Failed to seek weights file: " + path);
        return false;
    }
    const size_t file_size = static_cast<size_t>(end_pos);
    std::vector<uint8_t> bytes(file_size);
    if (file_size > 0 &&
        !file.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(file_size))) {
        logError("Failed to read weights file: " + path);
        return false;
    }

    ByteReader reader(bytes.data(), bytes.size());
    uint8_t magic[4] = {0, 0, 0, 0};
    if (!reader.readBytes(magic, sizeof(magic))) {
        logError("Truncated weights file (missing magic): " + path);
        return false;
    }
    if (magic[0] != 'S' || magic[1] != 'S' || magic[2] != 'C' || magic[3] != 'R') {
        logError("Invalid weights magic (expected 'SSCR'): " + path);
        return false;
    }

    uint32_t version = 0;
    uint32_t num_tensors = 0;
    if (!reader.readU32(version) || !reader.readU32(num_tensors)) {
        logError("Truncated weights file header: " + path);
        return false;
    }
    if (version != 1) {
        logError("Unsupported weights version " + std::to_string(version) +
                 " (expected 1): " + path);
        return false;
    }

    std::vector<ParsedTensor> parsed;
    std::unordered_set<std::string> seen_names;
    for (uint32_t index = 0; index < num_tensors; ++index) {
        uint32_t name_len = 0;
        if (!reader.readU32(name_len)) {
            logError("Truncated weights file at tensor " + std::to_string(index) + ": " + path);
            return false;
        }
        if (name_len == 0) {
            logError("Empty tensor name at index " + std::to_string(index) + ": " + path);
            return false;
        }
        if (static_cast<size_t>(name_len) > reader.remaining()) {
            logError("Truncated tensor name at index " + std::to_string(index) + ": " + path);
            return false;
        }
        ParsedTensor tensor;
        tensor.name.resize(name_len);
        if (!reader.readBytes(&tensor.name[0], name_len)) {
            logError("Truncated tensor name at index " + std::to_string(index) + ": " + path);
            return false;
        }
        if (!seen_names.insert(tensor.name).second) {
            logError("Duplicate tensor name in weights file: " + tensor.name);
            return false;
        }

        uint32_t ndim = 0;
        if (!reader.readU32(ndim)) {
            logError("Truncated ndim for tensor " + tensor.name + ": " + path);
            return false;
        }
        if (static_cast<size_t>(ndim) > reader.remaining() / sizeof(uint32_t)) {
            logError("Truncated dims for tensor " + tensor.name + ": " + path);
            return false;
        }
        tensor.shape.reserve(ndim);
        uint64_t product = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            uint32_t dim = 0;
            if (!reader.readU32(dim)) {
                logError("Truncated dim for tensor " + tensor.name + ": " + path);
                return false;
            }
            if (dim > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                logError("Tensor dimension too large for " + tensor.name + ": " + path);
                return false;
            }
            if (dim == 0) {
                product = 0;
            } else if (product != 0) {
                if (product > std::numeric_limits<uint64_t>::max() / dim) {
                    logError("Tensor shape overflow for " + tensor.name + ": " + path);
                    return false;
                }
                product *= dim;
            }
            tensor.shape.push_back(static_cast<int>(dim));
        }

        uint64_t numel = 0;
        if (!reader.readU64(numel)) {
            logError("Truncated numel for tensor " + tensor.name + ": " + path);
            return false;
        }
        if (numel != product) {
            logError("Tensor numel does not match shape for " + tensor.name + ": " + path);
            return false;
        }
        if (numel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            logError("Tensor numel too large for " + tensor.name + ": " + path);
            return false;
        }
        if (numel > static_cast<uint64_t>(reader.remaining() / sizeof(float))) {
            logError("Truncated data for tensor " + tensor.name + ": " + path);
            return false;
        }
        tensor.numel = static_cast<int64_t>(numel);
        tensor.data_offset = reader.pos();
        if (!reader.skip(static_cast<size_t>(numel) * sizeof(float))) {
            logError("Truncated data for tensor " + tensor.name + ": " + path);
            return false;
        }
        parsed.push_back(std::move(tensor));
    }

    if (reader.remaining() != 0) {
        logError("Unexpected trailing bytes in weights file: " + path);
        return false;
    }

    EntryMap new_entries;
    new_entries.reserve(parsed.size());
    for (const ParsedTensor& tensor : parsed) {
        Entry entry;
        entry.shape = tensor.shape;
        entry.numel = tensor.numel;
        entry.device_ptr = nullptr;
        if (tensor.numel > 0) {
            const size_t num_bytes = static_cast<size_t>(tensor.numel) * sizeof(float);
            void* raw_ptr = nullptr;
            cudaError_t err = cudaMalloc(&raw_ptr, num_bytes);
            if (err != cudaSuccess) {
                logError("cudaMalloc failed for tensor " + tensor.name + " (" +
                         std::to_string(num_bytes) + " bytes): " +
                         cudaGetErrorString(err));
                freeEntries(new_entries);
                return false;
            }
            entry.device_ptr = static_cast<float*>(raw_ptr);
            err = cudaMemcpy(entry.device_ptr, bytes.data() + tensor.data_offset, num_bytes,
                             cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                logError("cudaMemcpy failed for tensor " + tensor.name + ": " +
                         cudaGetErrorString(err));
                cudaFree(entry.device_ptr);
                freeEntries(new_entries);
                return false;
            }
        }
        new_entries.emplace(tensor.name, std::move(entry));
    }

    freeEntries(entries_);
    entries_ = std::move(new_entries);
    return true;
}

bool WeightStore::has(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.find(name) != entries_.end();
}

const float* WeightStore::getDevicePtr(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        return nullptr;
    }
    return it->second.device_ptr;
}

std::vector<int> WeightStore::shape(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        return {};
    }
    return it->second.shape;
}

int64_t WeightStore::numel(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        return 0;
    }
    return it->second.numel;
}

}  // namespace sscrs
