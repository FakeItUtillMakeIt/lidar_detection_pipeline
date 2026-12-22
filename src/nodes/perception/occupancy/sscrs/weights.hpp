#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sscrs {

// Loads SSC-RS binary weights (format "SSCR" v1) and keeps a GPU copy of every
// floating-point tensor keyed by its original PyTorch state_dict name.
class WeightStore {
  public:
    WeightStore();
    ~WeightStore();

    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;
    WeightStore(WeightStore&&) = delete;
    WeightStore& operator=(WeightStore&&) = delete;

    static WeightStore& global();

    // Parses and validates the whole file before replacing existing state.
    // On any error, logs a reason, returns false, and preserves prior state.
    bool load(const std::string& path);

    bool has(const std::string& name) const;
    const float* getDevicePtr(const std::string& name) const;
    std::vector<int> shape(const std::string& name) const;
    int64_t numel(const std::string& name) const;

  private:
    struct Entry {
        std::vector<int> shape;
        int64_t numel = 0;
        float* device_ptr = nullptr;
    };

    using EntryMap = std::unordered_map<std::string, Entry>;

    static void freeEntries(EntryMap& entries);

    mutable std::mutex mutex_;
    EntryMap entries_;
};

}  // namespace sscrs
