#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Helpers for locating SSC-RS golden fixtures/assets and reading raw little-endian
// binary tensors (host byte order is assumed little-endian).
inline std::string sscrsAssetsRoot() {
    const char* env = std::getenv("SSCRS_ASSETS");
    if (env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    return "sscrs_assets";
}

inline std::string sscrsJoinPath(const std::string& root, const std::string& rel) {
    if (rel.empty()) {
        return root;
    }
    if (root.empty()) {
        return rel;
    }
    if (root.back() == '/') {
        return root + rel;
    }
    return root + "/" + rel;
}

inline std::string fixturePath(const std::string& rel) {
    return sscrsJoinPath(sscrsJoinPath(sscrsAssetsRoot(), "fixtures"), rel);
}

inline std::string assetPath(const std::string& rel) {
    return sscrsJoinPath(sscrsAssetsRoot(), rel);
}

template <typename T>
inline std::vector<T> readBin(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        throw std::runtime_error("Failed to determine size of binary file: " + path);
    }
    file.seekg(0, std::ios::beg);
    if (static_cast<uint64_t>(size) % sizeof(T) != 0) {
        throw std::runtime_error("Binary file size is not a multiple of element size: " + path);
    }
    std::vector<T> data(static_cast<size_t>(size) / sizeof(T));
    if (!data.empty()) {
        file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
        if (!file) {
            throw std::runtime_error("Failed to read binary file: " + path);
        }
    }
    return data;
}

inline std::vector<float> readFloatBin(const std::string& path) {
    return readBin<float>(path);
}

inline std::vector<int32_t> readIntBin(const std::string& path) {
    return readBin<int32_t>(path);
}

inline std::vector<uint8_t> readU8Bin(const std::string& path) {
    return readBin<uint8_t>(path);
}

template <typename T>
inline float maxAbsDiff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.empty() && b.empty()) {
        return 0.0f;
    }
    if (a.size() != b.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(static_cast<float>(a[i]) - static_cast<float>(b[i]));
        if (std::isnan(diff)) {
            return std::numeric_limits<float>::infinity();
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}
