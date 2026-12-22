#pragma once
#include <nlohmann/json.hpp>
#include <cstdint>
#include <stdexcept>

namespace lidar_core::nodes {
inline uint64_t manifestTimeNs(const nlohmann::json& us) {
    if (!us.is_number_unsigned() || !us.get<uint64_t>() || us.get<uint64_t>() > UINT64_MAX / 1000)
        throw std::runtime_error("invalid sensor timestamp (expected positive microseconds)");
    return us.get<uint64_t>() * 1000;
}
}
