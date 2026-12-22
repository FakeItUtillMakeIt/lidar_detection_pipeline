#pragma once

#include "lidar_core/core/node.h"
#include <functional>
#include <memory>
#include <string>
#include <nlohmann/json.hpp>

namespace lidar_core {
namespace core {

using NodeCreator = std::function<std::shared_ptr<Node>(const nlohmann::json&)>;

class NodeFactory {
public:
    static NodeFactory& instance();

    void registerCreator(const std::string& type, NodeCreator creator);
    std::shared_ptr<Node> create(const std::string& type, const nlohmann::json& params);

private:
    NodeFactory();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace core
} // namespace lidar_core
