#pragma once
#include "lidar_core/core/node_factory.h"

namespace lidar_core::nodes {
class ISourceNode;
void configureNode(ISourceNode& node, const nlohmann::json& params);
class IInferNode;
void configureNode(IInferNode& node, const nlohmann::json& params);
class IOutputNode;
void configureNode(IOutputNode& node, const nlohmann::json& params);
class ITrackerNode;
void configureNode(ITrackerNode& node, const nlohmann::json& params);
class IAttributeNode;
void configureNode(IAttributeNode& node, const nlohmann::json& params);
class ICostmapNode;
void configureNode(ICostmapNode& node, const nlohmann::json& params);
class IPlannerNode;
void configureNode(IPlannerNode& node, const nlohmann::json& params);
class IControlNode;
void configureNode(IControlNode& node, const nlohmann::json& params);

template<typename T>
class NodeRegistrar {
public:
    NodeRegistrar(const std::string& type) {
        core::NodeFactory::instance().registerCreator(type, [](const nlohmann::json& params) {
            auto node = std::make_shared<T>();
            configureNode(*node, params);
            return node;
        });
    }
};

} // namespace lidar_core::nodes

// 注册宏
#define REGISTER_NODE(type, full_class_name) \
    namespace { \
        static lidar_core::nodes::NodeRegistrar<full_class_name> _node_registrar(type); \
    }
