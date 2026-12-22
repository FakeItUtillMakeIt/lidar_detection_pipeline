// src/core/pipeline_manager.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/core/pipeline.h"
#include <nlohmann/json.hpp>
#include "lidar_core/core/node_factory.h"

namespace lidar_core {
namespace core {

Pipeline::~Pipeline() {
    stop();
}

bool Pipeline::buildFromJson(const nlohmann::json& config) {
    try {
        // 1. 解析节点配置并创建实例
        if (!config.contains("nodes") || !config["nodes"].is_array()) {
            LOG_ERROR_FMT("[Pipeline {}] Invalid config: missing 'nodes' array", id_);
            return false;
        }

        for (const auto& node_cfg : config["nodes"]) {
            std::string id = node_cfg.value("id", "");
            std::string type = node_cfg.value("type", "");
            nlohmann::json params = node_cfg.value("params", nlohmann::json::object());

            LOG_INFO_FMT("[Pipeline {}] Node: id:{}, type:{}", id_, id, type);

            if (id.empty() || type.empty()) {
                LOG_ERROR_FMT("[Pipeline {}] Node missing 'id' or 'type'", id_);
                return false;
            }

            auto node = NodeFactory::instance().create(type, params);
            if (!node) {
                LOG_ERROR_FMT("[Pipeline {}] Failed to create node type: {}", id_, type);
                return false;
            }

            nodes_[id] = node;
            LOG_INFO_FMT("[Pipeline {}] Created node: {}, type: {}", id_, id, type);
        }

        // 2. 建立边连接
        if (config.contains("edges") && config["edges"].is_array()) {
            for (const auto& edge : config["edges"]) {
                std::string from = edge.value("from", "");
                std::string to = edge.value("to", "");

                auto it_from = nodes_.find(from);
                auto it_to = nodes_.find(to);
                if (it_from == nodes_.end() || it_to == nodes_.end()) {
                    LOG_ERROR_FMT("[Pipeline {}] Invalid edge: {} -> {}", id_, from, to);
                    return false;
                }

                it_from->second->addDownstream(it_to->second);
                LOG_INFO_FMT("[Pipeline {}] Connected: {} -> {}", id_, from, to);
            }
        }

        // 3. 为每个节点设置管道弱引用
        auto weak_self = weak_from_this();
        for (auto& [_, node] : nodes_) {
            node->setPipeline(weak_self);
        }

        return true;
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[Pipeline {}] Exception during build: {}", id_, e.what());
        return false;
    }
}

bool Pipeline::start() {
    if (running_)
        return true;

    bool all_started = true;
    for (auto& [name, node] : nodes_) {
        LOG_INFO_FMT("[Pipeline {}] Starting node: {}", id_, name);
        if (!node->start()) {
            LOG_ERROR_FMT("[Pipeline {}] Failed to start node: {}", id_, name);
            all_started = false;
            break;
        }
    }

    if (all_started) {
        running_ = true;
        LOG_INFO_FMT("[Pipeline {}] All nodes started successfully", id_);
    } else {
        stop();
    }
    return all_started;
}

void Pipeline::stop() {
    if (!running_)
        return;
    running_ = false;

    for (auto& [name, node] : nodes_) {
        LOG_INFO_FMT("[Pipeline {}] Stopping node: {}", id_, name);
        node->stop();
    }
    LOG_INFO_FMT("[Pipeline {}] Pipeline stopped", id_);
}

std::shared_ptr<Node> Pipeline::getNode(const std::string& name) {
    auto it = nodes_.find(name);
    if (it != nodes_.end()) {
        return it->second;
    }
    return nullptr;
}

bool Pipeline::keepOpen() const {
    for (const auto& item : nodes_) {
        if (item.second->keepOpen()) return true;
    }
    return false;
}

bool Pipeline::isRunning() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& node : nodes_) {
        if (node.second->isRunning()) {
            return true;
        }
    }
    return false;
}

} // namespace core
} // namespace lidar_core
