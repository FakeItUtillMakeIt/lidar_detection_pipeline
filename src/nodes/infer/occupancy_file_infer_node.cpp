// src/nodes/infer/occupancy_file_infer_node.cpp
#include "occupancy_file_infer_node.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"
#include "node_factory.h"

namespace lidar_core {
namespace nodes {

OccupancyFileInferNode::OccupancyFileInferNode()
    : IInferNode("OccupancyFileInferNode") {}

OccupancyFileInferNode::~OccupancyFileInferNode() {
    stop();
}

void OccupancyFileInferNode::setParams(const nlohmann::json& params) {
    occupancy_dir_.clear();
    file_pattern_ = "%06llu.bin";
    if (params.is_object()) {
        if (params.contains("input_dir") && params["input_dir"].is_string()) {
            occupancy_dir_ = params["input_dir"].get<std::string>();
        } else if (params.contains("occupancy_dir") &&
                   params["occupancy_dir"].is_string()) {
            occupancy_dir_ = params["occupancy_dir"].get<std::string>();
        }
        if (params.contains("file_pattern") && params["file_pattern"].is_string()) {
            file_pattern_ = params["file_pattern"].get<std::string>();
        }
    }
    params_valid_ = !occupancy_dir_.empty();
    if (!params_valid_) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Missing or empty 'input_dir' param");
    }
}

void OccupancyFileInferNode::setModelParams(const std::string& model_path,
                                            float score_thresh,
                                            float nms_thresh) {
    model_path_ = model_path;
    (void)score_thresh;
    (void)nms_thresh;
}

bool OccupancyFileInferNode::loadModel(const std::string& model_path) {
    model_path_ = model_path;
    if (!params_valid_) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Cannot load: input_dir not configured");
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(occupancy_dir_, ec)) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Occupancy directory not found: {}",
                      occupancy_dir_);
        return false;
    }
    LOG_INFO_FMT("[OccupancyFileInferNode] Offline occupancy dir: {} (pattern '{}')",
                 occupancy_dir_, file_pattern_);
    return true;
}

std::string OccupancyFileInferNode::getModelPath() const {
    return model_path_;
}

bool OccupancyFileInferNode::start() {
    if (running_) {
        return true;
    }
    if (!params_valid_) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Not configured");
        return false;
    }
    running_ = true;
    LOG_INFO_FMT("[OccupancyFileInferNode] Started");
    return true;
}

void OccupancyFileInferNode::stop() {
    if (!running_) {
        return;
    }
    running_ = false;
    LOG_INFO_FMT("[OccupancyFileInferNode] Stopped");
}

void OccupancyFileInferNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto cloud_packet = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
    if (!cloud_packet) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Invalid packet type");
        return;
    }
    if (!running_) {
        LOG_WARN_FMT("[OccupancyFileInferNode] Node not started; dropping frame {}",
                     cloud_packet->frame_id);
        return;
    }

    char name[128];
    std::snprintf(name, sizeof(name), file_pattern_.c_str(),
                  static_cast<unsigned long long>(cloud_packet->frame_id));
    const std::filesystem::path path = std::filesystem::path(occupancy_dir_) / name;

    const size_t required =
        static_cast<size_t>(core::OccupancyPacket::kWidth) *
        static_cast<size_t>(core::OccupancyPacket::kHeight) *
        static_cast<size_t>(core::OccupancyPacket::kDepth);
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Cannot open occupancy file: {}", path.string());
        return;
    }
    std::vector<uint8_t> classes(required);
    file.read(reinterpret_cast<char*>(classes.data()),
              static_cast<std::streamsize>(required));
    const std::streamsize got = file.gcount();
    file.peek();
    if (got != static_cast<std::streamsize>(required) || !file.eof()) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Bad occupancy file {}: got {} bytes (expected {})",
                      path.string(), static_cast<long long>(got), required);
        return;
    }

    auto out_packet = std::make_shared<core::OccupancyPacket>();
    out_packet->frame_id = cloud_packet->frame_id;
    out_packet->timestamp_ns = cloud_packet->timestamp_ns;
    out_packet->classes = std::move(classes);

    LOG_INFO_FMT("[OccupancyFileInferNode] Loaded frame_id={} from {}",
                 out_packet->frame_id, name);
    broadcast(out_packet);
}

REGISTER_NODE("occupancy_file_infer", OccupancyFileInferNode)

}  // namespace nodes
}  // namespace lidar_core
