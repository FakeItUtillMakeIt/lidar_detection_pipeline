// src/nodes/perception/occupancy/occupancy_file_infer_node.cpp
#include "occupancy_file_infer_node.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "3rd_party/log_mgr/log_mgr.h"
#include "nodes/registry/register_node.h"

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
    grid_file_ = "grid.json";
    grid_width_ = core::OccupancyPacket::kWidth;
    grid_height_ = core::OccupancyPacket::kHeight;
    grid_depth_ = core::OccupancyPacket::kDepth;
    grid_voxel_size_ = core::OccupancyPacket::kVoxelSize;
    grid_origin_x_ = core::OccupancyPacket::kOriginX;
    grid_origin_y_ = core::OccupancyPacket::kOriginY;
    grid_origin_z_ = core::OccupancyPacket::kOriginZ;
    loaded_ = false;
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
        if (params.contains("grid_file") && params["grid_file"].is_string()) {
            grid_file_ = params["grid_file"].get<std::string>();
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
    loaded_ = false;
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
    int width = core::OccupancyPacket::kWidth;
    int height = core::OccupancyPacket::kHeight;
    int depth = core::OccupancyPacket::kDepth;
    float voxel_size = core::OccupancyPacket::kVoxelSize;
    float origin_x = core::OccupancyPacket::kOriginX;
    float origin_y = core::OccupancyPacket::kOriginY;
    float origin_z = core::OccupancyPacket::kOriginZ;

    const std::filesystem::path grid_path =
        std::filesystem::path(occupancy_dir_) / grid_file_;
    ec.clear();
    const bool grid_exists = std::filesystem::exists(grid_path, ec);
    if (ec) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Cannot stat grid file {}: {}",
                      grid_path.string(), ec.message());
        return false;
    }
    if (grid_exists) {
        ec.clear();
        if (!std::filesystem::is_regular_file(grid_path, ec) || ec) {
            LOG_ERROR_FMT("[OccupancyFileInferNode] Grid path is not a regular file: {}",
                          grid_path.string());
            return false;
        }
        std::ifstream gf(grid_path);
        if (!gf.is_open()) {
            LOG_ERROR_FMT("[OccupancyFileInferNode] Cannot open grid file: {}",
                          grid_path.string());
            return false;
        }
        nlohmann::json root;
        try {
            gf >> root;
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[OccupancyFileInferNode] Invalid grid json {}: {}",
                          grid_path.string(), e.what());
            return false;
        }
        auto readPositiveInt = [&](const char* key, int& out) {
            if (!root.is_object() || !root.contains(key) ||
                !root[key].is_number_integer()) {
                return false;
            }
            const long long v = root[key].get<long long>();
            if (v <= 0 || v > 100000) return false;
            out = static_cast<int>(v);
            return true;
        };
        auto readFiniteFloat = [&](const char* key, float& out) {
            if (!root.is_object() || !root.contains(key) ||
                !root[key].is_number()) {
                return false;
            }
            const double v = root[key].get<double>();
            if (!std::isfinite(v)) return false;
            const float f = static_cast<float>(v);
            if (!std::isfinite(f)) return false;
            out = f;
            return true;
        };
        if (!readPositiveInt("width", width) ||
            !readPositiveInt("height", height) ||
            !readPositiveInt("depth", depth) ||
            !readFiniteFloat("voxel_size", voxel_size) ||
            !readFiniteFloat("origin_x", origin_x) ||
            !readFiniteFloat("origin_y", origin_y) ||
            !readFiniteFloat("origin_z", origin_z) ||
            voxel_size <= 0.0f) {
            LOG_ERROR_FMT("[OccupancyFileInferNode] Invalid grid metadata in {}",
                          grid_path.string());
            return false;
        }
        core::OccupancyPacket probe;
        probe.width = width;
        probe.height = height;
        probe.depth = depth;
        probe.voxel_size = voxel_size;
        probe.origin_x = origin_x;
        probe.origin_y = origin_y;
        probe.origin_z = origin_z;
        if (!probe.gridValid()) {
            LOG_ERROR_FMT("[OccupancyFileInferNode] Implausible grid dimensions in {}: "
                          "{}x{}x{}", grid_path.string(), width, height, depth);
            return false;
        }
    } else {
        LOG_INFO_FMT("[OccupancyFileInferNode] Grid file {} not found; using default "
                     "256x256x32 @ 0.2m layout", grid_path.string());
    }

    grid_width_ = width;
    grid_height_ = height;
    grid_depth_ = depth;
    grid_voxel_size_ = voxel_size;
    grid_origin_x_ = origin_x;
    grid_origin_y_ = origin_y;
    grid_origin_z_ = origin_z;
    loaded_ = true;
    LOG_INFO_FMT("[OccupancyFileInferNode] Offline occupancy dir: {} (pattern '{}'), "
                 "grid={}x{}x{} voxel={} origin=({}, {}, {})",
                 occupancy_dir_, file_pattern_, grid_width_, grid_height_, grid_depth_,
                 grid_voxel_size_, grid_origin_x_, grid_origin_y_, grid_origin_z_);
    return true;
}

std::string OccupancyFileInferNode::getModelPath() const {
    return model_path_;
}

bool OccupancyFileInferNode::start() {
    if (running_) {
        return true;
    }
    if (!params_valid_ || !loaded_) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Not configured/loaded");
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
        static_cast<size_t>(grid_width_) * static_cast<size_t>(grid_height_) *
        static_cast<size_t>(grid_depth_);
    std::error_code size_ec;
    const uintmax_t file_size = std::filesystem::file_size(path, size_ec);
    if (size_ec || file_size != static_cast<uintmax_t>(required)) {
        LOG_ERROR_FMT("[OccupancyFileInferNode] Bad occupancy file {}: size {} (expected {})",
                      path.string(), size_ec ? std::string("error") : std::to_string(file_size),
                      required);
        return;
    }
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
    out_packet->width = grid_width_;
    out_packet->height = grid_height_;
    out_packet->depth = grid_depth_;
    out_packet->voxel_size = grid_voxel_size_;
    out_packet->origin_x = grid_origin_x_;
    out_packet->origin_y = grid_origin_y_;
    out_packet->origin_z = grid_origin_z_;
    out_packet->classes = std::move(classes);

    LOG_INFO_FMT("[OccupancyFileInferNode] Loaded frame_id={} from {}",
                 out_packet->frame_id, name);
    broadcast(out_packet);
}

REGISTER_NODE("occupancy_file_infer", OccupancyFileInferNode)

}  // namespace nodes
}  // namespace lidar_core
