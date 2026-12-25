// src/nodes/mapping/costmap/occupancy_costmap_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "occupancy_costmap_node.h"

#include "nodes/registry/register_node.h"
#include "lidar_core/core/ego_marker.hpp"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <utility>
#include <vector>

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace lidar_core {
namespace nodes {

OccupancyCostmapNode::OccupancyCostmapNode()
    : ICostmapNode("OccupancyCostmapNode") {}

OccupancyCostmapNode::~OccupancyCostmapNode() {
    stop();
}

void OccupancyCostmapNode::setCostmapConfig(const core::CostmapConfig& config) {
    core::CostmapConfig sanitized = config;

    if (!std::isfinite(sanitized.resolution) || sanitized.resolution <= 0.0f) {
        sanitized.resolution = core::CostmapConfig{}.resolution;
    }
    if (!std::isfinite(sanitized.inflation_radius) ||
        sanitized.inflation_radius < 0.0f) {
        sanitized.inflation_radius = 0.0f;
    }
    if (!std::isfinite(sanitized.influence_dist) ||
        sanitized.influence_dist < sanitized.inflation_radius) {
        sanitized.influence_dist = sanitized.inflation_radius;
    }
    if (std::isfinite(sanitized.min_obstacle_z) &&
        std::isfinite(sanitized.max_obstacle_z) &&
        sanitized.min_obstacle_z > sanitized.max_obstacle_z) {
        std::swap(sanitized.min_obstacle_z, sanitized.max_obstacle_z);
    }
    if (!std::isfinite(sanitized.lethal_cost) || sanitized.lethal_cost < 0.0f) {
        sanitized.lethal_cost = 0.0f;
    }
    if (!std::isfinite(sanitized.lethal_threshold) ||
        sanitized.lethal_threshold < 0.0f) {
        sanitized.lethal_threshold = 0.0f;
    }
    for (float& cost : sanitized.class_costs) {
        if (!std::isfinite(cost) || cost < 0.0f) {
            cost = 0.0f;
        }
    }

    config_ = sanitized;
    LOG_INFO_FMT(
        "[OccupancyCostmapNode] Config: resolution={}, inflation={}, influence={}, "
        "z=[{}, {}], lethal_threshold={}, lethal_cost={}",
        config_.resolution, config_.inflation_radius, config_.influence_dist,
        config_.min_obstacle_z, config_.max_obstacle_z, config_.lethal_threshold,
        config_.lethal_cost);
}

const core::CostmapConfig& OccupancyCostmapNode::getCostmapConfig() const {
    return config_;
}

void OccupancyCostmapNode::setOutputDir(const std::string& dir) {
    output_dir_ = dir;
}

std::string OccupancyCostmapNode::getOutputDir() const {
    return output_dir_;
}

bool OccupancyCostmapNode::start() {
    if (running_) {
        return true;
    }
    running_ = true;
    LOG_INFO_FMT("[OccupancyCostmapNode] Started");
    return true;
}

void OccupancyCostmapNode::stop() {
    if (!running_) {
        return;
    }
    running_ = false;
    LOG_INFO_FMT("[OccupancyCostmapNode] Stopped");
}

void OccupancyCostmapNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto occupancy = std::dynamic_pointer_cast<core::OccupancyPacket>(packet);
    if (!occupancy) {
        LOG_ERROR_FMT("[OccupancyCostmapNode] Invalid packet type");
        return;
    }

    const size_t expected_size = occupancy->cellCount();
    if (!occupancy->gridValid() || occupancy->classes.size() != expected_size ||
        (!occupancy->evidence.empty() && occupancy->evidence.size() != expected_size)) {
        LOG_ERROR_FMT("[OccupancyCostmapNode] Invalid occupancy dimensions or payload");
        return;
    }
    const float voxel_size = occupancy->voxel_size;
    const int width_3d = occupancy->width;
    const int height_3d = occupancy->height;
    const int depth_3d = occupancy->depth;
    // Derive BEV geometry from the input (SSC-RS and native FlashOCC differ).
    const double cols = std::ceil(width_3d * static_cast<double>(voxel_size) / config_.resolution);
    const double rows = std::ceil(height_3d * static_cast<double>(voxel_size) / config_.resolution);
    if (!(cols >= 1 && rows >= 1 && cols * rows <= 64 * 1024 * 1024)) {
        LOG_ERROR_FMT("[OccupancyCostmapNode] Invalid projected grid size");
        return;
    }

    auto out = std::make_shared<core::CostmapPacket>();
    out->frame_id = occupancy->frame_id;
    out->timestamp_ns = occupancy->timestamp_ns;
    out->dispatch_time = occupancy->dispatch_time;

    out->width_3d = width_3d;
    out->height_3d = height_3d;
    out->depth_3d = depth_3d;
    out->voxel_size = voxel_size;
    out->origin_x_3d = occupancy->origin_x;
    out->origin_y_3d = occupancy->origin_y;
    out->origin_z_3d = occupancy->origin_z;
    out->cost_3d.assign(expected_size, 0.0f);

    out->width = static_cast<int>(cols);
    out->height = static_cast<int>(rows);
    out->resolution = config_.resolution;
    out->origin_x = occupancy->origin_x;
    out->origin_y = occupancy->origin_y;
    out->lethal_threshold = config_.lethal_threshold;
    out->lethal_cost = config_.lethal_cost;
    out->inflation_radius = config_.inflation_radius;
    out->influence_dist = config_.influence_dist;
    out->cost_2d.assign(static_cast<size_t>(out->width) * static_cast<size_t>(out->height),
                        0.0f);

    // 3D 代价直接来自类别代价；2D 将 z 带内的正代价体素投影到 BEV 网格。
    for (int ix = 0; ix < width_3d; ++ix) {
        const float xc = occupancy->origin_x +
                         (static_cast<float>(ix) + 0.5f) * voxel_size;
        for (int iy = 0; iy < height_3d; ++iy) {
            const float yc = occupancy->origin_y +
                             (static_cast<float>(iy) + 0.5f) * voxel_size;
            for (int iz = 0; iz < depth_3d; ++iz) {
                const size_t idx = occupancy->cellIndex(ix, iy, iz);
                const uint8_t cls = occupancy->classes[idx];
                const bool has_evidence = occupancy->obstacleEvidence(idx);
                const float class_cost = has_evidence ? config_.lethal_cost :
                    (static_cast<size_t>(cls) < config_.class_costs.size())
                        ? config_.class_costs[cls]
                        : 0.0f;
                out->cost_3d[idx] = class_cost;

                if ((!has_evidence && cls == 0) || class_cost <= 0.0f) {
                    continue;
                }
                const float zc = occupancy->origin_z +
                                 (static_cast<float>(iz) + 0.5f) * voxel_size;
                if (zc < config_.min_obstacle_z || zc > config_.max_obstacle_z) {
                    continue;
                }

                int cx = static_cast<int>(
                    std::floor((xc - out->origin_x) / out->resolution));
                int cy = static_cast<int>(
                    std::floor((yc - out->origin_y) / out->resolution));
                cx = std::clamp(cx, 0, out->width - 1);
                cy = std::clamp(cy, 0, out->height - 1);
                const size_t cell = static_cast<size_t>(cx) *
                                        static_cast<size_t>(out->height) +
                                    static_cast<size_t>(cy);
                if (class_cost > out->cost_2d[cell]) {
                    out->cost_2d[cell] = class_cost;
                }
            }
        }
    }

    // 对投影后的基础 lethal 栅格做硬膨胀 + 软影响衰减。
    std::vector<std::pair<int, int>> lethal_cells;
    for (int cx = 0; cx < out->width; ++cx) {
        for (int cy = 0; cy < out->height; ++cy) {
            const size_t cell = static_cast<size_t>(cx) *
                                    static_cast<size_t>(out->height) +
                                static_cast<size_t>(cy);
            if (out->cost_2d[cell] >= out->lethal_threshold) {
                lethal_cells.emplace_back(cx, cy);
            }
        }
    }

    const int radius_cells =
        static_cast<int>(std::ceil(out->influence_dist / out->resolution));
    // Every seed uses the same radial falloff. Compute distances once per frame.
    struct Offset { int dx, dy; float cost; };
    std::vector<Offset> offsets;
    const int rx = std::min(radius_cells, out->width - 1);
    const int ry = std::min(radius_cells, out->height - 1);
    for (int dx = -rx; dx <= rx; ++dx) {
        for (int dy = -ry; dy <= ry; ++dy) {
            const float dist = std::sqrt(float(dx)*dx + float(dy)*dy) * out->resolution;
            if (dist <= out->inflation_radius + 1e-6f) {
                offsets.push_back({dx, dy, out->lethal_cost});
            } else if (out->influence_dist > out->inflation_radius && dist <= out->influence_dist) {
                const float soft = (out->lethal_threshold * .99f) *
                    (out->influence_dist - dist) / (out->influence_dist - out->inflation_radius);
                offsets.push_back({dx, dy, soft});
            }
        }
    }
    for (const auto& [lx, ly] : lethal_cells) {
        for (const auto& offset : offsets) {
            const int nx = lx + offset.dx;
            const int ny = ly + offset.dy;
            if (nx < 0 || nx >= out->width || ny < 0 || ny >= out->height) continue;
            auto& cost = out->cost_2d[static_cast<size_t>(nx) * out->height + ny];
            cost = std::max(cost, offset.cost);
        }
    }

    LOG_INFO_FMT(
        "[OccupancyCostmapNode] Costmap frame_id={}, 2D={}x{}, lethal_cells={}, "
        "3D={}x{}x{}",
        out->frame_id, out->width, out->height, lethal_cells.size(), out->width_3d,
        out->height_3d, out->depth_3d);

    saveCostmapImage(*out);
    broadcast(out);
}

void OccupancyCostmapNode::saveCostmapImage(const core::CostmapPacket& costmap) const {
    if (output_dir_.empty()) {
        return;
    }
#ifdef WITH_OPENCV
    if (!costmap.hasCostmap2D()) {
        return;
    }
    try {
        std::filesystem::create_directories(output_dir_);
    } catch (const std::exception& e) {
        LOG_WARN_FMT("[OccupancyCostmapNode] Failed to create {}: {}",
                     output_dir_, e.what());
        return;
    }

    const int scale = 2;
    const int img_w = costmap.width * scale;
    const int img_h = costmap.height * scale;
    cv::Mat img(img_h, img_w, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int cx = 0; cx < costmap.width; ++cx) {
        for (int cy = 0; cy < costmap.height; ++cy) {
            const float cost = costmap.cost_2d[static_cast<size_t>(cx) *
                                                   static_cast<size_t>(costmap.height) +
                                               static_cast<size_t>(cy)];
            cv::Vec3b color(0, 0, 0);
            if (cost >= costmap.lethal_threshold) {
                color = cv::Vec3b(0, 0, 255);  // BGR red: lethal / inflated
            } else if (cost > 0.0f) {
                const float ratio =
                    std::clamp(cost / std::max(costmap.lethal_threshold, 1e-6f),
                               0.0f, 1.0f);
                // 软代价：低代价黄 -> 接近阈值绿（BGR）
                color = cv::Vec3b(0, static_cast<uint8_t>(255.0f * ratio),
                                  static_cast<uint8_t>(255.0f * (1.0f - ratio)));
            }
            const int col = cx * scale;
            const int row = (costmap.height - 1 - cy) * scale;
            for (int dy = 0; dy < scale; ++dy) {
                for (int dx = 0; dx < scale; ++dx) {
                    img.at<cv::Vec3b>(row + dy, col + dx) = color;
                }
            }
        }
    }

    // 在 2D 代价图上绘制自车标记 (世界原点 0,0)
    core::drawEgoMarker(img, costmap.origin_x, costmap.origin_y,
                        costmap.resolution, scale);

    char filename[1024];
    snprintf(filename, sizeof(filename), "%s/costmap_%06" PRIu64 ".png",
             output_dir_.c_str(), costmap.frame_id);
    if (!cv::imwrite(filename, img)) {
        LOG_WARN_FMT("[OccupancyCostmapNode] Failed to write {}", filename);
    }
#else
    LOG_WARN_FMT("[OccupancyCostmapNode] OpenCV not available; cannot save costmap PNG");
#endif
}

REGISTER_NODE("occupancy_costmap", OccupancyCostmapNode)

}  // namespace nodes
}  // namespace lidar_core
