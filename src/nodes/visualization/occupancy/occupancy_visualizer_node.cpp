// src/nodes/visualization/occupancy/occupancy_visualizer_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "occupancy_visualizer_node.h"
#include "nodes/registry/register_node.h"
#include "lidar_core/core/ego_marker.hpp"
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

namespace lidar_core {
namespace nodes {

namespace {

bool ensureDirectoryExists(const std::string& dir) {
    if (dir.empty()) {
        return true;
    }

    std::string current;
    size_t pos = 0;
    if (dir[0] == '/') {
        current = "/";
        pos = 1;
    }

    while (pos < dir.size()) {
        const size_t slash = dir.find('/', pos);
        const size_t end = (slash == std::string::npos) ? dir.size() : slash;
        const std::string component = dir.substr(pos, end - pos);
        if (!component.empty()) {
            if (!current.empty() && current.back() != '/') {
                current.push_back('/');
            }
            current += component;
            if (mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                LOG_WARN_FMT("[OccupancyVisualizerNode] Failed to create {}: {}",
                             current, strerror(errno));
                return false;
            }
        }
        if (slash == std::string::npos) {
            break;
        }
        pos = slash + 1;
    }
    return true;
}

}  // namespace

OccupancyVisualizerNode::OccupancyVisualizerNode()
    : IOutputNode("OccupancyVisualizerNode") {
}

OccupancyVisualizerNode::~OccupancyVisualizerNode() {
    close();
}

void OccupancyVisualizerNode::setOutputDir(const std::string& dir) {
    output_dir_ = dir;
}

void OccupancyVisualizerNode::setOutputType(const std::string& type) {
    if (type == "file") {
        show_window_ = false;
        return;
    }
    if (type == "window" || type == "display" || type == "both") {
        show_window_ = true;
        return;
    }
    // 未指定 output_type 时保持原有行为：有 DISPLAY 则弹窗
    const char* display = getenv("DISPLAY");
    show_window_ = (display != nullptr && display[0] != '\0');
}

std::string OccupancyVisualizerNode::getOutputDir() const {
    return output_dir_;
}

void OccupancyVisualizerNode::close() {
#ifdef WITH_OPENCV
    if (show_window_) {
        cv::destroyAllWindows();
    }
#endif
}

bool OccupancyVisualizerNode::start() {
    if (running_)
        return true;

#ifdef WITH_OPENCV
    // 创建输出目录
    if (!output_dir_.empty()) {
        ensureDirectoryExists(output_dir_);
    }

    if (show_window_) {
        try {
            cv::namedWindow(window_name_, cv::WINDOW_AUTOSIZE);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[OccupancyVisualizerNode] Cannot create window (no X server?): {}",
                         e.what());
            show_window_ = false;
        }
    }
#else
    LOG_ERROR_FMT("[OccupancyVisualizerNode] OpenCV not available");
    return false;
#endif

    running_ = true;
    LOG_INFO_FMT("[OccupancyVisualizerNode] Started, output: {}", output_dir_);
    return true;
}

void OccupancyVisualizerNode::stop() {
    if (!running_)
        return;
    running_ = false;
    close();
    LOG_INFO_FMT("[OccupancyVisualizerNode] Stopped");
}

void OccupancyVisualizerNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto occupancy_packet = std::dynamic_pointer_cast<core::OccupancyPacket>(packet);
    if (!occupancy_packet) {
        LOG_ERROR_FMT("[OccupancyVisualizerNode] Invalid packet type");
        return;
    }

#ifdef WITH_OPENCV
    renderOccupancy(*occupancy_packet, occupancy_packet->frame_id);
#endif
}

#ifdef WITH_OPENCV

void OccupancyVisualizerNode::renderOccupancy(
    const core::OccupancyPacket& packet, uint64_t frame_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (output_dir_.empty() && !show_window_) {
        return;
    }

    // 类别颜色表 (BGR)，由上游 semantic-kitti.yaml 的 learning_map_inv + color_map 生成
    static const cv::Vec3b kClassColors[20] = {
        cv::Vec3b(0, 0, 0),       // 0: unlabeled
        cv::Vec3b(245, 150, 100), // 1: car
        cv::Vec3b(245, 230, 100), // 2: bicycle
        cv::Vec3b(150, 60, 30),   // 3: motorcycle
        cv::Vec3b(180, 30, 80),   // 4: truck
        cv::Vec3b(255, 0, 0),     // 5: other-vehicle
        cv::Vec3b(30, 30, 255),   // 6: person
        cv::Vec3b(200, 40, 255),  // 7: bicyclist
        cv::Vec3b(90, 30, 150),   // 8: motorcyclist
        cv::Vec3b(255, 0, 255),   // 9: road
        cv::Vec3b(255, 150, 255), // 10: parking
        cv::Vec3b(75, 0, 75),     // 11: sidewalk
        cv::Vec3b(75, 0, 175),    // 12: other-ground
        cv::Vec3b(0, 200, 255),   // 13: building
        cv::Vec3b(50, 120, 255),  // 14: fence
        cv::Vec3b(0, 175, 0),     // 15: vegetation
        cv::Vec3b(0, 60, 135),    // 16: trunk
        cv::Vec3b(80, 240, 150),  // 17: terrain
        cv::Vec3b(150, 240, 255), // 18: pole
        cv::Vec3b(0, 0, 255),     // 19: traffic-sign
    };

    const size_t required_size =
        static_cast<size_t>(core::OccupancyPacket::kWidth) *
        core::OccupancyPacket::kHeight * core::OccupancyPacket::kDepth;
    const bool full_grid = packet.classes.size() >= required_size;
    if (!full_grid) {
        LOG_WARN_FMT("[OccupancyVisualizerNode] Expected {} occupancy classes, got {}; "
                     "missing voxels rendered as empty",
                     required_size, packet.classes.size());
    }

    cv::Mat img = cv::Mat::zeros(height_, width_, CV_8UC3);

    for (int x = 0; x < core::OccupancyPacket::kWidth; ++x) {
        for (int y = 0; y < core::OccupancyPacket::kHeight; ++y) {
            int cls = 0;
            for (int z = core::OccupancyPacket::kDepth - 1; z >= 0; --z) {
                const size_t idx = core::OccupancyPacket::index(x, y, z);
                const uint8_t value =
                    (full_grid || idx < packet.classes.size()) ? packet.classes[idx] : 0;
                if (value != 0) {
                    cls = static_cast<int>(value);
                    break;
                }
            }

            const cv::Vec3b color =
                (cls >= 0 && cls < 20) ? kClassColors[cls] : cv::Vec3b(0, 0, 0);
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int col = x * 2 + dx;
                    const int row = (255 - y) * 2 + dy;
                    img.at<cv::Vec3b>(row, col) = color;
                }
            }
        }
    }

    // 在 BEV 图上绘制自车标记 (世界原点 0,0)
    core::drawEgoMarker(img, core::OccupancyPacket::kOriginX,
                        core::OccupancyPacket::kOriginY,
                        core::OccupancyPacket::kVoxelSize, 2);

    // 配置了输出目录就始终保存图片
    if (!output_dir_.empty()) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "occupancy_%06" PRIu64 ".png", frame_id);
        const std::string filename = output_dir_ + "/" + suffix;
        if (!cv::imwrite(filename, img)) {
            LOG_WARN_FMT("[OccupancyVisualizerNode] Failed to write {}", filename);
        }
    }

    // 可选地额外显示窗口
    if (show_window_) {
        try {
            cv::imshow(window_name_, img);
            cv::waitKey(1);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[OccupancyVisualizerNode] Display error: {}", e.what());
            show_window_ = false;
        }
    }
}

#endif  // WITH_OPENCV

// 注册节点
REGISTER_NODE("occupancy_visualizer", OccupancyVisualizerNode)

} // namespace nodes
} // namespace lidar_core
