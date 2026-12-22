// src/nodes/visualization/bev/bev_visualizer_node.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "bev_visualizer_node.h"
#include "nodes/registry/register_node.h"
#include <cerrno>
#include <cinttypes>
#include <cstring>
#include <iostream>
#include <sys/stat.h>

namespace lidar_core {
namespace nodes {

namespace {
void ensureDirectoryTree(const std::string& path) {
    if (path.empty()) return;
    std::string current;
    size_t i = 0;
    if (path[0] == '/') {
        current = "/";
        i = 1;
    }
    while (i < path.size()) {
        const size_t slash = path.find('/', i);
        const std::string part = path.substr(
            i, slash == std::string::npos ? std::string::npos : slash - i);
        if (!part.empty()) {
            if (!current.empty() && current.back() != '/') current += '/';
            current += part;
            mkdir(current.c_str(), 0755);
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
}
}  // namespace

BEVVisualizerNode::BEVVisualizerNode() : IOutputNode("BEVVisualizerNode") {
}

BEVVisualizerNode::~BEVVisualizerNode() {
    close();
}

void BEVVisualizerNode::setOutputDir(const std::string& dir) {
    output_dir_ = dir;
}

void BEVVisualizerNode::setOutputType(const std::string& type) {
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

std::string BEVVisualizerNode::getOutputDir() const {
    return output_dir_;
}

void BEVVisualizerNode::close() {
#ifdef WITH_OPENCV
    if (show_window_) {
        cv::destroyAllWindows();
    }
#endif
}

bool BEVVisualizerNode::start() {
    if (running_)
        return true;

#ifdef WITH_OPENCV
    // 创建输出目录
    if (!output_dir_.empty()) {
        ensureDirectoryTree(output_dir_);
    }

    if (show_window_) {
        try {
            cv::namedWindow(window_name_, cv::WINDOW_AUTOSIZE);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[BEVVisualizerNode] Cannot create window (no X server?): {}", e.what());
            show_window_ = false;
        }
    }
#else
    LOG_ERROR_FMT("[BEVVisualizerNode] OpenCV not available");
    return false;
#endif

    running_ = true;
    LOG_INFO_FMT("[BEVVisualizerNode] Started, output: {}", output_dir_);
    return true;
}

void BEVVisualizerNode::stop() {
    if (!running_)
        return;
    running_ = false;
    close();
    LOG_INFO_FMT("[BEVVisualizerNode] Stopped");
}

void BEVVisualizerNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto det_packet = std::dynamic_pointer_cast<core::DetectionPacket>(packet);
    if (!det_packet) {
        LOG_ERROR_FMT("[BEVVisualizerNode] Invalid packet type");
        return;
    }

#ifdef WITH_OPENCV
    renderBEV(det_packet->cloud_points, det_packet->detections, det_packet->frame_id);
#endif
}

#ifdef WITH_OPENCV

void BEVVisualizerNode::renderBEV(const std::vector<core::PointXYZI>& points,
                                   const std::vector<core::Detection>& detections,
                                   uint64_t frame_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    cv::Mat img = cv::Mat::zeros(height_, width_, CV_8UC3);

    // 绘制点云 (坐标变换: LiDAR x→OpenCV py(向上), LiDAR y→OpenCV px(向左))
    for (const auto& p : points) {
        int px = width_ / 2 - static_cast<int>(p.y * scale_);
        int py = height_ - 1 - static_cast<int>((p.x - origin_x_) * scale_);
        if (px >= 0 && px < width_ && py >= 0 && py < height_) {
            uint8_t intensity = static_cast<uint8_t>(p.intensity * 255);
            img.at<cv::Vec3b>(py, px) = {intensity, intensity, intensity};
        }
    }

    // 绘制检测框
    cv::Scalar colors[] = {
        {0, 255, 0},    // Car = green
        {0, 0, 255},    // Pedestrian = red
        {255, 0, 0},    // Cyclist = blue
    };

    for (const auto& det : detections) {
        int cls = (det.class_id >= 0 && det.class_id < 3) ? det.class_id : 0;
        drawBox(img, det, colors[cls]);
    }

    // 绘制自车标记 (LiDAR 原点: x=0, y=0 -> 图像底部中心)，朝 +x（图像向上）
    {
        const int ego_px = width_ / 2 - static_cast<int>(0.0f * scale_);
        const int ego_py = height_ - 1 - static_cast<int>((0.0f - origin_x_) * scale_);
        const std::vector<cv::Point> ego_pts = {
            {ego_px, ego_py - 22},
            {ego_px - 10, ego_py - 4},
            {ego_px + 10, ego_py - 4},
        };
        const std::vector<std::vector<cv::Point>> polys = {ego_pts};
        cv::fillPoly(img, polys, cv::Scalar(255, 255, 0));  // BGR cyan
        cv::polylines(img, polys, true, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    // 显示信息
    char buf[128];
    snprintf(buf, sizeof(buf), "Frame: %" PRIu64 " | Dets: %zu",
             frame_id, detections.size());
    cv::putText(img, buf, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1);

    // 配置了输出目录就始终保存图片
    if (!output_dir_.empty()) {
        char filename[256];
        snprintf(filename, sizeof(filename), "%s/bev_%06" PRIu64 ".png", output_dir_.c_str(), frame_id);
        if (!cv::imwrite(filename, img)) {
            LOG_WARN_FMT("[BEVVisualizerNode] Failed to write {}", filename);
        }
    }

    // 可选地额外显示窗口
    if (show_window_) {
        try {
            cv::imshow(window_name_, img);
            cv::waitKey(1);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[BEVVisualizerNode] Display error: {}", e.what());
            show_window_ = false;
        }
    }
}

void BEVVisualizerNode::drawBox(cv::Mat& img, const core::Detection& det, const cv::Scalar& color) {
    float cos_a = cos(det.rt);
    float sin_a = sin(det.rt);
    float half_l = det.w / 2;
    float half_w = det.l / 2;

    // BEV坐标变换: LiDAR (lx, ly) → 图像 (py翻转=向上, px=向左)
    // corners保存为 (px_source=ly, py_source=lx) 以简化映射
    cv::Point2f corners[4] = {
        {det.y - half_l * sin_a - half_w * cos_a,
         det.x - half_l * cos_a + half_w * sin_a},
        {det.y + half_l * sin_a - half_w * cos_a,
         det.x + half_l * cos_a + half_w * sin_a},
        {det.y + half_l * sin_a + half_w * cos_a,
         det.x + half_l * cos_a - half_w * sin_a},
        {det.y - half_l * sin_a + half_w * cos_a,
         det.x - half_l * cos_a - half_w * sin_a},
    };

    std::vector<cv::Point> pts;
    for (int i = 0; i < 4; i++) {
        int px = width_ / 2 - static_cast<int>(corners[i].x * scale_);
        int py = height_ - 1 - static_cast<int>((corners[i].y - origin_x_) * scale_);
        pts.emplace_back(px, py);
    }

    cv::polylines(img, pts, true, color, 2, cv::LINE_AA);

    // 标签 (类别 + track_id + 速度)
    const char* labels[] = {"Car", "Ped", "Cyc"};
    const char* label = (det.class_id >= 0 && det.class_id < 3) ? labels[det.class_id] : "?";
    int px = width_ / 2 - static_cast<int>(det.y * scale_);
    int py = height_ - 1 - static_cast<int>((det.x - origin_x_) * scale_) - 5;
    
    char text[64];
    if (det.track_id >= 0) {
        snprintf(text, sizeof(text), "%s#%d %.1fm/s", label, det.track_id, det.speed);
    } else {
        snprintf(text, sizeof(text), "%s", label);
    }
    cv::putText(img, text, cv::Point(px, py), cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
}

#endif  // WITH_OPENCV

// 注册节点
REGISTER_NODE("bev_visualizer", BEVVisualizerNode)

} // namespace nodes
} // namespace lidar_core
