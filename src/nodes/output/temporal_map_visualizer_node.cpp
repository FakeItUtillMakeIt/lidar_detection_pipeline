// src/nodes/output/temporal_map_visualizer_node.cpp
#include "temporal_map_visualizer_node.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"
#include "node_factory.h"

namespace lidar_core {
namespace nodes {

struct TemporalMapVisualizerNode::VideoWriterState {
#ifdef WITH_OPENCV
    std::unique_ptr<cv::VideoWriter> writer;
    cv::Size size;
    bool failed = false;
#endif
};

namespace {

bool ensureDirectoryExists(const std::string& dir) {
    if (dir.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        LOG_WARN_FMT("[TemporalMapVisualizerNode] Failed to create {}: {}", dir, ec.message());
        return false;
    }
    return true;
}

}  // namespace

TemporalMapVisualizerNode::TemporalMapVisualizerNode()
    : IOutputNode("TemporalMapVisualizerNode") {}

TemporalMapVisualizerNode::~TemporalMapVisualizerNode() {
    close();
}

void TemporalMapVisualizerNode::setOutputDir(const std::string& dir) {
    output_dir_ = dir;
}

void TemporalMapVisualizerNode::setOutputType(const std::string& type) {
    if (type == "file") {
        show_window_ = false;
        return;
    }
    if (type == "window" || type == "display" || type == "both") {
        show_window_ = true;
        return;
    }
    const char* display = std::getenv("DISPLAY");
    show_window_ = (display != nullptr && display[0] != '\0');
}

std::string TemporalMapVisualizerNode::getOutputDir() const {
    return output_dir_;
}

void TemporalMapVisualizerNode::setScale(int scale) {
    scale_ = scale > 0 ? scale : 1;
}

void TemporalMapVisualizerNode::setVideoPath(const std::string& path) {
    video_path_ = path;
}

void TemporalMapVisualizerNode::setVideoFps(double fps) {
    video_fps_ = (std::isfinite(fps) && fps > 0.0) ? fps : 10.0;
}

void TemporalMapVisualizerNode::close() {
#ifdef WITH_OPENCV
    if (video_state_) {
        if (video_state_->writer) {
            if (video_state_->writer->isOpened()) {
                video_state_->writer->release();
            }
            video_state_->writer.reset();
        }
        video_state_->failed = false;
    }
    if (show_window_) {
        cv::destroyAllWindows();
    }
#else
    video_state_.reset();
#endif
}

bool TemporalMapVisualizerNode::start() {
    if (running_) return true;
#ifdef WITH_OPENCV
    if (!video_state_) {
        video_state_ = std::make_unique<VideoWriterState>();
    } else {
        video_state_->writer.reset();
        video_state_->failed = false;
    }
    if (!output_dir_.empty()) {
        ensureDirectoryExists(output_dir_);
    }
    if (!video_path_.empty()) {
        const std::filesystem::path vp(video_path_);
        if (vp.has_parent_path()) {
            ensureDirectoryExists(vp.parent_path().string());
        }
    }
    if (show_window_) {
        try {
            cv::namedWindow(window_name_, cv::WINDOW_AUTOSIZE);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[TemporalMapVisualizerNode] Cannot create window: {}", e.what());
            show_window_ = false;
        }
    }
#else
    LOG_ERROR_FMT("[TemporalMapVisualizerNode] OpenCV not available");
    return false;
#endif
    running_ = true;
    LOG_INFO_FMT("[TemporalMapVisualizerNode] Started, output: {}, scale: {}, video: '{}' fps={:.2f}",
                 output_dir_, scale_, video_path_, video_fps_);
    return true;
}

void TemporalMapVisualizerNode::stop() {
    if (!running_) return;
    running_ = false;
    close();
    LOG_INFO_FMT("[TemporalMapVisualizerNode] Stopped");
}

void TemporalMapVisualizerNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto map_packet = std::dynamic_pointer_cast<core::TemporalOccupancyPacket>(packet);
    if (!map_packet) {
        LOG_ERROR_FMT("[TemporalMapVisualizerNode] Invalid packet type");
        return;
    }
#ifdef WITH_OPENCV
    render(*map_packet);
#endif
}

#ifdef WITH_OPENCV

void TemporalMapVisualizerNode::render(const core::TemporalOccupancyPacket& packet) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (output_dir_.empty() && video_path_.empty() && !show_window_) return;
    if (!packet.snapshot) {
        LOG_WARN_FMT("[TemporalMapVisualizerNode] Null snapshot (frame_id={})", packet.frame_id);
        return;
    }
    const auto& snapshot = *packet.snapshot;
    if (snapshot.width <= 0 || snapshot.height <= 0 || snapshot.depth <= 0 ||
        !std::isfinite(snapshot.resolution) || snapshot.resolution <= 0.0f) {
        LOG_WARN_FMT("[TemporalMapVisualizerNode] Invalid snapshot dimensions (frame_id={})",
                     packet.frame_id);
        return;
    }
    const size_t required =
        static_cast<size_t>(snapshot.width) * static_cast<size_t>(snapshot.height) *
        static_cast<size_t>(snapshot.depth);
    if (snapshot.classes.size() != required) {
        LOG_WARN_FMT("[TemporalMapVisualizerNode] Snapshot classes size mismatch (frame_id={})",
                     packet.frame_id);
        return;
    }
    if (!std::isfinite(snapshot.origin_x) || !std::isfinite(snapshot.origin_y) ||
        !std::isfinite(snapshot.origin_z)) {
        LOG_WARN_FMT("[TemporalMapVisualizerNode] Non-finite snapshot origin (frame_id={})",
                     packet.frame_id);
        return;
    }

    static const cv::Vec3b kClassColors[20] = {
        cv::Vec3b(0, 0, 0),
        cv::Vec3b(245, 150, 100),
        cv::Vec3b(245, 230, 100),
        cv::Vec3b(150, 60, 30),
        cv::Vec3b(180, 30, 80),
        cv::Vec3b(255, 0, 0),
        cv::Vec3b(30, 30, 255),
        cv::Vec3b(200, 40, 255),
        cv::Vec3b(90, 30, 150),
        cv::Vec3b(255, 0, 255),
        cv::Vec3b(255, 150, 255),
        cv::Vec3b(75, 0, 75),
        cv::Vec3b(75, 0, 175),
        cv::Vec3b(0, 200, 255),
        cv::Vec3b(50, 120, 255),
        cv::Vec3b(0, 175, 0),
        cv::Vec3b(0, 60, 135),
        cv::Vec3b(80, 240, 150),
        cv::Vec3b(150, 240, 255),
        cv::Vec3b(0, 0, 255),
    };

    const int scale = scale_ > 0 ? scale_ : 1;
    const int img_w = snapshot.width * scale;
    const int img_h = snapshot.height * scale;
    cv::Mat img = cv::Mat::zeros(img_h, img_w, CV_8UC3);
    const bool has_color = snapshot.hasColor();

    for (int x = 0; x < snapshot.width; ++x) {
        for (int y = 0; y < snapshot.height; ++y) {
            int best_z = -1;
            uint8_t cls = 0;
            for (int z = snapshot.depth - 1; z >= 0; --z) {
                const size_t idx = snapshot.index(x, y, z);
                if (snapshot.classes[idx] != 0) {
                    best_z = z;
                    cls = snapshot.classes[idx];
                    break;
                }
            }
            if (best_z < 0 || cls == 0) continue;
            cv::Vec3b color = kClassColors[cls < 20 ? cls : 0];
            if (has_color) {
                const size_t idx = snapshot.index(x, y, best_z);
                if (snapshot.color_valid[idx] != 0) {
                    const uint8_t r = snapshot.rgb[idx * 3u + 0u];
                    const uint8_t g = snapshot.rgb[idx * 3u + 1u];
                    const uint8_t b = snapshot.rgb[idx * 3u + 2u];
                    color = cv::Vec3b(b, g, r);
                }
            }
            for (int dy = 0; dy < scale; ++dy) {
                const int row = (snapshot.height - 1 - y) * scale + dy;
                for (int dx = 0; dx < scale; ++dx) {
                    img.at<cv::Vec3b>(row, x * scale + dx) = color;
                }
            }
        }
    }

    // Ego marker at world position, oriented by ego_yaw (+x forward).
    const double gx = (static_cast<double>(packet.ego_x) - snapshot.origin_x) /
                      snapshot.resolution * scale;
    const double gy = (static_cast<double>(snapshot.height) -
                       (static_cast<double>(packet.ego_y) - snapshot.origin_y) /
                           snapshot.resolution) *
                      scale;
    const double c = std::cos(static_cast<double>(packet.ego_yaw));
    const double s = std::sin(static_cast<double>(packet.ego_yaw));
    const double len = std::max(6, 12 * scale);
    const double back = std::max(3, 4 * scale);
    const double half = std::max(3, 6 * scale);
    auto localToPixel = [&](double lx, double ly) {
        const double dx = c * lx - s * ly;
        const double dy = s * lx + c * ly;
        return cv::Point(static_cast<int>(std::lround(gx + dx)),
                         static_cast<int>(std::lround(gy - dy)));
    };
    const std::vector<cv::Point> ego_pts = {
        localToPixel(len, 0.0),
        localToPixel(-back, half),
        localToPixel(-back, -half),
    };
    const std::vector<std::vector<cv::Point>> polys = {ego_pts};
    cv::fillPoly(img, polys, cv::Scalar(255, 255, 0));
    cv::polylines(img, polys, true, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

    if (!output_dir_.empty()) {
        ensureDirectoryExists(output_dir_);
        char suffix[64];
        snprintf(suffix, sizeof(suffix), "temporal_map_%06" PRIu64 ".png",
                 packet.frame_id);
        const std::string filename = output_dir_ + "/" + suffix;
        if (!cv::imwrite(filename, img)) {
            LOG_WARN_FMT("[TemporalMapVisualizerNode] Failed to write {}", filename);
        }
    }
    if (!video_path_.empty()) {
        if (!video_state_) {
            video_state_ = std::make_unique<VideoWriterState>();
        }
        if (!video_state_->writer && !video_state_->failed) {
            const std::filesystem::path vp(video_path_);
            if (vp.has_parent_path()) {
                ensureDirectoryExists(vp.parent_path().string());
            }
            auto openWriter = [&](const char* tag) {
                auto writer = std::make_unique<cv::VideoWriter>();
                writer->open(video_path_,
                             cv::VideoWriter::fourcc(tag[0], tag[1], tag[2], tag[3]),
                             video_fps_, cv::Size(img.cols, img.rows));
                return writer;
            };
            auto writer = openWriter("avc1");
            if (!writer->isOpened()) {
                LOG_WARN_FMT("[TemporalMapVisualizerNode] avc1 writer unavailable for {}; "
                             "trying mp4v", video_path_);
                writer = openWriter("mp4v");
            }
            if (!writer->isOpened()) {
                LOG_WARN_FMT("[TemporalMapVisualizerNode] Failed to open video writer for {}",
                             video_path_);
                video_state_->failed = true;
            } else {
                video_state_->size = cv::Size(img.cols, img.rows);
                video_state_->writer = std::move(writer);
                LOG_INFO_FMT("[TemporalMapVisualizerNode] Recording video: {} ({}x{}, fps={:.2f})",
                             video_path_, video_state_->size.width,
                             video_state_->size.height, video_fps_);
            }
        }
        if (video_state_->writer) {
            if (img.cols != video_state_->size.width ||
                img.rows != video_state_->size.height) {
                LOG_WARN_FMT("[TemporalMapVisualizerNode] Frame size changed; skipping video write");
            } else {
                video_state_->writer->write(img);
            }
        }
    }
    if (show_window_) {
        try {
            cv::imshow(window_name_, img);
            cv::waitKey(1);
        } catch (const cv::Exception& e) {
            LOG_WARN_FMT("[TemporalMapVisualizerNode] Display error: {}", e.what());
            show_window_ = false;
        }
    }
}

#endif  // WITH_OPENCV

REGISTER_NODE("temporal_map_visualizer", TemporalMapVisualizerNode)

}  // namespace nodes
}  // namespace lidar_core
