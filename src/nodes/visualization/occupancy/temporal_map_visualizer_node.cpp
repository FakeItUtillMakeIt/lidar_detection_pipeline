// src/nodes/visualization/occupancy/temporal_map_visualizer_node.cpp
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

#include "temporal_map_3d_renderer.h"

#include "3rd_party/log_mgr/log_mgr.h"
#include "nodes/registry/register_node.h"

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

void TemporalMapVisualizerNode::setRender3DConfig(const Render3DConfig& config) {
    const Render3DConfig defaults;
    Render3DConfig sanitized = config;
    sanitized.width = std::clamp(sanitized.width, 8, 4096);
    sanitized.height = std::clamp(sanitized.height, 8, 4096);
    if (!std::isfinite(sanitized.fov_deg) || sanitized.fov_deg <= 5.0f ||
        sanitized.fov_deg >= 120.0f) {
        sanitized.fov_deg = defaults.fov_deg;
    }
    if (!std::isfinite(sanitized.max_distance) || sanitized.max_distance <= 0.0f) {
        sanitized.max_distance = defaults.max_distance;
    } else if (sanitized.max_distance > 10000.0f) {
        sanitized.max_distance = 10000.0f;
    }
    auto finiteVec = [](const std::array<float, 3>& v) {
        return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
    };
    if (!finiteVec(sanitized.view_pos)) sanitized.view_pos = defaults.view_pos;
    if (!finiteVec(sanitized.view_target)) sanitized.view_target = defaults.view_target;
    render3d_config_ = sanitized;
}

void TemporalMapVisualizerNode::close() {
#ifdef WITH_OPENCV
    auto releaseState = [](std::unique_ptr<VideoWriterState>& state) {
        if (!state) return;
        if (state->writer) {
            if (state->writer->isOpened()) {
                state->writer->release();
            }
            state->writer.reset();
        }
        state->failed = false;
    };
    releaseState(video_state_);
    releaseState(video_state3d_);
    if (show_window_) {
        cv::destroyAllWindows();
    }
#else
    video_state_.reset();
    video_state3d_.reset();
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
    if (!video_state3d_) {
        video_state3d_ = std::make_unique<VideoWriterState>();
    } else {
        video_state3d_->writer.reset();
        video_state3d_->failed = false;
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
    if (render3d_config_.enabled) {
        if (!render3d_config_.output_dir.empty()) {
            ensureDirectoryExists(render3d_config_.output_dir);
        }
        if (!render3d_config_.video_path.empty()) {
            const std::filesystem::path vp(render3d_config_.video_path);
            if (vp.has_parent_path()) {
                ensureDirectoryExists(vp.parent_path().string());
            }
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
    if (render3d_config_.enabled) {
        LOG_INFO_FMT("[TemporalMapVisualizerNode] 3D render enabled: output_dir='{}', "
                     "video='{}', {}x{}, fov={:.1f}, max_dist={:.1f}, "
                     "view_pos=({:.2f},{:.2f},{:.2f}), target=({:.2f},{:.2f},{:.2f})",
                     render3d_config_.output_dir, render3d_config_.video_path,
                     render3d_config_.width, render3d_config_.height,
                     render3d_config_.fov_deg, render3d_config_.max_distance,
                     render3d_config_.view_pos[0], render3d_config_.view_pos[1],
                     render3d_config_.view_pos[2], render3d_config_.view_target[0],
                     render3d_config_.view_target[1], render3d_config_.view_target[2]);
    }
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
    const bool has_3d_output = render3d_config_.enabled &&
                               (!render3d_config_.output_dir.empty() ||
                                !render3d_config_.video_path.empty());
    if (output_dir_.empty() && video_path_.empty() && !show_window_ && !has_3d_output) {
        return;
    }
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

    const auto& class_colors = temporalMapSemanticColors();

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
            cv::Vec3b color = class_colors[cls < 20 ? cls : 0];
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

    if (has_3d_output) {
        cv::Mat img3d = renderTemporalMap3D(snapshot, packet, render3d_config_);
        if (!img3d.empty()) {
            if (!render3d_config_.output_dir.empty()) {
                ensureDirectoryExists(render3d_config_.output_dir);
                char suffix[64];
                snprintf(suffix, sizeof(suffix), "temporal_map_3d_%06" PRIu64 ".png",
                         packet.frame_id);
                const std::string filename = render3d_config_.output_dir + "/" + suffix;
                if (!cv::imwrite(filename, img3d)) {
                    LOG_WARN_FMT("[TemporalMapVisualizerNode] Failed to write {}", filename);
                }
            }
            if (!render3d_config_.video_path.empty()) {
                if (!video_state3d_) {
                    video_state3d_ = std::make_unique<VideoWriterState>();
                }
                if (!video_state3d_->writer && !video_state3d_->failed) {
                    const std::filesystem::path vp(render3d_config_.video_path);
                    if (vp.has_parent_path()) {
                        ensureDirectoryExists(vp.parent_path().string());
                    }
                    auto openWriter = [&](const char* tag) {
                        auto writer = std::make_unique<cv::VideoWriter>();
                        writer->open(render3d_config_.video_path,
                                     cv::VideoWriter::fourcc(tag[0], tag[1], tag[2], tag[3]),
                                     video_fps_, cv::Size(img3d.cols, img3d.rows));
                        return writer;
                    };
                    auto writer = openWriter("avc1");
                    if (!writer->isOpened()) {
                        LOG_WARN_FMT("[TemporalMapVisualizerNode] avc1 writer unavailable for {}; "
                                     "trying mp4v", render3d_config_.video_path);
                        writer = openWriter("mp4v");
                    }
                    if (!writer->isOpened()) {
                        LOG_WARN_FMT("[TemporalMapVisualizerNode] Failed to open 3D video writer "
                                     "for {}", render3d_config_.video_path);
                        video_state3d_->failed = true;
                    } else {
                        video_state3d_->size = cv::Size(img3d.cols, img3d.rows);
                        video_state3d_->writer = std::move(writer);
                        LOG_INFO_FMT("[TemporalMapVisualizerNode] Recording 3D video: {} "
                                     "({}x{}, fps={:.2f})",
                                     render3d_config_.video_path,
                                     video_state3d_->size.width,
                                     video_state3d_->size.height, video_fps_);
                    }
                }
                if (video_state3d_->writer) {
                    if (img3d.cols != video_state3d_->size.width ||
                        img3d.rows != video_state3d_->size.height) {
                        LOG_WARN_FMT("[TemporalMapVisualizerNode] 3D frame size changed; "
                                     "skipping video write");
                    } else {
                        video_state3d_->writer->write(img3d);
                    }
                }
            }
        }
    }
}

#endif  // WITH_OPENCV


void configureNode(TemporalMapVisualizerNode& node, const nlohmann::json& params) {
    configureNode(static_cast<IOutputNode&>(node), params);
    node.setScale(params.value("scale", 1));
    node.setVideoPath(params.value("video_path", std::string("")));
    node.setVideoFps(params.value("video_fps", 10.0));
    nodes::Render3DConfig cfg3d;
    cfg3d.enabled = params.value("enable_3d", cfg3d.enabled);
    if (params.contains("output_dir_3d") && params["output_dir_3d"].is_string()) {
        cfg3d.output_dir = params["output_dir_3d"].get<std::string>();
    }
    if (params.contains("video_path_3d") && params["video_path_3d"].is_string()) {
        cfg3d.video_path = params["video_path_3d"].get<std::string>();
    }
    cfg3d.width = params.value("render3d_width", cfg3d.width);
    cfg3d.height = params.value("render3d_height", cfg3d.height);
    cfg3d.fov_deg = params.value("view3d_fov", cfg3d.fov_deg);
    cfg3d.max_distance = params.value("view3d_max_distance", cfg3d.max_distance);
    auto parseVec3 = [&](const char* key, std::array<float, 3>& out) {
        if (!params.contains(key) || !params[key].is_array() ||
            params[key].size() != 3) {
            return;
        }
        if (!params[key][0].is_number() || !params[key][1].is_number() ||
            !params[key][2].is_number()) {
            return;
        }
        out = {params[key][0].get<float>(), params[key][1].get<float>(),
               params[key][2].get<float>()};
    };
    parseVec3("view3d_pos", cfg3d.view_pos);
    parseVec3("view3d_target", cfg3d.view_target);
    node.setRender3DConfig(cfg3d);
    LOG_INFO_FMT("[{}] Temporal map visualizer config: output_dir='{}', output_type='{}', scale={}, video_path='{}', video_fps={:.2f}, enable_3d={}, output_dir_3d='{}', video_path_3d='{}', size_3d={}x{}, fov_3d={:.1f}, max_dist_3d={:.1f}",
                 node.getName(), node.getOutputDir(),
                 params.value("output_type", std::string("file")),
                 node.getScale(), node.getVideoPath(),
                 node.getVideoFps(), cfg3d.enabled,
                 cfg3d.output_dir, cfg3d.video_path, cfg3d.width,
                 cfg3d.height, cfg3d.fov_deg, cfg3d.max_distance);
}

REGISTER_NODE("temporal_map_visualizer", TemporalMapVisualizerNode)

}  // namespace nodes
}  // namespace lidar_core
