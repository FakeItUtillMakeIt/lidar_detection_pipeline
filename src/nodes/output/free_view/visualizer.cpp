#include "scene.h"
#include "raster.h"
#include "nodes/registry/configured_node.h"
#include "controls.h"
#include <opencv2/highgui/highgui_c.h>
#include "3rd_party/log_mgr/log_mgr.h"

#include <opencv2/opencv.hpp>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <mutex>
#include <thread>

namespace lidar_core::nodes::view {
namespace {

class FreeView final : public core::Node {
public:
    explicit FreeView(const nlohmann::json& j)
        : Node("FreeView"), initial_(j), recording_(initial_),
          interactive_(j.value("view3d_interactive", false)),
          history_(j.value("view3d_history", 12)),
          fps_(j.value("video_fps", 10.)), path_(j.value("video_path_3d", "")),
          dir_(j.value("output_dir_3d", "")) {
        const auto renderer = j.value("view3d_renderer", "raycast");
        const auto device = j.value("view3d_device", "auto");
        if (renderer!="raycast" && renderer!="gaussian")
            throw std::invalid_argument("invalid view3d_renderer");
        if (device!="auto" && device!="cuda" && device!="cpu")
            throw std::invalid_argument("invalid view3d_device");
        gaussian_ = renderer=="gaussian";
        gpu_ = gaussian_ && device!="cpu" && cudaAvailable();
        if (device=="cuda" && !gpu_) throw std::invalid_argument("CUDA unavailable or non-Gaussian renderer");
        if (!std::isfinite(fps_) || fps_ <= 0 || fps_ > 240 || history_<1 || history_>120)
            throw std::invalid_argument("invalid video_fps or view3d_history");
        if (!interactive_ && path_.empty() && dir_.empty())
            throw std::invalid_argument("free_view_visualizer needs a window, video or PNG directory");
        if (!path_.empty() && (initial_.lens.width % 2 || initial_.lens.height % 2))
            throw std::invalid_argument("video requires even dimensions");
    }

    ~FreeView() override { stop(); }

    bool start() override {
        if (running_) return true;
        try {
            return initialize();
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[FreeView] Startup failed: {}", e.what());
            stop();
            return false;
        }
    }

    bool initialize() {
        if (!dir_.empty()) std::filesystem::create_directories(dir_);
        if (!path_.empty()) {
            const auto parent = std::filesystem::path(path_).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            const cv::Size size(initial_.lens.width, initial_.lens.height);
            if (!writer_.open(path_, cv::VideoWriter::fourcc('a','v','c','1'), fps_, size) &&
                !writer_.open(path_, cv::VideoWriter::fourcc('m','p','4','v'), fps_, size)) {
                LOG_ERROR_FMT("[FreeView] Cannot open {}", path_);
                return false;
            }
        }
        received_ = false;
        LOG_INFO_FMT("[FreeView] renderer={} device={}", gaussian_?"gaussian":"raycast", gpu_?"cuda":"cpu");
        recording_ = initial_;
        running_ = true;
        if (interactive_) {
            if (!std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
                LOG_WARN_FMT("[FreeView] No display, use file output");
                if (dir_.empty() && path_.empty()) { running_ = false; return false; }
            } else {
                std::promise<bool> ready;
                auto result = ready.get_future();
                worker_ = std::thread(&FreeView::display, this, std::move(ready));
                if (!result.get() && dir_.empty() && path_.empty()) {
                    stop();
                    return false;
                }
            }
        }
        return true;
    }

    void stop() override {
        running_ = false;
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lock(input_);
        writer_.release();
        frames_.clear();
    }

    bool keepOpen() const override { return open_ && received_; }

    void pushData(std::shared_ptr<core::BasePacket> data) override {
        std::lock_guard<std::mutex> lock(input_);
        if (!running_ || !data) return;
        auto scene = std::make_shared<Scene>();
        if (auto map = std::dynamic_pointer_cast<core::TemporalOccupancyPacket>(data)) {
            if (!map->snapshot) return;
            scene->pose = *map;
            if (gaussian_) {
                scene->points = surfacePoints(*map->snapshot);
                scene->pose.snapshot.reset();
            }
        } else if (auto packet = std::dynamic_pointer_cast<GaussianPacket>(data)) {
            if (!gaussian_ || !packet->points) {
                LOG_ERROR_FMT("[FreeView] Gaussian map requires view3d_renderer=gaussian");
                return;
            }
            scene->pose = packet->pose;
            scene->points = packet->points;
        } else {
            LOG_ERROR_FMT("[FreeView] Expected a temporal map");
            return;
        }
        if (open_) {
            std::lock_guard<std::mutex> guard(queue_);
            frames_.push_back(scene);
            if (frames_.size() > static_cast<size_t>(history_)) frames_.pop_front();
            received_ = true;
        }
        // Lossless frame sequence for file output, independent of UI event timing.
        if (!dir_.empty() || writer_.isOpened()) {
            auto img = scene->render(recording_, gpu_);
            if (!dir_.empty()) {
                const auto file = dir_ + "/view_" + cv::format("%06llu",
                    static_cast<unsigned long long>(data->frame_id)) + ".png";
                if (!cv::imwrite(file, img)) LOG_ERROR_FMT("[FreeView] Cannot save {}", file);
            }
            if (writer_.isOpened()) writer_.write(img);
            recording_.advance(1./fps_);
        }
    }

private:
    void display(std::promise<bool> ready) {
        using Clock = std::chrono::steady_clock;
        const std::string win = "Free View 3D";
        Controls ctrl{initial_};
        std::shared_ptr<const Scene> current;
        bool paused = false;
        int step = 0;
        try {
            cv::namedWindow(win, cv::WINDOW_AUTOSIZE);
            cv::setMouseCallback(win, Controls::mouse, &ctrl);
            open_ = true;
            ready.set_value(true);
            auto last = Clock::now();
            while (running_) {
                if (!current || !paused || step) {
                    std::lock_guard<std::mutex> lock(queue_);
                    if (!frames_.empty()) {
                        auto it = std::find(frames_.begin(), frames_.end(), current);
                        if (!paused) it = std::prev(frames_.end());
                        else if (it == frames_.end()) it = frames_.begin();
                        else if (step < 0 && it != frames_.begin()) --it;
                        else if (step > 0 && std::next(it) != frames_.end()) ++it;
                        if (current != *it) { current = *it; ctrl.dirty = true; }
                    }
                    step = 0;
                }
                const auto now = Clock::now();
                if (current && (ctrl.dirty || ctrl.camera.rotating)) {
                    ctrl.camera.advance(std::chrono::duration<double>(now-last).count());
                    auto img = current->render(ctrl.camera, gpu_);
                    cv::putText(img, paused ? "PAUSED   [ ] step   Space live   Esc exit" :
                                "LIVE   Space pause   F follow   T top   O orbit   R reset   Esc exit",
                                {8,img.rows-10}, cv::FONT_HERSHEY_SIMPLEX, .45,
                                {255,255,255}, 1, cv::LINE_AA);
                    cv::imshow(win,img);
                    ctrl.dirty = false;
                }
                last = now;
                const int k = cv::waitKey(12);
                if (k==27 || !cvGetWindowHandle(win.c_str())) break;
                if (k<0) continue;
                if (k==' ') paused = !paused;
                else if (k=='[' || k==']') { paused = true; step = k=='[' ? -1 : 1; }
                else if (k=='r') ctrl.camera = initial_;
                else ctrl.camera.key(k);
                ctrl.dirty = true;
            }
            cv::destroyWindow(win);
            cv::waitKey(1);
        } catch (const std::exception& e) {
            if (!open_) ready.set_value(false);
            LOG_ERROR_FMT("[FreeView] Window closed: {}", e.what());
        }
        open_ = false;
    }

    Camera initial_, recording_;
    bool interactive_, gaussian_ = false, gpu_ = false;
    int history_;
    double fps_;
    std::string path_, dir_;
    cv::VideoWriter writer_;
    std::mutex input_, queue_;
    std::thread worker_;
    std::atomic<bool> open_{false}, received_{false};
    std::deque<std::shared_ptr<const Scene>> frames_;
};

Register<FreeView> registration("free_view_visualizer");
} // namespace
} // namespace lidar_core::nodes::view
