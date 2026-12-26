#include "timeline.h"
#include "temporal_resolve.h"
#include "local_map.h"
#include <condition_variable>
#include "raster.h"
#include "nodes/registry/configured_node.h"
#include "controls.h"
#include <opencv2/highgui/highgui_c.h>
#include "3rd_party/log_mgr/log_mgr.h"

#include <opencv2/opencv.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <limits>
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
          dir_(j.value("output_dir_3d", "")),
          navigation_route_(j.value("view3d_navigation_route", "")),
          navigation_trajectory_(j.value("view3d_navigation_trajectory", "")),
          navigation_summary_(j.value("view3d_navigation_summary", "")),
          navigation_local_(j.value("view3d_navigation_local_plans", "")),
          navigation_enabled_(j.value("view3d_navigation_overlay", true)) {
        if (navigation_route_.empty() != navigation_trajectory_.empty() ||
            (!navigation_local_.empty() && navigation_route_.empty()))
            throw std::invalid_argument("navigation overlay requires route and trajectory CSV");
        const double hz=j.value("view3d_render_hz",0.);
        const int delay=j.value("view3d_delay_ms",200);
        if (hz!=0 && (!(hz>=1 && hz<=240) || delay<0 || delay>2000 || history_<2))
            throw std::invalid_argument("invalid real-time render rate, delay or history");
        paced_=hz!=0;
        freshness_=j.value("view3d_freshness",false);
        if (paced_) {
            interval_=std::chrono::nanoseconds(int64_t(std::ceil(1.e9/hz)));
            delay_=std::chrono::milliseconds(delay);
            fps_=hz;
        }
        const auto renderer = j.value("view3d_renderer", "raycast");
        const auto device = j.value("view3d_device", "auto");
        if (renderer!="raycast" && renderer!="gaussian")
            throw std::invalid_argument("invalid view3d_renderer");
        if (device!="auto" && device!="cuda" && device!="cpu")
            throw std::invalid_argument("invalid view3d_device");
        gaussian_ = renderer=="gaussian";
        simulation_ = j.value("view3d_navigation_simulation", false);
        if (simulation_ && (!navigation_enabled_ || navigation_route_.empty() || !gaussian_ ||
                            !initial_.follow || interactive_ || paced_))
            throw std::invalid_argument("Simulation requires offline Gaussian follow, navigation CSV and view3d_render_hz=0");
        if (j.value("view3d_local_map",false)) {
            measured_only_=j.value("view3d_measured_only",false);
            inset_size_=std::min({200,initial_.lens.height/3,initial_.lens.width/3});
            if (!gaussian_ || inset_size_<150)
                throw std::invalid_argument("local map requires a Gaussian view at least 450x450");
        }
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
        perception_={};
        local_={};
        local_.measured_only=measured_only_;
        navigation_.reset();
        if (navigation_enabled_ && !navigation_route_.empty()) {
            navigation_=NavigationOverlay::load(
                navigation_route_,navigation_trajectory_,navigation_summary_,navigation_local_);
            LOG_INFO_FMT("[FreeView] navigation overlay route={} length={:.1f} m trajectory={} vehicle={}x{}",
                         navigation_route_,navigation_->length(),
                         navigation_trajectory_.substr(navigation_trajectory_.find_last_of('/')+1),
                         navigation_->vehicle_length(),navigation_->vehicle_width());
        }
        received_ = false;
        LOG_INFO_FMT("[FreeView] renderer={} device={}", gaussian_?"gaussian":"raycast", gpu_?"cuda":"cpu");
        if (simulation_ && (navigation_->duration() < 0 ||
                            !std::isfinite(navigation_->recording_duration()) ||
                            navigation_->recording_duration() < 0))
            throw std::invalid_argument(
                "Simulation requires trajectory time_s and recording_duration_s in summary");
        record_history_={};
        output_frame_ = 0;
        recording_ = initial_;
        running_ = true;
        if (interactive_ && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
            LOG_WARN_FMT("[FreeView] No display, use file output");
            if (dir_.empty() && path_.empty()) { running_=false; return false; }
            interactive_=false;
        }
        if (interactive_ || paced_) {
            maps_=0;
            pending_=false;
            accepting_=true;
            std::promise<bool> ready;
            auto result=ready.get_future();
            worker_=std::thread(&FreeView::display,this,std::move(ready));
            if (!result.get() && (paced_ || (dir_.empty() && path_.empty()))) {
                stop();
                return false;
            }
        }
        return true;
    }

    void stop() override {
        bool was_running = false;
        {
            std::lock_guard<std::mutex> guard(queue_);
            was_running = running_;
            running_=false;
        }
        changed_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lock(input_);
        if (was_running && simulation_ && previous_ && navigation_) {
            try {
                render_frames(std::numeric_limits<double>::infinity(), nullptr, true);
            } catch (const std::exception& e) {
                LOG_ERROR_FMT("[FreeView] Simulation flush failed: {}", e.what());
            }
        }
        previous_.reset();
        writer_.release();
        frames_.clear();
    }

    bool keepOpen() const override { return (open_ && received_) || pending_; }

    void pushData(std::shared_ptr<core::BasePacket> data) override {
        std::lock_guard<std::mutex> lock(input_);
        if (!running_ || !data) return;
        if (initial_.layers!=Layers::Off && perception_.push(data)) return;
        auto scene = std::make_shared<Scene>();
        if (auto map = std::dynamic_pointer_cast<core::TemporalOccupancyPacket>(data)) {
            if (inset_size_) {
                scene=local_.pair(data->frame_id,nullptr,map,inset_size_);
                if (!scene) return;
            } else {
                if (!map->snapshot) return;
                scene->pose = *map;
                if (gaussian_) {
                    scene->points = surfacePoints(*map->snapshot);
                    scene->pose.snapshot.reset();
                }
            }
        } else if (auto packet = std::dynamic_pointer_cast<GaussianPacket>(data)) {
            if (!gaussian_ || !packet->points) {
                LOG_ERROR_FMT("[FreeView] Gaussian map requires view3d_renderer=gaussian");
                return;
            }
            scene->pose = packet->pose;
            scene->points = packet->points;
            scene->dense = packet->dense;
            scene->surfaces = packet->surfaces;
            scene->sample_time=packet->sample_time;
            scene->dispatch_time=packet->dispatch_time;
            scene->build_start=packet->build_start;
            scene->reset_map=packet->reset_map;
            if (initial_.layers!=Layers::Off) {
                scene->perception=perception_.sample(*packet);
                const auto& info=*scene->perception;
                LOG_INFO_FMT("[Perception] frame={} occ={} path_points={} moving={} instances={} speeds={} forecasts={}",
                             packet->frame_id,!info.labels.empty(),info.path.size(),
                             info.moving.size()+info.trails,info.instances.size(),info.speeds,
                             info.predictions ? info.predictions->moving.size() : 0);
            }
            if (inset_size_) {
                scene=local_.pair(data->frame_id,scene,nullptr,inset_size_);
                if (!scene) return;
            }
        } else {
            // Disabling the layers in a planning config keeps the same edges.
            if (std::dynamic_pointer_cast<core::OccupancyPacket>(data) ||
                std::dynamic_pointer_cast<core::DetectionPacket>(data) ||
                std::dynamic_pointer_cast<core::PredictionPacket>(data) ||
                std::dynamic_pointer_cast<core::PlanningPacket>(data)) return;
            LOG_ERROR_FMT("[FreeView] Expected a temporal or Gaussian map");
            return;
        }
        // With no rolling-map pair the transient layer still belongs to the display.
        if (scene->dense && !scene->dense->empty() && scene->points) {
            auto combined=std::make_shared<Points>(*scene->points);
            combined->insert(combined->end(),scene->dense->begin(),scene->dense->end());
            scene->points=std::move(combined);
            scene->dense.reset();
        }
        scene->navigation=navigation_;
        if (inset_size_) LOG_INFO_FMT("[LocalMap] paired frame={}",data->frame_id);
        if (simulation_) {
            static std::atomic<std::uint64_t> next_upload{1};
            scene->upload_id=next_upload.fetch_add(1,std::memory_order_relaxed);
            replay(scene);
            return;
        }
        if (open_ || paced_) {
            std::lock_guard<std::mutex> guard(queue_);
            if (!accepting_) return;
            const auto now=RenderClock::now();
            // Count inference time inside the display delay. Never change the latency clock.
            if (paced_ && freshness_ && scene->dispatch_time!=RenderClock::time_point{} &&
                scene->dispatch_time<=now) scene->sample_time=scene->dispatch_time;
            if (scene->sample_time==RenderClock::time_point{}) scene->sample_time=now;
            if (!frames_.empty() && scene->sample_time<=frames_.back()->sample_time)
                frames_.clear();
            // Frame numbers can repeat after a seek or across multiple viewers.
            static std::atomic<std::uint64_t> next_upload{1};
            scene->upload_id=next_upload.fetch_add(1,std::memory_order_relaxed);
            scene->queued=now;
            frames_.push_back(scene);
            if (frames_.size()>size_t(history_)) frames_.pop_front();
            if (paced_ && freshness_)
                while (frames_.size()>2 && frames_[1]->sample_time+delay_+interval_<now)
                    frames_.pop_front();
            if (!maps_++) first_map_=now;
            last_map_=now;
            received_=true;
            if (paced_) {
                pending_=true;
                changed_.notify_one();
                return;
            }
        }
        // Legacy offline mode writes one image per input, independent of the UI.
        if (!dir_.empty() || writer_.isOpened()) {
            if (!dir_.empty() && scene->reference) {
                Scene reference=*scene;
                reference.points=scene->reference;
                reference.upload_id=0;
                const auto path=dir_+"/reference_"+cv::format("%06llu",static_cast<unsigned long long>(data->frame_id))+".png";
                if (!cv::imwrite(path,reference.render(recording_,gpu_)))
                    throw std::runtime_error("Failed to save reference frame");
            }
            write(scene->render(recording_,gpu_,&record_history_),data->frame_id);
            recording_.advance(1./fps_);
        }
    }

private:
    // Hold the latest recorded geometry while sampling the car at video rate.
    void replay(const std::shared_ptr<Scene>& scene) {
        const auto stamp = scene->pose.timestamp_ns;
        if (!previous_) first_stamp_ = stamp;
        else if (stamp <= previous_->pose.timestamp_ns)
            throw std::runtime_error("Simulation requires increasing map timestamps");
        const double elapsed = (stamp - first_stamp_) * 1.e-9;
        render_frames(elapsed, scene.get(), false);
        previous_ = scene;
    }

    void render_frames(double elapsed, const Scene* newest, bool finish) {
        const double end =
            std::max<double>(navigation_->duration(), navigation_->recording_duration());
        while (output_frame_ / fps_ <= end + 1.e-5) {
            const double t = output_frame_ / fps_;
            if (!finish && t > elapsed + 1.e-9) break;
            const Scene& source =
                finish || (previous_ && t < elapsed - 1.e-9) ? *previous_ : *newest;
            Scene frame = source;
            frame.simulation_time = float(t);
            const auto car = navigation_->pose_at_time(frame.simulation_time);
            auto& pose = frame.pose;
            const auto ground = navigation_->pose_at_progress(
                navigation_->progress_at(pose.ego_x, pose.ego_y)).z;
            pose.ego_z += car.z - ground;
            pose.ego_x = car.x;
            pose.ego_y = car.y;
            pose.ego_yaw = car.yaw;
            // The local inset is centred on the recorded car.
            frame.inset.release();
            write(frame.render(recording_, gpu_,&record_history_), output_frame_++);
        }
    }

    void write(const cv::Mat& img,uint64_t id) {
        if (!dir_.empty()) {
            const auto file=dir_+"/view_"+cv::format("%06llu",static_cast<unsigned long long>(id))+".png";
            if (!cv::imwrite(file,img)) LOG_ERROR_FMT("[FreeView] Cannot save {}",file);
        }
        if (writer_.isOpened()) writer_.write(img);
    }

    void display(std::promise<bool> ready) {
        using Clock=RenderClock;
        const std::string win="Free View 3D";
        Controls ctrl{initial_};
        TemporalResolve history;
        std::shared_ptr<const Scene> current;
        Scene displayed;
        bool paused=false, started=false;
        int step=0;
        uint64_t rendered=0,missed=0,interpolated=0;
        Clock::time_point deadline{},last_tick{},first_done{},last_done{};
        double total_ms=0;
        std::uint64_t last_profiled=0;
        try {
            if (paced_ && gpu_ && !prepareCuda()) throw std::runtime_error("CUDA startup failed");
            if (interactive_) {
                cv::namedWindow(win,cv::WINDOW_AUTOSIZE);
                cv::setMouseCallback(win,Controls::mouse,&ctrl);
                open_=true;
            }
            ready.set_value(true);
            started=true;
            while (running_) {
                Scene scene;
                bool draw=false,between=false;
                auto tick=Clock::now();
                {
                    std::unique_lock<std::mutex> lock(queue_);
                    if (paced_) {
                        if (!interactive_)
                            changed_.wait(lock,[&]{return !running_ || pending_.load();});
                        if (!running_) break;
                        if (deadline==Clock::time_point{} && !frames_.empty())
                            deadline=frames_.front()->sample_time+delay_;
                        if (deadline!=Clock::time_point{}) {
                            changed_.wait_until(lock,deadline,[&]{return !running_;});
                            if (!running_) break;
                            const auto late=Clock::now()-deadline;
                            if (late>=interval_) {
                                const auto skips=late/interval_;
                                missed+=skips;
                                deadline+=skips*interval_;
                            }
                            tick=deadline;
                            deadline+=interval_;
                        }
                    }
                    if (!frames_.empty()) {
                        if (paced_ && !paused) {
                            const auto target=tick-delay_;
                            scene=sampleScene(frames_,target,between);
                            draw=pending_ || ctrl.dirty || ctrl.camera.rotating;
                            const auto source=std::find_if(frames_.begin(),frames_.end(),
                                [&](const auto& p){return p->pose.frame_id==scene.pose.frame_id;});
                            current=source!=frames_.end()?*source:frames_.back();
                        } else if (paused && current && !step) {
                            // Hold the exact interpolated pose even after history eviction.
                            scene=displayed;
                            draw=ctrl.dirty || ctrl.camera.rotating;
                        } else {
                            auto it=std::find(frames_.begin(),frames_.end(),current);
                            if (!paused) it=std::prev(frames_.end());
                            else if (it==frames_.end()) it=frames_.begin();
                            else if (step<0 && it!=frames_.begin()) --it;
                            else if (step>0 && std::next(it)!=frames_.end()) ++it;
                            draw=current!=*it || ctrl.dirty || ctrl.camera.rotating;
                            current=*it;
                            scene=*current;
                        }
                        step=0;
                    }
                }
                if (last_tick!=Clock::time_point{})
                    ctrl.camera.advance(std::chrono::duration<double>(tick-last_tick).count());
                last_tick=tick;
                if (draw) {
                    displayed=scene;
                    const auto begin=Clock::now();
                    auto img=scene.render(ctrl.camera,gpu_,&history);
                    const auto render_done=Clock::now();
                    if (paced_) write(img,rendered);
                    const auto write_done=Clock::now();
                    if (interactive_) {
                        cv::putText(img,paused ? "PAUSED   [ ] step   Space live   Esc exit" :
                            "LIVE   Space pause   F follow   T top   O orbit   P layers   R reset   Esc exit",
                            {8,img.rows-10},cv::FONT_HERSHEY_SIMPLEX,.45,{255,255,255},1,cv::LINE_AA);
                        cv::imshow(win,img);
                    }
                    ctrl.dirty=false;
                    if (paced_) {
                        last_done=write_done;
                        if (!rendered) first_done=last_done;
                        // Report the first output using this snapshot, not every interpolated pose.
                        if (!interactive_ && scene.upload_id!=last_profiled &&
                            scene.dispatch_time!=Clock::time_point{}) {
                            last_profiled=scene.upload_id;
                            auto ms=[](Clock::duration d) {
                                return std::chrono::duration<double,std::milli>(d).count();
                            };
                            LOG_INFO_FMT("[ReplayLatency] frame={} upstream_ms={:.2f} map_ms={:.2f} "
                                         "queue_ms={:.2f} render_ms={:.2f} total_ms={:.2f}",
                                         scene.pose.frame_id,ms(scene.build_start-scene.dispatch_time),
                                         ms(scene.queued-scene.build_start),ms(begin-scene.queued),
                                         ms(last_done-begin),ms(last_done-scene.dispatch_time));
                            LOG_INFO_FMT("[EncodeLatency] frame={} encode_ms={:.2f}",
                                         scene.pose.frame_id,ms(last_done-render_done));
                        }
                        ++rendered;
                        interpolated+=between;
                        total_ms+=std::chrono::duration<double,std::milli>(last_done-begin).count();
                        std::lock_guard<std::mutex> lock(queue_);
                        if (scene.sample_time>=frames_.back()->sample_time) pending_=false;
                    }
                }
                if (!interactive_) continue;
                const int k=cv::waitKey(paced_ && current ? 1 : 12);
                if (k==27 || !cvGetWindowHandle(win.c_str())) break;
                if (k<0) continue;
                if (k==' ') paused=!paused;
                else if (k=='[' || k==']') { paused=true; step=k=='[' ? -1:1; }
                else if (k=='r') ctrl.camera=initial_;
                else ctrl.camera.key(k);
                ctrl.dirty=true;
            }
        } catch (const std::exception& e) {
            if (!started) ready.set_value(false);
            LOG_ERROR_FMT("[FreeView] Render worker stopped: {}",e.what());
        }
        if (open_) {
            try { cv::destroyWindow(win); cv::waitKey(1); } catch (const cv::Exception&) {}
        }
        open_=false;
        if (paced_) {
            std::lock_guard<std::mutex> lock(queue_);
            accepting_=false;
            pending_=false;
            const double seconds=std::chrono::duration<double>(last_done-first_done).count();
            const double span=std::chrono::duration<double>(last_map_-first_map_).count();
            LOG_INFO_FMT("[FreeView] maps={} map_hz={:.2f} rendered={} render_hz={:.2f} interpolated={} missed={} avg_ms={:.2f}",
                         maps_,span>0?(maps_-1)/span:0.,rendered,seconds>0?(rendered-1)/seconds:0.,
                         interpolated,missed,rendered ? total_ms/rendered:0.);
        }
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
    History frames_;
    LocalMap local_;
    std::shared_ptr<const NavigationOverlay> navigation_;
    std::string navigation_route_,navigation_trajectory_,navigation_summary_,navigation_local_;
    bool navigation_enabled_=true, simulation_=false;
    std::shared_ptr<Scene> previous_;
    uint64_t output_frame_=0, first_stamp_=0;
    bool measured_only_=false;
    TemporalResolve record_history_;
    int inset_size_=0;
    PerceptionHistory perception_;
    bool freshness_=false, paced_=false, accepting_=false;
    std::condition_variable changed_;
    std::atomic<bool> pending_{false};
    RenderClock::duration interval_{},delay_{};
    RenderClock::time_point first_map_{},last_map_{};
    uint64_t maps_=0;
};

Register<FreeView> registration("free_view_visualizer");
} // namespace
} // namespace lidar_core::nodes::view
