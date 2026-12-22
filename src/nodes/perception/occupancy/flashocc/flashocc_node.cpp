#include "manifest.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/interfaces/i_infer_node.h"
#include "nodes/registry/register_node.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <opencv2/imgcodecs.hpp>

namespace lidar_core::nodes {
namespace flashocc {
namespace {
constexpr std::array<const char*, kViews> names = {
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"};

template<size_t N>
void readVector(const nlohmann::json& obj, const char* key, std::array<float, N>& dst) {
    const auto& data = obj.at(key);
    if (!data.is_array() || data.size() != N)
        throw std::runtime_error(std::string("invalid shape for ") + key);
    for (size_t i = 0; i < N; ++i) {
        if (!data[i].is_number() || !std::isfinite(dst[i] = data[i].get<float>()))
            throw std::runtime_error(std::string("invalid calibration in ") + key);
    }
}

using Decoded = std::array<cv::Mat, kViews>;
Decoded decode(const Frame& frame) {
    Decoded result;
    auto read = [&](int i) {
        auto& img = result[i];
        img = cv::imread(frame.paths[i], cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (img.cols != kWidth || img.rows != kHeight || img.type() != CV_8UC3 || !img.isContinuous())
            throw std::runtime_error("expected 1600x900 BGR image at " + frame.paths[i]);
    };
    std::array<std::future<void>, kViews-1> workers;
    for (int i = 1; i < kViews; ++i)
        workers[i-1] = std::async(std::launch::async, read, i);
    read(0);
    for (auto& worker : workers) worker.get();
    return result;
}
} // namespace

Manifest loadManifest(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open " + path.string());
    auto root = nlohmann::json::parse(input);
    const auto& frames = root.at("frames");
    if (!frames.is_array() || frames.empty()) throw std::runtime_error("empty camera manifest");
    Manifest result;
    for (const auto& item : frames) {
        if (!item.at("frame_id").is_number_unsigned()) throw std::runtime_error("invalid frame_id");
        const auto id = item.at("frame_id").get<uint64_t>();
        if (result.count(id)) throw std::runtime_error("duplicate frame " + std::to_string(id));
        auto& frame = result[id];
        readVector(item, "lidar_translation", frame.lidar_translation);
        const auto& views = item.at("cameras");
        if (!views.is_array() || views.size() != kViews)
            throw std::runtime_error("expected six cameras on frame " + std::to_string(id));
        for (const auto& view : views) {
            auto name = view.at("name").get<std::string>();
            auto i = std::find(names.begin(), names.end(), name) - names.begin();
            if (i == kViews || !frame.paths[i].empty())
                throw std::runtime_error("unknown or duplicate camera " + name);
            auto image = path.parent_path() / view.at("image").get<std::string>();
            if (!std::filesystem::is_regular_file(image))
                throw std::runtime_error("missing camera image " + image.string());
            frame.paths[i] = image.string();
            auto& ray = frame.rays[i];
            readVector(view, "pixel_depth_to_key_ego", ray);
            const cv::Matx34f transform(ray.data());
            const double det = cv::determinant(transform.get_minor<3, 3>(0, 0));
            if (!(det > 0) || !std::isfinite(det))
                throw std::runtime_error("invalid ray transform for " + name);
        }
    }
    return result;
}
} // namespace flashocc

class FlashOccTrtNode final : public IInferNode {
public:
    FlashOccTrtNode() : IInferNode("FlashOccTrtNode") {}
    void setParams(const nlohmann::json& params) override {
        camera_ = params.at("camera_engine").get<std::string>();
        manifest_ = params.at("camera_manifest").get<std::string>();
        dump_ = params.value("dump_dir", "");
    }
    void setModelParams(const std::string& model, float, float) override { model_ = model; }
    std::string getModelPath() const override { return model_; }

    bool loadModel(const std::string& model) override {
        engine_.reset();
        try {
            frames_ = flashocc::loadManifest(manifest_);
            engine_ = std::make_unique<flashocc::Engine>(camera_, model);
            if (!dump_.empty()) std::filesystem::create_directories(dump_);
            LOG_INFO_FMT("[FlashOCC] TensorRT R50 frames={} grid=200x200x16 voxel=0.4", frames_.size());
            return true;
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[FlashOCC] Initialization failed: {}", e.what());
            return false;
        }
    }
    bool start() override {
        running_ = bool(engine_);
        return running_;
    }
    void stop() override { running_ = false; }

    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        using namespace flashocc;
        using Clock = std::chrono::steady_clock;
        if (!running_ || !std::dynamic_pointer_cast<core::PointCloudPacket>(packet))
            throw std::runtime_error("FlashOCC expected a point cloud trigger on a running node");
        const auto start = Clock::now();
        const auto id = packet->frame_id;
        auto out = std::make_shared<core::OccupancyPacket>();
        try {
            const auto it = frames_.find(id);
            if (it == frames_.end()) throw std::runtime_error("missing camera frame");
            const auto& frame = it->second;
            const auto decoded = decode(frame);
            Images images;
            for (int i = 0; i < kViews; ++i) images[i] = decoded[i].data;
            const auto ready = Clock::now();
            engine_->infer(images, frame.rays, out->classes);
            const auto done = Clock::now();
            out->frame_id = id;
            out->timestamp_ns = packet->timestamp_ns;
            out->width = out->height = kSide;
            out->depth = kLevels;
            out->voxel_size = kResolution;
            out->origin_x = -40.f - frame.lidar_translation[0];
            out->origin_y = -40.f - frame.lidar_translation[1];
            out->origin_z = -1.f - frame.lidar_translation[2];
            if (!dump_.empty()) {
                char name[32];
                std::snprintf(name, sizeof(name), "%06llu.bin", static_cast<unsigned long long>(id));
                std::ofstream file(std::filesystem::path(dump_) / name, std::ios::binary);
                file.exceptions(std::ios::failbit | std::ios::badbit);
                file.write(reinterpret_cast<const char*>(out->classes.data()), out->classes.size());
                file.close();
            }
            using Ms = std::chrono::duration<double, std::milli>;
            LOG_INFO_FMT("[FlashOCC] frame={} cameras=6 inference_ms={:.2f} total_ms={:.2f}",
                         id, Ms(done-ready).count(), Ms(done-start).count());
        } catch (const std::exception& e) {
            // Abort fan-out before the planner can fall back to tracks alone.
            throw std::runtime_error("[FlashOCC] failed frame=" + std::to_string(id) + " " + e.what());
        }
        broadcast(out);
    }

private:
    std::string camera_, model_, manifest_, dump_;
    flashocc::Manifest frames_;
    std::unique_ptr<flashocc::Engine> engine_;
};

REGISTER_NODE("flashocc_trt_infer", FlashOccTrtNode)
} // namespace lidar_core::nodes
