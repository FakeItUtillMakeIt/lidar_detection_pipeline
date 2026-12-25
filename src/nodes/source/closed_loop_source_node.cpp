#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/interfaces/i_source_node.h"
#include "nodes/registry/configured_node.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lidar_core::nodes {
namespace {

struct RecordedFrame {
    std::filesystem::path path;
    uint64_t frame_id = 0;
};

uint64_t frameIdFromName(const std::filesystem::path& path) {
    const auto name = path.filename().string();
    size_t digits = 0;
    while (digits < name.size() && name[digits] >= '0' && name[digits] <= '9') ++digits;
    if (!digits) throw std::runtime_error("recorded cloud name has no frame id: " + name);
    return std::stoull(name.substr(0, digits));
}

class ClosedLoopSource final : public IPacketSource {
public:
    explicit ClosedLoopSource(const nlohmann::json& params)
        : IPacketSource("ClosedLoopSource"),
          input_path_(params.at("input_path").get<std::string>()),
          loop_(params.value("loop", true)),
          max_frames_(params.value("max_frames", 0)),
          start_index_(params.value("start_frame_index", 0)),
          frame_period_ns_(uint64_t(std::llround(params.value("frame_period_s", .1) * 1e9))),
          start_timestamp_ns_(params.value("start_timestamp_ns", 1000000000ULL)) {
        if (input_path_.empty() || frame_period_ns_ == 0 || start_timestamp_ns_ == 0)
            throw std::invalid_argument("invalid closed-loop source timing");
    }

    bool start() override {
        frames_.clear();
        const auto directory = std::filesystem::path(input_path_);
        if (std::filesystem::is_directory(directory)) {
            for (const auto& entry : std::filesystem::directory_iterator(directory)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".bin") continue;
                frames_.push_back({entry.path(), frameIdFromName(entry.path())});
            }
        } else if (std::filesystem::is_regular_file(directory)) {
            frames_.push_back({directory, frameIdFromName(directory)});
        }
        std::sort(frames_.begin(), frames_.end(), [](const RecordedFrame& a, const RecordedFrame& b) {
            return a.path.filename().string() < b.path.filename().string();
        });
        if (frames_.empty() || (!loop_ && start_index_ >= frames_.size()))
            throw std::runtime_error("closed-loop cloud source is empty or start index is invalid");
        emitted_ = 0;
        running_ = true;
        LOG_INFO_FMT("[ClosedLoopSource] frames={} loop={} max_frames={} start_index={} period_ms={:.1f}",
                     frames_.size(), loop_, max_frames_, start_index_, frame_period_ns_ * 1e-6);
        return true;
    }

    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket>) override {}

    bool atEnd() const override {
        if (!running_) return true;
        if (max_frames_ && emitted_ >= max_frames_) return true;
        return !loop_ && emitted_ + start_index_ >= frames_.size();
    }

    std::shared_ptr<core::BasePacket> readPacket() override {
        if (atEnd()) return {};
        const size_t index = (start_index_ + emitted_) % frames_.size();
        const auto& recorded = frames_[index];
        std::ifstream file(recorded.path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) throw std::runtime_error("cannot open recorded cloud: " + recorded.path.string());
        const auto bytes = file.tellg();
        if (bytes < 0 || bytes % sizeof(core::PointXYZI))
            throw std::runtime_error("invalid recorded cloud size: " + recorded.path.string());
        auto packet = std::make_shared<core::PointCloudPacket>();
        packet->points.resize(size_t(bytes) / sizeof(core::PointXYZI));
        file.seekg(0);
        if (!packet->points.empty())
            file.read(reinterpret_cast<char*>(packet->points.data()), bytes);
        if (!file) throw std::runtime_error("failed reading recorded cloud: " + recorded.path.string());
        for (const auto& point : packet->points)
            if (!std::isfinite(point.x + point.y + point.z + point.intensity))
                throw std::runtime_error("non-finite point in recorded cloud: " + recorded.path.string());

        packet->frame_id = emitted_;
        packet->timestamp_ns = start_timestamp_ns_ + emitted_ * frame_period_ns_;
        packet->source_frame_id = recorded.frame_id;
        packet->source_clock_remapped = true;
        const uint64_t next_emitted = emitted_ + 1;
        const bool next_allowed = !max_frames_ || next_emitted < max_frames_;
        if (next_allowed && (loop_ || start_index_ + next_emitted < frames_.size())) {
            const size_t next_index = (start_index_ + next_emitted) % frames_.size();
            packet->next_source_frame_id = frames_[next_index].frame_id;
            packet->has_next_source_frame = true;
        }
        packet->dispatch_time = std::chrono::steady_clock::now();
        ++emitted_;
        return packet;
    }

private:
    std::string input_path_;
    bool loop_;
    uint64_t max_frames_;
    size_t start_index_;
    uint64_t frame_period_ns_;
    uint64_t start_timestamp_ns_;
    std::vector<RecordedFrame> frames_;
    uint64_t emitted_ = 0;
};

view::Register<ClosedLoopSource> registration("closed_loop_source");

} // namespace
} // namespace lidar_core::nodes
