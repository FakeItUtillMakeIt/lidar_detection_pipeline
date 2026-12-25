#include "frame_pair.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace lidar_core::nodes::dynamic {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

std::string trim(const std::string& s) {
    size_t begin = 0, end = s.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

std::vector<std::string> splitTokens(const std::string& line) {
    std::string normalized = line;
    std::replace(normalized.begin(), normalized.end(), ',', ' ');
    std::istringstream input(normalized);
    std::vector<std::string> tokens;
    std::string token;
    while (input >> token) tokens.push_back(token);
    return tokens;
}

bool parseDouble(const std::string& text, double& value) {
    try {
        size_t at = 0;
        value = std::stod(text, &at);
        return at == text.size() && std::isfinite(value);
    } catch (const std::exception&) {
        return false;
    }
}

bool parseUnsigned(const std::string& text, uint64_t& value) {
    try {
        if (text.empty() || text[0] == '-') return false;
        size_t at = 0;
        value = std::stoull(text, &at);
        return at == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool matrixPose(const std::vector<std::string>& tokens, size_t offset,
                core::Transform4f& out) {
    if (tokens.size() < offset + 12) return false;
    std::vector<float> values(12);
    for (size_t i = 0; i < 12; ++i) {
        double v = 0;
        if (!parseDouble(tokens[offset + i], v)) return false;
        values[i] = float(v);
    }
    out = core::identityTransform();
    for (size_t i = 0; i < 12; ++i) out[i] = values[i];
    return core::isFiniteTransform(out);
}

bool quaternionPose(const std::vector<std::string>& tokens, size_t offset,
                    core::Transform4f& out) {
    if (tokens.size() < offset + 7) return false;
    double v[7];
    for (size_t i = 0; i < 7; ++i)
        if (!parseDouble(tokens[offset + i], v[i])) return false;
    const double norm = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6]);
    if (!(norm > 1e-9) || !std::isfinite(norm)) return false;
    const float x = float(v[3] / norm), y = float(v[4] / norm),
                z = float(v[5] / norm), w = float(v[6] / norm);
    out = core::identityTransform();
    out[0] = 1 - 2 * (y * y + z * z);
    out[1] = 2 * (x * y - z * w);
    out[2] = 2 * (x * z + y * w);
    out[3] = float(v[0]);
    out[4] = 2 * (x * y + z * w);
    out[5] = 1 - 2 * (x * x + z * z);
    out[6] = 2 * (y * z - x * w);
    out[7] = float(v[1]);
    out[8] = 2 * (x * z - y * w);
    out[9] = 2 * (y * z + x * w);
    out[10] = 1 - 2 * (x * x + y * y);
    out[11] = float(v[2]);
    return core::isFiniteTransform(out);
}

std::vector<core::Transform4f> loadReferencePoses(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) throw std::runtime_error("cannot open reference pose file: " + path);
    std::map<uint64_t, core::Transform4f> rows;
    std::string line;
    uint64_t row_index = 0;
    size_t parsed = 0;
    while (std::getline(input, line)) {
        const auto text = trim(line);
        if (text.empty() || text[0] == '#') continue;
        const auto tokens = splitTokens(text);
        core::Transform4f transform{};
        uint64_t frame = row_index;
        bool ok = false;
        if (tokens.size() == 12) {
            ok = matrixPose(tokens, 0, transform);
        } else if (tokens.size() == 13 && parseUnsigned(tokens[0], frame)) {
            ok = matrixPose(tokens, 1, transform);
        } else if (tokens.size() == 8 && parseUnsigned(tokens[0], frame)) {
            ok = quaternionPose(tokens, 1, transform);
        }
        ++row_index;
        if (!ok) continue;
        rows[frame] = transform;
        ++parsed;
    }
    if (!parsed || rows.empty())
        throw std::runtime_error("reference pose file contains no valid poses: " + path);
    std::vector<core::Transform4f> result;
    result.reserve(rows.size());
    for (const auto& [_, pose] : rows) result.push_back(pose);
    return result;
}

class FrameRebase final : public core::Node {
public:
    explicit FrameRebase(const nlohmann::json& p)
        : Node("FrameRebase"),
          reference_(loadReferencePoses(p.at("reference_pose_file").get<std::string>())),
          reference_count_(p.value("reference_frame_count", uint64_t(0))),
          reference_start_(p.value("reference_start_frame", uint64_t(0))) {
        if (reference_count_ == 0) reference_count_ = reference_.size();
        if (!reference_count_ || reference_count_ > reference_.size() || reference_start_ >= reference_count_)
            throw std::invalid_argument("invalid reference frame loop");
    }

    bool start() override {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = true;
        pending_pose_.reset();
        pending_payload_.reset();
        paired_ = 0;
        return true;
    }

    void stop() override {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        pending_pose_.reset();
        pending_payload_.reset();
        LOG_INFO_FMT("[FrameRebase] paired={}", paired_);
    }

    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!packet) throw std::invalid_argument("FrameRebase received null packet");
        std::shared_ptr<core::BasePacket> output;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!running_) throw std::runtime_error("FrameRebase is not running");
            if (auto pose = std::dynamic_pointer_cast<core::EgoPosePacket>(packet)) {
                if (!pose->valid || pose->degraded || pose->reset_map ||
                    !core::isFiniteTransform(pose->transform))
                    throw std::runtime_error("FrameRebase received invalid simulated pose");
                store(pending_pose_, pose, "pose");
            } else if (std::dynamic_pointer_cast<core::OccupancyPacket>(packet) ||
                       std::dynamic_pointer_cast<core::DetectionPacket>(packet)) {
                store(pending_payload_, packet, "payload");
            } else {
                throw std::invalid_argument("FrameRebase expected pose, occupancy or detections");
            }
            if (pending_pose_ && pending_payload_) {
                if (pending_pose_->frame_id != pending_payload_->frame_id ||
                    pending_pose_->timestamp_ns != pending_payload_->timestamp_ns)
                    throw std::runtime_error("FrameRebase pose/payload mismatch");
                output = rebase(*pending_pose_, *pending_payload_);
                pending_pose_.reset();
                pending_payload_.reset();
                ++paired_;
            }
        }
        if (output) broadcast(output);
    }

private:
    template <class T>
    static void store(std::shared_ptr<T>& slot,
                      const std::shared_ptr<T>& packet, const char* name) {
        if (slot) {
            if (slot->frame_id != packet->frame_id)
                throw std::runtime_error(std::string("FrameRebase missing ") + name + " for frame " +
                                         std::to_string(slot->frame_id));
            throw std::runtime_error(std::string("FrameRebase duplicate ") + name);
        }
        slot = packet;
    }

    core::Transform4f referencePose(uint64_t frame_id) const {
        const uint64_t index = (reference_start_ + frame_id % reference_count_) % reference_count_;
        return reference_[size_t(index)];
    }

    std::shared_ptr<core::BasePacket> rebase(const core::EgoPosePacket& sim,
                                             const core::BasePacket& payload) const {
        const auto recorded = referencePose(sim.frame_id);
        const auto recorded_to_sim = core::composeTransform(inverse(sim.transform), recorded);
        if (const auto* occupancy = dynamic_cast<const core::OccupancyPacket*>(&payload))
            return rebaseOccupancy(sim, *occupancy, recorded_to_sim);
        if (const auto* detections = dynamic_cast<const core::DetectionPacket*>(&payload))
            return rebaseDetections(sim, *detections, recorded_to_sim);
        throw std::invalid_argument("FrameRebase unsupported payload");
    }

    std::shared_ptr<core::OccupancyPacket> rebaseOccupancy(
        const core::EgoPosePacket& sim, const core::OccupancyPacket& source,
        const core::Transform4f& recorded_to_sim) const {
        if (!source.gridValid() || source.classes.size() != source.cellCount() ||
            (!source.evidence.empty() && source.evidence.size() != source.cellCount()) ||
            (!source.confidence.empty() && source.confidence.size() != source.cellCount()) ||
            source.cellCount() > 16u * 1024u * 1024u)
            throw std::runtime_error("FrameRebase invalid occupancy grid");
        auto out = std::make_shared<core::OccupancyPacket>();
        out->frame_id = sim.frame_id;
        out->timestamp_ns = sim.timestamp_ns;
        out->dispatch_time = sim.dispatch_time;
        out->producer = source.producer;
        out->width = source.width;
        out->height = source.height;
        out->depth = source.depth;
        out->voxel_size = source.voxel_size;
        out->origin_x = source.origin_x;
        out->origin_y = source.origin_y;
        out->origin_z = source.origin_z;
        out->classes.assign(source.cellCount(), 0);
        if (!source.evidence.empty()) out->evidence.assign(source.cellCount(), 0);
        if (!source.confidence.empty()) out->confidence.assign(source.cellCount(), 0);
        const auto sim_to_recorded = inverse(recorded_to_sim);
        const float step = source.voxel_size;
        for (int x = 0; x < source.width; ++x) {
            const float sx = source.origin_x + (x + .5f) * step;
            for (int y = 0; y < source.height; ++y) {
                const float sy = source.origin_y + (y + .5f) * step;
                for (int z = 0; z < source.depth; ++z) {
                    const float sz = source.origin_z + (z + .5f) * step;
                    float rx, ry, rz;
                    core::transformPoint(sim_to_recorded, sx, sy, sz, rx, ry, rz);
                    const int ix = int(std::floor((rx - source.origin_x) / step));
                    const int iy = int(std::floor((ry - source.origin_y) / step));
                    const int iz = int(std::floor((rz - source.origin_z) / step));
                    if (ix < 0 || ix >= source.width || iy < 0 || iy >= source.height ||
                        iz < 0 || iz >= source.depth)
                        continue;
                    const size_t src = source.cellIndex(ix, iy, iz);
                    const size_t dst = out->cellIndex(x, y, z);
                    out->classes[dst] = source.classes[src];
                    if (!source.evidence.empty()) out->evidence[dst] = source.evidence[src];
                    if (!source.confidence.empty()) out->confidence[dst] = source.confidence[src];
                }
            }
        }
        LOG_DEBUG_FMT("[FrameRebase] frame={} occupancy cells={}", sim.frame_id, source.cellCount());
        return out;
    }

    std::shared_ptr<core::DetectionPacket> rebaseDetections(
        const core::EgoPosePacket& sim, const core::DetectionPacket& source,
        const core::Transform4f& recorded_to_sim) const {
        auto out = std::make_shared<core::DetectionPacket>();
        out->frame_id = sim.frame_id;
        out->timestamp_ns = sim.timestamp_ns;
        out->dispatch_time = sim.dispatch_time;
        out->source = source.source;
        out->detections.reserve(source.detections.size());
        const float delta_yaw = std::atan2(recorded_to_sim[4], recorded_to_sim[0]);
        const float c = std::cos(delta_yaw), s = std::sin(delta_yaw);
        for (const auto& input : source.detections) {
            auto box = input;
            float x, y, z;
            core::transformPoint(recorded_to_sim, input.x, input.y, input.z, x, y, z);
            box.x = x;
            box.y = y;
            box.z = z;
            box.rt = float(std::remainder(input.rt + delta_yaw, kTwoPi));
            box.vx = c * input.vx - s * input.vy;
            box.vy = s * input.vx + c * input.vy;
            if (input.track_active && std::hypot(input.vx, input.vy) > 1e-5f)
                box.heading = float(std::remainder(input.heading + delta_yaw, kTwoPi));
            else
                box.heading = 0;
            out->detections.push_back(box);
        }
        LOG_DEBUG_FMT("[FrameRebase] frame={} detections={} delta_yaw={:.4f}",
                      sim.frame_id, out->detections.size(), delta_yaw);
        return out;
    }

    std::vector<core::Transform4f> reference_;
    uint64_t reference_count_, reference_start_;
    bool running_ = false;
    size_t paired_ = 0;
    std::shared_ptr<core::EgoPosePacket> pending_pose_;
    std::shared_ptr<core::BasePacket> pending_payload_;
    mutable std::mutex mutex_;
};

view::Register<FrameRebase> registration("frame_rebase");

} // namespace
} // namespace lidar_core::nodes::dynamic
