#include "manifest.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/interfaces/i_source_node.h"
#include "nodes/registry/configured_node.h"

namespace lidar_core::nodes::flashocc {
namespace {
class CameraSource final : public IPacketSource {
public:
    explicit CameraSource(const nlohmann::json& params)
        : IPacketSource("FlashOccCameraSource"),
          frames_(loadManifest(params.at("camera_manifest").get<std::string>())) {
        uint64_t previous = 0;
        for (const auto& [id, frame] : frames_) {
            if (frame.timestamp_ns <= previous)
                throw std::runtime_error("missing or unordered camera timestamp at frame " +
                                         std::to_string(id));
            previous = frame.timestamp_ns;
        }
    }

    bool start() override {
        next_ = frames_.begin();
        running_ = true;
        LOG_INFO_FMT("[CameraSource] frames={} views={}", frames_.size(), kViews);
        return true;
    }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket>) override {}
    bool atEnd() const override { return !running_ || next_ == frames_.end(); }
    std::shared_ptr<core::BasePacket> readPacket() override {
        if (atEnd()) return {};
        auto out = std::make_shared<CameraFramePacket>();
        out->frame_id = next_->first;
        out->frame = next_->second;
        out->timestamp_ns = out->frame.timestamp_ns;
        ++next_;
        return out;
    }

private:
    Manifest frames_;
    Manifest::const_iterator next_;
};

view::Register<CameraSource> registration("flashocc_camera_source");
} // namespace
} // namespace lidar_core::nodes::flashocc
