// src/nodes/localization/pose_estimator_node.h
#pragma once

#include <map>
#include <memory>
#include <string>

#include "lidar_core/core/node.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "history_matcher.h"

namespace lidar_core {
namespace nodes {

enum class PoseEstimatorMode {
    Auto = 0,
    External = 1,
    LidarOdometry = 2,
    LidarSubmap = 3,
};

struct PoseEstimatorConfig {
    PoseEstimatorMode mode = PoseEstimatorMode::Auto;
    std::string pose_file;
    std::string pose_format = "auto";  // auto | kitti | csv
    LidarOdometryConfig odom;
    std::string history_database;
    std::string history_clouds;
    float reset_translation = 1.0f;
    float reset_rotation_deg = 10.0f;
};

class PoseEstimatorNode : public core::Node {
public:
    PoseEstimatorNode();
    explicit PoseEstimatorNode(const PoseEstimatorConfig& config);
    ~PoseEstimatorNode() override;

    void setPoseEstimatorConfig(const PoseEstimatorConfig& config);
    const PoseEstimatorConfig& getPoseEstimatorConfig() const { return config_; }

    bool start() override;
    void stop() override;
    void pushData(std::shared_ptr<core::BasePacket> packet) override;

private:
    bool loadExternalPoseFile();

    PoseEstimatorConfig config_;
    std::map<uint64_t, core::Transform4f> external_poses_;
    std::unique_ptr<LidarOdometry> odom_;
    std::unique_ptr<SubmapOdometry> submap_;
    std::unique_ptr<HistoryMatcher> history_;
    bool has_first_frame_ = false;
    uint64_t first_frame_id_ = 0;
    bool external_disabled_ = false;
    bool has_world_prev_ = false;
    core::Transform4f world_prev_ = core::identityTransform();
    bool need_handoff_check_ = false;
    bool has_skipped_external_ = false;
    core::Transform4f lo_predicted_prev_ = core::identityTransform();
};

}  // namespace nodes
}  // namespace lidar_core
