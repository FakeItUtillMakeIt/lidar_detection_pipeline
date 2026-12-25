// src/nodes/localization/pose_estimator_node.cpp
#include "pose_estimator_node.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "3rd_party/log_mgr/log_mgr.h"
#include "nodes/registry/register_node.h"

namespace lidar_core {
namespace nodes {

namespace {

std::string trim(const std::string& s) {
    size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::string replaced = line;
    std::replace(replaced.begin(), replaced.end(), ',', ' ');
    std::istringstream iss(replaced);
    std::vector<std::string> tokens;
    std::string tok;
    while (iss >> tok) tokens.push_back(tok);
    return tokens;
}

bool parseFloat(const std::string& token, float& out) {
    try {
        size_t pos = 0;
        const double value = std::stod(token, &pos);
        if (pos != token.size() || !std::isfinite(value)) return false;
        out = static_cast<float>(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parseUint64(const std::string& token, uint64_t& out) {
    try {
        size_t pos = 0;
        const unsigned long long value = std::stoull(token, &pos);
        if (pos != token.size()) return false;
        out = static_cast<uint64_t>(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool fillTransformFrom12(const std::vector<float>& values, core::Transform4f& out) {
    if (values.size() != 12) return false;
    out = core::identityTransform();
    for (size_t i = 0; i < 12; ++i) {
        out[i] = values[i];
    }
    return core::isFiniteTransform(out);
}

bool transformFromQuaternion(float tx, float ty, float tz, float qx, float qy,
                             float qz, float qw, core::Transform4f& out) {
    const double norm = std::sqrt(static_cast<double>(qx) * qx + static_cast<double>(qy) * qy +
                                  static_cast<double>(qz) * qz + static_cast<double>(qw) * qw);
    if (!std::isfinite(norm) || norm < 1e-8) return false;
    const float x = static_cast<float>(qx / norm);
    const float y = static_cast<float>(qy / norm);
    const float z = static_cast<float>(qz / norm);
    const float w = static_cast<float>(qw / norm);
    out = core::identityTransform();
    out[0] = 1.0f - 2.0f * (y * y + z * z);
    out[1] = 2.0f * (x * y - z * w);
    out[2] = 2.0f * (x * z + y * w);
    out[3] = tx;
    out[4] = 2.0f * (x * y + z * w);
    out[5] = 1.0f - 2.0f * (x * x + z * z);
    out[6] = 2.0f * (y * z - x * w);
    out[7] = ty;
    out[8] = 2.0f * (x * z - y * w);
    out[9] = 2.0f * (y * z + x * w);
    out[10] = 1.0f - 2.0f * (x * x + y * y);
    out[11] = tz;
    return core::isFiniteTransform(out);
}

bool parseKittiPoseFile(const std::string& path,
                        std::map<uint64_t, core::Transform4f>& poses) {
    std::ifstream file(path);
    if (!file.is_open()) {
        LOG_WARN_FMT("[PoseEstimatorNode] Cannot open pose file: {}", path);
        return false;
    }
    std::string line;
    uint64_t row_index = 0;
    int parsed = 0;
    while (std::getline(file, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        std::istringstream iss(t);
        std::vector<float> values;
        std::string tok;
        bool ok = true;
        while (iss >> tok) {
            float v = 0.0f;
            if (!parseFloat(tok, v)) {
                ok = false;
                break;
            }
            values.push_back(v);
        }
        if (!ok || values.size() != 12) {
            LOG_WARN_FMT("[PoseEstimatorNode] Skipping malformed KITTI pose row {}", row_index);
        } else {
            core::Transform4f transform;
            if (fillTransformFrom12(values, transform)) {
                poses[row_index] = transform;
                parsed++;
            } else {
                LOG_WARN_FMT("[PoseEstimatorNode] Non-finite KITTI pose row {}", row_index);
            }
        }
        row_index++;
    }
    LOG_INFO_FMT("[PoseEstimatorNode] Loaded {} external pose(s) from {} (kitti)", parsed, path);
    return parsed > 0;
}

bool parseCsvPoseFile(const std::string& path,
                      std::map<uint64_t, core::Transform4f>& poses) {
    std::ifstream file(path);
    if (!file.is_open()) {
        LOG_WARN_FMT("[PoseEstimatorNode] Cannot open pose file: {}", path);
        return false;
    }
    std::string line;
    int parsed = 0;
    int row = 0;
    while (std::getline(file, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        row++;
        const auto tokens = splitCsvLine(t);
        if (tokens.size() != 8 && tokens.size() != 13) {
            LOG_WARN_FMT("[PoseEstimatorNode] Skipping malformed CSV pose row {} ({} columns)",
                         row, tokens.size());
            continue;
        }
        uint64_t frame_id = 0;
        if (!parseUint64(tokens[0], frame_id)) {
            LOG_WARN_FMT("[PoseEstimatorNode] Invalid frame_id on CSV pose row {}", row);
            continue;
        }
        core::Transform4f transform;
        bool ok = false;
        if (tokens.size() == 13) {
            std::vector<float> values;
            bool all_ok = true;
            for (size_t i = 1; i < tokens.size(); ++i) {
                float v = 0.0f;
                if (!parseFloat(tokens[i], v)) {
                    all_ok = false;
                    break;
                }
                values.push_back(v);
            }
            ok = all_ok && fillTransformFrom12(values, transform);
        } else {
            float vals[7];
            bool all_ok = true;
            for (size_t i = 0; i < 7; ++i) {
                if (!parseFloat(tokens[i + 1], vals[i])) {
                    all_ok = false;
                    break;
                }
            }
            ok = all_ok && transformFromQuaternion(vals[0], vals[1], vals[2], vals[3],
                                                   vals[4], vals[5], vals[6], transform);
        }
        if (!ok) {
            LOG_WARN_FMT("[PoseEstimatorNode] Invalid CSV pose on row {}", row);
            continue;
        }
        poses[frame_id] = transform;
        parsed++;
    }
    LOG_INFO_FMT("[PoseEstimatorNode] Loaded {} external pose(s) from {} (csv)", parsed, path);
    return parsed > 0;
}

}  // namespace

PoseEstimatorNode::PoseEstimatorNode() : core::Node("PoseEstimatorNode") {}

PoseEstimatorNode::PoseEstimatorNode(const PoseEstimatorConfig& config)
    : core::Node("PoseEstimatorNode"), config_(config) {}

PoseEstimatorNode::~PoseEstimatorNode() {
    stop();
}

void PoseEstimatorNode::setPoseEstimatorConfig(const PoseEstimatorConfig& config) {
    config_ = config;
    if (!std::isfinite(config_.reset_translation) || config_.reset_translation <= 0.0f) {
        config_.reset_translation = 1.0f;
    }
    if (!std::isfinite(config_.reset_rotation_deg) ||
        config_.reset_rotation_deg <= 0.0f) {
        config_.reset_rotation_deg = 10.0f;
    }
}

bool PoseEstimatorNode::loadExternalPoseFile() {
    external_poses_.clear();
    if (config_.pose_file.empty() || config_.mode == PoseEstimatorMode::LidarOdometry) {
        return false;
    }
    std::string format = lowerCopy(config_.pose_format);
    if (format == "auto") {
        const std::string lower_path = lowerCopy(config_.pose_file);
        if (lower_path.size() >= 4 &&
            lower_path.substr(lower_path.size() - 4) == ".csv") {
            format = "csv";
        } else {
            format = "kitti";
        }
    }
    if (format == "csv") {
        return parseCsvPoseFile(config_.pose_file, external_poses_);
    }
    if (format == "kitti") {
        return parseKittiPoseFile(config_.pose_file, external_poses_);
    }
    LOG_WARN_FMT("[PoseEstimatorNode] Unknown pose_format '{}', falling back to kitti",
                 config_.pose_format);
    return parseKittiPoseFile(config_.pose_file, external_poses_);
}

bool PoseEstimatorNode::start() {
    if (running_) return true;
    external_poses_.clear();
    external_disabled_ = false;
    has_first_frame_ = false;
    first_frame_id_ = 0;
    has_world_prev_ = false;
    world_prev_ = core::identityTransform();
    need_handoff_check_ = false;
    has_skipped_external_ = false;
    lo_predicted_prev_ = core::identityTransform();

    if (config_.mode == PoseEstimatorMode::LidarSubmap) {
        if (!config_.pose_file.empty())
            throw std::invalid_argument("lidar_submap cannot use a pose file");
        if (!config_.history_database.empty())
            history_ = std::make_unique<HistoryMatcher>(config_.history_database, config_.history_clouds);
        submap_ = std::make_unique<SubmapOdometry>(config_.odom);
    } else {
        if (config_.mode != PoseEstimatorMode::LidarOdometry && !config_.pose_file.empty())
            loadExternalPoseFile();
        odom_ = std::make_unique<LidarOdometry>(config_.odom);
    }
    running_ = true;
    LOG_INFO_FMT("[PoseEstimatorNode] Started (mode={}, pose_file='{}', external_poses={})",
                 static_cast<int>(config_.mode), config_.pose_file,
                 external_poses_.size());
    return true;
}

void PoseEstimatorNode::stop() {
    if (!running_) return;
    running_ = false;
    odom_.reset();
    submap_.reset();
    history_.reset();
    external_poses_.clear();
    LOG_INFO_FMT("[PoseEstimatorNode] Stopped");
}

void PoseEstimatorNode::pushData(std::shared_ptr<core::BasePacket> packet) {
    // An occupancy frame supplies timing, never an ICP observation.
    if (config_.mode == PoseEstimatorMode::External &&
        std::dynamic_pointer_cast<core::OccupancyPacket>(packet)) {
        const auto it = external_poses_.find(packet->frame_id);
        if (it == external_poses_.end())
            throw std::runtime_error("Missing external pose for frame " + std::to_string(packet->frame_id));
        auto pose = std::make_shared<core::EgoPosePacket>();
        pose->frame_id = packet->frame_id;
        pose->timestamp_ns = packet->timestamp_ns;
        pose->dispatch_time = packet->dispatch_time;
        pose->source = core::PoseSource::External;
        pose->valid = true;
        pose->transform = it->second;
        broadcast(pose);
        return;
    }
    auto cloud = std::dynamic_pointer_cast<core::PointCloudPacket>(packet);
    if (!cloud) {
        LOG_ERROR_FMT("[PoseEstimatorNode] Invalid packet type");
        return;
    }
    if (submap_) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = submap_->estimate(cloud->points);
        auto pose = std::make_shared<core::EgoPosePacket>();
        pose->frame_id = cloud->frame_id;
        pose->timestamp_ns = cloud->timestamp_ns;
        pose->dispatch_time = cloud->dispatch_time;
        pose->source = core::PoseSource::LidarOdometry;
        if (!result.success || result.degraded) {
            pose->valid = true;
            pose->degraded = true;
            pose->transform = world_prev_;
            if (history_)
                history_->match(cloud->points, *pose);
            LOG_WARN_FMT("[Submap] frame={} degraded=1 matches={} odom_ms={:.2f}",
                         cloud->frame_id, result.correspondences,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start).count());
            broadcast(pose);
            return;
        }
        world_prev_ = core::composeTransform(world_prev_, result.transform);
        pose->valid = true;
        pose->transform = world_prev_;
        if (history_) {
            history_->match(cloud->points, *pose);
            const auto& t = pose->map_from_lidar;
            LOG_INFO_FMT("[History] frame={} matched={} road={} xyz=({:.3f},{:.3f},{:.3f})",
                         pose->frame_id, int(pose->relocalized), pose->road_reference.size(),
                         t[3], t[7], t[11]);
        }
        LOG_INFO_FMT("[Submap] frame={} matches={} rmse_m={:.4f} odom_ms={:.2f}",
                     cloud->frame_id, result.correspondences, result.fitness,
                     std::chrono::duration<double,std::milli>(
                         std::chrono::steady_clock::now()-start).count());
        broadcast(pose);
        return;
    }
    if (!odom_) {
        LOG_ERROR_FMT("[PoseEstimatorNode] Node not started");
        return;
    }

    // Always run LiDAR odometry to keep the scan/velocity state current even
    // when an external pose is used for this frame.
    const LidarOdometryResult odom_result = odom_->estimate(cloud->points);

    auto findExternal = [&](uint64_t frame_id, core::Transform4f& out) -> bool {
        if (config_.mode == PoseEstimatorMode::LidarOdometry || external_disabled_) {
            return false;
        }
        auto it = external_poses_.find(frame_id);
        if (it == external_poses_.end()) return false;
        out = it->second;
        return true;
    };

    core::Transform4f external_transform;
    bool has_external = findExternal(cloud->frame_id, external_transform);

    if (!has_first_frame_) {
        has_first_frame_ = true;
        first_frame_id_ = cloud->frame_id;
        if (config_.mode == PoseEstimatorMode::Auto && !has_external) {
            external_disabled_ = true;
            LOG_WARN_FMT(
                "[PoseEstimatorNode] No external pose for first frame {}; "
                "ignoring external pose file and using LiDAR odometry",
                first_frame_id_);
            has_external = false;
        }
    }

    core::EgoPosePacket out;
    out.frame_id = cloud->frame_id;
    out.timestamp_ns = cloud->timestamp_ns;

    if (config_.mode == PoseEstimatorMode::External) {
        if (has_external) {
            out.valid = true;
            out.source = core::PoseSource::External;
            out.transform = external_transform;
            out.degraded = false;
            out.reset_map = false;
            if (has_skipped_external_ && has_world_prev_) {
                const core::Transform4f predicted =
                    core::composeTransform(lo_predicted_prev_, odom_result.transform);
                const double dt =
                    core::transformTranslationDiff(external_transform, predicted);
                const double dr =
                    core::transformRotationDiffDeg(external_transform, predicted);
                if (dt > static_cast<double>(config_.reset_translation) ||
                    dr > static_cast<double>(config_.reset_rotation_deg)) {
                    out.reset_map = true;
                    LOG_WARN_FMT(
                        "[PoseEstimatorNode] External pose returned after missing frames "
                        "with discontinuity (dt={:.3f}m, dr={:.2f}deg); requesting map reset",
                        dt, dr);
                }
            }
            has_skipped_external_ = false;
            world_prev_ = external_transform;
            has_world_prev_ = true;
        } else {
            if (has_world_prev_) {
                if (!has_skipped_external_) {
                    lo_predicted_prev_ =
                        core::composeTransform(world_prev_, odom_result.transform);
                } else {
                    lo_predicted_prev_ =
                        core::composeTransform(lo_predicted_prev_, odom_result.transform);
                }
                has_skipped_external_ = true;
            }
            out.valid = false;
            out.source = core::PoseSource::External;
            out.transform = has_world_prev_ ? world_prev_ : core::identityTransform();
            out.degraded = false;
            out.reset_map = false;
        }
    } else if (has_external) {
        out.valid = true;
        out.source = core::PoseSource::External;
        out.transform = external_transform;
        out.degraded = false;
        out.reset_map = false;
        if (config_.mode == PoseEstimatorMode::Auto && need_handoff_check_ &&
            has_world_prev_) {
            const core::Transform4f predicted =
                core::composeTransform(world_prev_, odom_result.transform);
            const double dt =
                core::transformTranslationDiff(external_transform, predicted);
            const double dr =
                core::transformRotationDiffDeg(external_transform, predicted);
            if (dt > static_cast<double>(config_.reset_translation) ||
                dr > static_cast<double>(config_.reset_rotation_deg)) {
                out.reset_map = true;
                LOG_WARN_FMT(
                    "[PoseEstimatorNode] External pose returned after fallback with "
                    "discontinuity (dt={:.3f}m, dr={:.2f}deg); requesting map reset",
                    dt, dr);
            }
        }
        need_handoff_check_ = false;
        world_prev_ = external_transform;
        has_world_prev_ = true;
    } else {
        out.valid = true;
        out.source = core::PoseSource::LidarOdometry;
        out.degraded = odom_result.degraded;
        out.reset_map = false;
        if (has_world_prev_) {
            out.transform = core::composeTransform(world_prev_, odom_result.transform);
        } else {
            out.transform = core::identityTransform();
        }
        world_prev_ = out.transform;
        has_world_prev_ = true;
        if (config_.mode == PoseEstimatorMode::Auto) {
            need_handoff_check_ = true;
        }
    }

    broadcast(std::make_shared<core::EgoPosePacket>(out));
}


void configureNode(PoseEstimatorNode& node, const nlohmann::json& params) {
    nodes::PoseEstimatorConfig pose_cfg;
    const std::string pose_source = params.value("pose_source", std::string("auto"));
    if (pose_source == "external") {
        pose_cfg.mode = nodes::PoseEstimatorMode::External;
    } else if (pose_source == "lidar_submap") {
        pose_cfg.mode = nodes::PoseEstimatorMode::LidarSubmap;
    } else if (pose_source == "lidar_odometry") {
        pose_cfg.mode = nodes::PoseEstimatorMode::LidarOdometry;
    } else {
        if (pose_source != "auto") {
            LOG_WARN_FMT("[{}] Unknown pose_source '{}', using 'auto'",
                         node.getName(), pose_source);
        }
        pose_cfg.mode = nodes::PoseEstimatorMode::Auto;
    }
    pose_cfg.pose_file = params.value("pose_file", std::string(""));
    pose_cfg.history_database = params.value("history_database", std::string{});
    pose_cfg.history_clouds = params.value("history_clouds", std::string{});
    if (pose_cfg.history_database.empty() != pose_cfg.history_clouds.empty() ||
        (!pose_cfg.history_database.empty() && pose_cfg.mode != PoseEstimatorMode::LidarSubmap))
        throw std::invalid_argument("Historical localization requires lidar_submap and paired inputs");
    pose_cfg.pose_format = params.value("pose_format", std::string("auto"));
    pose_cfg.odom.voxel_size = params.value("odom_voxel_size", pose_cfg.odom.voxel_size);
    pose_cfg.odom.max_correspondence = params.value("odom_max_correspondence", pose_cfg.odom.max_correspondence);
    pose_cfg.odom.max_iterations = params.value("odom_max_iterations", pose_cfg.odom.max_iterations);
    pose_cfg.odom.min_points = params.value("odom_min_points", pose_cfg.odom.min_points);
    pose_cfg.odom.max_translation = params.value("odom_max_translation", pose_cfg.odom.max_translation);
    pose_cfg.odom.max_rotation_deg = params.value("odom_max_rotation_deg", pose_cfg.odom.max_rotation_deg);
    pose_cfg.odom.max_range = params.value("odom_max_range", pose_cfg.odom.max_range);
    pose_cfg.odom.max_points = params.value("odom_max_points", pose_cfg.odom.max_points);
    pose_cfg.odom.convergence_threshold = params.value("odom_convergence_threshold", pose_cfg.odom.convergence_threshold);
    pose_cfg.reset_translation = params.value("pose_reset_translation", pose_cfg.reset_translation);
    pose_cfg.reset_rotation_deg = params.value("pose_reset_rotation_deg", pose_cfg.reset_rotation_deg);
    node.setPoseEstimatorConfig(pose_cfg);
    LOG_INFO_FMT("[{}] Pose estimator config: source={}, pose_file='{}', format='{}', odom_voxel={}, odom_max_corr={}",
                 node.getName(), pose_source, pose_cfg.pose_file, pose_cfg.pose_format,
                 pose_cfg.odom.voxel_size, pose_cfg.odom.max_correspondence);
}

REGISTER_NODE("pose_estimator", PoseEstimatorNode)

}  // namespace nodes
}  // namespace lidar_core
