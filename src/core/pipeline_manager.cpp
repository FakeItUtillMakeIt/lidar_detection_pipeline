// src/core/pipeline_manager.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/core/pipeline.h"
#include <nlohmann/json.hpp>
#include <array>
#include <iostream>

// 节点工厂头文件
#include "nodes/registry/node_factory.h"

// 节点头文件
#include "lidar_core/nodes/i_source_node.h"
#include "lidar_core/nodes/i_infer_node.h"
#include "lidar_core/nodes/i_output_node.h"
#include "lidar_core/nodes/i_tracker_node.h"
#include "lidar_core/nodes/i_attribute_node.h"
#include "lidar_core/nodes/i_costmap_node.h"
#include "lidar_core/nodes/i_planner_node.h"
#include "lidar_core/nodes/i_control_node.h"
#include "nodes/mapping/pose_estimator_node.h"
#include "nodes/mapping/temporal_occupancy_map_node.h"
#include "nodes/output/temporal_map_visualizer_node.h"

namespace lidar_core {
namespace core {

Pipeline::~Pipeline() {
    stop();
}

bool Pipeline::buildFromJson(const nlohmann::json& config) {
    try {
        // 1. 解析节点配置并创建实例
        if (!config.contains("nodes") || !config["nodes"].is_array()) {
            LOG_ERROR_FMT("[Pipeline {}] Invalid config: missing 'nodes' array", id_);
            return false;
        }

        for (const auto& node_cfg : config["nodes"]) {
            std::string id = node_cfg.value("id", "");
            std::string type = node_cfg.value("type", "");
            nlohmann::json params = node_cfg.value("params", nlohmann::json::object());

            LOG_INFO_FMT("[Pipeline {}] Node: id:{}, type:{}", id_, id, type);

            if (id.empty() || type.empty()) {
                LOG_ERROR_FMT("[Pipeline {}] Node missing 'id' or 'type'", id_);
                return false;
            }

            auto node = NodeFactory::instance().create(type, params);
            if (!node) {
                LOG_ERROR_FMT("[Pipeline {}] Failed to create node type: {}", id_, type);
                return false;
            }

            // 根据节点类型设置参数
            if (type.find("source") != std::string::npos) {
                auto source_node = std::dynamic_pointer_cast<nodes::ISourceNode>(node);
                if (source_node) {
                    source_node->setInputPath(params.value("input_path", ""));
                    source_node->setInputType(params.value("input_type", "bin"));
                }
            }

            if (type.find("infer") != std::string::npos) {
                auto infer_node = std::dynamic_pointer_cast<nodes::IInferNode>(node);
                if (infer_node) {
                    infer_node->setParams(params);
                    std::string mp = params.value("model_path", "");
                    LOG_INFO_FMT("[Pipeline {}] Model path from config: '{}'", id_, mp);
                    infer_node->setModelParams(
                        mp,
                        params.value("score_thresh", 0.1f),
                        params.value("nms_thresh", 0.01f)
                    );
                    if (!infer_node->loadModel(infer_node->getModelPath())) {
                        LOG_ERROR_FMT("[Pipeline {}] Failed to load model", id_);
                        return false;
                    }
                }
            }

            if (type.find("output") != std::string::npos || type.find("visualizer") != std::string::npos) {
                auto output_node = std::dynamic_pointer_cast<nodes::IOutputNode>(node);
                if (output_node) {
                    output_node->setOutputDir(params.value("output_dir", "./out"));
                    output_node->setOutputType(params.value("output_type", "file"));
                }
                if (type.find("temporal_map_visualizer") != std::string::npos) {
                    auto temporal_vis = std::dynamic_pointer_cast<nodes::TemporalMapVisualizerNode>(node);
                    if (temporal_vis) {
                        temporal_vis->setScale(params.value("scale", 1));
                        temporal_vis->setVideoPath(params.value("video_path", std::string("")));
                        temporal_vis->setVideoFps(params.value("video_fps", 10.0));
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
                        temporal_vis->setRender3DConfig(cfg3d);
                        LOG_INFO_FMT("[Pipeline {}] Temporal map visualizer config: output_dir='{}', output_type='{}', scale={}, video_path='{}', video_fps={:.2f}, enable_3d={}, output_dir_3d='{}', video_path_3d='{}', size_3d={}x{}, fov_3d={:.1f}, max_dist_3d={:.1f}",
                                     id_, temporal_vis->getOutputDir(),
                                     params.value("output_type", std::string("file")),
                                     temporal_vis->getScale(), temporal_vis->getVideoPath(),
                                     temporal_vis->getVideoFps(), cfg3d.enabled,
                                     cfg3d.output_dir, cfg3d.video_path, cfg3d.width,
                                     cfg3d.height, cfg3d.fov_deg, cfg3d.max_distance);
                    }
                }
            }

            if (type.find("pose_estimator") != std::string::npos) {
                auto pose_node = std::dynamic_pointer_cast<nodes::PoseEstimatorNode>(node);
                if (pose_node) {
                    nodes::PoseEstimatorConfig pose_cfg;
                    const std::string pose_source = params.value("pose_source", std::string("auto"));
                    if (pose_source == "external") {
                        pose_cfg.mode = nodes::PoseEstimatorMode::External;
                    } else if (pose_source == "lidar_odometry") {
                        pose_cfg.mode = nodes::PoseEstimatorMode::LidarOdometry;
                    } else {
                        if (pose_source != "auto") {
                            LOG_WARN_FMT("[Pipeline {}] Unknown pose_source '{}', using 'auto'",
                                         id_, pose_source);
                        }
                        pose_cfg.mode = nodes::PoseEstimatorMode::Auto;
                    }
                    pose_cfg.pose_file = params.value("pose_file", std::string(""));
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
                    pose_node->setPoseEstimatorConfig(pose_cfg);
                    LOG_INFO_FMT("[Pipeline {}] Pose estimator config: source={}, pose_file='{}', format='{}', odom_voxel={}, odom_max_corr={}",
                                 id_, pose_source, pose_cfg.pose_file, pose_cfg.pose_format,
                                 pose_cfg.odom.voxel_size, pose_cfg.odom.max_correspondence);
                }
            }

            if (type.find("temporal_occupancy_map") != std::string::npos) {
                auto map_node = std::dynamic_pointer_cast<nodes::TemporalOccupancyMapNode>(node);
                if (map_node) {
                    core::TemporalMapConfig map_cfg;
                    map_cfg.resolution = params.value("resolution", map_cfg.resolution);
                    map_cfg.map_width = params.value("map_width", map_cfg.map_width);
                    map_cfg.map_height = params.value("map_height", map_cfg.map_height);
                    map_cfg.map_depth = params.value("map_depth", map_cfg.map_depth);
                    map_cfg.recenter_threshold_cells = params.value("recenter_threshold_cells", map_cfg.recenter_threshold_cells);
                    map_cfg.z_recenter_threshold_cells = params.value("z_recenter_threshold_cells", map_cfg.z_recenter_threshold_cells);
                    map_cfg.hit_alpha = params.value("hit_alpha", map_cfg.hit_alpha);
                    map_cfg.conflict_alpha = params.value("conflict_alpha", map_cfg.conflict_alpha);
                    map_cfg.miss_alpha = params.value("miss_alpha", map_cfg.miss_alpha);
                    map_cfg.occupied_threshold = params.value("occupied_threshold", map_cfg.occupied_threshold);
                    map_cfg.min_confidence = params.value("min_confidence", map_cfg.min_confidence);
                    map_cfg.decay_half_life_s = params.value("decay_half_life_s", map_cfg.decay_half_life_s);
                    map_cfg.decay_sweep_interval_frames = params.value("decay_sweep_interval_frames", map_cfg.decay_sweep_interval_frames);
                    map_cfg.nominal_frame_dt_s = params.value("nominal_frame_dt_s", map_cfg.nominal_frame_dt_s);
                    map_cfg.use_free_space_clearing = params.value("use_free_space_clearing", map_cfg.use_free_space_clearing);
                    map_cfg.enable_color = params.value("enable_color", map_cfg.enable_color);
                    map_cfg.color_surface_only = params.value("color_surface_only", map_cfg.color_surface_only);
                    map_cfg.reject_sky_colors = params.value("reject_sky_colors", map_cfg.reject_sky_colors);
                    map_cfg.max_pending_frames = params.value("max_pending_frames", map_cfg.max_pending_frames);
                    map_cfg.camera_image_dir = params.value("camera_image_dir", map_cfg.camera_image_dir);
                    map_cfg.calib_velo_to_cam = params.value("calib_velo_to_cam", map_cfg.calib_velo_to_cam);
                    map_cfg.calib_cam_to_cam = params.value("calib_cam_to_cam", map_cfg.calib_cam_to_cam);
                    map_cfg.camera_index = params.value("camera_index", map_cfg.camera_index);
                    map_cfg.camera_image_digits = params.value("camera_image_digits", map_cfg.camera_image_digits);
                    map_cfg.camera_min_depth = params.value("camera_min_depth", map_cfg.camera_min_depth);
                    map_cfg.camera_manifest = params.value("camera_manifest", map_cfg.camera_manifest);
                    map_node->setTemporalMapConfig(map_cfg);
                    LOG_INFO_FMT("[Pipeline {}] Temporal map config: {}x{}x{} res={}, recenter_threshold={}, decay_half_life={}s, color={} (surface_only={}, reject_sky={}), camera_image_dir='{}', camera_manifest='{}'",
                                 id_, map_cfg.map_width, map_cfg.map_height, map_cfg.map_depth,
                                 map_cfg.resolution, map_cfg.recenter_threshold_cells,
                                 map_cfg.decay_half_life_s, map_cfg.enable_color,
                                 map_cfg.color_surface_only, map_cfg.reject_sky_colors,
                                 map_cfg.camera_image_dir, map_cfg.camera_manifest);
                }
            }

            if (type.find("tracker") != std::string::npos) {
                auto tracker_node = std::dynamic_pointer_cast<nodes::ITrackerNode>(node);
                if (tracker_node) {
                    // 设置跟踪器类型
                    std::string tracker_type = params.value("tracker_type", "ocsort");
                    if (tracker_type == "ocsort") {
                        tracker_node->setTrackerType(nodes::TrackerType::OCSORT);
                    }

                    // 设置OCSort配置
                    nodes::OCSortConfig ocsort_config;
                    if (params.contains("ocsort_config")) {
                        auto& cfg = params["ocsort_config"];
                        ocsort_config.det_thresh = cfg.value("det_thresh", 0.3f);
                        ocsort_config.max_age = cfg.value("max_age", 30);
                        ocsort_config.min_hits = cfg.value("min_hits", 3);
                        ocsort_config.iou_threshold = cfg.value("iou_threshold", 0.3f);
                        ocsort_config.delta_t = cfg.value("delta_t", 3);
                        ocsort_config.inertia = cfg.value("inertia", 0.2f);
                        ocsort_config.use_byte = cfg.value("use_byte", false);
                    }
                    tracker_node->setOCSortConfig(ocsort_config);
                }
            }

            if (type.find("attribute") != std::string::npos) {
                auto attr_node = std::dynamic_pointer_cast<nodes::IAttributeNode>(node);
                if (attr_node) {
                    attr_node->setTimeInterval(params.value("dt", 0.1f));
                }
            }

            if (type.find("costmap") != std::string::npos) {
                auto cm_node = std::dynamic_pointer_cast<nodes::ICostmapNode>(node);
                if (cm_node) {
                    core::CostmapConfig cfg;
                    cfg.resolution = params.value("resolution", cfg.resolution);
                    cfg.inflation_radius = params.value("inflation_radius", cfg.inflation_radius);
                    cfg.influence_dist = params.value("influence_dist", cfg.influence_dist);
                    cfg.min_obstacle_z = params.value("min_obstacle_z", cfg.min_obstacle_z);
                    cfg.max_obstacle_z = params.value("max_obstacle_z", cfg.max_obstacle_z);
                    cfg.lethal_cost = params.value("lethal_cost", cfg.lethal_cost);
                    cfg.lethal_threshold = params.value("lethal_threshold", cfg.lethal_threshold);
                    if (params.contains("class_costs") && params["class_costs"].is_array()) {
                        if (params["class_costs"].size() == cfg.class_costs.size()) {
                            for (size_t i = 0; i < cfg.class_costs.size(); ++i) {
                                cfg.class_costs[i] = params["class_costs"][i].get<float>();
                            }
                        } else {
                            LOG_WARN_FMT("[Pipeline {}] class_costs must have {} entries, got {}",
                                         id_, cfg.class_costs.size(),
                                         params["class_costs"].size());
                        }
                    }
                    cm_node->setCostmapConfig(cfg);
                    cm_node->setOutputDir(params.value("output_dir", std::string("")));
                    LOG_INFO_FMT("[Pipeline {}] Costmap config: resolution={}, inflation={}, influence={}, output_dir='{}'",
                                 id_, cfg.resolution, cfg.inflation_radius, cfg.influence_dist,
                                 cm_node->getOutputDir());
                }
            }

            if (type.find("planner") != std::string::npos){
                auto plan_node = std::dynamic_pointer_cast<nodes::IPlannerNode>(node);
                if (plan_node){
                    PlanningConfig planing_config;
                    // 坐标系模式
                    planing_config.use_relative_frame = params.value("use_relative_frame", true);
                    // 速度与加速度约束
                    planing_config.max_speed = params.value("max_speed", 10.0f);
                    planing_config.max_accel = params.value("max_accel", 3.0f);
                    planing_config.max_decel = params.value("max_decel", 5.0f);
                    planing_config.max_lateral_accel = params.value("max_lateral_accel", 2.0f);
                    // 规划参数
                    planing_config.planning_horizon = params.value("planning_horizon", 5.0f);
                    planing_config.planning_resolution = params.value("planning_resolution", 0.1f);
                    planing_config.max_planning_points = params.value("max_planning_points", 100);
                    // 障碍物参数
                    planing_config.obstacle_inflation = params.value("obstacle_inflation", 0.5f);
                    planing_config.safety_margin = params.value("safety_margin", 1.0f);
                    // 势场参数
                    planing_config.attractive_gain = params.value("attractive_gain", 1.0f);
                    planing_config.repulsive_gain = params.value("repulsive_gain", 10.0f);
                    planing_config.obstacle_influence_dist = params.value("obstacle_influence_dist", 5.0f);
                    // 边界限制
                    planing_config.enable_boundary = params.value("enable_boundary", false);
                    planing_config.boundary_left = params.value("boundary_left", 3.75f);
                    planing_config.boundary_right = params.value("boundary_right", -3.75f);
                    planing_config.boundary_start_x = params.value("boundary_start_x", 0.0f);
                    planing_config.boundary_end_x = params.value("boundary_end_x", 200.0f);
                    planing_config.boundary_inflation = params.value("boundary_inflation", 0.3f);
                    planing_config.boundary_repulsive_gain = params.value("boundary_repulsive_gain", 50.0f);
                    planing_config.boundary_influence_dist = params.value("boundary_influence_dist", 2.0f);
                    // 目标点
                    planing_config.goal_x = params.value("goal_x", 100.0f);
                    planing_config.goal_y = params.value("goal_y", 0.0f);
                    // 控制参数
                    planing_config.enable_control = params.value("enable_control", true);
                    planing_config.control_frequency = params.value("control_frequency", 10.0f);
                    // Costmap 融合参数
                    planing_config.costmap_cost_weight = params.value("costmap_cost_weight", 2.0f);
                    planing_config.costmap_only = params.value("costmap_only", false);
                    
                    plan_node->setPlannerConfig(planing_config);
                    LOG_INFO_FMT("[Pipeline {}] Planner config: relative_frame={}, goal=({},{})", 
                                 id_, planing_config.use_relative_frame, 
                                 planing_config.goal_x, planing_config.goal_y);
                }
            }

            if (type.find("controller") != std::string::npos || type.find("pid") != std::string::npos){
                auto ctrl_node = std::dynamic_pointer_cast<nodes::IControlNode>(node);
                if (ctrl_node){
                    // 设置控制器类型
                    std::string ctrl_type = params.value("controller_type", "pid");
                    if (ctrl_type == "pid") {
                        ctrl_node->setControllerType(nodes::ControllerType::PID);
                    } else if (ctrl_type == "mpc") {
                        ctrl_node->setControllerType(nodes::ControllerType::MPC);
                    } else if (ctrl_type == "lqr") {
                        ctrl_node->setControllerType(nodes::ControllerType::LQR);
                    }
                    
                    // 设置PID参数
                    nodes::PIDParams pid_params;
                    pid_params.kp_speed = params.value("kp_speed", 1.0f);
                    pid_params.ki_speed = params.value("ki_speed", 0.1f);
                    pid_params.kd_speed = params.value("kd_speed", 0.05f);
                    pid_params.kp_heading = params.value("kp_heading", 1.0f);
                    pid_params.ki_heading = params.value("ki_heading", 0.0f);
                    pid_params.kd_heading = params.value("kd_heading", 0.1f);
                    pid_params.kp_lateral = params.value("kp_lateral", 0.5f);
                    pid_params.ki_lateral = params.value("ki_lateral", 0.0f);
                    pid_params.kd_lateral = params.value("kd_lateral", 0.05f);
                    pid_params.max_integral = params.value("max_integral", 1.0f);
                    pid_params.dt = params.value("dt", 0.1f);
                    
                    ctrl_node->setPIDParams(pid_params);
                    LOG_INFO_FMT("[Pipeline {}] Controller config: type={}, kp_speed={}, kp_heading={}", 
                                 id_, ctrl_type, pid_params.kp_speed, pid_params.kp_heading);
                }
            }

            nodes_[id] = node;
            LOG_INFO_FMT("[Pipeline {}] Created node: {}, type: {}", id_, id, type);
        }

        // 2. 建立边连接
        if (config.contains("edges") && config["edges"].is_array()) {
            for (const auto& edge : config["edges"]) {
                std::string from = edge.value("from", "");
                std::string to = edge.value("to", "");

                auto it_from = nodes_.find(from);
                auto it_to = nodes_.find(to);
                if (it_from == nodes_.end() || it_to == nodes_.end()) {
                    LOG_ERROR_FMT("[Pipeline {}] Invalid edge: {} -> {}", id_, from, to);
                    return false;
                }

                it_from->second->addDownstream(it_to->second);
                LOG_INFO_FMT("[Pipeline {}] Connected: {} -> {}", id_, from, to);
            }
        }

        // 3. 为每个节点设置管道弱引用
        auto weak_self = weak_from_this();
        for (auto& [_, node] : nodes_) {
            node->setPipeline(weak_self);
        }

        return true;
    } catch (const std::exception& e) {
        LOG_ERROR_FMT("[Pipeline {}] Exception during build: {}", id_, e.what());
        return false;
    }
}

bool Pipeline::start() {
    if (running_)
        return true;

    bool all_started = true;
    for (auto& [name, node] : nodes_) {
        LOG_INFO_FMT("[Pipeline {}] Starting node: {}", id_, name);
        if (!node->start()) {
            LOG_ERROR_FMT("[Pipeline {}] Failed to start node: {}", id_, name);
            all_started = false;
            break;
        }
    }

    if (all_started) {
        running_ = true;
        LOG_INFO_FMT("[Pipeline {}] All nodes started successfully", id_);
    } else {
        stop();
    }
    return all_started;
}

void Pipeline::stop() {
    if (!running_)
        return;
    running_ = false;

    for (auto& [name, node] : nodes_) {
        LOG_INFO_FMT("[Pipeline {}] Stopping node: {}", id_, name);
        node->stop();
    }
    LOG_INFO_FMT("[Pipeline {}] Pipeline stopped", id_);
}

std::shared_ptr<Node> Pipeline::getNode(const std::string& name) {
    auto it = nodes_.find(name);
    if (it != nodes_.end()) {
        return it->second;
    }
    return nullptr;
}

bool Pipeline::keepOpen() const {
    for (const auto& item : nodes_) {
        if (item.second->keepOpen()) return true;
    }
    return false;
}

bool Pipeline::isRunning() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& node : nodes_) {
        if (node.second->isRunning()) {
            return true;
        }
    }
    return false;
}

} // namespace core
} // namespace lidar_core
