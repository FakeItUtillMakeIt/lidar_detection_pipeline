#include "register_node.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/interfaces/i_source_node.h"
#include "lidar_core/interfaces/i_infer_node.h"
#include "lidar_core/interfaces/i_output_node.h"
#include "lidar_core/interfaces/i_tracker_node.h"
#include "lidar_core/interfaces/i_attribute_node.h"
#include "lidar_core/interfaces/i_costmap_node.h"
#include "lidar_core/interfaces/i_planner_node.h"
#include "lidar_core/interfaces/i_control_node.h"
#include <cmath>

namespace lidar_core::nodes {

void configureNode(ISourceNode& node, const nlohmann::json& params) {
    node.setInputPath(params.value("input_path", ""));
    node.setInputType(params.value("input_type", "bin"));
}

void configureNode(IInferNode& node, const nlohmann::json& params) {
    node.setParams(params);
    std::string mp = params.value("model_path", "");
    LOG_INFO_FMT("[{}] Model path from config: '{}'", node.getName(), mp);
    node.setModelParams(
        mp,
        params.value("score_thresh", 0.1f),
        params.value("nms_thresh", 0.01f)
    );
    if (!node.loadModel(node.getModelPath())) {
        throw std::runtime_error("Failed to load model for " + node.getName());
    }
}

void configureNode(IOutputNode& node, const nlohmann::json& params) {
    node.setOutputDir(params.value("output_dir", "./out"));
    node.setOutputType(params.value("output_type", "file"));
}

void configureNode(ITrackerNode& node, const nlohmann::json& params) {
    // 设置跟踪器类型
    std::string tracker_type = params.value("tracker_type", "ocsort");
    if (tracker_type == "ocsort") {
        node.setTrackerType(nodes::TrackerType::OCSORT);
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
    node.setOCSortConfig(ocsort_config);
}

void configureNode(IAttributeNode& node, const nlohmann::json& params) {
    node.setTimeInterval(params.value("dt", 0.1f));
}

void configureNode(ICostmapNode& node, const nlohmann::json& params) {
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
            LOG_WARN_FMT("[{}] class_costs must have {} entries, got {}",
                         node.getName(), cfg.class_costs.size(),
                         params["class_costs"].size());
        }
    }
    node.setCostmapConfig(cfg);
    node.setOutputDir(params.value("output_dir", std::string("")));
    LOG_INFO_FMT("[{}] Costmap config: resolution={}, inflation={}, influence={}, output_dir='{}'",
                 node.getName(), cfg.resolution, cfg.inflation_radius, cfg.influence_dist,
                 node.getOutputDir());
}

void configureNode(IPlannerNode& node, const nlohmann::json& params) {
    core::PlanningConfig planning_config;
    // 坐标系模式
    planning_config.use_relative_frame = params.value("use_relative_frame", true);
    // 速度与加速度约束
    planning_config.max_speed = params.value("max_speed", 10.0f);
    planning_config.max_accel = params.value("max_accel", 3.0f);
    planning_config.max_decel = params.value("max_decel", 5.0f);
    planning_config.max_lateral_accel = params.value("max_lateral_accel", 2.0f);
    // 规划参数
    planning_config.planning_horizon = params.value("planning_horizon", 5.0f);
    planning_config.planning_resolution = params.value("planning_resolution", 0.1f);
    planning_config.max_planning_points = params.value("max_planning_points", 100);
    // 障碍物参数
    planning_config.obstacle_inflation = params.value("obstacle_inflation", 0.5f);
    planning_config.safety_margin = params.value("safety_margin", 1.0f);
    // 势场参数
    planning_config.attractive_gain = params.value("attractive_gain", 1.0f);
    planning_config.repulsive_gain = params.value("repulsive_gain", 10.0f);
    planning_config.obstacle_influence_dist = params.value("obstacle_influence_dist", 5.0f);
    // 边界限制
    planning_config.enable_boundary = params.value("enable_boundary", false);
    planning_config.boundary_left = params.value("boundary_left", 3.75f);
    planning_config.boundary_right = params.value("boundary_right", -3.75f);
    planning_config.boundary_start_x = params.value("boundary_start_x", 0.0f);
    planning_config.boundary_end_x = params.value("boundary_end_x", 200.0f);
    planning_config.boundary_inflation = params.value("boundary_inflation", 0.3f);
    planning_config.boundary_repulsive_gain = params.value("boundary_repulsive_gain", 50.0f);
    planning_config.boundary_influence_dist = params.value("boundary_influence_dist", 2.0f);
    // 目标点
    planning_config.goal_x = params.value("goal_x", 100.0f);
    planning_config.goal_y = params.value("goal_y", 0.0f);
    // 控制参数
    planning_config.enable_control = params.value("enable_control", true);
    planning_config.control_frequency = params.value("control_frequency", 10.0f);
    // Costmap 融合参数
    planning_config.costmap_cost_weight = params.value("costmap_cost_weight", 2.0f);
    planning_config.costmap_only = params.value("costmap_only", false);

    node.setPlannerConfig(planning_config);
    LOG_INFO_FMT("[{}] Planner config: relative_frame={}, goal=({},{})",
                 node.getName(), planning_config.use_relative_frame,
                 planning_config.goal_x, planning_config.goal_y);
}

void configureNode(IControlNode& node, const nlohmann::json& params) {
    // 设置控制器类型
    std::string ctrl_type = params.value("controller_type", "pid");
    if (ctrl_type == "pid") {
        node.setControllerType(nodes::ControllerType::PID);
    } else if (ctrl_type == "mpc") {
        node.setControllerType(nodes::ControllerType::MPC);
    } else if (ctrl_type == "lqr") {
        node.setControllerType(nodes::ControllerType::LQR);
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
    pid_params.preview_seconds = params.value("preview_seconds", 0.0f);
    pid_params.dt = params.value("dt", 0.1f);
    pid_params.require_pose = params.value("require_pose", false);
    pid_params.max_speed_mps = params.value("max_speed_mps", 30.0f);
    pid_params.max_plan_latency_ms = params.value("max_plan_latency_ms", 0.0f);
    pid_params.watchdog_timeout_ms = params.value("watchdog_timeout_ms", 0.0f);
    pid_params.watchdog_interval_ms = params.value("watchdog_interval_ms", 100.0f);
    if (!(std::isfinite(pid_params.kp_speed) && std::isfinite(pid_params.ki_speed) &&
          std::isfinite(pid_params.kd_speed) && std::isfinite(pid_params.kp_heading) &&
          std::isfinite(pid_params.ki_heading) && std::isfinite(pid_params.kd_heading) &&
          std::isfinite(pid_params.kp_lateral) && std::isfinite(pid_params.ki_lateral) &&
          std::isfinite(pid_params.kd_lateral) && pid_params.dt > 0.0f &&
          pid_params.dt <= 1.0f && pid_params.max_integral >= 0.0f &&
          pid_params.preview_seconds >= 0.0f && pid_params.preview_seconds <= 5.0f &&
          pid_params.max_speed_mps > 0.0f && pid_params.max_speed_mps <= 60.0f &&
          pid_params.max_plan_latency_ms >= 0.0f && pid_params.max_plan_latency_ms <= 5000.0f &&
          pid_params.watchdog_timeout_ms >= 0.0f && pid_params.watchdog_timeout_ms <= 5000.0f &&
          pid_params.watchdog_interval_ms >= 10.0f && pid_params.watchdog_interval_ms <= 1000.0f))
        throw std::invalid_argument("invalid controller gains or online safety limits");

    node.setPIDParams(pid_params);
    LOG_INFO_FMT("[{}] Controller config: type={}, kp_speed={}, kp_heading={}, "
                 "require_pose={}, latency_limit_ms={}, watchdog_ms={}",
                 node.getName(), ctrl_type, pid_params.kp_speed, pid_params.kp_heading,
                 pid_params.require_pose, pid_params.max_plan_latency_ms,
                 pid_params.watchdog_timeout_ms);
}

} // namespace lidar_core::nodes
