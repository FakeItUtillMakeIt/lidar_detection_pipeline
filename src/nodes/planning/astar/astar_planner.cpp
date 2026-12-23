// src/nodes/planning/astar/astar_planner.cpp
// A*路径规划算法实现
#include "3rd_party/log_mgr/log_mgr.h"
#include "astar_planner.h"
#include "nodes/registry/register_node.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <set>

namespace lidar_core {
namespace nodes {

AStarPlanner::AStarPlanner() : IPlannerNode("AStarPlanner") {
}

AStarPlanner::~AStarPlanner() {
    stop();
}

void AStarPlanner::setPlannerType(PlannerType type) {
    planner_type_ = type;
}

PlannerType AStarPlanner::getPlannerType() const {
    return planner_type_;
}

void AStarPlanner::setPlannerConfig(const core::PlanningConfig& config) {
    config_ = config;
    // 从config更新参数
    astar_params_.obstacle_inflation = config.obstacle_inflation;
    astar_params_.cost_weight = config.costmap_cost_weight;
}

const core::PlanningConfig& AStarPlanner::getPlannerConfig() const {
    return config_;
}

const core::Trajectory& AStarPlanner::getLatestTrajectory() const {
    return latest_trajectory_;
}

bool AStarPlanner::isPlanningFeasible() const {
    return latest_trajectory_.is_feasible;
}

bool AStarPlanner::start() {
    if (running_)
        return true;

    running_ = true;
    LOG_INFO_FMT("[AStarPlanner] Started, grid_resolution={}, goal=({},{})", 
                 astar_params_.grid_resolution, config_.goal_x, config_.goal_y);
    return true;
}

void AStarPlanner::stop() {
    if (!running_)
        return;
    running_ = false;
    latest_trajectory_.points.clear();
    LOG_INFO_FMT("[AStarPlanner] Stopped");
}

void AStarPlanner::pushData(std::shared_ptr<core::BasePacket> packet) {
    auto costmap_packet = std::dynamic_pointer_cast<core::CostmapPacket>(packet);
    if (costmap_packet) {
        latest_costmap_ = costmap_packet;
        if (config_.costmap_only) {
            // occupancy-only 模式：收到代价地图后立即以空检测结果规划
            planAndBroadcast(costmap_packet, {}, {},
                             costmap_packet->frame_id,
                             costmap_packet->timestamp_ns);
        }
        return;
    }

    auto det_packet = std::dynamic_pointer_cast<core::DetectionPacket>(packet);
    if (!det_packet) {
        LOG_ERROR_FMT("[AStarPlanner] Invalid packet type");
        return;
    }

    // 仅在同帧代价地图可用时融合 costmap，保持只检测配置的向后兼容
    std::shared_ptr<core::CostmapPacket> costmap;
    if (latest_costmap_ && latest_costmap_->frame_id == det_packet->frame_id) {
        costmap = latest_costmap_;
    }
    planAndBroadcast(costmap, det_packet->detections, det_packet->cloud_points,
                     det_packet->frame_id, det_packet->timestamp_ns);
}

void AStarPlanner::planAndBroadcast(
    const std::shared_ptr<core::CostmapPacket>& costmap,
    const std::vector<core::Detection>& detections,
    const std::vector<core::PointXYZI>& cloud_points,
    uint64_t frame_id,
    uint64_t timestamp_ns) {
    // 自车状态 (相对坐标系下始终在原点)
    core::EgoState ego_state;
    ego_state.x = 0.0f;
    ego_state.y = 0.0f;
    ego_state.heading = 0.0f;
    ego_state.speed = 0.0f;
    ego_state.timestamp_ns = timestamp_ns;

    // 障碍物
    std::vector<core::Detection> obstacles = detections;
    // 过滤自车附近误检（车体 ~2m 宽，框在原点附近通常是自车）
    const float kMinObstacleDist = 2.5f;
    obstacles.erase(std::remove_if(obstacles.begin(), obstacles.end(),
        [kMinObstacleDist](const core::Detection& d) {
            return std::sqrt(d.x * d.x + d.y * d.y) < kMinObstacleDist;
        }), obstacles.end());

    // 生成规划轨迹
    latest_trajectory_ = generateTrajectory(obstacles, ego_state, costmap);

    const bool costmap_used = costmap && costmap->hasCostmap2D();
    LOG_INFO_FMT("[AStarPlanner] Generated trajectory: points={}, feasible={}, status={}, "
                 "costmap_used={}",
                 latest_trajectory_.points.size(),
                 latest_trajectory_.is_feasible,
                 latest_trajectory_.status,
                 costmap_used);

    // 创建规划数据包
    auto plan_packet = std::make_shared<core::PlanningPacket>();
    plan_packet->frame_id = frame_id;
    plan_packet->timestamp_ns = timestamp_ns;
    plan_packet->obstacles = detections;
    plan_packet->cloud_points = cloud_points;
    plan_packet->goal_x = config_.goal_x;
    plan_packet->goal_y = config_.goal_y;
    plan_packet->is_feasible = latest_trajectory_.is_feasible;
    plan_packet->planning_status = latest_trajectory_.status;
    plan_packet->planning_timestamp_ns = timestamp_ns;

    // 转换轨迹格式
    for (const auto& pt : latest_trajectory_.points) {
        core::PlanningPacket::PathPoint plan_pt;
        plan_pt.x = pt.x;
        plan_pt.y = pt.y;
        plan_pt.z = pt.z;
        plan_pt.heading = pt.heading;
        plan_pt.curvature = pt.curvature;
        plan_pt.speed = pt.speed;
        plan_pt.acceleration = pt.acceleration;
        plan_pt.relative_time = pt.relative_time;
        plan_packet->trajectory.push_back(plan_pt);
    }

    // 广播给下游节点
    broadcast(plan_packet);
}

core::Trajectory AStarPlanner::generateTrajectory(
    const std::vector<core::Detection>& obstacles,
    const core::EgoState& ego_state,
    const std::shared_ptr<core::CostmapPacket>& costmap) {
    
    core::Trajectory trajectory;
    const bool costmap_used = costmap && costmap->hasCostmap2D();

    LOG_INFO_FMT("[AStarPlanner] Generating trajectory: start=({},{}), goal=({},{}), "
                 "obstacles={}, costmap_used={}",
                 ego_state.x, ego_state.y, config_.goal_x, config_.goal_y,
                 obstacles.size(), costmap_used);

    if (!(config_.max_speed > 0 && std::isfinite(config_.max_speed)) ||
        !std::isfinite(config_.goal_x) || !std::isfinite(config_.goal_y) ||
        config_.goal_x < 0 || config_.goal_x >= astar_params_.grid_resolution*astar_params_.max_grid_x ||
        std::abs(config_.goal_y) >= astar_params_.grid_resolution*astar_params_.max_grid_y/2 ||
        (costmap && (!costmap_used || !std::isfinite(costmap->resolution) ||
                     costmap->resolution <= 0 || !std::isfinite(costmap->origin_x) ||
                     !std::isfinite(costmap->origin_y)))) {
        trajectory.status = "Invalid planning input";
        return trajectory;
    }

    // 创建障碍物网格与通行代价网格
    std::vector<std::vector<bool>> obstacle_grid;
    std::vector<std::vector<float>> traversal_cost;
    createObstacleGrid(obstacle_grid, traversal_cost, obstacles, costmap);

    // 转换起点和终点到网格坐标
    int start_gx, start_gy;
    int goal_gx, goal_gy;
    worldToGrid(ego_state.x, ego_state.y, start_gx, start_gy);
    worldToGrid(config_.goal_x, config_.goal_y, goal_gx, goal_gy);

    if (goal_gx >= astar_params_.max_grid_x || goal_gy < 0 ||
        goal_gy >= astar_params_.max_grid_y || obstacle_grid[start_gx][start_gy] ||
        obstacle_grid[goal_gx][goal_gy]) {
        trajectory.status = "Blocked or invalid endpoint";
        return trajectory;
    }

    LOG_INFO_FMT("[AStarPlanner] Grid: start=({},{}), goal=({},{}), grid_size={}x{}", 
                 start_gx, start_gy, goal_gx, goal_gy, 
                 astar_params_.max_grid_x, astar_params_.max_grid_y);

    // A*搜索
    std::vector<std::pair<int, int>> grid_path;
    bool found = astarSearch(start_gx, start_gy, goal_gx, goal_gy,
                             obstacle_grid, traversal_cost, grid_path);

    if (!found || grid_path.empty()) {
        trajectory.is_feasible = false;
        trajectory.status = "No path found";
        LOG_WARN_FMT("[AStarPlanner] No path found");
        return trajectory;
    }

    LOG_INFO_FMT("[AStarPlanner] Found path with {} points", grid_path.size());

    // 转换为轨迹
    return convertToTrajectory(grid_path, ego_state, obstacle_grid);
}

bool AStarPlanner::astarSearch(
    int start_x, int start_y,
    int goal_x, int goal_y,
    const std::vector<std::vector<bool>>& obstacle_grid,
    const std::vector<std::vector<float>>& traversal_cost,
    std::vector<std::pair<int, int>>& path) {
    
    // 优先队列 (最小堆)
    std::priority_queue<GridNode, std::vector<GridNode>, std::greater<GridNode>> open_list;
    
    // 已访问节点
    std::vector<std::vector<bool>> closed_list(
        astar_params_.max_grid_x, 
        std::vector<bool>(astar_params_.max_grid_y, false));
    
    // g值表
    std::vector<std::vector<float>> g_score(
        astar_params_.max_grid_x, 
        std::vector<float>(astar_params_.max_grid_y, std::numeric_limits<float>::max()));
    
    // 父节点表 (用于回溯路径)
    std::vector<std::vector<std::pair<int, int>>> parent(
        astar_params_.max_grid_x, 
        std::vector<std::pair<int, int>>(astar_params_.max_grid_y, {-1, -1}));

    // 起点
    float h = heuristic(start_x, start_y, goal_x, goal_y);
    GridNode start_node = {start_x, start_y, 0.0f, h, h, -1, -1};
    open_list.push(start_node);
    g_score[start_x][start_y] = 0.0f;

    // 8方向移动 (包括对角线)
    int dx[] = {-1, -1, -1, 0, 0, 1, 1, 1};
    int dy[] = {-1, 0, 1, -1, 1, -1, 0, 1};
    float cost[] = {1.414f, 1.0f, 1.414f, 1.0f, 1.0f, 1.414f, 1.0f, 1.414f};
    
    // 如果不允许对角线，只用4方向
    if (!astar_params_.use_diagonal) {
        dx[0] = 0; dy[0] = -1; cost[0] = 1.0f;
        dx[1] = -1; dy[1] = 0; cost[1] = 1.0f;
        dx[2] = 0; dy[2] = 1; cost[2] = 1.0f;
        dx[3] = 1; dy[3] = 0; cost[3] = 1.0f;
    }

    int iterations = 0;
    int max_iterations = astar_params_.max_grid_x * astar_params_.max_grid_y;

    while (!open_list.empty() && iterations < max_iterations) {
        iterations++;
        
        GridNode current = open_list.top();
        open_list.pop();

        // 到达目标
        if (current.x == goal_x && current.y == goal_y) {
            // 回溯路径
            int cx = goal_x, cy = goal_y;
            while (cx != -1 && cy != -1) {
                path.push_back({cx, cy});
                auto p = parent[cx][cy];
                cx = p.first;
                cy = p.second;
            }
            std::reverse(path.begin(), path.end());
            return true;
        }

        // 已访问过
        if (closed_list[current.x][current.y]) {
            continue;
        }
        closed_list[current.x][current.y] = true;

        // 探索邻居
        int directions = astar_params_.use_diagonal ? 8 : 4;
        for (int i = 0; i < directions; i++) {
            int nx = current.x + dx[i];
            int ny = current.y + dy[i];

            // 检查边界
            if (nx < 0 || nx >= astar_params_.max_grid_x || 
                ny < 0 || ny >= astar_params_.max_grid_y) {
                continue;
            }

            // 检查障碍物
            if (obstacle_grid[nx][ny] ||
                (dx[i] && dy[i] && (obstacle_grid[nx][current.y] || obstacle_grid[current.x][ny]))) {
                continue;
            }

            // 已访问
            if (closed_list[nx][ny]) {
                continue;
            }

            // 计算新的g值 (costmap 加权通行代价；无 costmap 时为 0)
            float new_g = current.g +
                          cost[i] * (1.0f + astar_params_.cost_weight *
                                               traversal_cost[nx][ny]);
            
            if (new_g < g_score[nx][ny]) {
                g_score[nx][ny] = new_g;
                float h = heuristic(nx, ny, goal_x, goal_y);
                float f = new_g + h;
                
                GridNode neighbor = {nx, ny, new_g, h, f, current.x, current.y};
                open_list.push(neighbor);
                parent[nx][ny] = {current.x, current.y};
            }
        }
    }

    return false;  // 未找到路径
}

float AStarPlanner::heuristic(int x1, int y1, int x2, int y2) {
    // 八边形距离 (Octile distance)
    int dx = std::abs(x1 - x2);
    int dy = std::abs(y1 - y2);
    return std::max(dx, dy) + (std::sqrt(2.0f) - 1.0f) * std::min(dx, dy);
}

void AStarPlanner::createObstacleGrid(
    std::vector<std::vector<bool>>& grid,
    std::vector<std::vector<float>>& traversal_cost,
    const std::vector<core::Detection>& obstacles,
    const std::shared_ptr<core::CostmapPacket>& costmap) {
    
    // 初始化网格 (全部为false) 与通行代价网格 (全部为0)
    grid.assign(astar_params_.max_grid_x, 
                std::vector<bool>(astar_params_.max_grid_y, false));
    traversal_cost.assign(astar_params_.max_grid_x,
                          std::vector<float>(astar_params_.max_grid_y, 0.0f));

    // 将障碍物标记到网格
    for (const auto& obs : obstacles) {
        // 计算障碍物的边界框
        float cos_a = cos(obs.rt);
        float sin_a = sin(obs.rt);
        float half_l = obs.l / 2.0f + astar_params_.obstacle_inflation;
        float half_w = obs.w / 2.0f + astar_params_.obstacle_inflation;

        // 获取四个角点
        float corners_x[4], corners_y[4];
        corners_x[0] = obs.x - half_l * cos_a - half_w * sin_a;
        corners_y[0] = obs.y - half_l * sin_a + half_w * cos_a;
        corners_x[1] = obs.x + half_l * cos_a - half_w * sin_a;
        corners_y[1] = obs.y + half_l * sin_a + half_w * cos_a;
        corners_x[2] = obs.x + half_l * cos_a + half_w * sin_a;
        corners_y[2] = obs.y + half_l * sin_a - half_w * cos_a;
        corners_x[3] = obs.x - half_l * cos_a + half_w * sin_a;
        corners_y[3] = obs.y - half_l * sin_a - half_w * cos_a;

        // 找到边界框范围
        float min_x = *std::min_element(corners_x, corners_x + 4);
        float max_x = *std::max_element(corners_x, corners_x + 4);
        float min_y = *std::min_element(corners_y, corners_y + 4);
        float max_y = *std::max_element(corners_y, corners_y + 4);

        // 转换为网格坐标
        int gx_min, gy_min, gx_max, gy_max;
        worldToGrid(min_x, min_y, gx_min, gy_min);
        worldToGrid(max_x, max_y, gx_max, gy_max);

        // 标记网格
        for (int gx = gx_min; gx <= gx_max; gx++) {
            for (int gy = gy_min; gy <= gy_max; gy++) {
                if (gx >= 0 && gx < astar_params_.max_grid_x &&
                    gy >= 0 && gy < astar_params_.max_grid_y) {
                    grid[gx][gy] = true;
                }
            }
        }
    }

    // 将 costmap 映射到规划网格：lethal 单元标记为障碍，其余代价加权通行代价
    if (costmap && costmap->hasCostmap2D() &&
        std::isfinite(costmap->resolution) && costmap->resolution > 0.0f) {
        int lethal_cells = 0;
        int cost_cells = 0;
        for (int cx = 0; cx < costmap->width; ++cx) {
            for (int cy = 0; cy < costmap->height; ++cy) {
                const float cell_cost =
                    costmap->cost_2d[static_cast<size_t>(cx) *
                                         static_cast<size_t>(costmap->height) +
                                     static_cast<size_t>(cy)];
                if (cell_cost <= 0.0f) {
                    continue;
                }
                // A source cell can overlap several planner cells. The latter
                // are centred on gridToWorld(), including on the negative Y side.
                const double r = astar_params_.grid_resolution;
                const double step = costmap->resolution;
                const double x = (costmap->origin_x + cx*step)/r;
                const double y = (costmap->origin_y + cy*step)/r + astar_params_.max_grid_y/2;
                const int x0 = std::clamp(std::floor(x+.5), 0., double(grid.size()));
                const int y0 = std::clamp(std::floor(y+.5), 0., double(grid.front().size()));
                const int x1 = std::clamp(std::ceil(x+step/r+.5), 0., double(grid.size()));
                const int y1 = std::clamp(std::ceil(y+step/r+.5), 0., double(grid.front().size()));
                for (int gx=x0; gx<x1; ++gx) for (int gy=y0; gy<y1; ++gy) {
                    if (!std::isfinite(cell_cost) || cell_cost >= costmap->lethal_threshold) {
                        grid[gx][gy] = true;
                        ++lethal_cells;
                    } else {
                        traversal_cost[gx][gy] = std::max(traversal_cost[gx][gy], cell_cost);
                        ++cost_cells;
                    }
                }
            }
        }
        LOG_INFO_FMT("[AStarPlanner] Costmap mapped: lethal_grid_cells={}, "
                     "weighted_grid_cells={}, costmap={}x{}",
                     lethal_cells, cost_cells, costmap->width, costmap->height);
    }

    // 添加边界限制
    if (config_.enable_boundary) {
        int left_gx, left_gy, right_gx, right_gy;
        worldToGrid(0.0f, config_.boundary_left, left_gx, left_gy);
        worldToGrid(0.0f, config_.boundary_right, right_gx, right_gy);

        // 标记边界外的区域
        for (int gx = 0; gx < astar_params_.max_grid_x; gx++) {
            for (int gy = 0; gy < astar_params_.max_grid_y; gy++) {
                float wy;
                float wx;
                gridToWorld(gx, gy, wx, wy);
                if (wy > config_.boundary_left || wy < config_.boundary_right) {
                    grid[gx][gy] = true;
                }
            }
        }
    }
}

core::Trajectory AStarPlanner::convertToTrajectory(
    const std::vector<std::pair<int, int>>& grid_path,
    const core::EgoState& ego_state,
    const std::vector<std::vector<bool>>& blocked) {
    core::Trajectory trajectory;
    auto& points = trajectory.points;
    for (auto [x,y] : grid_path) {
        points.emplace_back();
        gridToWorld(x, y, points.back().x, points.back().y);
    }

    // Conservative swept check: each short segment's bounding rectangle
    // must be entirely free. If a shortcut cuts a corner keep the raw path.
    auto valid = [&](const auto& path) {
        for (size_t i=1; i<path.size(); ++i) {
            int x0,y0,x1,y1;
            worldToGrid(path[i-1].x,path[i-1].y,x0,y0);
            worldToGrid(path[i].x,path[i].y,x1,y1);
            for (int x=std::min(x0,x1); x<=std::max(x0,x1); ++x)
                for (int y=std::min(y0,y1); y<=std::max(y0,y1); ++y)
                    if (blocked[x][y]) return false;
        }
        return true;
    };
    auto smooth = points;
    smoothTrajectory(smooth);
    if (valid(smooth)) points.swap(smooth);
    else if (!valid(points)) {
        points.clear();
        trajectory.status = "Collision after validation";
        return trajectory;
    }

    for (size_t i=0; i<points.size(); ++i) {
        auto& p = points[i];
        p.speed = config_.max_speed;
        p.heading = ego_state.heading;
        if (!i) continue;
        const auto& prev = points[i-1];
        float ds = distanceBetweenPoints(p.x,p.y,prev.x,prev.y);
        trajectory.total_length += ds;
        p.relative_time = trajectory.total_length / config_.max_speed;
        p.heading = std::atan2(p.y-prev.y, p.x-prev.x);
        if (ds>0) p.curvature = std::remainder(p.heading-prev.heading, 2.f*float(M_PI))/ds;
    }
    trajectory.total_time = points.back().relative_time;
    trajectory.is_feasible = true;
    trajectory.status = "Path found";
    return trajectory;
}

void AStarPlanner::smoothTrajectory(std::vector<core::PathPoint>& trajectory) {
    if (trajectory.size() < 3) return;

    // 简单的移动平均平滑
    std::vector<core::PathPoint> smoothed = trajectory;

    for (size_t i = 1; i < trajectory.size() - 1; ++i) {
        smoothed[i].x = (trajectory[i-1].x + trajectory[i].x + trajectory[i+1].x) / 3.0f;
        smoothed[i].y = (trajectory[i-1].y + trajectory[i].y + trajectory[i+1].y) / 3.0f;
    }

    trajectory = smoothed;
}

float AStarPlanner::distanceBetweenPoints(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return std::sqrt(dx * dx + dy * dy);
}

void AStarPlanner::gridToWorld(int gx, int gy, float& wx, float& wy) {
    wx = gx * astar_params_.grid_resolution;
    wy = (gy - astar_params_.max_grid_y / 2) * astar_params_.grid_resolution;
}

void AStarPlanner::worldToGrid(float wx, float wy, int& gx, int& gy) {
    gx = std::lround(wx / astar_params_.grid_resolution);
    gy = std::lround(wy / astar_params_.grid_resolution) + astar_params_.max_grid_y / 2;
}

// 注册节点
REGISTER_NODE("astar_planner", AStarPlanner)

} // namespace nodes
} // namespace lidar_core
