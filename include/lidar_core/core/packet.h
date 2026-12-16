// include/lidar_core/core/packet.h
#pragma once

#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <string>

namespace lidar_core {
namespace core {

// 点云点结构
struct PointXYZI {
    float x, y, z, intensity;
};

// 检测结果结构
struct Detection {
    float x, y, z;      // 中心点
    float w, l, h;       // 宽度、长度、高度
    float rt;            // 旋转角(yaw)
    int class_id;        // 0=Car, 1=Pedestrian, 2=Cyclist
    float score;
    uint64_t frame_id = 0;

    // 跟踪字段
    int track_id = -1;       // 跟踪ID (-1=未跟踪)
    int track_age = 0;       // 跟踪生命周期(帧数)
    bool track_active = false; // 跟踪是否活跃

    // 运动属性
    float vx = 0;            // x方向速度 (m/s)
    float vy = 0;            // y方向速度 (m/s)
    float speed = 0;         // 速度大小 (m/s)
    float heading = 0;       // 航向角 (rad)
};

// 数据包基类
class BasePacket {
public:
    virtual ~BasePacket() = default;
    virtual std::shared_ptr<BasePacket> clone() const = 0;
    uint64_t frame_id = 0;
    uint64_t timestamp_ns = 0;
};

// 点云数据包
class PointCloudPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<PointCloudPacket>(*this);
    }
    std::vector<PointXYZI> points;
};

// 检测结果数据包
class DetectionPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<DetectionPacket>(*this);
    }
    std::vector<Detection> detections;
    std::vector<PointXYZI> cloud_points;  // 携带点云用于BEV可视化
};

// SSC-RS 语义占用栅格数据包 (x, y, z C-order)
class OccupancyPacket : public BasePacket {
public:
    static constexpr int kWidth = 256;       // x 方向体素数量
    static constexpr int kHeight = 256;      // y 方向体素数量
    static constexpr int kDepth = 32;        // z 方向体素数量
    static constexpr float kVoxelSize = 0.2f;
    static constexpr float kOriginX = 0.0f;
    static constexpr float kOriginY = -25.6f;
    static constexpr float kOriginZ = -2.0f;

    static size_t index(int x, int y, int z) {
        return (static_cast<size_t>(x) * kWidth + static_cast<size_t>(y)) * kDepth +
               static_cast<size_t>(z);
    }

    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<OccupancyPacket>(*this);
    }

    std::vector<uint8_t> classes;  // 256*256*32, 值域 0..19
};

// 规划结果数据包
class PlanningPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<PlanningPacket>(*this);
    }
    std::vector<Detection> obstacles;              // 规划考虑的障碍物
    std::vector<PointXYZI> cloud_points;           // 携带点云用于可视化
    
    // 规划轨迹
    struct PathPoint {
        float x = 0.0f;           // x位置 (m)
        float y = 0.0f;           // y位置 (m)
        float z = 0.0f;           // z位置 (m)
        float heading = 0.0f;     // 航向角 (rad)
        float curvature = 0.0f;   // 曲率 (1/m)
        float speed = 0.0f;       // 速度 (m/s)
        float acceleration = 0.0f; // 加速度 (m/s²)
        float relative_time = 0.0f; // 相对时间 (s)
    };
    std::vector<PathPoint> trajectory;             // 规划轨迹
    
    // 规划目标点
    float goal_x = 0.0f;
    float goal_y = 0.0f;

    // 规划状态
    bool is_feasible = false;                      // 轨迹是否可行
    std::string planning_status;                   // 规划状态信息
    uint64_t planning_timestamp_ns = 0;           // 规划时间戳
};

} // namespace core
} // namespace lidar_core
