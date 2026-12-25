// include/lidar_core/messages/packet.h
#pragma once

#include "surface_splat.hpp"
#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cmath>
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
    bool pillar_supported = false; // matched or added by PointPillars
};

// 数据包基类
class BasePacket {
public:
    virtual ~BasePacket() = default;
    virtual std::shared_ptr<BasePacket> clone() const = 0;
    uint64_t frame_id = 0;
    uint64_t timestamp_ns = 0;
    // Local dispatch time for replay profiling, independent of timestamp_ns.
    std::chrono::steady_clock::time_point dispatch_time{};
};

struct DecodedImages;

// 点云数据包
class PointCloudPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<PointCloudPacket>(*this);
    }
    std::vector<PointXYZI> points;
    // Closed-loop replay can present a recorded sensor frame under a new
    // monotonic simulation frame id and clock. Camera lookup still uses the
    // original recorded id.
    uint64_t source_frame_id = 0;
    bool source_clock_remapped = false;
    uint64_t next_source_frame_id = 0;
    bool has_next_source_frame = false;
    // Each branch gets a cloud clone. Share only this frame's decoded image handle.
    struct ReplaySlot { std::shared_ptr<const DecodedImages> images; };
    std::shared_ptr<ReplaySlot> replay;
};

// 检测结果数据包
class DetectionPacket : public BasePacket {
public:
    enum class Source { Unspecified, Occupancy, PointPillars, Fused };
    Source source = Source::Unspecified;
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<DetectionPacket>(*this);
    }
    std::vector<Detection> detections;
    std::vector<PointXYZI> cloud_points;  // 携带点云用于BEV可视化
};

// SSC-RS 语义占用栅格数据包 (x, y, z C-order)
class OccupancyPacket : public BasePacket {
public:
    enum class Producer { Unspecified, FlashOcc, FlashOccLidarTime, SscRs, Fusion };
    Producer producer = Producer::Unspecified;
    std::vector<uint8_t> confidence;  // Optional top-class softmax, scaled to 0..255.
    // Obstacle evidence independent of semantic class (0 may have a measured hit).
    enum Evidence : uint8_t { LidarHit = 1, SscCompletion = 2, LidarFree = 4 };
    std::vector<uint8_t> evidence;

    bool obstacleEvidence(size_t index) const {
        return index < evidence.size() && (evidence[index] & (LidarHit | SscCompletion));
    }

    static constexpr int kWidth = 256;       // x 方向体素数量
    static constexpr int kHeight = 256;      // y 方向体素数量
    static constexpr int kDepth = 32;        // z 方向体素数量
    static constexpr float kVoxelSize = 0.2f;
    static constexpr float kOriginX = 0.0f;
    static constexpr float kOriginY = -25.6f;
    static constexpr float kOriginZ = -2.0f;

    // Runtime grid metadata (defaults keep the original SSC-RS layout).
    int width = kWidth;
    int height = kHeight;
    int depth = kDepth;
    float voxel_size = kVoxelSize;
    float origin_x = kOriginX;
    float origin_y = kOriginY;
    float origin_z = kOriginZ;

    static size_t index(int x, int y, int z) {
        return (static_cast<size_t>(x) * kWidth + static_cast<size_t>(y)) * kDepth +
               static_cast<size_t>(z);
    }

    size_t cellCount() const {
        if (width <= 0 || height <= 0 || depth <= 0) return 0;
        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t d = static_cast<size_t>(depth);
        const size_t kMax = std::numeric_limits<size_t>::max();
        constexpr size_t kMaxCells = 64u * 1024u * 1024u;
        if (w > kMax / h) return 0;
        const size_t wh = w * h;
        if (wh > kMax / d) return 0;
        const size_t total = wh * d;
        if (total > kMaxCells) return 0;
        return total;
    }

    bool gridValid() const {
        return width > 0 && height > 0 && depth > 0 &&
               std::isfinite(voxel_size) && voxel_size > 0.0f &&
               std::isfinite(origin_x) && std::isfinite(origin_y) &&
               std::isfinite(origin_z) && cellCount() > 0;
    }

    size_t cellIndex(int x, int y, int z) const {
        return (static_cast<size_t>(x) * static_cast<size_t>(height) +
                static_cast<size_t>(y)) * static_cast<size_t>(depth) +
               static_cast<size_t>(z);
    }

    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<OccupancyPacket>(*this);
    }

    std::vector<uint8_t> classes;  // size = width*height*depth, 值域 0..19
};

// 由语义占用栅格生成的 2D/3D 代价地图数据包
class CostmapPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<CostmapPacket>(*this);
    }

    // 2D BEV costmap: width x height, index = ix * height + iy;
    // cell ix covers [origin_x+ix*resolution, ...)
    int width = 0;
    int height = 0;
    float resolution = 0.2f;
    float origin_x = 0.0f;
    float origin_y = -25.6f;
    float lethal_threshold = 0.5f;
    float lethal_cost = 1.0f;
    float inflation_radius = 0.5f;
    float influence_dist = 2.0f;
    std::vector<float> cost_2d;

    // 3D costmap (same grid layout as OccupancyPacket by default)
    int width_3d = 0;
    int height_3d = 0;
    int depth_3d = 0;
    float voxel_size = 0.2f;
    float origin_x_3d = 0.0f;
    float origin_y_3d = -25.6f;
    float origin_z_3d = -2.0f;
    std::vector<float> cost_3d;  // index = (x*height_3d + y)*depth_3d + z

    bool hasCostmap2D() const {
        return width > 0 && height > 0 &&
               cost_2d.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    bool hasCostmap3D() const {
        return width_3d > 0 && height_3d > 0 && depth_3d > 0 &&
               cost_3d.size() == static_cast<size_t>(width_3d) *
                                     static_cast<size_t>(height_3d) *
                                     static_cast<size_t>(depth_3d);
    }

    float cost2DAt(float x, float y) const {
        if (!hasCostmap2D() || resolution <= 0.0f ||
            !std::isfinite(resolution)) {
            return 0.0f;
        }
        const float fx = std::floor((x - origin_x) / resolution);
        const float fy = std::floor((y - origin_y) / resolution);
        if (!(fx >= 0.0f) || fx >= static_cast<float>(width) ||
            !(fy >= 0.0f) || fy >= static_cast<float>(height)) {
            return 0.0f;
        }
        const int ix = static_cast<int>(fx);
        const int iy = static_cast<int>(fy);
        return cost_2d[static_cast<size_t>(ix) * static_cast<size_t>(height) +
                       static_cast<size_t>(iy)];
    }

    float cost3DAt(int x, int y, int z) const {
        if (!hasCostmap3D() || x < 0 || x >= width_3d || y < 0 || y >= height_3d ||
            z < 0 || z >= depth_3d) {
            return 0.0f;
        }
        const size_t idx =
            (static_cast<size_t>(x) * static_cast<size_t>(height_3d) +
             static_cast<size_t>(y)) *
                static_cast<size_t>(depth_3d) +
            static_cast<size_t>(z);
        return cost_3d[idx];
    }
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

// 位姿来源
enum class PoseSource : uint8_t {
    External = 0,
    LidarOdometry = 1,
};

// 自车位姿数据包 (T_world_lidar 行主序 4x4)
class EgoPosePacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<EgoPosePacket>(*this);
    }
    bool valid = false;
    PoseSource source = PoseSource::LidarOdometry;
    std::array<float, 16> transform{{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    }};
    bool degraded = false;
    bool reset_map = false;

    // Optional historical frame, kept separate from the continuous odometry frame.
    bool relocalized = false;
    std::array<float, 16> map_from_lidar{};
    // Forward road samples in this sensor frame, empty without a verified match.
    std::vector<std::array<float, 2>> road_reference;
};

// One immutable view of a tile. Colours are from this scan, not the fused RGB layer.
struct TextureSample {
    float x, y, z;
    uint8_t r, g, b, quality;
};
struct TextureKeyframe {
    uint64_t timestamp_ns;
    std::array<float,3> eye, center;
    float quality;
    std::vector<TextureSample> samples;
};
using TextureViews = std::vector<std::shared_ptr<const TextureKeyframe>>;

// 时序局部占用地图快照 (world 坐标系)
struct TemporalOccupancySnapshot {
    int width = 0;
    int height = 0;
    int depth = 0;
    float resolution = 0.2f;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float origin_z = 0.0f;
    std::vector<uint8_t> classes;      // width*height*depth, 0=empty/1..19
    std::vector<uint8_t> rgb;          // Phase 2 预留: numel*3
    // Optional 3x3x3 neighbourhood of measured returns, independent of classes.
    std::vector<uint8_t> lidar_support;
    std::vector<SurfaceSplat> surface_splats;
    std::vector<SurfaceSplat> reference_splats;  // Optional pre-fit snapshot for paired renders.
    std::vector<TextureViews> texture_tiles;
    std::vector<uint8_t> color_valid;  // Phase 2 预留: numel

    size_t index(int x, int y, int z) const {
        return (static_cast<size_t>(x) * static_cast<size_t>(height) +
                static_cast<size_t>(y)) * static_cast<size_t>(depth) +
               static_cast<size_t>(z);
    }

    bool hasColor() const {
        return !classes.empty() && rgb.size() == classes.size() * 3u &&
               color_valid.size() == classes.size();
    }
};

// 时序局部占用地图输出包
class TemporalOccupancyPacket : public BasePacket {
public:
    std::shared_ptr<BasePacket> clone() const override {
        return std::make_shared<TemporalOccupancyPacket>(*this);
    }
    std::shared_ptr<const TemporalOccupancySnapshot> snapshot;
    float ego_x = 0.0f;
    float ego_y = 0.0f;
    float ego_z = 0.0f;
    float ego_yaw = 0.0f;
    PoseSource pose_source = PoseSource::LidarOdometry;
};

} // namespace core
} // namespace lidar_core
