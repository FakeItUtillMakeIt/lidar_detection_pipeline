#pragma once

#include "lidar_core/messages/temporal_map_types.hpp"
#include <opencv2/core.hpp>
#include <deque>
#include <memory>

namespace lidar_core::nodes::view {

inline bool isVehicleReturn(float x,float y,float z,float height) {
    return std::abs(x)<2.35f && std::abs(y)<1.05f && z>.5f-height;
}

// Current-frame imagery only. Inferred geometry must never enter GaussianMap.
struct SurfaceVertex {
    cv::Vec3f world;
    float camera_z;
    cv::Vec3b bgr;
    enum Class : unsigned char { Default, Ground, Smooth, Discontinuity, Distant };
    unsigned char kind=Default;
};

using Surface = std::vector<SurfaceVertex>;
struct CameraSurfaces {
    int width=0, height=0;
    cv::Vec3f plane;
    cv::Matx43f road_to_world;
    cv::Mat4b road;
    std::vector<Surface> grids;
    Surface background;
    bool reality=false;
    bool layered=false;
    // Sparse RGB-D observations in world space. Never use synthesized pixels as history.
    std::vector<std::shared_ptr<const Surface>> keyframes;
    // World-space corners of live tracked objects, independent of overlay visibility.
    struct VehicleSample {
        cv::Vec3f world;
        cv::Vec3b bgr;
        float weight;
    };
    struct Occluder {
        core::Detection box;
        std::array<cv::Vec3f,8> corners;
        std::vector<VehicleSample> texture;
    };
    std::vector<Occluder> occluders;
    void setOccluders(const core::Transform4f& pose, const std::vector<core::Detection>& boxes);
};

class BackgroundMemory {
public:
    void update(CameraSurfaces& out,const core::EgoPosePacket& pose,
                const std::vector<core::Detection>& boxes);
private:
    Surface previous_;
    std::deque<std::pair<uint64_t,std::shared_ptr<const Surface>>> history_;
    core::EgoPosePacket last_;
};

class RoadMemory {
public:
    void update(CameraSurfaces& surfaces, const core::Transform4f& pose,
                const std::vector<core::CameraColorObservation>& cameras,
                uint64_t frame, int history);
private:
    cv::Mat4f previous_;
    cv::Matx34f from_world_;
    uint64_t last_=0;
};

CameraSurfaces buildSurfaces(const std::vector<core::CameraColorObservation>& cameras,
    const std::vector<core::PointXYZI>& cloud, const core::Transform4f& pose,
    const cv::Mat& depth_cm, float sensor_height, bool reality=false,int version=10);

} // namespace lidar_core::nodes::view
