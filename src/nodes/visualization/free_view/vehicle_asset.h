#pragma once
#include <opencv2/core.hpp>
#include <memory>
#include <string>

namespace lidar_core::nodes::view {
struct VehicleMotion {
    float roll=0,steer=0;
    cv::Vec3f last{};
    bool valid=false;
    void update(float x,float y,float yaw) {
        float ds=(x-last[0])*std::cos(yaw)+(y-last[1])*std::sin(yaw);
        if (valid && std::abs(ds)<4 && std::abs(ds)>.002f) {
            roll=std::remainder(roll+ds/.35f,float(2*CV_PI));
            steer=.75f*steer+.25f*std::clamp(std::atan(2.84f*
                std::remainder(yaw-last[2],float(2*CV_PI))/ds),-.55f,.55f);
        }
        valid=true;
        last={x,y,yaw};
    }
};
struct VehicleAsset {
    struct Part {
        cv::Vec3f base,emit,hub;
        float metallic,roughness;
        std::vector<cv::Vec3f> vertices,normals;
        std::vector<cv::Vec3i> triangles;
    };
    std::vector<Part> parts;
    static std::shared_ptr<const VehicleAsset> load(const std::string& path);
};
}  // namespace lidar_core::nodes::view
