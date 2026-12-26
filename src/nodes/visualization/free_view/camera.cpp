#include "camera.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lidar_core::nodes::view {
namespace {
constexpr float rad = CV_PI / 180;
float setting(const nlohmann::json& j, const char* key, float fallback, float lo, float hi) {
    const float x = j.value(key, fallback);
    if (!std::isfinite(x) || x < lo || x > hi) throw std::invalid_argument(key);
    return x;
}
}

Camera::Camera(const nlohmann::json& j) {
    if (j.value("view3d_perception",false)) layers=Layers::All;
    if (j.value("view3d_path_only",false)) layers=Layers::Path;
    vehicle=VehicleAsset::load(j.value("view3d_vehicle_asset",std::string{}));
    taa=j.value("view3d_taa",false);
    show_inset=j.value("view3d_show_inset",true);
    ego_vehicle = j.value("view3d_ego_vehicle",false);
    lens.width = j.value("render3d_width", 960);
    lens.height = j.value("render3d_height", 540);
    if (lens.width < 8 || lens.height < 8 || lens.width > 4096 || lens.height > 4096)
        throw std::invalid_argument("invalid render size");
    supersample = j.value("view3d_supersample",1);
    if (supersample<1 || supersample>2 || std::max(lens.width,lens.height)*supersample>4096)
        throw std::invalid_argument("invalid view3d_supersample or supersampled size");
    environment_height=j.value("view3d_environment_height",0);
    if (environment_height && (environment_height<128 || environment_height>lens.height ||
        supersample!=1 || int64_t(lens.width)*environment_height/lens.height<8))
        throw std::invalid_argument("invalid environment resolution");
    lens.fov_deg = setting(j, "view3d_fov", 58, 6, 119);
    lens.max_distance = setting(j, "view3d_max_distance", 100, 1, 10000);
    distance = setting(j, "view3d_distance", distance, 1, 500);
    azimuth = setting(j, "view3d_azimuth", azimuth, -3600, 3600);
    elevation = setting(j, "view3d_elevation", elevation, -89, 90);
    speed = setting(j, "view3d_orbit_dps", speed, -360, 360);
    if (j.contains("view3d_target")) {
        const auto& a = j.at("view3d_target");
        if (!a.is_array() || a.size()!=3) throw std::invalid_argument("view3d_target");
        for (int i=0; i<3; ++i) {
            target[i] = a.at(i).get<float>();
            if (!std::isfinite(target[i])) throw std::invalid_argument("view3d_target");
        }
    }
    const auto mode = j.value("view3d_mode", "follow");
    if (mode == "top") elevation = 90;
    else if (mode != "follow" && mode != "orbit" && mode != "world")
        throw std::invalid_argument("unknown view3d_mode");
    follow = j.value("view3d_follow_ego", mode!="world");
    rotating = j.value("view3d_auto_rotate", mode=="orbit");
}

void Camera::rotate(float dx, float dy) {
    azimuth = std::remainder(azimuth + dx, 360.f);
    elevation = std::clamp(elevation + dy, -89.f, 90.f);
}

void Camera::zoom(float steps) {
    distance = std::clamp(distance * std::pow(1.12f, -steps), 1.f, 500.f);
}

void Camera::move(float forward, float right, float up) {
    const float c = std::cos(rad*azimuth), s = std::sin(rad*azimuth);
    target += cv::Vec3f(-forward*c - right*s, -forward*s + right*c, up);
}

void Camera::advance(double seconds) {
    if (rotating && std::isfinite(seconds)) rotate(std::fmod(seconds*speed, 360.), 0);
}

void Camera::key(int k) {
    const float d = distance * .06f;
    switch (k) {
        case 'p': layers=layers==Layers::All ? Layers::Path :
                         layers==Layers::Path ? Layers::Off : Layers::All; break;
        case 'w': move(d,0,0); break;
        case 's': move(-d,0,0); break;
        case 'a': move(0,-d,0); break;
        case 'd': move(0,d,0); break;
        case 'q': move(0,0,-d); break;
        case 'e': move(0,0,d); break;
        case 'o': rotating = !rotating; break;
        case 't': elevation = 90; azimuth = 180; rotating = false; break;
        case 'f': follow = true; rotating = false; target = {0,0,-1.25f};
                  azimuth = 180; elevation = 30; break;
    }
}

Render3DConfig Camera::world(const core::TemporalOccupancyPacket& p) const {
    auto out = lens;
    cv::Vec3f center = target;
    float a = rad*azimuth;
    if (follow) {
        const float c = std::cos(p.ego_yaw), s = std::sin(p.ego_yaw);
        center = {p.ego_x+c*target[0]-s*target[1], p.ego_y+s*target[0]+c*target[1],
                  p.ego_z+target[2]};
        a += p.ego_yaw;
    }
    // Stay just off the pole so the ray caster retains a well-defined right vector.
    const float e = rad * std::min(89.99f, elevation);
    const auto eye = center + distance * cv::Vec3f(std::cos(a)*std::cos(e),
                        std::sin(a)*std::cos(e), std::sin(e));
    for (int i=0; i<3; ++i) {
        out.view_pos[i] = eye[i];
        out.view_target[i] = center[i];
    }
    return out;
}

} // namespace lidar_core::nodes::view
