#include "scene.h"
#include "raster.h"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace lidar_core::nodes::view {
namespace {

std::vector<Projected> project(const Points& points, const Render3DConfig& view) {
    const cv::Vec3f eye(view.view_pos.data()), center(view.view_target.data());
    const auto forward = cv::normalize(center-eye);
    const auto right = cv::normalize(forward.cross({0,0,1}));
    const auto up = right.cross(forward);
    const float focal = .5f*view.height/std::tan(view.fov_deg*CV_PI/360);
    std::vector<Projected> result;
    result.reserve(points.size()/2);
    for (const auto& p:points) {
        const auto v = cv::Vec3f(p.x,p.y,p.z) - eye;
        const float z = v.dot(forward);
        if (!(z>.1f && z<=view.max_distance && p.radius>0)) continue;
        const float u = (view.width-1)*.5f + v.dot(right)*focal/z;
        const float y = (view.height-1)*.5f - v.dot(up)*focal/z;
        const float sigma = std::clamp(p.radius*focal/z, .55f, 10.f);
        const float r = 2.5f*sigma;
        if (!(u>=-r && u<view.width+r && y>=-r && y<view.height+r)) continue;
        result.push_back({u,y,z,1.5f*p.radius,1.f/(sigma*sigma),
            std::max(0,int(std::ceil(u-r))), std::min(view.width-1,int(u+r)),
            std::max(0,int(std::ceil(y-r))), std::min(view.height-1,int(y+r)),
            p.b,p.g,p.r});
    }
    return result;
}

void rasterCpu(const std::vector<Projected>& pts, cv::Mat& img) {
    std::vector<float> depth(img.total(), 1.e30f);
    std::vector<cv::Vec4f> sum(img.total(), cv::Vec4f::all(0));
    for (bool blend : {false,true}) {
        for (const auto& p:pts) {
            for (int y=p.y0; y<=p.y1; ++y) {
                const float dy=y-p.v;
                for (int x=p.x0; x<=p.x1; ++x) {
                    const int k=y*img.cols+x;
                    const float dx=x-p.u, d=(dx*dx+dy*dy)*p.inv_variance;
                    if (d>6.25f) continue;
                    if (!blend) depth[k]=std::min(depth[k],p.depth);
                    else if (p.depth<=depth[k]+p.tolerance) {
                        const float a=std::exp(-.5f*d);
                        sum[k]+=cv::Vec4f(a*p.b,a*p.g,a*p.r,a);
                    }
                }
            }
        }
    }
    auto* pixels=img.ptr<cv::Vec3b>();
    for (size_t i=0; i<sum.size(); ++i) {
        const auto& s=sum[i];
        if (s[3]>0) for (int j=0; j<3; ++j)
            pixels[i][j]=cv::saturate_cast<unsigned char>(s[j]/s[3]);
    }
}
} // namespace

std::shared_ptr<const Points> surfacePoints(const core::TemporalOccupancySnapshot& s) {
    auto points=std::make_shared<Points>();
    if (s.width<=0 || s.height<=0 || s.depth<=0 || !(s.resolution>0) ||
        s.classes.size()/s.width/s.height!=size_t(s.depth) ||
        s.classes.size()!=size_t(s.width)*s.height*s.depth) return points;
    const auto& palette=temporalMapSemanticColors();
    const bool colored=s.hasColor();
    for (int x=0;x<s.width;++x) for (int y=0;y<s.height;++y) for (int z=0;z<s.depth;++z) {
        const size_t i=s.index(x,y,z);
        const auto cls=s.classes[i];
        if (!cls) continue;
        if (x>0 && y>0 && z>0 && x+1<s.width && y+1<s.height && z+1<s.depth &&
            s.classes[s.index(x-1,y,z)] && s.classes[s.index(x+1,y,z)] &&
            s.classes[s.index(x,y-1,z)] && s.classes[s.index(x,y+1,z)] &&
            s.classes[i-1] && s.classes[i+1]) continue;
        auto bgr=palette[cls<palette.size()?cls:0];
        if (colored) bgr=s.color_valid[i] ? cv::Vec3b(s.rgb[3*i+2],s.rgb[3*i+1],s.rgb[3*i])
                                         : cv::Vec3b(50,44,44);
        points->push_back({s.origin_x+(x+.5f)*s.resolution,s.origin_y+(y+.5f)*s.resolution,
                           s.origin_z+(z+.5f)*s.resolution,.43f*s.resolution,bgr[2],bgr[1],bgr[0]});
    }
    return points;
}

cv::Mat Scene::render(const Camera& camera, bool gpu) const {
    const auto view = camera.world(pose);
    if (points) {
        cv::Mat img(view.height,view.width,CV_8UC3,cv::Scalar(16,12,12));
        const auto pts=project(*points,view);
        if (!pts.empty()) {
            if (gpu) {
                if (!rasterCuda(pts.data(),pts.size(),img.cols,img.rows,img.data))
                    throw std::runtime_error("CUDA splat failed, try view3d_device=cpu");
            } else rasterCpu(pts,img);
        }
        cv::putText(img,"Gaussian frame "+std::to_string(pose.frame_id),{8,18},
                    cv::FONT_HERSHEY_SIMPLEX,.5,{230,230,235},1,cv::LINE_AA);
        return img;
    }
    // The camera has already been transformed into the world frame.
    core::TemporalOccupancyPacket origin;
    origin.frame_id = pose.frame_id;
    return renderTemporalMap3D(*pose.snapshot, origin, view);
}
} // namespace lidar_core::nodes::view
