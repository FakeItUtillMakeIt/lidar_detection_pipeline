#include "scene.h"
#include "composite.h"
#include "raster.h"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace lidar_core::nodes::view {
namespace {

void rasterCpu(const std::vector<Projected>& pts, cv::Mat& img, cv::Mat1f& z) {
    if (z.empty()) z=cv::Mat1f(img.size(),1.e30f);
    auto* depth=z.ptr<float>();
    std::vector<cv::Vec4f> sum(img.total(), cv::Vec4f::all(0));
    for (bool blend : {false,true}) {
        for (const auto& p:pts) {
            for (int y=p.y0; y<=p.y1; ++y) {
                const float dy=y-p.v;
                for (int x=p.x0; x<=p.x1; ++x) {
                    const int k=y*img.cols+x;
                    const float dx=x-p.u, d=gaussianDistance(p,dx,dy);
                    if (d>p.cutoff) continue;
                    if (!blend) depth[k]=std::min(depth[k],p.depth);
                    else if (p.depth<=depth[k]+p.tolerance) {
                        const float a=p.opacity*std::exp(-.5f*d);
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

cv::Mat Scene::render(const Camera& camera, bool gpu, TemporalResolve* history) const {
    if (history && (reset_map || !surfaces || pose.frame_id<history->id || pose.frame_id-history->id>1 ||
                    int(pose.pose_source)!=history->source)) *history={};
    if (history && camera.vehicle) {
        history->wheels.update(pose.ego_x,pose.ego_y,pose.ego_yaw);
        if (!camera.taa) { history->source=int(pose.pose_source); history->id=pose.frame_id; }
    }
    auto view = camera.world(pose);
    if (points) {
        view.width*=camera.supersample;
        view.height*=camera.supersample;
        const auto output=view;
        if (camera.environment_height && surfaces && !surfaces->grids.empty()) {
            view.width=cvRound(double(view.width)*camera.environment_height/view.height);
            view.height=camera.environment_height;
        }
        cv::Mat img(view.height,view.width,CV_8UC3);
        cv::Mat1f depth;
        cv::Mat1b from_map;
        if (surfaces || camera.ego_vehicle) depth.create(img.size());
        auto mesh=meshView(view);
        const bool textured=surfaces && !surfaces->grids.empty();
        if (gpu && (!points->empty() || textured)) {
            TextureInput texture{};
            std::vector<const void*> grids;
            if (textured) {
                static_assert(sizeof(GridVertex)==sizeof(SurfaceVertex) &&
                              offsetof(SurfaceVertex,bgr)==offsetof(GridVertex,b));
                std::copy_n(surfaces->road_to_world.val,9,mesh.road);
                for (const auto& grid:surfaces->grids) {
                    if (grid.size()!=size_t(surfaces->width)*surfaces->height)
                        throw std::runtime_error("Invalid camera surface dimensions");
                    grids.push_back(grid.data());
                }
                const auto& road=surfaces->road;
                texture={grids.data(),int(grids.size()),surfaces->width,surfaces->height,
                         road.data,road.cols,road.rows,surfaces->reality};
                from_map.create(img.size());
            }
            if (!rasterCuda(points->data(),points->size(),mesh,textured?&texture:nullptr,
                            upload_id,img.data,depth.ptr<float>(),from_map.data))
                throw std::runtime_error("CUDA rasterization failed, try view3d_device=cpu");
        } else {
            img.setTo(cv::Scalar(16,12,12));
            if (!depth.empty()) depth.setTo(1.e30f);
            std::vector<Projected> pts;
            pts.reserve(points->size()/2);
            Projected footprint;
            for (const auto& p:*points)
                if (projectSplat(p,mesh,textured,footprint)) pts.push_back(footprint);
            if (!pts.empty()) rasterCpu(pts,img,depth);
        }
        if (surfaces || camera.ego_vehicle || perception || navigation)
            composite(view,pose,surfaces.get(),camera.ego_vehicle,from_map,img,depth,
                      perception.get(),camera.layers,texture_tiles,navigation.get(),simulation_time,
                      camera.taa ? history : nullptr,camera.vehicle.get(),
                      history ? history->wheels : VehicleMotion{}, &output);
        else cv::putText(img,"Gaussian frame "+std::to_string(pose.frame_id),{8,18},
                    cv::FONT_HERSHEY_SIMPLEX,.5,{230,230,235},1,cv::LINE_AA);
        if (camera.supersample>1)
            cv::resize(img,img,{camera.lens.width,camera.lens.height},0,0,cv::INTER_AREA);
        if (perception) paintLegend(*perception,camera.layers,img);
        if (camera.show_inset && !inset.empty()) inset.copyTo(img(cv::Rect(14,img.rows-inset.rows-26,inset.cols,inset.rows)));
        return img;
    }
    // The camera has already been transformed into the world frame.
    core::TemporalOccupancyPacket origin;
    origin.frame_id = pose.frame_id;
    return renderTemporalMap3D(*pose.snapshot, origin, view);
}
} // namespace lidar_core::nodes::view
