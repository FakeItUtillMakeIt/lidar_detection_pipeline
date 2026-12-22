#include "depth_alignment.h"
#include "nodes/visualization/gaussian/camera_surface.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace lidar_core::nodes::view {
namespace {
struct Sample { float disparity, inverse_z; };

// As in free_view_depth.py, estimate 1/Z = scale * disparity + offset.
// Reject outliers iteratively before applying the spatial residual correction.
bool fit(const cv::Mat1f& anchors, const cv::Mat1f& prediction,
         cv::Mat1f& inv, cv::Mat1f& weight, bool occupancy_geometry, uint8_t& scale_only) {
    cv::resize(prediction,inv,anchors.size());
    std::vector<Sample> pairs;
    for (int i=0;i<anchors.rows*anchors.cols;++i)
        if (anchors(i)>0) pairs.push_back({inv(i),1.f/anchors(i)});

    double scale=0,offset=0;
    std::vector<float> errors;
    for (int k=0;k<4;++k) {
        if (pairs.size()<32) return false;
        double sx=0,sy=0,xx=0,xy=0;
        for (const auto& p:pairs) {
            sx+=p.disparity; sy+=p.inverse_z;
            xx+=double(p.disparity)*p.disparity;
            xy+=double(p.disparity)*p.inverse_z;
        }
        const double n=pairs.size(), det=n*xx-sx*sx;
        if (!(det>1e-12*n*xx)) return false;
        scale=(n*xy-sx*sy)/det;
        offset=(sy-scale*sx)/n;
        if (!std::isfinite(scale) || !std::isfinite(offset)) return false;
        if (!(scale>0)) {
            if (!occupancy_geometry) return false;
            // Coarse occupancy surfaces in side views can give an unphysical
            // negative slope. Constrain the offset to zero and require support.
            std::vector<float> ratios;
            for (const auto& p:pairs)
                if (p.disparity>1.e-6f) ratios.push_back(p.inverse_z/p.disparity);
            if (ratios.size()<32) return false;
            // Find the scale supported by the most samples. Each sample
            // admits [0.75 * ratio, 1.25 * ratio] for a 25% relative error.
            std::sort(ratios.begin(),ratios.end());
            size_t first=0, best=0;
            for (size_t last=0;last<ratios.size();++last) {
                const float low=.75f*ratios[last];
                while (1.25f*ratios[first]<low) ++first;
                if (last-first+1>best) {
                    best=last-first+1;
                    scale=std::clamp(ratios[(first+last)/2],low,1.25f*ratios[first]);
                }
            }
            if (best<32 || best*4<pairs.size()) return false;
            offset=0;
            scale_only=1;
            break;
        }
        if (k==3) break;
        auto error=[&](Sample p){return std::abs(scale*p.disparity+offset-p.inverse_z);};
        errors.clear();
        for (auto p:pairs) errors.push_back(error(p));
        auto mid=errors.begin()+errors.size()/2;
        std::nth_element(errors.begin(),mid,errors.end());
        const float limit=std::max(.003f,3*(*mid));
        pairs.erase(std::remove_if(pairs.begin(),pairs.end(),
                     [&](Sample p){return error(p)>=limit;}),pairs.end());
    }

    cv::Mat1f residual(anchors.size(),0.f);
    weight=cv::Mat1f::zeros(anchors.size());
    for (int i=0;i<inv.rows*inv.cols;++i) {
        inv(i)=scale*inv(i)+offset;
        if (anchors(i)>0 && std::abs(anchors(i)*inv(i)-1)<.25f) {
            weight(i)=1;
            residual(i)=1/anchors(i)-inv(i);
        }
    }
    cv::GaussianBlur(weight,weight,{11,11},2);
    cv::GaussianBlur(residual,residual,{11,11},2);
    for (int i=0;i<inv.rows*inv.cols;++i)
        inv(i)+=residual(i)/std::max(weight(i),.001f);
    return cv::checkRange(inv);
}

void insertDepth(cv::Mat1f& grid,int x,int y,float z) {
    if (x>=grid.cols || y>=grid.rows) return;
    auto& value=grid(y,x);
    if (!value || value>z) value=z;
}

void alignCamera(const core::CameraColorObservation& cam,
                 const std::vector<core::PointXYZI>& cloud, const cv::Mat1f& prediction,
                 cv::Mat1w surface, Points& points,float radius,float sensor_height,
                 bool occupancy_geometry, uint8_t& scale_only) {
    if (!cv::checkRange(prediction)) return;
    const cv::Matx34f p(cam.projection.data());
    cv::Matx33f inverse;
    if (!cv::invert(p.get_minor<3,3>(0,0),inverse)) return;
    const cv::Vec3f translation(p(0,3),p(1,3),p(2,3));
    // One projection pass feeds both the texture grid and the sparser point map.
    constexpr int stride=10;
    cv::Mat1f fine(surface.size(),0.f), coarse(cam.height/stride,cam.width/stride,0.f);
    for (const auto& point:cloud) {
        if (isVehicleReturn(point.x,point.y,point.z,sensor_height)) continue;
        float u,v,z;
        if (!core::projectLidarPoint(cam.projection,point.x,point.y,point.z,u,v,z) ||
            !(z>1 && z<60 && u>=0 && v>=0 && u<cam.width && v<cam.height)) continue;
        // Use mid-range road and obstacle surfaces for the 40 cm grid.
        // High cells around the skyline may project onto sky pixels.
        if (occupancy_geometry && (z<2.5f || z>25.f || point.z>1.0f)) continue;
        insertDepth(fine,int(u)/4,int(v)/4,z);
        insertDepth(coarse,int(u)/stride,int(v)/stride,z);
    }
    cv::Mat1f inv,weight,filtered;
    if (!fit(fine,prediction,inv,weight,occupancy_geometry,scale_only)) return;
    cv::bilateralFilter(inv,filtered,7,.008,2.);
    for (int i=0;i<surface.rows*surface.cols;++i)
        surface(i)=cvRound(100.f/std::clamp(filtered(i),1/90.f,1/1.5f));

    if (!fit(coarse,prediction,inv,weight,occupancy_geometry,scale_only)) return;
    cv::Mat1f lo,hi;
    cv::erode(inv,lo,cv::Mat());
    cv::dilate(inv,hi,cv::Mat());
    points.reserve(coarse.total()/2);
    for (int i=0;i<inv.rows*inv.cols;++i) {
        const float d=inv(i);
        // Keep only locally supported, unoccupied samples away from depth edges.
        if (!(weight(i)>.02f && !coarse(i) && hi(i)-lo(i)<.13f*d && d>1/45.f && d<.5f))
            continue;
        const int x=i%inv.cols*stride+stride/2, y=i/inv.cols*stride+stride/2;
        const float z=1/d;
        const auto local=inverse*(cv::Vec3f(x*z,y*z,z)-translation);
        const auto* rgb=cam.rgb+3*(size_t(y)*cam.width+x);
        points.push_back({local[0],local[1],local[2],radius,rgb[0],rgb[1],rgb[2]});
    }
}
} // namespace

DepthFrame alignDepth(const std::vector<core::CameraColorObservation>& cameras,
                      const std::vector<core::PointXYZI>& cloud,
                      const cv::Mat1f& predictions,float radius,float sensor_height,
                      bool occupancy_geometry) {
    DepthFrame result;
    if (cameras.empty() || predictions.empty() || predictions.rows%cameras.size()) return result;
    const int n=int(cameras.size()), rows=predictions.rows/n;
    const int w=cameras.front().width,h=cameras.front().height;
    if (w<10 || h<10) return result;
    result.surface_cm=cv::Mat1w::zeros(n*(h/4),w/4);
    std::vector<Points> samples(n);
    std::vector<uint8_t> scale_only(n);
    cv::parallel_for_(cv::Range(0,n),[&](const cv::Range& range) {
        for (int i=range.start;i<range.end;++i) {
            if (cameras[i].width!=w || cameras[i].height!=h || !cameras[i].rgb) continue;
            alignCamera(cameras[i],cloud,predictions.rowRange(i*rows,(i+1)*rows),
                        result.surface_cm.rowRange(i*(h/4),(i+1)*(h/4)),
                        samples[i],radius,sensor_height,occupancy_geometry,scale_only[i]);
        }
    });
    size_t count=0;
    for (const auto& points:samples) count+=points.size();
    result.supplement.reserve(count+cloud.size());
    for (int i=0;i<n;++i) {
        if (cv::countNonZero(result.surface_cm.rowRange(i*(h/4),(i+1)*(h/4)))) ++result.fitted;
        result.scale_only+=scale_only[i];
        result.supplement.insert(result.supplement.end(),samples[i].begin(),samples[i].end());
    }
    return result;
}
} // namespace lidar_core::nodes::view
