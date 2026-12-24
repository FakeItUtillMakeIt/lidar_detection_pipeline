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

namespace {
// A plane projects to an affine inverse-depth field. Fit in centred pixel
// coordinates, rejecting mixed silhouettes and poorly constrained scan lines.
struct Patch {
    int n=0, object=-1;
    float x0=INFINITY, y0=INFINITY, x1=0, y1=0, low=INFINITY, high=-INFINITY;
    float u=0,v=0,d=0,xx=0,yy=0,xy=0,xd=0,yd=0,dd=0;

    void add(float x,float y,float depth,float height,int id) {
        if (n && object!=id) { object=-2; return; }
        object=id;
        x0=std::min(x0,x); x1=std::max(x1,x);
        y0=std::min(y0,y); y1=std::max(y1,y);
        low=std::min(low,height); high=std::max(high,height);
        const float du=x-u,dv=y-v,di=1/depth-d;
        ++n;
        u+=du/n; v+=dv/n; d+=di/n;
        xx+=du*(x-u); xy+=du*(y-v); yy+=dv*(y-v);
        xd+=du*(1/depth-d); yd+=dv*(1/depth-d); dd+=di*(1/depth-d);
    }

    size_t fit(cv::Mat1w layer) const {
        const bool vehicle=object>=0;
        if (object==-2 || n<(vehicle?6:10) || high-low<(vehicle?.25f:.75f) ||
            (!vehicle && high<.2f) || x1-x0<4 || y1-y0<4) return 0;
        const float det=xx*yy-xy*xy;
        if (det<=.015f*(xx+yy)*(xx+yy)) return 0;
        const float a=(xd*yy-yd*xy)/det, b=(yd*xx-xd*xy)/det;
        const float tolerance=(vehicle?.12f:.08f)*d*d;
        if (dd-a*xd-b*yd>n*tolerance*tolerance) return 0;
        size_t changed=0;
        for (int y=int(y0);y<=int(y1);++y) for (int x=int(x0);x<=int(x1);++x) {
            auto& z=layer(y,x);
            const float inv=d+a*(x+.5f-u)+b*(y+.5f-v);
            if (!z || inv<=0) continue;
            const float delta=100/inv-z;
            const float limit=vehicle ? 12+.055f*z : 15+.09f*z;
            if (std::abs(delta)>=limit) continue;
            const float margin=std::min({x+.5f-x0,x1-x-.5f,y+.5f-y0,y1-y-.5f});
            const float weight=.8f*std::clamp((margin+1)/3,0.f,1.f)*(1-std::abs(delta)/limit);
            const int step=cvRound(delta*weight);
            if (step) { z=cv::saturate_cast<uint16_t>(z+step); ++changed; }
        }
        return changed;
    }
};
} // namespace

SurfaceStats constrainSurfaces(cv::Mat1w& depth,
                               const std::vector<core::CameraColorObservation>& cameras,
                               const std::vector<core::PointXYZI>& cloud,
                               const std::vector<core::Detection>& boxes,float height) {
    SurfaceStats stats;
    if (depth.empty() || cameras.empty() || depth.rows%int(cameras.size())) return stats;
    struct Anchor { core::PointXYZI p; int id; };
    std::vector<Anchor> anchors;
    anchors.reserve(cloud.size()/2);
    for (const auto& p:cloud) {
        if (p.z>.25f-height && p.z<10 && p.x*p.x+p.y*p.y<40*40 &&
            !isVehicleReturn(p.x,p.y,p.z,height)) anchors.push_back({p,-1});
    }
    for (size_t i=0;i<boxes.size();++i) {
        const auto& box=boxes[i];
        const float c=std::cos(box.rt),s=std::sin(box.rt);
        for (auto& anchor:anchors) {
            const auto& p=anchor.p;
            const float x=p.x-box.x,y=p.y-box.y;
            if (std::abs(p.z-box.z)<=box.h*.5f && std::abs(c*x+s*y)<=box.w*.5f &&
                std::abs(c*y-s*x)<=box.l*.5f)
                anchor.id=box.class_id==0 && anchor.id==-1 ? int(i) : -2;
        }
    }
    constexpr int side=24;
    const int w=depth.cols,h=depth.rows/int(cameras.size()),stride=(w+side-1)/side;
    std::vector<Patch> patches(stride*((h+side-1)/side));
    for (size_t k=0;k<cameras.size();++k) {
        const auto& cam=cameras[k];
        if (cam.width/4!=w || cam.height/4!=h) continue;
        std::fill(patches.begin(),patches.end(),Patch{});
        for (const auto& anchor:anchors) {
            const auto& p=anchor.p;
            float u,v,z;
            if (!core::projectLidarPoint(cam.projection,p.x,p.y,p.z,u,v,z) ||
                !(z>2 && z<35 && u>=0 && v>=0 && u<4*w && v<4*h)) continue;
            patches[int(v)/(4*side)*stride+int(u)/(4*side)].add(u/4,v/4,z,p.z,anchor.id);
        }
        cv::Mat1w layer=depth.rowRange(int(k)*h,int(k+1)*h);
        for (const auto& patch:patches) {
            auto& count=patch.object>=0 ? stats.vehicle : stats.wall;
            count+=patch.fit(layer);
        }
    }
    return stats;
}

size_t DepthHistory::refine(cv::Mat1w& depth,
                            const std::vector<core::CameraColorObservation>& cameras,
                            const core::PointCloudPacket& cloud, const core::EgoPosePacket& pose,
                            const std::vector<core::Detection>& tracks, float sensor_height) {
    const auto& t=pose.transform;
    const bool continuous=!pose.reset_map && cloud.frame_id==last_+1 && cloud.timestamp_ns>stamp_ &&
                          cloud.timestamp_ns-stamp_<=750000000;
    last_=cloud.frame_id;
    stamp_=cloud.timestamp_ns;
    struct Mask { float x,y,z,c,s,w,l,h; };
    std::vector<Mask> masks;
    for (const auto& b:tracks)
        masks.push_back({b.x,b.y,b.z,std::cos(b.rt),std::sin(b.rt),
                         b.w*.5f+.25f,b.l*.5f+.25f,b.h*.5f+.25f});
    auto moving=[&](const auto& p) {
        for (const auto& b:masks) {
            const float x=p.x-b.x,y=p.y-b.y;
            if (std::abs(p.z-b.z)<b.h && std::abs(b.c*x+b.s*y)<b.w &&
                std::abs(b.c*y-b.s*x)<b.l) return true;
        }
        return false;
    };
    size_t corrected=0;
    if (continuous && !world_.empty() && !depth.empty() && !cameras.empty() &&
        depth.rows%int(cameras.size())==0) {
        const int w=depth.cols,h=depth.rows/int(cameras.size());
        // Inverse rigid transform into the current scan. Reject both the old
        // and new object footprints so a passing vehicle cannot inherit a wall.
        for (auto& p:world_) {
            const float x=p.x-t[3], y=p.y-t[7], z=p.z-t[11];
            p={t[0]*x+t[4]*y+t[8]*z,t[1]*x+t[5]*y+t[9]*z,t[2]*x+t[6]*y+t[10]*z,0};
        }
        world_.erase(std::remove_if(world_.begin(),world_.end(),moving),world_.end());
        cv::Mat1f prior(h,w);
        cv::Mat1f correction(h,w),weight(h,w);
        for (size_t k=0;k<cameras.size();++k) {
            const auto& cam=cameras[k];
            if (cam.width/4!=w || cam.height/4!=h) continue;
            cv::Mat1w layer=depth.rowRange(int(k)*h,int(k+1)*h);
            prior.setTo(0);
            for (const auto& p:world_) {
                float u,v,z;
                if (core::projectLidarPoint(cam.projection,p.x,p.y,p.z,u,v,z) &&
                    z>2 && z<35 && u>=0 && v>=0 && u<4*w && v<4*h)
                    insertDepth(prior,int(u)/4,int(v)/4,z);
            }
            correction.setTo(0);
            weight.setTo(0);
            for (int i=0;i<h*w;++i) {
                const float z=prior(i);
                if (!z) continue;
                const float error=100*z-layer(i);
                if (std::abs(error)>10+8*z) continue;
                // Spread a weak correction only along the same depth surface.
                constexpr float kernel[]={.0545f,.2442f,.4026f,.2442f,.0545f};
                const int x=i%w, y=i/w;
                for (int dy=-2;dy<=2;++dy) for (int dx=-2;dx<=2;++dx) {
                    if (x+dx<0 || x+dx>=w || y+dy<0 || y+dy>=h) continue;
                    const int j=i+dy*w+dx;
                    if (std::abs(layer(i)-layer(j))>5+3*z) continue;
                    const float k=kernel[dx+2]*kernel[dy+2];
                    correction(j)+=k*error;
                    weight(j)+=k;
                }
            }
            for (int i=0;i<h*w;++i) {
                if (weight(i)<.025f || !layer(i)) continue;
                const float delta=correction(i)/(.18f+weight(i));
                if (std::abs(delta)>.04f*layer(i)) continue;
                const int step=cvRound(delta);
                if (step) {
                    layer(i)=cv::saturate_cast<uint16_t>(layer(i)+step);
                    ++corrected;
                }
            }
        }
    }
    world_.clear();
    for (auto p:cloud.points) {
        if (!(p.z>.25f-sensor_height && p.z<8 && p.x*p.x+p.y*p.y<40*40) ||
            isVehicleReturn(p.x,p.y,p.z,sensor_height) || moving(p)) continue;
        core::transformPoint(t,p.x,p.y,p.z,p.x,p.y,p.z);
        world_.push_back(p);
    }
    return corrected;
}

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
