#include "camera_surface.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace lidar_core::nodes::view {
void CameraSurfaces::setOccluders(const core::Transform4f& pose,
                                  const std::vector<core::Detection>& boxes) {
    occluders.clear();
    for (const auto& b : boxes) {
        if (b.track_id < 0 || !(b.w > 0 && b.l > 0 && b.h > 0) ||
            !std::isfinite(b.x+b.y+b.z+b.w+b.l+b.h+b.rt)) continue;
        const float c = std::cos(b.rt), s = std::sin(b.rt);
        auto& object = occluders.emplace_back();
        object.box = b;
        auto& corners = object.corners;
        for (int i = 0; i < 8; ++i) {
            const float dx = (i&1 ? .5f : -.5f)*b.w, dy = (i&2 ? .5f : -.5f)*b.l;
            auto& p = corners[i];
            core::transformPoint(pose, b.x+c*dx-s*dy, b.y+s*dx+c*dy, b.z+(i&4 ? .5f : -.5f)*b.h,
                                 p[0],p[1],p[2]);
        }
    }
}


namespace {

// Fit z = ax + by + c near the wheel tracks. Suppress curbs and obstacles.
cv::Vec3f roadPlane(const std::vector<core::PointXYZI>& cloud, float height) {
    cv::Vec3f plane(0,0,-height);
    for (float tolerance : {.36f,.14f,.08f}) {
        cv::Matx33f normal = cv::Matx33f::zeros();
        cv::Vec3f rhs(0,0,0);
        for (const auto& p:cloud) {
            const cv::Vec3f v(p.x,p.y,1);
            if (!(std::abs(p.x)<14 && std::abs(p.y)<3 &&
                  std::abs(v.dot(plane)-p.z)<tolerance)) continue;
            normal += v*v.t();
            rhs += v*p.z;
        }
        cv::Vec3f fit;
        if (normal(2,2)<64 || !cv::solve(normal,rhs,fit,cv::DECOMP_CHOLESKY) ||
            std::abs(fit[2]+height)>.3f || std::hypot(fit[0],fit[1])>.12f) break;
        plane=fit;
    }
    return plane;
}

// Without monocular depth, interpolate inverse Z between nearby LiDAR rings.
// Do not bridge a large depth step between foreground and background.
cv::Mat1f lidarDepth(const core::CameraColorObservation& cam,
                     const std::vector<core::PointXYZI>& cloud, cv::Size size, float height) {
    cv::Mat1f inv(size,0.f);
    for (const auto& p:cloud) {
        if (isVehicleReturn(p.x,p.y,p.z,height)) continue;
        float u,v,z;
        if (!core::projectLidarPoint(cam.projection,p.x,p.y,p.z,u,v,z) ||
            !(z>1.5f && u>=0 && v>=0 && u<size.width*4 && v<size.height*4)) continue;
        auto& sample=inv(int(v/4),int(u/4));
        sample=std::max(sample,1/z);
    }
    auto bridge=[](float* row,int n,int step,int gap) {
        int last=-1;
        for (int i=0;i<n;++i) {
            const float b=row[i*step];
            if (!b) continue;
            if (last>=0 && i-last<=gap) {
                const float a=row[last*step];
                if (std::abs(a-b)<.25f*std::max(a,b))
                    for (int k=last+1;k<i;++k) row[k*step]=a+(b-a)*(k-last)/(i-last);
            }
            last=i;
        }
    };
    for (int y=0;y<inv.rows;++y) bridge(inv.ptr<float>(y),inv.cols,1,10);
    for (int x=0;x<inv.cols;++x) bridge(inv.ptr<float>()+x,inv.rows,inv.cols,18);
    cv::medianBlur(inv,inv,5);
    return inv;
}
// A guide-aware correction on the texture grid, independent of planning depth.
// Reject a return at the wrong depth even if its colour matches.
void refineEdges(cv::Mat1f& inv,const cv::Mat1f& anchors,const cv::Mat3b& rgb) {
    const int w=inv.cols;
    for (int y=1;y<inv.rows-1;++y) for (int x=1;x<w-1;++x) {
        float& d=inv(y,x);
        if (!(d>.026f)) continue;
        float sum=0, weight=0;
        const auto c=rgb(y,x);
        for (int j=y-1;j<=y+1;++j) for (int i=x-1;i<=x+1;++i) {
            const float z=anchors(j,i);
            if (z<=0 || std::abs(z*d-1)>.09f) continue;
            const auto b=rgb(j,i);
            const int delta=std::abs(c[0]-b[0])+std::abs(c[1]-b[1])+std::abs(c[2]-b[2]);
            if (delta>90) continue;
            const float k=(i==x && j==y ? 4.f : 1.f)/(1.f+.002f*delta*delta);
            sum+=k/z; weight+=k;
        }
        if (weight>0) d=(d*1.5f+sum)/(1.5f+weight);
    }
}
} // namespace

CameraSurfaces buildSurfaces(const std::vector<core::CameraColorObservation>& cameras,
        const std::vector<core::PointXYZI>& cloud, const core::Transform4f& pose,
        const cv::Mat& depth_cm, float sensor_height, bool reality,int version) {
    if (cameras.empty()) return {};
    const int w=cameras.front().width/4,h=cameras.front().height/4;
    if (w<2 || h<2) return {};
    CameraSurfaces out;
    out.width=w; out.height=h; out.reality=reality; out.layered=version>=12;
    const auto plane=roadPlane(cloud,sensor_height);
    out.plane=plane;
    const cv::Vec3f normal(-plane[0],-plane[1],1);
    const bool dense=depth_cm.type()==CV_16UC1 && depth_cm.cols==w &&
                     size_t(depth_cm.rows)==h*cameras.size();
    // Each camera writes one preallocated slot. Preserve manifest order,
    // including when a camera fails calibration and is skipped.
    out.grids.resize(cameras.size());
    auto buildCamera = [&](size_t i) {
        const auto& cam=cameras[i];
        if (!cam.rgb || cam.width/4!=w || cam.height/4!=h) return;
        const cv::Matx34f p(cam.projection.data());
        cv::Matx33f inverse;
        if (!cv::invert(p.get_minor<3,3>(0,0),inverse)) return;
        const cv::Vec3f origin=-(inverse*cv::Vec3f(p(0,3),p(1,3),p(2,3)));
        cv::Mat1f inv;
        if (dense && cv::countNonZero(depth_cm.rowRange(i*h,(i+1)*h))) {
            auto layer=depth_cm.rowRange(i*h,(i+1)*h);
            cv::divide(100.,layer,inv,CV_32F);
            inv.setTo(0,layer==0);
        } else inv=lidarDepth(cam,cloud,{w,h},sensor_height);
        cv::Mat rgb(cam.height,cam.width,CV_8UC3,const_cast<uint8_t*>(cam.rgb)), reduced;
        cv::resize(rgb(cv::Rect(0,0,w*4,h*4)),reduced,{w,h},0,0,cv::INTER_AREA);
        cv::Mat1f anchors;
        if (version>=11) {
            // Direct z-buffered LiDAR samples. Do not smooth across an image edge.
            anchors=cv::Mat1f(h,w,0.f);
            for (const auto& q:cloud) {
                float u,v,z;
                if (isVehicleReturn(q.x,q.y,q.z,sensor_height) ||
                    !core::projectLidarPoint(cam.projection,q.x,q.y,q.z,u,v,z) ||
                    !(z>1.5f && z<38 && u>=0 && u<4*w && v>=0 && v<4*h)) continue;
                auto& a=anchors(int(v)/4,int(u)/4);
                if (!a || z<a) a=z;
            }
            refineEdges(inv,anchors,reduced);
        }
        auto& grid=out.grids[i];
        grid.resize(size_t(w)*h);
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const auto ray=inverse*cv::Vec3f(4*x+1.5f,4*y+1.5f,1);
            const float slope=ray.dot(normal);
            const float ground=slope<-.01f ? (plane[2]-origin.dot(normal))/slope : 0.f;
            float z=inv(y,x)>0 ? 1/inv(y,x) : 0;
            // Regularize the road where estimated depth agrees with the ground.
            const bool nearRoad=ground>1 && ground<32 && (!z || z>.87f*ground);
            const bool blocked=version>=11 && anchors(y,x)>0 && anchors(y,x)<ground*.92f;
            const bool road=nearRoad && !blocked &&
                (version<11 || !z || z<ground*1.18f || ground<9);
            if (road) z=ground;
            if (!reality && !z && y<h/2) z=65;
            // Compress remote depth beyond the map to limit sky/horizon tearing.
            if (z>35.f) z=35.f+25.f*(1.f-std::exp((35.f-z)/25.f));
            if (!(z>1 && z<=100)) continue;
            const auto local=origin+ray*z;
            auto& vertex=grid[y*w+x];
            auto& world=vertex.world;
            core::transformPoint(pose,local[0],local[1],local[2],world[0],world[1],world[2]);
            vertex.camera_z=z;
            if (out.layered)
                vertex.kind=road ? SurfaceVertex::Ground :
                    z>35 ? SurfaceVertex::Distant : SurfaceVertex::Smooth;
            const auto color=reduced.at<cv::Vec3b>(y,x);
            vertex.bgr={color[2],color[1],color[0]};
        }
        if (out.layered) {
            for (int y=1;y<h-1;++y) for (int x=1;x<w-1;++x) {
                const int j=y*w+x;
                auto& v=grid[j];
                if (v.kind!=SurfaceVertex::Smooth) continue;
                const auto discontinuity=[&](int step) {
                    const float a=grid[j-step].camera_z,b=grid[j+step].camera_z;
                    return std::abs(a+b-2*v.camera_z)>.12f+.033f*v.camera_z;
                };
                if (discontinuity(1) || discontinuity(w)) v.kind=SurfaceVertex::Discontinuity;
            }
        }
    };
    cv::parallel_for_(cv::Range(0,int(cameras.size())), [&](const cv::Range& r) {
        for (int i=r.start;i<r.end;++i) buildCamera(i);
    }, 3);
    out.grids.erase(std::remove_if(out.grids.begin(),out.grids.end(),
                                   [](const auto& grid){ return grid.empty(); }),out.grids.end());
    return out;
}

void BackgroundMemory::update(CameraSurfaces& out,const core::EgoPosePacket& pose,
                              const std::vector<core::Detection>& boxes) {
    out.keyframes.clear();
    out.background.clear();
    if (!pose.reset_map && pose.valid && !pose.degraded && pose.frame_id==last_.frame_id+1 &&
        last_.valid && last_.source==pose.source && pose.timestamp_ns>last_.timestamp_ns &&
        pose.timestamp_ns-last_.timestamp_ns<=750000000)
    {
        if (!out.reality) out.background=std::move(previous_);
    }
    else history_.clear();
    if (!out.reality) history_.clear();
    previous_.clear();
    last_=pose;
    if (!pose.valid || pose.degraded) return;

    const auto& t=pose.transform;
    struct Mask { float x,y,z,c,s,w,l,h; };
    std::vector<Mask> masks;
    for (const auto& b:boxes)
        masks.push_back({b.x,b.y,b.z,std::cos(b.rt),std::sin(b.rt),
                         b.w*.5f+.4f,b.l*.5f+.4f,b.h*.5f+.4f});
    auto tracked=[&](const SurfaceVertex& v) {
        const auto q=v.world-cv::Vec3f(t[3],t[7],t[11]);
        const float u=t[0]*q[0]+t[4]*q[1]+t[8]*q[2];
        const float w=t[1]*q[0]+t[5]*q[1]+t[9]*q[2];
        const float z=t[2]*q[0]+t[6]*q[1]+t[10]*q[2];
        for (const auto& b:masks) {
            const float x=u-b.x,y=w-b.y;
            if (std::abs(z-b.z)<b.h && std::abs(b.c*x+b.s*y)<b.w &&
                std::abs(b.c*y-b.s*x)<b.l) return true;
        }
        return false;
    };
    // Three previous frames, capped both by age and sample count. The current
    // track mask is tested in the compositor, after projection into the new view.
    while (!history_.empty() && pose.timestamp_ns-history_.front().first>450000000)
        history_.pop_front();
    for (auto i=history_.rbegin();i!=history_.rend();++i) out.keyframes.push_back(i->second);
    auto& bg=out.background;
    bg.erase(std::remove_if(bg.begin(),bg.end(),tracked),bg.end());
    const int w=out.width,h=out.height;
    previous_.reserve(size_t(w)*h*out.grids.size()/9);
    for (const auto& grid:out.grids) {
        for (int y=1;y<h-1;y+=3) for (int x=1;x<w-1;x+=3) {
            const int i=y*w+x;
            const auto& v=grid[i];
            if (!(v.camera_z>2 && v.camera_z<35)) continue;
            auto close=[&](int j){return std::abs(grid[j].camera_z-v.camera_z)<.035f*v.camera_z;};
            if (close(i-1) && close(i+1) && close(i-w) && close(i+w) && !tracked(v))
                previous_.push_back(v);
        }
    }
    if (out.reality && !previous_.empty()) {
        // Keep a fixed budget even if the input image size grows.
        if (previous_.size()>65000) {
            const size_t n=previous_.size();
            for (size_t j=0;j<65000;++j) previous_[j]=previous_[j*n/65000];
            previous_.resize(65000);
        }
        history_.emplace_back(pose.timestamp_ns,std::make_shared<Surface>(std::move(previous_)));
        while (history_.size()>3) history_.pop_front();
    }
}

// Sample a local road texture in metres. Blend camera borders and reuse earlier
// observations in the blind spot, with a per-texel age limit.
void RoadMemory::update(CameraSurfaces& out,const core::Transform4f& pose,
                        const std::vector<core::CameraColorObservation>& cameras,
                        uint64_t frame,int history) {
    constexpr float step=.03f;
    constexpr int w=734,h=334;
    if (out.grids.empty() || out.grids.size()!=cameras.size()) return;
    const auto& plane=out.plane;
    const cv::Matx44f t(pose.data());
    const cv::Matx43f local(step,0,-8, 0,step,-5,
        plane[0]*step,plane[1]*step,plane[2]-8*plane[0]-5*plane[1], 0,0,1);
    const auto world=t*local;
    cv::Mat4f sums(h,w,cv::Vec4f::all(0));
    // Split by output row so overlapping cameras still accumulate in
    // the same order without locks or floating-point reductions.
    cv::parallel_for_(cv::Range(0,h), [&](const cv::Range& rows) {
        for (size_t k=0;k<cameras.size();++k) {
            const auto& grid=out.grids[k];
            const auto homography=cv::Matx34f(cameras[k].projection.data())*local;
            for (int y=rows.start;y<rows.end;++y) for (int x=0;x<w;++x) {
                const auto p=homography*cv::Vec3f(x,y,1);
                if (p[2]<1) continue;
                const float u=p[0]/(4*p[2]),v=p[1]/(4*p[2]);
                if (!(u>=0 && u<out.width && v>=0 && v<out.height)) continue;
                const auto& s=grid[int(v)*out.width+int(u)];
                if (std::abs(s.camera_z-p[2])>.025f*p[2]) continue;
                const float edge=std::min({u,out.width-u,v,out.height-v});
                const float weight=std::min(edge/45.f,1.f);
                const auto& cam=cameras[k];
                const auto* rgb=cam.rgb+3*(int(v*4)*cam.width+int(u*4));
                sums(y,x)+=cv::Vec4f(rgb[2],rgb[1],rgb[0],1)*weight;
            }
        }
    }, 4);
    cv::Mat4f cache(h,w,cv::Vec4f::all(0));
    if (!previous_.empty() && frame>last_ && frame-last_<uint64_t(history)) {
        const auto warp=from_world_*world;
        cv::warpPerspective(previous_,cache,warp,{w,h},cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
    }
    from_world_=cv::Matx34f(1/step,0,0,8/step, 0,1/step,0,5/step, 0,0,0,1)*t.inv();
    out.road.create(h,w);
    out.road_to_world=world;
    for (int i=0;i<w*h;++i) {
        const auto& s=sums(i);
        auto& c=cache(i);
        c[3]-=float(frame-last_);
        if (s[3]>0) {
            const float alpha=c[3]>0 ? std::min(1.f,s[3]*2) : 1.f;
            for (int j=0;j<3;++j) c[j]+=alpha*(s[j]/s[3]-c[j]);
            c[3]=history;
        }
        if (c[3]<=0) c=cv::Vec4f::all(0);
        out.road(i)={cv::saturate_cast<uchar>(c[0]),cv::saturate_cast<uchar>(c[1]),
                     cv::saturate_cast<uchar>(c[2]),uchar(c[3]>0)};
    }
    previous_=cache;
    last_=frame;
}

} // namespace lidar_core::nodes::view
