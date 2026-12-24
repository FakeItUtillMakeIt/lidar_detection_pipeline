#pragma once
#include "camera_surface.h"
#include "gaussian_packet.h"
#include <algorithm>
#include <deque>

namespace lidar_core::nodes::view {

// A degree-one real spherical harmonic is a linear function of the
// unit viewing direction. Absorb basis constants into the coefficients.
struct DirectionalFit {
    cv::Vec3f mean{}, direction{};
    cv::Matx33f cross=cv::Matx33f::zeros();
    float spread=0;
    int count=0;

    void observe(cv::Vec3f ray,cv::Vec3b bgr) {
        cv::Vec3f rgb(bgr[2],bgr[1],bgr[0]);
        const auto dc=rgb-mean, dr=ray-direction;
        if (count && dc.dot(dc)>3*45*45) return;
        ++count;
        mean+=dc*(1.f/count);
        direction+=dr*(1.f/count);
        // Online centred cross-covariance for a regularized gradient step.
        spread+=dr.dot(ray-direction);
        for (int c=0;c<3;++c)
            for (int j=0;j<3;++j) cross(c,j)+=dc[c]*(ray[j]-direction[j]);
    }

    void finish(Splat& point) const {
        point.r=cv::saturate_cast<uchar>(mean[0]);
        point.g=cv::saturate_cast<uchar>(mean[1]);
        point.b=cv::saturate_cast<uchar>(mean[2]);
        point.dense_support=uchar(count);
        if (count<3 || spread<.002f) return;
        for (int j=0;j<3;++j) {
            point.mean_direction[j]=cv::saturate_cast<signed char>(127*direction[j]);
            for (int c=0;c<3;++c)
                point.sh[3*c+j]=cv::saturate_cast<signed char>(cross(c,j)/(spread+.08f));
        }
    }
};

// This transient layer never enters measured tiles, occupancy or planning.
class DenseSplats {
    struct Sample { float z; cv::Vec3b bgr; };
    struct Camera {
        cv::Matx34f projection;
        cv::Vec3f eye;
        std::vector<Sample> samples;
    };
    using Frame=std::vector<Camera>;
    std::deque<Frame> history_;
    int width_=0,height_=0;
    uint64_t last_=0;
    core::PoseSource source_{};
    cv::Vec3f centre_{};

    static cv::Vec3f unit(cv::Vec3f p) {
        return p*(1.f/std::sqrt(std::max(1.e-12f,p.dot(p))));
    }

    void addHistory(size_t k,cv::Vec3f world,DirectionalFit& fit) const {
        for (const auto& frame : history_) {
            const auto& cam=frame[k];
            const auto uv=cam.projection*cv::Vec4f(world[0],world[1],world[2],1);
            if (!(uv[2]>1)) continue;
            float x=(uv[0]/uv[2]+.5f)*.25f,y=(uv[1]/uv[2]+.5f)*.25f;
            if (!(x>=0 && y>=0 && x<width_ && y<height_)) continue;
            const auto& s=cam.samples[int(y)*width_+int(x)];
            if (s.z>0 && std::abs(s.z-uv[2])<.12f+.012f*uv[2])
                fit.observe(unit(cam.eye-world),s.bgr);
        }
    }

public:
    Points build(const CameraSurfaces& surface,const std::vector<core::CameraColorObservation>& cams,
                 const std::vector<core::PointXYZI>& lidar,const core::EgoPosePacket& pose,
                 const std::vector<core::Detection>& boxes,int budget,int limit) {
        const int w=surface.width,h=surface.height;
        if (!pose.valid || pose.degraded || cams.empty() || cams.size()!=surface.grids.size() ||
            w<4 || h<4 || budget<=0) {
            history_.clear();
            return {};
        }
        const auto& t=pose.transform;
        cv::Vec3f origin(t[3],t[7],t[11]);
        if (pose.reset_map || pose.frame_id!=last_+1 || pose.source!=source_ ||
            width_!=w || height_!=h || (!history_.empty() && history_.front().size()!=cams.size()) ||
            cv::norm(origin-centre_)>5) history_.clear();
        width_=w; height_=h; last_=pose.frame_id; source_=pose.source;
        bool save=limit && (history_.empty() || cv::norm(origin-centre_)>.45 || last_%4==0);
        cv::Matx33f inv(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]);
        const auto shift=-(inv*origin);
        cv::Matx44f local=cv::Matx44f::eye();
        for (int j=0;j<3;++j) {
            for (int i=0;i<3;++i) local(j,i)=inv(j,i);
            local(j,3)=shift[j];
        }
        struct Mask { float x,y,z,c,s,w,l,h; };
        std::vector<Mask> masks;
        for (const auto& b:boxes)
            masks.push_back({b.x,b.y,b.z,std::cos(b.rt),std::sin(b.rt),
                             b.w*.5f+.25f,b.l*.5f+.25f,b.h*.5f+.25f});
        auto blocked=[&](const cv::Vec3f& q) {
            for (const auto& m:masks) {
                float a=q[0]-m.x,b=q[1]-m.y;
                if (std::abs(q[2]-m.z)<m.h && std::abs(m.c*a+m.s*b)<m.w &&
                    std::abs(m.c*b-m.s*a)<m.l) return true;
            }
            return false;
        };
        Frame frame(cams.size());
        std::vector<Points> parts(cams.size());
        cv::parallel_for_(cv::Range(0,int(cams.size())),[&](const cv::Range& range) {
            for (int k=range.start;k<range.end;++k) {
                auto& cam=frame[k];
                cam.projection=cv::Matx34f(cams[k].projection.data())*local;
                const auto& p=cam.projection;
                cam.eye=-(p.get_minor<3,3>(0,0).inv()*cv::Vec3f(p(0,3),p(1,3),p(2,3)));
                const auto& grid=surface.grids[k];
                if (save) {
                    cam.samples.resize(grid.size());
                    for (size_t i=0;i<grid.size();++i)
                        cam.samples[i]={grid[i].camera_z,grid[i].bgr};
                }
                // Closest observed return in each 32x32 source-pixel cell.
                const int stride=(w+7)/8;
                std::vector<float> measured(stride*((h+7)/8),INFINITY);
                for (const auto& q:lidar) {
                    float u,v,z;
                    if (core::projectLidarPoint(cams[k].projection,q.x,q.y,q.z,u,v,z) &&
                        u>=0 && v>=0 && u<4*w && v<4*h && z>1) {
                        auto& depth=measured[int(v)/32*stride+int(u)/32];
                        depth=std::min(depth,z);
                    }
                }
                auto& points=parts[k];
                points.reserve(budget/cams.size());
                for (int y=1;y<h-1;y+=2) for (int x=1;x<w-1;x+=2) {
                    int i=y*w+x;
                    const auto& v=grid[i];
                    float z=v.camera_z;
                    if (!(z>1.5f && z<34)) continue;
                    auto q=inv*(v.world-origin);
                    if (std::abs(q[0])<2.35f && std::abs(q[1])<1.05f) continue;
                    const float measuredZ=measured[y/8*stride+x/8];
                    const bool ground=std::abs(q[2]-surface.plane.dot(cv::Vec3f(q[0],q[1],1)))<.08f;
                    const bool supported=std::abs(z-measuredZ)<.35f+.045f*z;
                    if (!supported && (!ground || z>26 || measuredZ+.4f<z)) continue;
                    // Double the linear sampling rate in unmeasured road gaps
                    // and at colour edges, without bridging depth boundaries.
                    const auto dc=cv::Vec3f(grid[i+1].bgr)-cv::Vec3f(grid[i-1].bgr);
                    if (supported && dc.dot(dc)<900 && ((x&2) || (y&2))) continue;
                    if (blocked(q)) continue;
                    // Prefer the uniformly sampled metric road atlas at close range.
                    if (ground && !surface.road.empty() && q[0]>-8 && q[0]<14 &&
                        std::abs(q[1])<5) {
                        int u=int((q[0]+8)/.03f), v=int((q[1]+5)/.03f);
                        if (u<surface.road.cols && v<surface.road.rows && surface.road(v,u)[3]) continue;
                    }
                    auto close=[&](int j){return std::abs(grid[j].camera_z-z)<.06f*z;};
                    if (!close(i-1)||!close(i+1)||!close(i-w)||!close(i+w)) continue;
                    auto dx=grid[i+1].world-grid[i-1].world;
                    auto dy=grid[i+w].world-grid[i-w].world;
                    auto n=unit(dx.cross(dy));
                    if (n.dot(n)<.9f) continue;
                    float radius=std::clamp(.65f*std::sqrt(std::max(dx.dot(dx),dy.dot(dy))),.035f,.19f);
                    Splat point{v.world[0],v.world[1],v.world[2],radius,0,0,0};
                    point.nx=std::lround(127*n[0]); point.ny=std::lround(127*n[1]);
                    point.nz=std::lround(127*n[2]); point.normal_scale=.18f;
                    DirectionalFit fit;
                    fit.observe(unit(cam.eye-v.world),v.bgr);
                    addHistory(k,v.world,fit);
                    point.opacity=uchar(std::min(235,(supported?155:115)+18*fit.count));
                    fit.finish(point);
                    points.push_back(point);
                }
            }
        },3);
        if (save) {
            centre_=origin;
            history_.push_back(std::move(frame));
            while (history_.size()>size_t(limit)) history_.pop_front();
        }
        // The road atlas contains only depth-checked, age-limited camera
        // observations. Seed the near-field blind spot on the fitted plane.
        if (!surface.road.empty()) {
            auto& road=parts.emplace_back();
            const auto& t=surface.road_to_world;
            cv::Vec3f n=unit(cv::Vec3f(t(0,0),t(1,0),t(2,0)).cross(
                             cv::Vec3f(t(0,1),t(1,1),t(2,1))));
            for (int y=2;y<surface.road.rows;y+=4) for (int x=2;x<surface.road.cols;x+=4) {
                const auto& c=surface.road(y,x);
                if (!c[3]) continue;
                auto p=t*cv::Vec3f(x,y,1);
                cv::Vec3f world(p[0],p[1],p[2]);
                if (blocked(inv*(world-origin))) continue;
                Splat s{p[0],p[1],p[2],.09f,c[2],c[1],c[0]};
                s.nx=std::lround(127*n[0]); s.ny=std::lround(127*n[1]);
                s.nz=std::lround(127*n[2]); s.normal_scale=.14f;
                s.dense_support=1;
                s.opacity=205;
                road.push_back(s);
            }
        }
        size_t count=0;
        for (const auto& part:parts) count+=part.size();
        Points result;
        result.reserve(std::min(count,size_t(budget)));
        size_t index=0;
        for (const auto& part:parts) for (const auto& point:part) {
            if (count<=size_t(budget) || index*budget/count!=(index+1)*budget/count)
                result.push_back(point);
            ++index;
        }
        return result;
    }
};
}  // namespace lidar_core::nodes::view
