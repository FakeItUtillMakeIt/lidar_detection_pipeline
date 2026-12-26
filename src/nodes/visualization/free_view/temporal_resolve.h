#pragma once
#include "raster.h"
#include "vehicle_asset.h"
#include <opencv2/core.hpp>

namespace lidar_core::nodes::view {
// Per output stream. History is captured before overlays, sharpening and ego.
struct TemporalResolve {
    VehicleMotion wheels;
    MeshView old{};
    cv::Mat3b rgb;
    cv::Mat1f z;
    uint64_t id=0;
    int source=-1;
    void resolve(const MeshView& view, cv::Mat& color, const cv::Mat1f& depth,
                 const cv::Mat1f& mask, uint64_t frame, int src) {
        using V=cv::Vec3f;
        const V movement=V(view.eye)-V(old.eye);
        if (!rgb.empty() && rgb.size()==color.size() && frame>=id && frame-id<=1 &&
            src==source && movement.dot(movement)<9 &&
            V(view.axes+6).dot(V(old.axes+6))>.97f && old.focal>0 && view.focal>0) {
            const cv::Matx33f prev(old.axes);
            const V t=prev*movement;
            const V dx=(prev*V(view.axes))*(1/view.focal);
            const V dy=(prev*V(view.axes+3))*(-1/view.focal);
            const float cx=(color.cols-1)*.5f,cy=(color.rows-1)*.5f;
            const V first=prev*V(view.axes+6)-dx*cx-dy*cy;
            cv::parallel_for_(cv::Range(0,color.rows),[&](cv::Range range) {
                for (int y=range.start;y<range.end;++y) {
                    auto* row=color.ptr<cv::Vec3b>(y);
                    V ray=first+dy*y;
                    for (int x=0;x<color.cols;++x,ray+=dx) {
                        const float d=depth(y,x);
                        if (!(d>1 && d<60) || (!mask.empty() && mask(y,x)<1.e20f)) continue;
                        const V p=t+ray*d;
                        if (p[2]<1) continue;
                        const float s=old.focal/p[2];
                        const int u=cvRound(cx+s*p[0]),v=cvRound(cy-s*p[1]);
                        if (unsigned(u)>=unsigned(z.cols) || unsigned(v)>=unsigned(z.rows) ||
                            std::abs(z(v,u)-p[2])>.07f+.012f*d) continue;
                        const V diff=V(rgb(v,u))-V(row[x]);
                        // Soft colour rejection, including untracked motion and lighting changes.
                        float w=.40f*std::max(0.f,1-diff.dot(diff)/3800.f);
                        if (w>0) row[x]=V(row[x])+diff*w;
                    }
                }
            },4);
        }
        color.copyTo(rgb);
        depth.copyTo(z);
        if (!mask.empty()) z.setTo(1.e30f,mask<1.e20f);
        old=view;
        id=frame;
        source=src;
    }
};
}  // namespace lidar_core::nodes::view
