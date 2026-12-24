#pragma once

#include "lidar_core/messages/packet.h"
#include "surface_color.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace lidar_core::nodes::storage {

// Accumulate distinct measured cells only. The running covariance is centred
// to retain precision even far from the origin. Normals are derived on reload.
class SurfacePlane {
    float x_=0, y_=0, z_=0;
    float xx_=0, xy_=0, xz_=0, yy_=0, yz_=0, zz_=0;
    unsigned count_=0;
    std::array<signed char,3> normal_{}, refined_{};
    float spacing_=0, roughness_=0;
    int weight_=0, red_=0, green_=0, blue_=0;
    bool dirty_=true;

    void fit() {
        dirty_=false;
        normal_={};
        refined_={};
        spacing_=0;
        if (count_<6) return;
        // Choose the best-conditioned pair of axes for a least-squares plane.
        const float a=yy_*zz_-yz_*yz_, b=xx_*zz_-xz_*xz_, c=xx_*yy_-xy_*xy_;
        const float best=std::max({a,b,c});
        const float trace=xx_+yy_+zz_;
        if (best < .012f*trace*trace || best < .00004f*count_*count_) return;
        const float d=xz_*yz_-xy_*zz_, e=xy_*yz_-xz_*yy_, f=xy_*xz_-xx_*yz_;
        float x,y,z;
        if (best==a) { x=a; y=d; z=e; }
        else if (best==b) { x=d; y=b; z=f; }
        else { x=e; y=f; z=c; }
        const float norm2=x*x+y*y+z*z;
        const float error=x*(xx_*x+xy_*y+xz_*z)+y*(xy_*x+yy_*y+yz_*z)+z*(xz_*x+yz_*y+zz_*z);
        if (error>norm2*std::min(.0016f*count_,.035f*trace)) return;
        const float scale=127.f/std::sqrt(norm2);
        normal_={static_cast<signed char>(std::round(x*scale)),
                 static_cast<signed char>(std::round(y*scale)),
                 static_cast<signed char>(std::round(z*scale))};

        // Power iteration on the adjugate minimizes orthogonal plane error.
        // Its dominant eigenvector is the smallest-variance covariance axis.
        for (int step=0; step<2; ++step) {
            const float u=a*x+d*y+e*z, v=d*x+b*y+f*z, w=e*x+f*y+c*z;
            const float length=std::sqrt(u*u+v*v+w*w);
            if (!(length>0)) return;
            x=u/length; y=v/length; z=w/length;
        }
        refined_={static_cast<signed char>(std::round(127*x)),
                  static_cast<signed char>(std::round(127*y)),
                  static_cast<signed char>(std::round(127*z))};
        const float residual=x*(xx_*x+xy_*y+xz_*z)+y*(xy_*x+yy_*y+yz_*z)+z*(xz_*x+yz_*y+zz_*z);
        roughness_=std::sqrt(std::max(0.f,residual/count_));
        // For uniformly sampled rectangles, area = 12 sigma_u sigma_v.
        const float area=12.f*std::sqrt(std::max(0.f,a+b+c))/count_;
        spacing_=std::sqrt(area/count_);
    }

public:
    void add(const core::PointXYZI& p) {
        const float dx=p.x-x_, dy=p.y-y_, dz=p.z-z_;
        const float k=1.f/++count_;
        x_+=dx*k; y_+=dy*k; z_+=dz*k;
        xx_+=dx*(p.x-x_); xy_+=dx*(p.y-y_); xz_+=dx*(p.z-z_);
        yy_+=dy*(p.y-y_); yz_+=dy*(p.z-z_); zz_+=dz*(p.z-z_);
        dirty_=true;
    }

    // Replace a cell's contribution on revisits. The sum can be restored
    // exactly from rgb_tiles without serializing render-only parameters.
    void replaceColor(const SurfaceColor& old, const SurfaceColor& now) {
        weight_+=now.weight-old.weight;
        red_+=now.weight*now.r-old.weight*old.r;
        green_+=now.weight*now.g-old.weight*old.g;
        blue_+=now.weight*now.b-old.weight*old.b;
    }

    bool fitted() {
        if (dirty_) fit();
        return spacing_>0;
    }

    bool supports(const core::PointXYZI& p) {
        if (!fitted()) return false;
        const float distance = (p.x-x_)*refined_[0]+(p.y-y_)*refined_[1]+(p.z-z_)*refined_[2];
        return std::abs(distance) <= .06f*127;
    }

    void orient(core::SurfaceSplat& p) {
        if (dirty_) fit();
        p.nx=normal_[0]; p.ny=normal_[1]; p.nz=normal_[2];
    }
    void optimize(core::SurfaceSplat& p, unsigned frames, unsigned colorWeight, float thinning) {
        if (dirty_) fit();
        const float support=std::min(1.f,frames*.25f);
        const float confidence=std::min(1.f,colorWeight/32.f);
        const float evidence=.55f*support+.45f*confidence;
        if (!spacing_) {
            // Unresolved edges and isolated returns stay compact.
            p.radius*=.65f+.2f*evidence;
            p.opacity=uint8_t(125+90*evidence);
            p.normal_scale=1;
            return;
        }
        p.nx=refined_[0]; p.ny=refined_[1]; p.nz=refined_[2];
        const float quality=std::clamp(1-roughness_/.04f,0.f,1.f);
        const float sigma=std::clamp(.74f*spacing_*thinning,.055f,.17f);
        p.radius=(.3f*p.radius+.7f*sigma)*(.8f+.2f*quality);
        p.normal_scale=std::clamp(roughness_/p.radius,.12f,.5f);
        p.opacity=uint8_t(75+90*evidence+90*quality);

        // Regularize weak observations towards the weighted patch colour.
        // A compact robust kernel preserves strong chromatic edges.
        if (weight_<=int(colorWeight)) return;
        const float inv=1.f/weight_;
        const float dr=red_*inv-p.r, dg=green_*inv-p.g, db=blue_*inv-p.b;
        const float error=std::max({std::abs(dr),std::abs(dg),std::abs(db)});
        if (error>=48) return;
        const float gain=.55f*(1-confidence)*quality*(1-error/48);
        p.r=uint8_t(p.r+gain*dr+.5f);
        p.g=uint8_t(p.g+gain*dg+.5f);
        p.b=uint8_t(p.b+gain*db+.5f);
    }
};

}  // namespace lidar_core::nodes::storage
