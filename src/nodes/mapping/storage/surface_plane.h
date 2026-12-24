#pragma once

#include "lidar_core/messages/packet.h"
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
    std::array<signed char,3> normal_{};

    void fit() {
        normal_={};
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
    }

public:
    void add(const core::PointXYZI& p) {
        const float dx=p.x-x_, dy=p.y-y_, dz=p.z-z_;
        const float k=1.f/++count_;
        x_+=dx*k; y_+=dy*k; z_+=dz*k;
        xx_+=dx*(p.x-x_); xy_+=dx*(p.y-y_); xz_+=dx*(p.z-z_);
        yy_+=dy*(p.y-y_); yz_+=dy*(p.z-z_); zz_+=dz*(p.z-z_);
        if (count_>=6) fit();
    }

    void orient(core::SurfaceSplat& p) const {
        p.nx=normal_[0]; p.ny=normal_[1]; p.nz=normal_[2];
    }
};

}  // namespace lidar_core::nodes::storage
