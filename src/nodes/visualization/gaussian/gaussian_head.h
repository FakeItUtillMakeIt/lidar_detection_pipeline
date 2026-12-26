#pragma once
#include "splat.h"
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <fstream>

namespace lidar_core::nodes::view {
// Fixed-size, CPU inference only. Model output never enters measured geometry.
class GaussianHead {
    template<int I,int O> struct Layer {
        float weight[O][I]{},bias[O]{};
        void read(const nlohmann::json& data) {
            const auto& w=data.at("weight");
            const auto& b=data.at("bias");
            auto number=[](const nlohmann::json& v) {
                float f=v.get<float>();
                if (!(std::abs(f)<100)) throw std::invalid_argument("Bad Gaussian coefficient");
                return f;
            };
            if (w.size()!=O || b.size()!=O) throw std::invalid_argument("Bad Gaussian output shape");
            for (int j=0;j<O;++j) {
                if (w.at(j).size()!=I) throw std::invalid_argument("Bad Gaussian input shape");
                bias[j]=number(b.at(j));
                for (int k=0;k<I;++k) weight[j][k]=number(w.at(j).at(k));
            }
        }
        std::array<float,O> operator()(const float* in) const {
            std::array<float,O> out;
            for (int j=0;j<O;++j) {
                float v=bias[j];
                for (int k=0;k<I;++k) v+=weight[j][k]*in[k];
                out[j]=v;
            }
            return out;
        }
    };
    Layer<12,16> fc;
    Layer<16,3> head;
public:
    explicit GaussianHead(const nlohmann::json& model) {
        if (model.at("format")!="rv-gs-12-16-3-v1" || model.at("layers").size()!=2)
            throw std::invalid_argument("Unsupported Gaussian model");
        fc.read(model.at("layers").at(0));
        head.read(model.at("layers").at(1));
    }
    std::array<float,3> predict(const float* x) const {
        auto h=fc(x);
        for (float& v:h) v=std::max(0.f,v);
        auto y=head(h.data());
        return {1.f/(1+std::exp(-y[0])),.4f+1.4f/(1+std::exp(-y[1])),.15f*std::tanh(y[2])};
    }
    void apply(Splat& p,const float* x,cv::Vec3f toward_camera,bool ground) const {
        auto v=predict(x);
        // Retain a geometric prior. Bound the displacement and keep the road on its plane.
        p.opacity=cv::saturate_cast<uchar>(p.opacity*.28f+v[0]*180.f);
        p.radius=std::clamp(p.radius*(.5f+.5f*v[1]),.025f,.205f);
        if (!ground) {
            auto shift=toward_camera*(v[2]*v[0]);
            p.x-=shift[0]; p.y-=shift[1]; p.z-=shift[2];
        }
    }
};
}  // namespace lidar_core::nodes::view
