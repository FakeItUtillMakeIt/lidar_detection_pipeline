#pragma once
#include <array>
#include <cmath>
#include <memory>
#include <vector>
#include "lidar_core/messages/surface_splat.hpp"

#ifdef __CUDACC__
#define PHOTO_HD __host__ __device__
#else
#define PHOTO_HD
#endif

namespace lidar_core::nodes::storage::photo {
using RGB = std::array<float, 3>;
using Projection = std::array<float, 12>;
using Splat = core::SurfaceSplat;
using Cloud = std::vector<Splat>;

constexpr int step = 12;
struct Ray {
    float u, v, depth;
    RGB target;
    unsigned tag = 0;
    float weight = 1;
};
struct View {
    Projection projection;
    int width, height;
    std::vector<Ray> rays;
};

struct Pixel {
    Ray ray{};
    struct Hit { unsigned id; float depth, alpha, raw = 0; };
    std::array<Hit, 4> hits;
    int count = 0;

    void insert(unsigned id, float depth, float alpha) {
        int i = count;
        while (i && hits[i-1].depth > depth) {
            if (i < 4) hits[i] = hits[i-1];
            --i;
        }
        if (i < 4) hits[i] = {id, depth, alpha};
        count = std::min(4, count+1);
    }

    // Normalize away the unknown background. The weights are also the
    // exact RGB derivatives for fixed geometry, ordering and opacity.
    PHOTO_HD bool composite() {
        float transmittance = 1;
        for (int i = 0; i < count; ++i) {
            hits[i].raw = hits[i].alpha;
            hits[i].alpha *= transmittance;
            transmittance -= hits[i].alpha;
        }
        if (transmittance > .8f) return false;
        for (int i = 0; i < count; ++i) {
            hits[i].alpha /= 1-transmittance;
        }
        return true;
    }
    PHOTO_HD RGB predict(const Splat* cloud) const {
        RGB out{};
        for (int i = 0; i < count; ++i) {
            const auto& p = cloud[hits[i].id];
            out[0] += hits[i].alpha*p.r;
            out[1] += hits[i].alpha*p.g;
            out[2] += hits[i].alpha*p.b;
        }
        return out;
    }
};

struct Ellipse {
    float u, v, z, xx, xy, yy, det, rx, ry;

    PHOTO_HD bool project(const Projection& p, const Splat& s, int width, int height) {
        z = p[8]*s.x + p[9]*s.y + p[10]*s.z + p[11];
        if (!(z >= .5f)) return false;
        float inv = 1.f/z;
        u = (p[0]*s.x + p[1]*s.y + p[2]*s.z + p[3])*inv;
        v = (p[4]*s.x + p[5]*s.y + p[6]*s.z + p[7])*inv;
        if (width && !(u >= -36 && v >= -36 && u < width+36 && v < height+36)) return false;
        // Project tangent-plane covariance J r²(I - (1-scale²) nnᵀ) Jᵀ.
        xx = yy = 1;
        xy = 0;
        float nx = 0, ny = 0;
        const float n[] = {float(s.nx),float(s.ny),float(s.nz)};
        for (int j = 0; j < 3; ++j) {
            float x = (p[j]-u*p[8+j])*s.radius/z;
            float y = (p[4+j]-v*p[8+j])*s.radius/z;
            xx += x*x;
            xy += x*y;
            yy += y*y;
            nx += n[j]*x;
            ny += n[j]*y;
        }
        float k = (1-s.normal_scale*s.normal_scale)/fmaxf(1.f,n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        xx -= k*nx*nx;
        xy -= k*nx*ny;
        yy -= k*ny*ny;
        det = xx*yy-xy*xy;
        if (!(det > 0)) return false;
        rx = fminf(36.f,2.5f*sqrtf(xx));
        ry = fminf(36.f,2.5f*sqrtf(yy));
        return true;
    }

    PHOTO_HD float alpha(const Ray& ray, const Splat& s) const {
        if (!ray.depth || fabsf(ray.depth-z) > .25f+.015f*z) return 0;
        float a = ray.u-u, b = ray.v-v;
        float d = (a*a*yy-2*a*b*xy+b*b*xx)/det;
        return d >= 0 && d <= 6.25f ? s.opacity/255.f*expf(-.5f*d) : 0.f;
    }
};

struct Gradient {
    RGB sum{}, position{}, normal{};
    float weight = 0, opacity = 0, scale = 0, error = 0;
};

PHOTO_HD inline void accumulate(float& dst, float value) {
#ifdef __CUDA_ARCH__
    atomicAdd(&dst,value);
#else
    dst += value;
#endif
}

// Negative Huber derivative through normalized front-to-back compositing.
// Reverse traversal avoids dividing by (1-alpha) at opaque foregrounds.
PHOTO_HD inline void differentiate(const Pixel& pixel, const Splat* cloud, const Projection& p,
                                   Gradient* gradients) {
    auto color = pixel.predict(cloud);
    RGB residual{};
    float error = 0;
    for (int c = 0; c < 3; ++c) {
        float diff = pixel.ray.target[c]-color[c];
        residual[c] = fmaxf(-24.f,fminf(24.f,diff));
        error += fabsf(diff)/3;
    }
    float behind = 0;
    for (int i = pixel.count-1; i >= 0; --i) {
        const auto& hit = pixel.hits[i];
        const auto& s = cloud[hit.id];
        auto& grad = gradients[hit.id];
        const float w=hit.alpha*pixel.ray.weight;
        accumulate(grad.weight,w);
        accumulate(grad.error,w*error);
        float value = 0;
        const float rgb[] = {float(s.r),float(s.g),float(s.b)};
        for (int c = 0; c < 3; ++c) {
            accumulate(grad.sum[c],w*residual[c]);
            value += (rgb[c]-color[c])*residual[c];
        }
        float adj = w*(value-behind);
        behind += hit.raw*(value-behind);
        accumulate(grad.opacity,adj);
        if (!adj || s.normal_scale >= 1) continue;
        Ellipse e;
        if (!e.project(p,s,0,0)) continue;
        // q = J^T Sigma^-1 (pixel - projected centre). Differentiate
        // through both the mean and the perspective covariance Jacobian.
        float a = pixel.ray.u-e.u, b = pixel.ray.v-e.v;
        float x = (a*e.yy-b*e.xy)/e.det, y = (b*e.xx-a*e.xy)/e.det;
        float n[] = {float(s.nx),float(s.ny),float(s.nz)}, q[3];
        float length = sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        if (length < 1) continue;
        float dot = 0;
        for (int j = 0; j < 3; ++j) {
            n[j] /= length;
            q[j] = ((p[j]-e.u*p[j+8])*x+(p[j+4]-e.v*p[j+8])*y)/e.z;
            dot += q[j]*n[j];
        }
        float k = 1-s.normal_scale*s.normal_scale, r2 = s.radius*s.radius;
        float scale = 0, depth = 0;
        for (int j = 0; j < 3; ++j) {
            float t = r2*(q[j]-k*dot*n[j]);
            scale += t*q[j];
            depth += t*p[8+j];
            accumulate(grad.normal[j],-adj*r2*k*dot*(q[j]-dot*n[j]));
        }
        accumulate(grad.scale,adj*scale);
        for (int j = 0; j < 3; ++j)
            accumulate(grad.position[j],adj*(q[j]-(q[j]*depth+p[8+j]*scale)/e.z));
    }
}

struct Batch {
    std::vector<Gradient> gradients;
    std::vector<Pixel> held;
    size_t train = 0, views = 0;
};

inline int cells(int n) { return (n+step-1)/step; }

template<class T>
inline void nearestRays(const View& view, T at) {
    const int w = cells(view.width);
    for (const auto& ray : view.rays) {
        auto& front = at(int(ray.v)/step*w+int(ray.u)/step);
        if (!front.depth || ray.depth < front.depth) front = ray;
    }
}

// Projections passed to this backend are already in world coordinates.
class CudaBackend {
    struct State;
    std::shared_ptr<State> state_;
public:
    Batch run(const Cloud& cloud, const std::vector<View>& views);
};
}  // namespace lidar_core::nodes::storage::photo
#undef PHOTO_HD
