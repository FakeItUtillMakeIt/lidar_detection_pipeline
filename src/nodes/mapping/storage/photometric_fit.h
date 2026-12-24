#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <deque>
#include <unordered_map>
#include <vector>

#include "photo_tiles.h"
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/messages/packet.h"
#include "lidar_core/messages/temporal_map_types.hpp"

namespace lidar_core::nodes::storage::photo {
// Compose camera projection with the inverse rigid LiDAR pose.
inline Projection worldProjection(const Projection& p, const core::Transform4f& pose) {
    Projection out{};
    for (int i = 0; i < 12; i += 4) {
        out[i+3] = p[i+3];
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) out[i+j] += p[i+k]*pose[4*j+k];
            out[i+3] -= out[i+j]*pose[4*j+3];
        }
    }
    return out;
}

inline void rasterize(const View& view, const Cloud& cloud, std::vector<Pixel>& pixels) {
    const int w = cells(view.width), h = cells(view.height);
    pixels.assign(size_t(w)*h, Pixel{});
    nearestRays(view, [&](int i) -> Ray& { return pixels[i].ray; });
    for (unsigned id = 0; id < cloud.size(); ++id) {
        Ellipse e;
        if (!e.project(view.projection,cloud[id],view.width,view.height)) continue;
        for (int y = std::max(0,int(e.v-e.ry)/step); y <= std::min(h-1,int(e.v+e.ry)/step); ++y)
            for (int x = std::max(0,int(e.u-e.rx)/step); x <= std::min(w-1,int(e.u+e.rx)/step); ++x) {
                auto& pixel = pixels[y*w+x];
                float a = e.alpha(pixel.ray,cloud[id]);
                if (a > 0) pixel.insert(id,e.z,a);
            }
    }
}

struct Result {
    Corrections delta;
    size_t views = 0, train = 0, held = 0, history = 0;
    bool gpu = false;
    double ms = 0;
    double baseline = 0, before = 0, after = 0;
};

inline Batch cpuBatch(const Cloud& cloud, const std::vector<View>& views) {
    Batch result;
    result.gradients.resize(cloud.size());
    auto& held = result.held;
    std::vector<Pixel> pixels;
    for (const auto& view : views) {
        rasterize(view,cloud,pixels);
        const size_t start = result.train + held.size();
        const int width = (view.width+step-1)/step;
        for (size_t j = 0; j < pixels.size(); ++j) {
            auto& pixel = pixels[j];
            if (!pixel.composite()) continue;
            if ((j%width + j/width) % 4 == 0) {
                held.push_back(pixel);
                continue;
            }
            ++result.train;
            differentiate(pixel,cloud.data(),view.projection,result.gradients.data());
        }
        result.views += result.train + held.size() > start;
    }
    return result;
}

// Each past keyframe contributes one camera per update. Rotate the camera
// index over the lifetime of a keyframe to bound projection work.
class Keyframes {
    std::deque<std::vector<View>> frames_;
    core::Transform4f last_{};
    uint64_t stamp_=0;
public:
    std::vector<View> select(uint64_t scan,const core::EgoPosePacket& pose) const {
        for (int j : {3,7,11})
            if (std::abs(last_[j]-pose.transform[j])>5) return {};
        std::vector<View> selected;
        for (size_t i=0; i<frames_.size(); ++i) {
            const auto& frame=frames_[i];
            selected.push_back(frame[(scan+2*i)%frame.size()]);
            const float weight=.6f*std::pow(.75f,float(frames_.size()-1-i));
            for (auto& ray : selected.back().rays) ray.weight=weight;
        }
        return selected;
    }
    void observe(const std::vector<View>& views,const core::EgoPosePacket& pose,
                 uint64_t scan,int limit) {
        if (!limit || views.empty()) return;
        float dist=0;
        for (int j : {3,7,11}) {
            const float dx=last_[j]-pose.transform[j];
            dist+=dx*dx;
        }
        if (dist>25) frames_.clear();
        if (stamp_ && dist<.36f && scan-stamp_<4) return;
        std::vector<View> frame;
        for (const auto& v : views) {
            View copy{worldProjection(v.projection,pose.transform),v.width,v.height,{}};
            for (auto ray : v.rays) {
                if ((int(ray.u)/step+int(ray.v)/step)%4==0) continue;
                copy.rays.push_back(ray);
            }
            if (!copy.rays.empty()) frame.push_back(std::move(copy));
        }
        if (frame.empty()) return;
        last_=pose.transform;
        stamp_=scan;
        frames_.push_back(std::move(frame));
        while (frames_.size()>size_t(limit)) frames_.pop_front();
    }
};

inline Result fit(Cloud cloud, std::vector<View> views, const core::Transform4f& pose,
                  const Anchors& anchors, std::shared_ptr<CudaBackend> gpu = nullptr,
                  std::vector<View> history = {}) {
    const auto start = std::chrono::steady_clock::now();
    unsigned tags = 0;
    for (auto& view : views) {
        view.projection = worldProjection(view.projection,pose);
        for (auto& ray : view.rays) ray.tag = tags++;
    }
    Result result;
    Batch batch, reference;
    auto heldViews=views;
    for (auto& v : heldViews)
        v.rays.erase(std::remove_if(v.rays.begin(),v.rays.end(),[](const Ray& ray) {
            return (int(ray.u)/step+int(ray.v)/step)%4 != 0;
        }),v.rays.end());
    for (auto& old : history) views.push_back(std::move(old));
    auto evaluate = [&](bool useGpu) {
        batch = useGpu ? gpu->run(cloud,views) : cpuBatch(cloud,views);
        // Rerender unmodified anchors on exactly the same held-out rays.
        // Training samples never participate in this pass.
        reference = useGpu ? gpu->run(anchors.raw,heldViews) : cpuBatch(anchors.raw,heldViews);
        result.gpu = useGpu;
    };
    if (gpu) {
        try {
            evaluate(true);
        } catch (const std::exception& e) {
            LOG_WARN_FMT("[PhotoFit] CUDA unavailable, using CPU: {}",e.what());
        }
    }
    if (!result.gpu) evaluate(false);
    result.views = batch.views;
    result.history = history.size();
    result.train = batch.train;
    auto error = [](const Pixel& pixel, const Cloud& samples) {
        auto rgb = pixel.predict(samples.data());
        float e = 0;
        for (int c=0;c<3;++c) e+=std::abs(rgb[c]-pixel.ray.target[c]);
        return e/3;
    };
    std::vector<float> baseline(tags,-1);
    for (const auto& pixel : reference.held) baseline[pixel.ray.tag]=error(pixel,anchors.raw);
    for (const auto& pixel : batch.held) {
        float ref=baseline[pixel.ray.tag];
        if (ref<0) continue;
        ++result.held;
        result.baseline+=ref;
        result.before+=error(pixel,cloud);
    }
    const size_t count=anchors.raw.size();
    for (size_t i=0;i<anchors.parents.size();++i) {
        const auto& child=batch.gradients[count+i];
        auto& g=batch.gradients[anchors.parents[i]];
        g.sum=add(g.sum,child.sum);
        g.position=add(g.position,child.position);
        g.normal=add(g.normal,child.normal);
        g.weight+=child.weight;
        g.error+=child.error;
        g.opacity+=child.opacity;
        g.scale+=child.scale;
    }
    for (size_t i=0;i<count;++i) {
        const auto& g=batch.gradients[i];
        if (g.weight<.25f) continue;
        const auto& base=anchors.raw[i];
        auto& s=cloud[i];
        RGB prior{float(s.r-base.r),float(s.g-base.g),float(s.b-base.b)};
        auto change=refine(base,g,prior);
        if (change.rgb!=RGB{} || change.opacity || length(change.shift)>0 || change.scale)
            result.delta.emplace(key(base),change);
        applyColor(s,add(change.rgb,mul(prior,-1)));
    }
    // This in-step diagnostic freezes visibility; the next frame is the
    // independent evaluation of all parameter and topology updates.
    for (size_t i=0;i<anchors.parents.size();++i) {
        const auto& parent=cloud[anchors.parents[i]];
        auto& child=cloud[count+i];
        child.r=parent.r; child.g=parent.g; child.b=parent.b;
    }
    for (const auto& pixel : batch.held)
        if (baseline[pixel.ray.tag]>=0) result.after+=error(pixel,cloud);
    if (result.held) {
        result.baseline/=result.held;
        result.before/=result.held;
        result.after/=result.held;
    }
    result.ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return result;
}

class OnlineFit {
    Keyframes keys_;
    Cloud previous_;
    Anchors anchors_;
    std::future<Result> job_;
    Tiles tiles_;
    std::shared_ptr<CudaBackend> backend_ = std::make_shared<CudaBackend>();
    uint64_t submitted_ = 0;
public:
    void update(Cloud& current, std::vector<View> views, const core::EgoPosePacket& pose,
                uint64_t scan, bool gpu, size_t budget, int limit) {
        if (pose.reset_map || pose.degraded) {
            keys_={};
            previous_.clear();
            tiles_={};
            submitted_ = 0;
        }
        if (job_.valid() && job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            auto r = job_.get();
            if (gpu && !r.gpu) backend_.reset();
            if (submitted_ && scan-submitted_ <= 3) {
                tiles_.merge(r.delta,submitted_);
                LOG_INFO_FMT("[PhotoFit] scan={} views={} train={} held={} before={:.4f} after={:.4f} corrected={} baseline={:.4f} backend={} fit_ms={:.3f} historical_views={}",
                             submitted_,r.views,r.train,r.held,r.before,r.after,r.delta.size(),r.baseline,
                             r.gpu ? "cuda" : "cpu",r.ms,r.history);
            }
        }
        if (pose.degraded) return;
        if (scan-submitted_ > 3) tiles_={};
        auto history = job_.valid() ? std::vector<View>{} : keys_.select(scan,pose);
        keys_.observe(views,pose,scan,limit);
        if (!job_.valid() && !previous_.empty() && !views.empty()) {
            submitted_ = scan;
            job_ = std::async(std::launch::async,fit,std::move(previous_),std::move(views),
                              pose.transform,std::move(anchors_),gpu ? backend_ : nullptr,std::move(history));
        }
        auto stats=tiles_.apply(current,anchors_,budget,scan);
        LOG_INFO_FMT("[PhotoMap] scan={} applied={} opacity={} shape={} split={} pruned={} tiles={} total={}",
                     scan,stats.colored,stats.opacity,stats.shape,stats.splits,stats.pruned,tiles_.size(),current.size());
        previous_ = current;
    }
};
}  // namespace lidar_core::nodes::storage::photo
