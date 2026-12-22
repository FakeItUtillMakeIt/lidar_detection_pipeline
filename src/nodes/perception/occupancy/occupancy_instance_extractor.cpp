#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace lidar_core::nodes {
namespace {
using Grid = core::OccupancyPacket;

// Map the common occupancy labels to the pipeline's three detection classes.
// Label 5 includes both "other" and large vehicles, so require vehicle geometry.
constexpr int category[] = {-1, 0, 2, 2, 0, 0, 1, 2, 2};

struct Column {
    int type = -1, bottom = 0, top = 0;
};

class InstanceExtractor final : public core::Node {
public:
    explicit InstanceExtractor(const nlohmann::json& params)
        : Node("OccupancyInstanceExtractor"), range_(params.value("range_m", 40.f)),
          limit_(params.value("max_instances", 96)) {
        if (!(range_ > 0 && range_ <= 150) || limit_ < 1 || limit_ > 512)
            throw std::invalid_argument("invalid occupancy instance limits");
    }
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }

    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        const auto g = std::dynamic_pointer_cast<Grid>(packet);
        if (!running_ || !g || !g->gridValid() || g->classes.size() != g->cellCount() ||
            g->width > 1024 || g->height > 1024 || g->depth > 256 ||
            g->voxel_size < .05f || g->voxel_size > 1.f)
            throw std::runtime_error("invalid instance extraction input");
        const auto start = std::chrono::steady_clock::now();
        auto out = std::make_shared<core::DetectionPacket>();
        out->frame_id = g->frame_id;
        out->timestamp_ns = g->timestamp_ns;
        extract(*g, out->detections);
        const auto elapsed = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        LOG_INFO_FMT("[Instances] frame={} boxes={} extract_ms={:.2f}",
                     out->frame_id, out->detections.size(), elapsed);
        broadcast(out);
    }

private:
    void extract(const Grid& g, std::vector<core::Detection>& boxes) const {
        const float step = g.voxel_size;
        std::vector<Column> columns(g.width*g.height);
        std::vector<int> seeds;
        // A single stray voxel must not bridge two vehicles in BEV.
        for (int i=0; i<g.width*g.height; ++i) {
            const auto* labels = g.classes.data() + i*g.depth;
            std::array<int,3> counts{};
            for (int z=0; z<g.depth; ++z) {
                const auto c = labels[z];
                if (c && c<=8) ++counts[category[c]];
            }
            const int type = std::max_element(counts.begin(), counts.end()) - counts.begin();
            if (counts[type] < 2) continue;
            auto& col = columns[i];
            col.type = type;
            col.bottom = g.depth;
            for (int z=0; z<g.depth; ++z) {
                if (labels[z] <= 8 && category[labels[z]] == type) {
                    col.bottom = std::min(col.bottom,z);
                    col.top = z;
                }
            }
            seeds.push_back(i);
        }
        std::vector<int> queue;
        std::vector<cv::Point2f> footprint;
        for (int seed : seeds) {
            const int type = columns[seed].type;
            if (type < 0) continue;
            queue.assign(1,seed);
            columns[seed].type = -1;
            footprint.clear();
            int low = g.depth, high = 0;
            for (size_t n=0; n<queue.size(); ++n) {
                const int i = queue[n], x = i/g.height, y = i%g.height;
                const auto& col = columns[i];
                low = std::min(low,col.bottom);
                high = std::max(high,col.top);
                footprint.emplace_back(x+.5f,y+.5f);
                auto visit = [&](int j) {
                    auto& other = columns[j];
                    if (other.type != type || other.bottom > col.top || other.top < col.bottom) return;
                    other.type = -1;
                    queue.push_back(j);
                };
                if (x) visit(i-g.height);
                if (x+1<g.width) visit(i+g.height);
                if (y) visit(i-1);
                if (y+1<g.height) visit(i+1);
            }
            const float area = footprint.size()*step*step;
            if (area < (type==0 ? 2.f : .12f)) continue;
            const auto rect = cv::minAreaRect(footprint);
            core::Detection box{};
            box.frame_id = g.frame_id;
            box.class_id = type;
            box.x = g.origin_x + rect.center.x*step;
            box.y = g.origin_y + rect.center.y*step;
            if (std::hypot(box.x,box.y)>range_ ||
                (std::abs(box.x)<2.35f && std::abs(box.y)<1.05f)) continue;
            box.z = g.origin_z + (low+high+1)*.5f*step;
            box.h = (high-low+1)*step;
            box.rt = rect.angle*float(CV_PI/180);
            // minAreaRect encloses centres. Include the projected voxel extent.
            const float pad = std::abs(std::cos(box.rt)) + std::abs(std::sin(box.rt));
            box.w = (rect.size.width+pad)*step;
            box.l = (rect.size.height+pad)*step;
            if (box.w < box.l) {
                std::swap(box.w,box.l);
                box.rt += float(CV_PI/2);
            }
            box.rt = std::remainder(box.rt,float(CV_PI));
            if (type==0 && (box.w<1.8f || box.w>14 || box.l<1 || box.l>4.2f ||
                            box.h<.75f || box.h>4.8f)) continue;
            if (type==1 && (box.w>1.8f || box.l>1.4f || box.h<.9f || box.h>2.8f)) continue;
            if (type==2 && (box.w>3.6f || box.l>1.8f || box.h<.6f || box.h>2.8f)) continue;
            // Footprint fill is a geometric score, not a model probability.
            box.score = std::min(1.f, area/(box.w*box.l));
            if (box.score >= .35f) boxes.push_back(box);
        }
        auto distance = [](const auto& b) { return b.x*b.x+b.y*b.y; };
        std::stable_sort(boxes.begin(),boxes.end(),[&](const auto& a,const auto& b) {
            return distance(a)<distance(b);
        });
        if (boxes.size()>size_t(limit_)) boxes.resize(limit_);
    }
    float range_;
    int limit_;
};
view::Register<InstanceExtractor> registration("occupancy_instance_extractor");
}
} // namespace lidar_core::nodes
