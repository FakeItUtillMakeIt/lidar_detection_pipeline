#include "nodes/registry/configured_node.h"
#include "3rd_party/log_mgr/log_mgr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>

namespace lidar_core::nodes {
namespace {
using Grid = core::OccupancyPacket;
using Cloud = core::PointCloudPacket;
using Producer = Grid::Producer;

bool obstacle(uint8_t c) {
    return (c >= 1 && c <= 8) || (c >= 13 && c <= 19 && c != 17);
}

bool ego(float x, float y) {
    return std::abs(x) < 2.35f && std::abs(y) < 1.05f;
}

int bin(float v, float origin, float step) {
    return static_cast<int>(std::floor((v - origin) / step));
}

// Sample the eight 20 cm subcells of a 40 cm voxel in metric coordinates.
// Require an absolute majority of one obstacle class, including at grid boundaries.
uint8_t completion(const Grid& s, float x, float y, float z) {
    const float offset = s.voxel_size * .5f;
    const int sx = bin(x - offset, s.origin_x, s.voxel_size);
    const int sy = bin(y - offset, s.origin_y, s.voxel_size);
    const int sz = bin(z - offset, s.origin_z, s.voxel_size);
    if (sx < 0 || sy < 0 || sz < 0 || sx+1 >= s.width || sy+1 >= s.height || sz+1 >= s.depth)
        return 0;
    int counts[20]{};
    for (int i = sx; i <= sx+1; ++i)
        for (int j = sy; j <= sy+1; ++j)
            for (int k = sz; k <= sz+1; ++k) {
                const auto cls = s.classes[s.cellIndex(i,j,k)];
                if (obstacle(cls) && ++counts[cls] >= 5) return cls;
            }
    return 0;
}

// Track the lowest continuous surface outwards in 3-degree sectors. The
// height prior initializes each sector, not every tile on a sloping road.
class Ground {
    static constexpr int sectors = 120, ranges = 80;
    std::vector<float> heights_ = std::vector<float>(sectors*ranges, INFINITY);

public:
    static int index(float x, float y) {
        const int sector = std::clamp(int(std::atan2(y,x)*(sectors/6.2831853f)+sectors/2),0,sectors-1);
        const int range = std::min(int(std::sqrt(x*x+y*y)),ranges-1);
        return sector*ranges+range;
    }
    void observe(int index, float z) {
        heights_[index] = std::min(heights_[index], z);
    }
    void fit(float height) {
        for (int sector=0; sector<sectors; ++sector) {
            float ground = -height;
            int prev = 0;
            for (int r=0; r<ranges; ++r) {
                auto& z = heights_[sector*ranges+r];
                // Bridge gaps between laser rings, limiting rise across occlusions.
                const float limit = .05f + .09f*std::min(r-prev, 7);
                if (std::abs(z-ground) <= limit) {
                    ground = z;
                    prev = r;
                }
                z = ground;
            }
        }
    }
    float operator[](int index) const { return heights_[index]; }
};

struct Evidence {
    uint8_t hits = 0, rays = 0;
    bool near_hit = false;
};

struct Stats {
    int hits = 0, added = 0, cleared = 0, ssc_labels = 0, ssc_added = 0;
};

struct Measurements {
    Ground ground;
    std::vector<Evidence> cells;
    double ray_ms = 0;
};

class Fusion final : public core::Node {
public:
    explicit Fusion(const nlohmann::json& p)
        : Node("OccupancyFusion"), require_ssc_(p.value("require_sscrs", false)),
          overlap_(p.value("overlap_sscrs", false)),
          height_(p.value("sensor_height_m", 1.84f)),
          clearance_(p.value("ground_clearance_m", .25f)),
          free_rays_(p.value("min_free_rays", 4)),
          weak_(p.value("vision_threshold", .65f)) {
        if (overlap_ && !require_ssc_) throw std::invalid_argument("overlap requires SSC-RS");
        if (!(height_ > 0 && height_ < 5 && clearance_ > 0 && clearance_ < height_ &&
              free_rays_ >= 2 && free_rays_ <= 255 && weak_ > 0 && weak_ < 1))
            throw std::invalid_argument("invalid occupancy fusion parameters");
    }

    bool start() override { running_ = true; return true; }
    void stop() override {
        running_ = false;
        pending_ = {};
        cloud_.reset();
        vision_.reset();
        ssc_.reset();
    }

    // Serial mode commits on the direct cloud. In overlap mode the cloud
    // starts one CPU job, then the matching SSC-RS result commits the frame.
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (!running_ || !packet || !packet->timestamp_ns)
            throw std::runtime_error("fusion requires a timestamped packet");
        auto cloud = std::dynamic_pointer_cast<Cloud>(packet);
        if (auto grid = std::dynamic_pointer_cast<Grid>(packet)) {
            if (!grid->gridValid() || grid->classes.size() != grid->cellCount())
                throw std::runtime_error("invalid fusion grid");
            if (grid->producer == Producer::FlashOccLidarTime && !vision_ &&
                grid->confidence.size() == grid->cellCount() && grid->voxel_size == .4f &&
                std::abs(grid->origin_x) < 100 && std::abs(grid->origin_y) < 100 &&
                std::abs(grid->origin_z) < 10) {
                vision_ = grid;
            } else if (grid->producer == Producer::SscRs && require_ssc_ && !ssc_ &&
                       grid->voxel_size == Grid::kVoxelSize && grid->width == Grid::kWidth &&
                       grid->height == Grid::kHeight && grid->depth == Grid::kDepth &&
                       grid->origin_x == Grid::kOriginX && grid->origin_y == Grid::kOriginY &&
                       grid->origin_z == Grid::kOriginZ) {
                if (overlap_ && !cloud_) throw std::runtime_error("SSC-RS arrived before cloud");
                ssc_ = grid;
            } else {
                throw std::runtime_error("unexpected, duplicate or unaligned fusion grid");
            }
            if (!overlap_ || !ssc_) return;
            cloud = std::move(cloud_);
        } else if (overlap_) {
            if (!cloud || cloud_ || !vision_ || vision_->frame_id != cloud->frame_id ||
                vision_->timestamp_ns != cloud->timestamp_ns)
                throw std::runtime_error("missing, duplicate or mistimed cloud before SSC-RS");
            cloud_ = cloud;
            pending_ = std::async(std::launch::async, [this, vision=vision_, cloud] {
                return measure(*vision, *cloud);
            });
            return;
        }
        auto vision = std::move(vision_);
        auto ssc = std::move(ssc_);
        auto matches = [&](const auto& g) {
            return g && cloud && cloud->frame_id == g->frame_id && cloud->timestamp_ns == g->timestamp_ns;
        };
        if (!matches(vision) || (require_ssc_ && !matches(ssc)))
            throw std::runtime_error("missing or mistimed fusion input for frame " + std::to_string(packet->frame_id));
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto data = overlap_ ? pending_.get() : measure(*vision, *cloud);
        const Stats stats = fuse(*vision, data, ssc.get());
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        LOG_INFO_FMT("[Fusion] frame={} hits={} added={} cleared={} ssc_labels={} ssc_added={} fusion_ms={:.2f} ray_ms={:.2f}",
                     packet->frame_id, stats.hits, stats.added, stats.cleared, stats.ssc_labels, stats.ssc_added, ms, data.ray_ms);
        vision->dispatch_time=cloud->dispatch_time;
        broadcast(vision);
    }

private:
    Measurements measure(const Grid& g, const Cloud& cloud) const {
        const auto start = std::chrono::steady_clock::now();
        const float step = g.voxel_size;
        Measurements data;
        auto& ground = data.ground;
        auto& cells = data.cells;
        cells.resize(g.cellCount());
        auto inside = [&](int x, int y) { return x>=0 && x<g.width && y>=0 && y<g.height; };
        struct Return { core::PointXYZI p; int sector_bin; };
        std::vector<Return> returns;
        returns.reserve(cloud.points.size());
        for (const auto& p : cloud.points) {
            if (!(std::abs(p.x)<150 && std::abs(p.y)<150 && std::abs(p.z)<30) || ego(p.x,p.y)) continue;
            const int index = Ground::index(p.x,p.y);
            returns.push_back({p,index});
            if (p.z > -height_-2.f) ground.observe(index,p.z);
        }
        if (returns.empty()) throw std::runtime_error("fusion received no valid LiDAR returns");
        ground.fit(height_);
        for (const auto& [p,index] : returns) {
            const int x = bin(p.x,g.origin_x,step), y = bin(p.y,g.origin_y,step);
            const int z = bin(p.z,g.origin_z,step);
            if (inside(x,y) && z>=0 && z<g.depth && p.z > ground[index]+clearance_) {
                auto& hits = cells[g.cellIndex(x,y,z)].hits;
                if (hits < 255) ++hits;
            }
            // One sample per dominant-axis voxel. Stop two steps before the return.
            const float length = std::max({std::abs(p.x),std::abs(p.y),std::abs(p.z)});
            const float scale = step/length;
            const int steps = static_cast<int>(length/step);
            for (int i=1; i<steps-1; ++i) {
                const float t = i*scale;
                // Truncation equals floor only after excluding negative coordinates.
                const float a=(t*p.x-g.origin_x)/step, b=(t*p.y-g.origin_y)/step;
                const float c=(t*p.z-g.origin_z)/step;
                if (a<0 || a>=g.width || b<0 || b>=g.height || c<0 || c>=g.depth) break;
                auto& rays = cells[g.cellIndex(int(a),int(b),int(c))].rays;
                if (rays < 255) ++rays;
            }
        }
        data.ray_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        return data;
    }

    Stats fuse(Grid& g, Measurements& data, const Grid* ssc) const {
        Stats stats;
        const float step = g.voxel_size;
        const auto& ground = data.ground;
        auto& cells = data.cells;
        g.evidence.assign(g.cellCount(),0);
        for (size_t i=0; i<cells.size(); ++i) {
            // Require two returns in this voxel or in a contiguous vertical pair.
            const int z = i%g.depth;
            if (!cells[i].hits || (cells[i].hits == 1 && !(z && cells[i-1].hits) &&
                                   !(z+1<g.depth && cells[i+1].hits))) continue;
            g.evidence[i] = Grid::LidarHit;
            ++stats.hits;
            if (!obstacle(g.classes[i])) ++stats.added;
            if (!ssc) continue;
            const int x = i/g.depth/g.height, y = (i/g.depth)%g.height;
            for (int a=std::max(0,x-1); a<=std::min(g.width-1,x+1); ++a)
                for (int b=std::max(0,y-1); b<=std::min(g.height-1,y+1); ++b)
                    for (int c=std::max(0,z-1); c<=std::min(g.depth-1,z+1); ++c)
                        cells[g.cellIndex(a,b,c)].near_hit = true;
        }
        for (size_t i=0; i<cells.size(); ++i) {
            auto& cls = g.classes[i];
            const bool weak = g.confidence[i] < weak_*255.f;
            if (!g.evidence[i] && cells[i].rays >= free_rays_ && weak && cls>=13 && obstacle(cls)) {
                cls = 0;
                ++stats.cleared;
            }
            // Preserve free rays for clearing prior static observations.
            if (!g.evidence[i] && cells[i].rays >= free_rays_ && !obstacle(cls)) {
                g.evidence[i] = Grid::LidarFree;
                continue;
            }
            if (!ssc || !cells[i].near_hit || obstacle(cls)) continue;
            const int x = i/g.depth/g.height, y = (i/g.depth)%g.height, z = i%g.depth;
            const float xc = g.origin_x+(x+.5f)*step, yc = g.origin_y+(y+.5f)*step;
            const float zc = g.origin_z+(z+.5f)*step;
            if (!g.evidence[i] && (!weak || cells[i].rays || ego(xc,yc) ||
                zc <= ground[Ground::index(xc,yc)]+clearance_)) continue;
            const auto label = completion(*ssc,xc,yc,zc);
            if (!label) continue;
            cls = label;
            if (g.evidence[i]) ++stats.ssc_labels;
            else {
                g.evidence[i] = Grid::SscCompletion;
                ++stats.ssc_added;
            }
        }
        g.producer = Producer::Fusion;
        g.confidence.clear();  // Vision-only probabilities do not describe the fused result.
        return stats;
    }

    bool require_ssc_, overlap_;
    float height_, clearance_;
    int free_rays_;
    float weak_;
    std::shared_ptr<Grid> vision_, ssc_;
    std::shared_ptr<Cloud> cloud_;
    std::future<Measurements> pending_;
};
view::Register<Fusion> registration("occupancy_fusion");
}
} // namespace lidar_core::nodes
