#pragma once

#include <algorithm>
#include <bitset>
#include <cstring>
#include <map>
#include <unordered_map>

#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include "sqlite_tiles.h"
#include "surface_color.h"
#include "surface_plane.h"
#include "texture_views.h"

namespace lidar_core::nodes::storage {
// Geometry shares tile boundaries, never semantic labels or confidence.
// Each 10 cm cell retains the first actual world-space return, not its centre.
using TileKey = std::array<int, 3>;
struct Sample {
    core::PointXYZI point;
    uint32_t frames;
};
static_assert(sizeof(Sample) == 20);

inline TileKey fineCell(const core::PointXYZI& p) {
    auto index = [](float v) {
        if (!(std::abs(v) < 1.e8f)) throw std::runtime_error("Invalid geometry coordinate");
        return int(std::floor(double(v) * 10));
    };
    return {index(p.x), index(p.y), index(p.z)};
}

inline TileKey tileKey(const TileKey& c) {
    return {tileOf(c[0], 128), tileOf(c[1], 128), tileOf(c[2], 64)};
}

struct GeometryTile {
    TileTextures textures;
    struct Index {
        size_t offset;
        uint64_t scan;
    };
    std::vector<Sample> samples;
    std::vector<SurfaceColor> colors;
    // Nested 0.8 m and 1.6 m patches have identical boundaries across reloads.
    std::array<uint16_t,2048+256> patches{};
    std::vector<SurfacePlane> planes;
    struct PlaneIndex { uint16_t fine, coarse; };
    std::vector<PlaneIndex> plane_index;

    void addPlaneSample(const TileKey& c, const core::PointXYZI& point) {
        const unsigned x=unsigned(c[0]) & 127, y=unsigned(c[1]) & 127, z=unsigned(c[2]) & 63;
        auto add=[&](unsigned slot) {
            auto& id=patches[slot];
            if (!id) {
                planes.emplace_back();
                id=uint16_t(planes.size());
            }
            planes[id-1].add(point);
            return uint16_t(id-1);
        };
        plane_index.push_back({add((x/8)*128+(y/8)*8+z/8),
                               add(2048+(x/16)*32+(y/16)*4+z/16)});
    }

    void replaceColor(size_t j, const SurfaceColor& old) {
        const auto indices=plane_index[j];
        planes[indices.fine].replaceColor(old,colors[j]);
        planes[indices.coarse].replaceColor(old,colors[j]);
    }

    // Select within the original sampling interval, keeping the point budget.
    size_t representative(size_t begin, size_t stride) const {
        const size_t end=std::min(samples.size(),begin+stride);
        size_t best=begin;
        unsigned score=0;
        for (size_t i=begin; i<end; ++i) {
            if (!colors[i].weight) continue;
            const unsigned evidence=std::min(32,int(colors[i].weight))+8*std::min(4u,samples[i].frames);
            if (evidence>score) {
                best=i;
                score=evidence;
                if (score==64) break;
            }
        }
        return best;
    }
    std::unordered_map<unsigned, Index> index;
    bool dirty = false;
    // Rebuild the display mask once per coarse cell, not once per return.
    std::bitset<side * side * levels> marked;
    std::vector<TileKey> coarse;
    bool addCoarse(const TileKey& c) {
        TileKey v{tileOf(c[0], 4), tileOf(c[1], 4), tileOf(c[2], 4)};
        const unsigned offset =
            ((unsigned(v[0]) & 31) << 9) | ((unsigned(v[1]) & 31) << 4) | (unsigned(v[2]) & 15);
        if (marked.test(offset)) return false;
        marked.set(offset);
        coarse.push_back(v);
        return true;
    }

    static unsigned key(const TileKey& c) {
        return ((unsigned(c[0]) & 127) << 13) | ((unsigned(c[1]) & 127) << 6) |
               (unsigned(c[2]) & 63);
    }
    void load(sqlite3_stmt* stmt, const TileKey& id, int limit) {
        textures.load(sqlite3_db_handle(stmt), id, limit, [](const core::TextureSample& p) {
            return tileKey(fineCell({p.x, p.y, p.z, 0}));
        });
        const int bytes = sqlite3_column_bytes(stmt, 0);
        if (bytes <= 0 || bytes % sizeof(Sample) || bytes > int((1 << 20) * sizeof(Sample)))
            throw std::runtime_error("Invalid LiDAR tile size");
        samples.resize(bytes / sizeof(Sample));
        std::memcpy(samples.data(), sqlite3_column_blob(stmt, 0), bytes);
        if (sqlite3_column_type(stmt, 1) != SQLITE_NULL) {
            if (sqlite3_column_bytes(stmt, 1) != int(samples.size()*sizeof(SurfaceColor)))
                throw std::runtime_error("Mismatched RGB tile");
            colors.resize(samples.size());
            std::memcpy(colors.data(), sqlite3_column_blob(stmt, 1), colors.size()*sizeof(SurfaceColor));
        }
        index.reserve(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            auto c = fineCell(samples[i].point);
            addCoarse(c);
            addPlaneSample(c, samples[i].point);
            if (!colors.empty()) replaceColor(i,{});
            if (tileKey(c) != id || !samples[i].frames ||
                !std::isfinite(samples[i].point.intensity) ||
                !index.emplace(key(c), Index{i, 0}).second)
                throw std::runtime_error("Invalid LiDAR tile");
        }
    }
    bool observe(const TileKey& c, const core::PointXYZI& point, uint64_t scan, const Observation* color, bool record) {
        auto [it, inserted] = index.try_emplace(key(c), Index{samples.size(), scan});
        if (inserted) {
            samples.push_back({point, 1});
            addPlaneSample(c, point);
        } else {
            if (it->second.scan == scan) return false;
            it->second.scan = scan;
            auto& n = samples[it->second.offset].frames;
            if (n < UINT32_MAX) ++n;
        }
        if (record && color && color->weight) textures.add(point, *color);
        if (color || !colors.empty()) {
            if (colors.size() != samples.size()) colors.resize(samples.size());
            if (color && color->weight) {
                const size_t j=it->second.offset;
                const auto old=colors[j];
                colors[j].fuse(*color);
                replaceColor(j,old);
            }
        }
        dirty = true;
        return inserted && addCoarse(c);
    }
};

class GeometryLayer {
    std::map<TileKey, GeometryTile> cache_;
    std::vector<uint8_t> support_;
    uint64_t scan_ = 0;
    Box window_{};
    photo::OnlineFit fit_;

    void mark(const TileKey& c, const Snapshot& s) {
        const int x = c[0] - window_.x;
        const int y = c[1] - window_.y;
        const int z = c[2] - window_.z;
        if (z < -1 || z > s.depth) return;
        for (int i = std::max(0, x - 1); i <= std::min(s.width - 1, x + 1); ++i)
            for (int j = std::max(0, y - 1); j <= std::min(s.height - 1, y + 1); ++j)
                for (int k = std::max(0, z - 1); k <= std::min(s.depth - 1, z + 1); ++k)
                    support_[s.index(i, j, k)] = 1;
    }

    void recenter(sqlite3* db, const Snapshot& s, Box b, int keyframes) {
        // The previous window was committed by enter(). Fetch the one-cell
        // halo too, so returns across a tile seam also support this window.
        window_ = b;
        support_.assign(s.classes.size(), 0);
        Statement read(db,
                       "SELECT x,y,z FROM geometry_tiles WHERE x BETWEEN ? AND ? "
                       "AND y BETWEEN ? AND ? AND z BETWEEN ? AND ?");
        read.bind(1, tileOf(b.x - 1, side));
        read.bind(2, tileOf(b.ex, side));
        read.bind(3, tileOf(b.y - 1, side));
        read.bind(4, tileOf(b.ey, side));
        read.bind(5, tileOf(b.z - 1, levels));
        read.bind(6, tileOf(b.ez, levels));
        Statement fetch(db, "SELECT samples,colors FROM geometry_tiles LEFT JOIN rgb_tiles "
                              "USING(x,y,z) WHERE x=? AND y=? AND z=?");
        while (read.row()) {
            TileKey id{sqlite3_column_int(read.get(), 0), sqlite3_column_int(read.get(), 1),
                       sqlite3_column_int(read.get(), 2)};
            auto [it, added] = cache_.try_emplace(id);
            if (added) {
                for (int i = 0; i < 3; ++i) fetch.bind(i + 1, id[i]);
                if (!fetch.row()) throw std::runtime_error("Missing geometry tile");
                it->second.load(fetch.get(), id, keyframes);
                fetch.reset();
            }
            for (const auto& cell : it->second.coarse) mark(cell, s);
        }
    }

public:
    void integrate(sqlite3* db, Snapshot& s, const core::EgoPosePacket& pose,
                   const std::vector<core::PointXYZI>& points,
                   const std::vector<core::CameraColorObservation>* cameras,
                   const core::TemporalMapConfig& config) {
        const int keyframes = config.texture_keyframes;
        const Box b = bounds(s);
        if (!scan_ || b.x != window_.x || b.y != window_.y || b.z != window_.z) recenter(db, s, b, keyframes);
        ++scan_;
        Statement read(db, "SELECT samples,colors FROM geometry_tiles LEFT JOIN rgb_tiles "
                              "USING(x,y,z) WHERE x=? AND y=? AND z=?");
        std::vector<photo::View> views;
        auto colors = cameras ? projectSurface(points, *cameras, config.photometric_fit ? &views : nullptr) : std::vector<Observation>{};
        size_t accepted = 0, colored = 0;
        for (size_t i = 0; i < points.size(); ++i) {
            const auto& p = points[i];
            const float r2 = p.x * p.x + p.y * p.y;
            if (!(r2 > 6.25f && r2 + p.z * p.z <= 55.f * 55.f) || !std::isfinite(p.intensity))
                continue;
            auto q = p;
            core::transformPoint(pose.transform, p.x, p.y, p.z, q.x, q.y, q.z);
            auto c = fineCell(q);
            auto id = tileKey(c);
            auto [it, added] = cache_.try_emplace(id);
            if (added) {
                for (int i = 0; i < 3; ++i) read.bind(i + 1, id[i]);
                if (read.row()) it->second.load(read.get(), id, keyframes);
                read.reset();
            }
            const auto* color = cameras ? &colors[i] : nullptr;
            if (color && color->weight) ++colored;
            if (it->second.observe(c, q, scan_, color, keyframes > 0)) mark(it->second.coarse.back(), s);
            ++accepted;
        }
        if (cameras) {
            const auto visible = render(s, pose, config.surface_budget, config.optimize_splats);
            if (config.photometric_reference) s.reference_splats=s.surface_splats;
            if (config.photometric_fit) fit_.update(s.surface_splats, std::move(views), pose, scan_, config.photometric_cuda, config.surface_budget, config.photometric_keyframes);
            if (keyframes) {
                size_t history = 0;
                for (const auto& views : s.texture_tiles) history += views.size();
                for (auto& entry : cache_) entry.second.textures.finish(pose, keyframes);
                LOG_INFO_FMT("[TextureMap] frame={} tiles={} history={}", pose.frame_id,
                             s.texture_tiles.size(), history);
            }
            const auto& splats = s.surface_splats;
            const auto oriented = std::count_if(splats.begin(), splats.end(),
                [](const auto& p) { return p.nx || p.ny || p.nz; });
            LOG_INFO_FMT("[SurfaceRGB] frame={} colored={} tiles={} splats={} oriented={}",
                         pose.frame_id, colored, visible, splats.size(), oriented);
        }
        s.lidar_support = support_;
        LOG_INFO_FMT("[Geometry] frame={} returns={} active_tiles={}", pose.frame_id, accepted,
                     cache_.size());
    }
    // Cull whole world tiles, then thin distant samples. Snapshot ownership
    // isolates the independent renderer from tile eviction and subsequent scans.
    size_t render(Snapshot& s, const core::EgoPosePacket& pose, size_t budget, bool optimize) {
        if (!budget) return 0;
        struct Visible { float distance; GeometryTile* tile; size_t stride; };
        std::vector<Visible> visible;
        size_t total = 0;
        for (auto& [id, tile] : cache_) {
            if (tile.colors.empty()) continue;
            float dx = (id[0]+.5f)*12.8f - pose.transform[3];
            float dy = (id[1]+.5f)*12.8f - pose.transform[7];
            float dz = (id[2]+.5f)*6.4f - pose.transform[11];
            float d = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (d > 50) continue;
            core::TextureViews history;
            for (const auto& f : tile.textures.views)
                if (f->timestamp_ns != pose.timestamp_ns) history.push_back(f);
            if (!history.empty()) s.texture_tiles.push_back(std::move(history));
            size_t stride = d < 18 ? 1 : d < 32 ? 3 : 8;
            visible.push_back({d, &tile, stride});
            total += (tile.samples.size()+stride-1)/stride;
        }
        auto& out = s.surface_splats;
        out.reserve(std::min(total, budget));
        // Integer strides avoid changing the entire sample set on each insertion.
        const size_t scale = std::max<size_t>(1, (total + budget - 1) / budget);
        size_t fallback=0;
        for (const auto& v : visible) {
            auto& tile = *v.tile;
            const float thinning=std::sqrt(float(v.stride*scale));
            const float radius = std::clamp(.065f + .002f*v.distance, .075f, .15f);
            const size_t stride=v.stride*scale;
            for (size_t first=0; first<tile.samples.size() && out.size()<budget; first+=stride) {
                const size_t j=optimize && stride>1 ? tile.representative(first,stride) : first;
                const auto& sample = tile.samples[j];
                const auto& p = sample.point;
                const auto& c = tile.colors[j];
                if (!c.weight) continue;
                out.push_back({p.x, p.y, p.z, radius, c.r, c.g, c.b});
                const auto indices=tile.plane_index[j];
                auto& plane=tile.planes[indices.fine];
                if (!optimize) {
                    plane.orient(out.back());
                    continue;
                }
                auto& coarse=tile.planes[indices.coarse];
                const bool useCoarse=!plane.fitted() && coarse.supports(p);
                fallback+=useCoarse;
                (useCoarse ? coarse : plane).optimize(out.back(),sample.frames,c.weight,thinning);
            }
        }
        if (optimize && !out.empty()) {
            size_t weak=0;
            double radius=0, alpha=0;
            for (const auto& point : out) {
                radius+=point.radius;
                alpha+=point.opacity;
                weak+=point.normal_scale==1;
            }
            LOG_INFO_FMT("[SplatFit] frame={} points={} coarse={} unresolved={} radius={:.4f} opacity={:.3f}",
                         pose.frame_id,out.size(),fallback,weak,radius/out.size(),alpha/(255*out.size()));
        }
        return visible.size();
    }

    void write(sqlite3* db) {
        Statement rgb(db, "INSERT OR REPLACE INTO rgb_tiles VALUES(?,?,?,?)");
        Statement put(db, "INSERT OR REPLACE INTO geometry_tiles VALUES(?,?,?,?)");
        for (const auto& [id, tile] : cache_) {
            tile.textures.write(db, id);
            if (!tile.dirty) continue;
            for (int i = 0; i < 3; ++i) put.bind(i + 1, id[i]);
            check(db,
                  sqlite3_bind_blob(put.get(), 4, tile.samples.data(),
                                    int(tile.samples.size() * sizeof(Sample)), SQLITE_TRANSIENT));
            put.run();
            if (!tile.colors.empty()) {
                for (int i = 0; i < 3; ++i) rgb.bind(i + 1, id[i]);
                check(db, sqlite3_bind_blob(rgb.get(), 4, tile.colors.data(),
                                            int(tile.colors.size()*sizeof(SurfaceColor)), SQLITE_TRANSIENT));
                rgb.run();
            }
        }
    }
    void committed() {
        for (auto it = cache_.begin(); it != cache_.end();) {
            const auto& id = it->first;
            it->second.textures.dirty = false;
            it->second.dirty = false;
            if (id[0] < tileOf(window_.x, side) - 1 || id[0] > tileOf(window_.ex, side) + 1 ||
                id[1] < tileOf(window_.y, side) - 1 || id[1] > tileOf(window_.ey, side) + 1 ||
                id[2] < tileOf(window_.z, levels) - 2 || id[2] > tileOf(window_.ez, levels) + 2)
                it = cache_.erase(it);
            else
                ++it;
        }
    }
};

}  // namespace lidar_core::nodes::storage
