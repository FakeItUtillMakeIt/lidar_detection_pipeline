#pragma once

#include "sqlite_tiles.h"
#include "surface_color.h"
#include <cstring>

namespace lidar_core::nodes::storage {

struct TileTextures {
    using Key = std::array<int, 3>;
    using Frame = core::TextureKeyframe;
    using Point = core::TextureSample;
    static_assert(sizeof(Point) == 16);
    static constexpr size_t capacity = 1024;
    core::TextureViews views;
    std::vector<Point> pending;
    bool dirty = false;

    void add(const core::PointXYZI& p, const Observation& o) {
        auto byte = [](float v) { return uint8_t(std::clamp(v + .5f, 0.f, 255.f)); };
        pending.push_back({p.x, p.y, p.z, byte(o.r), byte(o.g), byte(o.b),
                           byte(std::max(1.f, o.weight * 255))});
    }

    static void summarize(Frame& f) {
        std::array<double,3> sum{};
        float weight = 0;
        for (const auto& p : f.samples) {
            sum[0] += p.x;
            sum[1] += p.y;
            sum[2] += p.z;
            weight += p.quality;
        }
        float n = float(f.samples.size());
        for (int i = 0; i < 3; ++i) f.center[i] = float(sum[i] / n);
        f.quality = weight / (255 * n) * std::sqrt(std::min(1.f, n / 128));
    }

    void finish(const core::EgoPosePacket& pose, size_t limit) {
        if (!limit || pending.size() < 8 || !pose.timestamp_ns) {
            pending.clear();
            return;
        }
        auto f = std::make_shared<Frame>();
        f->timestamp_ns = pose.timestamp_ns;
        for (int i = 0; i < 3; ++i) f->eye[i] = pose.transform[4*i+3];
        size_t count = std::min(capacity, pending.size());
        f->samples.reserve(count);
        for (size_t i = 0; i < count; ++i)
            f->samples.push_back(pending[i * pending.size() / count]);
        pending.clear();
        summarize(*f);

        // Keep one observation per two metres of baseline. Require a quality
        // gain to avoid replacing almost equivalent views on every scan.
        size_t slot = views.size();
        float weakest = INFINITY, nearest = 4;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& old = *views[i];
            if (old.timestamp_ns == f->timestamp_ns) return;
            float d2 = 0;
            for (int j = 0; j < 3; ++j) {
                float d = old.eye[j] - f->eye[j];
                d2 += d*d;
            }
            if (d2 < 4) {
                if (nearest < 4) return; // would crowd a second viewpoint
                nearest = d2;
                slot = i;
            } else if (nearest == 4 && views.size() >= limit && old.quality < weakest) {
                weakest = old.quality;
                slot = i;
            }
        }
        if (slot == views.size()) views.push_back(f);
        else if (f->quality > 1.05f * views[slot]->quality) views[slot] = f;
        else return;
        dirty = true;
    }

    template<class KeyOf>
    void load(sqlite3* db, const Key& id, size_t limit, KeyOf keyOf) {
        if (!limit) return;
        Statement read(db, "SELECT slot,stamp_ns,eye_x,eye_y,eye_z,samples FROM texture_views "
                           "WHERE x=? AND y=? AND z=? ORDER BY slot");
        for (int i = 0; i < 3; ++i) read.bind(i+1, id[i]);
        auto* stmt = read.get();
        while (read.row()) {
            int bytes = sqlite3_column_bytes(stmt, 5);
            if (sqlite3_column_int(stmt, 0) != int(views.size()) || views.size() >= 8 ||
                sqlite3_column_int64(stmt, 1) <= 0 || bytes < int(8*sizeof(Point)) ||
                bytes % sizeof(Point) || bytes > int(capacity*sizeof(Point)))
                throw std::runtime_error("Invalid texture keyframe");
            auto f = std::make_shared<Frame>();
            f->timestamp_ns = sqlite3_column_int64(stmt, 1);
            for (int i = 0; i < 3; ++i) {
                f->eye[i] = sqlite3_column_double(stmt, 2+i);
                if (!std::isfinite(f->eye[i])) throw std::runtime_error("Invalid texture eye");
            }
            f->samples.resize(bytes/sizeof(Point));
            std::memcpy(f->samples.data(), sqlite3_column_blob(stmt, 5), bytes);
            for (const auto& p : f->samples)
                if (!p.quality || keyOf(p) != id) throw std::runtime_error("Invalid texture sample");
            summarize(*f);
            views.push_back(f);
        }
        if (views.size() > limit) {
            views.resize(limit);
            dirty = true;
        }
    }

    void write(sqlite3* db, const Key& id) const {
        if (!dirty) return;
        Statement clear(db, "DELETE FROM texture_views WHERE x=? AND y=? AND z=?");
        Statement put(db, "INSERT INTO texture_views VALUES(?,?,?,?,?,?,?,?,?)");
        for (int i = 0; i < 3; ++i) {
            clear.bind(i+1, id[i]);
            put.bind(i+1, id[i]);
        }
        clear.run();
        int slot = 0;
        for (const auto& f : views) {
            put.bind(4, slot++);
            put.bind(5, f->timestamp_ns);
            for (int i = 0; i < 3; ++i) put.real(6+i, f->eye[i]);
            check(db, sqlite3_bind_blob(put.get(), 9, f->samples.data(),
                                        int(f->samples.size()*sizeof(Point)), SQLITE_TRANSIENT));
            put.run();
        }
    }
};
} // namespace lidar_core::nodes::storage
