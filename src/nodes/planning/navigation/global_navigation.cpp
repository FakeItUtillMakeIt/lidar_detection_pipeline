#include "global_navigation.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef LIDAR_SQLITE
#include <sqlite3.h>
#endif

namespace lidar_core::nodes::navigation {
namespace {

constexpr int kTileSide = 32;
constexpr int kTileDepth = 16;
constexpr int kRoadLabel = 9;
constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double angle) {
    while (angle > kPi) angle -= 2.0 * kPi;
    while (angle < -kPi) angle += 2.0 * kPi;
    return angle;
}

uint64_t cellKey(int x, int y) {
    return (uint64_t(static_cast<uint32_t>(x)) << 32u) |
           uint64_t(static_cast<uint32_t>(y));
}

int keyX(uint64_t key) {
    return static_cast<int32_t>(key >> 32u);
}

int keyY(uint64_t key) {
    return static_cast<int32_t>(key & 0xffffffffu);
}

bool finitePosition(const Position2D& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

struct RoadCell {
    int count = 0;
    double sum_z = 0.0;
};

}  // namespace

struct GlobalNavigationMap::Impl {
    GlobalRoutingConfig config;
    std::string frame;
    double resolution = 0.0;
    int min_x = 0;
    int min_y = 0;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> road;
    std::vector<double> ground_z;
    std::vector<double> clearance_m;
    size_t road_cell_count = 0;

    size_t index(int x, int y) const {
        return size_t(y) * size_t(width) + size_t(x);
    }

    bool inBounds(int x, int y) const {
        return x >= 0 && y >= 0 && x < width && y < height;
    }

    int worldCellX(double x) const {
        return static_cast<int>(std::floor(x / resolution));
    }

    int worldCellY(double y) const {
        return static_cast<int>(std::floor(y / resolution));
    }

    bool worldToIndex(double x, double y, int& ix, int& iy) const {
        ix = worldCellX(x) - min_x;
        iy = worldCellY(y) - min_y;
        return inBounds(ix, iy);
    }

    bool roadAtWorld(double x, double y) const {
        int ix = 0;
        int iy = 0;
        return worldToIndex(x, y, ix, iy) && road[index(ix, iy)] != 0;
    }

    double cellCenterX(int ix) const {
        return (double(min_x + ix) + 0.5) * resolution;
    }

    double cellCenterY(int iy) const {
        return (double(min_y + iy) + 0.5) * resolution;
    }

    double requiredClearance(const GlobalRoutingConfig& cfg) const {
        return std::max(cfg.vehicle_width_m * 0.5 + cfg.safety_margin_m,
                        resolution * 0.5);
    }

    bool safeCell(size_t idx, const GlobalRoutingConfig& cfg) const {
        return road[idx] != 0 && clearance_m[idx] + 1e-9 >= requiredClearance(cfg);
    }

    struct Snap {
        bool found = false;
        int ix = 0;
        int iy = 0;
        double distance_m = 0.0;
        double clearance_m = 0.0;
    };

    Snap snap(const Position2D& desired, const GlobalRoutingConfig& cfg) const {
        const int radius = int(std::ceil(cfg.snap_radius_m / resolution));
        const int cx = worldCellX(desired.x) - min_x;
        const int cy = worldCellY(desired.y) - min_y;
        Snap best;
        double best_distance = std::numeric_limits<double>::infinity();
        double best_clearance = -1.0;
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const int ix = cx + dx;
                const int iy = cy + dy;
                if (!inBounds(ix, iy)) continue;
                const size_t idx = index(ix, iy);
                if (!safeCell(idx, cfg)) continue;
                const double px = cellCenterX(ix);
                const double py = cellCenterY(iy);
                const double distance = std::hypot(px - desired.x, py - desired.y);
                if (distance > cfg.snap_radius_m + 1e-9) continue;
                if (distance < best_distance - 1e-9 ||
                    (std::abs(distance - best_distance) <= 1e-9 &&
                     clearance_m[idx] > best_clearance)) {
                    best = {true, ix, iy, distance, clearance_m[idx]};
                    best_distance = distance;
                    best_clearance = clearance_m[idx];
                }
            }
        }
        return best;
    }

    bool lineSafe(const std::vector<uint8_t>& walkable, int ax, int ay,
                  int bx, int by) const {
        const double dx = double(bx - ax);
        const double dy = double(by - ay);
        const double distance_px = std::hypot(dx, dy);
        const int steps = std::max(1, int(std::ceil(distance_px * 2.0)));
        for (int i = 0; i <= steps; ++i) {
            const double t = double(i) / double(steps);
            const int x = int(std::lround(double(ax) + dx * t));
            const int y = int(std::lround(double(ay) + dy * t));
            if (!inBounds(x, y) || !walkable[index(x, y)]) return false;
        }
        return true;
    }

    struct RoutePiece {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double clearance_m = 0.0;
    };

    std::vector<RoutePiece> smoothRoute(const std::vector<int>& grid_path,
                                       const std::vector<uint8_t>& walkable) const {
        std::vector<RoutePiece> out;
        if (grid_path.empty()) return out;
        auto append = [&](int flat) {
            const int ix = flat % width;
            const int iy = flat / width;
            out.push_back({cellCenterX(ix), cellCenterY(iy),
                           ground_z[flat], clearance_m[flat]});
        };
        size_t anchor = 0;
        append(grid_path[anchor]);
        while (anchor + 1 < grid_path.size()) {
            const int ax = grid_path[anchor] % width;
            const int ay = grid_path[anchor] / width;
            size_t next = anchor + 1;
            for (size_t candidate = anchor + 2; candidate < grid_path.size(); ++candidate) {
                if (!lineSafe(walkable, ax, ay, grid_path[candidate] % width,
                              grid_path[candidate] / width))
                    break;
                next = candidate;
            }
            append(grid_path[next]);
            anchor = next;
        }
        return out;
    }

    std::vector<RoutePoint> resample(const std::vector<RoutePiece>& pieces) const {
        std::vector<RoutePoint> out;
        if (pieces.empty()) return out;
        const double spacing = std::max(0.5, resolution);
        out.push_back({pieces.front().x, pieces.front().y, pieces.front().z,
                       0.0, pieces.front().clearance_m, 0.0});
        double segment_start_arc = 0.0;
        double next_arc = spacing;
        for (size_t i = 1; i < pieces.size(); ++i) {
            const auto& a = pieces[i - 1];
            const auto& b = pieces[i];
            const double length = std::hypot(b.x - a.x, b.y - a.y);
            if (length <= 1e-9) continue;
            while (next_arc <= segment_start_arc + length + 1e-9) {
                const double t = (next_arc - segment_start_arc) / length;
                out.push_back({a.x + (b.x - a.x) * t,
                               a.y + (b.y - a.y) * t,
                               a.z + (b.z - a.z) * t, 0.0,
                               std::min(a.clearance_m, b.clearance_m), next_arc});
                next_arc += spacing;
            }
            segment_start_arc += length;
        }
        const auto& last = pieces.back();
        const double total = segment_start_arc;
        if (out.empty() || std::hypot(out.back().x - last.x, out.back().y - last.y) > 1e-6) {
            out.push_back({last.x, last.y, last.z, 0.0, last.clearance_m, total});
        } else {
            out.back().x = last.x;
            out.back().y = last.y;
            out.back().z = last.z;
            out.back().clearance_m = last.clearance_m;
            out.back().arc_length_m = total;
        }
        for (size_t i = 0; i < out.size(); ++i) {
            const auto& a = (i + 1 < out.size()) ? out[i] : out[i - 1];
            const auto& b = (i + 1 < out.size()) ? out[i + 1] : out[i];
            out[i].heading = std::atan2(b.y - a.y, b.x - a.x);
        }
        return out;
    }

    struct Projection {
        double x = 0.0;
        double y = 0.0;
        double tx = 1.0;
        double ty = 0.0;
        double s = 0.0;
        double cross_track = 0.0;
        size_t segment = 0;
    };

    Projection project(const GlobalRoute& route, const Pose2D& pose,
                       double minimum_s) const {
        Projection best;
        if (route.points.size() == 1) {
            const auto& p = route.points.front();
            best = {p.x, p.y, 1.0, 0.0, 0.0,
                    pose.y - p.y, 0};
            return best;
        }
        double best_distance = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i + 1 < route.points.size(); ++i) {
            const auto& a = route.points[i];
            const auto& b = route.points[i + 1];
            const double dx = b.x - a.x;
            const double dy = b.y - a.y;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 1e-12) continue;
            const double t = std::clamp(
                ((pose.x - a.x) * dx + (pose.y - a.y) * dy) / len2, 0.0, 1.0);
            const double candidate_s = a.arc_length_m +
                                       t * (b.arc_length_m - a.arc_length_m);
            if (candidate_s + 1e-6 < minimum_s) continue;
            const double px = a.x + t * dx;
            const double py = a.y + t * dy;
            const double distance = std::hypot(pose.x - px, pose.y - py);
            if (distance < best_distance) {
                const double length = std::sqrt(len2);
                const double tx = dx / length;
                const double ty = dy / length;
                best = {px, py, tx, ty, candidate_s,
                        tx * (pose.y - py) - ty * (pose.x - px), i};
                best_distance = distance;
            }
        }
        return best;
    }

    Position2D pointAt(const GlobalRoute& route, double s) const {
        if (route.points.empty()) return {};
        if (s <= 0.0) return {route.points.front().x, route.points.front().y};
        if (s >= route.length_m) return {route.points.back().x, route.points.back().y};
        auto it = std::lower_bound(
            route.points.begin(), route.points.end(), s,
            [](const RoutePoint& p, double value) { return p.arc_length_m < value; });
        if (it == route.points.begin()) return {it->x, it->y};
        if (it == route.points.end()) return {route.points.back().x, route.points.back().y};
        const auto& b = *it;
        const auto& a = *(it - 1);
        const double length = b.arc_length_m - a.arc_length_m;
        const double t = length > 1e-9 ? (s - a.arc_length_m) / length : 0.0;
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
    }

    bool footprintOnRoad(const Pose2D& pose, const VehicleConfig& vehicle) const {
        const double step = std::min(0.25, resolution * 0.5);
        const int nx = std::max(1, int(std::ceil(vehicle.length_m / step)));
        const int ny = std::max(1, int(std::ceil(vehicle.width_m / step)));
        const double c = std::cos(pose.yaw);
        const double s = std::sin(pose.yaw);
        for (int ix = 0; ix <= nx; ++ix) {
            const double local_x = -0.5 * vehicle.length_m +
                                   vehicle.length_m * double(ix) / double(nx);
            for (int iy = 0; iy <= ny; ++iy) {
                const double local_y = -0.5 * vehicle.width_m +
                                       vehicle.width_m * double(iy) / double(ny);
                const double wx = pose.x + c * local_x - s * local_y;
                const double wy = pose.y + s * local_x + c * local_y;
                if (!roadAtWorld(wx, wy)) return false;
            }
        }
        return true;
    }
};

GlobalNavigationMap::GlobalNavigationMap(const std::string& database_path,
                                         const GlobalRoutingConfig& routing) {
#ifndef LIDAR_SQLITE
    (void)database_path;
    (void)routing;
    throw std::runtime_error("Global navigation requires SQLite3 at build time");
#else
    if (database_path.empty() ||
        !(routing.vehicle_width_m > 0.0 && routing.vehicle_width_m < 10.0) ||
        !(routing.safety_margin_m >= 0.0 && routing.safety_margin_m < 10.0) ||
        !(routing.snap_radius_m >= 0.0 && routing.snap_radius_m <= 20.0) ||
        routing.max_grid_cells == 0) {
        throw std::invalid_argument("invalid global navigation configuration");
    }

    auto impl = std::make_shared<Impl>();
    impl->config = routing;
    sqlite3* db = nullptr;
    const int open_status = sqlite3_open_v2(
        database_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
    if (open_status != SQLITE_OK) {
        const std::string detail = db ? sqlite3_errmsg(db) : "cannot open database";
        if (db) sqlite3_close(db);
        throw std::runtime_error("Cannot open global map: " + detail);
    }
    struct Close {
        sqlite3* db;
        ~Close() { sqlite3_close(db); }
    } close{db};
    sqlite3_busy_timeout(db, 1500);

    auto prepare = [&](const char* sql) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
            throw std::runtime_error(std::string("Global map query failed: ") +
                                     sqlite3_errmsg(db));
        return stmt;
    };
    auto finalize = [](sqlite3_stmt* stmt) { sqlite3_finalize(stmt); };

    sqlite3_stmt* meta = prepare(
        "SELECT version,frame,res FROM metadata WHERE id=1");
    struct Finalize {
        sqlite3_stmt* stmt;
        ~Finalize() { sqlite3_finalize(stmt); }
    } meta_guard{meta};
    if (sqlite3_step(meta) != SQLITE_ROW || sqlite3_column_int(meta, 0) != 1 ||
        sqlite3_column_type(meta, 1) != SQLITE_TEXT)
        throw std::runtime_error("Unsupported or missing global map metadata");
    impl->frame = reinterpret_cast<const char*>(sqlite3_column_text(meta, 1));
    impl->resolution = sqlite3_column_double(meta, 2);
    if (!(impl->resolution > 0.0 && impl->resolution <= 10.0) ||
        (!routing.expected_frame.empty() && routing.expected_frame != impl->frame))
        throw std::runtime_error("Global map frame or resolution mismatch");
    finalize(meta);
    meta_guard.stmt = nullptr;

    std::unordered_map<uint64_t, RoadCell> cells;
    sqlite3_stmt* tiles = prepare("SELECT x,y,z,labels FROM tiles");
    Finalize tiles_guard{tiles};
    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();
    while (true) {
        const int rc = sqlite3_step(tiles);
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW)
            throw std::runtime_error(std::string("Cannot read global map tiles: ") +
                                     sqlite3_errmsg(db));
        const int64_t tile_x = sqlite3_column_int64(tiles, 0);
        const int64_t tile_y = sqlite3_column_int64(tiles, 1);
        const int64_t tile_z = sqlite3_column_int64(tiles, 2);
        if (tile_x < INT32_MIN / 2 || tile_x > INT32_MAX / 2 ||
            tile_y < INT32_MIN / 2 || tile_y > INT32_MAX / 2 ||
            tile_z < INT32_MIN / 2 || tile_z > INT32_MAX / 2 ||
            sqlite3_column_bytes(tiles, 3) != kTileSide * kTileSide * kTileDepth)
            throw std::runtime_error("Invalid global map tile");
        const auto* labels = static_cast<const uint8_t*>(
            sqlite3_column_blob(tiles, 3));
        for (int x = 0; x < kTileSide; ++x) {
            for (int y = 0; y < kTileSide; ++y) {
                for (int z = 0; z < kTileDepth; ++z) {
                    const size_t offset =
                        (size_t(x) * size_t(kTileSide) + size_t(y)) *
                            size_t(kTileDepth) +
                        size_t(z);
                    if (labels[offset] != kRoadLabel) continue;
                    const int gx = int(tile_x * kTileSide + x);
                    const int gy = int(tile_y * kTileSide + y);
                    const int64_t gz = tile_z * kTileDepth + z;
                    auto& cell = cells[cellKey(gx, gy)];
                    cell.count += 1;
                    cell.sum_z += (double(gz) + 0.5) * impl->resolution;
                    min_x = std::min(min_x, gx);
                    min_y = std::min(min_y, gy);
                    max_x = std::max(max_x, gx);
                    max_y = std::max(max_y, gy);
                }
            }
        }
    }
    finalize(tiles);
    tiles_guard.stmt = nullptr;
    if (cells.empty())
        throw std::runtime_error("Global map contains no static road cells");

    const int grid_pad = std::max(
        2, int(std::ceil((routing.snap_radius_m +
                          routing.vehicle_width_m * 0.5 +
                          routing.safety_margin_m) /
                         impl->resolution)) + 1);
    impl->min_x = min_x - grid_pad;
    impl->min_y = min_y - grid_pad;
    const int max_grid_x = max_x + grid_pad;
    const int max_grid_y = max_y + grid_pad;
    impl->width = max_grid_x - impl->min_x + 1;
    impl->height = max_grid_y - impl->min_y + 1;
    if (impl->width <= 0 || impl->height <= 0 ||
        size_t(impl->width) > std::numeric_limits<size_t>::max() / size_t(impl->height))
        throw std::runtime_error("Global map bounds overflow");
    const size_t grid_cells = size_t(impl->width) * size_t(impl->height);
    if (grid_cells > routing.max_grid_cells)
        throw std::runtime_error("Global map routing grid exceeds max_grid_cells");

    impl->road.assign(grid_cells, 0);
    impl->ground_z.assign(grid_cells,
                          std::numeric_limits<double>::quiet_NaN());
    for (const auto& entry : cells) {
        const int gx = keyX(entry.first);
        const int gy = keyY(entry.first);
        const int ix = gx - impl->min_x;
        const int iy = gy - impl->min_y;
        const size_t idx = impl->index(ix, iy);
        impl->road[idx] = 1;
        impl->ground_z[idx] = entry.second.sum_z / double(entry.second.count);
        ++impl->road_cell_count;
    }

    // Chamfer distance to the nearest non-road cell, with a padded outside.
    constexpr int inf = std::numeric_limits<int>::max() / 4;
    std::vector<int> distance(grid_cells, inf);
    for (size_t i = 0; i < grid_cells; ++i)
        if (!impl->road[i]) distance[i] = 0;
    auto at = [&](int x, int y) -> int& { return distance[impl->index(x, y)]; };
    for (int y = 0; y < impl->height; ++y) {
        for (int x = 0; x < impl->width; ++x) {
            int& value = at(x, y);
            if (value == 0) continue;
            if (x > 0) value = std::min(value, at(x - 1, y) + 3);
            if (y > 0) value = std::min(value, at(x, y - 1) + 3);
            if (x > 0 && y > 0) value = std::min(value, at(x - 1, y - 1) + 4);
            if (x + 1 < impl->width && y > 0)
                value = std::min(value, at(x + 1, y - 1) + 4);
        }
    }
    for (int y = impl->height - 1; y >= 0; --y) {
        for (int x = impl->width - 1; x >= 0; --x) {
            int& value = at(x, y);
            if (value == 0) continue;
            if (x + 1 < impl->width) value = std::min(value, at(x + 1, y) + 3);
            if (y + 1 < impl->height) value = std::min(value, at(x, y + 1) + 3);
            if (x + 1 < impl->width && y + 1 < impl->height)
                value = std::min(value, at(x + 1, y + 1) + 4);
            if (x > 0 && y + 1 < impl->height)
                value = std::min(value, at(x - 1, y + 1) + 4);
        }
    }
    impl->clearance_m.resize(grid_cells);
    for (size_t i = 0; i < grid_cells; ++i)
        impl->clearance_m[i] = double(distance[i]) / 3.0 * impl->resolution;

    impl_ = std::move(impl);
#endif
}

GlobalNavigationMap::~GlobalNavigationMap() = default;

const std::string& GlobalNavigationMap::frame() const {
    return impl_->frame;
}

double GlobalNavigationMap::resolution() const {
    return impl_->resolution;
}

size_t GlobalNavigationMap::road_cells() const {
    return impl_->road_cell_count;
}

GlobalRoute GlobalNavigationMap::plan(const Pose2D& start,
                                      const Position2D& goal) const {
    const auto begin = std::chrono::steady_clock::now();
    GlobalRoute route;
    route.frame = impl_->frame;
    route.resolution_m = impl_->resolution;
    if (!finitePosition({start.x, start.y}) || !std::isfinite(start.yaw) ||
        !finitePosition(goal)) {
        route.status = "Invalid start or goal";
        return route;
    }
    const auto start_snap = impl_->snap({start.x, start.y}, impl_->config);
    if (!start_snap.found) {
        route.status = "Start is not on a sufficiently clear mapped road";
        return route;
    }
    const auto goal_snap = impl_->snap(goal, impl_->config);
    if (!goal_snap.found) {
        route.status = "Goal is not on a sufficiently clear mapped road";
        return route;
    }
    route.start_snap_m = start_snap.distance_m;
    route.goal_snap_m = goal_snap.distance_m;

    const size_t count = impl_->road.size();
    std::vector<uint8_t> walkable(count, 0);
    for (size_t i = 0; i < count; ++i)
        walkable[i] = impl_->safeCell(i, impl_->config) ? 1u : 0u;
    const int start_idx = start_snap.iy * impl_->width + start_snap.ix;
    const int goal_idx = goal_snap.iy * impl_->width + goal_snap.ix;
    if (!walkable[size_t(start_idx)] || !walkable[size_t(goal_idx)]) {
        route.status = "Snapped endpoints are not safe route cells";
        return route;
    }

    struct Open {
        double f = 0.0;
        double g = 0.0;
        int idx = 0;
        bool operator>(const Open& other) const {
            if (std::abs(f - other.f) > 1e-12) return f > other.f;
            return g < other.g;
        }
    };
    std::priority_queue<Open, std::vector<Open>, std::greater<Open>> queue;
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> cost(count, infinity);
    std::vector<int> parent(count, -1);
    std::vector<uint8_t> closed(count, 0);
    auto heuristic = [&](int idx) {
        const int x = idx % impl_->width;
        const int y = idx / impl_->width;
        return std::hypot(double(goal_snap.ix - x),
                          double(goal_snap.iy - y)) * impl_->resolution;
    };
    cost[size_t(start_idx)] = 0.0;
    queue.push({heuristic(start_idx), 0.0, start_idx});
    bool found = false;
    const size_t soft_cells = std::max(
        1.0, impl_->config.clearance_preference_m / impl_->resolution);
    while (!queue.empty()) {
        const Open current = queue.top();
        queue.pop();
        if (closed[size_t(current.idx)]) continue;
        closed[size_t(current.idx)] = 1;
        ++route.explored_nodes;
        if (current.idx == goal_idx) {
            found = true;
            break;
        }
        const int cx = current.idx % impl_->width;
        const int cy = current.idx / impl_->width;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = cx + dx;
                const int ny = cy + dy;
                if (!impl_->inBounds(nx, ny)) continue;
                const int next = ny * impl_->width + nx;
                if (!walkable[size_t(next)] ||
                    (dx && dy &&
                     (!walkable[size_t(cy * impl_->width + nx)] ||
                      !walkable[size_t(ny * impl_->width + cx)])))
                    continue;
                const double step =
                    (dx && dy ? std::sqrt(2.0) : 1.0) * impl_->resolution;
                const double normalized_clearance = std::clamp(
                    impl_->clearance_m[size_t(next)] / impl_->resolution / soft_cells,
                    0.0, 1.0);
                const double step_cost =
                    step * (1.0 + 0.35 * (1.0 - normalized_clearance));
                const double candidate = current.g + step_cost;
                if (candidate + 1e-12 >= cost[size_t(next)]) continue;
                cost[size_t(next)] = candidate;
                parent[size_t(next)] = current.idx;
                queue.push({candidate + heuristic(next), candidate, next});
            }
        }
    }
    if (!found) {
        route.status = "No route connects the start and goal through mapped road";
        return route;
    }

    std::vector<int> path;
    for (int at_goal = goal_idx; at_goal >= 0; at_goal = parent[size_t(at_goal)]) {
        path.push_back(at_goal);
        if (at_goal == start_idx) break;
    }
    std::reverse(path.begin(), path.end());
    if (path.empty() || path.front() != start_idx) {
        route.status = "Route reconstruction failed";
        return route;
    }
    auto smoothed = impl_->smoothRoute(path, walkable);
    route.points = impl_->resample(smoothed);
    if (route.points.empty()) {
        route.status = "Route is empty";
        return route;
    }
    route.length_m = route.points.back().arc_length_m;
    route.feasible = true;
    route.status = "Evaluated";
    const auto end = std::chrono::steady_clock::now();
    route.plan_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();
    return route;
}

ClosedLoopResult GlobalNavigationMap::simulate(
    const GlobalRoute& route, const Pose2D& start,
    const VehicleConfig& vehicle, const RouteTrackerConfig& tracker) const {
    ClosedLoopResult result;
    if (!route.feasible || route.points.empty()) {
        result.status = "Route is infeasible or empty";
        return result;
    }
    if (!finitePosition({start.x, start.y}) || !std::isfinite(start.yaw) ||
        !(vehicle.length_m > 0.5 && vehicle.width_m > 0.2 &&
          vehicle.wheelbase_m > 0.2 && vehicle.max_speed_mps > 0.0 &&
          vehicle.max_accel_mps2 > 0.0 && vehicle.max_decel_mps2 > 0.0 &&
          vehicle.max_lateral_accel_mps2 > 0.0 &&
          vehicle.max_steer_angle_rad > 0.0 &&
          vehicle.max_steer_angle_rad < kPi * 0.45 &&
          vehicle.steering_rate_radps > 0.0 &&
          vehicle.dt_s > 0.0 && vehicle.dt_s <= 1.0 &&
          vehicle.goal_tolerance_m > 0.0 && vehicle.max_steps > 0) ||
        !(tracker.lookahead_min_m > 0.0 &&
          tracker.lookahead_max_m >= tracker.lookahead_min_m &&
          tracker.lookahead_speed_gain_s >= 0.0 && tracker.speed_gain > 0.0 &&
          tracker.max_cross_track_m > 0.0 && tracker.stopped_speed_mps >= 0.0)) {
        result.status = "Invalid simulator configuration";
        return result;
    }

    Pose2D pose = start;
    double speed = 0.0;
    double steering = 0.0;
    double minimum_progress = 0.0;
    double maximum_progress = 0.0;
    if (!impl_->footprintOnRoad(pose, vehicle)) {
        result.collision = true;
        result.status = "Initial footprint is outside mapped road";
        result.goal_error_m = std::hypot(
            pose.x - route.points.back().x, pose.y - route.points.back().y);
        return result;
    }

    auto append_step = [&](int step, const Impl::Projection& projection,
                           double throttle, double brake) {
        ClosedLoopStep out;
        out.step = step;
        out.time_s = double(step) * vehicle.dt_s;
        out.pose = pose;
        out.speed_mps = speed;
        out.steering_angle_rad = steering;
        out.throttle = throttle;
        out.brake = brake;
        out.route_distance_m = projection.s;
        out.cross_track_m = projection.cross_track;
        out.remaining_m = std::max(0.0, route.length_m - projection.s);
        out.route_segment = projection.segment;
        result.steps.push_back(out);
        result.max_cross_track_m =
            std::max(result.max_cross_track_m, std::abs(projection.cross_track));
        maximum_progress = std::max(maximum_progress, projection.s);
    };

    auto initial_projection = impl_->project(route, pose, 0.0);
    append_step(0, initial_projection, 0.0, 0.0);
    if (route.length_m <= vehicle.goal_tolerance_m &&
        speed <= tracker.stopped_speed_mps) {
        result.reached = true;
        result.status = "Reached";
        result.elapsed_s = 0.0;
        result.goal_error_m = std::hypot(
            pose.x - route.points.back().x, pose.y - route.points.back().y);
        return result;
    }

    for (int step = 1; step <= vehicle.max_steps; ++step) {
        const double previous_s = maximum_progress;
        const auto projection =
            impl_->project(route, pose, std::max(0.0, previous_s - 0.75));
        double remaining = std::max(0.0, route.length_m - projection.s);
        const double lookahead = std::clamp(
            tracker.lookahead_min_m + tracker.lookahead_speed_gain_s * speed,
            tracker.lookahead_min_m, tracker.lookahead_max_m);
        const auto target_position =
            impl_->pointAt(route, std::min(route.length_m,
                                          projection.s + lookahead));
        const double dx = target_position.x - pose.x;
        const double dy = target_position.y - pose.y;
        const double target_distance = std::hypot(dx, dy);
        double steering_target = steering;
        if (target_distance > 1e-4) {
            const double alpha = wrapAngle(std::atan2(dy, dx) - pose.yaw);
            steering_target = std::atan2(
                2.0 * vehicle.wheelbase_m * std::sin(alpha), target_distance);
            steering_target = std::clamp(
                steering_target, -vehicle.max_steer_angle_rad,
                vehicle.max_steer_angle_rad);
        }
        const double steer_delta = std::clamp(
            steering_target - steering,
            -vehicle.steering_rate_radps * vehicle.dt_s,
            vehicle.steering_rate_radps * vehicle.dt_s);
        steering += steer_delta;

        const double curvature =
            std::abs(std::tan(steering)) / vehicle.wheelbase_m;
        double speed_target = vehicle.max_speed_mps;
        if (curvature > 1e-4)
            speed_target = std::min(
                speed_target,
                std::sqrt(vehicle.max_lateral_accel_mps2 / curvature));
        const double stopping_remaining =
            std::max(0.0, remaining - vehicle.goal_tolerance_m);
        const double braking_decel = 0.8 * vehicle.max_decel_mps2;
        speed_target = std::min(
            speed_target,
            std::sqrt(2.0 * braking_decel * stopping_remaining));
        const bool final_stop = remaining <= vehicle.goal_tolerance_m;
        if (final_stop) speed_target = 0.0;

        double acceleration_command =
            tracker.speed_gain * (speed_target - speed);
        if (speed > speed_target + 0.01)
            acceleration_command =
                std::min(acceleration_command, -braking_decel);
        if (final_stop && speed > tracker.stopped_speed_mps)
            acceleration_command = -vehicle.max_decel_mps2;
        acceleration_command = std::clamp(
            acceleration_command, -vehicle.max_decel_mps2,
            vehicle.max_accel_mps2);
        const double throttle =
            acceleration_command > 0.0
                ? acceleration_command / vehicle.max_accel_mps2
                : 0.0;
        const double brake =
            acceleration_command < 0.0
                ? -acceleration_command / vehicle.max_decel_mps2
                : 0.0;

        speed = std::max(
            0.0, speed + acceleration_command * vehicle.dt_s);
        const double yaw_rate =
            speed * std::tan(steering) / vehicle.wheelbase_m;
        const double mid_yaw = pose.yaw + yaw_rate * vehicle.dt_s * 0.5;
        pose.x += speed * std::cos(mid_yaw) * vehicle.dt_s;
        pose.y += speed * std::sin(mid_yaw) * vehicle.dt_s;
        pose.yaw = wrapAngle(pose.yaw + yaw_rate * vehicle.dt_s);

        const auto after =
            impl_->project(route, pose, std::max(0.0, projection.s - 0.75));
        append_step(step, after, throttle, brake);
        minimum_progress = std::min(minimum_progress, after.s);
        remaining = std::max(0.0, route.length_m - after.s);
        if (!impl_->footprintOnRoad(pose, vehicle)) {
            result.collision = true;
            result.status = "Vehicle footprint left mapped road";
            break;
        }
        if (std::abs(after.cross_track) > tracker.max_cross_track_m) {
            result.status = "Cross-track error exceeded limit";
            break;
        }
        if (remaining <= vehicle.goal_tolerance_m &&
            speed <= tracker.stopped_speed_mps) {
            result.reached = true;
            result.status = "Reached";
            break;
        }
    }
    if (result.status.empty())
        result.status = result.reached ? "Reached" : "Step limit reached";
    result.elapsed_s = double(result.steps.back().step) * vehicle.dt_s;
    result.route_error_m = maximum_progress >= route.length_m
                               ? 0.0
                               : route.length_m - maximum_progress;
    result.goal_error_m = std::hypot(
        pose.x - route.points.back().x, pose.y - route.points.back().y);
    (void)minimum_progress;
    return result;
}

}  // namespace lidar_core::nodes::navigation
