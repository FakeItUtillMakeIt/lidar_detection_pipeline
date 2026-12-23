#include "history_matcher.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#ifdef LIDAR_SQLITE
#include <sqlite3.h>
#endif

namespace lidar_core::nodes {
namespace {
using Point = core::PointXYZI;
using Mat = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;
using Pose = Eigen::Isometry3f;

Pose matrix(const core::Transform4f& t) {
    Pose p;
    p.matrix() = Eigen::Map<const Mat>(t.data());
    return p;
}

std::vector<Point> readScan(const std::string& path) {
    static_assert(sizeof(Point) == 16);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes > 16000000 || bytes % 16) return {};
    std::vector<Point> points(bytes / 16);
    if (!input.seekg(0).read(reinterpret_cast<char*>(points.data()), bytes)) return {};
    return points;
}

#ifdef LIDAR_SQLITE
using Statement = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;
Statement query(sqlite3* db, const char* sql) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
    return Statement(stmt, sqlite3_finalize);
}

// Require a road label in the historical column close to ground level.
bool roadAt(sqlite3_stmt* tile, const Eigen::Vector3f& position, double res) {
    int x = int(std::floor(position.x() / res)), y = int(std::floor(position.y() / res));
    auto mod = [](int n, int side) { return (n % side + side) % side; };
    for (int z = int(std::floor((position.z() - 2.4) / res));
         z <= int(std::floor((position.z() - 1.2) / res)); ++z) {
        sqlite3_reset(tile);
        sqlite3_bind_int(tile, 1, (x - mod(x, 32)) / 32);
        sqlite3_bind_int(tile, 2, (y - mod(y, 32)) / 32);
        sqlite3_bind_int(tile, 3, (z - mod(z, 16)) / 16);
        if (sqlite3_step(tile) != SQLITE_ROW || sqlite3_column_bytes(tile, 0) != 16384) continue;
        auto labels = static_cast<const unsigned char*>(sqlite3_column_blob(tile, 0));
        if (labels[(mod(x, 32) * 32 + mod(y, 32)) * 16 + mod(z, 16)] == 9) return true;
    }
    return false;
}
#endif
}  // namespace

HistoryMatcher::Descriptor HistoryMatcher::describe(const std::vector<Point>& scan) {
    Descriptor bins{};
    for (const auto& p : scan) {
        float r = std::hypot(p.x, p.y);
        if (!(r > 3 && r < 43 && p.z > -1.2f && p.z < 5)) continue;
        int sector = std::clamp(int((std::atan2(p.y, p.x) + 3.141593f) * 24 / 6.283186f), 0, 23);
        bins[int((r - 3) / 4) * 24 + sector]++;
    }
    float mass = std::accumulate(bins.begin(), bins.end(), 0.f);
    if (mass < 150) return {};
    for (auto& b : bins) b = std::sqrt(b / mass);
    return bins;
}

HistoryMatcher::HistoryMatcher(const std::string& database, const std::string& clouds) {
#ifdef LIDAR_SQLITE
    sqlite3* raw = nullptr;
    int rc = sqlite3_open_v2(database.c_str(), &raw, SQLITE_OPEN_READONLY, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
    if (rc != SQLITE_OK) throw std::runtime_error("Cannot open historical map");
    auto meta = query(raw, "SELECT version,res FROM metadata WHERE id=1");
    if (sqlite3_step(meta.get()) != SQLITE_ROW || sqlite3_column_int(meta.get(), 0) != 1)
        throw std::runtime_error("Unsupported historical map");
    double res = sqlite3_column_double(meta.get(), 1);
    if (!(res >= .01 && res <= 2)) throw std::runtime_error("Invalid map resolution");
    auto tile = query(raw, "SELECT labels FROM tiles WHERE x=? AND y=? AND z=?");
    std::ifstream manifest(std::filesystem::path(clouds).parent_path() / "cameras.json");
    const auto frames = nlohmann::json::parse(manifest).at("frames");
    auto poses = query(
        raw,
        "SELECT frame,x,y,z,yaw,pitch,roll,stamp_ns FROM poses JOIN attitude USING(run,frame) "
        "WHERE run=(SELECT MAX(run) FROM poses) ORDER BY frame");
    while ((rc = sqlite3_step(poses.get())) == SQLITE_ROW) {
        auto get = [&](int k) { return float(sqlite3_column_double(poses.get(), k)); };
        Pose t = Pose::Identity();
        t.translation() = Eigen::Vector3f(get(1), get(2), get(3));
        t.linear() = (Eigen::AngleAxisf(get(4), Eigen::Vector3f::UnitZ()) *
                      Eigen::AngleAxisf(get(5), Eigen::Vector3f::UnitY()) *
                      Eigen::AngleAxisf(get(6), Eigen::Vector3f::UnitX()))
                         .toRotationMatrix();
        if (!t.matrix().allFinite() || t.translation().norm() > 1e6f)
            throw std::runtime_error("Invalid historical pose");
        auto id = sqlite3_column_int64(poses.get(), 0);
        if (id < 0 || size_t(id) != history_.size() || size_t(id) >= frames.size() || frames.at(id).at("frame_id") != id ||
            frames.at(id).at("lidar_timestamp").get<int64_t>() !=
                sqlite3_column_int64(poses.get(), 7) / 1000)
            throw std::runtime_error("Historical pose and LiDAR timestamps differ");
        char filename[64];
        std::snprintf(filename, sizeof(filename), "%06lld.bin",
                      sqlite3_column_int64(poses.get(), 0));
        Keyframe k;
        k.path = (std::filesystem::path(clouds) / filename).string();
        auto scan = readScan(k.path);
        if (scan.empty()) throw std::runtime_error("Missing historical scan " + k.path);
        k.descriptor = describe(scan);
        Eigen::Map<Mat>(k.transform.data()) = t.matrix();
        k.road = roadAt(tile.get(), t.translation(), res);
        history_.push_back(std::move(k));
    }
    if (rc != SQLITE_DONE || history_.empty() || history_.size() != frames.size())
        throw std::runtime_error("Incomplete historical map");
#else
    throw std::runtime_error("History matching requires SQLite3");
#endif
}

void HistoryMatcher::match(const std::vector<Point>& scan, core::EgoPosePacket& pose) {
    const bool continuous = pending_ && last_frame_ + 1 == pose.frame_id;
    pending_ = false;
    pose.relocalized = false;
    pose.map_from_lidar = {};
    pose.road_reference.clear();
    if (!pose.valid || pose.degraded || pose.reset_map) return;
    auto desc = describe(scan);
    auto similarity = [&](const Keyframe& k) {
        return std::inner_product(desc.begin(), desc.end(), k.descriptor.begin(), 0.f);
    };
    size_t best = 0;
    float score = 0;
    for (size_t i = 0; i < history_.size(); ++i) {
        float s = similarity(history_[i]);
        if (s > score) {
            score = s;
            best = i;
        }
    }
    if (score < .90f) return;
    const Pose target = matrix(history_[best].transform);
    for (const auto& k : history_) {
        if (similarity(k) > score - .015f &&
            (matrix(k.transform).translation() - target.translation()).norm() > 8)
            return;
    }
    LidarOdometryConfig cfg;
    cfg.max_translation = 5;
    cfg.max_correspondence = 1.45f;
    cfg.max_points = 3000;
    cfg.min_points = 400;
    cfg.max_iterations = 8;
    SubmapOdometry verifier(cfg);
    if (!verifier.estimate(readScan(history_[best].path)).success) return;
    auto fit = verifier.estimate(scan);
    if (!fit.success || fit.fitness > .10f || fit.correspondences < 1000 ||
        fit.structure_matches < 60) return;
    const Pose localized = target * matrix(fit.transform);
    const Pose alignment = localized * matrix(pose.transform).inverse();
    const Pose predicted =
        continuous ? matrix(last_alignment_) * matrix(pose.transform) : localized;
    pending_ = true;
    last_frame_ = pose.frame_id;
    Eigen::Map<Mat>(last_alignment_.data()) = alignment.matrix();
    if (!continuous || (localized.translation() - predicted.translation()).norm() > .6f ||
        Eigen::AngleAxisf(predicted.linear().transpose() * localized.linear()).angle() > .035f)
        return;
    pose.relocalized = true;
    Eigen::Map<Mat>(pose.map_from_lidar.data()) = localized.matrix();
    // Only follow a contiguous, forward, road-supported section of this visit.
    const Pose local = localized.inverse();
    float last = 0;
    for (size_t i = best; i < history_.size(); ++i) {
        const auto& k = history_[i];
        Eigen::Vector3f pt = local * matrix(k.transform).translation();
        if (pt.x() < last - 1.f && i != best) break;
        if (pt.x() <= last + .2f) continue;
        if (!k.road || pt.x() > 35 || pt.x() - last > 6 || std::abs(pt.y()) > 4 ||
            std::abs(pt.z()) > 2)
            break;
        pose.road_reference.push_back({pt.x(), pt.y()});
        last = pt.x();
    }
}
}  // namespace lidar_core::nodes
