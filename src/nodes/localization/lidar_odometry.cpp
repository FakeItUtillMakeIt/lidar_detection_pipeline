// src/nodes/localization/lidar_odometry.cpp
#include "lidar_odometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SVD>

#include "3rd_party/log_mgr/log_mgr.h"

namespace lidar_core {
namespace nodes {

namespace {

struct VoxelKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    bool operator<(const VoxelKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const {
        const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(k.x));
        const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(k.y));
        const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(k.z));
        uint64_t h = ux * 73856093ULL ^ uy * 19349663ULL ^ uz * 83492791ULL;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct VoxelAccum {
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    int count = 0;
};

std::vector<Eigen::Vector3f> downsampleCloud(
    const std::vector<core::PointXYZI>& points, const LidarOdometryConfig& cfg) {
    const float voxel = cfg.voxel_size > 1e-4f ? cfg.voxel_size : 0.4f;
    const float max_range_sq = cfg.max_range > 0.0f ? cfg.max_range * cfg.max_range
                                                     : std::numeric_limits<float>::max();
    std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> voxels;
    voxels.reserve(points.size() / 2 + 1);
    for (const auto& p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            continue;
        }
        const float r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (r2 > max_range_sq) continue;
        VoxelKey key;
        key.x = static_cast<int>(std::floor(p.x / voxel));
        key.y = static_cast<int>(std::floor(p.y / voxel));
        key.z = static_cast<int>(std::floor(p.z / voxel));
        auto& acc = voxels[key];
        acc.sx += p.x;
        acc.sy += p.y;
        acc.sz += p.z;
        acc.count += 1;
    }
    std::vector<std::pair<VoxelKey, VoxelAccum>> entries;
    entries.reserve(voxels.size());
    for (const auto& kv : voxels) {
        entries.push_back(kv);
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<Eigen::Vector3f> out;
    const size_t total = entries.size();
    const size_t limit = (cfg.max_points > 0)
                             ? std::min(total, static_cast<size_t>(cfg.max_points))
                             : total;
    out.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        const size_t idx = (limit == total) ? i : (i * total) / limit;
        const auto& acc = entries[idx].second;
        if (acc.count <= 0) continue;
        out.emplace_back(static_cast<float>(acc.sx / acc.count),
                         static_cast<float>(acc.sy / acc.count),
                         static_cast<float>(acc.sz / acc.count));
    }
    return out;
}

Eigen::Vector3f centroid(const std::vector<Eigen::Vector3f>& points) {
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    for (const auto& p : points) sum += p;
    if (!points.empty()) {
        sum /= static_cast<float>(points.size());
    }
    return sum;
}

core::Transform4f toTransform(const Eigen::Matrix3f& R, const Eigen::Vector3f& t) {
    core::Transform4f out = core::identityTransform();
    out[0] = R(0, 0);
    out[1] = R(0, 1);
    out[2] = R(0, 2);
    out[3] = t.x();
    out[4] = R(1, 0);
    out[5] = R(1, 1);
    out[6] = R(1, 2);
    out[7] = t.y();
    out[8] = R(2, 0);
    out[9] = R(2, 1);
    out[10] = R(2, 2);
    out[11] = t.z();
    return out;
}

Eigen::Matrix3f rotationOf(const core::Transform4f& t) {
    Eigen::Matrix3f R;
    R << t[0], t[1], t[2],
         t[4], t[5], t[6],
         t[8], t[9], t[10];
    return R;
}

Eigen::Vector3f translationOf(const core::Transform4f& t) {
    return Eigen::Vector3f(t[3], t[7], t[11]);
}

float rotationAngleDeg(const Eigen::Matrix3f& R) {
    const double trace = static_cast<double>(R.trace());
    const double c = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
    return static_cast<float>(std::acos(c) * 180.0 / M_PI);
}

class NearestNeighborGrid {
public:
    NearestNeighborGrid(const std::vector<Eigen::Vector3f>& points, float cell_size)
        : points_(points), cell_size_(cell_size > 1e-4f ? cell_size : 0.5f) {
        cells_.reserve(points_.size());
        for (size_t i = 0; i < points_.size(); ++i) {
            cells_[keyOf(points_[i])].push_back(static_cast<int>(i));
        }
    }

    int nearest(const Eigen::Vector3f& query, float max_dist_sq) const {
        int idx = -1;
        float d2 = max_dist_sq;
        nearestWithDistance(query, max_dist_sq, idx, d2);
        return idx;
    }

    bool nearestWithDistance(const Eigen::Vector3f& query, float max_dist_sq,
                             int& out_idx, float& out_d2) const {
        const VoxelKey center = keyOf(query);
        const int radius = 1;
        int best_idx = -1;
        float best_d2 = max_dist_sq;
        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dz = -radius; dz <= radius; ++dz) {
                    VoxelKey key{center.x + dx, center.y + dy, center.z + dz};
                    auto it = cells_.find(key);
                    if (it == cells_.end()) continue;
                    for (int idx : it->second) {
                        const float d2 = (points_[static_cast<size_t>(idx)] - query).squaredNorm();
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_idx = idx;
                        }
                    }
                }
            }
        }
        out_idx = best_idx;
        out_d2 = best_d2;
        return best_idx >= 0;
    }

private:
    VoxelKey keyOf(const Eigen::Vector3f& p) const {
        return VoxelKey{static_cast<int>(std::floor(p.x() / cell_size_)),
                        static_cast<int>(std::floor(p.y() / cell_size_)),
                        static_cast<int>(std::floor(p.z() / cell_size_))};
    }

    const std::vector<Eigen::Vector3f>& points_;
    float cell_size_;
    std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> cells_;
};

bool runIcp(const std::vector<Eigen::Vector3f>& source,
            const std::vector<Eigen::Vector3f>& target,
            const core::Transform4f& initial_guess,
            const LidarOdometryConfig& cfg,
            core::Transform4f& out_transform,
            float& out_fitness,
            int& out_correspondences) {
    const float max_corr = cfg.max_correspondence > 0.0f ? cfg.max_correspondence : 1.0f;
    const float max_dist_sq = max_corr * max_corr;
    const int max_iterations = std::max(1, cfg.max_iterations);
    const float convergence = cfg.convergence_threshold >= 0.0f
                                  ? cfg.convergence_threshold
                                  : 1e-4f;
    NearestNeighborGrid grid(target, std::max(max_corr, cfg.voxel_size));
    core::Transform4f T = initial_guess;
    out_correspondences = 0;

    // Coarse yaw search (relative to the predicted heading) to escape local
    // minima on large angular jumps; small heading corrections keep the
    // existing prediction (translation/odometry prior) untouched.
    if (source.size() >= 3 && target.size() >= 3) {
        const double pi = std::acos(-1.0);
        const double initial_yaw =
            std::atan2(static_cast<double>(T[4]), static_cast<double>(T[0]));
        const Eigen::Vector3f cs = centroid(source);
        const Eigen::Vector3f ct = centroid(target);
        const size_t subset_size =
            std::min<size_t>(192, source.size());
        std::vector<Eigen::Vector3f> subset;
        subset.reserve(subset_size);
        for (size_t i = 0; i < subset_size; ++i) {
            const size_t idx = (subset_size == source.size())
                                   ? i
                                   : (i * source.size()) / subset_size;
            subset.push_back(source[idx]);
        }
        const double step_deg = 10.0;
        const int max_k = static_cast<int>(180.0 / step_deg);
        double best_cost = std::numeric_limits<double>::infinity();
        double best_yaw = initial_yaw;
        auto evaluate = [&](double yaw) {
            const float c = static_cast<float>(std::cos(yaw));
            const float s = static_cast<float>(std::sin(yaw));
            Eigen::Matrix3f R;
            R << c, -s, 0.0f, s, c, 0.0f, 0.0f, 0.0f, 1.0f;
            const Eigen::Vector3f t = ct - R * cs;
            double cost = 0.0;
            for (const auto& p : subset) {
                const Eigen::Vector3f q = R * p + t;
                int nn_idx = -1;
                float d2 = max_dist_sq;
                if (!grid.nearestWithDistance(q, max_dist_sq, nn_idx, d2)) {
                    cost += static_cast<double>(max_dist_sq);
                } else {
                    cost += static_cast<double>(d2);
                }
            }
            return cost / static_cast<double>(subset.size());
        };
        const double initial_cost = evaluate(initial_yaw);
        best_cost = initial_cost;
        for (int k = 1; k <= max_k; ++k) {
            const double delta = static_cast<double>(k) * step_deg * pi / 180.0;
            for (double signed_delta : {delta, -delta}) {
                const double candidate = initial_yaw + signed_delta;
                const double cost = evaluate(candidate);
                if (cost < best_cost - 1e-9) {
                    best_cost = cost;
                    best_yaw = candidate;
                }
            }
        }
        double diff = best_yaw - initial_yaw;
        while (diff > pi) diff -= 2.0 * pi;
        while (diff < -pi) diff += 2.0 * pi;
        const double switch_threshold = 5.0 * pi / 180.0;
        if (std::fabs(diff) > switch_threshold) {
            const float c = static_cast<float>(std::cos(best_yaw));
            const float s = static_cast<float>(std::sin(best_yaw));
            Eigen::Matrix3f R;
            R << c, -s, 0.0f, s, c, 0.0f, 0.0f, 0.0f, 1.0f;
            const Eigen::Vector3f t = ct - R * cs;
            T = toTransform(R, t);
        }
    }

    for (int iter = 0; iter < max_iterations; ++iter) {
        const Eigen::Matrix3f R = rotationOf(T);
        const Eigen::Vector3f t = translationOf(T);
        std::vector<Eigen::Vector3f> src_matched;
        std::vector<Eigen::Vector3f> tgt_matched;
        src_matched.reserve(source.size());
        tgt_matched.reserve(source.size());
        for (const auto& p : source) {
            const Eigen::Vector3f q = R * p + t;
            const int idx = grid.nearest(q, max_dist_sq);
            if (idx >= 0) {
                src_matched.push_back(p);
                tgt_matched.push_back(target[static_cast<size_t>(idx)]);
            }
        }
        out_correspondences = static_cast<int>(src_matched.size());
        if (out_correspondences < cfg.min_points) {
            return false;
        }
        const Eigen::Vector3f cs = centroid(src_matched);
        const Eigen::Vector3f ct = centroid(tgt_matched);
        Eigen::Matrix3f H = Eigen::Matrix3f::Zero();
        for (size_t i = 0; i < src_matched.size(); ++i) {
            H += (src_matched[i] - cs) * (tgt_matched[i] - ct).transpose();
        }
        Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3f U = svd.matrixU();
        Eigen::Matrix3f V = svd.matrixV();
        Eigen::Matrix3f R_new = V * U.transpose();
        if (R_new.determinant() < 0.0f) {
            V.col(2) *= -1.0f;
            R_new = V * U.transpose();
        }
        const Eigen::Vector3f t_new = ct - R_new * cs;
        const core::Transform4f new_T = toTransform(R_new, t_new);
        if (!core::isFiniteTransform(new_T)) {
            return false;
        }
        const float dt = static_cast<float>(
            core::transformTranslationDiff(new_T, T));
        const float dr = static_cast<float>(
            core::transformRotationDiffDeg(new_T, T) * M_PI / 180.0);
        T = new_T;
        if (dt <= convergence && dr <= convergence) {
            break;
        }
    }

    // Final RMSE with the final transform (correspondences from last iteration).
    {
        const Eigen::Matrix3f R = rotationOf(T);
        const Eigen::Vector3f t = translationOf(T);
        double sum_sq = 0.0;
        int count = 0;
        for (const auto& p : source) {
            const Eigen::Vector3f q = R * p + t;
            const int idx = grid.nearest(q, max_dist_sq);
            if (idx >= 0) {
                sum_sq += (target[static_cast<size_t>(idx)] - q).squaredNorm();
                count++;
            }
        }
        out_correspondences = count;
        if (count < cfg.min_points) return false;
        out_fitness = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count)));
    }

    const Eigen::Vector3f translation = translationOf(T);
    const float rotation_deg = rotationAngleDeg(rotationOf(T));
    if (!std::isfinite(translation.x()) || !std::isfinite(translation.y()) ||
        !std::isfinite(translation.z()) || !std::isfinite(rotation_deg)) {
        return false;
    }
    if (translation.norm() > cfg.max_translation) {
        LOG_WARN_FMT("[LidarOdometry] Rejecting ICP translation {:.3f}m > {:.3f}m",
                     translation.norm(), cfg.max_translation);
        return false;
    }
    if (rotation_deg > cfg.max_rotation_deg) {
        LOG_WARN_FMT("[LidarOdometry] Rejecting ICP rotation {:.2f}deg > {:.2f}deg",
                     rotation_deg, cfg.max_rotation_deg);
        return false;
    }
    out_transform = T;
    return true;
}

}  // namespace

LidarOdometry::LidarOdometry(const LidarOdometryConfig& config) : config_(config) {
    if (!std::isfinite(config_.voxel_size) || config_.voxel_size <= 0.0f) {
        config_.voxel_size = 0.4f;
    }
    if (!std::isfinite(config_.max_correspondence) ||
        config_.max_correspondence <= 0.0f) {
        config_.max_correspondence = 1.0f;
    }
    if (config_.max_iterations <= 0) config_.max_iterations = 20;
    if (config_.min_points <= 0) config_.min_points = 50;
    if (config_.max_translation <= 0.0f) config_.max_translation = 2.0f;
    if (config_.max_rotation_deg <= 0.0f) config_.max_rotation_deg = 20.0f;
}

void LidarOdometry::reset() {
    has_previous_ = false;
    has_motion_history_ = false;
    previous_points_.clear();
    last_transform_ = core::identityTransform();
}

LidarOdometryResult LidarOdometry::estimate(
    const std::vector<core::PointXYZI>& current_points) {
    LidarOdometryResult result;
    result.transform = core::identityTransform();
    result.success = false;
    result.degraded = false;

    const std::vector<Eigen::Vector3f> current_eigen = downsampleCloud(current_points, config_);
    if (!has_previous_) {
        if (static_cast<int>(current_eigen.size()) < config_.min_points) {
            result.transform = core::identityTransform();
            result.success = false;
            result.degraded = true;
            return result;
        }
        previous_points_.clear();
        previous_points_.reserve(current_eigen.size());
        for (const auto& p : current_eigen) {
            core::PointXYZI pt;
            pt.x = p.x();
            pt.y = p.y();
            pt.z = p.z();
            pt.intensity = 0.0f;
            previous_points_.push_back(pt);
        }
        has_previous_ = true;
        has_motion_history_ = false;
        last_transform_ = core::identityTransform();
        result.transform = last_transform_;
        result.success = true;
        result.degraded = false;
        result.correspondences = static_cast<int>(current_eigen.size());
        return result;
    }

    std::vector<Eigen::Vector3f> previous_eigen;
    previous_eigen.reserve(previous_points_.size());
    for (const auto& p : previous_points_) {
        previous_eigen.emplace_back(p.x, p.y, p.z);
    }

    if (static_cast<int>(current_eigen.size()) < config_.min_points) {
        result.transform = last_transform_;
        result.success = false;
        result.degraded = true;
        return result;
    }

    core::Transform4f initial = last_transform_;
    if (!has_motion_history_) {
        const Eigen::Vector3f prev_c = centroid(previous_eigen);
        const Eigen::Vector3f curr_c = centroid(current_eigen);
        const Eigen::Vector3f delta = prev_c - curr_c;
        initial = core::identityTransform();
        initial[3] = delta.x();
        initial[7] = delta.y();
        initial[11] = delta.z();
    }

    core::Transform4f estimated = last_transform_;
    float fitness = 0.0f;
    int correspondences = 0;
    const bool ok = runIcp(current_eigen, previous_eigen, initial, config_,
                           estimated, fitness, correspondences);

    // Store the current scan as the next target regardless of ICP success
    // (unless it was too small/empty, which is handled above).
    previous_points_.clear();
    previous_points_.reserve(current_eigen.size());
    for (const auto& p : current_eigen) {
        core::PointXYZI pt;
        pt.x = p.x();
        pt.y = p.y();
        pt.z = p.z();
        pt.intensity = 0.0f;
        previous_points_.push_back(pt);
    }

    result.correspondences = correspondences;
    result.fitness = fitness;
    if (!ok) {
        result.transform = last_transform_;
        result.success = false;
        result.degraded = true;
        LOG_WARN_FMT("[LidarOdometry] ICP failed/degraded (correspondences={})",
                     correspondences);
        return result;
    }

    last_transform_ = estimated;
    has_motion_history_ = true;
    result.transform = estimated;
    result.success = true;
    result.degraded = false;
    return result;
}

}  // namespace nodes
}  // namespace lidar_core
