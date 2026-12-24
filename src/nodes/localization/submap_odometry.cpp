#include "submap_odometry.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lidar_core::nodes {
namespace {
using Point = core::PointXYZI;
using Vec = Eigen::Vector3f;
using Mat = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;
using Pose = Eigen::Isometry3f;
Vec xyz(const Point& p) { return {p.x, p.y, p.z}; }

struct Plane {
    Vec center = Vec::Zero();
    Vec normal = Vec::Zero();
    Eigen::Matrix3f moment = Eigen::Matrix3f::Zero();
    int count = 0;
    void add(const Vec& p) {
        ++count;
        center += p;
        moment.noalias() += p * p.transpose();
    }
    bool fit() {
        if (count < 6) return false;
        center /= count;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(moment / count -
                                                           center * center.transpose());
        if (eig.info() != Eigen::Success || eig.eigenvalues()[1] < .004f ||
            eig.eigenvalues()[0] > .15f * eig.eigenvalues()[1])
            return false;
        normal = eig.eigenvectors().col(0);
        return true;
    }
};

// Dense index, sparse plane storage. The grid is local to the previous scan.
class SurfaceGrid {
    static constexpr float cell = 1.5f;
    static constexpr int side = 96, depth = 24;
    std::vector<int> index_ = std::vector<int>(side * side * depth, -1);
    std::vector<Plane> planes_;
    static int key(int x, int y, int z) { return (x * side + y) * depth + z; }
    static Eigen::Vector3i grid(const Vec& p, float offset) {
        return ((p / cell + Vec(side / 2, side / 2, depth / 2)).array() + offset)
            .floor()
            .cast<int>();
    }
    static bool inside(int x, int y, int z) {
        return unsigned(x) < side && unsigned(y) < side && unsigned(z) < depth;
    }

public:
    explicit SurfaceGrid(const std::deque<std::vector<Point>>& scans) {
        for (const auto& scan : scans)
            for (const auto& p : scan) {
                auto g = grid(xyz(p), 0);
                if (!inside(g.x(), g.y(), g.z())) continue;
                int& id = index_[key(g.x(), g.y(), g.z())];
                if (id < 0) {
                    id = int(planes_.size());
                    planes_.emplace_back();
                }
                planes_[id].add(xyz(p));
            }
        for (auto& id : index_)
            if (id >= 0 && !planes_[id].fit()) id = -1;
    }
    const Plane* closest(const Vec& p, float radius) const {
        const auto g = grid(p, -.5f);
        float best = radius * radius;
        const Plane* match = nullptr;
        for (int x = g.x(); x <= g.x() + 1; ++x)
            for (int y = g.y(); y <= g.y() + 1; ++y)
                for (int z = g.z(); z <= g.z() + 1; ++z) {
                    if (!inside(x, y, z)) continue;
                    const int id = index_[key(x, y, z)];
                    if (id < 0) continue;
                    const auto& plane = planes_[id];
                    const float d = (p - plane.center).squaredNorm();
                    if (d < best) {
                        best = d;
                        match = &plane;
                    }
                }
        return match;
    }
};

// Correlate occupied columns above the road to initialize the first
// displacement, before constant-velocity prediction is available.
Pose bootstrap(const std::vector<Point>& scan, const std::vector<Point>& prev, float limit) {
    constexpr int side = 256;
    std::vector<unsigned char> occupied(side * side);
    auto bin = [](float v) { return int(std::floor(v * 2)) + side / 2; };
    for (auto& p : prev)
        if (p.z > -1.2f) {
            int x = bin(p.x), y = bin(p.y);
            if (unsigned(x) < side && unsigned(y) < side) occupied[x * side + y] = 1;
        }
    std::vector<Vec> samples;
    for (auto& p : scan)
        if (p.z > -1.2f) samples.push_back(xyz(p));
    int best = 0;
    Pose result = Pose::Identity();
    const int n = int(2 * limit);
    for (int a = -3; a <= 3; ++a) {
        Eigen::AngleAxisf yaw(a * .035f, Vec::UnitZ());
        std::vector<Eigen::Vector2i> bins;
        const auto size = std::min<size_t>(768, samples.size());
        for (size_t i = 0; i < size; ++i) {
            Vec q = yaw * samples[i * samples.size() / size];
            bins.emplace_back(bin(q.x()), bin(q.y()));
        }
        for (int dx = -n; dx <= n; ++dx)
            for (int dy = -n; dy <= n; ++dy) {
                if (dx * dx + dy * dy > n * n) continue;
                int score = 0;
                for (const auto& b : bins) {
                    int x = b.x() + dx, y = b.y() + dy;
                    if (unsigned(x) < side && unsigned(y) < side) score += occupied[x * side + y];
                }
                if (score > best) {
                    best = score;
                    result.linear() = yaw.toRotationMatrix();
                    result.translation() = Vec(.5f * dx, .5f * dy, 0);
                }
            }
    }
    return result;
}
}  // namespace

SubmapOdometry::SubmapOdometry(LidarOdometryConfig cfg) : config_(cfg) {
    if (!(cfg.max_range > 0 && cfg.max_range <= 60 && cfg.max_translation > 0 &&
          cfg.max_translation <= 12 && cfg.max_correspondence > 0 && cfg.min_points >= 6 &&
          cfg.max_points >= cfg.min_points && cfg.max_iterations > 0 && cfg.max_rotation_deg > 0))
        throw std::invalid_argument("Invalid submap odometry limits");
}

LidarOdometryResult SubmapOdometry::estimate(const std::vector<Point>& input) {
    LidarOdometryResult out;
    out.degraded = true;
    std::vector<Point> scan;
    scan.reserve(input.size());
    for (const auto& p : input) {
        float r2 = xyz(p).squaredNorm();
        if (r2 > 4 && r2 < config_.max_range * config_.max_range) scan.push_back(p);
    }
    if (int(scan.size()) < config_.min_points) return out;
    if (!scans_.empty()) {
        SurfaceGrid grid(scans_);
        Pose pose = Pose::Identity();
        if (scans_.size() == 1)
            pose = bootstrap(scan, scans_.back(), config_.max_translation);
        else
            pose.matrix() = Eigen::Map<const Mat>(velocity_.data());
        // Spread samples across the entire scan. A fixed integer stride
        // can repeatedly select the same laser ring or surface.
        const size_t size = std::min<size_t>(scan.size(), config_.max_points);
        // Score the final transform as well as the initial linearizations.
        bool converged = false;
        for (int iter = 0;; ++iter) {
            const bool verify = converged || iter == config_.max_iterations;
            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
            int count = 0;
            double squared = 0;
            for (size_t i = 0; i < size; ++i) {
                Vec p = pose * xyz(scan[i * scan.size() / size]);
                auto plane = grid.closest(p, config_.max_correspondence);
                if (!plane) continue;
                const Vec& n = plane->normal;
                const double e = n.dot(p - plane->center);
                if (std::abs(e) > (!verify && iter < 3 ? .8 : .35)) continue;
                // Cauchy loss with a 12.5 cm scale suppresses moving returns.
                const double w = 1 / (1 + e * e * 64);
                Eigen::Matrix<double, 6, 1> J;
                J << p.cross(n).cast<double>(), n.cast<double>();
                H.noalias() += w * J * J.transpose();
                b.noalias() -= w * e * J;
                squared += e * e;
                if (verify && p.z() > -1.2f && std::abs(n.z()) < .7f && std::abs(e) < .15)
                    ++out.structure_matches;
                ++count;
            }
            out.correspondences = count;
            if (count < config_.min_points || size_t(count) < size / 5) return out;
            out.fitness = std::sqrt(squared / count);
            const auto solver = H.ldlt();
            if (solver.info() != Eigen::Success || solver.vectorD().minCoeff() < .001 * count)
                return out;
            if (verify) break;
            Eigen::Matrix<float, 6, 1> delta = solver.solve(b).cast<float>();
            if (!delta.allFinite() || delta.norm() > 2) return out;
            Pose step = Pose::Identity();
            const Vec omega = delta.head<3>();
            if (omega.norm() > 1e-8f)
                step.linear() =
                    Eigen::AngleAxisf(omega.norm(), omega.normalized()).toRotationMatrix();
            step.translation() = delta.tail<3>();
            pose = step * pose;
            converged = delta.norm() < config_.convergence_threshold;
        }
        if (out.fitness > .16f || pose.translation().norm() > config_.max_translation ||
            Eigen::AngleAxisf(pose.linear()).angle() > config_.max_rotation_deg * .017453293f)
            return out;
        Eigen::Map<Mat>(out.transform.data()) = pose.matrix();
        velocity_ = out.transform;
        if (scans_.size() >= 4) scans_.pop_front();
        const Pose inverse = pose.inverse();
        for (auto& old : scans_)
            for (auto& p : old) {
                Vec q = inverse * xyz(p);
                p = {q.x(), q.y(), q.z(), p.intensity};
            }
    }
    scans_.push_back(std::move(scan));
    out.success = true;
    out.degraded = false;
    return out;
}
}  // namespace lidar_core::nodes
