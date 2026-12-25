#include "navigation_overlay.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace lidar_core::nodes::view {
namespace {

using Csv = std::vector<std::vector<std::string>>;

Csv readCsv(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open navigation overlay CSV: " + path);
    Csv rows;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) fields.push_back(field);
        if (line.back() == ',') fields.emplace_back();
        rows.push_back(std::move(fields));
    }
    if (rows.size() < 2) throw std::runtime_error("Navigation overlay CSV needs data: " + path);
    return rows;
}

std::unordered_map<std::string, size_t> columns(const Csv& rows) {
    std::unordered_map<std::string, size_t> out;
    for (size_t i = 0; i < rows.front().size(); ++i) out[rows.front()[i]] = i;
    return out;
}

float value(const Csv& rows, size_t row, const std::unordered_map<std::string, size_t>& columns,
            const char* name) {
    const auto it = columns.find(name);
    if (it == columns.end() || it->second >= rows[row].size())
        throw std::runtime_error(std::string("Missing navigation overlay column: ") + name);
    try {
        size_t used = 0;
        const float result = std::stof(rows[row][it->second], &used);
        if (used != rows[row][it->second].size() || !std::isfinite(result))
            throw std::invalid_argument("invalid");
        return result;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid navigation overlay value: ") + name);
    }
}

}  // namespace

std::shared_ptr<NavigationOverlay> NavigationOverlay::load(
    const std::string& route_csv, const std::string& trajectory_csv,
    const std::string& summary_json, const std::string& local_csv) {
    if (route_csv.empty() || trajectory_csv.empty())
        throw std::invalid_argument("Navigation overlay requires route and trajectory CSV files");
    auto overlay = std::make_shared<NavigationOverlay>();
    const auto route_rows = readCsv(route_csv);
    const auto route_columns = columns(route_rows);
    for (size_t row = 1; row < route_rows.size(); ++row) {
        NavigationRoutePoint point;
        point.x = value(route_rows, row, route_columns, "x");
        point.y = value(route_rows, row, route_columns, "y");
        point.z = value(route_rows, row, route_columns, "z");
        point.arc = value(route_rows, row, route_columns, "arc_length_m");
        point.clearance = value(route_rows, row, route_columns, "clearance_m");
        if (point.clearance < 0.0f ||
            (!overlay->route_.empty() && point.arc <= overlay->route_.back().arc))
            throw std::runtime_error("Navigation route arc must be strictly increasing");
        overlay->route_.push_back(point);
    }
    if (overlay->route_.size() < 2 || std::abs(overlay->route_.front().arc) > 1e-5f)
        throw std::runtime_error("Navigation route needs at least two ordered points");

    const auto trajectory_rows = readCsv(trajectory_csv);
    const auto trajectory_columns = columns(trajectory_rows);
    for (size_t row = 1; row < trajectory_rows.size(); ++row) {
        NavigationOverlay::Sample sample;
        if (trajectory_columns.count("time_s")) {
            sample.time = value(trajectory_rows, row, trajectory_columns, "time_s");
            if (row == 1 ? sample.time != 0 : sample.time <= overlay->trajectory_.back().time)
                throw std::runtime_error("Navigation time must start at zero and strictly increase");
        }
        sample.route_s = value(trajectory_rows, row, trajectory_columns, "route_s");
        sample.x = value(trajectory_rows, row, trajectory_columns, "x");
        sample.y = value(trajectory_rows, row, trajectory_columns, "y");
        sample.yaw = value(trajectory_rows, row, trajectory_columns, "yaw_rad");
        sample.speed = value(trajectory_rows, row, trajectory_columns, "speed_mps");
        sample.steering = value(trajectory_rows, row, trajectory_columns, "steering_rad");
        sample.cross_track =
            value(trajectory_rows, row, trajectory_columns, "cross_track_m");
        if (sample.speed < 0.0f ||
            (!overlay->trajectory_.empty() &&
             sample.route_s < overlay->trajectory_.back().route_s - 1e-5f))
            throw std::runtime_error("Navigation trajectory progress must be monotonic");
        overlay->trajectory_.push_back(sample);
    }
    if (overlay->trajectory_.empty())
        throw std::runtime_error("Navigation trajectory is empty");

    if (!local_csv.empty()) {
        const auto rows = readCsv(local_csv);
        const auto fields = columns(rows);
        const auto& samples = overlay->trajectory_;
        overlay->plans_.resize(samples.size());
        auto worldPoint = [&](float x, float y) {
            const float arc = overlay->progress_at(x, y);
            return cv::Vec3f{x, y, overlay->pose_at_progress(arc).z};
        };
        size_t previous = 0;
        for (size_t row = 1; row < rows.size(); ++row) {
            const float index = value(rows, row, fields, "step");
            if (index < 0 || index >= samples.size() || index != std::floor(index))
                throw std::runtime_error("Invalid local plan step");
            const size_t step = size_t(index);
            if (step < previous || step > previous + 1 || (row == 1 && step != 0) ||
                value(trajectory_rows, step + 1, trajectory_columns, "step") != index)
                throw std::runtime_error("Local plan and trajectory steps do not match");
            previous = step;
            auto& plan = overlay->plans_[step];
            const auto& pose = samples[step];
            const float time = value(rows, row, fields, "time_ahead_s");
            if (time <= plan.horizon_s)
                throw std::runtime_error("Local plan times must increase");
            const float x = value(rows, row, fields, "x");
            const float y = value(rows, row, fields, "y");
            if (plan.points.empty()) {
                if (step + 1 < samples.size() &&
                    std::hypot(x - samples[step+1].x, y - samples[step+1].y) > .01f)
                    throw std::runtime_error("Local plan does not match executed trajectory");
                const float forward = value(trajectory_rows, step + 1, trajectory_columns, "target_forward_m");
                const float left = value(trajectory_rows, step + 1, trajectory_columns, "target_left_m");
                const float c = std::cos(pose.yaw), s = std::sin(pose.yaw);
                plan.target = worldPoint(pose.x + c * forward - s * left,
                                         pose.y + s * forward + c * left);
                plan.points.push_back(worldPoint(pose.x, pose.y));
            }
            plan.points.push_back(worldPoint(x, y));
            plan.horizon_s = time;
        }
        if (previous + 2 < samples.size())
            throw std::runtime_error("Incomplete local plan sequence");
    }

    std::filesystem::path summary_path(summary_json);
    if (summary_path.empty())
        summary_path = std::filesystem::path(route_csv).parent_path() / "summary.json";
    if (!summary_path.empty() && std::filesystem::is_regular_file(summary_path)) {
        std::ifstream input(summary_path);
        nlohmann::json summary;
        input >> summary;
        if (summary.contains("recording_duration_s")) {
            const auto& duration = summary.at("recording_duration_s");
            if (!duration.is_number() ||
                !std::isfinite(duration.get<double>()) || duration.get<double>() < 0.0)
                throw std::runtime_error("Invalid navigation recording_duration_s");
            overlay->recording_duration_ = duration.get<double>();
        }
        if (summary.contains("vehicle")) {
            const auto& vehicle = summary.at("vehicle");
            overlay->vehicle_length_ =
                vehicle.value("length_m", overlay->vehicle_length_);
            overlay->vehicle_width_ =
                vehicle.value("width_m", overlay->vehicle_width_);
        }
        if (!(overlay->vehicle_length_ > 1.0f && overlay->vehicle_length_ < 20.0f &&
              overlay->vehicle_width_ > 0.5f && overlay->vehicle_width_ < 6.0f))
            throw std::runtime_error("Invalid navigation vehicle dimensions");
    } else if (!summary_json.empty()) {
        throw std::runtime_error("Cannot open navigation summary: " + summary_json);
    }
    return overlay;
}

const NavigationLocalPlan* NavigationOverlay::local_at_progress(float progress) const {
    if (plans_.empty() || progress < trajectory_.front().route_s) return nullptr;
    const auto next = std::upper_bound(trajectory_.begin(), trajectory_.end(), progress,
        [](float s, const Sample& sample) { return s < sample.route_s; });
    const auto& plan = plans_[size_t(next - trajectory_.begin() - 1)];
    return plan.points.empty() ? nullptr : &plan;
}

float NavigationOverlay::progress_at(float x, float y) const {
    if (route_.size() < 2) return 0.0f;
    float best = std::numeric_limits<float>::infinity();
    float progress = 0.0f;
    for (size_t i = 1; i < route_.size(); ++i) {
        const auto& a = route_[i - 1];
        const auto& b = route_[i];
        const float dx = b.x - a.x, dy = b.y - a.y;
        const float length2 = dx * dx + dy * dy;
        if (length2 <= 1e-12f) continue;
        const float t =
            std::clamp(((x - a.x) * dx + (y - a.y) * dy) / length2, 0.0f, 1.0f);
        const float px = a.x + dx * t, py = a.y + dy * t;
        const float distance = (x - px) * (x - px) + (y - py) * (y - py);
        if (distance < best) {
            best = distance;
            progress = a.arc + t * (b.arc - a.arc);
        }
    }
    return progress;
}

NavigationVehiclePose NavigationOverlay::pose_at_progress(float progress) const {
    if (route_.size() < 2 || trajectory_.empty())
        throw std::runtime_error("Navigation overlay is not initialized");
    progress = std::clamp(progress, 0.0f, length());
    const auto& trajectory = trajectory_;
    auto sample_it = std::lower_bound(
        trajectory.begin(), trajectory.end(), progress,
        [](const Sample& sample, float s) { return sample.route_s < s; });
    size_t next = std::min(trajectory.size() - 1, size_t(sample_it - trajectory.begin()));
    size_t previous = next ? next - 1 : 0;
    const auto& a = trajectory[previous];
    const auto& b = trajectory[next];
    const float span = b.route_s - a.route_s;
    const float t = span > 1e-8f ? std::clamp((progress - a.route_s) / span, 0.0f, 1.0f)
                                 : 0.0f;
    return interpolate(next, t, progress);
}

NavigationVehiclePose NavigationOverlay::pose_at_time(float time) const {
    if (duration() < 0 || !std::isfinite(time))
        throw std::invalid_argument("Time replay requires time_s and a finite timestamp");
    time = std::clamp(time, 0.f, duration());
    auto it = std::lower_bound(trajectory_.begin(), trajectory_.end(), time,
        [](const Sample& sample, float t) { return sample.time < t; });
    const size_t next = it - trajectory_.begin();
    const auto& a = trajectory_[next ? next - 1 : 0];
    const float t = next ? (time - a.time) / (it->time - a.time) : 0;
    return interpolate(next, t, a.route_s + t * (it->route_s - a.route_s));
}

const NavigationLocalPlan* NavigationOverlay::local_at_time(float time) const {
    if (plans_.empty() || duration() < 0 || !(time >= 0 && time <= duration())) return nullptr;
    auto next = std::upper_bound(trajectory_.begin(), trajectory_.end(), time,
        [](float t, const Sample& sample) { return t < sample.time; });
    const auto& plan = plans_[size_t(next - trajectory_.begin() - 1)];
    return plan.points.empty() ? nullptr : &plan;
}

NavigationVehiclePose NavigationOverlay::interpolate(size_t next, float t, float progress) const {
    const auto& a = trajectory_[next ? next - 1 : 0];
    const auto& b = trajectory_[next];
    auto route_it = std::upper_bound(
        route_.begin(), route_.end(), progress,
        [](float s, const NavigationRoutePoint& point) { return s < point.arc; });
    const size_t route_next =
        std::min(route_.size() - 1,
                 size_t(route_it - route_.begin()));
    const size_t route_prev = route_next ? route_next - 1 : 0;
    const auto& ra = route_[route_prev];
    const auto& rb = route_[route_next];
    const float route_fraction =
        rb.arc > ra.arc ? std::clamp((progress - ra.arc) / (rb.arc - ra.arc), 0.0f, 1.0f)
                        : 0.0f;
    const float z = ra.z + (rb.z - ra.z) * route_fraction;

    auto mix = [t](float x, float y) { return x + (y - x) * t; };
    NavigationVehiclePose out;
    out.x = mix(a.x, b.x);
    out.y = mix(a.y, b.y);
    out.z = z;
    out.yaw = a.yaw + std::remainder(b.yaw - a.yaw, float(2.0 * CV_PI)) * t;
    out.speed = mix(a.speed, b.speed);
    out.steering = mix(a.steering, b.steering);
    out.route_s = progress;
    out.cross_track = mix(a.cross_track, b.cross_track);
    return out;
}

}  // namespace lidar_core::nodes::view
