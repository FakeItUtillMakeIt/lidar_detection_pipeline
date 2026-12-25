#include "global_navigation.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace lidar_core::nodes::navigation {

GlobalRoute loadRouteCsv(const std::string& path, const std::string& frame) {
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line) || line != "index,x,y,z,clearance_m,heading_rad,arc_length_m")
        throw std::invalid_argument("Cannot read navigation route header: " + path);
    GlobalRoute route;
    route.frame = frame;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        RoutePoint p;
        size_t index;
        char comma;
        auto field = [&](double& value) {
            return (row >> comma) && comma == ',' && (row >> value) && std::isfinite(value);
        };
        if (!(row >> index) || index != route.points.size() ||
            !field(p.x) || !field(p.y) || !field(p.z) || !field(p.clearance_m) ||
            !field(p.heading) || !field(p.arc_length_m) || !(row >> std::ws).eof() ||
            (index == 0 ? p.arc_length_m != 0 : p.arc_length_m <= route.length_m))
            throw std::invalid_argument("Invalid route row " + std::to_string(route.points.size() + 2));
        if (index > 0) {
            const auto& prev = route.points.back();
            const double chord = std::hypot(p.x - prev.x, p.y - prev.y);
            if (chord < 1e-6 || chord > p.arc_length_m - route.length_m + 1e-5)
                throw std::invalid_argument("Invalid route geometry");
        }
        route.points.push_back(p);
        route.length_m = p.arc_length_m;
    }
    if (input.bad() || route.points.size() < 2)
        throw std::invalid_argument("Incomplete navigation route");
    route.feasible = true;
    route.status = "Loaded";
    return route;
}

GlobalRouteTracker::Projection GlobalRouteTracker::project(
    const GlobalRoute& route, const Pose2D& pose, double previous_s, double lookahead_m) {
    if (route.points.empty()) throw std::invalid_argument("Cannot match an empty route");
    if (!(std::isfinite(lookahead_m) && lookahead_m >= 0))
        throw std::invalid_argument("Invalid route lookahead");
    const double minimum_s = std::clamp(previous_s - 0.75, 0.0, route.length_m);
    Projection best;
    if (route.points.size() == 1) {
        const auto& p = route.points.front();
        best = {p.x, p.y, 1.0, 0.0, 0.0,
                pose.y - p.y, 0};
        return best;
    }
    double best_distance = std::numeric_limits<double>::infinity();
    const auto first = std::lower_bound(route.points.begin(), route.points.end(), minimum_s,
        [](const RoutePoint& point, double value) { return point.arc_length_m < value; });
    const size_t start = first == route.points.begin() ? 0 : size_t(first - route.points.begin() - 1);
    for (size_t i = start; i + 1 < route.points.size(); ++i) {
        if (previous_s >= 0 && route.points[i].arc_length_m > previous_s + lookahead_m) break;
        const auto& a = route.points[i];
        const auto& b = route.points[i + 1];
        const double dx = b.x - a.x;
        const double dy = b.y - a.y;
        const double len2 = dx * dx + dy * dy;
        if (len2 <= 1e-12) continue;
        const double span = b.arc_length_m - a.arc_length_m;
        if (span <= 0) continue;
        const double lower = std::clamp((minimum_s - a.arc_length_m) / span, 0.0, 1.0);
        const double upper = previous_s < 0 ? 1.0 :
            std::clamp((previous_s + lookahead_m - a.arc_length_m) / span, lower, 1.0);
        const double t = std::clamp(
            ((pose.x - a.x) * dx + (pose.y - a.y) * dy) / len2, lower, upper);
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

Position2D GlobalRouteTracker::pointAt(const GlobalRoute& route, double s) {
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

Position2D GlobalRouteTracker::localTarget(
    const GlobalRoute& route, const Pose2D& pose, double progress, double speed,
    const RouteTrackerConfig& tracker, double offset) {
    const double lookahead = std::clamp(
        tracker.lookahead_min_m + tracker.lookahead_speed_gain_s * speed,
        tracker.lookahead_min_m, tracker.lookahead_max_m);
    const double s = std::min(route.length_m, progress + lookahead);
    const auto target = pointAt(route, s);
    const auto behind = pointAt(route, s - 0.5);
    const double heading = std::atan2(target.y - behind.y, target.x - behind.x);
    // Fade lateral alternatives into the same destination.
    offset *= std::clamp((route.length_m - s) / 5.0, 0.0, 1.0);
    const double dx = target.x - pose.x - offset * std::sin(heading);
    const double dy = target.y - pose.y + offset * std::cos(heading);
    return {dx * std::cos(pose.yaw) + dy * std::sin(pose.yaw),
            dy * std::cos(pose.yaw) - dx * std::sin(pose.yaw)};
}

}  // namespace lidar_core::nodes::navigation
