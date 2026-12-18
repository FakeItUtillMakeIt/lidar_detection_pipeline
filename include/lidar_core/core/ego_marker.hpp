// include/lidar_core/core/ego_marker.hpp
#pragma once

#ifdef WITH_OPENCV
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace lidar_core {
namespace core {

// Draw ego vehicle marker (cyan triangle pointing +x) at world origin (0,0)
// on a BEV image using col = x_horizontal, row = y_up mapping as used by
// occupancy_visualizer_node and occupancy_costmap_node.
inline void drawEgoMarker(cv::Mat& img, float origin_x, float origin_y,
                          float resolution, int scale) {
    if (img.empty() || resolution <= 0.0f || scale <= 0) {
        return;
    }
    const int height_cells = img.rows / scale;
    const double gx = (0.0 - static_cast<double>(origin_x)) / resolution;
    const double gy = (0.0 - static_cast<double>(origin_y)) / resolution;
    const int col0 = static_cast<int>(std::lround(gx * scale));
    const int row0 = static_cast<int>(std::lround((height_cells - gy) * scale));

    const int len = std::max(3, 10 * scale);
    const int back = std::max(1, 2 * scale);
    const int half = std::max(2, 5 * scale);
    const std::vector<cv::Point> pts = {
        {col0 + len, row0},
        {col0 + back, row0 - half},
        {col0 + back, row0 + half},
    };
    const std::vector<std::vector<cv::Point>> polys = {pts};
    cv::fillPoly(img, polys, cv::Scalar(255, 255, 0));  // BGR cyan
    cv::polylines(img, polys, true, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

}  // namespace core
}  // namespace lidar_core
#endif  // WITH_OPENCV
