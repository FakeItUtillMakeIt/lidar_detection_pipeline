#pragma once
#include "camera.h"
#include <opencv2/highgui.hpp>

namespace lidar_core::nodes::view {

struct Controls {
    Camera camera;
    cv::Point last{};
    bool dirty = true;

    static void mouse(int event, int x, int y, int flags, void* data) {
        auto& c = *static_cast<Controls*>(data);
        const cv::Point delta = cv::Point(x,y) - c.last;
        c.last = {x,y};
        auto& cam = c.camera;
        if (event == cv::EVENT_MOUSEWHEEL) {
            cam.zoom(cv::getMouseWheelDelta(flags) > 0 ? 1 : -1);
        } else if (event == cv::EVENT_MOUSEMOVE && (flags & cv::EVENT_FLAG_LBUTTON)) {
            cam.rotating = false;
            cam.rotate(-.3f*delta.x, .3f*delta.y);
        } else if (event == cv::EVENT_MOUSEMOVE && (flags & cv::EVENT_FLAG_RBUTTON)) {
            const float k = cam.distance / cam.lens.height;
            cam.move(delta.y*k, -delta.x*k, 0);
        } else return;
        c.dirty = true;
    }
};

} // namespace lidar_core::nodes::view
