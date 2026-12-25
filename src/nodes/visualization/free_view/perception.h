#pragma once

#include "nodes/visualization/gaussian/gaussian_packet.h"
#include "raster.h"
#include "lidar_core/messages/control.hpp"
#include "lidar_core/messages/prediction.hpp"
#include <opencv2/core.hpp>
#include <map>

namespace lidar_core::nodes::view {

enum class Layers { Off, Path, All };
enum class PlanState { Missing, Infeasible, Ready };

struct Motion {
    int id;
    std::array<cv::Vec3f,8> corners;
    std::vector<cv::Vec3f> history;
    int category=-1;
    float speed=-1;
    bool show_trail=true;
};

// All geometry belongs to one sample, including during camera interpolation.
struct Perception {
    enum Cell : uint8_t { Unknown, Road, Obstacle, Other };
    cv::Mat1b labels;
    float origin_x=0,origin_y=0,step=0;
    cv::Matx44f world_from_lidar=cv::Matx44f::eye();
    cv::Vec3f plane{0,0,-1.84f};
    PlanState state=PlanState::Missing;
    std::vector<cv::Vec3f> path;
    std::vector<Motion> moving;
    std::vector<Motion> instances;
    size_t trails=0, speeds=0;
    std::shared_ptr<const core::PredictionPacket> predictions;
    std::shared_ptr<const core::ControlCommandPacket> control;
    float start_speed=0,end_speed=0;
    float length=0;
    float ground(float x,float y) const { return plane[0]*x+plane[1]*y+plane[2]; }
};

// Occupancy and planning are upstream of the viewer. Consume only exact
// matches on map arrival, so a missing packet never reuses an earlier plan.
class PerceptionHistory {
public:
    bool push(const std::shared_ptr<core::BasePacket>& packet);
    std::shared_ptr<const Perception> sample(const GaussianPacket& frame);
private:
    struct Inputs {
        std::shared_ptr<const core::PlanningPacket> plan;
        std::shared_ptr<const core::PredictionPacket> predictions;
        std::shared_ptr<const core::DetectionPacket> tracks;
        std::shared_ptr<const core::OccupancyPacket> occupancy;
        std::shared_ptr<const core::ControlCommandPacket> control;
    };
    std::map<uint64_t,Inputs> pending_;
    std::map<int,std::vector<cv::Vec3f>> trails_;
    uint64_t previous_=0;
};

void paintPerception(const Perception& data,Layers layers,const MeshView& camera,
                     const cv::Mat1f& depth,cv::Mat& image);
void paintLegend(const Perception& data,Layers layers,cv::Mat& image);

} // namespace lidar_core::nodes::view
