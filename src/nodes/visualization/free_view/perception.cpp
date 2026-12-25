#include "perception.h"
#include "nodes/visualization/gaussian/camera_surface.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace lidar_core::nodes::view {
namespace {
using V=cv::Vec3f;
using Pixel=cv::Vec3b;
using Point=cv::Point;
const Pixel road(122,223,47), obstacle(65,63,255), unknown(35,207,255),
            route(255,191,16), motion(255,154,212);

void classify(Perception& out,const core::OccupancyPacket& grid) {
    if (!grid.gridValid() || grid.classes.size()!=grid.cellCount()) return;
    out.origin_x=grid.origin_x;
    out.origin_y=grid.origin_y;
    out.step=grid.voxel_size;
    out.labels.create(grid.width,grid.height);
    for (int x=0;x<grid.width;++x) for (int y=0;y<grid.height;++y) {
        uint8_t label=Perception::Unknown;
        const auto* column=grid.classes.data()+grid.cellIndex(x,y,0);
        for (int z=0;z<grid.depth;++z) {
            const float height=grid.origin_z+(z+.5f)*grid.voxel_size;
            if (height < -2.8f || height>1.f) continue;
            if (height>=-1.8f && grid.obstacleEvidence(grid.cellIndex(x,y,z))) {
                label=Perception::Obstacle;
                break;
            }
            const auto cls=column[z];
            if (!cls || cls>19) continue;
            if (cls==9 || cls==10) label=Perception::Road;
            else if (cls==11 || cls==12 || cls==17) {
                if (label==Perception::Unknown) label=Perception::Other;
            } else if (height>=-1.8f) {
                label=Perception::Obstacle;
                break;
            }
        }
        out.labels(x,y)=label;
    }
}

V world(const cv::Matx44f& t,V p) {
    auto q=t*cv::Vec4f(p[0],p[1],p[2],1);
    return {q[0],q[1],q[2]};
}

void addPlan(Perception& out,const core::PlanningPacket& plan) {
    if (!plan.is_feasible) {
        out.state=PlanState::Infeasible;
        return;
    }
    if (plan.trajectory.size()<2) return;
    for (const auto& p:plan.trajectory)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return;
    for (const auto& p:plan.trajectory) {
        // The 2D planner's Z is relative to the driving surface.
        V q=world(out.world_from_lidar,{p.x,p.y,out.ground(p.x,p.y)+p.z+.05f});
        if (!out.path.empty()) out.length+=cv::norm(q-out.path.back());
        out.path.push_back(q);
    }
    out.start_speed=plan.trajectory.front().speed;
    out.end_speed=plan.trajectory.back().speed;
    out.state=PlanState::Ready;
}
} // namespace

bool PerceptionHistory::push(const std::shared_ptr<core::BasePacket>& packet) {
    if (auto plan=std::dynamic_pointer_cast<core::PlanningPacket>(packet))
        pending_[packet->frame_id].plan=plan;
    else if (auto control=std::dynamic_pointer_cast<core::ControlCommandPacket>(packet))
        pending_[packet->frame_id].control=control;
    else if (auto predictions=std::dynamic_pointer_cast<core::PredictionPacket>(packet))
        pending_[packet->frame_id].predictions=predictions;
    else if (auto occ=std::dynamic_pointer_cast<core::OccupancyPacket>(packet))
        pending_[packet->frame_id].occupancy=occ;
    else if (auto tracks=std::dynamic_pointer_cast<core::DetectionPacket>(packet))
        pending_[packet->frame_id].tracks=tracks;
    else return false;
    while (pending_.size()>8) pending_.erase(pending_.begin());
    return true;
}

std::shared_ptr<const Perception> PerceptionHistory::sample(const GaussianPacket& frame) {
    auto out=std::make_shared<Perception>();
    out->world_from_lidar=cv::Matx44f(frame.world_from_lidar.data());
    if (frame.surfaces) out->plane=frame.surfaces->plane;
    std::shared_ptr<const core::DetectionPacket> instances;
    auto it=pending_.find(frame.frame_id);
    if (it!=pending_.end()) {
        if (it->second.tracks && it->second.tracks->timestamp_ns==frame.timestamp_ns)
            instances=it->second.tracks;
        if (it->second.predictions && it->second.predictions->timestamp_ns==frame.timestamp_ns)
            out->predictions=it->second.predictions;
        if (it->second.control && it->second.control->timestamp_ns==frame.timestamp_ns)
            out->control=it->second.control;
        if (it->second.occupancy) classify(*out,*it->second.occupancy);
        if (it->second.plan) addPlan(*out,*it->second.plan);
    }
    pending_.erase(pending_.begin(),pending_.upper_bound(frame.frame_id));
    if (frame.reset_map || frame.frame_id!=previous_+1) trails_.clear();
    previous_=frame.frame_id;
    decltype(trails_) next;
    // Prefer the live observation packet over boxes carried by the map.
    for (const auto& box:instances ? instances->detections : frame.tracks) {
        if (box.track_id<0 || !(box.w>0 && box.l>0 && box.h>0)) continue;
        const V center=world(out->world_from_lidar,{box.x,box.y,box.z});
        auto& track=next[box.track_id];
        track=std::move(trails_[box.track_id]);
        track.push_back(center);
        if (track.size()>8) track.erase(track.begin());
        // Measure displacement in world coordinates, excluding ego motion.
        const V delta=center-track.front();
        const bool moving=std::hypot(delta[0],delta[1])>=.45f;
        if (!instances && !moving) continue;
        Motion object{box.track_id,{},track};
        if (instances) {
            object.category=box.class_id;
            // Avoid drawing long trails from sub-voxel jitter on parked objects.
            object.show_trail=moving && box.track_age>1 && box.speed>=.5f;
            if (box.track_age>1) {
                object.speed=box.speed;
                ++out->speeds;
            }
            if (object.show_trail) ++out->trails;
        }
        const float c=std::cos(box.rt),s=std::sin(box.rt);
        for (int k=0;k<8;++k) {
            const float dx=(k&1 ? .5f : -.5f)*box.w,dy=(k&2 ? .5f : -.5f)*box.l;
            object.corners[k]=world(out->world_from_lidar,
                {box.x+c*dx-s*dy,box.y+s*dx+c*dy,box.z+(k&4 ? .5f : -.5f)*box.h});
        }
        (instances ? out->instances : out->moving).push_back(std::move(object));
    }
    trails_=std::move(next);
    return out;
}

namespace {
struct View {
    V eye,right,up,forward;
    float focal,cx,cy,far;
    explicit View(const MeshView& v)
        :eye(v.eye),right(v.axes),up(v.axes+3),forward(v.axes+6),focal(v.focal),
         cx((v.width-1)*.5f),cy((v.height-1)*.5f),far(v.far_plane) {}
    bool project(V p,Point& q) const {
        const auto v=p-eye;
        const float z=forward.dot(v);
        if (!(z>.2f && z<=far)) return false;
        const float x=cx+right.dot(v)*focal/z, y=cy-up.dot(v)*focal/z;
        if (!(std::abs(x)<32768 && std::abs(y)<32768)) return false;
        q={cvRound(x),cvRound(y)};
        return true;
    }
};

// Reconstruct the visible surface in the original LiDAR frame. This respects
// occlusion and does not paint the inferred sky or filled image holes.
void tint(const Perception& data,const View& lens,const cv::Mat1f& depth,cv::Mat& img) {
    if (data.labels.empty() || depth.empty()) return;
    const auto rotation=data.world_from_lidar.get_minor<3,3>(0,0).t();
    const V eye=rotation*(lens.eye-world(data.world_from_lidar,{}));
    const V du=rotation*lens.right/lens.focal;
    const V dv=rotation*lens.up/lens.focal;
    const V origin=rotation*lens.forward-lens.cx*du+lens.cy*dv;
    for (int y=0;y<img.rows;y+=2) {
        const V row=origin-y*dv;
        for (int x=0;x<img.cols;x+=2) {
            const float z=depth(y,x);
            if (!(z>0 && z<50)) continue;
            const V p=eye+(row+x*du)*z;
            if (!(p[0]>-3 && p[0]<32 && std::abs(p[1])<10)) continue;
            const float height=p[2]-data.ground(p[0],p[1]);
            if (height<-.55f || height>2.6f) continue;
            const float i=(p[0]-data.origin_x)/data.step,j=(p[1]-data.origin_y)/data.step;
            if (!(i>=0 && i<data.labels.rows && j>=0 && j<data.labels.cols)) continue;
            const auto label=data.labels(int(i),int(j));
            Pixel color;
            int alpha;
            if (label==Perception::Obstacle) {color=obstacle; alpha=92;}
            else if (label==Perception::Road && height<.45f) {color=road; alpha=51;}
            else if (label==Perception::Unknown && height<.45f && (x+y)%14<6) {
                color=unknown; alpha=84;
            } else continue;
            for (int v=y;v<std::min(y+2,img.rows);++v) {
                auto* line=img.ptr<Pixel>(v);
                for (int u=x;u<std::min(x+2,img.cols);++u)
                    for (int k=0;k<3;++k)
                        line[u][k]=(line[u][k]*(256-alpha)+color[k]*alpha)>>8;
            }
        }
    }
}

void drawRoute(const Perception& data,const View& lens,cv::Mat& image) {
    if (data.state!=PlanState::Ready || data.path.size()<2) return;
    const auto& path=data.path;
    const float scale=image.rows/540.f;
    const int stroke=std::max(1,cvRound(scale*2));
    struct Edge { Point left,right; bool visible=false; };
    std::vector<Edge> edges(path.size());
    std::vector<std::array<Point,3>> arrows;
    float distance=0,nextArrow=4;
    for (size_t i=0;i<path.size();++i) {
        const V p=path[i];
        const V tangent=cv::normalize(path[std::min(i+1,path.size()-1)]-path[i?i-1:0]);
        const V side(-tangent[1],tangent[0],0);
        auto& edge=edges[i];
        edge.visible=lens.project(p+.48f*side,edge.left) && lens.project(p-.48f*side,edge.right);
        if (i==0) continue;
        distance+=cv::norm(p-path[i-1]);
        const auto& prev=edges[i-1];
        if (edge.visible && prev.visible) {
            const Point quad[]={prev.left,prev.right,edge.right,edge.left};
            cv::fillConvexPoly(image,quad,4,{231,130,9},cv::LINE_AA);
        }
        if (distance>=nextArrow) {
            nextArrow=distance+3.5f;
            Point a,b,tip;
            if (edge.visible && distance<data.length-2 && lens.project(p+.32f*side,a) &&
                lens.project(p-.32f*side,b) && lens.project(p+.48f*tangent,tip))
                arrows.push_back({a,tip,b});
        }
    }
    for (size_t i=1;i<edges.size();++i) {
        const auto& prev=edges[i-1];
        const auto& edge=edges[i];
        if (!prev.visible || !edge.visible) continue;
        cv::line(image,prev.left,edge.left,{255,239,130},stroke,cv::LINE_AA);
        cv::line(image,prev.right,edge.right,{255,239,130},stroke,cv::LINE_AA);
    }
    for (const auto& arrow:arrows) {
        cv::line(image,arrow[0],arrow[1],{255,255,255},stroke+1,cv::LINE_AA);
        cv::line(image,arrow[1],arrow[2],{255,255,255},stroke+1,cv::LINE_AA);
    }
    Point end;
    if (lens.project(path.back(),end)) {
        cv::circle(image,end,stroke*3,route,-1,cv::LINE_AA);
        cv::circle(image,end,stroke*3,{255,255,255},stroke,cv::LINE_AA);
    }
}

void drawForecasts(const Perception& data,const View& lens,cv::Mat& image) {
    if (!data.predictions || data.predictions->moving.empty()) return;
    const auto& prediction=*data.predictions;
    const Pixel orange(24,148,255);
    auto overlay=image.clone();
    auto project=[&](float x,float y,Point& pt) {
        return lens.project(world(data.world_from_lidar,{x,y,data.ground(x,y)+.08f}),pt);
    };
    for (const auto& actor:prediction.moving) {
        const int stride=std::max(1,cvRound(1.f/prediction.dt));
        for (size_t i=stride;i<actor.samples.size();i+=stride) {
            const auto& b=actor.samples[i];
            const float c=std::cos(b.yaw),s=std::sin(b.yaw);
            Point corners[4];
            bool visible=true;
            for (int k=0;k<4;++k) {
                float x=(k==0 || k==3 ? -1.f : 1.f)*(.5f*actor.w+b.margin);
                float y=(k<2 ? -1.f : 1.f)*(.5f*actor.l+b.margin);
                visible &= project(b.x+c*x-s*y,b.y+s*x+c*y,corners[k]);
            }
            if (visible) cv::fillConvexPoly(overlay,corners,4,orange,cv::LINE_AA);
        }
    }
    cv::addWeighted(overlay,.22,image,.78,0,image);
    for (const auto& actor:prediction.moving) {
        for (size_t i=1;i<actor.samples.size();++i) {
            const auto& a=actor.samples[i-1];
            const auto& b=actor.samples[i];
            Point from,to;
            if (project(a.x,a.y,from) && project(a.x+.65f*(b.x-a.x),a.y+.65f*(b.y-a.y),to))
                cv::line(image,from,to,orange,2,cv::LINE_AA);
        }
    }
}

void drawMotion(const Motion& obj,const View& lens,cv::Mat& img,std::vector<cv::Rect>& tags,
                Pixel trail=motion) {
    Point center;
    const cv::Rect screen({},img.size());
    if (obj.history.empty() || cv::norm(obj.history.back()-lens.eye)>38 ||
        !lens.project(obj.history.back(),center) || !screen.contains(center)) return;
    std::array<Point,8> corners;
    for (int k=0;k<8;++k)
        if (!lens.project(obj.corners[k],corners[k])) return;
    const auto rect=cv::boundingRect(cv::Mat(corners));
    if (rect.height<12 || rect.width<7) return;

    // Keep each trail near its actor, even when the oldest positions are off screen.
    const V offset=(obj.corners[0]-obj.corners[4])*.46f;
    float span=0;
    for (size_t i=obj.history.size()-1;obj.show_trail && i>0;--i) {
        const V from=obj.history[i],to=obj.history[i-1];
        const float length=cv::norm(to-from);
        if (length<.01f) continue;
        const float visible=std::min(1.f,(5.f-span)/length);
        Point a,b;
        if (lens.project(from+offset,a) && lens.project(from+offset+visible*(to-from),b)) {
            cv::line(img,a,b,trail,1,cv::LINE_AA);
            cv::circle(img,a,2,trail,-1,cv::LINE_AA);
        }
        span+=length;
        if (span>=5.f) break;
    }
    for (int k=0;k<8;++k)
        for (int bit:{1,2,4})
            if (!(k&bit)) cv::line(img,corners[k],corners[k|bit],motion,1,cv::LINE_AA);
    if (rect.height<32 || rect.width<18) return;
    std::string tag="#"+std::to_string(obj.id);
    if (obj.category>=0 && obj.category<3) {
        constexpr const char* labels[]={"Vehicle","Person","Bike"};
        tag=std::string(labels[obj.category])+" "+tag;
        if (obj.speed>=0) tag+=cv::format(" %.1f m/s",obj.speed);
    }
    const int width=cv::getTextSize(tag,cv::FONT_HERSHEY_SIMPLEX,.4,1,nullptr).width+8;
    const cv::Rect panel(center.x-width/2,rect.y-19,width,17);
    if (panel.y<50 || (panel & screen)!=panel) return;
    for (const auto& other:tags) if (!(panel & other).empty()) return;
    tags.push_back(panel);
    cv::rectangle(img,panel,{55,27,39},-1);
    cv::putText(img,tag,panel.tl()+Point(4,13),cv::FONT_HERSHEY_SIMPLEX,.4,motion,1,cv::LINE_AA);
}
} // namespace

void paintPerception(const Perception& data,Layers layers,const MeshView& camera,
                     const cv::Mat1f& depth,cv::Mat& image) {
    if (layers==Layers::Off) return;
    const View lens(camera);
    if (layers==Layers::All) {
        tint(data,lens,depth,image);
        drawForecasts(data,lens,image);
        std::vector<cv::Rect> tags;
        for (auto& actor:data.moving) drawMotion(actor,lens,image,tags);
        for (auto& actor:data.instances)
            drawMotion(actor,lens,image,tags,data.predictions ? Pixel(48,235,255) : motion);
    }
    drawRoute(data,lens,image);
}

void paintLegend(const Perception& data,Layers layers,cv::Mat& image) {
    if (image.cols<200 || image.rows<100) return;
    const auto panel=[&](int x,int y,int w,int h) {
        auto region=image(cv::Rect(x,y,w,h));
        cv::addWeighted(region,.22,cv::Mat(region.size(),region.type(),cv::Scalar(36,26,16)),
                        .78,0,region);
    };
    if (layers!=Layers::Off) {
        const bool active=data.state==PlanState::Ready;
        const std::string status=active ? cv::format("PATH   %.1f m",data.length) :
            data.state==PlanState::Infeasible ? "NO PATH" : "NO PLAN";
        const bool timed=data.predictions && active && image.cols>=830;
        panel(14,14,timed ? 288 : 156,32);
        cv::rectangle(image,{14,14,4,32},active ? route : unknown,-1);
        cv::putText(image,status,{28,36},cv::FONT_HERSHEY_SIMPLEX,.53,{252,252,252},1,cv::LINE_AA);
        if (timed) {
            const auto speeds=cv::format("%.1f > %.1f m/s",data.start_speed,data.end_speed);
            cv::putText(image,speeds,{162,35},cv::FONT_HERSHEY_SIMPLEX,.44,{245,245,245},1,cv::LINE_AA);
        }
        if (layers==Layers::All && image.cols>=600) {
            const bool forecast=data.predictions && image.cols>=740;
            int x=image.cols-(forecast ? 503 : 393);
            panel(x,14,forecast ? 489 : 379,32);
            auto mark=[&](const char* text,Pixel color,int advance) {
                cv::circle(image,{x+14,30},4,color,-1,cv::LINE_AA);
                cv::putText(image,text,{x+24,35},cv::FONT_HERSHEY_SIMPLEX,.42,{247,247,247},1,cv::LINE_AA);
                x+=advance;
            };
            if (data.labels.empty()) mark("OCC unavailable",unknown,291);
            else {
                mark("Road",road,72);
                mark("Occupied",obstacle,107);
                mark("Unknown",unknown,106);
            }
            mark("Tracks",motion,92);
            if (forecast) mark("Forecast",Pixel(24,148,255),0);
        }
    }
    if (!data.control) return;
    const auto& packet=*data.control;
    const auto& command=packet.command;
    const char* state="TRACKING";
    cv::Vec3f accent(100,225,100);
    if (packet.emergency) {
        state="EMERGENCY";
        accent={52,52,244};
    } else if (!command.is_valid) {
        state="INVALID";
        accent={48,132,246};
    } else if (command.status=="Braking") {
        state="BRAKING";
        accent={50,170,245};
    } else if (command.status=="Hold") {
        state="HOLD";
        accent={196,166,70};
    }
    std::string text;
    if (packet.emergency) {
        std::string reason=command.status;
        const auto colon=reason.find(": ");
        if (colon!=std::string::npos) reason=reason.substr(colon+2);
        text=cv::format("CTRL %s | BRK %.2f | %s",
                        state,command.brake,reason.c_str());
    } else {
        text=cv::format("CTRL %s | %.1f > %.1f m/s | T %.2f B %.2f S %+.2f",
                        state,packet.current_speed_mps,packet.target_speed_mps,
                        command.throttle,command.brake,command.steering);
    }
    if (packet.total_latency_ms>=0)
        text+=cv::format(" | %.0f ms",packet.total_latency_ms);
    double scale=.44;
    const int available=image.cols-48;
    auto width=[&](const std::string& value) {
        return cv::getTextSize(value,cv::FONT_HERSHEY_SIMPLEX,scale,1,nullptr).width;
    };
    if (width(text)>available) scale=.36;
    if (width(text)>available) {
        while (text.size()>8 && width(text+"...")>available) text.pop_back();
        text+="...";
    }
    const int y=layers==Layers::Off ? 14 : 52;
    if (y+26>=image.rows) return;
    const int w=std::min(image.cols-28,width(text)+20);
    panel(14,y,w,26);
    cv::rectangle(image,{14,y,4,26},cv::Scalar(accent[0],accent[1],accent[2]),-1);
    cv::putText(image,text,{26,y+18},cv::FONT_HERSHEY_SIMPLEX,scale,
                {247,247,247},1,cv::LINE_AA);
}
} // namespace lidar_core::nodes::view
