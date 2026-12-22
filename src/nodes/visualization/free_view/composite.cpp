#include "composite.h"
#include "raster.h"
#include <opencv2/imgproc.hpp>

namespace lidar_core::nodes::view {
namespace {
using V = cv::Vec3f;
struct Vertex {
    float x,y,z;
    V color;
};

struct Lens {
    V eye, forward, right, up;
    float focal,cx,cy,far;
    explicit Lens(const Render3DConfig& view)
        : eye(view.view_pos.data()), forward(cv::normalize(V(view.view_target.data())-eye)),
          right(cv::normalize(forward.cross({0,0,1}))), up(right.cross(forward)),
          focal(.5f*view.height/std::tan(view.fov_deg*CV_PI/360)),
          cx((view.width-1)*.5f), cy((view.height-1)*.5f), far(view.max_distance) {}

    Vertex project(const V& world, const V& color) const {
        const V v=world-eye;
        const float z=v.dot(forward);
        if (!(z>.1f && z<=far)) return {};
        return {cx+v.dot(right)*focal/z,cy-v.dot(up)*focal/z,z,color};
    }
};

struct Canvas {
    cv::Mat& image;
    cv::Mat1f& depth;
    void triangle(const Vertex& a,const Vertex& b,const Vertex& c) {
        if (!a.z || !b.z || !c.z) return;
        const float left=std::max(0.f,std::min({a.x,b.x,c.x}));
        const float top=std::max(0.f,std::min({a.y,b.y,c.y}));
        const float right=std::min(float(image.cols-1),std::max({a.x,b.x,c.x}));
        const float bottom=std::min(float(image.rows-1),std::max({a.y,b.y,c.y}));
        if (left>right || top>bottom) return;
        const float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        const float det=bx*cy-by*cx;
        if (std::abs(det)<1.e-5f) return;
        for (int y=int(std::ceil(top));y<=bottom;++y) {
            auto* row=image.ptr<cv::Vec3b>(y);
            auto* front=depth.ptr<float>(y);
            for (int x=int(std::ceil(left));x<=right;++x) {
                const float u=((x-a.x)*cy-(y-a.y)*cx)/det;
                const float v=((y-a.y)*bx-(x-a.x)*by)/det;
                if (u<-.0001f || v<-.0001f || u+v>1.0001f) continue;
                const float wa=(1-u-v)/a.z,wb=u/b.z,wc=v/c.z;
                const float z=1/(wa+wb+wc);
                if (z>=front[x]) continue;
                front[x]=z;
                row[x]=(a.color*wa+b.color*wb+c.color*wc)*z;
            }
        }
    }
};

void texture(const CameraSurfaces& surfaces,const Lens& lens,Canvas canvas) {
    const int w=surfaces.width,h=surfaces.height;
    std::vector<Vertex> screen(size_t(w)*h);
    for (const auto& grid:surfaces.grids) {
        for (size_t i=0;i<grid.size();++i) {
            const auto& p=grid[i];
            auto& v=screen[i];
            v=p.camera_z>0 ? lens.project(p.world,p.bgr) : Vertex{};
            // Break ties on overlapping coplanar surfaces in favour of the
            // camera looking most directly at the sample.
            const float lateral=(float(i%w)+.5f)/w-.5f;
            v.z*=1.f+.006f*lateral*lateral;
        }
        auto face=[&](int i,int j,int k) {
            const float a=grid[i].camera_z,b=grid[j].camera_z,c=grid[k].camera_z;
            const float near=std::min({a,b,c});
            if (std::max({a,b,c})>near*(near>20.f ? 1.2f : 1.085f)) return;
            // Reject stretched silhouette edges when a single source pixel
            // would cover a long streak in the virtual view.
            const float span=std::max(12.f,lens.focal*.02f);
            if (w>64 && (std::abs(screen[i].x-screen[k].x)>span ||
                         std::abs(screen[i].y-screen[k].y)>span)) return;
            canvas.triangle(screen[i],screen[j],screen[k]);
        };
        for (int y=1;y<h;++y) for (int x=1;x<w;++x) {
            const int i=y*w+x;
            face(i-w-1,i-w,i);
            face(i,i-1,i-w-1);
        }
    }
}

void renderRoad(const CameraSurfaces& surfaces,const Lens& lens,Canvas canvas) {
    const auto& road=surfaces.road;
    if (road.empty()) return;
    std::vector<Vertex> row(road.cols), previous(road.cols);
    for (int y=0;y<road.rows;++y) {
        for (int x=0;x<road.cols;++x) {
            const auto& c=road(y,x);
            const auto world=surfaces.road_to_world*V(x,y,1);
            auto& v=row[x];
            v=c[3] ? lens.project({world[0],world[1],world[2]},V(c[0],c[1],c[2])) : Vertex{};
            if (v.z>0) v.z*=.995f;
            if (x && y) {
                canvas.triangle(previous[x-1],previous[x],v);
                canvas.triangle(previous[x-1],v,row[x-1]);
            }
        }
        previous.swap(row);
    }
}

// Normalized pull/push pyramid. Only pixels without geometry are filled,
// with the most local available support. Never modify the metric depth buffer.
void fillGaps(cv::Mat& image, const cv::Mat1f& depth) {
    cv::Mat1b holes=depth>1.e20f;
    const int count=cv::countNonZero(holes);
    if (!count || size_t(count)==image.total()) return;
    cv::Mat1f weights;
    cv::Mat1b valid=~holes;
    valid.convertTo(weights,CV_32F,1./255.);
    cv::Mat3f color;
    image.convertTo(color,CV_32F);
    color.setTo(cv::Scalar::all(0),holes);
    std::vector<cv::Size> sizes;
    std::vector<cv::Mat3f> colors;
    std::vector<cv::Mat1f> masks;
    while (color.rows>1 || color.cols>1) {
        const cv::Size half((color.cols+1)/2,(color.rows+1)/2);
        sizes.push_back(color.size());
        cv::pyrDown(color,color,half);
        cv::pyrDown(weights,weights,half);
        colors.push_back(color);
        masks.push_back(weights);
    }
    cv::Mat3f filled;
    for (int k=int(colors.size())-1;k>=0;--k) {
        auto& level=colors[k];
        for (int y=0;y<level.rows;++y) for (int x=0;x<level.cols;++x) {
            const float weight=masks[k](y,x);
            if (weight>1.e-6f) level(y,x)/=weight;
            else if (!filled.empty()) level(y,x)=filled(y,x);
        }
        cv::resize(level,filled,sizes[k],0,0,cv::INTER_LINEAR);
    }
    cv::Mat bgr;
    filled.convertTo(bgr,CV_8U);
    bgr.copyTo(image,holes);
}
// Generic, display-only crossover in ego coordinates (metres). Faces share
// the scene depth test so nearby poles and vehicles can occlude the body.
void drawVehicle(const core::TemporalOccupancyPacket& pose,float height,
                 const Lens& lens,Canvas canvas) {
    const V base(pose.ego_x,pose.ego_y,pose.ego_z-height);
    const V f(std::cos(pose.ego_yaw),std::sin(pose.ego_yaw),0), l(-f[1],f[0],0);
    auto vertex=[&](V p,V color) {
        return lens.project(base+f*p[0]+l*p[1]+V(0,0,p[2]),color);
    };
    auto panel=[&](V a,V b,V c,V d,V low,V high) {
        const auto p=vertex(a,low),q=vertex(b,low),r=vertex(c,high),s=vertex(d,high);
        canvas.triangle(p,q,r);
        canvas.triangle(p,r,s);
    };
    // Soft contact shadow on the road.
    std::vector<cv::Point> hull;
    for (float x:{-2.42f,2.42f}) for (float y:{-1.06f,1.06f}) {
        auto v=vertex({x,x>0 ? -y:y,0},{});
        if (v.z) hull.emplace_back(cvRound(v.x),cvRound(v.y));
    }
    if (hull.size()==4) {
        const float sigma=std::clamp(lens.focal/float(cv::norm(base-lens.eye))*.14f,1.f,24.f);
        // Restrict the wide blur to the shadow footprint and its filter support.
        const int pad=cvCeil(4*sigma);
        auto roi=cv::boundingRect(hull);
        roi+=cv::Size(2*pad,2*pad);
        roi-=cv::Point(pad,pad);
        roi&=cv::Rect({},canvas.image.size());
        if (!roi.empty()) {
            cv::Mat1b shadow(roi.size(),uchar(0));
            for (auto& p:hull) p-=roi.tl();
            cv::fillConvexPoly(shadow,hull,150);
            cv::GaussianBlur(shadow,shadow,{},sigma);
            for (int j=0;j<shadow.rows;++j) for (int i=0;i<shadow.cols;++i) {
                if (!shadow(j,i)) continue;
                const int x=roi.x+i,y=roi.y+j;
                const auto ray=lens.forward+lens.right*((x-lens.cx)/lens.focal)-lens.up*((y-lens.cy)/lens.focal);
                if (ray[2]<0 && (base[2]-lens.eye[2])/ray[2]<canvas.depth(y,x)+.35f)
                    canvas.image.at<cv::Vec3b>(y,x)*=1-shadow(j,i)/255.f;
            }
        }
    }
    const V black(23,20,18),glass(54,44,36),sky(121,107,94),silver(181,177,170);
    // Horizontal octagonal sections with a raked windscreen and tailgate.
    struct Ring { float rear,nose,width,z; V color; };
    const Ring rings[]={
        {-2.13f,2.19f,.86f,.17f,black},{-2.27f,2.32f,.94f,.34f,{56,51,46}},
        {-2.29f,2.31f,.95f,.39f,{111,104,97}},{-2.27f,2.29f,.96f,.76f,silver},
        {-2.23f,2.15f,.93f,.87f,{231,228,221}},{-2.19f,1.32f,.91f,.99f,{207,202,195}},
        {-2.17f,1.30f,.90f,1.02f,black},{-1.78f,.49f,.75f,1.50f,glass},
        {-1.76f,.46f,.74f,1.53f,black},{-1.70f,.40f,.69f,1.57f,{226,223,217}}
    };
    auto ring=[](Ring r) {
        const float a=r.rear,b=r.nose,w=r.width,z=r.z;
        return std::array<V,8>{{{a,-w+.17f,z},{a,w-.17f,z},{a+.2f,w,z},{b-.24f,w,z},
                                {b,w-.2f,z},{b,-w+.2f,z},{b-.24f,-w,z},{a+.2f,-w,z}}};
    };
    for (int i=1;i<10;++i) {
        const auto a=ring(rings[i-1]),b=ring(rings[i]);
        for (int j=0;j<8;++j) {
            const int k=(j+1)%8;
            const float shade=j==0?.84f:j==2?.78f:j==6?.92f:1.f;
            panel(a[j],a[k],b[k],b[j],rings[i-1].color*shade,
                  (i==7 ? sky : rings[i].color)*shade);
        }
    }
    const auto top=ring(rings[9]);
    for (int i=0;i<8;++i)
        canvas.triangle(vertex(top[i],rings[9].color),vertex(top[(i+1)%8],rings[9].color),
                        vertex({-.65f,0,1.61f},{252,249,243}));
    panel({-1.44f,-.59f,1.615f},{-1.44f,.59f,1.615f},{.24f,.59f,1.615f},{.24f,-.59f,1.615f},
          glass,sky);
    panel({-2.30f,-.76f,.71f},{-2.30f,.76f,.71f},{-2.26f,.76f,.795f},{-2.26f,-.76f,.795f},
          black,{36,34,135});
    panel({-2.30f,-.23f,.46f},{-2.30f,.23f,.46f},{-2.30f,.23f,.59f},{-2.30f,-.23f,.59f},
          silver,{245,243,228});
    panel({2.34f,-.65f,.28f},{2.34f,.65f,.28f},{2.34f,.62f,.5f},{2.34f,-.62f,.5f},
          black,glass);
    for (float s:{-1.f,1.f}) {
        panel({-2.31f,.42f*s,.73f},{-2.31f,.78f*s,.73f},{-2.25f,.76f*s,.84f},{-2.25f,.49f*s,.81f},
              {12,10,161},{60,64,255});
        panel({2.32f,.34f*s,.71f},{2.32f,.76f*s,.71f},{2.25f,.75f*s,.79f},{2.25f,.39f*s,.775f},
              sky,{255,252,233});
        panel({-.59f,.91f*s,1},{-.49f,.91f*s,1},{-.50f,.76f*s,1.52f},{-.60f,.76f*s,1.52f},black,black);
        panel({.85f,.87f*s,1.01f},{.85f,1.13f*s,1.02f},{.89f,1.10f*s,1.12f},{.89f,.87f*s,1.13f},black,silver);
        for (float ax:{-1.44f,1.46f}) {
            auto wheel=[&](int i,float radius,float width) {
                const float theta=i*float(CV_PI)/16;
                return V(ax+radius*std::cos(theta),width*s,.35f+radius*std::sin(theta));
            };
            for (int i=0;i<32;++i) {
                panel(wheel(i,.35f,.73f),wheel(i+1,.35f,.73f),
                      wheel(i+1,.35f,.98f),wheel(i,.35f,.98f),black,black);
                panel(wheel(i,.36f,.98f),wheel(i+1,.36f,.98f),
                      wheel(i+1,.23f,.99f),wheel(i,.23f,.99f),black,{45,41,40});
                canvas.triangle(vertex(wheel(i,.23f,.99f),silver),vertex(wheel(i+1,.23f,.99f),silver),
                                vertex(wheel(i,0,1),i%4==0 ? silver:black));
            }
        }
    }
}
} // namespace

MeshView meshView(const Render3DConfig& view) {
    const Lens lens(view);
    MeshView mesh{};
    mesh.width=view.width;
    mesh.height=view.height;
    mesh.focal=lens.focal;
    mesh.far_plane=lens.far;
    std::copy_n(lens.eye.val,3,mesh.eye);
    std::copy_n(lens.right.val,3,mesh.axes);
    std::copy_n(lens.up.val,3,mesh.axes+3);
    std::copy_n(lens.forward.val,3,mesh.axes+6);
    return mesh;
}

void composite(const Render3DConfig& view,const core::TemporalOccupancyPacket& pose,
               const CameraSurfaces* surfaces,bool vehicle,bool gpu,cv::Mat& img,cv::Mat1f& depth,
               const Perception* perception,Layers layers) {
    const Lens lens(view);
    if (surfaces && !surfaces->grids.empty()) {
        // Prefer current camera texture over nearby map samples. Keep closer
        // occluders and use the map in gaps between source views.
        cv::Mat1f limit=depth*1.65f+.45f;
        cv::Mat1f front=limit.clone();
        if (gpu) {
            static_assert(sizeof(GridVertex)==sizeof(SurfaceVertex) &&
                          offsetof(SurfaceVertex,bgr)==offsetof(GridVertex,b));
            auto mesh=meshView(view);
            std::copy_n(surfaces->road_to_world.val,9,mesh.road);
            std::vector<const void*> grids;
            for (const auto& g:surfaces->grids) grids.push_back(g.data());
            const auto& road=surfaces->road;
            if (!textureCuda(mesh,grids.data(),int(grids.size()),surfaces->width,surfaces->height,
                             road.data,road.cols,road.rows,img.data,front.ptr<float>()))
                throw std::runtime_error("CUDA texture rendering failed");
        } else {
            texture(*surfaces,lens,{img,front});
            renderRoad(*surfaces,lens,{img,front});
        }
        const cv::Mat1b from_map=front==limit;
        // Sparse foreground returns seen through depth cracks can be isolated.
        // Keep supported samples, interpolate the remainder with their neighbours.
        cv::Mat1b supported;
        const int window=2*std::max(3,img.rows/135)+1;
        cv::boxFilter(from_map & (depth<1.e20f),supported,-1,{window,window});
        front.setTo(1.e30f,from_map);
        depth.copyTo(front,from_map & (supported>110));
        depth=front;
        fillGaps(img,depth);
        cv::Mat soft;
        cv::GaussianBlur(img,soft,{},.002*img.rows);
        cv::addWeighted(img,1.35,soft,-.35,0,img);
    }
    if (perception) paintPerception(*perception,layers,meshView(view),depth,img);
    if (vehicle) drawVehicle(pose,surfaces && !surfaces->grids.empty() ? -surfaces->plane[2] : 1.84f,
                             lens,{img,depth});
}
} // namespace lidar_core::nodes::view
