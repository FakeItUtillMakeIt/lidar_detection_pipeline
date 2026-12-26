#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include "nodes/visualization/gaussian/camera_surface.h"
#include "nodes/visualization/gaussian/dense_splats.h"
#include "nodes/visualization/gaussian/vehicle_texture.h"
#include "nodes/visualization/depth/depth_alignment.h"
#include "nodes/visualization/free_view/controls.h"
#include "nodes/visualization/free_view/composite.h"
#include "nodes/visualization/free_view/scene.h"
#include "nodes/visualization/free_view/timeline.h"
#include "nodes/visualization/free_view/local_map.h"
#include "nodes/visualization/free_view/navigation_overlay.h"
#include "nodes/visualization/free_view/raster.h"
#include "nodes/visualization/gaussian/gaussian_map.h"
#include "lidar_core/core/node_factory.h"

namespace lidar_core::nodes::view {
namespace {


TEST(FreeView, GaussianHeadShapeAndBoundedCorrections) {
    auto layer=[](int a,int b) {
        return nlohmann::json{{"weight",std::vector<std::vector<float>>(b,std::vector<float>(a))},
                              {"bias",std::vector<float>(b)}};
    };
    nlohmann::json model={{"format","rv-gs-12-16-3-v1"},{"layers",{layer(12,16),layer(16,3)}}};
    model["layers"][1]["bias"][2]=10;
    GaussianHead head(model);
    float x[12]{};
    auto out=head.predict(x);
    EXPECT_NEAR(out[0],.5f,.0001);
    EXPECT_NEAR(out[1],1.1f,.0001);
    Splat p{1,2,3,.1f,20,30,40};
    head.apply(p,x,{0,0,1},true);
    EXPECT_FLOAT_EQ(p.z,3);
    head.apply(p,x,{0,0,1},false);
    EXPECT_NEAR(p.z,2.925f,.0001);
    model["layers"][0]["weight"][1]=false;
    EXPECT_THROW((void)GaussianHead(model),std::invalid_argument);
}
TEST(FreeView, VehicleWheelMotionUsesSignedTravel) {
    VehicleMotion wheels;
    wheels.update(0,0,0);
    wheels.update(.35,0,.02);
    EXPECT_NEAR(wheels.roll,1,.001);
    EXPECT_GT(wheels.steer,0);
    wheels.update(0,0,0);
    EXPECT_NEAR(wheels.roll,0,.001);
}
TEST(FreeView, LayerBoundariesAndGround) {
    EXPECT_TRUE(badBridge(9,9.3,3,600,2,3,2));
    EXPECT_FALSE(badBridge(9,9.3,6,600,1,1,1));
    EXPECT_TRUE(badBridge(36,37,3,600,1,4,4));
}
TEST(FreeView, TemporalMasksRejectOcclusionMotionAndDiscontinuity) {
    TemporalResolve state;
    MeshView view{8,8,8,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(100));
    cv::Mat1f depth(8,8,5.f),mask(8,8,1.e30f);
    mask(1,1)=4;
    state.resolve(view,img,depth,mask,0,0);
    img.setTo(cv::Scalar::all(110));
    depth(2,2)=3;
    mask(1,1)=1.e30f;
    mask(3,3)=4;
    state.resolve(view,img,depth,mask,1,0);
    EXPECT_LT(img.at<cv::Vec3b>(0,0)[0],110);
    for(int i:{1,2,3}) EXPECT_EQ(img.at<cv::Vec3b>(i,i)[0],110);
    img.setTo(cv::Scalar::all(115));
    state.resolve(view,img,depth,mask,5,0);
    EXPECT_EQ(img.at<cv::Vec3b>(0,0)[0],115);
}

TEST(FreeView, DirectionalColourUsesViewpointAndRejectsOutliers) {
    DirectionalFit fit;
    fit.observe({-.6f,0,-.8f},{100,100,90});
    fit.observe({0,0,-1},{100,100,100});
    fit.observe({.6f,0,-.8f},{100,100,110});
    fit.observe({0,0,-1},{255,255,255});
    Splat point{0,0,10,.1f,0,0,0};
    fit.finish(point);
    ASSERT_EQ(point.dense_support,3);
    EXPECT_EQ(point.r,100);
    EXPECT_GT(point.sh[0],0);
    MeshView view{};
    view.width=961; view.height=541; view.focal=500; view.far_plane=50;
    view.axes[0]=view.axes[4]=view.axes[8]=1;
    Projected left{}, right{};
    view.eye[0]=-5;
    ASSERT_TRUE(projectSplat(point,view,true,left));
    view.eye[0]=5;
    ASSERT_TRUE(projectSplat(point,view,true,right));
    EXPECT_LT(left.r,right.r);
    EXPECT_EQ(left.b,right.b);
    EXPECT_EQ(left.g,right.g);
    EXPECT_LE(right.r,112);
}

TEST(FreeView, DenseSamplesRequireSupportAndRespectBudget) {
    DenseSplats dense;
    CameraSurfaces surfaces;
    surfaces.width=surfaces.height=16;
    surfaces.plane={0,0,-1.84f};
    surfaces.grids.resize(1);
    for (int y=0;y<16;++y) for (int x=0;x<16;++x)
        surfaces.grids[0].push_back({{3+x*.05f,2+y*.05f,5},5,{80,100,110}});
    core::CameraColorObservation cam;
    cam.projection={400,0,0,-1200,0,400,0,-800,0,0,1,0};
    core::EgoPosePacket pose;
    pose.valid=true;
    EXPECT_TRUE(dense.build(surfaces,{cam},{},pose,{},2,5).empty());
    ++pose.frame_id;
    auto layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
    ASSERT_EQ(layer.size(),2u);
    EXPECT_EQ(layer[0].r,110);
    EXPECT_GT(layer[0].dense_support,1);
    core::Detection box{};
    box.x=3; box.y=2; box.z=5; box.l=box.w=box.h=3;
    ++pose.frame_id;
    EXPECT_TRUE(dense.build(surfaces,{cam},{{3,2,5,1}},pose,{box},2,5).empty());
    pose.reset_map=true;
    ++pose.frame_id;
    layer=dense.build(surfaces,{cam},{{3,2,5,1}},pose,{},2,5);
    ASSERT_EQ(layer.size(),2u);
    EXPECT_EQ(layer[0].dense_support,1);
}

TEST(FreeView, CameraOrbitAndWorldAnchor) {
    Camera cam({{"view3d_mode","orbit"},{"view3d_distance",10},{"view3d_elevation",0},
                {"view3d_orbit_dps",90}});
    core::TemporalOccupancyPacket pose;
    pose.ego_x=7; pose.ego_y=2; pose.ego_yaw=CV_PI/2;
    auto v=cam.world(pose);
    EXPECT_NEAR(v.view_pos[0],7,1e-5);
    EXPECT_NEAR(v.view_pos[1],-8,1e-5);
    cam.advance(1);
    EXPECT_NEAR(cam.world(pose).view_pos[0],17,1e-5);
    cam.follow=false;
    EXPECT_NEAR(cam.world(pose).view_target[0],0,1e-5);
    cam.key('t');
    EXPECT_GT(cam.world(pose).view_pos[2],8);
    cam.key('f');
    EXPECT_TRUE(cam.follow);
    EXPECT_FALSE(cam.rotating);
}

TEST(FreeView, MousePanRotateZoomAndKeyMotion) {
    Controls c{Camera(nlohmann::json::object())};
    Controls::mouse(cv::EVENT_LBUTTONDOWN,10,10,0,&c);
    Controls::mouse(cv::EVENT_MOUSEMOVE,50,40,cv::EVENT_FLAG_LBUTTON,&c);
    EXPECT_NEAR(c.camera.azimuth,168,1e-4);
    EXPECT_NEAR(c.camera.elevation,44,1e-4);
    Controls::mouse(cv::EVENT_MOUSEMOVE,70,42,cv::EVENT_FLAG_RBUTTON,&c);
    EXPECT_NE(c.camera.target[0],0);
    Controls::mouse(cv::EVENT_MOUSEWHEEL,0,0,120<<16,&c);
    EXPECT_LT(c.camera.distance,16);
    c.camera.zoom(1000);
    EXPECT_FLOAT_EQ(c.camera.distance,1);
    c.camera.zoom(-1000);
    EXPECT_FLOAT_EQ(c.camera.distance,500);
    const auto old=c.camera.target;
    for (char k:std::string("wasdqe")) c.camera.key(k);
    EXPECT_LT(cv::norm(c.camera.target-old),1e-4);
}

TEST(FreeView, RejectInvalidConfig) {
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_mode","invalid"}}),std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_target",{1,2}}}),std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"render3d_width",-1}}),std::invalid_argument);
    EXPECT_THROW(core::NodeFactory::instance().create("free_view_visualizer",
                 {{"video_path_3d","test.mp4"},{"video_fps",0}}),std::invalid_argument);
    MapOptions bad; bad.voxel=0;
    EXPECT_THROW((void)GaussianMap(bad),std::invalid_argument);
}

TEST(FreeView, SurfaceExtractionAndPalette) {
    core::TemporalOccupancySnapshot s;
    s.width=s.height=s.depth=3;
    s.classes.assign(27,1);
    auto pts=surfacePoints(s);
    ASSERT_EQ(pts->size(),26u);
    EXPECT_EQ(pts->front().r,temporalMapSemanticColors()[1][2]);
    s.rgb.assign(81,42); s.color_valid.assign(27,1);
    EXPECT_EQ(surfacePoints(s)->front().g,42);
    s.classes.pop_back();
    EXPECT_TRUE(surfacePoints(s)->empty());
}

TEST(FreeView, ProjectionOcclusionAndColor) {
    core::CameraColorObservation camera;
    const uint8_t rgb[]={255,42,77,0,1,2};
    camera.width=2; camera.height=1; camera.rgb=rgb;
    camera.projection={1,0,0,0, 0,1,0,0, 0,0,1,0};
    std::vector<core::PointXYZI> cloud{{0,0,3,1},{0,0,2,1},{0,0,-1,1},{2,0,2,1}};
    auto pts=colorCloud(cloud,{camera},.1f);
    ASSERT_EQ(pts.size(),2u);
    EXPECT_EQ(pts[0].r,255);
    EXPECT_EQ(pts[0].z,2);
    EXPECT_EQ(pts[1].b,2);
}

TEST(FreeView, StaticPoseVoxelExpiryAndReset) {
    MapOptions cfg; cfg.history=2;
    GaussianMap map(cfg);
    core::EgoPosePacket p; p.valid=true; p.transform[3]=5;
    auto pts=map.update({{1.01f,0,0,.1f,1,2,3},{1.02f,0,0,.1f,10,20,30}},p,{});
    ASSERT_EQ(pts.size(),1u);
    EXPECT_NEAR(pts.front().x,6.02,1e-4);
    EXPECT_EQ(pts.front().r,10);
    p.frame_id=1;
    EXPECT_EQ(map.update({},p,{}).size(),1u);
    p.frame_id=2;
    EXPECT_TRUE(map.update({},p,{}).empty());
    map.update(pts,p,{});
    p.reset_map=true;
    EXPECT_TRUE(map.update({},p,{}).empty());
}

TEST(FreeView, ObjectMemoryMovesWithBoxAndDisappearsOnLoss) {
    GaussianMap map({});
    core::EgoPosePacket p; p.valid=true;
    core::Detection box{}; box.track_id=4; box.w=4; box.h=box.l=2;
    map.update({{1,0,0,.1f,1,2,3}},p,{box});
    box.x=10; box.rt=CV_PI/2; p.frame_id++;
    auto points=map.update({},p,{box});
    ASSERT_EQ(points.size(),1u);
    EXPECT_NEAR(points[0].x,10,1e-5);
    EXPECT_NEAR(points[0].y,1,1e-5);
    p.frame_id++;
    EXPECT_TRUE(map.update({},p,{}).empty());
    p.frame_id++;
    EXPECT_TRUE(map.update({},p,{box}).empty());
}

TEST(FreeView, RefinedTrackHandlesHeadingFlipsAndRejectsStaleGeometry) {
    MapOptions opt;
    opt.refine_tracks=true;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=1; box.w=4; box.l=box.h=2;
    map.update({{1.01f,.1f,0,.1f,50,0,0}},pose,{box});
    box.x=3; box.rt=CV_PI;
    ++pose.frame_id;
    auto a=map.update({},pose,{box});
    ASSERT_EQ(a.size(),1u);
    EXPECT_NEAR(a[0].x,4.01f,.001f);
    EXPECT_LT(a[0].opacity,255);
    EXPECT_LT(a[0].radius,.1f);
    ++pose.frame_id;
    box.w=8;
    EXPECT_TRUE(map.update({},pose,{box}).empty());
    ++pose.frame_id;
    map.update({{4,0,0,.1f,10,20,30}},pose,{box});
    ++pose.frame_id;
    map.update({},pose,{});
    ++pose.frame_id;
    EXPECT_TRUE(map.update({},pose,{box}).empty());
}

TEST(FreeView, RefinedTrackBlendsOnlyCompatibleObservations) {
    MapOptions opt;
    opt.refine_tracks=true;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=1; box.w=4; box.l=box.h=2;
    map.update({{1.01f,0,0,.1f,30,0,0}},pose,{box});
    ++pose.frame_id;
    auto a=map.update({{1.03f,0,0,.1f,60,0,0}},pose,{box});
    ASSERT_EQ(a.size(),1u);
    EXPECT_NEAR(a[0].x,1.023f,.001f);
    EXPECT_EQ(a[0].r,50);
    ++pose.frame_id;
    EXPECT_EQ(map.update({{1.01f,0,0,.1f,250,0,0}},pose,{box}).at(0).r,250);
}

TEST(FreeView, LocalPlaneKeepsForegroundAndSeparatesTrackSupport) {
    core::CameraColorObservation cam;
    cam.width=cam.height=96;
    cam.projection={48,120,0,0, 48,0,-120,0, 1,0,0,0};
    std::vector<core::PointXYZI> cloud;
    for (int i=-2;i<=2;++i) for (int j=-2;j<=2;++j)
        cloud.push_back({10,i*.65f,j*.55f,1});
    cv::Mat1w depth(24,24,uint16_t(1040));
    depth(12,12)=500;
    auto stats=constrainSurfaces(depth,{cam},cloud,{},1.84f);
    EXPECT_GT(stats.wall,0u);
    EXPECT_EQ(stats.vehicle,0u);
    EXPECT_EQ(depth(12,12),500);
    EXPECT_LT(depth(13,13),1040);
    core::Detection box{};
    box.x=10; box.w=box.l=box.h=3;
    depth.setTo(1040);
    auto vehicle=constrainSurfaces(depth,{cam},cloud,{box},1.84f);
    EXPECT_GT(vehicle.vehicle,0u);
    EXPECT_EQ(vehicle.wall,0u);
    box.l=1;
    auto mixed=constrainSurfaces(depth,{cam},cloud,{box},1.84f);
    EXPECT_EQ(mixed.vehicle+mixed.wall,0u);
    EXPECT_TRUE(flipDiagonal(5,5,5,10));
    EXPECT_FALSE(flipDiagonal(5,5,10,5));
    EXPECT_TRUE(stretched(1,30,2,12));
}

Scene example() {
    Scene scene;
    scene.points=std::make_shared<Points>(Points{{3,0,0,.5f,0,0,255},{0,0,0,.5f,255,0,0}});
    return scene;
}

Camera exampleCamera() {
    return Camera({{"render3d_width",101},{"render3d_height",101},{"view3d_target",{0,0,0}},
                   {"view3d_elevation",0},{"view3d_distance",5}});
}

TEST(FreeView, OrientedFootprintRespectsSurfaceAndPerspective) {
    MeshView v{};
    v.width=961; v.height=541; v.focal=500; v.far_plane=50;
    v.axes[0]=v.axes[4]=v.axes[8]=1;
    Splat point{0,0,10,.1f,10,20,30};
    Projected p{};
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_FLOAT_EQ(p.xx,p.yy);
    EXPECT_EQ(p.xy,0);
    point.ny=127;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(gaussianDistance(p,0,3),6.25f);
    EXPECT_LT(gaussianDistance(p,3,0),6.25f);
    const float base=p.yy;
    EXPECT_FLOAT_EQ(p.cutoff,6.25f);
    point.normal_scale=.12f;
    point.opacity=100;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(p.yy,base);
    EXPECT_LT(p.cutoff,6.25f);
    point.opacity=1;
    EXPECT_FALSE(projectSplat(point,v,true,p));
    point.opacity=255;
    point.nx=90; point.ny=90;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_LT(gaussianDistance(p,2,2),gaussianDistance(p,2,-2));
    point.x=4; point.y=2;
    ASSERT_TRUE(projectSplat(point,v,true,p));
    EXPECT_GT(p.xx*p.yy-p.xy*p.xy,0);
    point.z=-10;
    EXPECT_FALSE(projectSplat(point,v,true,p));
}

TEST(FreeView, OrientedCudaMatchesCpu) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto scene=example();
    auto camera=exampleCamera();
    scene.points=std::make_shared<Points>(Points{{0,0,0,.45f,120,160,200,0,90,90},
        {0,.8f,0,.3f,80,130,30,0,127,0,125,.14f}});
    const auto cpu=scene.render(camera,false);
    EXPECT_LE(cv::norm(cpu,scene.render(camera,true),cv::NORM_INF),1);
}

TEST(FreeView, GaussianDepthAndColor) {
    const auto scene=example();
    auto camera=exampleCamera();
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    camera.azimuth=0;
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(255,0,0));
}

core::CameraColorObservation pinhole(const cv::Mat3b& rgb) {
    core::CameraColorObservation cam;
    cam.width=rgb.cols; cam.height=rgb.rows; cam.rgb=rgb.data;
    cam.projection={16,-16,0,0, 16,0,-16,0, 1,0,0,0};
    return cam;
}

TEST(FreeView, OnlineDepthAlignsMetricZAndKeepsCameraOrder) {
    cv::Mat3b rgb(120,160,cv::Vec3b(232,65,19));
    auto camera=pinhole(rgb);
    camera.projection={100,0,0,0, 0,100,0,0, 0,0,1,0};
    cv::Mat1f disparity(rgb.size());
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x) disparity(y,x)=1.f+.01f*x;
    std::vector<core::PointXYZI> cloud;
    for (int v=5;v<120;v+=20) for (int u=5;u<160;u+=10) {
        const float z=1.f/(.1f+.00025f*u);
        cloud.push_back({u*z/100,v*z/100,z,1});
        cloud.push_back({u*z/50,v*z/50,2*z,1}); // occluded return
    }
    cv::Mat1f predictions;
    cv::vconcat(cv::Mat1f(rgb.size(),1.f),disparity,predictions);
    const auto result=alignDepth({camera,camera},cloud,predictions,.08f,1.84f);
    EXPECT_EQ(result.fitted,1);
    ASSERT_EQ(result.surface_cm.size(),cv::Size(40,60));
    EXPECT_EQ(cv::countNonZero(result.surface_cm.rowRange(0,30)),0);
    EXPECT_NEAR(result.surface_cm(45,20),100/(.1+.00025*82),4);
    ASSERT_FALSE(result.supplement.empty());
    for (const auto& p:result.supplement) {
        EXPECT_NEAR(1/p.z,.1f+.00025f*100*p.x/p.z,.001f);
        EXPECT_EQ(p.r,232);
        EXPECT_EQ(p.b,19);
        EXPECT_FLOAT_EQ(p.radius,.08f);
    }
    disparity(0,0)=std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(alignDepth({camera},cloud,disparity,.08f,1.84f).fitted,0);
    EXPECT_TRUE(alignDepth({camera},{},predictions,.08f,1.84f).supplement.empty());
}

TEST(FreeView, OccupancyAnchorsRejectOccludedAndInteriorCells) {
    core::OccupancyPacket grid;
    grid.width=8; grid.height=3; grid.depth=3;
    grid.origin_x=grid.origin_y=grid.origin_z=-1.5f;
    grid.voxel_size=1;
    grid.classes.resize(grid.cellCount());
    EXPECT_TRUE(occupancyAnchors(grid,1.84f).empty());
    for (int i:{3,4,6}) grid.classes[grid.cellIndex(i,1,1)]=1;
    const auto anchors=occupancyAnchors(grid,1.84f);
    ASSERT_EQ(anchors.size(),1u);
    EXPECT_FLOAT_EQ(anchors.front().x,2);
    grid.classes.pop_back();
    EXPECT_THROW(occupancyAnchors(grid,1.84f),std::invalid_argument);
}

TEST(FreeView, OnlyVisionAllowsSupportedScaleOnlyFit) {
    cv::Mat3b rgb(120,160,cv::Vec3b(232,65,19));
    auto camera=pinhole(rgb);
    camera.projection={80,-100,0,0, 60,0,-700,0, 1,0,0,0};
    cv::Mat1f disparity(rgb.size());
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x) disparity(y,x)=1.f+.001f*x;
    std::vector<core::PointXYZI> anchors;
    for (int v=5;v<120;v+=10) for (int u=5;u<160;u+=10) {
        const float z=10.f+.01f*u;
        anchors.push_back({z,(80-u)*z/100,(60-v)*z/700,0});
    }
    EXPECT_EQ(alignDepth({camera},anchors,disparity,.08f,1.84f).fitted,0);
    const auto result=alignDepth({camera},anchors,disparity,.08f,1.84f,true);
    EXPECT_EQ(result.fitted,1);
    EXPECT_EQ(result.scale_only,1);
}

TEST(FreeView, RejectsMixedDepthSources) {
    for (const char* key:{"depth_dir","surface_dir"})
        EXPECT_THROW(core::NodeFactory::instance().create("gaussian_map",
                     {{"depth_engine","model.plan"},{key,"cached"}}),std::invalid_argument);
}

TEST(FreeView, SurfaceUnprojectionAndFallback) {
    cv::Mat3b rgb(32,32,cv::Vec3b(224,57,5));
    const auto cam=pinhole(rgb);
    core::EgoPosePacket pose;
    pose.transform[3]=7;
    auto surfaces=buildSurfaces({cam},{},pose.transform,cv::Mat1w(8,8,ushort(500)),1.84f);
    ASSERT_EQ(surfaces.grids.size(),1u);
    const auto& sample=surfaces.grids[0][2*8+3];
    EXPECT_NEAR(sample.world[0],12,1.e-5);
    EXPECT_NEAR(sample.world[1],.78125,1.e-5);
    EXPECT_NEAR(sample.world[2],2.03125,1.e-5);
    EXPECT_EQ(sample.bgr,cv::Vec3b(5,57,224));
    auto fallback=buildSurfaces({cam},{},pose.transform,cv::Mat1b(8,8,uchar(8)),1.84f);
    ASSERT_EQ(fallback.grids.size(),1u);
    EXPECT_NEAR(fallback.grids[0].back().world[2],-1.84,1.e-4);
    auto bad=cam;
    bad.projection={};
    EXPECT_TRUE(buildSurfaces({bad},{},pose.transform,{},1.84f).grids.empty());
}

TEST(FreeView, DepthHistoryReprojectsAndRejectsOcclusionsTracksAndResets) {
    DepthHistory history;
    core::CameraColorObservation camera;
    camera.width=camera.height=32;
    camera.projection={16,0,0,0, 16,0,0,0, 1,0,0,0};
    core::EgoPosePacket pose;
    core::PointCloudPacket cloud;
    cv::Mat1w depth(8,8,uint16_t(1030));
    depth(4,5)=600;
    depth(4,3)=0;
    auto update=[&](std::vector<core::Detection> tracks={}) {
        ++cloud.frame_id;
        cloud.timestamp_ns+=500000000;
        return history.refine(depth,{camera},cloud,pose,tracks,1.84f);
    };
    cloud.points={{11,0,0,1}};
    EXPECT_EQ(update(),0u);
    cloud.points.clear();
    pose.transform[3]=1;
    EXPECT_GT(update(),0u);
    EXPECT_LT(depth(4,4),1030);
    EXPECT_GT(depth(4,4),1000);
    EXPECT_EQ(depth(4,5),600);
    EXPECT_EQ(depth(4,3),0);
    cloud.points={{10,0,0,1}};
    core::Detection box{};
    box.x=10;
    box.h=box.l=box.w=2;
    EXPECT_EQ(update({box}),0u);
    EXPECT_EQ(update(),0u);
    EXPECT_EQ(update({box}),0u);
    EXPECT_EQ(update(),0u);
    pose.reset_map=true;
    EXPECT_EQ(update(),0u);
    pose.reset_map=false;
    ++cloud.frame_id;
    EXPECT_EQ(update(),0u);
}

TEST(FreeView, LoadsAndProjectsGlobalNavigationOverlay) {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "lidar-navigation-overlay-test";
    std::filesystem::create_directories(directory);
    const auto route = directory / "route.csv";
    const auto trajectory = directory / "trajectory.csv";
    const auto summary = directory / "summary.json";
    {
        std::ofstream out(route);
        out << "index,x,y,z,clearance_m,heading_rad,arc_length_m\n"
            << "0,0,0,0,1.5,0,0\n"
            << "1,10,0,0,1.5,0,10\n";
    }
    {
        std::ofstream out(trajectory);
        out << "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
               "route_s,cross_track_m,remaining_m,route_segment,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,0,0,0,10,0,3,0\n"
            << "1,1,5,.2,0,3,.1,1,0,5,.2,5,0,2,1\n"
            << "2,2,10,0,0,0,0,0,1,10,0,0,0,0,0\n";
    }
    {
        std::ofstream out(summary);
        out << R"({"recording_duration_s":1.8,"vehicle":{"length_m":4.2,"width_m":1.8}})";
    }
    const auto navigation = NavigationOverlay::load(
        route.string(), trajectory.string(), summary.string());
    EXPECT_FLOAT_EQ(navigation->length(), 10);
    EXPECT_FLOAT_EQ(navigation->duration(), 2);
    EXPECT_DOUBLE_EQ(navigation->recording_duration(), 1.8);
    EXPECT_FLOAT_EQ(navigation->vehicle_length(), 4.2f);
    EXPECT_FLOAT_EQ(navigation->vehicle_width(), 1.8f);
    EXPECT_NEAR(navigation->progress_at(2.5f, .4f), 2.5f, 1e-5f);
    const auto pose = navigation->pose_at_progress(5.0f);
    EXPECT_NEAR(pose.x, 5.0f, 1e-5f);
    EXPECT_NEAR(pose.y, .2f, 1e-5f);
    EXPECT_NEAR(pose.speed, 3.0f, 1e-5f);
    EXPECT_NEAR(pose.cross_track, .2f, 1e-5f);
    const auto timed = navigation->pose_at_time(.5f);
    EXPECT_NEAR(timed.x, 2.5f, 1e-5f);
    EXPECT_NEAR(timed.y, .1f, 1e-5f);
    EXPECT_NEAR(timed.route_s, 2.5f, 1e-5f);
    EXPECT_NEAR(timed.speed, 1.5f, 1e-5f);
    EXPECT_NEAR(timed.steering, .05f, 1e-5f);
    EXPECT_NEAR(timed.cross_track, .1f, 1e-5f);
    EXPECT_NEAR(navigation->pose_at_time(-1).x, 0.0f, 1e-5f);
    EXPECT_NEAR(navigation->pose_at_time(99).x, 10.0f, 1e-5f);
    EXPECT_EQ(navigation->local_at_time(.5f), nullptr);

    Render3DConfig view;
    view.width = 320;
    view.height = 180;
    view.fov_deg = 60;
    view.max_distance = 80;
    view.view_pos = {-5, 0, 5};
    view.view_target = {5, 0, 0};
    core::TemporalOccupancyPacket ego;
    ego.ego_x = 2;
    ego.ego_y = 0;
    ego.ego_z = 1.84f;
    cv::Mat image(180, 320, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat1f depth;
    paintNavigationOverlay(*navigation, ego, view, depth, image);
    EXPECT_GT(cv::countNonZero(image.reshape(1)), 1000);
    EXPECT_EQ(navigation->local_at_progress(2), nullptr);
    const auto timed_plans = directory / "timed_local_plans.csv";
    {
        std::ofstream local(timed_plans);
        local << "step,time_ahead_s,x,y\n"
              << "0,1,5,.2\n"
              << "0,2,8,.1\n"
              << "1,1,10,0\n";
    }
    const auto timed_guided = NavigationOverlay::load(
        route.string(), trajectory.string(), summary.string(), timed_plans.string());
    ASSERT_NE(timed_guided->local_at_time(.5f), nullptr);
    EXPECT_EQ(timed_guided->local_at_time(.5f)->points.size(), 3u);
    EXPECT_FLOAT_EQ(timed_guided->local_at_time(.5f)->horizon_s, 2);
    EXPECT_NEAR(timed_guided->local_at_time(.5f)->target[0], 3, 1e-5);
    EXPECT_NEAR(timed_guided->local_at_time(.5f)->target[1], 0, 1e-5);
    ASSERT_NE(timed_guided->local_at_time(1.5f), nullptr);
    EXPECT_EQ(timed_guided->local_at_time(1.5f)->points.size(), 2u);
    EXPECT_FLOAT_EQ(timed_guided->local_at_time(1.5f)->horizon_s, 1);
    EXPECT_NEAR(timed_guided->local_at_time(1.5f)->target[0], 7, 1e-5);
    EXPECT_NEAR(timed_guided->local_at_time(1.5f)->target[1], 1.2, 1e-5);
    EXPECT_EQ(timed_guided->local_at_time(2), nullptr);
    cv::Mat timed_image = cv::Mat::zeros(image.size(), image.type());
    paintNavigationOverlay(*timed_guided, ego, view, depth, timed_image, .5f);
    EXPECT_GT(cv::countNonZero(timed_image.reshape(1)), 1000);

    const auto bad_time = directory / "bad_time.csv";
    {
        std::ofstream out(bad_time);
        out << "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
               "route_s,cross_track_m,remaining_m,route_segment,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,0,0,0,10,0,0,0\n"
            << "1,1,5,0,0,0,0,0,0,5,0,5,0,0,0\n"
            << "2,1,10,0,0,0,0,0,0,10,0,0,0,0,0\n";
    }
    EXPECT_THROW(NavigationOverlay::load(route.string(), bad_time.string()),
                 std::runtime_error);
    const auto bad_summary = directory / "bad_summary.json";
    std::ofstream(bad_summary) << R"({"recording_duration_s":-1})";
    EXPECT_THROW(NavigationOverlay::load(
                     route.string(), trajectory.string(), bad_summary.string()),
                 std::runtime_error);

    const auto plans = directory / "local_plans.csv";
    {
        std::ofstream out(trajectory);
        out << "step,x,y,yaw_rad,speed_mps,steering_rad,route_s,cross_track_m,"
               "target_forward_m,target_left_m\n"
            << "0,0,0,0,0,0,0,0,3,0\n"
            << "1,5,.2,1.570796,3,.1,5,.2,2,1\n"
            << "2,10,0,0,0,0,10,0,0,0\n";
        std::ofstream local(plans);
        local << "step,time_ahead_s,x,y\n0,1,5,.2\n0,2,8,.1\n1,1,10,0\n";
    }
    auto guided = NavigationOverlay::load(route.string(), trajectory.string(), "", plans.string());
    const auto* first = guided->local_at_progress(4.9f);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->points.size(), 3u);
    EXPECT_FLOAT_EQ(first->horizon_s, 2);
    const auto* second = guided->local_at_progress(5);
    ASSERT_NE(second, nullptr);
    EXPECT_NEAR(second->target[0], 4, 1e-5);
    EXPECT_NEAR(second->target[1], 2.2, 1e-5);
    EXPECT_EQ(guided->local_at_progress(10), nullptr);
    cv::Mat guided_image = cv::Mat::zeros(image.size(), image.type());
    paintNavigationOverlay(*guided, ego, view, depth, guided_image);
    cv::Mat green;
    cv::inRange(guided_image, cv::Scalar(85, 235, 85), cv::Scalar(100, 255, 105), green);
    EXPECT_GT(cv::countNonZero(green), 0);
    std::ofstream(plans) << "step,time_ahead_s,x,y\n0,1,9,.2\n1,1,10,0\n";
    EXPECT_THROW(NavigationOverlay::load(route.string(), trajectory.string(), "", plans.string()),
                 std::runtime_error);
    std::filesystem::remove_all(directory);
}

TEST(FreeView, RoadHistoryReprojectsAndExpires) {
    cv::Mat3b rgb(32,32,cv::Vec3b(20,80,160));
    const auto cam=pinhole(rgb);
    core::EgoPosePacket pose;
    RoadMemory road;
    auto grid=buildSurfaces({cam},{},pose.transform,{},1.84f);
    road.update(grid,pose.transform,{cam},0,2);
    cv::Mat1b valid;
    cv::extractChannel(grid.road,valid,3);
    ASSERT_GT(cv::countNonZero(valid),0);
    const auto first=cv::moments(valid);
    for (auto& p:grid.grids[0]) p.camera_z=0;
    pose.transform[3]=.6f;
    road.update(grid,pose.transform,{cam},1,2);
    cv::extractChannel(grid.road,valid,3);
    auto moved=cv::moments(valid);
    ASSERT_GT(moved.m00,0);
    EXPECT_NEAR(first.m10/first.m00-moved.m10/moved.m00,20,1);
    road.update(grid,pose.transform,{cam},2,2);
    cv::extractChannel(grid.road,valid,3);
    EXPECT_EQ(cv::countNonZero(valid),0);
}

TEST(FreeView, BackgroundOnlyUsesOneContinuousUntrackedFrame) {
    BackgroundMemory history;
    CameraSurfaces s;
    s.width=s.height=3;
    s.grids.emplace_back(9,SurfaceVertex{{8,0,0},8,{15,35,85}});
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](std::vector<core::Detection> tracks={}) {
        ++pose.frame_id;
        pose.timestamp_ns+=500000000;
        history.update(s,pose,tracks);
        return s.background.size();
    };
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    pose.transform[3]=2;
    core::Detection box{};
    box.x=6;
    box.w=box.l=box.h=1;
    EXPECT_EQ(step({box}),0u);
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    ++pose.frame_id;
    EXPECT_EQ(step(),0u);
    pose.reset_map=true;
    EXPECT_EQ(step(),0u);
    pose.reset_map=false;
    pose.timestamp_ns+=500000000;
    EXPECT_EQ(step(),0u);
    s.grids[0][3].camera_z=2;
    EXPECT_EQ(step(),1u);
    EXPECT_EQ(step(),0u);
}

TEST(FreeView, DisocclusionFavoursBackgroundWithoutWritingDepth) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces s;
    s.grids.emplace_back();
    cv::Mat3b image(101,101,cv::Vec3b::all(0));
    cv::Mat1f depth(101,101,1.e30f);
    image.colRange(0,40).setTo(cv::Scalar(0,0,200));
    depth.colRange(0,40).setTo(4);
    image.colRange(61,101).setTo(cv::Scalar(200,0,0));
    depth.colRange(61,101).setTo(16);
    const auto original=depth.clone();
    const cv::Mat1b mask(101,101,uchar(0));
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[0],175);
    EXPECT_LT(image(50,50)[2],25);
    EXPECT_EQ(image(50,10),cv::Vec3b(0,0,200));
    EXPECT_EQ(image(50,90),cv::Vec3b(200,0,0));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
    auto history = std::make_shared<core::TextureKeyframe>();
    history->eye = {-5,0,0};
    history->center = {8,0,0};
    history->quality = 1;
    history->samples = {{8,0,0,0,255,0,255}, {12,0,0,255,0,0,255}};
    auto reverse = std::make_shared<core::TextureKeyframe>(*history);
    reverse->eye = {18,0,0};
    reverse->samples = {{7,0,0,255,0,0,255}};
    core::TextureViews views{reverse,history};
    EXPECT_GT(textureScore(*history, {-5,0,0}), 0);
    EXPECT_GT(textureScore(*reverse, {16,0,0}), 0);
    EXPECT_EQ(textureScore(*reverse, {-5,0,0}), 0);
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off,{views});
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(image(50,10),cv::Vec3b(0,0,200));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
    s.background.push_back({{8,0,0},8,{0,255,0}});
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
}

TEST(FreeView, VehicleSamplesFollowTrackAndExpireOnLossResetOrTimeout) {
    VehicleTextureMemory memory;
    CameraSurfaces s;
    core::EgoPosePacket pose;
    pose.valid=true;
    core::Detection box{};
    box.track_id=42;
    box.w=4; box.l=box.h=2;
    const Points measured{{1,0,0,.1f,100,50,25},{1,0,-.95f,.1f,255,0,0}};
    auto step=[&](const Points& points) {
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        s.setOccluders(pose.transform,{box});
        return memory.update(s,pose,points,3);
    };
    EXPECT_EQ(step(measured),0u);
    ASSERT_EQ(s.occluders.at(0).texture.size(),1u);
    box.x=2; box.rt=CV_PI;
    EXPECT_EQ(step({}),1u);
    auto saved=s.occluders[0].texture.at(0);
    EXPECT_NEAR(saved.world[0],3,.001);
    EXPECT_EQ(saved.bgr,cv::Vec3b(25,50,100));
    EXPECT_LT(saved.weight,1);
    EXPECT_EQ(step({}),1u);
    EXPECT_EQ(step({}),0u);
    step(measured);
    pose.timestamp_ns+=1000000000;
    EXPECT_EQ(step({}),0u);
    step(measured);
    pose.reset_map=true;
    EXPECT_EQ(step({}),0u);
    pose.reset_map=false;
    step(measured);
    box.track_id=7;
    EXPECT_EQ(step({}),0u);
    box.track_id=42;
    EXPECT_EQ(step({}),0u);
    step(measured);
    box.class_id=1;
    EXPECT_EQ(step({}),0u);
}

TEST(FreeView, VehicleTextureFillsOnlyItsOwnVisibleHoles) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces s;
    s.grids.emplace_back();
    core::Detection near{};
    near.track_id=4;
    near.w=near.l=near.h=2;
    auto far=near;
    far.x=3; far.track_id=9;
    s.setOccluders(core::identityTransform(),{far,near});
    s.occluders[0].texture.push_back({{2,0,0},{0,0,255},1});
    cv::Mat1b mask(101,101,uchar(0));
    cv::Mat1f depth(101,101,1.e30f);
    depth.col(0).setTo(12);
    depth(50,51)=3;
    const auto original=depth.clone();
    cv::Mat3b image(101,101,cv::Vec3b::all(0));
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_EQ(image(50,50),cv::Vec3b::all(0));
    for (int i=-2; i<=2; ++i)
        s.occluders[1].texture.push_back({{-1,i*.05f,0},{0,255,0},1});
    composite(view,pose,&s,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(image(50,50)[1],100);
    EXPECT_EQ(image(50,50)[2],0);
    EXPECT_EQ(image(50,51),cv::Vec3b::all(0));
    EXPECT_EQ(cv::norm(depth,original,cv::NORM_INF),0);
}

TEST(FreeView, TrackOcclusionRejectsOnlyHiddenMapAndHistory) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    const auto view=camera.world(pose);
    CameraSurfaces surfaces;
    surfaces.grids.emplace_back();
    core::Detection box{};
    box.track_id=7;
    box.x=10;
    box.w=box.l=box.h=2;
    auto transform=core::identityTransform();
    transform[3]=-10;
    surfaces.setOccluders(transform,{box});
    ASSERT_EQ(surfaces.occluders.size(),1u);
    auto history=std::make_shared<core::TextureKeyframe>();
    history->eye={-5,0,0};
    history->center={8,0,0};
    history->quality=1;
    history->samples={{8,0,0,0,255,0,255}};
    surfaces.background.push_back({{8,0,0},8,{0,255,0}});
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,10.f);
    cv::Mat3b image(101,101,cv::Vec3b(150,0,0));
    // Dense map geometry behind a live track must not win by pixel coverage.
    composite(view,pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off,{{history}});
    EXPECT_GT(depth(50,50),1.e20f);
    EXPECT_EQ(image(50,50)[1],0);
    EXPECT_FLOAT_EQ(depth(3,3),10);
    // Preserve a closer foreground surface and current camera observations.
    depth.setTo(3);
    mask(50,50)=0;
    depth(50,50)=10;
    composite(view,pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_FLOAT_EQ(depth(50,50),10);
    EXPECT_FLOAT_EQ(depth(50,53),3);
    surfaces.setOccluders(transform,{});
    EXPECT_TRUE(surfaces.occluders.empty());
}

TEST(FreeView, MixedDepthSplatsAreNotASupportedSurface) {
    auto camera=exampleCamera();
    core::TemporalOccupancyPacket pose;
    CameraSurfaces surfaces;
    surfaces.grids.emplace_back();
    cv::Mat1b mask(101,101,uchar(255));
    cv::Mat1f depth(101,101,12.f);
    depth(cv::Rect(48,48,5,5)).setTo(4);
    cv::Mat3b image(101,101,cv::Vec3b(150,0,0));
    composite(camera.world(pose),pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_GT(depth(50,50),1.e20f);
    EXPECT_FLOAT_EQ(depth(50,55),12);
    depth.setTo(1.e30f);
    depth(50,50)=4;
    composite(camera.world(pose),pose,&surfaces,false,mask,image,depth,nullptr,Layers::Off);
    EXPECT_EQ(image(50,50),cv::Vec3b(16,12,12));
}

TEST(FreeView, TexturedVisibilityAndSupersampling) {
    auto cam=exampleCamera();
    cam.supersample=2;
    auto scene=example();
    auto surfaces=std::make_shared<CameraSurfaces>();
    surfaces->width=surfaces->height=2;
    surfaces->grids.push_back({{{-1,2,2},4,{12,165,91}},{{-1,-2,2},4,{12,165,91}},
                               {{-1,2,-2},4,{12,165,91}},{{-1,-2,-2},4,{12,165,91}}});
    scene.surfaces=surfaces;
    const auto image=scene.render(cam,false);
    EXPECT_EQ(image.size(),cv::Size(101,101));
    EXPECT_EQ(image.at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    // A single isolated return should be suppressed, a foreground surface
    // with consistent neighbours should occlude the distant texture.
    for (auto& p:surfaces->grids[0]) p.world[0]=6;
    EXPECT_EQ(scene.render(cam,false).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    auto wall=std::make_shared<Points>();
    for (int i=-8;i<=8;++i) for (int j=-8;j<=8;++j)
        wall->push_back({0,.025f*i,.025f*j,.04f,255,0,0});
    scene.points=wall;
    EXPECT_EQ(scene.render(cam,false).at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_supersample",3}}),std::invalid_argument);
}

TEST(FreeView, TimelineInterpolatesShortestYawAndKeepsWorldGeometry) {
    using namespace std::chrono_literals;
    auto a=std::make_shared<Scene>(example());
    auto b=std::make_shared<Scene>(example());
    a->sample_time=RenderClock::now();
    b->sample_time=a->sample_time+100ms;
    a->dispatch_time=a->sample_time-75ms;
    b->dispatch_time=b->sample_time-65ms;
    b->pose.frame_id=1;
    a->pose.ego_yaw=179*CV_PI/180;
    b->pose.ego_yaw=-179*CV_PI/180;
    b->pose.ego_x=3;
    b->pose.ego_y=6;
    b->pose.ego_z=-3;
    History frames{a,b};
    bool between=false;
    auto first=sampleScene(frames,a->sample_time+33333334ns,between);
    EXPECT_TRUE(between);
    EXPECT_EQ(first.points,a->points);
    EXPECT_EQ(first.dispatch_time,a->dispatch_time);
    EXPECT_NEAR(first.pose.ego_x,1,1.e-4);
    EXPECT_NEAR(first.pose.ego_y,2,1.e-4);
    EXPECT_NEAR(first.pose.ego_z,-1,1.e-4);
    EXPECT_NEAR(first.pose.ego_yaw,179.66667*CV_PI/180,1.e-5);
    auto second=sampleScene(frames,a->sample_time+66666668ns,between);
    EXPECT_EQ(second.points,b->points);
    EXPECT_EQ(second.dispatch_time,b->dispatch_time);
    EXPECT_NEAR(second.pose.ego_x,2,1.e-4);
    EXPECT_FLOAT_EQ(a->pose.ego_x,0);
    EXPECT_FLOAT_EQ(sampleScene(frames,b->sample_time+100ms,between).pose.ego_x,3);
    EXPECT_FALSE(between);
    EXPECT_EQ(sampleScene(frames,a->sample_time-1ms,between).points,a->points);
    b->reset_map=true;
    EXPECT_FLOAT_EQ(sampleScene(frames,a->sample_time+80ms,between).pose.ego_x,0);
    EXPECT_FALSE(between);
    b->reset_map=false;
    b->pose.frame_id=3;
    EXPECT_FLOAT_EQ(sampleScene(frames,a->sample_time+80ms,between).pose.ego_x,0);
    EXPECT_FALSE(between);
}

TEST(FreeView, CompactGridKeepsUpdatesAtCapacityAndReusesExpiredCells) {
    MapOptions opt;
    opt.max_points=3000;
    opt.history=2;
    opt.range=250;
    GaussianMap map(opt);
    core::EgoPosePacket pose;
    pose.valid=true;
    Points input;
    for (int i=0;i<=3000;++i) input.push_back({.061f*i,0,0,.1f,1,2,3});
    ASSERT_EQ(map.update(input,pose,{}).size(),3000u);
    pose.frame_id=1;
    Points refreshed;
    for (int i=1;i<3000;i+=2) {
        auto p=input[i]; p.r=200;
        refreshed.push_back(p);
    }
    map.update(refreshed,pose,{});
    pose.frame_id=2;
    const auto now=map.update({input.back()},pose,{});
    ASSERT_EQ(now.size(),1501u);
    EXPECT_EQ(std::count_if(now.begin(),now.end(),[](const auto& p){return p.r==200;}),1500);
    pose.frame_id=3;
    ASSERT_EQ(map.update({input.back()},pose,{}).size(),1u);
}

TEST(FreeView, PlanAndOccupancyMatchMapFrameAndTransform) {
    PerceptionHistory history;
    auto plan=std::make_shared<core::PlanningPacket>();
    plan->frame_id=4;
    plan->is_feasible=true;
    plan->trajectory.resize(2);
    plan->trajectory.back().x=6;
    auto occ=std::make_shared<core::OccupancyPacket>();
    occ->frame_id=4;
    occ->width=2; occ->height=3; occ->depth=2;
    occ->origin_z=-2; occ->voxel_size=.4f;
    occ->classes.resize(occ->cellCount());
    occ->classes[occ->cellIndex(0,0,0)]=9;
    occ->classes[occ->cellIndex(0,1,0)]=9;
    occ->classes[occ->cellIndex(0,1,1)]=1;
    occ->classes[occ->cellIndex(1,1,1)]=11;
    auto control=std::make_shared<core::ControlCommandPacket>();
    control->frame_id=4;
    control->command.is_valid=true;
    control->command.status="Tracking";
    control->command.throttle=.4f;
    ASSERT_TRUE(history.push(plan));
    ASSERT_TRUE(history.push(occ));
    ASSERT_TRUE(history.push(control));
    GaussianPacket frame;
    frame.frame_id=3;
    EXPECT_EQ(history.sample(frame)->state,PlanState::Missing);
    frame.frame_id=4;
    frame.world_from_lidar={0,-1,0,4, 1,0,0,5, 0,0,1,2, 0,0,0,1};
    const auto overlay=history.sample(frame);
    EXPECT_EQ(overlay->state,PlanState::Ready);
    ASSERT_EQ(overlay->path.size(),2u);
    EXPECT_FLOAT_EQ(overlay->path.back()[0],4.f);
    EXPECT_FLOAT_EQ(overlay->path.back()[1],11.f);
    EXPECT_NEAR(overlay->path.back()[2],.21f,.001f);
    EXPECT_FLOAT_EQ(overlay->length,6.f);
    ASSERT_EQ(overlay->labels.size(),cv::Size(3,2));
    EXPECT_EQ(overlay->labels(0,0),Perception::Road);
    EXPECT_EQ(overlay->labels(0,1),Perception::Obstacle);
    EXPECT_EQ(overlay->labels(1,1),Perception::Other);
    EXPECT_EQ(overlay->labels(1,2),Perception::Unknown);
    EXPECT_EQ(overlay->control.get(),control.get());
    frame.frame_id=plan->frame_id=5;
    plan->is_feasible=false;
    history.push(plan);
    const auto blocked=history.sample(frame);
    EXPECT_EQ(blocked->state,PlanState::Infeasible);
    EXPECT_TRUE(blocked->path.empty());
    EXPECT_TRUE(blocked->labels.empty());
    ++frame.frame_id;
    EXPECT_EQ(history.sample(frame)->state,PlanState::Missing);
}

TEST(FreeView, ControlStatusShowsEmergencyBrakeOverlay) {
    Camera cam({{"view3d_perception",true},{"render3d_width",640},
                {"render3d_height",240}});
    Scene scene;
    scene.points=std::make_shared<Points>();
    auto overlay=std::make_shared<Perception>();
    auto control=std::make_shared<core::ControlCommandPacket>();
    control->emergency=true;
    control->command.is_valid=false;
    control->command.brake=1.0f;
    control->command.status="EmergencyStop: Localization degraded";
    control->total_latency_ms=123.0;
    overlay->control=control;
    scene.perception=overlay;
    const auto image=scene.render(cam,false);
    cv::Mat red;
    cv::inRange(image,cv::Scalar(30,30,200),cv::Scalar(80,80,255),red);
    EXPECT_GT(cv::countNonZero(red),20);
}

TEST(FreeView, InstanceOverlayUsesOnlyMatchingSamplesAndRetainsStationaryBoxes) {
    PerceptionHistory history;
    GaussianPacket frame;
    auto send=[&](int id,float x,uint64_t time) {
        frame.frame_id=id;
        frame.timestamp_ns=(id+1)*500000000ULL;
        auto tracks=std::make_shared<core::DetectionPacket>();
        tracks->frame_id=id;
        tracks->timestamp_ns=time;
        auto& d=tracks->detections.emplace_back();
        d.x=x; d.w=4; d.l=2; d.h=1.6f; d.class_id=0;
        d.track_id=7; d.track_age=id+1; d.speed=2;
        EXPECT_TRUE(history.push(tracks));
        return history.sample(frame);
    };
    const auto first=send(0,10,500000000);
    ASSERT_EQ(first->instances.size(),1u);
    EXPECT_FALSE(first->instances.front().show_trail);
    EXPECT_LT(first->instances.front().speed,0);
    const auto second=send(1,11,1000000000);
    ASSERT_EQ(second->instances.size(),1u);
    EXPECT_TRUE(second->instances.front().show_trail);
    EXPECT_FLOAT_EQ(second->instances.front().speed,2);
    EXPECT_EQ(second->instances.front().history.size(),2u);
    EXPECT_TRUE(send(2,12,1000000000)->instances.empty());
    EXPECT_EQ(send(3,13,2000000000)->trails,0u);
    EXPECT_TRUE(frame.tracks.empty());
}

TEST(FreeView, ForecastRequiresFrameAndTimestamp) {
    PerceptionHistory history;
    GaussianPacket frame;
    frame.frame_id=8;
    frame.timestamp_ns=900;
    auto p=std::make_shared<core::PredictionPacket>();
    p->frame_id=8;
    p->timestamp_ns=899;
    EXPECT_TRUE(history.push(p));
    EXPECT_FALSE(history.sample(frame)->predictions);
    p->frame_id=frame.frame_id=9;
    p->timestamp_ns=frame.timestamp_ns;
    EXPECT_TRUE(history.push(p));
    EXPECT_EQ(history.sample(frame)->predictions,p);
    frame.frame_id=10;
    EXPECT_FALSE(history.sample(frame)->predictions);
}

TEST(FreeView, MovingBoxesCompensateEgoMotionAndReset) {
    PerceptionHistory history;
    GaussianPacket frame;
    auto& d=frame.tracks.emplace_back();
    d.x=10; d.w=4; d.l=2; d.h=1.5; d.track_id=3;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
    frame.frame_id=1;
    frame.world_from_lidar[3]=2;
    d.x=8;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
    frame.frame_id=2;
    d.x=9;
    auto overlay=history.sample(frame);
    ASSERT_EQ(overlay->moving.size(),1u);
    EXPECT_EQ(overlay->moving.front().history.size(),3u);
    EXPECT_FLOAT_EQ(overlay->moving.front().corners[0][0],9.f);
    frame.frame_id=3;
    frame.reset_map=true;
    EXPECT_TRUE(history.sample(frame)->moving.empty());
}

TEST(FreeView, LayerSwitchAndPathPixels) {
    Camera cam({{"view3d_perception",true},{"render3d_width",320},{"render3d_height",180}});
    Scene scene;
    scene.points=std::make_shared<Points>();
    auto overlay=std::make_shared<Perception>();
    overlay->path={{0,0,-1.8f},{10,0,-1.8f}};
    overlay->state=PlanState::Ready;
    scene.perception=overlay;
    EXPECT_EQ(cam.layers,Layers::All);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::Path);
    const auto path=scene.render(cam,false);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::Off);
    const auto plain=scene.render(cam,false);
    EXPECT_GT(cv::norm(plain.rowRange(50,180),path.rowRange(50,180),cv::NORM_INF),100);
    cam.key('p');
    EXPECT_EQ(cam.layers,Layers::All);
    overlay->state=PlanState::Infeasible;
    const auto blocked=scene.render(cam,false);
    EXPECT_EQ(cv::norm(plain.rowRange(50,180),blocked.rowRange(50,180),cv::NORM_INF),0);
}

TEST(FreeView, LocalMapPairsInEitherOrderAndRejectsWrongTime) {
    LocalMap overlay;
    auto scene=std::make_shared<Scene>(example());
    auto grid=std::make_shared<core::TemporalOccupancySnapshot>();
    grid->width=grid->height=grid->depth=1;
    grid->classes={9};
    auto map=std::make_shared<core::TemporalOccupancyPacket>();
    map->snapshot=grid;
    map->timestamp_ns=scene->pose.timestamp_ns=100;
    EXPECT_FALSE(overlay.pair(0,scene,nullptr,160));
    auto paired=overlay.pair(0,nullptr,map,160);
    ASSERT_TRUE(paired);
    EXPECT_EQ(paired->inset.size(),cv::Size(160,184));
    EXPECT_FALSE(overlay.pair(1,nullptr,map,160));
    EXPECT_TRUE(overlay.pair(1,scene,nullptr,160));
    map->timestamp_ns++;
    EXPECT_FALSE(overlay.pair(2,scene,nullptr,160));
    EXPECT_THROW(overlay.pair(2,nullptr,map,160),std::runtime_error);
}

TEST(FreeView, RealityPresetsValidateSourceAndNetwork) {
    auto& factory=core::NodeFactory::instance();
    EXPECT_THROW(factory.create("bin_source",{{"replay_hz",-1}}),std::invalid_argument);
    EXPECT_THROW(factory.create("bin_source",{{"input_type","raw_udp"},{"replay_hz",10}}),
                 std::invalid_argument);
    EXPECT_NO_THROW(factory.create("bin_source",{{"input_type","bin"},{"replay_hz",10}}));
    EXPECT_THROW(factory.create("gaussian_map",{{"reality_view",true},{"reality_version",20}}),
                 std::invalid_argument);
    EXPECT_THROW(factory.create("gaussian_map",{{"reality_view",true},{"reality_version",17}}),
                 std::invalid_argument);
    EXPECT_THROW(Camera(nlohmann::json{{"view3d_environment_height",999}}),std::invalid_argument);
}

TEST(FreeView, TemporalReprojectionAccountsForRightwardCameraMotion) {
    TemporalResolve state;
    MeshView view{8,8,8,100,{}, {1,0,0,0,1,0,0,0,1},{}};
    cv::Mat img(8,8,CV_8UC3,cv::Scalar::all(100));
    img.at<cv::Vec3b>(3,4)={120,120,120};
    cv::Mat1f depth(8,8,4.f);
    state.resolve(view,img,depth,{},0,0);
    img.setTo(cv::Scalar::all(100));
    view.eye[0]=.5f;
    state.resolve(view,img,depth,{},1,0);
    EXPECT_GT(img.at<cv::Vec3b>(3,3)[0],100);
    EXPECT_EQ(img.at<cv::Vec3b>(3,4)[0],100);
}

TEST(FreeView, InvalidRatesRejected) {
    auto& factory=core::NodeFactory::instance();
    EXPECT_THROW(factory.create("gaussian_map",{{"map_hz",-1}}),std::invalid_argument);
    EXPECT_THROW(factory.create("free_view_visualizer",{{"video_path_3d","test.mp4"},
                 {"view3d_render_hz",500}}),std::invalid_argument);
    EXPECT_THROW(factory.create("free_view_visualizer",{{"video_path_3d","test.mp4"},
                 {"view3d_render_hz",30},{"view3d_history",1}}),std::invalid_argument);
}

TEST(FreeView, RealityViewLayerControlsAndClipping) {
    Camera cam({{"view3d_show_inset",false},{"view3d_path_only",true}});
    EXPECT_FALSE(cam.show_inset);
    EXPECT_EQ(cam.layers,Layers::Path);
    EXPECT_TRUE(badBridge(5,5.20f,10,540));
    EXPECT_FALSE(badBridge(5,5.01f,10,540));
    EXPECT_FALSE(badBridge(20,23,1,540));
    EXPECT_TRUE(badBridge(20,23,5,540));
    EXPECT_EQ(surfaceWeight(11,10,1),0.f);
    EXPECT_GT(lensWeight(200,400),lensWeight(0,400));
}

TEST(FreeView, RealityViewStaticHistoryIsBoundedAndReset) {
    BackgroundMemory history;
    CameraSurfaces s;
    s.reality=true;
    s.width=s.height=3;
    s.grids.emplace_back(9,SurfaceVertex{{8,0,0},8,{10,50,25}});
    core::EgoPosePacket pose;
    pose.valid=true;
    auto step=[&](){
        ++pose.frame_id;
        pose.timestamp_ns+=100000000;
        history.update(s,pose,{});
        EXPECT_TRUE(s.background.empty());
        return s.keyframes.size();
    };
    EXPECT_EQ(step(),0u);
    EXPECT_EQ(step(),1u);
    EXPECT_EQ(step(),2u);
    EXPECT_EQ(step(),3u);
    EXPECT_EQ(step(),3u);
    ++pose.frame_id;
    EXPECT_EQ(step(),0u);
    pose.timestamp_ns+=500000000;
    EXPECT_EQ(step(),0u);
    pose.reset_map=true;
    EXPECT_EQ(step(),0u);
}

TEST(FreeView, RealityViewOverlappingCamerasPreserveOcclusion) {
    auto cam=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->reality=true;
    surface->width=surface->height=2;
    auto add=[&](float x,cv::Vec3b rgb) {
        surface->grids.push_back({{{x,2,2},4,rgb},{{x,-2,2},4,rgb},
                                   {{x,2,-2},4,rgb},{{x,-2,-2},4,rgb}});
    };
    add(-1,{30,90,150});
    add(-1,{90,110,70});
    add(1,{255,0,0});
    scene.surfaces=surface;
    const auto cpu=scene.render(cam,false);
    EXPECT_EQ(cpu.at<cv::Vec3b>(50,50),cv::Vec3b(60,100,110));
    if (cudaAvailable()) {
        const auto gpu=scene.render(cam,true);
        EXPECT_EQ(gpu.at<cv::Vec3b>(50,50),cv::Vec3b(60,100,110));
        EXPECT_LE(cv::norm(cpu,gpu,cv::NORM_INF),2);
    }
}

TEST(FreeView, CudaTextureAndRoadVisibility) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto cam=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->width=surface->height=2;
    surface->grids.push_back({{{-1,2,2},4,{12,165,91}},{{-1,-2,2},4,{12,165,91}},
                               {{-1,2,-2},4,{12,165,91}},{{-1,-2,-2},4,{12,165,91}}});
    scene.surfaces=surface;
    EXPECT_EQ(scene.render(cam,true).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    surface->road=cv::Mat4b(2,2,cv::Vec4b(175,25,15,1));
    surface->road_to_world=cv::Matx43f(0,0,-2, -2,0,1, 0,-2,1, 0,0,1);
    auto cpu=scene.render(cam,false);
    auto gpu=scene.render(cam,true);
    EXPECT_EQ(gpu.at<cv::Vec3b>(50,50),cv::Vec3b(175,25,15));
    EXPECT_LE(cv::norm(cpu,gpu,cv::NORM_INF),1);
}

TEST(FreeView, CudaReprojectsCachedGeometryAndHandlesReplay) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto camera=exampleCamera();
    auto first=example();
    first.upload_id=101;
    const auto initial=first.render(camera,true);
    camera.azimuth=0;
    const auto moved=first.render(camera,true);
    EXPECT_GT(cv::norm(initial,moved,cv::NORM_INF),100);
    EXPECT_LE(cv::norm(moved,first.render(camera,false),cv::NORM_INF),1);

    // A second snapshot can have the same frame number and point count.
    auto second=first;
    second.upload_id=102;
    second.points=std::make_shared<Points>(Points{{3,0,0,.5f,0,255,0},{0,0,0,.5f,0,255,0}});
    EXPECT_EQ(second.render(camera,true).at<cv::Vec3b>(50,50),cv::Vec3b(0,255,0));
    EXPECT_LE(cv::norm(moved,first.render(camera,true),cv::NORM_INF),1);
}

TEST(FreeView, CudaTextureWithoutPointsAndMapOcclusion) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto camera=exampleCamera();
    auto scene=example();
    auto surface=std::make_shared<CameraSurfaces>();
    surface->width=surface->height=2;
    surface->grids.push_back({{{4,2,2},4,{12,165,91}},{{4,-2,2},4,{12,165,91}},
                               {{4,2,-2},4,{12,165,91}},{{4,-2,-2},4,{12,165,91}}});
    scene.surfaces=surface;
    scene.points=std::make_shared<Points>();
    scene.upload_id=103;
    EXPECT_EQ(scene.render(camera,true).at<cv::Vec3b>(50,50),cv::Vec3b(12,165,91));
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
    // Isolated splats are intentionally filtered as cracks. Use a supported
    // foreground patch to verify that the more distant texture stays hidden.
    auto patch=std::make_shared<Points>();
    for (int y=-10;y<=10;++y)
        for (int z=-10;z<=10;++z)
            patch->push_back({0,.05f*y,.05f*z,.1f,255,0,0});
    scene.points=patch;
    scene.upload_id=104;
    const auto cpu=scene.render(camera,false);
    EXPECT_EQ(cpu.at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    EXPECT_LE(cv::norm(scene.render(camera,true),cpu,cv::NORM_INF),1);
}

TEST(FreeView, CudaMatchesCpu) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto scene=example();
    auto camera=exampleCamera();
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
    camera.ego_vehicle=true;
    camera.supersample=2;
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
}

} // namespace
} // namespace lidar_core::nodes::view
