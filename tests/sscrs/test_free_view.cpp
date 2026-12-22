#include <gtest/gtest.h>
#include "nodes/output/free_view/controls.h"
#include "nodes/output/free_view/scene.h"
#include "nodes/output/free_view/raster.h"
#include "nodes/mapping/gaussian_map.h"
#include "nodes/registry/node_factory.h"

namespace lidar_core::nodes::view {
namespace {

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
    core::Detection box; box.track_id=4; box.w=4; box.h=box.l=2;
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

Scene example() {
    Scene scene;
    scene.points=std::make_shared<Points>(Points{{3,0,0,.5f,0,0,255},{0,0,0,.5f,255,0,0}});
    return scene;
}

Camera exampleCamera() {
    return Camera({{"render3d_width",101},{"render3d_height",101},{"view3d_target",{0,0,0}},
                   {"view3d_elevation",0},{"view3d_distance",5}});
}

TEST(FreeView, GaussianDepthAndColor) {
    const auto scene=example();
    auto camera=exampleCamera();
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(0,0,255));
    camera.azimuth=0;
    EXPECT_EQ(scene.render(camera,false).at<cv::Vec3b>(50,50),cv::Vec3b(255,0,0));
}

TEST(FreeView, CudaMatchesCpu) {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
    auto scene=example();
    auto camera=exampleCamera();
    EXPECT_LE(cv::norm(scene.render(camera,true),scene.render(camera,false),cv::NORM_INF),1);
}

} // namespace
} // namespace lidar_core::nodes::view
