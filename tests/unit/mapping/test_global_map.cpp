#include <gtest/gtest.h>
#include <filesystem>
#include <cstdlib>
#include "nodes/mapping/storage/surface_color.h"
#include "nodes/mapping/storage/surface_plane.h"
#include "nodes/mapping/temporal_occupancy/temporal_occupancy_map.h"

namespace {
using namespace lidar_core::core;
using lidar_core::nodes::TemporalOccupancyMap;

class GlobalMap : public testing::Test {
protected:
    TemporalMapConfig config;
    std::filesystem::path dir;
    uint64_t seq=0;
    PoseSource source=PoseSource::External;
    void SetUp() override {
        char path[]="/tmp/lidar-global-XXXXXX";
        ASSERT_NE(mkdtemp(path),nullptr);
        dir=path;
        config.fused_static=true;
        config.global_map_path=(dir/"map.sqlite3").string();
        config.map_frame="test-world";
        config.resolution=1;
        config.map_width=config.map_height=8;
        config.map_depth=4;
        config.recenter_threshold_cells=config.z_recenter_threshold_cells=1;
        config.miss_alpha=1.f;
        config.decay_half_life_s=0;
    }
    void TearDown() override {
        if (!dir.empty()) std::filesystem::remove_all(dir);
    }

    void send(TemporalOccupancyMap& map,float x,float y,float z,uint8_t label=0,uint8_t flag=0) {
        OccupancyPacket grid;
        EgoPosePacket pose;
        grid.producer=OccupancyPacket::Producer::Fusion;
        grid.frame_id=pose.frame_id=++seq;
        grid.timestamp_ns=pose.timestamp_ns=seq*100000000ULL;
        grid.width=grid.height=grid.depth=1;
        grid.voxel_size=1;
        grid.origin_x=grid.origin_y=grid.origin_z=0;
        grid.classes={label};
        grid.evidence={flag};
        pose.valid=true;
        pose.source=source;
        pose.transform[3]=x;
        pose.transform[7]=y;
        pose.transform[11]=z;
        ASSERT_TRUE(map.update(grid,pose));
    }
};

TEST_F(GlobalMap, ReloadsNegativeTilesAndPreservesOtherPartsOfSameTile) {
    {
        TemporalOccupancyMap map(config);
        send(map,-30,-3,-2,13);
        send(map,-10,-3,-2,15);
        EXPECT_EQ(map.classAtWorld(-29.5f,-2.5f,-1.5f),0);
        send(map,-30,-3,-2);
        EXPECT_EQ(map.classAtWorld(-29.5f,-2.5f,-1.5f),13);
        send(map,60,5,20,9);
        // Destruction must also persist the last window.
    }
    TemporalOccupancyMap reopened(config);
    send(reopened,-9.8f,-3,-2);
    EXPECT_EQ(reopened.classAtWorld(-9.5f,-2.5f,-1.5f),15);
    send(reopened,60,5,20);
    EXPECT_EQ(reopened.classAtWorld(60.5f,5.5f,20.5f),9);
}

TEST_F(GlobalMap, ClearsPersistAndOverlapDoesNotRefreshConfidence) {
    {
        TemporalOccupancyMap map(config);
        send(map,0,0,0,13,OccupancyPacket::LidarHit);
        send(map,2,0,0,1);
        EXPECT_FLOAT_EQ(map.confidenceAtWorld(.5f,.5f,.5f),1);
        send(map,0,0,0,0,OccupancyPacket::LidarFree);
        send(map,0,0,2,15);
        send(map,0,0,0);
        EXPECT_EQ(map.classAtWorld(.5f,.5f,2.5f),15);
        map.flush();
    }
    TemporalOccupancyMap reopened(config);
    send(reopened,0,0,0);
    EXPECT_EQ(reopened.classAtWorld(.5f,.5f,.5f),0);
    EXPECT_EQ(reopened.classAtWorld(2.5f,.5f,.5f),0);
    EXPECT_EQ(reopened.classAtWorld(.5f,.5f,2.5f),15);
}

TEST_F(GlobalMap, RelativeOdometryNeedsIsolatedSessions) {
    source=PoseSource::LidarOdometry;
    TemporalOccupancyMap fixed(config);
    EXPECT_THROW(send(fixed,0,0,0,13),std::invalid_argument);
    config.global_map_path=(dir/"map-{session}.sqlite3").string();
    {
        TemporalOccupancyMap first(config);
        send(first,0,0,0,13);
    }
    {
        TemporalOccupancyMap second(config);
        send(second,0,0,0);
        EXPECT_EQ(second.classAtWorld(.5f,.5f,.5f),0);
    }
    size_t files=0;
    for (auto& file:std::filesystem::directory_iterator(dir))
        if (file.path().extension()==".sqlite3") ++files;
    EXPECT_EQ(files,2u);
}

TEST_F(GlobalMap, MeasuredSupportIsIndependentAndRestoresAcrossTileBoundaries) {
    config.lidar_geometry=true;
    config.resolution=.4f;
    config.map_width=config.map_height=32;
    config.map_depth=16;
    OccupancyPacket grid;
    EgoPosePacket pose;
    PointCloudPacket cloud;
    grid.producer=OccupancyPacket::Producer::Fusion;
    grid.width=grid.height=grid.depth=1;
    grid.voxel_size=.4f;
    grid.origin_x=grid.origin_y=grid.origin_z=0;
    grid.classes={13};
    grid.evidence={0};
    pose.valid=true;
    pose.source=PoseSource::External;
    auto scan=[&](TemporalOccupancyMap& map,float x) {
        grid.frame_id=pose.frame_id=cloud.frame_id=++seq;
        grid.timestamp_ns=pose.timestamp_ns=cloud.timestamp_ns=seq*100000000ULL;
        pose.transform[3]=x;
        return map.update(grid,pose,nullptr,nullptr,&cloud);
    };
    {
        TemporalOccupancyMap map(config);
        cloud.points={{-3.05f,.02f,.02f,10},{0,0,0,0},{70,0,0,0}};
        auto frame=scan(map,3.0f);
        ASSERT_TRUE(frame);
        ASSERT_EQ(frame->classes.size(),frame->lidar_support.size());
        // The return at x=-.05 is in the preceding tile, next to cell x=0.
        auto at=[&](float x) {
            return frame->index(int(std::floor((x-frame->origin_x)/.4f)),16,0);
        };
        EXPECT_EQ(frame->lidar_support[at(.2f)],1);
        EXPECT_EQ(frame->classes[at(.2f)],0);
        EXPECT_EQ(frame->lidar_support[at(3.2f)],0);
        EXPECT_EQ(frame->classes[at(3.2f)],13);
        cloud.points.clear();
        ASSERT_TRUE(scan(map,100));
        EXPECT_EQ(scan(map,3)->lidar_support,frame->lidar_support);
        ++cloud.timestamp_ns;
        EXPECT_THROW(map.update(grid,pose,nullptr,nullptr,&cloud),std::invalid_argument);
        EXPECT_THROW(map.update(grid,pose),std::invalid_argument);
    }
    TemporalOccupancyMap reopened(config);
    auto restored=scan(reopened,3);
    ASSERT_TRUE(restored);
    EXPECT_EQ(std::count(restored->lidar_support.begin(),restored->lidar_support.end(),1),18);
}

TEST(SurfacePlane, RejectsLinesAndCornersAndFitsTiltedSurfaces) {
    using lidar_core::nodes::storage::SurfacePlane;
    SurfacePlane slope, line, corner;
    SurfaceSplat s{};
    for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) {
        const float x=.15f*i, y=.15f*j;
        slope.add({x,y,.5f*x,0});
        line.add({x,x,x,0});
        corner.add({x,y,0,0});
        corner.add({0,y,x,0});
    }
    EXPECT_TRUE(slope.supports({.15f,.15f,.075f,0}));
    EXPECT_FALSE(slope.supports({.15f,.15f,.2f,0}));
    EXPECT_FALSE(line.supports({0,0,0,0}));
    slope.orient(s);
    EXPECT_NEAR(s.nx,-57,1);
    EXPECT_NEAR(s.nz,114,1);
    EXPECT_EQ(s.ny,0);
    line.orient(s);
    EXPECT_FALSE(s.nx || s.ny || s.nz);
    corner.orient(s);
    EXPECT_FALSE(s.nx || s.ny || s.nz);
}

TEST(SurfacePlane, FitsDensityConfidenceAndEdgePreservingColour) {
    using namespace lidar_core::nodes::storage;
    SurfacePlane plane;
    SurfaceSplat point{1,2,3,.1f,90,90,90};
    auto isolated=point;
    plane.optimize(isolated,1,4,1);
    EXPECT_LT(isolated.radius,point.radius);
    EXPECT_FLOAT_EQ(isolated.normal_scale,1);
    for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) {
        plane.add({.15f*i,.15f*j,.075f*i,0});
        plane.replaceColor({}, {110,110,110,16});
    }
    auto sparse=point;
    plane.optimize(sparse,1,4,1);
    EXPECT_NEAR(sparse.nx,-57,1);
    EXPECT_NEAR(sparse.nz,114,1);
    EXPECT_NEAR(sparse.normal_scale,.12f,.001f);
    EXPECT_GT(sparse.opacity,isolated.opacity);
    EXPECT_GT(sparse.r,90);
    EXPECT_LT(sparse.r,110);
    EXPECT_EQ(sparse.x,point.x);
    auto observed=point;
    plane.optimize(observed,6,48,1);
    EXPECT_GT(observed.opacity,sparse.opacity);
    EXPECT_EQ(observed.r,90);
    auto edge=point;
    edge.r=230;
    plane.optimize(edge,1,4,1);
    EXPECT_EQ(edge.r,230);
    EXPECT_EQ(edge.g,90);
    for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) {
        plane.add({.15f*i+.05f,.15f*j,.075f*i+.025f,0});
        plane.replaceColor({110,110,110,16},{90,90,90,16});
    }
    auto dense=point;
    plane.optimize(dense,1,4,1);
    EXPECT_LT(dense.radius,sparse.radius);
    EXPECT_EQ(dense.r,90);
    auto thinned=point;
    plane.optimize(thinned,1,4,2);
    EXPECT_GT(thinned.radius,dense.radius);
}

TEST(SurfaceColor, CorrectsOverlapAndSuppressesOccludedReturns) {
    using namespace lidar_core::nodes::storage;
    std::vector<PointXYZI> points;
    std::vector<uint8_t> left(128 * 3, 100), right(128 * 3, 110);
    for (int i = 0; i < 32; ++i) points.push_back({float(4*i), 0, 1, 1});
    points.push_back({0, 0, 4, 1});
    CameraColorObservation a{left.data(),128,1,{1,0,0,0, 0,1,0,0, 0,0,1,0},.5f};
    auto b = a;
    b.rgb = right.data();
    auto colors = projectSurface(points, {a, b});
    ASSERT_EQ(colors.size(), points.size());
    EXPECT_EQ(colors.back().weight, 0);
    for (int i = 0; i < 32; ++i) {
        EXPECT_GT(colors[i].weight, 0);
        EXPECT_NEAR(colors[i].r, 100, .01f);
    }
    SurfaceColor history{100,100,100,128};
    history.fuse({250,250,250,1});
    EXPECT_LT(history.r, 110);
    EXPECT_EQ(history.weight, 128);
}

TEST_F(GlobalMap, OnlineColorFusesOncePerFrameAndRestoresMeasuredSplats) {
    config.lidar_geometry = config.online_rgb = true;
    config.camera_manifest = "synthetic";
    config.surface_budget = 1;
    config.resolution = .4f;
    config.map_width = config.map_height = 32;
    config.map_depth = 16;
    OccupancyPacket grid;
    grid.producer = OccupancyPacket::Producer::Fusion;
    grid.width = grid.height = grid.depth = 1;
    grid.voxel_size = .4f;
    grid.classes = {13};
    grid.evidence = {0};
    EgoPosePacket pose;
    pose.valid = true;
    pose.source = PoseSource::External;
    PointCloudPacket cloud;
    cloud.points = {{3.03f,0,0,1}, {3.04f,0,0,1}, {4.1f,0,0,1}};
    uint8_t pixel[] = {20, 50, 80};
    CameraColorObservation cam{pixel,1,1,{0,0,0,0, 0,0,0,0, 1,0,0,0},.5f,true};
    auto scan = [&](TemporalOccupancyMap& map, float x) {
        grid.frame_id = pose.frame_id = cloud.frame_id = ++seq;
        grid.timestamp_ns = pose.timestamp_ns = cloud.timestamp_ns = seq*100000000ULL;
        pose.transform[3] = x;
        return map.updateWithCameras(grid, pose, nullptr, {cam}, &cloud);
    };
    uint8_t red = 0;
    {
        TemporalOccupancyMap map(config);
        auto first = scan(map, 0);
        ASSERT_EQ(first->surface_splats.size(), 1u);
        EXPECT_EQ(first->surface_splats[0].r, 80);
        EXPECT_EQ(first->surface_splats[0].b, 20);
        EXPECT_FLOAT_EQ(first->surface_splats[0].x, 3.03f);
        pixel[2] = 120;
        auto next = scan(map, 0);
        ASSERT_EQ(next->surface_splats.size(), 1u);
        red = next->surface_splats[0].r;
        EXPECT_NEAR(red, 100, 1);
        EXPECT_EQ(first->surface_splats[0].r, 80);
        cloud.points.clear();
        EXPECT_TRUE(scan(map, 120)->surface_splats.empty());
    }
    TemporalOccupancyMap restored(config);
    auto frame = scan(restored, 0);
    ASSERT_EQ(frame->surface_splats.size(), 1u);
    EXPECT_EQ(frame->surface_splats[0].r, red);
}

TEST_F(GlobalMap, TextureHistoryIsBoundedAndRestored) {
    config.lidar_geometry = config.online_rgb = true;
    config.camera_manifest = "synthetic";
    config.surface_budget = 1;
    config.texture_keyframes = 2;
    config.optimize_splats = true;
    config.resolution = .4f;
    config.map_width = config.map_height = 32;
    config.map_depth = 16;
    OccupancyPacket grid;
    grid.producer = OccupancyPacket::Producer::Fusion;
    grid.width = grid.height = grid.depth = 1;
    grid.voxel_size = .4f;
    grid.classes = {13};
    grid.evidence = {0};
    EgoPosePacket pose;
    pose.valid = true;
    pose.source = PoseSource::External;
    PointCloudPacket cloud;
    for (int i=0; i<16; ++i) cloud.points.push_back({3.1f,.2f*i,.1f,1});
    uint8_t pixel[] = {20, 50, 80};
    CameraColorObservation cam{pixel,1,1,{0,0,0,0, 0,0,0,0, 1,0,0,0},.5f,true};
    auto scan = [&](TemporalOccupancyMap& map, float x) {
        grid.frame_id = pose.frame_id = cloud.frame_id = ++seq;
        grid.timestamp_ns = pose.timestamp_ns = cloud.timestamp_ns = seq*100000000ULL;
        pose.transform[3] = x;
        return map.updateWithCameras(grid, pose, nullptr, {cam}, &cloud);
    };
    {
        TemporalOccupancyMap map(config);
        EXPECT_TRUE(scan(map, 0)->texture_tiles.empty());
        auto previous = scan(map, .1f);
        ASSERT_EQ(previous->texture_tiles.size(), 1u);
        ASSERT_EQ(previous->texture_tiles.front().size(), 1u);
        pixel[2] = 150;
        EXPECT_EQ(scan(map, 3)->texture_tiles.at(0).size(), 1u);
        EXPECT_EQ(scan(map, 6)->texture_tiles.at(0).size(), 2u);
        cloud.points.clear();
        EXPECT_TRUE(scan(map, 120)->texture_tiles.empty());
        EXPECT_EQ(previous->texture_tiles[0][0]->samples.at(0).r, 80);
    }
    TemporalOccupancyMap restored(config);
    auto frame = scan(restored, 0);
    ASSERT_EQ(frame->surface_splats.size(),1u);
    EXPECT_GT(frame->surface_splats[0].normal_scale,0);
    EXPECT_LT(frame->surface_splats[0].opacity,255);
    ASSERT_EQ(frame->texture_tiles.size(), 1u);
    const auto& views = frame->texture_tiles[0];
    ASSERT_EQ(views.size(), 2u);
    EXPECT_EQ(views[0]->samples.size(), 16u);
    EXPECT_EQ(views[0]->samples.at(0).r, 80);
    EXPECT_EQ(views[1]->samples.at(0).r, 150);
    EXPECT_FLOAT_EQ(views[1]->eye[0], 3);
}

TEST_F(GlobalMap, RejectsForeignFrameAndResolution) {
    TemporalOccupancyMap original(config);
    send(original,0,0,0,13);
    original.flush();
    EXPECT_THROW(lidar_core::nodes::GlobalMapStore::open(
        config.global_map_path,config.map_frame,config.resolution,true),std::runtime_error);
    config.map_frame="another-world";
    TemporalOccupancyMap foreign(config);
    EXPECT_THROW(send(foreign,0,0,0),std::runtime_error);
    config.map_frame="test-world";
    config.resolution=.4f;
    TemporalOccupancyMap wrong_scale(config);
    EXPECT_THROW(send(wrong_scale,0,0,0),std::runtime_error);
}
} // namespace
