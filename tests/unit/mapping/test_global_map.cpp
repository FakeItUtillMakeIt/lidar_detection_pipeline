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

namespace photo = lidar_core::nodes::storage::photo;

TEST(PhotometricFit, DepthOrderedComposite) {
    photo::Pixel pixel{};
    for (int i = 4; i >= 0; --i) pixel.insert(i,1+i,.5f);
    ASSERT_EQ(pixel.count,4);
    ASSERT_TRUE(pixel.composite());
    EXPECT_EQ(pixel.hits[0].id,0u);
    EXPECT_EQ(pixel.hits[3].id,3u);
    EXPECT_NEAR(pixel.hits[0].alpha,8.f/15,1e-6f);
    EXPECT_NEAR(pixel.hits[3].alpha,1.f/15,1e-6f);
}

TEST(PhotometricFit, HeldPixelsAndOccludedPointsCannotTrain) {
    auto pose = lidar_core::core::identityTransform();
    pose[3] = 7;
    photo::View view{{100,0,12,0, 0,100,6,0, 0,0,1,0},24,12,
                     {{10,6,5,{0,0,0}},{14,6,5,{150,100,50}}}};
    photo::Cloud cloud{{7,0,5,.2f,100,100,100},{7,0,6,.2f,100,100,100}};
    auto run = [&] { return photo::fit(cloud,{view},pose,photo::Anchors{cloud,{}}); };
    auto a = run();
    EXPECT_EQ(a.held,1u);
    EXPECT_EQ(a.train,1u);
    ASSERT_EQ(a.delta.size(),1u);
    EXPECT_EQ(a.delta.at(photo::key(cloud.front())).rgb,(photo::RGB{7,0,-7}));
    view.rays[0].target = {150,100,50};
    auto b = run();
    EXPECT_EQ(b.delta.at(photo::key(cloud.front())).rgb,a.delta.at(photo::key(cloud.front())).rgb);
    EXPECT_LT(b.after,b.before);
    view.rays[1].depth = 1;
    EXPECT_TRUE(run().delta.empty());
}

TEST(PhotometricFit, BaselineRemovesPriorAndUpdateStaysBounded) {
    photo::View view{{100,0,12,0, 0,100,6,0, 0,0,1,0},24,12,
                     {{10,6,5,{100,100,100}},{14,6,5,{255,255,255}}}};
    photo::Cloud cloud{{0,0,5,.2f,116,116,116}};
    auto result = photo::fit(cloud,{view},lidar_core::core::identityTransform(),photo::Anchors{{{0,0,5,.2f,100,100,100}}, {}});
    EXPECT_NEAR(result.baseline,0,1e-5);
    EXPECT_NEAR(result.before,16,1e-5);
    EXPECT_NEAR(result.after,16,1e-5);
    EXPECT_EQ(result.delta.at(photo::key(cloud[0])).rgb,(photo::RGB{16,16,16}));
}

#ifdef TEST_PHOTO_CUDA
#include <cuda_runtime.h>
TEST(PhotometricFit, CudaMatchesCpuAndFiniteDifferences) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
    photo::View view{{100,0,12,0, 0,100,6,0, 0,0,1,0},24,12,
                     {{10,6,5,{120,110,100}},{14,6,5,{104,98,96}},{15,6,9,{0,0,0}}}};
    photo::Cloud cloud;
    // More than one block contends for the same pixels, including equal depths.
    for (int i = 0; i < 512; ++i)
        cloud.push_back({.01f,0,5.f+.01f*(i%7),.2f,uint8_t(95+i%10),100,105,0,127,0,128,.3f});
    const std::vector<photo::View> views{view,view};
    auto ref = photo::cpuBatch(cloud,views);
    photo::CudaBackend backend;
    auto gpu = backend.run(cloud,views);
    ASSERT_EQ(backend.run(cloud,{view}).train,1u);
    ASSERT_EQ(gpu.views,2u);
    ASSERT_EQ(gpu.held.size(),2u);
    ASSERT_EQ(gpu.train,2u);
    ASSERT_EQ(ref.held.size(),gpu.held.size());
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(gpu.held[0].hits[i].id,7u*i);
        EXPECT_NEAR(gpu.held[0].hits[i].alpha,ref.held[0].hits[i].alpha,1e-5);
    }
    ASSERT_EQ(gpu.gradients.size(),cloud.size());
    for (size_t i = 0; i < cloud.size(); ++i) {
        EXPECT_NEAR(gpu.gradients[i].weight,ref.gradients[i].weight,1e-5);
        EXPECT_NEAR(gpu.gradients[i].opacity,ref.gradients[i].opacity,1e-3);
        EXPECT_NEAR(gpu.gradients[i].scale,ref.gradients[i].scale,1e-3);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(gpu.gradients[i].sum[c],ref.gradients[i].sum[c],1e-4);
            EXPECT_NEAR(gpu.gradients[i].position[c],ref.gradients[i].position[c],2e-3);
            EXPECT_NEAR(gpu.gradients[i].normal[c],ref.gradients[i].normal[c],1e-3);
        }
    }
    auto loss = [&](int red) {
        cloud[0].r = red;
        std::vector<photo::Pixel> pixels;
        photo::rasterize(view,cloud,pixels);
        auto& pixel = pixels[1];
        EXPECT_TRUE(pixel.composite());
        float error = pixel.predict(cloud.data())[0]-pixel.ray.target[0];
        return error*error;  // two identical views, quadratic region of Huber
    };
    float plus = loss(96), minus = loss(94);
    EXPECT_NEAR(gpu.gradients[0].sum[0],(minus-plus)/2,1e-3);
}
#endif

TEST(PhotometricFit, PlaneConstraintsBudgetAndPruning) {
    photo::Cloud raw{{-.001f,0,5,.12f,120,100,80,0,0,127,192,.2f}};
    photo::Gradient g;
    g.weight=1; g.error=45; g.opacity=-800; g.scale=700;
    g.position={9000,1000,20000};
    g.normal={400,800,500};
    auto delta=photo::refine(raw[0],g,{});
    ASSERT_TRUE(delta.split);
    EXPECT_NEAR(delta.shift[2],0,1e-6);
    EXPECT_LE(photo::length(delta.shift),.01501f);
    EXPECT_EQ(photo::block(photo::key(raw[0]))[0],-1);
    photo::Tiles tiles;
    tiles.merge({{photo::key(raw[0]),delta}},1);
    photo::Anchors anchors;
    auto cloud=raw;
    EXPECT_EQ(tiles.apply(cloud,anchors,1,2).splits,0u);
    cloud=raw;
    EXPECT_EQ(tiles.apply(cloud,anchors,20,3).splits,1u);
    ASSERT_EQ(cloud.size(),2u);
    EXPECT_EQ(anchors.raw[0].x,raw[0].x);
    EXPECT_EQ(cloud[0].z,raw[0].z);
    EXPECT_EQ(cloud[1].z,raw[0].z);
    EXPECT_LT(cloud[0].opacity,raw[0].opacity);
    EXPECT_NE(cloud[0].nx,0);
    cloud=raw;
    EXPECT_EQ(tiles.apply(cloud,anchors,20,6).pruned,1u);
    tiles.merge({},33);
    EXPECT_EQ(tiles.size(),0u);
}

TEST(PhotometricFit, ShapeGradientsMatchFiniteDifferences) {
    photo::View view{{100,0,12,0, 0,100,6,0, 0,0,1,0},24,12,{{14,7,5,{115,110,110}}}};
    photo::Cloud cloud{{0,0,5,.2f,96,100,102,0,127,0,150,.4f},
                       {.05f,0,5.1f,.2f,119,120,118,0,0,127,180,.3f}};
    auto grad=photo::cpuBatch(cloud,{view}).gradients[0];
    auto loss=[&](photo::Splat s) {
        cloud[0]=s;
        std::vector<photo::Pixel> pixels;
        photo::rasterize(view,cloud,pixels);
        auto& pixel=pixels[1];
        EXPECT_TRUE(pixel.composite());
        auto rgb=pixel.predict(cloud.data());
        float v=0;
        for (int c=0;c<3;++c) v+=.5f*std::pow(rgb[c]-pixel.ray.target[c],2);
        return v;
    };
    const auto base=cloud[0];
    auto check=[&](auto perturb,float h,float expected) {
        auto a=base,b=base;
        perturb(a,h); perturb(b,-h);
        float plus=loss(a), minus=loss(b);
        EXPECT_NEAR((minus-plus)/(2*h),expected,.25f+.01f*std::abs(expected));
    };
    check([](auto& s,float d){s.x+=d;},.001f,grad.position[0]);
    check([](auto& s,float d){s.z+=d;},.001f,grad.position[2]);
    check([](auto& s,float d){s.radius*=1+d;},.005f,grad.scale);
    check([](auto& s,float d){s.opacity=std::lround(s.opacity*(1+d));},1.f/150,grad.opacity);
    check([](auto& s,float d){s.nx=std::lround(127*d);},1.f/127,grad.normal[0]);
}

TEST(PhotometricFit, HistoricalViewsOnlyTrainAndDecay) {
    photo::Keyframes keys;
    lidar_core::core::EgoPosePacket pose;
    photo::View view{{100,0,12,0, 0,100,6,0, 0,0,1,0},24,12,
                     {{10,6,5,{0,0,0}},{14,6,5,{110,110,110}}}};
    for (unsigned i=1;i<=7;++i) {
        pose.transform[3]=float(i);
        keys.observe({view},pose,i,5);
    }
    auto history=keys.select(8,pose);
    ASSERT_EQ(history.size(),5u);
    ASSERT_EQ(history.front().rays.size(),1u);
    EXPECT_FLOAT_EQ(history.front().projection[3],-300);
    EXPECT_LT(history.front().rays[0].weight,history.back().rays[0].weight);
    EXPECT_LT(history.back().rays[0].weight,1.f);
    EXPECT_EQ(history.back().rays[0].u,14);
    pose.transform[3]=20;
    EXPECT_TRUE(keys.select(9,pose).empty());
    keys.observe({view},pose,9,5);
    EXPECT_EQ(keys.select(10,pose).size(),1u);
}
