#include "lidar_core/core/node_factory.h"
#include "nodes/perception/tracking/ocsort_adapter.h"
#include <gtest/gtest.h>
#include <set>

namespace {
using namespace lidar_core::core;

struct Sink final : Node {
    std::shared_ptr<DetectionPacket> last;
    bool start() override { return true; }
    void stop() override {}
    void pushData(std::shared_ptr<BasePacket> packet) override {
        last = std::dynamic_pointer_cast<DetectionPacket>(packet);
    }
};

TEST(OccupancyInstances, MetricBoxesDistinctClassesAndNoiseRejection) {
    auto node = NodeFactory::instance().create("occupancy_instance_extractor",{{"range_m",18}});
    auto sink = std::make_shared<Sink>();
    ASSERT_TRUE(node);
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto grid = std::make_shared<OccupancyPacket>();
    grid->frame_id=3;
    grid->timestamp_ns=500000000;
    grid->width=80; grid->height=32; grid->depth=10;
    grid->origin_x=-4; grid->origin_y=-4; grid->origin_z=-2;
    grid->voxel_size=.4f;
    grid->classes.assign(grid->cellCount(),0);
    auto fill = [&](int x,int y,int nx,int ny,int nz,int label) {
        for (int a=x; a<x+nx; ++a) for (int b=y; b<y+ny; ++b)
            for (int z=1; z<=nz; ++z) grid->classes[grid->cellIndex(a,b,z)]=label;
    };
    fill(20,10,10,5,4,1);
    fill(30,10,2,2,4,6);  // touching person
    fill(22,20,2,5,3,3);
    fill(5,8,10,5,4,1);   // ego
    fill(65,8,10,5,4,1);  // out of range
    fill(15,21,1,1,1,6);
    fill(35,12,10,5,4,13);
    const auto original = grid->classes;
    node->pushData(grid);
    ASSERT_TRUE(sink->last);
    EXPECT_EQ(grid->classes,original);
    EXPECT_EQ(sink->last->frame_id,grid->frame_id);
    EXPECT_EQ(sink->last->timestamp_ns,grid->timestamp_ns);
    auto& boxes=sink->last->detections;
    ASSERT_EQ(boxes.size(),3u);
    std::set<int> types;
    for (const auto& b:boxes) types.insert(b.class_id);
    EXPECT_EQ(types,(std::set<int>{0,1,2}));
    const auto& car=boxes.front();
    EXPECT_EQ(car.class_id,0);
    EXPECT_NEAR(car.x,6,.01);
    EXPECT_NEAR(car.y,1,.01);
    EXPECT_NEAR(car.z,-.8f,.01);
    EXPECT_NEAR(car.w,4,.01);
    EXPECT_NEAR(car.l,2,.01);
    EXPECT_NEAR(car.h,1.6f,.01);
    EXPECT_NEAR(car.rt,0,.01);
    std::fill(grid->classes.begin(),grid->classes.end(),0);
    node->pushData(grid);
    EXPECT_TRUE(sink->last->detections.empty());
    grid->classes.pop_back();
    EXPECT_THROW(node->pushData(grid),std::runtime_error);
}

Detection box(float x,int type=0) {
    Detection d{};
    d.x=x; d.class_id=type; d.w=4; d.l=2; d.h=1.6f; d.score=.85f;
    return d;
}

TEST(OccupancyInstances, SeparateTrackerCannotResetOriginalDetectionIds) {
    lidar_core::nodes::OCSortAdapter original, other;
    original.init(.3f,1,0);
    std::vector<Detection> detections{box(10)};
    original.update(detections);
    const int first=detections[0].track_id;
    ASSERT_GT(first,0);
    other.init(.3f,1,0);
    detections.push_back(box(30));
    original.update(detections);
    EXPECT_EQ(detections[0].track_id,first);
    EXPECT_GT(detections[1].track_id,first);
}

TEST(OccupancyInstances, PoseCompensationTimeClassIsolationAndReset) {
    auto node=NodeFactory::instance().create("occupancy_instance_tracker",nlohmann::json::object());
    auto sink=std::make_shared<Sink>();
    ASSERT_TRUE(node);
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto send = [&](int id,float ego,std::vector<Detection> detections,bool reset=false) {
        auto pose=std::make_shared<EgoPosePacket>();
        auto boxes=std::make_shared<DetectionPacket>();
        boxes->detections=std::move(detections);
        pose->frame_id=boxes->frame_id=id;
        pose->timestamp_ns=boxes->timestamp_ns=500000000ULL*(id+1);
        pose->transform[3]=ego;
        pose->valid=true;
        pose->reset_map=reset;
        node->pushData(boxes);
        node->pushData(pose);
        return sink->last->detections;
    };
    const auto a=send(0,0,{box(-12),box(10)});
    const auto b=send(1,2,{box(-14),box(9),box(9,1)});
    ASSERT_EQ(b.size(),3u);
    EXPECT_EQ(b[0].track_id,a[0].track_id);
    EXPECT_NEAR(b[0].speed,0,.001);
    EXPECT_NEAR(b[1].speed,2,.001);
    EXPECT_NEAR(b[1].x,9,.001);
    EXPECT_EQ(b[1].track_id,a[1].track_id);
    EXPECT_NE(b[1].track_id,b[2].track_id);
    EXPECT_EQ(b[2].track_age,1);
    EXPECT_TRUE(send(2,3,{}).empty());
    const auto c=send(3,4,{box(7)});
    EXPECT_NE(c[0].track_id,b[1].track_id);
    const auto d=send(4,5,{box(6)},true);
    EXPECT_NE(d[0].track_id,c[0].track_id);
    EXPECT_EQ(d[0].track_age,1);
    auto pose=std::make_shared<EgoPosePacket>();
    auto boxes=std::make_shared<DetectionPacket>();
    pose->valid=true;
    pose->timestamp_ns=100;
    boxes->timestamp_ns=101;
    node->pushData(pose);
    EXPECT_THROW(node->pushData(boxes),std::runtime_error);
}
}

TEST(OccupancyInstances, OptionalGapRecoveryAndTimeout) {
    auto node=NodeFactory::instance().create("occupancy_instance_tracker",{{"max_missed",1}});
    auto sink=std::make_shared<Sink>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto send=[&](int id,bool observed,float start=10) {
        auto pose=std::make_shared<EgoPosePacket>();
        auto tracks=std::make_shared<DetectionPacket>();
        pose->valid=true;
        pose->frame_id=tracks->frame_id=id;
        pose->timestamp_ns=tracks->timestamp_ns=(id+1)*500000000ULL;
        if (observed) tracks->detections.push_back(box(start+id));
        node->pushData(pose);
        node->pushData(tracks);
        return sink->last->detections;
    };
    const int first=send(0,true).at(0).track_id;
    EXPECT_NEAR(send(1,true).at(0).speed,2,.1);
    EXPECT_TRUE(send(2,false).empty());
    auto recovered=send(3,true).at(0);
    EXPECT_EQ(recovered.track_id,first);
    EXPECT_EQ(recovered.track_age,3);
    EXPECT_NEAR(recovered.speed,2,.1);
    send(4,false);
    send(5, false);
    EXPECT_NE(send(6, true).at(0).track_id, first);
    const auto before = send(7, true).at(0);
    send(8, false);
    const auto after = send(9, true, -50).at(0);
    EXPECT_NE(after.track_id, before.track_id);
    EXPECT_EQ(after.track_age, 1);
    EXPECT_FLOAT_EQ(after.speed, 0);
}

TEST(OccupancyInstances, AdaptiveSeparatesNarrowBridgeAndKeepsShortPerson) {
    auto node = NodeFactory::instance().create("occupancy_instance_extractor", {{"adaptive", true}});
    auto sink = std::make_shared<Sink>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto g = std::make_shared<OccupancyPacket>();
    g->width = 40;
    g->height = 16;
    g->depth = 6;
    g->voxel_size = .4f;
    g->origin_x = g->origin_y = g->origin_z = 0;
    g->classes.resize(g->cellCount());
    for (int x = 8; x < 30; ++x)
        for (int y = 2; y <= 6; ++y)
            if (x < 18 || x >= 20 || y == 4)
                for (int z = 1; z <= 4; ++z)
                    g->classes[g->cellIndex(x, y, z)] = 1;
    for (int z = 1; z <= 2; ++z)
        g->classes[g->cellIndex(14, 10, z)] = 6;
    g->classes[g->cellIndex(17, 10, 1)] = 6;
    node->pushData(g);
    ASSERT_TRUE(sink->last);
    EXPECT_EQ(sink->last->source, DetectionPacket::Source::Occupancy);
    const auto& b = sink->last->detections;
    ASSERT_EQ(b.size(), 3u);
    EXPECT_EQ(b[0].class_id, 0);
    EXPECT_EQ(b[1].class_id, 1);
    EXPECT_NEAR(b[1].h, .8f, .01f);
    EXPECT_EQ(b[2].class_id, 0);
    EXPECT_GT(b[2].x - b[0].x, 4.f);
}

TEST(OccupancyInstances, WeakSurfaceEdgeExtendsConfirmedClusterOnly) {
    auto node = NodeFactory::instance().create("occupancy_instance_extractor",
                                               {{"range_m", 40}, {"adaptive", false}});
    auto sink = std::make_shared<Sink>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto g = std::make_shared<OccupancyPacket>();
    g->width = 50;
    g->height = 20;
    g->depth = 6;
    g->voxel_size = .4f;
    g->origin_x = g->origin_y = g->origin_z = 0;
    g->classes.assign(g->cellCount(), 0);
    for (int x = 8; x < 14; ++x)
        for (int y = 6; y < 12; ++y)
            for (int z = 1; z <= 4; ++z)
                g->classes[g->cellIndex(x, y, z)] = 1;
    // A single visible layer connected to the dense body belongs to the same
    // vehicle. A separate single layer has no seed and must remain noise.
    for (int x = 14; x < 23; ++x)
        for (int y = 8; y < 11; ++y)
            g->classes[g->cellIndex(x, y, 1)] = 1;
    g->classes[g->cellIndex(35, 4, 1)] = 1;
    node->pushData(g);
    ASSERT_TRUE(sink->last);
    ASSERT_EQ(sink->last->detections.size(), 1u);
    const auto& b = sink->last->detections.front();
    const float extent_x =
        std::abs(std::cos(b.rt)) * b.w * .5f + std::abs(std::sin(b.rt)) * b.l * .5f;
    EXPECT_GE(b.x + extent_x, 8.8f);
}

TEST(OccupancyInstances, FusionPairsBothOrdersWithoutDuplicatingOrMutatingInputs) {
    using Source = DetectionPacket::Source;
    auto node = NodeFactory::instance().create("instance_fusion", nlohmann::json::object());
    auto sink = std::make_shared<Sink>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto occ = std::make_shared<DetectionPacket>(), pp = std::make_shared<DetectionPacket>();
    occ->source = Source::Occupancy;
    pp->source = Source::PointPillars;
    occ->timestamp_ns = pp->timestamp_ns = 100;
    occ->frame_id = pp->frame_id = 3;
    occ->detections = {box(10), box(20)};
    pp->detections = {box(10.2f), box(10.4f), box(20, 1), box(-6), box(-6.1f), box(45), box(30)};
    pp->detections.back().score = .4f;
    node->pushData(pp);
    ASSERT_FALSE(sink->last);
    node->pushData(occ);
    ASSERT_TRUE(sink->last);
    EXPECT_EQ(sink->last->source, Source::Fused);
    EXPECT_EQ(sink->last->timestamp_ns, 100u);
    EXPECT_EQ(sink->last->frame_id, 3u);
    const auto& b = sink->last->detections;
    ASSERT_EQ(b.size(), 3u);
    EXPECT_TRUE(b[0].pillar_supported);
    EXPECT_TRUE(b[1].pillar_supported);
    EXPECT_NEAR(b[1].x, 10.1f, .001);
    EXPECT_FALSE(b[2].pillar_supported);
    EXPECT_EQ(b[2].class_id, 0);
    EXPECT_FLOAT_EQ(occ->detections[0].x, 10);
    EXPECT_FALSE(pp->detections[3].pillar_supported);
    pp->detections.clear();
    node->pushData(occ);
    node->pushData(pp);
    EXPECT_EQ(sink->last->detections.size(), 2u);
    pp->timestamp_ns++;
    node->pushData(occ);
    EXPECT_THROW(node->pushData(pp), std::runtime_error);
    pp->timestamp_ns--;
    pp->frame_id++;
    node->pushData(pp);
    EXPECT_THROW(node->pushData(occ), std::runtime_error);
}

TEST(OccupancyInstances, MotionAssociationKeepsFastVehiclesAndRejectsLateralJumps) {
    auto node = NodeFactory::instance().create("occupancy_instance_tracker",
                                               {{"max_missed", 2}, {"motion_association", true}});
    auto sink = std::make_shared<Sink>();
    node->addDownstream(sink);
    ASSERT_TRUE(node->start());
    auto send = [&](int frame, std::vector<Detection> objects, float ego = 0.f) {
        auto pose = std::make_shared<EgoPosePacket>();
        auto boxes = std::make_shared<DetectionPacket>();
        pose->valid = true;
        pose->transform[3] = ego;
        pose->frame_id = boxes->frame_id = frame;
        pose->timestamp_ns = boxes->timestamp_ns = 500000000ULL * (frame + 1);
        for (auto& d : objects)
            d.pillar_supported = true;
        boxes->detections = std::move(objects);
        node->pushData(boxes);
        node->pushData(pose);
        return sink->last->detections;
    };
    const auto first = send(0, {box(5), box(24), box(-10)});
    auto lateral = box(-11);
    lateral.y = 5;
    // The order changes and the ego moves. The first car has no box overlap.
    const auto next = send(1, {box(23), lateral, box(9)}, 1);
    EXPECT_EQ(next[0].track_id, first[1].track_id);
    EXPECT_NEAR(next[0].speed, 0, .01);
    EXPECT_NE(next[1].track_id, first[2].track_id);
    EXPECT_EQ(next[2].track_id, first[0].track_id);
    EXPECT_NEAR(next[2].speed, 10, .4);
    // Two observations competing for a single prediction cannot inherit the same ID.
    const auto third = send(2, {box(12), box(13)}, 2);
    EXPECT_EQ(third[1].track_id, first[0].track_id);
    EXPECT_NE(third[0].track_id, third[1].track_id);
    send(3, {});
    const auto recovered = send(4, {box(21)}, 4);
    EXPECT_EQ(recovered[0].track_id, first[0].track_id);
    EXPECT_NEAR(recovered[0].speed, 10, .3);
    send(5, {});
    const auto far = send(6, {box(-20)});
    EXPECT_NE(far[0].track_id, first[0].track_id);
    EXPECT_EQ(far[0].track_age, 1);

    // A centroid that jitters and comes back has almost zero net velocity.
    send(7, {box(-19.2f)});
    const auto parked = send(8, {box(-20)});
    EXPECT_EQ(parked[0].track_id, far[0].track_id);
    EXPECT_LE(parked[0].speed, .151f);
    // Repeated detections near a parked car must not hijack it from the closer box.
    const auto nearby = send(9, {box(-14.5f), box(-20)});
    EXPECT_EQ(nearby[1].track_id, far[0].track_id);
    EXPECT_NE(nearby[0].track_id, far[0].track_id);
}
