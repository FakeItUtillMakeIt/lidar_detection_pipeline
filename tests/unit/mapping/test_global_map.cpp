#include <gtest/gtest.h>
#include <filesystem>
#include <cstdlib>
#include "nodes/mapping/temporal_occupancy/temporal_occupancy_map.h"

namespace {
using namespace lidar_core::core;
using lidar_core::nodes::TemporalOccupancyMap;

class GlobalMap : public testing::Test {
protected:
    TemporalMapConfig config;
    std::filesystem::path dir;
    uint64_t seq=0;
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
        pose.source=PoseSource::External;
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

TEST_F(GlobalMap, RejectsForeignFrameAndResolution) {
    TemporalOccupancyMap original(config);
    send(original,0,0,0,13);
    original.flush();
    config.map_frame="another-world";
    TemporalOccupancyMap foreign(config);
    EXPECT_THROW(send(foreign,0,0,0),std::runtime_error);
    config.map_frame="test-world";
    config.resolution=.4f;
    TemporalOccupancyMap wrong_scale(config);
    EXPECT_THROW(send(wrong_scale,0,0,0),std::runtime_error);
}
} // namespace
