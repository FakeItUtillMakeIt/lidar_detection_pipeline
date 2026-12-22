#include <gtest/gtest.h>
#include <chrono>
#include <thread>

#include "lidar_core/core/async_pipeline.h"
#include "lidar_core/core/node_factory.h"
#include "lidar_core/interfaces/i_infer_node.h"
#include "lidar_core/interfaces/i_source_node.h"

namespace {
using namespace lidar_core;

// Simulate an empty poll before the first frame and between frames.
class PollingSource final : public nodes::ISourceNode {
public:
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    void pushData(std::shared_ptr<core::BasePacket>) override {}
    void setInputPath(const std::string&) override {}
    void setInputType(const std::string&) override {}
    std::string getInputPath() const override { return {}; }
    bool atEnd() const override { return polls_ >= 4; }
    bool readNext(std::shared_ptr<core::PointCloudPacket> packet) override {
        if (atEnd() || ++polls_ % 2) return false;
        packet->frame_id = polls_ / 2;
        return true;
    }
private:
    int polls_ = 0;
};

class Collector final : public nodes::IInferNode {
public:
    bool fail = false;
    bool start() override { running_ = true; return true; }
    void stop() override { running_ = false; }
    bool loadModel(const std::string&) override { return true; }
    void setModelParams(const std::string&, float, float) override {}
    std::string getModelPath() const override { return {}; }
    void pushData(std::shared_ptr<core::BasePacket> packet) override {
        if (fail) throw std::runtime_error("inference failed");
        frames.push_back(packet->frame_id);
    }
    std::vector<uint64_t> frames;
};

TEST(AsyncPipeline, RetriesEmptyPollsAndDrainsQueueAtEndOfInput) {
    auto& factory = core::NodeFactory::instance();
    factory.registerCreator("polling", [](const auto&) { return std::make_shared<PollingSource>(); });
    factory.registerCreator("collector", [](const auto&) { return std::make_shared<Collector>(); });
    core::AsyncPipeline pipeline("async-test", 1);
    ASSERT_TRUE(pipeline.buildFromJson(nlohmann::json::parse(R"({
        "nodes": [{"id": "source", "type": "polling"}, {"id": "infer", "type": "collector"}],
        "edges": [{"from": "source", "to": "infer"}]
    })")));
    ASSERT_TRUE(pipeline.start());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pipeline.isRunning() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_FALSE(pipeline.isRunning());
    pipeline.stop();
    auto sink = std::dynamic_pointer_cast<Collector>(pipeline.getPipeline()->getNode("infer"));
    ASSERT_NE(sink, nullptr);
    EXPECT_EQ(sink->frames, (std::vector<uint64_t>{1, 2}));
}

TEST(AsyncPipeline, InferenceFailureStopsReplayAndReportsError) {
    auto& factory = core::NodeFactory::instance();
    factory.registerCreator("polling_error", [](const auto&) { return std::make_shared<PollingSource>(); });
    factory.registerCreator("failing", [](const auto&) {
        auto node = std::make_shared<Collector>();
        node->fail = true;
        return node;
    });
    core::AsyncPipeline pipeline("failure-test", 1);
    ASSERT_TRUE(pipeline.buildFromJson(nlohmann::json::parse(R"({
        "nodes": [{"id": "source", "type": "polling_error"}, {"id": "infer", "type": "failing"}],
        "edges": [{"from": "source", "to": "infer"}]
    })")));
    ASSERT_TRUE(pipeline.start());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pipeline.isRunning() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_FALSE(pipeline.isRunning());
    pipeline.stop();
    EXPECT_TRUE(pipeline.failed());
    EXPECT_EQ(pipeline.getProcessedFrames(), 0u);
}
} // namespace
