// src/core/async_pipeline.cpp
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/core/async_pipeline.h"
#include "lidar_core/interfaces/i_source_node.h"
#include "lidar_core/interfaces/i_infer_node.h"
#include <iostream>

namespace lidar_core {
namespace core {

AsyncPipeline::AsyncPipeline(const std::string& id, size_t queue_size)
    : id_(id), queue_size_(queue_size), input_queue_(queue_size) {
    pipeline_ = std::make_shared<Pipeline>(id);
}

AsyncPipeline::~AsyncPipeline() {
    stop();
}

bool AsyncPipeline::buildFromJson(const nlohmann::json& config) {
    return pipeline_->buildFromJson(config);
}

bool AsyncPipeline::start() {
    if (running_) return true;

    if (!pipeline_->start()) {
        return false;
    }

    running_ = true;
    start_time_ = std::chrono::high_resolution_clock::now();

    // 启动读取线程和推理线程
    reader_thread_ = std::thread(&AsyncPipeline::readerLoop, this);
    infer_thread_ = std::thread(&AsyncPipeline::inferLoop, this);

    LOG_INFO_FMT("[AsyncPipeline {}] Started with queue_size={}", id_, queue_size_);
    return true;
}

void AsyncPipeline::stop() {
    if (!running_) return;

    running_ = false;
    input_queue_.stop();

    if (reader_thread_.joinable()) reader_thread_.join();
    if (infer_thread_.joinable()) infer_thread_.join();

    pipeline_->stop();
    LOG_INFO_FMT("[AsyncPipeline {}] Stopped", id_);
}

bool AsyncPipeline::isRunning() const {
    return running_ && !failed_ && (!infer_finished_ || pipeline_->keepOpen());
}

double AsyncPipeline::getFPS() const {
    auto now = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(now - start_time_).count();
    return sec > 0 ? processed_frames_.load() / sec : 0;
}

void AsyncPipeline::readerLoop() {
    auto source_node = std::dynamic_pointer_cast<nodes::ISourceNode>(
        pipeline_->getNode("source"));

    if (!source_node) {
        LOG_ERROR_FMT("[AsyncPipeline {}] source node not found or wrong type", id_);
        running_ = false;
        return;
    }

    LOG_INFO_FMT("[AsyncPipeline {}] Reader thread started", id_);

    // An empty UDP poll is transient. File readers can report EOF immediately.
    auto last_frame = std::chrono::steady_clock::now();
    while (running_ && !failed_) {
        auto cloud = std::make_shared<PointCloudPacket>();
        if (!source_node->readNext(cloud)) {
            if (source_node->atEnd()) break;
            if (std::chrono::steady_clock::now() - last_frame >= std::chrono::seconds(5)) {
                LOG_INFO_FMT("[AsyncPipeline {}] No input for 5 seconds", id_);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        // 非阻塞推入队列
        while (running_ && !failed_ && !input_queue_.try_push(cloud)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        last_frame = std::chrono::steady_clock::now();
    }

    // 通知推理线程没有更多数据
    input_queue_.stop();
    LOG_INFO_FMT("[AsyncPipeline {}] Reader thread finished", id_);
}

void AsyncPipeline::inferLoop() {
    auto infer_node = std::dynamic_pointer_cast<nodes::IInferNode>(
        pipeline_->getNode("infer"));

    if (!infer_node) {
        LOG_ERROR_FMT("[AsyncPipeline {}] infer node not found", id_);
        running_ = false;
        return;
    }

    LOG_INFO_FMT("[AsyncPipeline {}] Infer thread started", id_);

    while (running_) {
        auto cloud = input_queue_.pop();
        if (!cloud) break;  // 队列关闭

        // 执行推理（会自动 broadcast 到下游节点）
        try {
            infer_node->pushData(*cloud);
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[AsyncPipeline {}] Frame {} failed: {}", id_, (*cloud)->frame_id, e.what());
            failed_ = true;
            break;
        }

        processed_frames_++;
    }

    infer_finished_ = true;
    LOG_INFO_FMT("[AsyncPipeline {}] Infer thread finished", id_);
}

} // namespace core
} // namespace lidar_core
