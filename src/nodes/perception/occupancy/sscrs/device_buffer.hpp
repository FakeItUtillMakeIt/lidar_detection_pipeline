#pragma once
#include "common/cuda/device_buffer.hpp"

namespace sscrs {

// All SSC-RS temporaries and Thrust scratch space within an inference are
// produced and consumed on one stream. Standalone operators stay synchronous.
struct StreamAllocator {
    using value_type = char;
    cudaStream_t stream = nullptr;
    cudaMemPool_t pool = nullptr;
    static thread_local StreamAllocator current;

    char* allocate(size_t bytes) const {
        void* ptr = nullptr;
        const auto status = pool ? cudaMallocFromPoolAsync(&ptr, bytes, pool, stream)
                                 : cudaMalloc(&ptr, bytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return static_cast<char*>(ptr);
    }

    void deallocate(char* ptr, size_t) const noexcept {
        if (pool) cudaFreeAsync(ptr, stream);
        else cudaFree(ptr);
    }
};

class AllocationScope {
    StreamAllocator previous_;
public:
    AllocationScope(cudaStream_t stream, cudaMemPool_t pool)
        : previous_(StreamAllocator::current) {
        StreamAllocator::current = {stream, pool};
    }
    ~AllocationScope() { StreamAllocator::current = previous_; }
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;
};

template<class T>
using DeviceBuffer = lidar_core::cuda::DeviceBuffer<T, StreamAllocator>;

} // namespace sscrs
