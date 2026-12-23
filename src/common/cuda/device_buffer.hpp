#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace lidar_core::cuda {

struct DeviceAllocator {
    static const DeviceAllocator current;
    char* allocate(size_t bytes) const {
        void* ptr = nullptr;
        const auto err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("DeviceBuffer::resize cudaMalloc failed: ") +
                                     cudaGetErrorString(err));
        return static_cast<char*>(ptr);
    }
    void deallocate(char* ptr, size_t) const noexcept { cudaFree(ptr); }
};
inline const DeviceAllocator DeviceAllocator::current{};

// RAII wrapper around a CUDA device allocation. Non-copyable, movable.
template <typename T, typename Allocator = DeviceAllocator>
class DeviceBuffer {
  public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t n) { resize(n); }

    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), allocator_(other.allocator_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            allocator_ = other.allocator_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }

    size_t size() const { return size_; }

    void resize(size_t n) {
        if (n == size_) {
            return;
        }
        reset();
        if (n == 0) {
            return;
        }
        // Save the allocating stream/pool even if this buffer is moved or
        // released after the enclosing inference has returned.
        allocator_ = Allocator::current;
        ptr_ = reinterpret_cast<T*>(allocator_.allocate(n * sizeof(T)));
        size_ = n;
    }

    void copyFromHost(const T* src, size_t n) {
        if (n == 0) {
            return;
        }
        if (n > size_) {
            throw std::out_of_range("DeviceBuffer::copyFromHost exceeds buffer size");
        }
        cudaError_t err = cudaMemcpy(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("DeviceBuffer::copyFromHost cudaMemcpy failed: ") +
                cudaGetErrorString(err));
        }
    }

    void copyToHost(T* dst, size_t n) const {
        if (n == 0) {
            return;
        }
        if (n > size_) {
            throw std::out_of_range("DeviceBuffer::copyToHost exceeds buffer size");
        }
        cudaError_t err = cudaMemcpy(dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("DeviceBuffer::copyToHost cudaMemcpy failed: ") +
                cudaGetErrorString(err));
        }
    }

  private:
    void reset() noexcept {
        if (ptr_ != nullptr) {
            allocator_.deallocate(reinterpret_cast<char*>(ptr_), size_ * sizeof(T));
            ptr_ = nullptr;
        }
        size_ = 0;
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
    Allocator allocator_{};
};

}  // namespace lidar_core::cuda
