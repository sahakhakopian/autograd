#include "autograd/memory.hpp"

#include <algorithm>
#include <cstdlib>
#include <new>

namespace autograd {

MemoryPool& MemoryPool::instance() {
    static MemoryPool pool;
    return pool;
}

MemoryPool::~MemoryPool() {
    alive_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& list : free_lists_) {
        for (void* ptr : list) {
            std::free(ptr);
        }
        list.clear();
    }
    stats_.cached_bytes = 0;
    stats_.cached_blocks = 0;
}

std::size_t MemoryPool::round_up_alignment(std::size_t bytes) noexcept {
    if (bytes == 0) {
        return 0;
    }
    return ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
}

int MemoryPool::bucket_index_for_bytes(std::size_t bytes, std::size_t& bucket_bytes) noexcept {
    std::size_t min_bytes = std::size_t{1} << kMinBucketShift;
    std::size_t max_bytes = std::size_t{1} << kMaxBucketShift;
    if (bytes > max_bytes) {
        bucket_bytes = round_up_alignment(bytes);
        return -1;
    }
    std::size_t b = min_bytes;
    int idx = 0;
    while (b < bytes && idx < static_cast<int>(kNumBuckets) - 1) {
        b <<= 1;
        ++idx;
    }
    bucket_bytes = b;
    return idx;
}

MemoryPool::Allocation MemoryPool::allocate(std::size_t bytes) {
    if (bytes == 0) {
        return {nullptr, 0};
    }

    std::size_t alloc_bytes = 0;
    int idx = bucket_index_for_bytes(bytes, alloc_bytes);

    void* ptr = nullptr;
    bool hit = false;

    if (idx >= 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& free_list = free_lists_[static_cast<std::size_t>(idx)];
        if (!free_list.empty()) {
            ptr = free_list.back();
            free_list.pop_back();
            stats_.cached_bytes -= alloc_bytes;
            stats_.cached_blocks -= 1;
            hit = true;
        }
    }

    if (!ptr) {
        ptr = std::aligned_alloc(kAlignment, alloc_bytes);
        if (!ptr) {
            throw std::bad_alloc();
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.total_allocations += 1;
        if (hit) {
            stats_.pool_hits += 1;
        } else {
            stats_.pool_misses += 1;
        }
        stats_.active_allocations += 1;
        stats_.active_bytes += alloc_bytes;
        stats_.peak_active_bytes = std::max(stats_.peak_active_bytes, stats_.active_bytes);
    }

    return {ptr, alloc_bytes};
}

void MemoryPool::deallocate(void* ptr, std::size_t allocated_bytes) noexcept {
    if (!ptr || allocated_bytes == 0) {
        return;
    }

    if (!alive_.load(std::memory_order_acquire)) {
        std::free(ptr);
        return;
    }

    std::size_t bucket_bytes = 0;
    int idx = bucket_index_for_bytes(allocated_bytes, bucket_bytes);

    std::lock_guard<std::mutex> lock(mutex_);
    if (stats_.active_allocations > 0) {
        stats_.active_allocations -= 1;
    }
    if (stats_.active_bytes >= allocated_bytes) {
        stats_.active_bytes -= allocated_bytes;
    } else {
        stats_.active_bytes = 0;
    }

    if (idx >= 0 && bucket_bytes == allocated_bytes && alive_.load(std::memory_order_relaxed)) {
        free_lists_[static_cast<std::size_t>(idx)].push_back(ptr);
        stats_.cached_bytes += allocated_bytes;
        stats_.cached_blocks += 1;
    } else {
        std::free(ptr);
    }
}

void MemoryPool::trim() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& list : free_lists_) {
        for (void* ptr : list) {
            std::free(ptr);
        }
        list.clear();
    }
    stats_.cached_bytes = 0;
    stats_.cached_blocks = 0;
}

PoolStats MemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void MemoryPool::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_allocations = 0;
    stats_.pool_hits = 0;
    stats_.pool_misses = 0;
    stats_.peak_active_bytes = stats_.active_bytes;
}

Storage::Storage(std::size_t size, MemoryPool* pool)
    : size_(size), pool_(pool ? pool : &MemoryPool::instance()) {
    if (size_ > 0) {
        auto alloc = pool_->allocate(size_ * sizeof(Scalar));
        data_ = static_cast<Scalar*>(alloc.ptr);
        capacity_bytes_ = alloc.allocated_bytes;
    }
}

Storage::~Storage() {
    if (data_ && pool_) {
        pool_->deallocate(data_, capacity_bytes_);
        data_ = nullptr;
        capacity_bytes_ = 0;
    }
}

}
