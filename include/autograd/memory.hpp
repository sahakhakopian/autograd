#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "autograd/types.hpp"

namespace autograd {

class IntrusiveRefCounted {
public:
    IntrusiveRefCounted() = default;
    IntrusiveRefCounted(const IntrusiveRefCounted&) = delete;
    IntrusiveRefCounted& operator=(const IntrusiveRefCounted&) = delete;
    virtual ~IntrusiveRefCounted() = default;

    void add_ref() const noexcept {
        ref_count_.fetch_add(1, std::memory_order_relaxed);
    }

    void release() const noexcept {
        if (ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete this;
        }
    }

    std::size_t use_count() const noexcept {
        return ref_count_.load(std::memory_order_relaxed);
    }

private:
    mutable std::atomic<std::size_t> ref_count_{0};
};

template <typename T>
class IntrusivePtr {
public:
    IntrusivePtr() noexcept = default;
    IntrusivePtr(std::nullptr_t) noexcept {}

    explicit IntrusivePtr(T* ptr, bool add_ref = true) noexcept : ptr_(ptr) {
        static_assert(std::is_base_of_v<IntrusiveRefCounted, T>,
                      "IntrusivePtr<T> requires T to derive from IntrusiveRefCounted");
        if (ptr_ && add_ref) {
            ptr_->add_ref();
        }
    }

    IntrusivePtr(const IntrusivePtr& other) noexcept : ptr_(other.ptr_) {
        if (ptr_) {
            ptr_->add_ref();
        }
    }

    IntrusivePtr(IntrusivePtr&& other) noexcept : ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    IntrusivePtr(const IntrusivePtr<U>& other) noexcept : ptr_(other.get()) {
        if (ptr_) {
            ptr_->add_ref();
        }
    }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    IntrusivePtr(IntrusivePtr<U>&& other) noexcept : ptr_(other.release_raw()) {}

    ~IntrusivePtr() noexcept {
        if (ptr_) {
            ptr_->release();
        }
    }

    IntrusivePtr& operator=(const IntrusivePtr& other) noexcept {
        if (this != &other) {
            T* old = ptr_;
            ptr_ = other.ptr_;
            if (ptr_) {
                ptr_->add_ref();
            }
            if (old) {
                old->release();
            }
        }
        return *this;
    }

    IntrusivePtr& operator=(IntrusivePtr&& other) noexcept {
        if (this != &other) {
            T* old = ptr_;
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
            if (old) {
                old->release();
            }
        }
        return *this;
    }

    IntrusivePtr& operator=(std::nullptr_t) noexcept {
        reset();
        return *this;
    }

    void reset(T* ptr = nullptr, bool add_ref = true) noexcept {
        T* old = ptr_;
        ptr_ = ptr;
        if (ptr_ && add_ref) {
            ptr_->add_ref();
        }
        if (old) {
            old->release();
        }
    }

    T* release_raw() noexcept {
        T* tmp = ptr_;
        ptr_ = nullptr;
        return tmp;
    }

    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    T& operator*() const noexcept { return *ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    std::size_t use_count() const noexcept {
        return ptr_ ? ptr_->use_count() : 0;
    }

    bool operator==(const IntrusivePtr& other) const noexcept { return ptr_ == other.ptr_; }
    bool operator!=(const IntrusivePtr& other) const noexcept { return ptr_ != other.ptr_; }
    bool operator==(std::nullptr_t) const noexcept { return ptr_ == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
};

template <typename T, typename... Args>
IntrusivePtr<T> make_intrusive(Args&&... args) {
    return IntrusivePtr<T>(new T(std::forward<Args>(args)...), true);
}

struct PoolStats {
    std::size_t active_bytes = 0;
    std::size_t active_allocations = 0;
    std::size_t cached_bytes = 0;
    std::size_t cached_blocks = 0;
    std::size_t total_allocations = 0;
    std::size_t pool_hits = 0;
    std::size_t pool_misses = 0;
    std::size_t peak_active_bytes = 0;

    double hit_rate() const noexcept {
        if (total_allocations == 0) {
            return 0.0;
        }
        return static_cast<double>(pool_hits) / static_cast<double>(total_allocations);
    }
};

class MemoryPool {
public:
    static constexpr std::size_t kAlignment = 64;
    static constexpr std::size_t kMinBucketShift = 6;
    static constexpr std::size_t kMaxBucketShift = 26;
    static constexpr std::size_t kNumBuckets = kMaxBucketShift - kMinBucketShift + 1;

    MemoryPool() = default;
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;
    ~MemoryPool();

    static MemoryPool& instance();

    struct Allocation {
        void* ptr = nullptr;
        std::size_t allocated_bytes = 0;
    };

    Allocation allocate(std::size_t bytes);
    void deallocate(void* ptr, std::size_t allocated_bytes) noexcept;
    void trim();
    PoolStats stats() const;
    void reset_stats();

private:
    static std::size_t round_up_alignment(std::size_t bytes) noexcept;
    static int bucket_index_for_bytes(std::size_t bytes, std::size_t& bucket_bytes) noexcept;

    mutable std::mutex mutex_;
    std::array<std::vector<void*>, kNumBuckets> free_lists_{};
    PoolStats stats_{};
    std::atomic<bool> alive_{true};
};

class Storage : public IntrusiveRefCounted {
public:
    explicit Storage(std::size_t size, MemoryPool* pool = &MemoryPool::instance());
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() override;

    Scalar* data() noexcept { return data_; }
    const Scalar* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    MemoryPool* pool() const noexcept { return pool_; }

    std::uint64_t version() const noexcept {
        return version_.load(std::memory_order_relaxed);
    }
    void bump_version() noexcept {
        version_.fetch_add(1, std::memory_order_relaxed);
    }

private:
    Scalar* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_bytes_ = 0;
    MemoryPool* pool_ = nullptr;
    std::atomic<std::uint64_t> version_{0};
};

}
