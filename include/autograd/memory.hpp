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

}
