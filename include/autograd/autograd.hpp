#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "autograd/memory.hpp"

namespace autograd {

class Tensor;
class TensorImpl;

class GradMode {
public:
    static bool is_enabled() noexcept;
    static void set_enabled(bool enabled) noexcept;
};

class NoGradGuard {
public:
    NoGradGuard() noexcept : prev_(GradMode::is_enabled()) {
        GradMode::set_enabled(false);
    }
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;
    ~NoGradGuard() noexcept {
        GradMode::set_enabled(prev_);
    }

private:
    bool prev_;
};

class SavedTensor {
public:
    SavedTensor() = default;
    explicit SavedTensor(const Tensor& tensor);

    Tensor unpack() const;
    bool defined() const noexcept { return static_cast<bool>(impl_); }

private:
    IntrusivePtr<TensorImpl> impl_;
    std::uint64_t saved_version_ = 0;
};

class Node {
public:
    virtual ~Node() = default;

    virtual std::vector<Tensor> backward(const Tensor& grad_output) = 0;
    virtual std::string name() const = 0;

    virtual void release_saved_variables() {
        saved_tensors_.clear();
        inputs_.clear();
        released_ = true;
    }

    void save_for_backward(const Tensor& t);

    const std::vector<IntrusivePtr<TensorImpl>>& inputs() const noexcept { return inputs_; }
    bool is_released() const noexcept { return released_; }

    std::vector<IntrusivePtr<TensorImpl>> inputs_;
    std::vector<SavedTensor> saved_tensors_;
    bool released_ = false;
};

void run_backward(const IntrusivePtr<TensorImpl>& root,
                  const Tensor& grad_output,
                  bool retain_graph = false);

}
