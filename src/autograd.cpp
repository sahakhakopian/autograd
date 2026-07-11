#include "autograd/autograd.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "autograd/tensor.hpp"

namespace autograd {

namespace {
thread_local bool g_grad_enabled = true;

}

bool GradMode::is_enabled() noexcept {
    return g_grad_enabled;
}

void GradMode::set_enabled(bool enabled) noexcept {
    g_grad_enabled = enabled;
}

SavedTensor::SavedTensor(const Tensor& tensor) {
    if (tensor.defined()) {
        impl_ = tensor.detach().impl();
        saved_version_ = tensor.version();
    }
}

Tensor SavedTensor::unpack() const {
    if (!impl_) {
        return Tensor();
    }
    if (impl_->version() != saved_version_) {
        throw std::runtime_error(
            "One of the variables needed for gradient computation has been modified by an "
            "in-place operation (saved version " +
            std::to_string(saved_version_) + ", current version " +
            std::to_string(impl_->version()) + ")");
    }
    return Tensor(impl_);
}

void Node::save_for_backward(const Tensor& t) {
    saved_tensors_.emplace_back(t);
}

}
