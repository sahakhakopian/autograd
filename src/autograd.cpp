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

void accumulate_into(IntrusivePtr<TensorImpl>& target, const Tensor& incoming) {
    if (!incoming.defined()) {
        return;
    }
    if (!target) {
        Tensor c = incoming.is_contiguous() ? incoming.clone() : incoming.contiguous();
        target = c.detach().impl();
        return;
    }

    if (target->shape() != incoming.shape()) {
        throw std::runtime_error("Gradient accumulation shape mismatch: target " +
                                 format_shape(target->shape()) + " vs incoming " +
                                 format_shape(incoming.shape()));
    }

    std::size_t n = target->numel();
    Scalar* dst = target->data_ptr();
    if (incoming.is_contiguous()) {
        const Scalar* src = incoming.data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] += src[i];
        }
    } else {
        const Scalar* src_base = incoming.storage()->data();
        const Shape& shape = incoming.shape();
        const Strides& strides = incoming.strides();
        std::size_t offset = incoming.offset();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] += src_base[detail::flat_to_offset(i, shape, strides, offset)];
        }
    }
}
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

void run_backward(const IntrusivePtr<TensorImpl>& root,
                  const Tensor& grad_output,
                  bool retain_graph) {
    if (!root) {
        throw std::runtime_error("Cannot run backward on an undefined tensor");
    }
    if (!root->requires_grad()) {
        throw std::runtime_error(
            "Tensor does not require grad and does not have a grad_fn");
    }
    if (!grad_output.defined()) {
        throw std::runtime_error("grad_output passed to backward must be defined");
    }
    if (grad_output.shape() != root->shape()) {
        throw std::invalid_argument("grad_output shape " + format_shape(grad_output.shape()) +
                                    " does not match tensor shape " +
                                    format_shape(root->shape()));
    }

    NoGradGuard no_grad;

    if (!root->grad_fn()) {
        accumulate_into(root->grad_, grad_output);
        return;
    }

    std::unordered_set<TensorImpl*> visited;
    std::vector<IntrusivePtr<TensorImpl>> keep_alive;
    std::vector<TensorImpl*> stack;
    stack.push_back(root.get());
    visited.insert(root.get());
    keep_alive.push_back(root);

    while (!stack.empty()) {
        TensorImpl* u = stack.back();
        stack.pop_back();

        const auto& fn = u->grad_fn();
        if (fn->is_released()) {
            throw std::runtime_error(
                "Trying to backward through the graph a second time, but the saved "
                "intermediate results have already been freed. Specify retain_graph=true "
                "when calling backward the first time.");
        }

        for (const auto& inp : fn->inputs()) {
            if (inp && inp->grad_fn() && visited.find(inp.get()) == visited.end()) {
                visited.insert(inp.get());
                keep_alive.push_back(inp);
                stack.push_back(inp.get());
            }
        }
    }

    std::unordered_map<TensorImpl*, std::size_t> indegree;
    indegree.reserve(visited.size());
    for (TensorImpl* u : visited) {
        indegree[u] = 0;
    }
    for (TensorImpl* u : visited) {
        for (const auto& inp : u->grad_fn()->inputs()) {
            if (inp && inp->grad_fn()) {
                auto it = indegree.find(inp.get());
                if (it != indegree.end()) {
                    ++(it->second);
                }
            }
        }
    }

    std::unordered_map<TensorImpl*, IntrusivePtr<TensorImpl>> pending_grads;
    pending_grads.reserve(visited.size());
    accumulate_into(pending_grads[root.get()], grad_output.detach());

    std::queue<TensorImpl*> ready;
    ready.push(root.get());

    while (!ready.empty()) {
        TensorImpl* u = ready.front();
        ready.pop();

        auto pg_it = pending_grads.find(u);
        if (pg_it == pending_grads.end() || !pg_it->second) {
            continue;
        }
        Tensor grad_out(std::move(pg_it->second));
        pending_grads.erase(pg_it);

        if (u->retain_grad()) {
            accumulate_into(u->grad_, grad_out);
        }

        const auto& fn = u->grad_fn();
        std::vector<Tensor> grad_inputs = fn->backward(grad_out);
        const auto& inputs = fn->inputs();
        if (grad_inputs.size() != inputs.size()) {
            throw std::runtime_error("Node " + fn->name() + " returned " +
                                     std::to_string(grad_inputs.size()) +
                                     " gradients, expected " +
                                     std::to_string(inputs.size()));
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const IntrusivePtr<TensorImpl>& v = inputs[i];
            if (!v) {
                continue;
            }
            if (v->requires_grad() && grad_inputs[i].defined()) {
                if (!v->grad_fn()) {
                    accumulate_into(v->grad_, grad_inputs[i]);
                } else {
                    accumulate_into(pending_grads[v.get()], grad_inputs[i]);
                }
            }
            if (v->grad_fn()) {
                auto deg_it = indegree.find(v.get());
                if (deg_it != indegree.end() && --(deg_it->second) == 0) {
                    ready.push(v.get());
                }
            }
        }

        if (!retain_graph) {
            fn->release_saved_variables();
        }
    }
}

}
