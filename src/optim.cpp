#include "autograd/optim.hpp"

#include <cmath>
#include <stdexcept>

namespace autograd {

Optimizer::Optimizer(std::vector<Tensor> params, Scalar lr)
    : params_(std::move(params)), lr_(lr) {
    if (lr < 0.0) {
        throw std::invalid_argument("Optimizer learning rate must be non-negative");
    }
}

void Optimizer::zero_grad() {
    for (auto& p : params_) {
        if (p.defined()) {
            p.zero_grad();
        }
    }
}

SGD::SGD(std::vector<Tensor> params,
         Scalar lr,
         Scalar momentum,
         Scalar dampening,
         Scalar weight_decay,
         bool nesterov)
    : Optimizer(std::move(params), lr),
      momentum_(momentum),
      dampening_(dampening),
      weight_decay_(weight_decay),
      nesterov_(nesterov),
      velocity_(params_.size()) {
    if (nesterov_ && (momentum_ <= 0.0 || dampening_ != 0.0)) {
        throw std::invalid_argument("Nesterov momentum requires momentum > 0 and dampening == 0");
    }
}

void SGD::step() {
    NoGradGuard ng;
    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        Tensor& p = params_[idx];
        if (!p.defined() || !p.has_grad()) {
            continue;
        }
        if (!p.is_contiguous()) {
            throw std::runtime_error("Optimizer requires contiguous parameter tensors");
        }
        Tensor g = p.grad().contiguous();
        Scalar* p_data = p.data();
        const Scalar* g_data = g.data();
        std::size_t n = p.numel();

        if (momentum_ != 0.0 && !velocity_[idx].defined()) {
            velocity_[idx] = Tensor::zeros(p.shape(), false);
            Scalar* v_data = velocity_[idx].data();
            for (std::size_t i = 0; i < n; ++i) {
                Scalar d_p = g_data[i] + weight_decay_ * p_data[i];
                v_data[i] = d_p;
                Scalar upd = nesterov_ ? (d_p + momentum_ * v_data[i]) : v_data[i];
                p_data[i] -= lr_ * upd;
            }
        } else if (momentum_ != 0.0) {
            Scalar* v_data = velocity_[idx].data();
            for (std::size_t i = 0; i < n; ++i) {
                Scalar d_p = g_data[i] + weight_decay_ * p_data[i];
                v_data[i] = momentum_ * v_data[i] + (1.0 - dampening_) * d_p;
                Scalar upd = nesterov_ ? (d_p + momentum_ * v_data[i]) : v_data[i];
                p_data[i] -= lr_ * upd;
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                Scalar d_p = g_data[i] + weight_decay_ * p_data[i];
                p_data[i] -= lr_ * d_p;
            }
        }
        p.bump_version();
    }
}

}
