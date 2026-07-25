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

Adam::Adam(std::vector<Tensor> params,
           Scalar lr,
           Scalar beta1,
           Scalar beta2,
           Scalar eps,
           Scalar weight_decay)
    : Optimizer(std::move(params), lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay),
      m_(params_.size()),
      v_(params_.size()) {}

void Adam::step() {
    NoGradGuard ng;
    ++step_count_;
    Scalar bias_corr1 = 1.0 - std::pow(beta1_, static_cast<Scalar>(step_count_));
    Scalar bias_corr2 = 1.0 - std::pow(beta2_, static_cast<Scalar>(step_count_));

    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        Tensor& p = params_[idx];
        if (!p.defined() || !p.has_grad()) {
            continue;
        }
        if (!p.is_contiguous()) {
            throw std::runtime_error("Optimizer requires contiguous parameter tensors");
        }
        if (!m_[idx].defined()) {
            m_[idx] = Tensor::zeros(p.shape(), false);
            v_[idx] = Tensor::zeros(p.shape(), false);
        }

        Tensor g = p.grad().contiguous();
        Scalar* p_data = p.data();
        const Scalar* g_data = g.data();
        Scalar* m_data = m_[idx].data();
        Scalar* v_data = v_[idx].data();
        std::size_t n = p.numel();

        for (std::size_t i = 0; i < n; ++i) {
            Scalar grad = g_data[i] + weight_decay_ * p_data[i];
            m_data[i] = beta1_ * m_data[i] + (1.0 - beta1_) * grad;
            v_data[i] = beta2_ * v_data[i] + (1.0 - beta2_) * grad * grad;
            Scalar m_hat = m_data[i] / bias_corr1;
            Scalar v_hat = v_data[i] / bias_corr2;
            p_data[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
        p.bump_version();
    }
}

AdamW::AdamW(std::vector<Tensor> params,
             Scalar lr,
             Scalar beta1,
             Scalar beta2,
             Scalar eps,
             Scalar weight_decay)
    : Optimizer(std::move(params), lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay),
      m_(params_.size()),
      v_(params_.size()) {}

void AdamW::step() {
    NoGradGuard ng;
    ++step_count_;
    Scalar bias_corr1 = 1.0 - std::pow(beta1_, static_cast<Scalar>(step_count_));
    Scalar bias_corr2 = 1.0 - std::pow(beta2_, static_cast<Scalar>(step_count_));

    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        Tensor& p = params_[idx];
        if (!p.defined() || !p.has_grad()) {
            continue;
        }
        if (!p.is_contiguous()) {
            throw std::runtime_error("Optimizer requires contiguous parameter tensors");
        }
        if (!m_[idx].defined()) {
            m_[idx] = Tensor::zeros(p.shape(), false);
            v_[idx] = Tensor::zeros(p.shape(), false);
        }

        Tensor g = p.grad().contiguous();
        Scalar* p_data = p.data();
        const Scalar* g_data = g.data();
        Scalar* m_data = m_[idx].data();
        Scalar* v_data = v_[idx].data();
        std::size_t n = p.numel();

        for (std::size_t i = 0; i < n; ++i) {
            p_data[i] -= lr_ * weight_decay_ * p_data[i];
            Scalar grad = g_data[i];
            m_data[i] = beta1_ * m_data[i] + (1.0 - beta1_) * grad;
            v_data[i] = beta2_ * v_data[i] + (1.0 - beta2_) * grad * grad;
            Scalar m_hat = m_data[i] / bias_corr1;
            Scalar v_hat = v_data[i] / bias_corr2;
            p_data[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
        p.bump_version();
    }
}

RMSprop::RMSprop(std::vector<Tensor> params,
                 Scalar lr,
                 Scalar alpha,
                 Scalar eps,
                 Scalar weight_decay,
                 Scalar momentum)
    : Optimizer(std::move(params), lr),
      alpha_(alpha),
      eps_(eps),
      weight_decay_(weight_decay),
      momentum_(momentum),
      sq_avg_(params_.size()),
      buf_(params_.size()) {}

void RMSprop::step() {
    NoGradGuard ng;
    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        Tensor& p = params_[idx];
        if (!p.defined() || !p.has_grad()) {
            continue;
        }
        if (!p.is_contiguous()) {
            throw std::runtime_error("Optimizer requires contiguous parameter tensors");
        }
        if (!sq_avg_[idx].defined()) {
            sq_avg_[idx] = Tensor::zeros(p.shape(), false);
            if (momentum_ > 0.0) {
                buf_[idx] = Tensor::zeros(p.shape(), false);
            }
        }

        Tensor g = p.grad().contiguous();
        Scalar* p_data = p.data();
        const Scalar* g_data = g.data();
        Scalar* sq_data = sq_avg_[idx].data();
        std::size_t n = p.numel();

        if (momentum_ > 0.0) {
            Scalar* b_data = buf_[idx].data();
            for (std::size_t i = 0; i < n; ++i) {
                Scalar grad = g_data[i] + weight_decay_ * p_data[i];
                sq_data[i] = alpha_ * sq_data[i] + (1.0 - alpha_) * grad * grad;
                b_data[i] = momentum_ * b_data[i] + grad / (std::sqrt(sq_data[i]) + eps_);
                p_data[i] -= lr_ * b_data[i];
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                Scalar grad = g_data[i] + weight_decay_ * p_data[i];
                sq_data[i] = alpha_ * sq_data[i] + (1.0 - alpha_) * grad * grad;
                p_data[i] -= lr_ * grad / (std::sqrt(sq_data[i]) + eps_);
            }
        }
        p.bump_version();
    }
}

Scalar clip_grad_norm(const std::vector<Tensor>& params, Scalar max_norm, Scalar eps) {
    if (max_norm < 0.0) {
        throw std::invalid_argument("clip_grad_norm: max_norm must be non-negative");
    }
    NoGradGuard ng;
    Scalar total_sq = 0.0;
    for (const auto& p : params) {
        if (!p.defined() || !p.has_grad()) {
            continue;
        }
        Tensor g = p.grad();
        const Scalar* gd = g.data();
        std::size_t n = g.numel();
        for (std::size_t i = 0; i < n; ++i) {
            total_sq += gd[i] * gd[i];
        }
    }
    Scalar total_norm = std::sqrt(total_sq);
    Scalar clip_coef = max_norm / (total_norm + eps);
    if (clip_coef < 1.0) {
        for (const auto& p : params) {
            if (!p.defined() || !p.has_grad()) {
                continue;
            }
            Tensor g = p.grad();
            Scalar* gd = g.data();
            std::size_t n = g.numel();
            for (std::size_t i = 0; i < n; ++i) {
                gd[i] *= clip_coef;
            }
        }
    }
    return total_norm;
}

}
