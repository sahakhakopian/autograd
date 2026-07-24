#include "autograd/losses.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "autograd/ops.hpp"

namespace autograd {

namespace {

inline Scalar sigmoid_scalar(Scalar x) noexcept {
    if (x >= 0.0) {
        Scalar z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    Scalar z = std::exp(x);
    return z / (1.0 + z);
}

class BCEWithLogitsNode : public Node {
public:
    BCEWithLogitsNode(const Tensor& logits, const Tensor& targets)
        : n_(logits.numel()) {
        inputs_.push_back(logits.impl());
        inputs_.push_back(targets.impl());
        save_for_backward(logits);
        save_for_backward(targets);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor logits = saved_tensors_[0].unpack();
        Tensor targets = saved_tensors_[1].unpack();
        Scalar scale = grad_output.item() / static_cast<Scalar>(n_);

        Tensor d_logits;
        if (inputs_[0]->requires_grad()) {
            d_logits = detail::make_contiguous_tensor(logits.shape(), false);
            Tensor lc = logits.contiguous();
            Tensor tc = targets.contiguous();
            const Scalar* pl = lc.data();
            const Scalar* pt = tc.data();
            Scalar* dst = d_logits.data();
            for (std::size_t i = 0; i < n_; ++i) {
                dst[i] = scale * (sigmoid_scalar(pl[i]) - pt[i]);
            }
        }

        Tensor d_targets;
        if (inputs_[1]->requires_grad()) {
            d_targets = mul(logits, -scale);
        }
        return {d_logits, d_targets};
    }

    std::string name() const override { return "BCEWithLogitsBackward"; }

private:
    std::size_t n_;
};

class CrossEntropyNode : public Node {
public:
    CrossEntropyNode(const Tensor& logits,
                     const Tensor& probs,
                     std::vector<std::size_t> targets)
        : targets_(std::move(targets)) {
        inputs_.push_back(logits.impl());
        save_for_backward(probs);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor probs = saved_tensors_[0].unpack();
        std::size_t N = probs.size(0);
        std::size_t C = probs.size(1);
        Scalar scale = grad_output.item() / static_cast<Scalar>(N);

        Tensor grad_in = detail::make_contiguous_tensor({N, C}, false);
        const Scalar* pp = probs.data();
        Scalar* dst = grad_in.data();

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t y = targets_[i];
            for (std::size_t c = 0; c < C; ++c) {
                Scalar ind = (c == y) ? 1.0 : 0.0;
                dst[i * C + c] = scale * (pp[i * C + c] - ind);
            }
        }
        return {grad_in};
    }

    void release_saved_variables() override {
        targets_.clear();
        targets_.shrink_to_fit();
        Node::release_saved_variables();
    }

    std::string name() const override { return "CrossEntropyBackward"; }

private:
    std::vector<std::size_t> targets_;
};

}

Tensor mse_loss(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("mse_loss: shape mismatch " + format_shape(pred.shape()) +
                                    " vs " + format_shape(target.shape()));
    }
    Tensor diff = sub(pred, target);
    return mean(mul(diff, diff));
}

Tensor l1_loss(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("l1_loss: shape mismatch " + format_shape(pred.shape()) +
                                    " vs " + format_shape(target.shape()));
    }
    return mean(abs(sub(pred, target)));
}

Tensor binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets) {
    if (logits.shape() != targets.shape()) {
        throw std::invalid_argument("binary_cross_entropy_with_logits: shape mismatch " +
                                    format_shape(logits.shape()) + " vs " +
                                    format_shape(targets.shape()));
    }
    if (logits.numel() == 0) {
        throw std::invalid_argument("binary_cross_entropy_with_logits on empty tensor");
    }

    Tensor lc = logits.contiguous();
    Tensor tc = targets.contiguous();
    const Scalar* pl = lc.data();
    const Scalar* pt = tc.data();
    std::size_t n = lc.numel();

    Scalar total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        Scalar x = pl[i];
        Scalar t = pt[i];
        Scalar max_val = std::max(x, 0.0);
        total += max_val - x * t + std::log1p(std::exp(-std::abs(x)));
    }

    Tensor out = Tensor::scalar(total / static_cast<Scalar>(n), false);
    if (GradMode::is_enabled() && (logits.requires_grad() || targets.requires_grad())) {
        out.impl()->requires_grad_ = true;
        out.impl()->grad_fn_ = std::make_shared<BCEWithLogitsNode>(logits, targets);
    }
    return out;
}

Tensor cross_entropy_loss(const Tensor& logits, const std::vector<std::size_t>& targets) {
    if (logits.ndim() != 2) {
        throw std::invalid_argument("cross_entropy_loss: logits must be 2-D (N, C), got " +
                                    format_shape(logits.shape()));
    }
    std::size_t N = logits.size(0);
    std::size_t C = logits.size(1);
    if (N == 0 || C == 0) {
        throw std::invalid_argument("cross_entropy_loss: empty batch or zero classes");
    }
    if (targets.size() != N) {
        throw std::invalid_argument("cross_entropy_loss: targets length " +
                                    std::to_string(targets.size()) +
                                    " does not match batch size " + std::to_string(N));
    }
    for (std::size_t i = 0; i < N; ++i) {
        if (targets[i] >= C) {
            throw std::out_of_range("cross_entropy_loss: target class " +
                                    std::to_string(targets[i]) + " out of range [0, " +
                                    std::to_string(C) + ")");
        }
    }

    Tensor lc = logits.contiguous();
    const Scalar* pl = lc.data();
    Tensor probs = detail::make_contiguous_tensor({N, C}, false);
    Scalar* pp = probs.data();

    Scalar total_loss = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const Scalar* row = pl + i * C;
        Scalar* prow = pp + i * C;

        Scalar max_val = row[0];
        for (std::size_t c = 1; c < C; ++c) {
            if (row[c] > max_val) {
                max_val = row[c];
            }
        }

        Scalar sum_exp = 0.0;
        for (std::size_t c = 0; c < C; ++c) {
            Scalar e = std::exp(row[c] - max_val);
            prow[c] = e;
            sum_exp += e;
        }
        Scalar inv_sum = 1.0 / sum_exp;
        for (std::size_t c = 0; c < C; ++c) {
            prow[c] *= inv_sum;
        }

        std::size_t y = targets[i];
        Scalar log_prob_y = (row[y] - max_val) - std::log(sum_exp);
        total_loss -= log_prob_y;
    }

    Tensor out = Tensor::scalar(total_loss / static_cast<Scalar>(N), false);
    if (GradMode::is_enabled() && logits.requires_grad()) {
        out.impl()->requires_grad_ = true;
        out.impl()->grad_fn_ = std::make_shared<CrossEntropyNode>(logits, probs, targets);
    }
    return out;
}

}
