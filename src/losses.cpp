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

}
