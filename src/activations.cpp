#include "autograd/activations.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "autograd/ops.hpp"

namespace autograd {

namespace {

constexpr Scalar kInvSqrt2 = 0.70710678118654752440;
constexpr Scalar kInvSqrt2Pi = 0.39894228040143267794;

inline Scalar sigmoid_scalar(Scalar x) noexcept {
    if (x >= 0.0) {
        Scalar z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    Scalar z = std::exp(x);
    return z / (1.0 + z);
}

template <typename Fn>
Tensor apply_elem(const Tensor& x, Fn&& fn) {
    Tensor out = detail::make_contiguous_tensor(x.shape(), false);
    std::size_t n = out.numel();
    if (n == 0) {
        return out;
    }
    Scalar* dst = out.data();
    if (x.is_contiguous()) {
        const Scalar* src = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = fn(src[i]);
        }
    } else {
        const Scalar* base = x.storage()->data();
        const auto& sh = x.shape();
        const auto& st = x.strides();
        std::size_t off = x.offset();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = fn(base[detail::flat_to_offset(i, sh, st, off)]);
        }
    }
    return out;
}

template <typename Fn>
Tensor apply_elem2(const Tensor& a, const Tensor& b, Fn&& fn) {
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    Tensor out = detail::make_contiguous_tensor(a.shape(), false);
    std::size_t n = out.numel();
    const Scalar* pa = ac.data();
    const Scalar* pb = bc.data();
    Scalar* dst = out.data();
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = fn(pa[i], pb[i]);
    }
    return out;
}

void attach_act_node(Tensor& out, const std::shared_ptr<Node>& node, bool req) {
    if (GradMode::is_enabled() && req) {
        out.impl()->requires_grad_ = true;
        out.impl()->grad_fn_ = node;
    }
}

class ReluNode : public Node {
public:
    explicit ReluNode(const Tensor& x) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        return {apply_elem2(grad_output, x, [](Scalar g, Scalar v) {
            return v > 0.0 ? g : 0.0;
        })};
    }
    std::string name() const override { return "ReluBackward"; }
};

class LeakyReluNode : public Node {
public:
    LeakyReluNode(const Tensor& x, Scalar slope) : slope_(slope) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        Scalar s = slope_;
        return {apply_elem2(grad_output, x, [s](Scalar g, Scalar v) {
            return v > 0.0 ? g : g * s;
        })};
    }
    std::string name() const override { return "LeakyReluBackward"; }

private:
    Scalar slope_;
};

class SigmoidNode : public Node {
public:
    SigmoidNode(const Tensor& x, const Tensor& out) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor y = saved_tensors_[0].unpack();
        return {apply_elem2(grad_output, y, [](Scalar g, Scalar yv) {
            return g * yv * (1.0 - yv);
        })};
    }
    std::string name() const override { return "SigmoidBackward"; }
};

class TanhNode : public Node {
public:
    TanhNode(const Tensor& x, const Tensor& out) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor y = saved_tensors_[0].unpack();
        return {apply_elem2(grad_output, y, [](Scalar g, Scalar yv) {
            return g * (1.0 - yv * yv);
        })};
    }
    std::string name() const override { return "TanhBackward"; }
};

}

Tensor relu(const Tensor& x) {
    Tensor out = apply_elem(x, [](Scalar v) { return v > 0.0 ? v : 0.0; });
    attach_act_node(out, std::make_shared<ReluNode>(x), x.requires_grad());
    return out;
}

Tensor leaky_relu(const Tensor& x, Scalar negative_slope) {
    Tensor out = apply_elem(x, [negative_slope](Scalar v) {
        return v > 0.0 ? v : v * negative_slope;
    });
    attach_act_node(out, std::make_shared<LeakyReluNode>(x, negative_slope), x.requires_grad());
    return out;
}

Tensor sigmoid(const Tensor& x) {
    Tensor out = apply_elem(x, sigmoid_scalar);
    attach_act_node(out, std::make_shared<SigmoidNode>(x, out), x.requires_grad());
    return out;
}

Tensor tanh(const Tensor& x) {
    Tensor out = apply_elem(x, [](Scalar v) { return std::tanh(v); });
    attach_act_node(out, std::make_shared<TanhNode>(x, out), x.requires_grad());
    return out;
}

}
