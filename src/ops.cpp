#include "autograd/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace autograd {

namespace {

struct BroadcastCursor {
    const Scalar* base = nullptr;
    Strides padded_strides;
    std::size_t offset = 0;

    static BroadcastCursor create(const Tensor& t, const Shape& out_shape) {
        BroadcastCursor c;
        c.base = t.storage()->data();
        c.offset = t.offset();
        std::size_t out_ndim = out_shape.size();
        std::size_t in_ndim = t.ndim();
        c.padded_strides.assign(out_ndim, 0);
        std::size_t pad = out_ndim - in_ndim;
        for (std::size_t i = 0; i < in_ndim; ++i) {
            if (t.shape()[i] == 1 && out_shape[pad + i] > 1) {
                c.padded_strides[pad + i] = 0;
            } else {
                c.padded_strides[pad + i] = t.strides()[i];
            }
        }
        return c;
    }
};

template <typename Fn>
Tensor binary_broadcast_apply(const Tensor& a, const Tensor& b, Fn&& fn) {
    Shape out_shape = broadcast_shapes(a.shape(), b.shape());
    Tensor out = detail::make_contiguous_tensor(out_shape, false);
    std::size_t n = out.numel();
    if (n == 0) {
        return out;
    }
    Scalar* dst = out.data();

    if (a.shape() == out_shape && b.shape() == out_shape &&
        a.is_contiguous() && b.is_contiguous()) {
        const Scalar* pa = a.data();
        const Scalar* pb = b.data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = fn(pa[i], pb[i]);
        }
        return out;
    }

    auto ca = BroadcastCursor::create(a, out_shape);
    auto cb = BroadcastCursor::create(b, out_shape);
    std::size_t ndim = out_shape.size();
    std::vector<std::size_t> coords(ndim, 0);
    std::ptrdiff_t off_a = static_cast<std::ptrdiff_t>(ca.offset);
    std::ptrdiff_t off_b = static_cast<std::ptrdiff_t>(cb.offset);

    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = fn(ca.base[off_a], cb.base[off_b]);
        for (std::size_t d = ndim; d > 0; --d) {
            std::size_t dim = d - 1;
            coords[dim] += 1;
            off_a += ca.padded_strides[dim];
            off_b += cb.padded_strides[dim];
            if (coords[dim] < out_shape[dim]) {
                break;
            }
            off_a -= static_cast<std::ptrdiff_t>(out_shape[dim]) * ca.padded_strides[dim];
            off_b -= static_cast<std::ptrdiff_t>(out_shape[dim]) * cb.padded_strides[dim];
            coords[dim] = 0;
        }
    }
    return out;
}

template <typename Fn>
Tensor unary_apply(const Tensor& x, Fn&& fn) {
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

void attach_node(Tensor& out,
                 const std::shared_ptr<Node>& node,
                 bool any_requires_grad) {
    if (GradMode::is_enabled() && any_requires_grad) {
        out.impl()->requires_grad_ = true;
        out.impl()->grad_fn_ = node;
    }
}

std::vector<std::int64_t> shape_to_i64(const Shape& s) {
    std::vector<std::int64_t> res(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        res[i] = static_cast<std::int64_t>(s[i]);
    }
    return res;
}

class AddNode : public Node {
public:
    AddNode(const Tensor& a, const Tensor& b)
        : a_shape_(a.shape()), b_shape_(b.shape()) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor ga = inputs_[0]->requires_grad() ? unbroadcast(grad_output, a_shape_) : Tensor();
        Tensor gb = inputs_[1]->requires_grad() ? unbroadcast(grad_output, b_shape_) : Tensor();
        return {ga, gb};
    }
    std::string name() const override { return "AddBackward"; }

private:
    Shape a_shape_;
    Shape b_shape_;
};

class SubNode : public Node {
public:
    SubNode(const Tensor& a, const Tensor& b)
        : a_shape_(a.shape()), b_shape_(b.shape()) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor ga = inputs_[0]->requires_grad() ? unbroadcast(grad_output, a_shape_) : Tensor();
        Tensor gb = inputs_[1]->requires_grad() ? unbroadcast(neg(grad_output), b_shape_) : Tensor();
        return {ga, gb};
    }
    std::string name() const override { return "SubBackward"; }

private:
    Shape a_shape_;
    Shape b_shape_;
};

class MulNode : public Node {
public:
    MulNode(const Tensor& a, const Tensor& b)
        : a_shape_(a.shape()), b_shape_(b.shape()) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();
        Tensor ga = inputs_[0]->requires_grad() ? unbroadcast(mul(grad_output, b), a_shape_) : Tensor();
        Tensor gb = inputs_[1]->requires_grad() ? unbroadcast(mul(grad_output, a), b_shape_) : Tensor();
        return {ga, gb};
    }
    std::string name() const override { return "MulBackward"; }

private:
    Shape a_shape_;
    Shape b_shape_;
};

class DivNode : public Node {
public:
    DivNode(const Tensor& a, const Tensor& b)
        : a_shape_(a.shape()), b_shape_(b.shape()) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();
        Tensor ga = inputs_[0]->requires_grad() ? unbroadcast(div(grad_output, b), a_shape_) : Tensor();
        Tensor gb;
        if (inputs_[1]->requires_grad()) {
            Tensor neg_grad_a = neg(mul(grad_output, a));
            gb = unbroadcast(div(neg_grad_a, mul(b, b)), b_shape_);
        }
        return {ga, gb};
    }
    std::string name() const override { return "DivBackward"; }

private:
    Shape a_shape_;
    Shape b_shape_;
};

class PowTensorNode : public Node {
public:
    PowTensorNode(const Tensor& a, const Tensor& b, const Tensor& out)
        : a_shape_(a.shape()), b_shape_(b.shape()) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();
        Tensor out = saved_tensors_[2].unpack();
        Tensor ga;
        if (inputs_[0]->requires_grad()) {
            Tensor deriv_a = binary_broadcast_apply(a, b, [](Scalar av, Scalar bv) {
                return (bv == 0.0) ? 0.0 : bv * std::pow(av, bv - 1.0);
            });
            ga = unbroadcast(mul(grad_output, deriv_a), a_shape_);
        }
        Tensor gb;
        if (inputs_[1]->requires_grad()) {
            Tensor log_a = log(a);
            gb = unbroadcast(mul(grad_output, mul(out, log_a)), b_shape_);
        }
        return {ga, gb};
    }
    std::string name() const override { return "PowBackward"; }

private:
    Shape a_shape_;
    Shape b_shape_;
};

class PowScalarExpNode : public Node {
public:
    PowScalarExpNode(const Tensor& a, Scalar exponent)
        : exponent_(exponent) {
        inputs_.push_back(a.impl());
        save_for_backward(a);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        if (exponent_ == 0.0) {
            return {Tensor::zeros(grad_output.shape(), false)};
        }
        Tensor a = saved_tensors_[0].unpack();
        Scalar exp_val = exponent_;
        Tensor deriv = unary_apply(a, [exp_val](Scalar v) {
            return exp_val * std::pow(v, exp_val - 1.0);
        });
        return {mul(grad_output, deriv)};
    }
    std::string name() const override { return "PowScalarExpBackward"; }

private:
    Scalar exponent_;
};

class PowScalarBaseNode : public Node {
public:
    PowScalarBaseNode(Scalar base, const Tensor& exponent, const Tensor& out)
        : base_(base) {
        inputs_.push_back(exponent.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor out = saved_tensors_[0].unpack();
        Scalar log_base = std::log(base_);
        return {mul(grad_output, mul(out, log_base))};
    }
    std::string name() const override { return "PowScalarBaseBackward"; }

private:
    Scalar base_;
};

class NegNode : public Node {
public:
    explicit NegNode(const Tensor& x) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {neg(grad_output)};
    }
    std::string name() const override { return "NegBackward"; }
};

class ExpNode : public Node {
public:
    ExpNode(const Tensor& x, const Tensor& out) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor out = saved_tensors_[0].unpack();
        return {mul(grad_output, out)};
    }
    std::string name() const override { return "ExpBackward"; }
};

class LogNode : public Node {
public:
    explicit LogNode(const Tensor& x) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        return {div(grad_output, x)};
    }
    std::string name() const override { return "LogBackward"; }
};

class SqrtNode : public Node {
public:
    SqrtNode(const Tensor& x, const Tensor& out) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor out = saved_tensors_[0].unpack();
        return {div(grad_output, mul(out, 2.0))};
    }
    std::string name() const override { return "SqrtBackward"; }
};

class AbsNode : public Node {
public:
    explicit AbsNode(const Tensor& x) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        Tensor sign_x = unary_apply(x, [](Scalar v) -> Scalar {
            if (v > 0.0) return 1.0;
            if (v < 0.0) return -1.0;
            return 0.0;
        });
        return {mul(grad_output, sign_x)};
    }
    std::string name() const override { return "AbsBackward"; }
};

}

Tensor unbroadcast(const Tensor& grad, const Shape& target_shape) {
    if (grad.shape() == target_shape) {
        return grad;
    }
    if (target_shape.size() > grad.ndim()) {
        throw std::invalid_argument("unbroadcast: target rank exceeds grad rank");
    }
    Tensor res = grad;
    while (res.ndim() > target_shape.size()) {
        res = sum(res, 0, false);
    }
    for (std::size_t d = 0; d < target_shape.size(); ++d) {
        if (target_shape[d] == 1 && res.shape()[d] > 1) {
            res = sum(res, static_cast<std::int64_t>(d), true);
        } else if (target_shape[d] != res.shape()[d]) {
            throw std::invalid_argument("unbroadcast: incompatible shape " +
                                        format_shape(grad.shape()) + " -> " +
                                        format_shape(target_shape));
        }
    }
    return res;
}

Tensor add(const Tensor& a, const Tensor& b) {
    Tensor out = binary_broadcast_apply(a, b, [](Scalar x, Scalar y) { return x + y; });
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_node(out, std::make_shared<AddNode>(a, b), true);
    }
    return out;
}

Tensor sub(const Tensor& a, const Tensor& b) {
    Tensor out = binary_broadcast_apply(a, b, [](Scalar x, Scalar y) { return x - y; });
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_node(out, std::make_shared<SubNode>(a, b), true);
    }
    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    Tensor out = binary_broadcast_apply(a, b, [](Scalar x, Scalar y) { return x * y; });
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_node(out, std::make_shared<MulNode>(a, b), true);
    }
    return out;
}

Tensor div(const Tensor& a, const Tensor& b) {
    Tensor out = binary_broadcast_apply(a, b, [](Scalar x, Scalar y) { return x / y; });
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_node(out, std::make_shared<DivNode>(a, b), true);
    }
    return out;
}

Tensor pow(const Tensor& a, const Tensor& b) {
    Tensor out = binary_broadcast_apply(a, b, [](Scalar x, Scalar y) { return std::pow(x, y); });
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_node(out, std::make_shared<PowTensorNode>(a, b, out), true);
    }
    return out;
}

Tensor add(const Tensor& a, Scalar b) {
    Tensor out = unary_apply(a, [b](Scalar x) { return x + b; });
    if (GradMode::is_enabled() && a.requires_grad()) {
        Tensor b_t = Tensor::scalar(b, false);
        attach_node(out, std::make_shared<AddNode>(a, b_t), true);
    }
    return out;
}

Tensor add(Scalar a, const Tensor& b) {
    return add(b, a);
}

Tensor sub(const Tensor& a, Scalar b) {
    return add(a, -b);
}

Tensor sub(Scalar a, const Tensor& b) {
    Tensor out = unary_apply(b, [a](Scalar y) { return a - y; });
    if (GradMode::is_enabled() && b.requires_grad()) {
        Tensor a_t = Tensor::scalar(a, false);
        attach_node(out, std::make_shared<SubNode>(a_t, b), true);
    }
    return out;
}

Tensor mul(const Tensor& a, Scalar b) {
    Tensor out = unary_apply(a, [b](Scalar x) { return x * b; });
    if (GradMode::is_enabled() && a.requires_grad()) {
        Tensor b_t = Tensor::scalar(b, false);
        attach_node(out, std::make_shared<MulNode>(a, b_t), true);
    }
    return out;
}

Tensor mul(Scalar a, const Tensor& b) {
    return mul(b, a);
}

Tensor div(const Tensor& a, Scalar b) {
    return mul(a, 1.0 / b);
}

Tensor div(Scalar a, const Tensor& b) {
    Tensor out = unary_apply(b, [a](Scalar y) { return a / y; });
    if (GradMode::is_enabled() && b.requires_grad()) {
        Tensor a_t = Tensor::scalar(a, false);
        attach_node(out, std::make_shared<DivNode>(a_t, b), true);
    }
    return out;
}

Tensor pow(const Tensor& a, Scalar exponent) {
    Tensor out = unary_apply(a, [exponent](Scalar x) { return std::pow(x, exponent); });
    if (GradMode::is_enabled() && a.requires_grad()) {
        attach_node(out, std::make_shared<PowScalarExpNode>(a, exponent), true);
    }
    return out;
}

Tensor pow(Scalar base, const Tensor& exponent) {
    Tensor out = unary_apply(exponent, [base](Scalar y) { return std::pow(base, y); });
    if (GradMode::is_enabled() && exponent.requires_grad()) {
        attach_node(out, std::make_shared<PowScalarBaseNode>(base, exponent, out), true);
    }
    return out;
}

Tensor neg(const Tensor& x) {
    Tensor out = unary_apply(x, [](Scalar v) { return -v; });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<NegNode>(x), true);
    }
    return out;
}

Tensor exp(const Tensor& x) {
    Tensor out = unary_apply(x, [](Scalar v) { return std::exp(v); });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<ExpNode>(x, out), true);
    }
    return out;
}

Tensor log(const Tensor& x) {
    Tensor out = unary_apply(x, [](Scalar v) { return std::log(v); });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<LogNode>(x), true);
    }
    return out;
}

Tensor sqrt(const Tensor& x) {
    Tensor out = unary_apply(x, [](Scalar v) { return std::sqrt(v); });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<SqrtNode>(x, out), true);
    }
    return out;
}

Tensor abs(const Tensor& x) {
    Tensor out = unary_apply(x, [](Scalar v) { return std::abs(v); });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<AbsNode>(x), true);
    }
    return out;
}

}
