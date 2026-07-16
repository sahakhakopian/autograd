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

class SumAllNode : public Node {
public:
    explicit SumAllNode(const Tensor& x) : input_shape_(x.shape()) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {Tensor::full(input_shape_, grad_output.item(), false)};
    }
    std::string name() const override { return "SumAllBackward"; }

private:
    Shape input_shape_;
};

class SumDimNode : public Node {
public:
    SumDimNode(const Tensor& x, std::size_t dim, bool keepdim)
        : input_shape_(x.shape()), dim_(dim), keepdim_(keepdim) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor g = keepdim_ ? grad_output : unsqueeze(grad_output, static_cast<std::int64_t>(dim_));
        Tensor ones = Tensor::ones(input_shape_, false);
        return {mul(g, ones)};
    }
    std::string name() const override { return "SumDimBackward"; }

private:
    Shape input_shape_;
    std::size_t dim_;
    bool keepdim_;
};

class MeanAllNode : public Node {
public:
    explicit MeanAllNode(const Tensor& x)
        : input_shape_(x.shape()), scale_(1.0 / static_cast<Scalar>(x.numel())) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {Tensor::full(input_shape_, grad_output.item() * scale_, false)};
    }
    std::string name() const override { return "MeanAllBackward"; }

private:
    Shape input_shape_;
    Scalar scale_;
};

class MeanDimNode : public Node {
public:
    MeanDimNode(const Tensor& x, std::size_t dim, bool keepdim)
        : input_shape_(x.shape()),
          dim_(dim),
          keepdim_(keepdim),
          scale_(1.0 / static_cast<Scalar>(x.shape()[dim])) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor g = keepdim_ ? grad_output : unsqueeze(grad_output, static_cast<std::int64_t>(dim_));
        Tensor scaled = mul(g, scale_);
        return {mul(scaled, Tensor::ones(input_shape_, false))};
    }
    std::string name() const override { return "MeanDimBackward"; }

private:
    Shape input_shape_;
    std::size_t dim_;
    bool keepdim_;
    Scalar scale_;
};

class MaxDimNode : public Node {
public:
    MaxDimNode(const Tensor& x,
               std::size_t dim,
               bool keepdim,
               std::vector<std::size_t> argmax_indices)
        : input_shape_(x.shape()),
          dim_(dim),
          keepdim_(keepdim),
          argmax_indices_(std::move(argmax_indices)) {
        inputs_.push_back(x.impl());
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor g = keepdim_ ? grad_output : unsqueeze(grad_output, static_cast<std::int64_t>(dim_));
        Tensor grad_in = Tensor::zeros(input_shape_, false);
        Scalar* dst = grad_in.data();
        const Strides in_strides = compute_contiguous_strides(input_shape_);

        const Shape& g_shape = g.shape();
        std::size_t num_slices = g.numel();
        const Scalar* g_base = g.storage()->data();
        const Strides& g_strides = g.strides();
        std::size_t g_off = g.offset();

        for (std::size_t s = 0; s < num_slices; ++s) {
            std::size_t rem = s;
            std::ptrdiff_t in_off = 0;
            std::ptrdiff_t gout_off = static_cast<std::ptrdiff_t>(g_off);
            for (std::size_t d = g_shape.size(); d > 0; --d) {
                std::size_t ax = d - 1;
                std::size_t coord = rem % g_shape[ax];
                rem /= g_shape[ax];
                gout_off += static_cast<std::ptrdiff_t>(coord) * g_strides[ax];
                std::size_t in_coord = (ax == dim_) ? argmax_indices_[s] : coord;
                in_off += static_cast<std::ptrdiff_t>(in_coord) * in_strides[ax];
            }
            dst[in_off] += g_base[gout_off];
        }
        return {grad_in};
    }

    void release_saved_variables() override {
        argmax_indices_.clear();
        argmax_indices_.shrink_to_fit();
        Node::release_saved_variables();
    }

    std::string name() const override { return "MaxDimBackward"; }

private:
    Shape input_shape_;
    std::size_t dim_;
    bool keepdim_;
    std::vector<std::size_t> argmax_indices_;
};

class ReshapeNode : public Node {
public:
    ReshapeNode(const Tensor& x) : input_shape_(x.shape()) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {reshape(grad_output, shape_to_i64(input_shape_))};
    }
    std::string name() const override { return "ReshapeBackward"; }

private:
    Shape input_shape_;
};

class TransposeNode : public Node {
public:
    TransposeNode(const Tensor& x, std::size_t d0, std::size_t d1)
        : d0_(d0), d1_(d1) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {transpose(grad_output,
                          static_cast<std::int64_t>(d0_),
                          static_cast<std::int64_t>(d1_))};
    }
    std::string name() const override { return "TransposeBackward"; }

private:
    std::size_t d0_;
    std::size_t d1_;
};

class PermuteNode : public Node {
public:
    PermuteNode(const Tensor& x, const std::vector<std::size_t>& dims)
        : inv_dims_(dims.size()) {
        inputs_.push_back(x.impl());
        for (std::size_t i = 0; i < dims.size(); ++i) {
            inv_dims_[dims[i]] = static_cast<std::int64_t>(i);
        }
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {permute(grad_output, inv_dims_)};
    }
    std::string name() const override { return "PermuteBackward"; }

private:
    std::vector<std::int64_t> inv_dims_;
};

class SqueezeNode : public Node {
public:
    SqueezeNode(const Tensor& x, std::size_t dim) : dim_(dim) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {unsqueeze(grad_output, static_cast<std::int64_t>(dim_))};
    }
    std::string name() const override { return "SqueezeBackward"; }

private:
    std::size_t dim_;
};

class UnsqueezeNode : public Node {
public:
    UnsqueezeNode(const Tensor& x, std::size_t dim) : dim_(dim) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {squeeze(grad_output, static_cast<std::int64_t>(dim_))};
    }
    std::string name() const override { return "UnsqueezeBackward"; }

private:
    std::size_t dim_;
};

class SliceNode : public Node {
public:
    SliceNode(const Tensor& x, std::size_t dim, std::size_t start)
        : input_shape_(x.shape()), dim_(dim), start_(start) {
        inputs_.push_back(x.impl());
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor grad_in = Tensor::zeros(input_shape_, false);
        Scalar* dst = grad_in.data();
        const Strides dst_strides = compute_contiguous_strides(input_shape_);
        const Shape& g_shape = grad_output.shape();
        const Strides& g_strides = grad_output.strides();
        const Scalar* g_base = grad_output.storage()->data();
        std::size_t g_off = grad_output.offset();
        std::size_t n = grad_output.numel();
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t rem = i;
            std::ptrdiff_t in_off = 0;
            std::ptrdiff_t gout_off = static_cast<std::ptrdiff_t>(g_off);
            for (std::size_t d = g_shape.size(); d > 0; --d) {
                std::size_t ax = d - 1;
                std::size_t coord = rem % g_shape[ax];
                rem /= g_shape[ax];
                gout_off += static_cast<std::ptrdiff_t>(coord) * g_strides[ax];
                std::size_t in_coord = (ax == dim_) ? (coord + start_) : coord;
                in_off += static_cast<std::ptrdiff_t>(in_coord) * dst_strides[ax];
            }
            dst[in_off] = g_base[gout_off];
        }
        return {grad_in};
    }
    std::string name() const override { return "SliceBackward"; }

private:
    Shape input_shape_;
    std::size_t dim_;
    std::size_t start_;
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

Tensor sum(const Tensor& x) {
    Scalar total = 0.0;
    std::size_t n = x.numel();
    if (x.is_contiguous()) {
        const Scalar* ptr = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            total += ptr[i];
        }
    } else {
        const Scalar* base = x.storage()->data();
        const auto& sh = x.shape();
        const auto& st = x.strides();
        std::size_t off = x.offset();
        for (std::size_t i = 0; i < n; ++i) {
            total += base[detail::flat_to_offset(i, sh, st, off)];
        }
    }
    Tensor out = Tensor::scalar(total, false);
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<SumAllNode>(x), true);
    }
    return out;
}

Tensor sum(const Tensor& x, std::int64_t dim, bool keepdim) {
    std::size_t d = normalize_dim(dim, x.ndim());
    const Shape& in_shape = x.shape();
    Shape out_shape;
    for (std::size_t i = 0; i < in_shape.size(); ++i) {
        if (i == d) {
            if (keepdim) {
                out_shape.push_back(1);
            }
        } else {
            out_shape.push_back(in_shape[i]);
        }
    }
    Tensor out = Tensor::zeros(out_shape, false);
    Scalar* dst = out.data();
    const Strides out_strides_full = [&]() {
        Shape keepdim_shape = in_shape;
        keepdim_shape[d] = 1;
        return compute_contiguous_strides(keepdim_shape);
    }();

    const Scalar* src_base = x.storage()->data();
    const Strides& src_strides = x.strides();
    std::size_t src_off = x.offset();
    std::size_t n = x.numel();
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t rem = i;
        std::ptrdiff_t s_off = static_cast<std::ptrdiff_t>(src_off);
        std::ptrdiff_t d_off = 0;
        for (std::size_t ax = in_shape.size(); ax > 0; --ax) {
            std::size_t k = ax - 1;
            std::size_t coord = rem % in_shape[k];
            rem /= in_shape[k];
            s_off += static_cast<std::ptrdiff_t>(coord) * src_strides[k];
            if (k != d) {
                d_off += static_cast<std::ptrdiff_t>(coord) * out_strides_full[k];
            }
        }
        dst[d_off] += src_base[s_off];
    }

    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<SumDimNode>(x, d, keepdim), true);
    }
    return out;
}

Tensor mean(const Tensor& x) {
    if (x.numel() == 0) {
        throw std::invalid_argument("mean() on empty tensor");
    }
    Tensor s = sum(x);
    Tensor out = Tensor::scalar(s.item() / static_cast<Scalar>(x.numel()), false);
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<MeanAllNode>(x), true);
    }
    return out;
}

Tensor mean(const Tensor& x, std::int64_t dim, bool keepdim) {
    std::size_t d = normalize_dim(dim, x.ndim());
    if (x.size(static_cast<std::int64_t>(d)) == 0) {
        throw std::invalid_argument("mean() on zero-length dimension");
    }
    Tensor s;
    {
        NoGradGuard ng;
        s = sum(x, dim, keepdim);
    }
    Scalar inv_count = 1.0 / static_cast<Scalar>(x.shape()[d]);
    Tensor out = unary_apply(s, [inv_count](Scalar v) { return v * inv_count; });
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out, std::make_shared<MeanDimNode>(x, d, keepdim), true);
    }
    return out;
}

Tensor max(const Tensor& x, std::int64_t dim, bool keepdim) {
    std::size_t d = normalize_dim(dim, x.ndim());
    const Shape& in_shape = x.shape();
    if (in_shape[d] == 0) {
        throw std::invalid_argument("max() on zero-length dimension");
    }
    Shape keepdim_shape = in_shape;
    keepdim_shape[d] = 1;
    Shape out_shape;
    for (std::size_t i = 0; i < in_shape.size(); ++i) {
        if (i == d) {
            if (keepdim) {
                out_shape.push_back(1);
            }
        } else {
            out_shape.push_back(in_shape[i]);
        }
    }

    Tensor out = Tensor::full(out_shape, -std::numeric_limits<Scalar>::infinity(), false);
    std::size_t num_slices = out.numel();
    std::vector<std::size_t> argmax_indices(num_slices, 0);
    Scalar* dst = out.data();

    const Strides out_strides_full = compute_contiguous_strides(keepdim_shape);
    const Scalar* src_base = x.storage()->data();
    const Strides& src_strides = x.strides();
    std::size_t src_off = x.offset();

    for (std::size_t s = 0; s < num_slices; ++s) {
        std::size_t rem = s;
        std::ptrdiff_t base_s_off = static_cast<std::ptrdiff_t>(src_off);
        std::ptrdiff_t d_off = 0;
        for (std::size_t ax = in_shape.size(); ax > 0; --ax) {
            std::size_t k = ax - 1;
            std::size_t coord = rem % keepdim_shape[k];
            rem /= keepdim_shape[k];
            if (k != d) {
                base_s_off += static_cast<std::ptrdiff_t>(coord) * src_strides[k];
                d_off += static_cast<std::ptrdiff_t>(coord) * out_strides_full[k];
            }
        }
        Scalar best_val = src_base[base_s_off];
        std::size_t best_idx = 0;
        for (std::size_t j = 1; j < in_shape[d]; ++j) {
            Scalar v = src_base[base_s_off + static_cast<std::ptrdiff_t>(j) * src_strides[d]];
            if (v > best_val) {
                best_val = v;
                best_idx = j;
            }
        }
        dst[d_off] = best_val;
        argmax_indices[d_off] = best_idx;
    }

    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_node(out,
                    std::make_shared<MaxDimNode>(x, d, keepdim, std::move(argmax_indices)),
                    true);
    }
    return out;
}

Tensor reshape(const Tensor& x, const std::vector<std::int64_t>& new_shape) {
    std::size_t total = x.numel();
    Shape target(new_shape.size(), 0);
    int infer_idx = -1;
    std::size_t known_prod = 1;

    for (std::size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            if (infer_idx != -1) {
                throw std::invalid_argument("reshape: can only specify one unknown dimension (-1)");
            }
            infer_idx = static_cast<int>(i);
        } else if (new_shape[i] < 0) {
            throw std::invalid_argument("reshape: invalid negative dimension");
        } else {
            target[i] = static_cast<std::size_t>(new_shape[i]);
            known_prod *= target[i];
        }
    }

    if (infer_idx != -1) {
        if (known_prod == 0 || total % known_prod != 0) {
            throw std::invalid_argument("reshape: cannot infer dimension for numel=" +
                                        std::to_string(total));
        }
        target[static_cast<std::size_t>(infer_idx)] = total / known_prod;
    } else if (known_prod != total) {
        throw std::invalid_argument("reshape: cannot reshape tensor of numel=" +
                                    std::to_string(total) + " into " + format_shape(target));
    }

    Tensor base = x;
    if (!x.is_contiguous()) {
        NoGradGuard ng;
        base = x.clone();
    }

    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        base.storage(),
        target,
        compute_contiguous_strides(target),
        base.offset(),
        req_grad,
        req_grad ? std::make_shared<ReshapeNode>(x) : nullptr);
    return Tensor(std::move(impl));
}

Tensor transpose(const Tensor& x, std::int64_t dim0, std::int64_t dim1) {
    std::size_t d0 = normalize_dim(dim0, x.ndim());
    std::size_t d1 = normalize_dim(dim1, x.ndim());
    Shape new_shape = x.shape();
    Strides new_strides = x.strides();
    std::swap(new_shape[d0], new_shape[d1]);
    std::swap(new_strides[d0], new_strides[d1]);

    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        x.storage(),
        std::move(new_shape),
        std::move(new_strides),
        x.offset(),
        req_grad,
        req_grad ? std::make_shared<TransposeNode>(x, d0, d1) : nullptr);
    return Tensor(std::move(impl));
}

Tensor t(const Tensor& x) {
    if (x.ndim() != 2) {
        throw std::invalid_argument("t() expects a 2-D tensor, got " + format_shape(x.shape()));
    }
    return transpose(x, 0, 1);
}

Tensor permute(const Tensor& x, const std::vector<std::int64_t>& dims) {
    if (dims.size() != x.ndim()) {
        throw std::invalid_argument("permute: dims length must match tensor ndim");
    }
    std::vector<std::size_t> norm_dims(dims.size());
    std::vector<bool> seen(dims.size(), false);
    for (std::size_t i = 0; i < dims.size(); ++i) {
        std::size_t d = normalize_dim(dims[i], x.ndim());
        if (seen[d]) {
            throw std::invalid_argument("permute: duplicate dimension in dims");
        }
        seen[d] = true;
        norm_dims[i] = d;
    }

    Shape new_shape(dims.size());
    Strides new_strides(dims.size());
    for (std::size_t i = 0; i < dims.size(); ++i) {
        new_shape[i] = x.shape()[norm_dims[i]];
        new_strides[i] = x.strides()[norm_dims[i]];
    }

    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        x.storage(),
        std::move(new_shape),
        std::move(new_strides),
        x.offset(),
        req_grad,
        req_grad ? std::make_shared<PermuteNode>(x, norm_dims) : nullptr);
    return Tensor(std::move(impl));
}

Tensor squeeze(const Tensor& x, std::int64_t dim) {
    std::size_t d = normalize_dim(dim, x.ndim());
    if (x.shape()[d] != 1) {
        throw std::invalid_argument("squeeze: dimension " + std::to_string(d) +
                                    " has size " + std::to_string(x.shape()[d]) + " != 1");
    }
    Shape new_shape;
    Strides new_strides;
    for (std::size_t i = 0; i < x.ndim(); ++i) {
        if (i != d) {
            new_shape.push_back(x.shape()[i]);
            new_strides.push_back(x.strides()[i]);
        }
    }
    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        x.storage(),
        std::move(new_shape),
        std::move(new_strides),
        x.offset(),
        req_grad,
        req_grad ? std::make_shared<SqueezeNode>(x, d) : nullptr);
    return Tensor(std::move(impl));
}

Tensor unsqueeze(const Tensor& x, std::int64_t dim) {
    std::size_t new_ndim = x.ndim() + 1;
    std::size_t d = normalize_dim(dim, new_ndim);
    Shape new_shape;
    Strides new_strides;
    new_shape.reserve(new_ndim);
    new_strides.reserve(new_ndim);

    for (std::size_t i = 0; i < d; ++i) {
        new_shape.push_back(x.shape()[i]);
        new_strides.push_back(x.strides()[i]);
    }
    new_shape.push_back(1);
    std::ptrdiff_t inserted_stride =
        (d < x.ndim()) ? (static_cast<std::ptrdiff_t>(x.shape()[d]) * x.strides()[d]) : 1;
    new_strides.push_back(inserted_stride);
    for (std::size_t i = d; i < x.ndim(); ++i) {
        new_shape.push_back(x.shape()[i]);
        new_strides.push_back(x.strides()[i]);
    }

    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        x.storage(),
        std::move(new_shape),
        std::move(new_strides),
        x.offset(),
        req_grad,
        req_grad ? std::make_shared<UnsqueezeNode>(x, d) : nullptr);
    return Tensor(std::move(impl));
}

Tensor slice(const Tensor& x, std::int64_t dim, std::size_t start, std::size_t end) {
    std::size_t d = normalize_dim(dim, x.ndim());
    if (start > end || end > x.shape()[d]) {
        throw std::out_of_range("slice: invalid range [" + std::to_string(start) + ", " +
                                std::to_string(end) + ") for dim size " +
                                std::to_string(x.shape()[d]));
    }
    Shape new_shape = x.shape();
    new_shape[d] = end - start;
    std::size_t new_offset = static_cast<std::size_t>(
        static_cast<std::ptrdiff_t>(x.offset()) +
        static_cast<std::ptrdiff_t>(start) * x.strides()[d]);

    bool req_grad = GradMode::is_enabled() && x.requires_grad();
    auto impl = make_intrusive<TensorImpl>(
        x.storage(),
        std::move(new_shape),
        x.strides(),
        new_offset,
        req_grad,
        req_grad ? std::make_shared<SliceNode>(x, d, start) : nullptr);
    return Tensor(std::move(impl));
}

Tensor Tensor::reshape(const std::vector<std::int64_t>& new_shape) const {
    return ::autograd::reshape(*this, new_shape);
}

Tensor Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
    return ::autograd::transpose(*this, dim0, dim1);
}

Tensor Tensor::t() const {
    return ::autograd::t(*this);
}

Tensor Tensor::permute(const std::vector<std::int64_t>& dims) const {
    return ::autograd::permute(*this, dims);
}

Tensor Tensor::squeeze(std::int64_t dim) const {
    return ::autograd::squeeze(*this, dim);
}

Tensor Tensor::unsqueeze(std::int64_t dim) const {
    return ::autograd::unsqueeze(*this, dim);
}

Tensor Tensor::slice(std::int64_t dim, std::size_t start, std::size_t end) const {
    return ::autograd::slice(*this, dim, start, end);
}

Tensor Tensor::sum() const {
    return ::autograd::sum(*this);
}

Tensor Tensor::sum(std::int64_t dim, bool keepdim) const {
    return ::autograd::sum(*this, dim, keepdim);
}

Tensor Tensor::mean() const {
    return ::autograd::mean(*this);
}

Tensor Tensor::mean(std::int64_t dim, bool keepdim) const {
    return ::autograd::mean(*this, dim, keepdim);
}

}
