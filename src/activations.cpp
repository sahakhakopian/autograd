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

class GeluNode : public Node {
public:
    explicit GeluNode(const Tensor& x) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        return {apply_elem2(grad_output, x, [](Scalar g, Scalar xv) {
            Scalar cdf = 0.5 * (1.0 + std::erf(xv * kInvSqrt2));
            Scalar pdf = kInvSqrt2Pi * std::exp(-0.5 * xv * xv);
            return g * (cdf + xv * pdf);
        })};
    }
    std::string name() const override { return "GeluBackward"; }
};

class SiluNode : public Node {
public:
    explicit SiluNode(const Tensor& x) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        return {apply_elem2(grad_output, x, [](Scalar g, Scalar xv) {
            Scalar s = sigmoid_scalar(xv);
            return g * (s + xv * s * (1.0 - s));
        })};
    }
    std::string name() const override { return "SiluBackward"; }
};

class SoftplusNode : public Node {
public:
    SoftplusNode(const Tensor& x, Scalar beta, Scalar threshold)
        : beta_(beta), threshold_(threshold) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        Scalar b = beta_;
        Scalar th = threshold_;
        return {apply_elem2(grad_output, x, [b, th](Scalar g, Scalar xv) {
            Scalar bx = b * xv;
            if (bx > th) {
                return g;
            }
            return g * sigmoid_scalar(bx);
        })};
    }
    std::string name() const override { return "SoftplusBackward"; }

private:
    Scalar beta_;
    Scalar threshold_;
};

class SoftmaxNode : public Node {
public:
    SoftmaxNode(const Tensor& x, const Tensor& out, std::size_t dim)
        : dim_(dim) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor y = saved_tensors_[0].unpack();
        Tensor gy = mul(grad_output, y);
        Tensor s = sum(gy, static_cast<std::int64_t>(dim_), true);
        return {mul(y, sub(grad_output, s))};
    }
    std::string name() const override { return "SoftmaxBackward"; }

private:
    std::size_t dim_;
};

class LogSoftmaxNode : public Node {
public:
    LogSoftmaxNode(const Tensor& x, const Tensor& out, std::size_t dim)
        : dim_(dim) {
        inputs_.push_back(x.impl());
        save_for_backward(out);
    }
    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor y = saved_tensors_[0].unpack();
        Tensor s = sum(grad_output, static_cast<std::int64_t>(dim_), true);
        return {sub(grad_output, mul(exp(y), s))};
    }
    std::string name() const override { return "LogSoftmaxBackward"; }

private:
    std::size_t dim_;
};

Tensor softmax_impl(const Tensor& x, std::int64_t dim, bool is_log) {
    std::size_t d = normalize_dim(dim, x.ndim());
    const Shape& shape = x.shape();
    std::size_t dim_size = shape[d];
    if (dim_size == 0) {
        throw std::invalid_argument("softmax/log_softmax on zero-length dimension");
    }

    Tensor xc = x.contiguous();
    Tensor out = detail::make_contiguous_tensor(shape, false);
    const Scalar* src = xc.data();
    Scalar* dst = out.data();

    std::size_t outer = 1;
    for (std::size_t i = 0; i < d; ++i) {
        outer *= shape[i];
    }
    std::size_t inner = 1;
    for (std::size_t i = d + 1; i < shape.size(); ++i) {
        inner *= shape[i];
    }

    for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t in = 0; in < inner; ++in) {
            std::size_t base = o * dim_size * inner + in;

            Scalar max_val = src[base];
            for (std::size_t j = 1; j < dim_size; ++j) {
                Scalar v = src[base + j * inner];
                if (v > max_val) {
                    max_val = v;
                }
            }

            Scalar sum_exp = 0.0;
            for (std::size_t j = 0; j < dim_size; ++j) {
                Scalar e = std::exp(src[base + j * inner] - max_val);
                if (!is_log) {
                    dst[base + j * inner] = e;
                }
                sum_exp += e;
            }

            if (is_log) {
                Scalar log_sum = std::log(sum_exp);
                for (std::size_t j = 0; j < dim_size; ++j) {
                    dst[base + j * inner] = (src[base + j * inner] - max_val) - log_sum;
                }
            } else {
                Scalar inv_sum = 1.0 / sum_exp;
                for (std::size_t j = 0; j < dim_size; ++j) {
                    dst[base + j * inner] *= inv_sum;
                }
            }
        }
    }

    if (GradMode::is_enabled() && x.requires_grad()) {
        if (is_log) {
            attach_act_node(out, std::make_shared<LogSoftmaxNode>(x, out, d), true);
        } else {
            attach_act_node(out, std::make_shared<SoftmaxNode>(x, out, d), true);
        }
    }
    return out;
}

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

Tensor gelu(const Tensor& x) {
    Tensor out = apply_elem(x, [](Scalar v) {
        return 0.5 * v * (1.0 + std::erf(v * kInvSqrt2));
    });
    attach_act_node(out, std::make_shared<GeluNode>(x), x.requires_grad());
    return out;
}

Tensor silu(const Tensor& x) {
    Tensor out = apply_elem(x, [](Scalar v) {
        return v * sigmoid_scalar(v);
    });
    attach_act_node(out, std::make_shared<SiluNode>(x), x.requires_grad());
    return out;
}

Tensor softplus(const Tensor& x, Scalar beta, Scalar threshold) {
    Tensor out = apply_elem(x, [beta, threshold](Scalar v) {
        Scalar bx = beta * v;
        if (bx > threshold) {
            return v;
        }
        return std::log1p(std::exp(bx)) / beta;
    });
    attach_act_node(out, std::make_shared<SoftplusNode>(x, beta, threshold), x.requires_grad());
    return out;
}

Tensor softmax(const Tensor& x, std::int64_t dim) {
    return softmax_impl(x, dim, false);
}

Tensor log_softmax(const Tensor& x, std::int64_t dim) {
    return softmax_impl(x, dim, true);
}

}
