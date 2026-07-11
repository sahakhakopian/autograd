#include "autograd/tensor.hpp"

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace autograd {

namespace {

class CopyIdentityNode : public Node {
public:
    explicit CopyIdentityNode(const IntrusivePtr<TensorImpl>& x) {
        inputs_.push_back(x);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {grad_output};
    }

    std::string name() const override { return "CopyIdentityBackward"; }
};

void ensure_defined(const IntrusivePtr<TensorImpl>& impl, const char* op) {
    if (!impl) {
        throw std::runtime_error(std::string("Undefined tensor in ") + op);
    }
}

}

TensorImpl::TensorImpl(IntrusivePtr<Storage> storage,
                       Shape shape,
                       Strides strides,
                       std::size_t offset,
                       bool requires_grad,
                       std::shared_ptr<Node> grad_fn)
    : storage_(std::move(storage)),
      shape_(std::move(shape)),
      strides_(std::move(strides)),
      offset_(offset),
      numel_(compute_numel(shape_)),
      requires_grad_(requires_grad),
      grad_fn_(std::move(grad_fn)) {}

bool TensorImpl::is_contiguous() const noexcept {
    if (shape_.empty()) {
        return true;
    }
    std::ptrdiff_t expected = 1;
    for (std::size_t i = shape_.size(); i > 0; --i) {
        std::size_t d = i - 1;
        if (shape_[d] == 0) {
            return true;
        }
        if (shape_[d] != 1 && strides_[d] != expected) {
            return false;
        }
        expected *= static_cast<std::ptrdiff_t>(shape_[d]);
    }
    return true;
}

void TensorImpl::set_requires_grad(bool req) {
    if (grad_fn_ && !req) {
        throw std::runtime_error(
            "You cannot disable requires_grad on a non-leaf tensor; call detach() instead");
    }
    requires_grad_ = req;
}

const IntrusivePtr<Storage>& Tensor::storage() const {
    ensure_defined(impl_, "storage");
    return impl_->storage();
}

const Shape& Tensor::shape() const {
    ensure_defined(impl_, "shape");
    return impl_->shape();
}

const Strides& Tensor::strides() const {
    ensure_defined(impl_, "strides");
    return impl_->strides();
}

std::size_t Tensor::ndim() const {
    ensure_defined(impl_, "ndim");
    return impl_->shape().size();
}

std::size_t Tensor::size(std::int64_t dim) const {
    ensure_defined(impl_, "size");
    return impl_->shape()[normalize_dim(dim, impl_->shape().size())];
}

std::size_t Tensor::numel() const {
    ensure_defined(impl_, "numel");
    return impl_->numel();
}

std::size_t Tensor::offset() const {
    ensure_defined(impl_, "offset");
    return impl_->offset();
}

bool Tensor::is_contiguous() const {
    ensure_defined(impl_, "is_contiguous");
    return impl_->is_contiguous();
}

bool Tensor::requires_grad() const {
    return impl_ ? impl_->requires_grad() : false;
}

bool Tensor::is_leaf() const {
    ensure_defined(impl_, "is_leaf");
    return impl_->is_leaf();
}

const std::shared_ptr<Node>& Tensor::grad_fn() const {
    ensure_defined(impl_, "grad_fn");
    return impl_->grad_fn();
}

std::uint64_t Tensor::version() const {
    ensure_defined(impl_, "version");
    return impl_->version();
}

Tensor Tensor::grad() const {
    ensure_defined(impl_, "grad");
    return Tensor(impl_->grad());
}

bool Tensor::has_grad() const {
    return impl_ && static_cast<bool>(impl_->grad());
}

void Tensor::zero_grad() {
    ensure_defined(impl_, "zero_grad");
    impl_->set_grad(nullptr);
}

Tensor& Tensor::set_requires_grad(bool req) {
    ensure_defined(impl_, "set_requires_grad");
    impl_->set_requires_grad(req);
    return *this;
}

Tensor& Tensor::retain_grad() {
    ensure_defined(impl_, "retain_grad");
    if (!impl_->requires_grad()) {
        throw std::runtime_error("Cannot call retain_grad() on a tensor that does not require grad");
    }
    impl_->set_retain_grad(true);
    return *this;
}

Scalar* Tensor::data() {
    ensure_defined(impl_, "data");
    if (!impl_->is_contiguous()) {
        throw std::runtime_error("data() requires a contiguous tensor; call contiguous() first");
    }
    return impl_->data_ptr();
}

const Scalar* Tensor::data() const {
    ensure_defined(impl_, "data");
    if (!impl_->is_contiguous()) {
        throw std::runtime_error("data() requires a contiguous tensor; call contiguous() first");
    }
    return impl_->data_ptr();
}

Scalar Tensor::item() const {
    ensure_defined(impl_, "item");
    if (impl_->numel() != 1) {
        throw std::runtime_error("item() requires a 1-element tensor, got numel=" +
                                 std::to_string(impl_->numel()));
    }
    return impl_->storage()->data()[impl_->offset()];
}

Scalar Tensor::at(const std::vector<std::size_t>& indices) const {
    ensure_defined(impl_, "at");
    const auto& sh = impl_->shape();
    if (indices.size() != sh.size()) {
        throw std::invalid_argument("Index rank " + std::to_string(indices.size()) +
                                    " does not match tensor ndim " + std::to_string(sh.size()));
    }
    std::ptrdiff_t off = static_cast<std::ptrdiff_t>(impl_->offset());
    const auto& st = impl_->strides();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= sh[i]) {
            throw std::out_of_range("Index out of range at dim " + std::to_string(i));
        }
        off += static_cast<std::ptrdiff_t>(indices[i]) * st[i];
    }
    return impl_->storage()->data()[off];
}

void Tensor::set_at(const std::vector<std::size_t>& indices, Scalar value) {
    ensure_defined(impl_, "set_at");
    const auto& sh = impl_->shape();
    if (indices.size() != sh.size()) {
        throw std::invalid_argument("Index rank " + std::to_string(indices.size()) +
                                    " does not match tensor ndim " + std::to_string(sh.size()));
    }
    std::ptrdiff_t off = static_cast<std::ptrdiff_t>(impl_->offset());
    const auto& st = impl_->strides();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= sh[i]) {
            throw std::out_of_range("Index out of range at dim " + std::to_string(i));
        }
        off += static_cast<std::ptrdiff_t>(indices[i]) * st[i];
    }
    impl_->storage()->data()[off] = value;
    impl_->bump_version();
}

void Tensor::bump_version() {
    ensure_defined(impl_, "bump_version");
    impl_->bump_version();
}

Tensor Tensor::zeros(const Shape& shape, bool requires_grad) {
    return Tensor::full(shape, 0.0, requires_grad);
}

Tensor Tensor::ones(const Shape& shape, bool requires_grad) {
    return Tensor::full(shape, 1.0, requires_grad);
}

Tensor Tensor::full(const Shape& shape, Scalar value, bool requires_grad) {
    Tensor out = detail::make_contiguous_tensor(shape, requires_grad);
    std::fill_n(out.data(), out.numel(), value);
    return out;
}

Tensor Tensor::scalar(Scalar value, bool requires_grad) {
    Tensor out = detail::make_contiguous_tensor(Shape{}, requires_grad);
    out.data()[0] = value;
    return out;
}

Tensor Tensor::from_data(const std::vector<Scalar>& data,
                         const Shape& shape,
                         bool requires_grad) {
    std::size_t n = compute_numel(shape);
    if (data.size() != n) {
        throw std::invalid_argument("from_data: data size " + std::to_string(data.size()) +
                                    " does not match shape " + format_shape(shape) +
                                    " (expected " + std::to_string(n) + ")");
    }
    Tensor out = detail::make_contiguous_tensor(shape, requires_grad);
    std::copy(data.begin(), data.end(), out.data());
    return out;
}

Tensor Tensor::eye(std::size_t n, bool requires_grad) {
    Tensor out = Tensor::zeros({n, n}, requires_grad);
    Scalar* ptr = out.data();
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i * n + i] = 1.0;
    }
    return out;
}

Tensor Tensor::arange(Scalar start, Scalar end, Scalar step, bool requires_grad) {
    if (step == 0.0) {
        throw std::invalid_argument("arange: step cannot be zero");
    }
    std::vector<Scalar> vals;
    if (step > 0.0) {
        for (Scalar v = start; v < end; v += step) {
            vals.push_back(v);
        }
    } else {
        for (Scalar v = start; v > end; v += step) {
            vals.push_back(v);
        }
    }
    std::size_t n = vals.size();
    return Tensor::from_data(vals, Shape{n}, requires_grad);
}

Tensor Tensor::randn(const Shape& shape,
                     Scalar mean,
                     Scalar stddev,
                     bool requires_grad) {
    Tensor out = detail::make_contiguous_tensor(shape, requires_grad);
    std::normal_distribution<Scalar> dist(mean, stddev);
    auto& rng = default_rng();
    Scalar* ptr = out.data();
    std::size_t n = out.numel();
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = dist(rng);
    }
    return out;
}

Tensor Tensor::rand(const Shape& shape,
                    Scalar low,
                    Scalar high,
                    bool requires_grad) {
    Tensor out = detail::make_contiguous_tensor(shape, requires_grad);
    std::uniform_real_distribution<Scalar> dist(low, high);
    auto& rng = default_rng();
    Scalar* ptr = out.data();
    std::size_t n = out.numel();
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = dist(rng);
    }
    return out;
}

}
