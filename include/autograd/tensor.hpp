#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "autograd/autograd.hpp"
#include "autograd/memory.hpp"
#include "autograd/types.hpp"

namespace autograd {

class TensorImpl : public IntrusiveRefCounted {
public:
    TensorImpl(IntrusivePtr<Storage> storage,
               Shape shape,
               Strides strides,
               std::size_t offset,
               bool requires_grad = false,
               std::shared_ptr<Node> grad_fn = nullptr);

    const IntrusivePtr<Storage>& storage() const noexcept { return storage_; }
    const Shape& shape() const noexcept { return shape_; }
    const Strides& strides() const noexcept { return strides_; }
    std::size_t offset() const noexcept { return offset_; }
    std::size_t numel() const noexcept { return numel_; }
    bool is_contiguous() const noexcept;

    bool requires_grad() const noexcept { return requires_grad_; }
    void set_requires_grad(bool req);
    bool retain_grad() const noexcept { return retain_grad_; }
    void set_retain_grad(bool retain) noexcept { retain_grad_ = retain; }
    bool is_leaf() const noexcept { return grad_fn_ == nullptr; }

    const std::shared_ptr<Node>& grad_fn() const noexcept { return grad_fn_; }
    const IntrusivePtr<TensorImpl>& grad() const noexcept { return grad_; }
    void set_grad(IntrusivePtr<TensorImpl> grad) noexcept { grad_ = std::move(grad); }

    std::uint64_t version() const noexcept {
        return storage_ ? storage_->version() : 0;
    }
    void bump_version() noexcept {
        if (storage_) {
            storage_->bump_version();
        }
    }

    Scalar* data_ptr() noexcept {
        return storage_ ? (storage_->data() + offset_) : nullptr;
    }
    const Scalar* data_ptr() const noexcept {
        return storage_ ? (storage_->data() + offset_) : nullptr;
    }

    IntrusivePtr<Storage> storage_;
    Shape shape_;
    Strides strides_;
    std::size_t offset_ = 0;
    std::size_t numel_ = 0;
    bool requires_grad_ = false;
    bool retain_grad_ = false;
    std::shared_ptr<Node> grad_fn_;
    IntrusivePtr<TensorImpl> grad_;
};

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(IntrusivePtr<TensorImpl> impl) noexcept : impl_(std::move(impl)) {}

    bool defined() const noexcept { return static_cast<bool>(impl_); }
    const IntrusivePtr<TensorImpl>& impl() const noexcept { return impl_; }
    const IntrusivePtr<Storage>& storage() const;
    const Shape& shape() const;
    const Strides& strides() const;
    std::size_t ndim() const;
    std::size_t size(std::int64_t dim) const;
    std::size_t numel() const;
    std::size_t offset() const;
    bool is_contiguous() const;

    bool requires_grad() const;
    bool is_leaf() const;
    const std::shared_ptr<Node>& grad_fn() const;
    std::uint64_t version() const;

    Tensor grad() const;
    bool has_grad() const;
    void zero_grad();
    Tensor& set_requires_grad(bool req);
    Tensor& retain_grad();

    void backward(bool retain_graph = false) const;
    void backward(const Tensor& grad_output, bool retain_graph = false) const;

    Scalar* data();
    const Scalar* data() const;
    Scalar item() const;
    Scalar at(const std::vector<std::size_t>& indices) const;
    void set_at(const std::vector<std::size_t>& indices, Scalar value);
    std::vector<Scalar> to_vector() const;
    std::string to_string() const;

    Tensor detach() const;
    Tensor contiguous() const;
    Tensor clone() const;
    void bump_version();

    static Tensor zeros(const Shape& shape, bool requires_grad = false);
    static Tensor ones(const Shape& shape, bool requires_grad = false);
    static Tensor full(const Shape& shape, Scalar value, bool requires_grad = false);
    static Tensor scalar(Scalar value, bool requires_grad = false);
    static Tensor from_data(const std::vector<Scalar>& data,
                            const Shape& shape,
                            bool requires_grad = false);
    static Tensor eye(std::size_t n, bool requires_grad = false);
    static Tensor arange(Scalar start, Scalar end, Scalar step = 1.0, bool requires_grad = false);
    static Tensor randn(const Shape& shape,
                        Scalar mean = 0.0,
                        Scalar stddev = 1.0,
                        bool requires_grad = false);
    static Tensor rand(const Shape& shape,
                       Scalar low = 0.0,
                       Scalar high = 1.0,
                       bool requires_grad = false);

    Tensor reshape(const std::vector<std::int64_t>& new_shape) const;
    Tensor transpose(std::int64_t dim0, std::int64_t dim1) const;
    Tensor t() const;
    Tensor permute(const std::vector<std::int64_t>& dims) const;
    Tensor squeeze(std::int64_t dim) const;
    Tensor unsqueeze(std::int64_t dim) const;
    Tensor slice(std::int64_t dim, std::size_t start, std::size_t end) const;
    Tensor sum() const;
    Tensor sum(std::int64_t dim, bool keepdim = false) const;
    Tensor mean() const;
    Tensor mean(std::int64_t dim, bool keepdim = false) const;

private:
    IntrusivePtr<TensorImpl> impl_;
};

std::ostream& operator<<(std::ostream& os, const Tensor& t);

namespace detail {

inline std::size_t flat_to_offset(std::size_t linear_idx,
                                  const Shape& shape,
                                  const Strides& strides,
                                  std::size_t base_offset) noexcept {
    std::ptrdiff_t off = static_cast<std::ptrdiff_t>(base_offset);
    for (std::size_t i = shape.size(); i > 0; --i) {
        std::size_t d = i - 1;
        std::size_t coord = linear_idx % shape[d];
        linear_idx /= shape[d];
        off += static_cast<std::ptrdiff_t>(coord) * strides[d];
    }
    return static_cast<std::size_t>(off);
}

inline Tensor make_contiguous_tensor(const Shape& shape, bool requires_grad = false) {
    std::size_t n = compute_numel(shape);
    auto storage = make_intrusive<Storage>(n);
    auto strides = compute_contiguous_strides(shape);
    auto impl = make_intrusive<TensorImpl>(
        std::move(storage), shape, std::move(strides), 0, requires_grad, nullptr);
    return Tensor(std::move(impl));
}

}

}
