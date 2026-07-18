#pragma once

#include "autograd/tensor.hpp"

namespace autograd {

Tensor matmul(const Tensor& a, const Tensor& b);

Tensor bmm(const Tensor& a, const Tensor& b);

Tensor dot(const Tensor& a, const Tensor& b);

Tensor outer(const Tensor& a, const Tensor& b);

Tensor trace(const Tensor& a);

Tensor diag(const Tensor& x);

Tensor norm(const Tensor& x, Scalar eps = 0.0);

}
