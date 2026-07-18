#pragma once

#include "autograd/tensor.hpp"

namespace autograd {

Tensor matmul(const Tensor& a, const Tensor& b);

Tensor bmm(const Tensor& a, const Tensor& b);

Tensor dot(const Tensor& a, const Tensor& b);

Tensor outer(const Tensor& a, const Tensor& b);

}
