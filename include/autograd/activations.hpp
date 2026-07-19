#pragma once

#include <cstdint>

#include "autograd/tensor.hpp"

namespace autograd {

Tensor relu(const Tensor& x);
Tensor leaky_relu(const Tensor& x, Scalar negative_slope = 0.01);
Tensor sigmoid(const Tensor& x);
Tensor tanh(const Tensor& x);
}
