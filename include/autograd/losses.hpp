#pragma once

#include <cstddef>
#include <vector>

#include "autograd/tensor.hpp"

namespace autograd {

Tensor mse_loss(const Tensor& pred, const Tensor& target);
Tensor l1_loss(const Tensor& pred, const Tensor& target);
Tensor binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets);
Tensor cross_entropy_loss(const Tensor& logits, const std::vector<std::size_t>& targets);

}
