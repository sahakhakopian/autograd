#include "autograd/nn.hpp"

#include <cmath>
#include <stdexcept>

#include "autograd/activations.hpp"
#include "autograd/linalg.hpp"
#include "autograd/ops.hpp"

namespace autograd {

Linear::Linear(std::size_t in_features, std::size_t out_features, bool bias)
    : in_features_(in_features), out_features_(out_features), has_bias_(bias) {
    if (in_features == 0 || out_features == 0) {
        throw std::invalid_argument("Linear: in_features and out_features must be positive");
    }
    Scalar bound = 1.0 / std::sqrt(static_cast<Scalar>(in_features));
    weight_ = Tensor::rand({out_features, in_features}, -bound, bound, true);
    if (has_bias_) {
        bias_ = Tensor::rand({out_features}, -bound, bound, true);
    }
}

Tensor Linear::forward(const Tensor& input) const {
    if (input.ndim() < 1 || input.size(-1) != in_features_) {
        throw std::invalid_argument("Linear: expected last dim " +
                                    std::to_string(in_features_) + ", got shape " +
                                    format_shape(input.shape()));
    }
    Tensor out = matmul(input, weight_.t());
    if (has_bias_) {
        out = add(out, bias_);
    }
    return out;
}

std::vector<Tensor> Linear::parameters() const {
    if (has_bias_) {
        return {weight_, bias_};
    }
    return {weight_};
}

LayerNorm::LayerNorm(std::size_t normalized_dim, Scalar eps)
    : normalized_dim_(normalized_dim), eps_(eps) {
    if (normalized_dim == 0) {
        throw std::invalid_argument("LayerNorm: normalized_dim must be positive");
    }
    gamma_ = Tensor::ones({normalized_dim}, true);
    beta_ = Tensor::zeros({normalized_dim}, true);
}

Tensor LayerNorm::forward(const Tensor& input) const {
    if (input.ndim() < 1 || input.size(-1) != normalized_dim_) {
        throw std::invalid_argument("LayerNorm: expected last dim " +
                                    std::to_string(normalized_dim_) + ", got shape " +
                                    format_shape(input.shape()));
    }
    Tensor mu = mean(input, -1, true);
    Tensor diff = sub(input, mu);
    Tensor var = mean(mul(diff, diff), -1, true);
    Tensor inv_std = div(1.0, sqrt(add(var, eps_)));
    Tensor norm_x = mul(diff, inv_std);
    return add(mul(norm_x, gamma_), beta_);
}

std::vector<Tensor> LayerNorm::parameters() const {
    return {gamma_, beta_};
}

Tensor ReLU::forward(const Tensor& input) const { return relu(input); }
Tensor LeakyReLU::forward(const Tensor& input) const {
    return leaky_relu(input, negative_slope_);
}
Tensor Sigmoid::forward(const Tensor& input) const { return sigmoid(input); }
Tensor Tanh::forward(const Tensor& input) const { return tanh(input); }
Tensor GELU::forward(const Tensor& input) const { return gelu(input); }
Tensor SiLU::forward(const Tensor& input) const { return silu(input); }

Tensor Sequential::forward(const Tensor& input) const {
    Tensor x = input;
    for (const auto& layer : layers_) {
        x = layer->forward(x);
    }
    return x;
}

std::vector<Tensor> Sequential::parameters() const {
    std::vector<Tensor> params;
    for (const auto& layer : layers_) {
        auto lp = layer->parameters();
        params.insert(params.end(), lp.begin(), lp.end());
    }
    return params;
}

}
