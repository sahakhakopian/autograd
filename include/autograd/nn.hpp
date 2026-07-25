#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "autograd/tensor.hpp"

namespace autograd {

class Module {
public:
    virtual ~Module() = default;
    virtual Tensor forward(const Tensor& input) const = 0;
    virtual std::vector<Tensor> parameters() const = 0;

    void zero_grad() {
        for (auto& p : parameters()) {
            p.zero_grad();
        }
    }

    Tensor operator()(const Tensor& input) const { return forward(input); }
};

class Linear : public Module {
public:
    Linear(std::size_t in_features, std::size_t out_features, bool bias = true);

    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override;

    std::size_t in_features() const noexcept { return in_features_; }
    std::size_t out_features() const noexcept { return out_features_; }

    Tensor& weight() noexcept { return weight_; }
    const Tensor& weight() const noexcept { return weight_; }
    Tensor& bias() noexcept { return bias_; }
    const Tensor& bias() const noexcept { return bias_; }

private:
    std::size_t in_features_;
    std::size_t out_features_;
    bool has_bias_;
    Tensor weight_;
    Tensor bias_;
};

class LayerNorm : public Module {
public:
    explicit LayerNorm(std::size_t normalized_dim, Scalar eps = 1e-5);

    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override;

    Tensor& gamma() noexcept { return gamma_; }
    const Tensor& gamma() const noexcept { return gamma_; }
    Tensor& beta() noexcept { return beta_; }
    const Tensor& beta() const noexcept { return beta_; }

private:
    std::size_t normalized_dim_;
    Scalar eps_;
    Tensor gamma_;
    Tensor beta_;
};

class ReLU : public Module {
public:
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }
};

class LeakyReLU : public Module {
public:
    explicit LeakyReLU(Scalar negative_slope = 0.01) : negative_slope_(negative_slope) {}
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }

private:
    Scalar negative_slope_;
};

class Sigmoid : public Module {
public:
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }
};

class Tanh : public Module {
public:
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }
};

class GELU : public Module {
public:
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }
};

class SiLU : public Module {
public:
    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override { return {}; }
};

class Sequential : public Module {
public:
    Sequential() = default;
    explicit Sequential(std::vector<std::shared_ptr<Module>> layers)
        : layers_(std::move(layers)) {}

    void add(std::shared_ptr<Module> layer) { layers_.push_back(std::move(layer)); }

    Tensor forward(const Tensor& input) const override;
    std::vector<Tensor> parameters() const override;

private:
    std::vector<std::shared_ptr<Module>> layers_;
};

}
