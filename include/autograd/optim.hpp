#pragma once

#include <cstddef>
#include <vector>

#include "autograd/tensor.hpp"

namespace autograd {

class Optimizer {
public:
    Optimizer(std::vector<Tensor> params, Scalar lr);
    virtual ~Optimizer() = default;

    virtual void step() = 0;

    void zero_grad();
    Scalar lr() const noexcept { return lr_; }
    void set_lr(Scalar lr) noexcept { lr_ = lr; }
    const std::vector<Tensor>& params() const noexcept { return params_; }

protected:
    std::vector<Tensor> params_;
    Scalar lr_;
};

class SGD : public Optimizer {
public:
    SGD(std::vector<Tensor> params,
        Scalar lr,
        Scalar momentum = 0.0,
        Scalar dampening = 0.0,
        Scalar weight_decay = 0.0,
        bool nesterov = false);

    void step() override;

private:
    Scalar momentum_;
    Scalar dampening_;
    Scalar weight_decay_;
    bool nesterov_;
    std::vector<Tensor> velocity_;
};

}
