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

class Adam : public Optimizer {
public:
    Adam(std::vector<Tensor> params,
         Scalar lr = 1e-3,
         Scalar beta1 = 0.9,
         Scalar beta2 = 0.999,
         Scalar eps = 1e-8,
         Scalar weight_decay = 0.0);

    void step() override;

private:
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    Scalar weight_decay_;
    std::size_t step_count_ = 0;
    std::vector<Tensor> m_;
    std::vector<Tensor> v_;
};

class AdamW : public Optimizer {
public:
    AdamW(std::vector<Tensor> params,
          Scalar lr = 1e-3,
          Scalar beta1 = 0.9,
          Scalar beta2 = 0.999,
          Scalar eps = 1e-8,
          Scalar weight_decay = 1e-2);

    void step() override;

private:
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    Scalar weight_decay_;
    std::size_t step_count_ = 0;
    std::vector<Tensor> m_;
    std::vector<Tensor> v_;
};

class RMSprop : public Optimizer {
public:
    RMSprop(std::vector<Tensor> params,
            Scalar lr = 1e-2,
            Scalar alpha = 0.99,
            Scalar eps = 1e-8,
            Scalar weight_decay = 0.0,
            Scalar momentum = 0.0);

    void step() override;

private:
    Scalar alpha_;
    Scalar eps_;
    Scalar weight_decay_;
    Scalar momentum_;
    std::vector<Tensor> sq_avg_;
    std::vector<Tensor> buf_;
};

Scalar clip_grad_norm(const std::vector<Tensor>& params,
                      Scalar max_norm,
                      Scalar eps = 1e-6);

}
