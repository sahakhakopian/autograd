#include "test_framework.hpp"

#include <cmath>

using namespace autograd;
using autograd::test::gradcheck;

TEST("Activations: all 9 activation functions gradcheck") {
    manual_seed(201);
    auto x = Tensor::from_data({-1.7, -0.4, 0.3, 1.2, 2.1, -0.9}, {2, 3}, true);
    std::vector<Tensor> inputs = {x};

    gradcheck([](const std::vector<Tensor>& xs) { return relu(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return leaky_relu(xs[0], 0.1); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return sigmoid(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return tanh(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return gelu(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return silu(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return softplus(xs[0], 1.5, 20.0); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return softmax(xs[0], -1); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return softmax(xs[0], 0); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return log_softmax(xs[0], -1); }, inputs);

    auto x3 = Tensor::randn({2, 3, 4}, 0.0, 0.8, true);
    std::vector<Tensor> in3 = {x3};
    gradcheck([](const std::vector<Tensor>& xs) { return softmax(xs[0], 1); }, in3);
    gradcheck([](const std::vector<Tensor>& xs) { return log_softmax(xs[0], 1); }, in3);
}

TEST("Losses: mse, l1, bce_with_logits, cross_entropy gradcheck") {
    manual_seed(202);
    auto pred = Tensor::from_data({-1.2, 0.5, 1.8, -0.3, 0.9, -2.1}, {2, 3}, true);
    auto target = Tensor::from_data({0.0, 1.0, 0.2, 0.7, 0.1, 1.0}, {2, 3}, true);
    std::vector<Tensor> pair = {pred, target};

    gradcheck([](const std::vector<Tensor>& xs) { return mse_loss(xs[0], xs[1]); }, pair);
    gradcheck([](const std::vector<Tensor>& xs) { return l1_loss(xs[0], xs[1]); }, pair);
    gradcheck([](const std::vector<Tensor>& xs) {
        return binary_cross_entropy_with_logits(xs[0], xs[1]);
    }, pair);

    auto logits = Tensor::randn({4, 5}, 0.0, 1.0, true);
    std::vector<std::size_t> classes = {0, 3, 2, 4};
    std::vector<Tensor> ce_in = {logits};
    gradcheck([&](const std::vector<Tensor>& xs) {
        return cross_entropy_loss(xs[0], classes);
    }, ce_in);
}

TEST("Numerical stability under extreme logits (+1000 / -1000)") {
    auto extreme = Tensor::from_data({1000.0, -1000.0, 500.0, -500.0}, {2, 2}, true);

    auto s = sigmoid(extreme);
    auto sp = softplus(extreme);
    auto sm = softmax(extreme, -1);
    auto lsm = log_softmax(extreme, -1);
    auto targets = Tensor::from_data({1.0, 0.0, 1.0, 0.0}, {2, 2}, false);
    auto bce = binary_cross_entropy_with_logits(extreme, targets);
    auto ce = cross_entropy_loss(extreme, {0, 0});

    for (const Tensor& t : {s, sp, sm, lsm, bce, ce}) {
        for (Scalar v : t.to_vector()) {
            EXPECT_TRUE(!std::isnan(v));
            EXPECT_TRUE(!std::isinf(v));
        }
    }

    auto loss = add(add(sum(s), sum(sp)), add(bce, ce));
    loss.backward();
    for (Scalar g : extreme.grad().to_vector()) {
        EXPECT_TRUE(!std::isnan(g));
        EXPECT_TRUE(!std::isinf(g));
    }
}

int main() {
    return autograd::test::run_all_tests();
}
