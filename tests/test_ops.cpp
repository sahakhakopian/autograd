#include "test_framework.hpp"

using namespace autograd;
using autograd::test::gradcheck;

TEST("Ops: elementwise arithmetic with broadcasting gradcheck") {
    manual_seed(42);
    auto a = Tensor::rand({2, 1, 3}, 0.8, 2.0, true);
    auto b = Tensor::rand({1, 4, 3}, 0.8, 2.0, true);
    std::vector<Tensor> inputs = {a, b};

    gradcheck([](const std::vector<Tensor>& xs) { return add(xs[0], xs[1]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return sub(xs[0], xs[1]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return mul(xs[0], xs[1]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return div(xs[0], xs[1]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return pow(xs[0], xs[1]); }, inputs);
}

TEST("Ops: scalar overloads and unary ops gradcheck") {
    manual_seed(43);
    auto x = Tensor::rand({2, 3}, 0.5, 2.5, true);
    std::vector<Tensor> inputs = {x};

    gradcheck([](const std::vector<Tensor>& xs) { return 3.0 + xs[0] * 2.0 - 1.5; }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return 2.5 / xs[0] + pow(xs[0], 2.5); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return pow(2.0, xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return neg(exp(xs[0])); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return log(sqrt(xs[0])); }, inputs);

    auto s = Tensor::from_data({-2.0, -0.5, 0.7, 3.1}, {2, 2}, true);
    std::vector<Tensor> s_in = {s};
    gradcheck([](const std::vector<Tensor>& xs) { return abs(xs[0]); }, s_in);
}

TEST("Ops: reductions sum, mean, max gradcheck") {
    manual_seed(44);
    auto x = Tensor::from_data({1.2, -0.5, 3.4, 0.7, -2.1, 4.5, 0.2, 1.8}, {2, 2, 2}, true);
    std::vector<Tensor> inputs = {x};

    gradcheck([](const std::vector<Tensor>& xs) { return sum(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return sum(xs[0], 1, false); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return sum(xs[0], -1, true); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return mean(xs[0]); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return mean(xs[0], 0, false); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return mean(xs[0], 1, true); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return max(xs[0], 2, false); }, inputs);
    gradcheck([](const std::vector<Tensor>& xs) { return max(xs[0], 1, true); }, inputs);
}

int main() {
    return autograd::test::run_all_tests();
}
