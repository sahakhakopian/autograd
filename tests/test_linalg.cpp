#include "test_framework.hpp"

using namespace autograd;
using autograd::test::gradcheck;

TEST("Linalg: matmul 1D@1D, 2D@2D, 2D@1D, 1D@2D gradcheck") {
    manual_seed(101);
    auto v1 = Tensor::randn({4}, 0.0, 1.0, true);
    auto v2 = Tensor::randn({4}, 0.0, 1.0, true);
    std::vector<Tensor> dot_in = {v1, v2};
    gradcheck([](const std::vector<Tensor>& xs) { return matmul(xs[0], xs[1]); }, dot_in);

    auto a = Tensor::randn({3, 4}, 0.0, 1.0, true);
    auto b = Tensor::randn({4, 5}, 0.0, 1.0, true);
    std::vector<Tensor> mm_in = {a, b};
    gradcheck([](const std::vector<Tensor>& xs) { return matmul(xs[0], xs[1]); }, mm_in);

    auto x1 = Tensor::randn({4}, 0.0, 1.0, true);
    std::vector<Tensor> mv_in = {a, x1};
    gradcheck([](const std::vector<Tensor>& xs) { return matmul(xs[0], xs[1]); }, mv_in);

    auto x2 = Tensor::randn({4}, 0.0, 1.0, true);
    std::vector<Tensor> vm_in = {x2, b};
    gradcheck([](const std::vector<Tensor>& xs) { return matmul(xs[0], xs[1]); }, vm_in);
}

TEST("Linalg: batched matmul with broadcasting and non-contiguous views") {
    manual_seed(102);
    auto a = Tensor::randn({2, 1, 4, 3}, 0.0, 1.0, true);
    auto b = Tensor::randn({1, 3, 4, 5}, 0.0, 1.0, true);
    std::vector<Tensor> inputs = {a, b};
    gradcheck([](const std::vector<Tensor>& xs) {
        return matmul(xs[0].transpose(-2, -1), xs[1]);
    }, inputs);

    auto ba = Tensor::randn({3, 2, 4}, 0.0, 1.0, true);
    auto bb = Tensor::randn({3, 4, 5}, 0.0, 1.0, true);
    std::vector<Tensor> bmm_in = {ba, bb};
    gradcheck([](const std::vector<Tensor>& xs) { return bmm(xs[0], xs[1]); }, bmm_in);
}

TEST("Linalg: dot, outer, trace, diag, norm gradcheck") {
    manual_seed(103);
    auto u = Tensor::randn({5}, 0.0, 1.0, true);
    auto v = Tensor::randn({5}, 0.0, 1.0, true);
    std::vector<Tensor> uv = {u, v};
    gradcheck([](const std::vector<Tensor>& xs) { return dot(xs[0], xs[1]); }, uv);
    gradcheck([](const std::vector<Tensor>& xs) { return outer(xs[0], xs[1]); }, uv);

    auto m = Tensor::randn({4, 4}, 0.0, 1.0, true);
    std::vector<Tensor> m_in = {m};
    gradcheck([](const std::vector<Tensor>& xs) { return trace(xs[0]); }, m_in);
    gradcheck([](const std::vector<Tensor>& xs) { return diag(xs[0]); }, m_in);
    gradcheck([](const std::vector<Tensor>& xs) { return norm(xs[0], 1e-8); }, m_in);

    auto rect = Tensor::randn({3, 5}, 0.0, 1.0, true);
    std::vector<Tensor> rect_in = {rect};
    gradcheck([](const std::vector<Tensor>& xs) { return diag(xs[0]); }, rect_in);

    std::vector<Tensor> u_in = {u};
    gradcheck([](const std::vector<Tensor>& xs) { return diag(xs[0]); }, u_in);
}

TEST("Linalg: solve and inv forward accuracy and gradcheck") {
    manual_seed(104);

    auto base = Tensor::randn({4, 4}, 0.0, 0.3, false);
    auto a = Tensor::from_data(add(mul(Tensor::eye(4, false), 3.0), base).to_vector(), {4, 4}, true);
    auto b2d = Tensor::randn({4, 2}, 0.0, 1.0, true);
    auto b1d = Tensor::randn({4}, 0.0, 1.0, true);

    auto x2d = solve(a, b2d);
    auto residual = sub(matmul(a, x2d), b2d);
    for (Scalar r : residual.to_vector()) {
        EXPECT_NEAR(r, 0.0, 1e-12);
    }

    auto a_inv = inv(a);
    auto prod = matmul(a, a_inv);
    auto eye4 = Tensor::eye(4, false);
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            EXPECT_NEAR(prod.at({i, j}), eye4.at({i, j}), 1e-12);
        }
    }

    std::vector<Tensor> s2_in = {a, b2d};
    gradcheck([](const std::vector<Tensor>& xs) { return solve(xs[0], xs[1]); }, s2_in);

    std::vector<Tensor> s1_in = {a, b1d};
    gradcheck([](const std::vector<Tensor>& xs) { return solve(xs[0], xs[1]); }, s1_in);

    std::vector<Tensor> inv_in = {a};
    gradcheck([](const std::vector<Tensor>& xs) { return inv(xs[0]); }, inv_in);
}

int main() {
    return autograd::test::run_all_tests();
}
