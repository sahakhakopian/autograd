#include "test_framework.hpp"

#include <cmath>
#include <memory>

using namespace autograd;
using autograd::test::gradcheck;

namespace {

Tensor rosenbrock(const Tensor& xy) {
    auto x = xy.slice(0, 0, 1);
    auto y = xy.slice(0, 1, 2);
    auto term1 = pow(sub(1.0, x), 2.0);
    auto term2 = mul(100.0, pow(sub(y, pow(x, 2.0)), 2.0));
    return sum(add(term1, term2));
}

}

TEST("NN: Linear and LayerNorm gradcheck") {
    manual_seed(301);
    Linear lin(4, 3, true);
    auto x = Tensor::randn({2, 4}, 0.0, 1.0, true);
    std::vector<Tensor> lin_in = {x, lin.weight(), lin.bias()};
    gradcheck([](const std::vector<Tensor>& xs) {
        return add(matmul(xs[0], xs[1].t()), xs[2]);
    }, lin_in);

    LayerNorm ln(4, 1e-5);
    std::vector<Tensor> ln_in = {x, ln.gamma(), ln.beta()};
    gradcheck([&](const std::vector<Tensor>& xs) {
        Tensor mu = mean(xs[0], -1, true);
        Tensor diff = sub(xs[0], mu);
        Tensor var = mean(mul(diff, diff), -1, true);
        Tensor norm_x = mul(diff, div(1.0, sqrt(add(var, 1e-5))));
        return add(mul(norm_x, xs[1]), xs[2]);
    }, ln_in);

    auto out_ln = ln(x);
    out_ln.sum().backward();
    EXPECT_TRUE(x.has_grad());
    EXPECT_TRUE(ln.gamma().has_grad());
    EXPECT_TRUE(ln.beta().has_grad());
}

TEST("Optimizers: convergence on 2-D Rosenbrock") {
    auto run_opt = [](auto make_opt, int steps) -> Scalar {
        auto xy = Tensor::from_data({-1.2, 1.0}, {2}, true);
        auto opt = make_opt(std::vector<Tensor>{xy});
        for (int i = 0; i < steps; ++i) {
            opt.zero_grad();
            auto loss = rosenbrock(xy);
            loss.backward();
            opt.step();
        }
        return rosenbrock(xy).item();
    };

    EXPECT_TRUE(run_opt([](std::vector<Tensor> p) { return SGD(p, 1e-3, 0.9, 0.0, 0.0, false); }, 5000) < 1e-4);
    EXPECT_TRUE(run_opt([](std::vector<Tensor> p) { return SGD(p, 1e-3, 0.9, 0.0, 0.0, true); }, 5000) < 1e-4);
    EXPECT_TRUE(run_opt([](std::vector<Tensor> p) { return Adam(p, 5e-2); }, 2000) < 1e-5);
    EXPECT_TRUE(run_opt([](std::vector<Tensor> p) { return AdamW(p, 5e-2, 0.9, 0.999, 1e-8, 0.0); }, 2000) < 1e-5);
    EXPECT_TRUE(run_opt([](std::vector<Tensor> p) { return RMSprop(p, 1e-3, 0.99, 1e-8, 0.0, 0.9); }, 5000) < 1e-3);
}

TEST("Optimizers: AdamW decoupled weight decay and clip_grad_norm") {

    auto p_adamw = Tensor::from_data({10.0, -10.0}, {2}, true);
    auto p_adam = Tensor::from_data({10.0, -10.0}, {2}, true);

    sum(mul(p_adamw, 0.0)).backward();
    sum(mul(p_adam, 0.0)).backward();

    AdamW opt_w({p_adamw}, 0.1, 0.9, 0.999, 1e-8, 0.5);
    Adam opt_a({p_adam}, 0.1, 0.9, 0.999, 1e-8, 0.0);
    opt_w.step();
    opt_a.step();

    EXPECT_NEAR(p_adamw.at({0}), 9.5, 1e-9);
    EXPECT_NEAR(p_adam.at({0}), 10.0, 1e-9);

    auto q = Tensor::from_data({1.0, 2.0}, {2}, true);
    sum(mul(q, Tensor::from_data({3.0, 4.0}, {2}, false))).backward();
    Scalar pre_norm = clip_grad_norm({q}, 2.5, 0.0);
    EXPECT_NEAR(pre_norm, 5.0, 1e-12);
    EXPECT_NEAR(q.grad().at({0}), 1.5, 1e-12);
    EXPECT_NEAR(q.grad().at({1}), 2.0, 1e-12);
}

TEST("End-to-end: MLP training on XOR and 3-class synthetic dataset with pool reuse") {
    manual_seed(42);
    MemoryPool::instance().trim();
    MemoryPool::instance().reset_stats();
    std::size_t baseline = MemoryPool::instance().stats().active_allocations;

    {

        Sequential xor_net;
        xor_net.add(std::make_shared<Linear>(2, 16));
        xor_net.add(std::make_shared<Tanh>());
        xor_net.add(std::make_shared<Linear>(16, 1));

        auto x = Tensor::from_data({0.0, 0.0,
                                    0.0, 1.0,
                                    1.0, 0.0,
                                    1.0, 1.0}, {4, 2}, false);
        auto y = Tensor::from_data({0.0, 1.0, 1.0, 0.0}, {4, 1}, false);

        Adam opt(xor_net.parameters(), 0.05);
        Scalar initial_loss = 0.0;
        Scalar final_loss = 0.0;
        for (int epoch = 0; epoch < 300; ++epoch) {
            opt.zero_grad();
            auto logits = xor_net(x);
            auto loss = binary_cross_entropy_with_logits(logits, y);
            if (epoch == 0) {
                initial_loss = loss.item();
            }
            final_loss = loss.item();
            loss.backward();
            opt.step();
        }
        EXPECT_TRUE(final_loss < initial_loss * 0.05);
        EXPECT_TRUE(final_loss < 0.02);

        const std::size_t N = 150;
        std::vector<Scalar> xs_data;
        std::vector<std::size_t> ys_data;
        xs_data.reserve(N * 2);
        ys_data.reserve(N);
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t i = 0; i < N / 3; ++i) {
                Scalar r = 0.4 + 0.9 * static_cast<Scalar>(c);
                Scalar theta = 2.0 * 3.14159265358979323846 * static_cast<Scalar>(i) /
                               static_cast<Scalar>(N / 3);
                xs_data.push_back(r * std::cos(theta));
                xs_data.push_back(r * std::sin(theta));
                ys_data.push_back(c);
            }
        }
        auto data_x = Tensor::from_data(xs_data, {N, 2}, false);

        Sequential clf;
        clf.add(std::make_shared<Linear>(2, 32));
        clf.add(std::make_shared<GELU>());
        clf.add(std::make_shared<Linear>(32, 32));
        clf.add(std::make_shared<GELU>());
        clf.add(std::make_shared<Linear>(32, 3));

        AdamW clf_opt(clf.parameters(), 0.03, 0.9, 0.999, 1e-8, 1e-4);
        for (int epoch = 0; epoch < 150; ++epoch) {
            clf_opt.zero_grad();
            auto logits = clf(data_x);
            auto loss = cross_entropy_loss(logits, ys_data);
            loss.backward();
            clf_opt.step();
        }

        NoGradGuard ng;
        auto preds = clf(data_x);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < N; ++i) {
            std::size_t best_c = 0;
            Scalar best_v = preds.at({i, 0});
            for (std::size_t c = 1; c < 3; ++c) {
                if (preds.at({i, c}) > best_v) {
                    best_v = preds.at({i, c});
                    best_c = c;
                }
            }
            if (best_c == ys_data[i]) {
                ++correct;
            }
        }
        double acc = static_cast<double>(correct) / static_cast<double>(N);
        EXPECT_TRUE(acc >= 0.95);
    }

    auto st = MemoryPool::instance().stats();
    EXPECT_TRUE(st.hit_rate() > 0.80);
    EXPECT_EQ(st.active_allocations, baseline);
}

int main() {
    return autograd::test::run_all_tests();
}
