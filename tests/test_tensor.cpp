#include "test_framework.hpp"

using namespace autograd;

TEST("Tensor: factories and 0-D scalar") {
    auto s = Tensor::scalar(3.5, true);
    EXPECT_EQ(s.ndim(), std::size_t{0});
    EXPECT_EQ(s.numel(), std::size_t{1});
    EXPECT_NEAR(s.item(), 3.5, 1e-12);
    EXPECT_TRUE(s.requires_grad());
    EXPECT_TRUE(s.is_leaf());

    auto z = Tensor::zeros({2, 3});
    EXPECT_EQ(z.shape(), (Shape{2, 3}));
    EXPECT_EQ(z.numel(), std::size_t{6});
    EXPECT_NEAR(z.at({1, 2}), 0.0, 1e-12);

    auto o = Tensor::ones({2, 2});
    EXPECT_NEAR(o.at({0, 1}), 1.0, 1e-12);

    auto e = Tensor::eye(3);
    EXPECT_NEAR(e.at({0, 0}), 1.0, 1e-12);
    EXPECT_NEAR(e.at({0, 1}), 0.0, 1e-12);
    EXPECT_NEAR(e.at({2, 2}), 1.0, 1e-12);

    auto ar = Tensor::arange(0.0, 5.0, 1.5);
    EXPECT_EQ(ar.shape(), (Shape{4}));
    EXPECT_NEAR(ar.at({2}), 3.0, 1e-12);
}

TEST("Tensor: broadcasting shape calculation") {
    EXPECT_EQ(broadcast_shapes({3, 1}, {1, 4}), (Shape{3, 4}));
    EXPECT_EQ(broadcast_shapes({2, 1, 5}, {3, 5}), (Shape{2, 3, 5}));
    EXPECT_EQ(broadcast_shapes({}, {2, 3}), (Shape{2, 3}));
    EXPECT_THROW(broadcast_shapes({2, 3}, {2, 4}));
}

int main() {
    return autograd::test::run_all_tests();
}
