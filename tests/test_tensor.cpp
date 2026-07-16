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

TEST("Tensor: zero-copy views share storage") {
    auto a = Tensor::arange(0.0, 12.0, 1.0, true).reshape({3, 4});
    EXPECT_EQ(a.shape(), (Shape{3, 4}));
    EXPECT_TRUE(a.is_contiguous());

    auto tr = a.t();
    EXPECT_EQ(tr.shape(), (Shape{4, 3}));
    EXPECT_TRUE(!tr.is_contiguous());
    EXPECT_EQ(tr.storage().get(), a.storage().get());
    EXPECT_NEAR(tr.at({2, 1}), a.at({1, 2}), 1e-12);

    auto sl = a.slice(1, 1, 3);
    EXPECT_EQ(sl.shape(), (Shape{3, 2}));
    EXPECT_EQ(sl.storage().get(), a.storage().get());
    EXPECT_NEAR(sl.at({1, 0}), a.at({1, 1}), 1e-12);

    auto un = sl.unsqueeze(0);
    EXPECT_EQ(un.shape(), (Shape{1, 3, 2}));
    EXPECT_EQ(un.storage().get(), a.storage().get());

    auto sq = un.squeeze(0);
    EXPECT_EQ(sq.shape(), (Shape{3, 2}));
    EXPECT_EQ(sq.storage().get(), a.storage().get());

    auto perm = a.reshape({2, 2, 3}).permute({2, 0, 1});
    EXPECT_EQ(perm.shape(), (Shape{3, 2, 2}));
    EXPECT_EQ(perm.storage().get(), a.storage().get());
}

TEST("Tensor: contiguous, clone, and detach") {
    auto a = Tensor::from_data({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3}, true);
    auto tr = a.t();
    auto tr_contig = tr.contiguous();
    EXPECT_TRUE(tr_contig.is_contiguous());
    EXPECT_TRUE(tr_contig.storage().get() != tr.storage().get());
    EXPECT_NEAR(tr_contig.at({2, 1}), 6.0, 1e-12);

    auto d = tr.detach();
    EXPECT_TRUE(!d.requires_grad());
    EXPECT_EQ(d.storage().get(), tr.storage().get());

    auto cl = a.clone();
    EXPECT_TRUE(cl.storage().get() != a.storage().get());
    EXPECT_EQ(cl.to_vector(), a.to_vector());
}

int main() {
    return autograd::test::run_all_tests();
}
