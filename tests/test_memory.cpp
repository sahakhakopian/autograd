#include "test_framework.hpp"

#include <cstdint>

using namespace autograd;

TEST("MemoryPool: 64-byte alignment and zero-byte allocation") {
    MemoryPool pool;
    auto zero_alloc = pool.allocate(0);
    EXPECT_EQ(zero_alloc.ptr, nullptr);
    EXPECT_EQ(zero_alloc.allocated_bytes, std::size_t{0});

    for (std::size_t sz : {8, 64, 100, 1024, 4096, 1 << 18}) {
        auto alloc = pool.allocate(static_cast<std::size_t>(sz));
        EXPECT_TRUE(alloc.ptr != nullptr);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(alloc.ptr) % MemoryPool::kAlignment,
                  std::uintptr_t{0});
        pool.deallocate(alloc.ptr, alloc.allocated_bytes);
    }
    EXPECT_EQ(pool.stats().active_allocations, std::size_t{0});
    EXPECT_EQ(pool.stats().active_bytes, std::size_t{0});
}

TEST("MemoryPool: reuse hits, caching, and trim") {
    MemoryPool pool;
    auto a1 = pool.allocate(256);
    void* p1 = a1.ptr;
    pool.deallocate(a1.ptr, a1.allocated_bytes);

    EXPECT_EQ(pool.stats().cached_blocks, std::size_t{1});
    EXPECT_EQ(pool.stats().cached_bytes, std::size_t{256});

    auto a2 = pool.allocate(200);
    EXPECT_EQ(a2.ptr, p1);
    EXPECT_EQ(pool.stats().pool_hits, std::size_t{1});
    EXPECT_EQ(pool.stats().pool_misses, std::size_t{1});
    pool.deallocate(a2.ptr, a2.allocated_bytes);

    pool.trim();
    EXPECT_EQ(pool.stats().cached_blocks, std::size_t{0});
    EXPECT_EQ(pool.stats().cached_bytes, std::size_t{0});
    EXPECT_EQ(pool.stats().active_allocations, std::size_t{0});
}

TEST("MemoryPool: large allocation > 64 MiB bypasses cache") {
    MemoryPool pool;
    std::size_t large_sz = (std::size_t{1} << 26) + 128;
    auto a = pool.allocate(large_sz);
    EXPECT_TRUE(a.ptr != nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a.ptr) % MemoryPool::kAlignment,
              std::uintptr_t{0});
    pool.deallocate(a.ptr, a.allocated_bytes);
    EXPECT_EQ(pool.stats().active_allocations, std::size_t{0});
    EXPECT_EQ(pool.stats().cached_blocks, std::size_t{0});
}

TEST("Autograd: cycle-free zero-leak graph lifetime") {
    MemoryPool::instance().trim();
    MemoryPool::instance().reset_stats();
    std::size_t baseline = MemoryPool::instance().stats().active_allocations;

    {
        auto x = Tensor::randn({4, 4}, 0.0, 0.5, true);
        auto w = Tensor::randn({4, 4}, 0.0, 0.5, true);
        auto a = add(Tensor::eye(4, false) * 2.0, mul(w, 0.1));
        auto z = matmul(x, inv(a));
        auto s = softmax(tanh(sigmoid(exp(mul(z, 0.2)))), -1);
        auto b = Tensor::ones({4, 4}, false);
        auto y = solve(a, add(s, b));
        auto loss = sum(y);
        loss.backward();
        EXPECT_TRUE(x.has_grad());
        EXPECT_TRUE(w.has_grad());
    }

    EXPECT_EQ(MemoryPool::instance().stats().active_allocations, baseline);
    EXPECT_EQ(MemoryPool::instance().stats().active_bytes, std::size_t{0});
}

TEST("Autograd: immediate release vs retain_graph=true") {
    auto x = Tensor::from_data({1.0, 2.0, 3.0}, {3}, true);
    auto y = sum(mul(x, x));
    auto node = y.grad_fn();
    EXPECT_TRUE(!node->is_released());

    y.backward(false);
    EXPECT_TRUE(node->is_released());
    EXPECT_THROW(y.backward(false));

    auto x2 = Tensor::from_data({1.0, 2.0, 3.0}, {3}, true);
    auto y2 = sum(mul(x2, x2));
    auto node2 = y2.grad_fn();
    y2.backward(true);
    EXPECT_TRUE(!node2->is_released());
    y2.backward(false);
    EXPECT_TRUE(node2->is_released());
    EXPECT_NEAR(x2.grad().at({0}), 4.0, 1e-12);
    EXPECT_NEAR(x2.grad().at({1}), 8.0, 1e-12);
    EXPECT_NEAR(x2.grad().at({2}), 12.0, 1e-12);
}

TEST("Autograd: NoGradGuard disables graph construction") {
    auto x = Tensor::ones({2, 2}, true);
    {
        NoGradGuard ng;
        auto y = mul(x, x);
        EXPECT_TRUE(!y.requires_grad());
        EXPECT_TRUE(y.grad_fn() == nullptr);
    }
    auto z = mul(x, x);
    EXPECT_TRUE(z.requires_grad());
    EXPECT_TRUE(z.grad_fn() != nullptr);
}

TEST("Autograd: version counter detects illegal in-place mutation") {
    auto x = Tensor::from_data({2.0, 3.0}, {2}, true);
    auto y = sum(mul(x, x));
    x.set_at({0}, 5.0);
    EXPECT_THROW(y.backward());
}

int main() {
    return autograd::test::run_all_tests();
}
