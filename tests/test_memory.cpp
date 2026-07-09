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

int main() {
    return autograd::test::run_all_tests();
}
