#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "autograd/autograd_all.hpp"

namespace autograd::test {

struct TestEntry {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> tests;
    return tests;
}

struct TestRegistrar {
    TestRegistrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

class AssertionFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline int run_all_tests() {
    int passed = 0;
    int failed = 0;
    for (const auto& entry : registry()) {
        try {
            entry.fn();
            ++passed;
            std::cout << "[PASS] " << entry.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "[FAIL] " << entry.name << ": " << e.what() << "\n";
        } catch (...) {
            ++failed;
            std::cerr << "[FAIL] " << entry.name << ": unknown exception\n";
        }
    }
    std::cout << "\nSummary: " << passed << " passed, " << failed << " failed\n";
    return failed == 0 ? 0 : 1;
}

template <typename T>
inline std::string format_test_val(const T& v) {
    if constexpr (requires(std::ostringstream& os, const T& x) { os << x; }) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    } else {
        return "<unprintable>";
    }
}

template <typename U>
inline std::string format_test_val(const std::vector<U>& vec) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << format_test_val(vec[i]);
    }
    oss << "]";
    return oss.str();
}

}

#define AUTOGRAD_CONCAT_INNER(a, b) a##b
#define AUTOGRAD_CONCAT(a, b) AUTOGRAD_CONCAT_INNER(a, b)

#define TEST(name)                                                              \
    static void AUTOGRAD_CONCAT(test_fn_, __LINE__)();                          \
    static ::autograd::test::TestRegistrar AUTOGRAD_CONCAT(test_reg_, __LINE__)( \
        name, &AUTOGRAD_CONCAT(test_fn_, __LINE__));                            \
    static void AUTOGRAD_CONCAT(test_fn_, __LINE__)()

#define EXPECT_TRUE(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::ostringstream oss_;                                          \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond ")"; \
            throw ::autograd::test::AssertionFailure(oss_.str());             \
        }                                                                     \
    } while (0)

#define EXPECT_EQ(a, b)                                                             \
    do {                                                                            \
        auto va_ = (a);                                                             \
        auto vb_ = (b);                                                             \
        if (!(va_ == vb_)) {                                                        \
            std::ostringstream oss_;                                                \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_EQ(" #a ", " #b ") "    \
                 << "failed: " << ::autograd::test::format_test_val(va_) << " vs "  \
                 << ::autograd::test::format_test_val(vb_);                         \
            throw ::autograd::test::AssertionFailure(oss_.str());                   \
        }                                                                           \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                        \
    do {                                                                              \
        double va_ = static_cast<double>(a);                                          \
        double vb_ = static_cast<double>(b);                                          \
        double t_ = static_cast<double>(tol);                                         \
        if (std::isnan(va_) || std::isnan(vb_) || std::abs(va_ - vb_) > t_) {         \
            std::ostringstream oss_;                                                  \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR(" #a ", " #b ") "    \
                 << "failed: " << va_ << " vs " << vb_ << " (tol=" << t_ << ")";      \
            throw ::autograd::test::AssertionFailure(oss_.str());                     \
        }                                                                             \
    } while (0)

#define EXPECT_THROW(expr)                                                            \
    do {                                                                              \
        bool threw_ = false;                                                          \
        try {                                                                         \
            (void)(expr);                                                             \
        } catch (const std::exception&) {                                             \
            threw_ = true;                                                            \
        }                                                                             \
        if (!threw_) {                                                                \
            std::ostringstream oss_;                                                  \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_THROW(" #expr ") "        \
                 << "did not throw";                                                  \
            throw ::autograd::test::AssertionFailure(oss_.str());                     \
        }                                                                             \
    } while (0)
