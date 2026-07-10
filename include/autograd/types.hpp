#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace autograd {

using Scalar = double;
using Shape = std::vector<std::size_t>;
using Strides = std::vector<std::ptrdiff_t>;

inline std::string format_shape(const Shape& shape) {
    std::ostringstream oss;
    oss << "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << shape[i];
    }
    oss << ")";
    return oss.str();
}

inline std::size_t compute_numel(const Shape& shape) {
    std::size_t n = 1;
    for (std::size_t dim : shape) {
        n *= dim;
    }
    return n;
}

inline Strides compute_contiguous_strides(const Shape& shape) {
    Strides strides(shape.size(), 1);
    std::ptrdiff_t stride = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = stride;
        stride *= static_cast<std::ptrdiff_t>(shape[i - 1]);
    }
    return strides;
}

inline std::size_t normalize_dim(std::int64_t dim, std::size_t ndim) {
    if (ndim == 0) {
        throw std::out_of_range("Dimension indexing is not supported on 0-D scalar tensor");
    }
    std::int64_t n = static_cast<std::int64_t>(ndim);
    std::int64_t d = dim < 0 ? dim + n : dim;
    if (d < 0 || d >= n) {
        throw std::out_of_range("Dimension out of range: " + std::to_string(dim) +
                                " for ndim=" + std::to_string(ndim));
    }
    return static_cast<std::size_t>(d);
}

inline Shape broadcast_shapes(const Shape& a, const Shape& b) {
    std::size_t ndim = std::max(a.size(), b.size());
    Shape out(ndim, 1);
    for (std::size_t i = 0; i < ndim; ++i) {
        std::size_t da = (i < ndim - a.size()) ? 1 : a[i - (ndim - a.size())];
        std::size_t db = (i < ndim - b.size()) ? 1 : b[i - (ndim - b.size())];
        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("Incompatible shapes for broadcasting: " +
                                        format_shape(a) + " and " + format_shape(b));
        }
        out[i] = (da == 1) ? db : da;
    }
    return out;
}

namespace detail {
inline std::mt19937_64& thread_rng_ref() {
    static thread_local std::mt19937_64 rng{5489ULL};
    return rng;
}
}

inline void manual_seed(std::uint64_t seed) {
    detail::thread_rng_ref().seed(seed);
}

inline std::mt19937_64& default_rng() {
    return detail::thread_rng_ref();
}

}
