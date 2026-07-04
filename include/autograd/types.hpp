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

}
