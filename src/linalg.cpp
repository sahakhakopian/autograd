#include "autograd/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "autograd/ops.hpp"

namespace autograd {

namespace {

void gemm_2d(const Scalar* A,
             const Scalar* B,
             Scalar* C,
             std::size_t M,
             std::size_t K,
             std::size_t N,
             bool trans_a = false,
             bool trans_b = false) {
    constexpr std::size_t kTile = 32;
    if (!trans_a && !trans_b) {
        for (std::size_t i0 = 0; i0 < M; i0 += kTile) {
            std::size_t i_max = std::min(i0 + kTile, M);
            for (std::size_t k0 = 0; k0 < K; k0 += kTile) {
                std::size_t k_max = std::min(k0 + kTile, K);
                for (std::size_t j0 = 0; j0 < N; j0 += kTile) {
                    std::size_t j_max = std::min(j0 + kTile, N);
                    for (std::size_t i = i0; i < i_max; ++i) {
                        Scalar* c_row = C + i * N;
                        const Scalar* a_row = A + i * K;
                        for (std::size_t k = k0; k < k_max; ++k) {
                            Scalar a_ik = a_row[k];
                            const Scalar* b_row = B + k * N;
                            for (std::size_t j = j0; j < j_max; ++j) {
                                c_row[j] += a_ik * b_row[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (trans_a && !trans_b) {
        for (std::size_t k0 = 0; k0 < K; k0 += kTile) {
            std::size_t k_max = std::min(k0 + kTile, K);
            for (std::size_t i0 = 0; i0 < M; i0 += kTile) {
                std::size_t i_max = std::min(i0 + kTile, M);
                for (std::size_t j0 = 0; j0 < N; j0 += kTile) {
                    std::size_t j_max = std::min(j0 + kTile, N);
                    for (std::size_t k = k0; k < k_max; ++k) {
                        const Scalar* a_row = A + k * M;
                        const Scalar* b_row = B + k * N;
                        for (std::size_t i = i0; i < i_max; ++i) {
                            Scalar a_ki = a_row[i];
                            Scalar* c_row = C + i * N;
                            for (std::size_t j = j0; j < j_max; ++j) {
                                c_row[j] += a_ki * b_row[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (!trans_a && trans_b) {
        for (std::size_t i0 = 0; i0 < M; i0 += kTile) {
            std::size_t i_max = std::min(i0 + kTile, M);
            for (std::size_t j0 = 0; j0 < N; j0 += kTile) {
                std::size_t j_max = std::min(j0 + kTile, N);
                for (std::size_t k0 = 0; k0 < K; k0 += kTile) {
                    std::size_t k_max = std::min(k0 + kTile, K);
                    for (std::size_t i = i0; i < i_max; ++i) {
                        const Scalar* a_row = A + i * K;
                        Scalar* c_row = C + i * N;
                        for (std::size_t j = j0; j < j_max; ++j) {
                            const Scalar* b_row = B + j * K;
                            Scalar acc = 0.0;
                            for (std::size_t k = k0; k < k_max; ++k) {
                                acc += a_row[k] * b_row[k];
                            }
                            c_row[j] += acc;
                        }
                    }
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                Scalar acc = 0.0;
                const Scalar* b_row = B + j * K;
                for (std::size_t k = 0; k < K; ++k) {
                    acc += A[k * M + i] * b_row[k];
                }
                C[i * N + j] += acc;
            }
        }
    }
}

void attach_linalg_node(Tensor& out,
                        const std::shared_ptr<Node>& node,
                        bool any_requires_grad) {
    if (GradMode::is_enabled() && any_requires_grad) {
        out.impl()->requires_grad_ = true;
        out.impl()->grad_fn_ = node;
    }
}

Tensor matmul_forward_raw(const Tensor& a, const Tensor& b) {
    if (a.ndim() == 0 || b.ndim() == 0) {
        throw std::invalid_argument("matmul does not support 0-D scalars");
    }

    if (a.ndim() == 1 && b.ndim() == 1) {
        if (a.size(0) != b.size(0)) {
            throw std::invalid_argument("dot/matmul 1D size mismatch: " +
                                        std::to_string(a.size(0)) + " vs " +
                                        std::to_string(b.size(0)));
        }
        Tensor ac = a.contiguous();
        Tensor bc = b.contiguous();
        const Scalar* pa = ac.data();
        const Scalar* pb = bc.data();
        Scalar acc = 0.0;
        std::size_t n = ac.numel();
        for (std::size_t i = 0; i < n; ++i) {
            acc += pa[i] * pb[i];
        }
        return Tensor::scalar(acc, false);
    }

    bool a_prepended = (a.ndim() == 1);
    bool b_appended = (b.ndim() == 1);

    Shape a_eff = a_prepended ? Shape{1, a.size(0)} : a.shape();
    Shape b_eff = b_appended ? Shape{b.size(0), 1} : b.shape();

    std::size_t M = a_eff[a_eff.size() - 2];
    std::size_t K1 = a_eff[a_eff.size() - 1];
    std::size_t K2 = b_eff[b_eff.size() - 2];
    std::size_t N = b_eff[b_eff.size() - 1];

    if (K1 != K2) {
        throw std::invalid_argument("matmul shape mismatch: " + format_shape(a.shape()) +
                                    " and " + format_shape(b.shape()));
    }

    Shape a_batch(a_eff.begin(), a_eff.end() - 2);
    Shape b_batch(b_eff.begin(), b_eff.end() - 2);
    Shape batch_shape = broadcast_shapes(a_batch, b_batch);

    Shape out_eff_shape = batch_shape;
    out_eff_shape.push_back(M);
    out_eff_shape.push_back(N);

    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    Tensor out = Tensor::zeros(out_eff_shape, false);

    std::size_t num_batches = compute_numel(batch_shape);
    std::size_t a_mat_elems = M * K1;
    std::size_t b_mat_elems = K2 * N;
    std::size_t out_mat_elems = M * N;

    if (num_batches == 1 && a_batch.empty() && b_batch.empty()) {
        gemm_2d(ac.data(), bc.data(), out.data(), M, K1, N, false, false);
    } else {
        std::size_t batch_ndim = batch_shape.size();
        Strides a_bstrides(batch_ndim, 0);
        Strides b_bstrides(batch_ndim, 0);

        Strides a_orig_bstrides(a_batch.size(), 1);
        for (std::size_t i = a_batch.size(); i > 0; --i) {
            if (i < a_batch.size()) {
                a_orig_bstrides[i - 1] =
                    a_orig_bstrides[i] * static_cast<std::ptrdiff_t>(a_batch[i]);
            }
        }
        Strides b_orig_bstrides(b_batch.size(), 1);
        for (std::size_t i = b_batch.size(); i > 0; --i) {
            if (i < b_batch.size()) {
                b_orig_bstrides[i - 1] =
                    b_orig_bstrides[i] * static_cast<std::ptrdiff_t>(b_batch[i]);
            }
        }

        std::size_t pad_a = batch_ndim - a_batch.size();
        for (std::size_t i = 0; i < a_batch.size(); ++i) {
            a_bstrides[pad_a + i] =
                (a_batch[i] == 1 && batch_shape[pad_a + i] > 1) ? 0 : a_orig_bstrides[i];
        }
        std::size_t pad_b = batch_ndim - b_batch.size();
        for (std::size_t i = 0; i < b_batch.size(); ++i) {
            b_bstrides[pad_b + i] =
                (b_batch[i] == 1 && batch_shape[pad_b + i] > 1) ? 0 : b_orig_bstrides[i];
        }

        const Scalar* a_ptr = ac.data();
        const Scalar* b_ptr = bc.data();
        Scalar* c_ptr = out.data();

        for (std::size_t bi = 0; bi < num_batches; ++bi) {
            std::size_t rem = bi;
            std::size_t a_bidx = 0;
            std::size_t b_bidx = 0;
            for (std::size_t d = batch_ndim; d > 0; --d) {
                std::size_t ax = d - 1;
                std::size_t coord = rem % batch_shape[ax];
                rem /= batch_shape[ax];
                a_bidx += coord * static_cast<std::size_t>(a_bstrides[ax]);
                b_bidx += coord * static_cast<std::size_t>(b_bstrides[ax]);
            }
            gemm_2d(a_ptr + a_bidx * a_mat_elems,
                    b_ptr + b_bidx * b_mat_elems,
                    c_ptr + bi * out_mat_elems,
                    M, K1, N, false, false);
        }
    }

    if (a_prepended && b_appended) {
        return out.reshape({});
    }
    if (a_prepended) {
        return squeeze(out, -2);
    }
    if (b_appended) {
        return squeeze(out, -1);
    }
    return out;
}

class MatmulNode : public Node {
public:
    MatmulNode(const Tensor& a, const Tensor& b) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();

        bool req_a = inputs_[0]->requires_grad();
        bool req_b = inputs_[1]->requires_grad();

        if (a.ndim() == 1 && b.ndim() == 1) {
            Scalar g = grad_output.item();
            Tensor ga = req_a ? mul(b, g) : Tensor();
            Tensor gb = req_b ? mul(a, g) : Tensor();
            return {ga, gb};
        }

        bool a_prepended = (a.ndim() == 1);
        bool b_appended = (b.ndim() == 1);

        Tensor a_eff = a_prepended ? unsqueeze(a, 0) : a;
        Tensor b_eff = b_appended ? unsqueeze(b, -1) : b;

        Tensor dC = grad_output;
        if (a_prepended) {
            dC = unsqueeze(dC, -2);
        }
        if (b_appended) {
            dC = unsqueeze(dC, -1);
        }

        Tensor ga;
        if (req_a) {
            Tensor b_t = transpose(b_eff, -2, -1);
            Tensor ga_eff = matmul_forward_raw(dC, b_t);
            ga_eff = unbroadcast(ga_eff, a_eff.shape());
            ga = a_prepended ? squeeze(ga_eff, 0) : ga_eff;
        }

        Tensor gb;
        if (req_b) {
            Tensor a_t = transpose(a_eff, -2, -1);
            Tensor gb_eff = matmul_forward_raw(a_t, dC);
            gb_eff = unbroadcast(gb_eff, b_eff.shape());
            gb = b_appended ? squeeze(gb_eff, -1) : gb_eff;
        }

        return {ga, gb};
    }

    std::string name() const override { return "MatmulBackward"; }
};

class DotNode : public Node {
public:
    DotNode(const Tensor& a, const Tensor& b) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();
        Scalar g = grad_output.item();
        Tensor ga = inputs_[0]->requires_grad() ? mul(b, g) : Tensor();
        Tensor gb = inputs_[1]->requires_grad() ? mul(a, g) : Tensor();
        return {ga, gb};
    }

    std::string name() const override { return "DotBackward"; }
};

class OuterNode : public Node {
public:
    OuterNode(const Tensor& a, const Tensor& b) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(b);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor b = saved_tensors_[1].unpack();
        Tensor ga = inputs_[0]->requires_grad() ? matmul_forward_raw(grad_output, b) : Tensor();
        Tensor gb = inputs_[1]->requires_grad()
                        ? matmul_forward_raw(transpose(grad_output, 0, 1), a)
                        : Tensor();
        return {ga, gb};
    }

    std::string name() const override { return "OuterBackward"; }
};

class TraceNode : public Node {
public:
    explicit TraceNode(const Tensor& a) : n_(a.size(0)) {
        inputs_.push_back(a.impl());
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        return {mul(Tensor::eye(n_, false), grad_output.item())};
    }

    std::string name() const override { return "TraceBackward"; }

private:
    std::size_t n_;
};

class DiagNode : public Node {
public:
    explicit DiagNode(const Tensor& x) : input_shape_(x.shape()) {
        inputs_.push_back(x.impl());
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        if (input_shape_.size() == 1) {
            std::size_t n = input_shape_[0];
            Tensor grad_in = detail::make_contiguous_tensor({n}, false);
            Scalar* dst = grad_in.data();
            for (std::size_t i = 0; i < n; ++i) {
                dst[i] = grad_output.at({i, i});
            }
            return {grad_in};
        }
        std::size_t m = input_shape_[0];
        std::size_t n = input_shape_[1];
        std::size_t k = std::min(m, n);
        Tensor grad_in = Tensor::zeros({m, n}, false);
        Scalar* dst = grad_in.data();
        for (std::size_t i = 0; i < k; ++i) {
            dst[i * n + i] = grad_output.at({i});
        }
        return {grad_in};
    }

    std::string name() const override { return "DiagBackward"; }

private:
    Shape input_shape_;
};

class NormNode : public Node {
public:
    NormNode(const Tensor& x, const Tensor& out) {
        inputs_.push_back(x.impl());
        save_for_backward(x);
        save_for_backward(out);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor x = saved_tensors_[0].unpack();
        Tensor out = saved_tensors_[1].unpack();
        Scalar nval = out.item();
        if (nval == 0.0) {
            return {Tensor::zeros(x.shape(), false)};
        }
        return {mul(x, grad_output.item() / nval)};
    }

    std::string name() const override { return "NormBackward"; }
};

Tensor lu_solve_raw(const Tensor& a, const Tensor& b, bool trans_a = false) {
    if (a.ndim() != 2 || a.size(0) != a.size(1)) {
        throw std::invalid_argument("solve: A must be a square 2-D matrix, got " +
                                    format_shape(a.shape()));
    }
    std::size_t n = a.size(0);
    bool b_is_1d = (b.ndim() == 1);
    if (!b_is_1d && b.ndim() != 2) {
        throw std::invalid_argument("solve: B must be 1-D or 2-D, got " +
                                    format_shape(b.shape()));
    }
    if (b.size(0) != n) {
        throw std::invalid_argument("solve: B row count " + std::to_string(b.size(0)) +
                                    " does not match A size " + std::to_string(n));
    }
    std::size_t k = b_is_1d ? 1 : b.size(1);

    std::vector<Scalar> lu(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            lu[i * n + j] = trans_a ? a.at({j, i}) : a.at({i, j});
        }
    }

    std::vector<Scalar> rhs(n * k);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            rhs[i * k + j] = b_is_1d ? b.at({i}) : b.at({i, j});
        }
    }

    std::vector<std::size_t> piv(n);
    for (std::size_t i = 0; i < n; ++i) {
        piv[i] = i;
    }

    for (std::size_t col = 0; col < n; ++col) {
        std::size_t best_row = col;
        Scalar best_abs = std::abs(lu[col * n + col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            Scalar v = std::abs(lu[r * n + col]);
            if (v > best_abs) {
                best_abs = v;
                best_row = r;
            }
        }
        if (best_abs < 1e-12) {
            throw std::runtime_error("solve/inv: matrix is singular or nearly singular");
        }
        if (best_row != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(lu[col * n + j], lu[best_row * n + j]);
            }
            for (std::size_t j = 0; j < k; ++j) {
                std::swap(rhs[col * k + j], rhs[best_row * k + j]);
            }
            std::swap(piv[col], piv[best_row]);
        }

        Scalar diag_val = lu[col * n + col];
        for (std::size_t r = col + 1; r < n; ++r) {
            Scalar factor = lu[r * n + col] / diag_val;
            lu[r * n + col] = factor;
            for (std::size_t j = col + 1; j < n; ++j) {
                lu[r * n + j] -= factor * lu[col * n + j];
            }
            for (std::size_t j = 0; j < k; ++j) {
                rhs[r * k + j] -= factor * rhs[col * k + j];
            }
        }
    }

    for (std::size_t idx = n; idx > 0; --idx) {
        std::size_t r = idx - 1;
        Scalar diag_val = lu[r * n + r];
        for (std::size_t j = 0; j < k; ++j) {
            Scalar acc = rhs[r * k + j];
            for (std::size_t c = r + 1; c < n; ++c) {
                acc -= lu[r * n + c] * rhs[c * k + j];
            }
            rhs[r * k + j] = acc / diag_val;
        }
    }

    Shape out_shape = b_is_1d ? Shape{n} : Shape{n, k};
    return Tensor::from_data(rhs, out_shape, false);
}

class SolveNode : public Node {
public:
    SolveNode(const Tensor& a, const Tensor& b, const Tensor& x, bool b_is_1d)
        : b_is_1d_(b_is_1d) {
        inputs_.push_back(a.impl());
        inputs_.push_back(b.impl());
        save_for_backward(a);
        save_for_backward(x);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor a = saved_tensors_[0].unpack();
        Tensor x = saved_tensors_[1].unpack();

        Tensor db = lu_solve_raw(a, grad_output, true);
        Tensor da;
        if (inputs_[0]->requires_grad()) {
            if (b_is_1d_) {
                da = neg(outer(db, x));
            } else {
                da = neg(matmul_forward_raw(db, transpose(x, 0, 1)));
            }
        }
        return {da, inputs_[1]->requires_grad() ? db : Tensor()};
    }

    std::string name() const override { return "SolveBackward"; }

private:
    bool b_is_1d_;
};

class InvNode : public Node {
public:
    InvNode(const Tensor& a, const Tensor& y) {
        inputs_.push_back(a.impl());
        save_for_backward(y);
    }

    std::vector<Tensor> backward(const Tensor& grad_output) override {
        Tensor y = saved_tensors_[0].unpack();
        Tensor y_t = transpose(y, 0, 1);
        Tensor tmp = matmul_forward_raw(y_t, grad_output);
        Tensor da = neg(matmul_forward_raw(tmp, y_t));
        return {da};
    }

    std::string name() const override { return "InvBackward"; }
};

}

Tensor matmul(const Tensor& a, const Tensor& b) {
    Tensor out = matmul_forward_raw(a, b);
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_linalg_node(out, std::make_shared<MatmulNode>(a, b), true);
    }
    return out;
}

Tensor bmm(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 3 || b.ndim() != 3) {
        throw std::invalid_argument("bmm requires 3-D tensors, got " +
                                    format_shape(a.shape()) + " and " +
                                    format_shape(b.shape()));
    }
    if (a.size(0) != b.size(0) || a.size(2) != b.size(1)) {
        throw std::invalid_argument("bmm shape mismatch: " + format_shape(a.shape()) +
                                    " and " + format_shape(b.shape()));
    }
    return matmul(a, b);
}

Tensor dot(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 1 || b.ndim() != 1) {
        throw std::invalid_argument("dot requires 1-D tensors, got " +
                                    format_shape(a.shape()) + " and " +
                                    format_shape(b.shape()));
    }
    if (a.size(0) != b.size(0)) {
        throw std::invalid_argument("dot size mismatch: " + std::to_string(a.size(0)) +
                                    " vs " + std::to_string(b.size(0)));
    }
    Tensor out = matmul_forward_raw(a, b);
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_linalg_node(out, std::make_shared<DotNode>(a, b), true);
    }
    return out;
}

Tensor outer(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 1 || b.ndim() != 1) {
        throw std::invalid_argument("outer requires 1-D tensors, got " +
                                    format_shape(a.shape()) + " and " +
                                    format_shape(b.shape()));
    }
    std::size_t M = a.size(0);
    std::size_t N = b.size(0);
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    Tensor out = detail::make_contiguous_tensor({M, N}, false);
    const Scalar* pa = ac.data();
    const Scalar* pb = bc.data();
    Scalar* dst = out.data();
    for (std::size_t i = 0; i < M; ++i) {
        Scalar ai = pa[i];
        Scalar* row = dst + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            row[j] = ai * pb[j];
        }
    }
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_linalg_node(out, std::make_shared<OuterNode>(a, b), true);
    }
    return out;
}

Tensor trace(const Tensor& a) {
    if (a.ndim() != 2 || a.size(0) != a.size(1)) {
        throw std::invalid_argument("trace requires a square 2-D tensor, got " +
                                    format_shape(a.shape()));
    }
    std::size_t n = a.size(0);
    Scalar acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a.at({i, i});
    }
    Tensor out = Tensor::scalar(acc, false);
    if (GradMode::is_enabled() && a.requires_grad()) {
        attach_linalg_node(out, std::make_shared<TraceNode>(a), true);
    }
    return out;
}

Tensor diag(const Tensor& x) {
    if (x.ndim() == 1) {
        std::size_t n = x.size(0);
        Tensor out = Tensor::zeros({n, n}, false);
        Scalar* dst = out.data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i * n + i] = x.at({i});
        }
        if (GradMode::is_enabled() && x.requires_grad()) {
            attach_linalg_node(out, std::make_shared<DiagNode>(x), true);
        }
        return out;
    }
    if (x.ndim() == 2) {
        std::size_t k = std::min(x.size(0), x.size(1));
        Tensor out = detail::make_contiguous_tensor({k}, false);
        Scalar* dst = out.data();
        for (std::size_t i = 0; i < k; ++i) {
            dst[i] = x.at({i, i});
        }
        if (GradMode::is_enabled() && x.requires_grad()) {
            attach_linalg_node(out, std::make_shared<DiagNode>(x), true);
        }
        return out;
    }
    throw std::invalid_argument("diag requires a 1-D or 2-D tensor, got " +
                                format_shape(x.shape()));
}

Tensor norm(const Tensor& x, Scalar eps) {
    Scalar sq_sum = 0.0;
    std::size_t n = x.numel();
    if (x.is_contiguous()) {
        const Scalar* ptr = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            sq_sum += ptr[i] * ptr[i];
        }
    } else {
        const Scalar* base = x.storage()->data();
        const auto& sh = x.shape();
        const auto& st = x.strides();
        std::size_t off = x.offset();
        for (std::size_t i = 0; i < n; ++i) {
            Scalar v = base[detail::flat_to_offset(i, sh, st, off)];
            sq_sum += v * v;
        }
    }
    Tensor out = Tensor::scalar(std::sqrt(sq_sum + eps), false);
    if (GradMode::is_enabled() && x.requires_grad()) {
        attach_linalg_node(out, std::make_shared<NormNode>(x, out), true);
    }
    return out;
}

Tensor solve(const Tensor& a, const Tensor& b) {
    Tensor out = lu_solve_raw(a, b, false);
    if (GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())) {
        attach_linalg_node(
            out, std::make_shared<SolveNode>(a, b, out, b.ndim() == 1), true);
    }
    return out;
}

Tensor inv(const Tensor& a) {
    if (a.ndim() != 2 || a.size(0) != a.size(1)) {
        throw std::invalid_argument("inv requires a square 2-D matrix, got " +
                                    format_shape(a.shape()));
    }
    Tensor eye_n = Tensor::eye(a.size(0), false);
    Tensor out = lu_solve_raw(a, eye_n, false);
    if (GradMode::is_enabled() && a.requires_grad()) {
        attach_linalg_node(out, std::make_shared<InvNode>(a, out), true);
    }
    return out;
}

}
