#pragma once
#include "dispatch.h"
#include "structured_abi.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace nse {

__extension__ using i128 = __int128;

struct StructuredGemmStats {
    uint64_t dense_macs = 0;
    uint64_t factor_proj_macs = 0;   // V^T * X
    uint64_t factor_recon_macs = 0;  // U * Z
    uint64_t sparse_macs = 0;        // R * X or SparseCSR * X
    uint64_t dict_macs = 0;          // unique_rows * cols * K
    uint64_t direct_work_units = 0;  // Direct coordinate route
    uint64_t effective_macs() const noexcept {
        return factor_proj_macs + factor_recon_macs + sparse_macs + dict_macs;
    }
};

namespace struct_detail {

inline uint64_t checked_mul64(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::overflow_error("structured compute size overflow");
    return a * b;
}

inline uint64_t checked_add64(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("structured compute size overflow");
    return a + b;
}

inline int8_t to_i8(uint8_t b) noexcept {
    return static_cast<int8_t>(b < 128 ? int(b) : int(b) - 256);
}

inline uint8_t from_i8(int32_t v) noexcept {
    return static_cast<uint8_t>(v & 0xff);
}

inline i128 abs128(i128 v) noexcept {
    return v < 0 ? -v : v;
}

inline i128 gcd128(i128 a, i128 b) noexcept {
    a = abs128(a);
    b = abs128(b);
    while (b != 0) {
        i128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline int64_t gcd64(int64_t a, int64_t b) noexcept {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Exact integer determinant of k x k matrix via Bareiss algorithm in __int128.
// Returns false on overflow (magnitude > 2^100) so callers can safely abort.
inline bool bareiss_det(std::vector<std::vector<i128>> m, i128& out) {
    const size_t k = m.size();
    if (k == 0) { out = 1; return true; }
    if (k == 1) { out = m[0][0]; return true; }
    const i128 limit = i128(1) << 100;
    i128 prev = 1;
    int sign = 1;
    for (size_t p = 0; p < k; ++p) {
        if (m[p][p] == 0) {
            size_t swap_row = k;
            for (size_t s = p + 1; s < k; ++s) {
                if (m[s][p] != 0) { swap_row = s; break; }
            }
            if (swap_row == k) { out = 0; return true; }
            std::swap(m[p], m[swap_row]);
            sign = -sign;
        }
        const i128 pivot = m[p][p];
        for (size_t i = p + 1; i < k; ++i) {
            for (size_t j = p + 1; j < k; ++j) {
                if (abs128(pivot) > (i128(1) << 56) || abs128(m[i][j]) > (i128(1) << 56) ||
                    abs128(m[i][p]) > (i128(1) << 56) || abs128(m[p][j]) > (i128(1) << 56)) {
                    return false;
                }
                const i128 num = pivot * m[i][j] - m[i][p] * m[p][j];
                m[i][j] = num / prev;
                if (abs128(m[i][j]) > limit) return false;
            }
        }
        prev = pivot;
    }
    out = sign < 0 ? -m[k - 1][k - 1] : m[k - 1][k - 1];
    return true;
}

// Verify Theorem 2 worst-case int64 overflow bound:
// r * U_max * V_max * 128 * N <= 2^62.
inline bool check_lowrank_overflow_safe(uint32_t rank, uint32_t cols, uint64_t u_max, uint64_t v_max) noexcept {
    if (!rank || !cols) return false;
    i128 bound = i128(rank) * i128(u_max) * i128(v_max);
    if (bound > (i128(1) << 62)) return false;
    bound *= i128(128) * i128(cols);
    return bound <= (i128(1) << 62);
}

} // namespace struct_detail

// ============================================================================
// 1. Exact Sparse CSR Matrix (Lossless INT8 storage + Direct INT64 GEMM)
// ============================================================================
class SparseCsrMatrix {
    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    bool col_u16_ = true;
    std::vector<uint32_t> row_ptr_;
    std::vector<uint32_t> col_idx_;
    std::vector<int8_t> values_;

public:
    SparseCsrMatrix() = default;

    static SparseCsrMatrix encode(const uint8_t* data, uint32_t rows, uint32_t cols) {
        if (!rows || !cols) throw std::invalid_argument("SparseCsrMatrix: zero dimension");
        (void)struct_detail::checked_mul64(rows, cols);
        SparseCsrMatrix out;
        out.rows_ = rows;
        out.cols_ = cols;
        out.col_u16_ = (cols <= 65536u);
        out.row_ptr_.resize(size_t(rows) + 1, 0);
        uint64_t nnz = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* row = data + size_t(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                if (row[c] != 0) ++nnz;
            }
            if (nnz > UINT32_MAX) throw std::overflow_error("SparseCsrMatrix: nnz exceeds uint32_t");
            out.row_ptr_[size_t(r) + 1] = uint32_t(nnz);
        }
        out.col_idx_.reserve(size_t(nnz));
        out.values_.reserve(size_t(nnz));
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* row = data + size_t(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                if (row[c] != 0) {
                    out.col_idx_.push_back(c);
                    out.values_.push_back(struct_detail::to_i8(row[c]));
                }
            }
        }
        return out;
    }

    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint32_t nnz() const noexcept { return uint32_t(values_.size()); }
    bool uses_u16_cols() const noexcept { return col_u16_; }

    uint64_t payload_bytes() const {
        const uint64_t rp = struct_detail::checked_mul64(uint64_t(rows_) + 1, 4);
        const uint64_t ci = struct_detail::checked_mul64(values_.size(), col_u16_ ? 2 : 4);
        const uint64_t vl = values_.size();
        return struct_detail::checked_add64(struct_detail::checked_add64(rp, ci), vl);
    }

    uint64_t serialized_bytes() const {
        return struct_detail::checked_add64(kStructuredHeaderBytes, payload_bytes());
    }

    SparseCsrDescriptor descriptor() const noexcept {
        const uint64_t rp_bytes = (uint64_t(rows_) + 1) * 4;
        const uint64_t ci_bytes = uint64_t(values_.size()) * (col_u16_ ? 2 : 4);
        return SparseCsrDescriptor{
            kStructuredHeaderBytes,
            kStructuredHeaderBytes + rp_bytes,
            kStructuredHeaderBytes + rp_bytes + ci_bytes,
            rows_,
            uint32_t(values_.size())
        };
    }

    std::vector<uint8_t> reconstruct() const {
        if (!rows_ || !cols_) throw std::invalid_argument("SparseCsrMatrix: empty");
        const uint64_t total = struct_detail::checked_mul64(rows_, cols_);
        std::vector<uint8_t> out(size_t(total), 0);
        for (uint32_t r = 0; r < rows_; ++r) {
            uint8_t* dst = out.data() + size_t(r) * cols_;
            for (uint32_t p = row_ptr_[r]; p < row_ptr_[size_t(r) + 1]; ++p) {
                dst[col_idx_[p]] = struct_detail::from_i8(values_[p]);
            }
        }
        return out;
    }

    // Exact signed INT8 x INT8 -> INT64 batched GEMM: Y(M x K) = A(M x N) * X(N x K).
    // X is row-major N x K.
    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("SparseCsrMatrix::gemm invalid shape");
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) {
            *stats = StructuredGemmStats{};
            stats->dense_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
            stats->sparse_macs = struct_detail::checked_mul64(values_.size(), k_cols);
        }
        if (k_cols == 1) {
            for (uint32_t r = 0; r < rows_; ++r) {
                int64_t acc = 0;
                const uint32_t begin = row_ptr_[r], end = row_ptr_[size_t(r) + 1];
                for (uint32_t p = begin; p < end; ++p) {
                    acc += int64_t(values_[p]) * int64_t(struct_detail::to_i8(x[col_idx_[p]]));
                }
                y[r] = acc;
            }
        } else {
            for (uint32_t r = 0; r < rows_; ++r) {
                int64_t* yr = y.data() + size_t(r) * k_cols;
                const uint32_t begin = row_ptr_[r], end = row_ptr_[size_t(r) + 1];
                for (uint32_t p = begin; p < end; ++p) {
                    const int64_t a_val = values_[p];
                    const uint8_t* xr = x + size_t(col_idx_[p]) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) {
                        yr[k] += a_val * int64_t(struct_detail::to_i8(xr[k]));
                    }
                }
            }
        }
        return y;
    }

    std::vector<uint8_t> serialize() const {
        if (!rows_ || !cols_) throw std::invalid_argument("SparseCsrMatrix::serialize empty");
        std::vector<uint8_t> payload;
        payload.reserve(size_t(payload_bytes()));
        for (uint32_t v : row_ptr_) abi_detail::put_u32(payload, v);
        if (col_u16_) {
            for (uint32_t c : col_idx_) abi_detail::put_u16(payload, uint16_t(c));
        } else {
            for (uint32_t c : col_idx_) abi_detail::put_u32(payload, c);
        }
        for (int8_t v : values_) payload.push_back(struct_detail::from_i8(v));

        StructuredBlobHeader h{};
        h.kind = uint8_t(StructuredKind::SparseCSR);
        h.flags = col_u16_ ? uint8_t(kFlagColIdxU16) : 0u;
        h.rows = rows_;
        h.cols = cols_;
        h.rank = 0;
        h.nnz = uint32_t(values_.size());
        h.denominator = 1;
        h.payload_bytes = payload.size();
        h.payload_crc32 = crc32(payload.data(), payload.size());

        std::vector<uint8_t> blob = abi_detail::encode_header(h);
        blob.insert(blob.end(), payload.begin(), payload.end());
        return blob;
    }

    static SparseCsrMatrix deserialize(const uint8_t* data, size_t size) {
        const StructuredBlobHeader h = abi_detail::decode_and_verify_header(data, size);
        if (h.kind != uint8_t(StructuredKind::SparseCSR)) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize kind mismatch");
        }
        if (h.rank != 0 || h.denominator != 1) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize invalid metadata");
        }
        const bool u16 = (h.flags & kFlagColIdxU16) != 0;
        if (u16 && h.cols > 65536u) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize u16 flag with cols > 65536");
        }
        if ((h.flags & ~uint8_t(kFlagColIdxU16)) != 0) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize unexpected flags");
        }
        const uint64_t logical = struct_detail::checked_mul64(h.rows, h.cols);
        if (h.nnz > logical) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize nnz exceeds matrix size");
        }
        const uint64_t rp_bytes = struct_detail::checked_mul64(uint64_t(h.rows) + 1, 4);
        const uint64_t ci_bytes = struct_detail::checked_mul64(h.nnz, u16 ? 2 : 4);
        const uint64_t expected_payload = struct_detail::checked_add64(
            struct_detail::checked_add64(rp_bytes, ci_bytes), h.nnz);
        if (h.payload_bytes != expected_payload) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize payload size mismatch");
        }

        SparseCsrMatrix out;
        out.rows_ = h.rows;
        out.cols_ = h.cols;
        out.col_u16_ = u16;
        out.row_ptr_.resize(size_t(h.rows) + 1);
        out.col_idx_.resize(h.nnz);
        out.values_.resize(h.nnz);

        const uint8_t* p = data + kStructuredHeaderBytes;
        for (size_t i = 0; i < out.row_ptr_.size(); ++i, p += 4) {
            out.row_ptr_[i] = abi_detail::get_u32(p);
        }
        if (out.row_ptr_[0] != 0 || out.row_ptr_[h.rows] != h.nnz) {
            throw std::invalid_argument("SparseCsrMatrix::deserialize invalid row_ptr endpoints");
        }
        for (uint32_t r = 0; r < h.rows; ++r) {
            if (out.row_ptr_[r] > out.row_ptr_[size_t(r) + 1]) {
                throw std::invalid_argument("SparseCsrMatrix::deserialize non-monotonic row_ptr");
            }
        }
        if (u16) {
            for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                out.col_idx_[i] = abi_detail::get_u16(p);
                if (out.col_idx_[i] >= h.cols) throw std::invalid_argument("SparseCsrMatrix::deserialize col out of bounds");
            }
        } else {
            for (uint32_t i = 0; i < h.nnz; ++i, p += 4) {
                out.col_idx_[i] = abi_detail::get_u32(p);
                if (out.col_idx_[i] >= h.cols) throw std::invalid_argument("SparseCsrMatrix::deserialize col out of bounds");
            }
        }
        for (uint32_t i = 0; i < h.nnz; ++i, ++p) {
            out.values_[i] = struct_detail::to_i8(*p);
        }
        for (uint32_t r = 0; r < h.rows; ++r) {
            const uint32_t begin = out.row_ptr_[r], end = out.row_ptr_[size_t(r) + 1];
            for (uint32_t i = begin + 1; i < end; ++i) {
                if (out.col_idx_[i] <= out.col_idx_[i - 1]) {
                    throw std::invalid_argument("SparseCsrMatrix::deserialize unsorted or duplicate column index");
                }
            }
        }
        return out;
    }
};

// ============================================================================
// 2. Exact Integer Low-Rank + Sparse Residual Matrix
//    A = (1 / D) * U * V^T + R, where D | (U * V^T)_{i,j} for all (i,j).
//    Exact Direct GEMM: Y = (U * (V^T * X)) / D + R * X.
// ============================================================================
class ExactLowRankMatrix {
    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    uint32_t rank_ = 0;
    int64_t denominator_ = 1;
    uint8_t u_bytes_ = 4; // 1, 2, or 4
    uint8_t v_bytes_ = 2; // 1 or 2
    bool col_u16_ = true;

    std::vector<int32_t> u_; // rows_ * rank_ (row-major)
    std::vector<int16_t> v_; // cols_ * rank_ (row-major: V_{j, t} at j*rank_ + t)
    std::vector<uint32_t> res_row_ptr_;
    std::vector<uint32_t> res_col_idx_;
    std::vector<int16_t> res_values_;

    void update_element_widths() {
        int32_t u_max = 0;
        for (int32_t x : u_) {
            int64_t a = x < 0 ? -int64_t(x) : int64_t(x);
            if (a > u_max) u_max = int32_t(std::min<int64_t>(a, INT32_MAX));
        }
        u_bytes_ = (u_max <= 127) ? 1 : ((u_max <= 32767) ? 2 : 4);

        int32_t v_max = 0;
        for (int16_t x : v_) {
            int32_t a = x < 0 ? -int32_t(x) : int32_t(x);
            if (a > v_max) v_max = a;
        }
        v_bytes_ = (v_max <= 127) ? 1 : 2;
        col_u16_ = (cols_ <= 65536u);
    }

    // Method A: Exact Integer Pivot Skeleton (CUR) via Bareiss __int128 adjugate.
    // Fits exact integer skeleton on `basis_data`, then computes exact lossless residual
    // against `true_data` (allowing clean-subspace fitting even when `true_data` has outliers).
    static bool try_exact_skeleton(const uint8_t* basis_data, const uint8_t* true_data,
                                   uint32_t rows, uint32_t cols,
                                   uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0) return false;

        std::vector<double> work(size_t(rows) * cols);
        for (size_t i = 0; i < work.size(); ++i) work[i] = double(struct_detail::to_i8(basis_data[i]));

        std::vector<uint32_t> P, Q;
        P.reserve(r_cap);
        Q.reserve(r_cap);

        for (uint32_t step = 0; step < r_cap; ++step) {
            double best = 0.0;
            uint32_t best_r = 0, best_c = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                const double* wr = work.data() + size_t(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    const double av = std::abs(wr[c]);
                    if (av > best) { best = av; best_r = r; best_c = c; }
                }
            }
            if (best < 0.5) break;
            P.push_back(best_r);
            Q.push_back(best_c);

            const double piv = work[size_t(best_r) * cols + best_c];
            std::vector<double> col_vec(rows);
            for (uint32_t r = 0; r < rows; ++r) col_vec[r] = work[size_t(r) * cols + best_c] / piv;
            std::vector<double> row_vec(cols);
            for (uint32_t c = 0; c < cols; ++c) row_vec[c] = work[size_t(best_r) * cols + c];
            for (uint32_t r = 0; r < rows; ++r) {
                const double factor = col_vec[r];
                if (factor == 0.0) continue;
                double* wr = work.data() + size_t(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) wr[c] -= factor * row_vec[c];
            }
        }

        const uint32_t r = uint32_t(P.size());
        if (r == 0) return false;

        std::vector<std::vector<i128>> W(r, std::vector<i128>(r, 0));
        for (uint32_t a = 0; a < r; ++a) {
            for (uint32_t b = 0; b < r; ++b) {
                W[a][b] = i128(struct_detail::to_i8(basis_data[size_t(P[a]) * cols + Q[b]]));
            }
        }
        i128 detW = 0;
        if (!struct_detail::bareiss_det(W, detW) || detW == 0) return false;

        std::vector<std::vector<i128>> adj(r, std::vector<i128>(r, 0));
        if (r == 1) {
            adj[0][0] = 1;
        } else {
            std::vector<std::vector<i128>> minor(r - 1, std::vector<i128>(r - 1, 0));
            for (uint32_t a = 0; a < r; ++a) {
                for (uint32_t b = 0; b < r; ++b) {
                    uint32_t mr = 0;
                    for (uint32_t i = 0; i < r; ++i) {
                        if (i == b) continue;
                        uint32_t mc = 0;
                        for (uint32_t j = 0; j < r; ++j) {
                            if (j == a) continue;
                            minor[mr][mc++] = W[i][j];
                        }
                        ++mr;
                    }
                    i128 md = 0;
                    if (!struct_detail::bareiss_det(minor, md)) return false;
                    adj[a][b] = ((a + b) & 1u) ? -md : md;
                }
            }
        }

        if (detW < 0) {
            detW = -detW;
            for (auto& row_adj : adj) for (auto& x : row_adj) x = -x;
        }

        std::vector<i128> u_tilde(size_t(rows) * r, 0);
        i128 g = detW;
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t t = 0; t < r; ++t) {
                i128 acc = 0;
                for (uint32_t b = 0; b < r; ++b) {
                    acc += i128(struct_detail::to_i8(basis_data[size_t(i) * cols + Q[b]])) * adj[b][t];
                }
                u_tilde[size_t(i) * r + t] = acc;
                if (acc != 0) g = struct_detail::gcd128(g, acc);
            }
        }
        if (g <= 0) return false;

        const i128 denom128 = detW / g;
        if (denom128 <= 0 || denom128 > (i128(1) << 30)) return false;
        const int64_t denom = int64_t(denom128);

        std::vector<int32_t> U(size_t(rows) * r);
        uint64_t u_max = 0;
        for (size_t idx = 0; idx < U.size(); ++idx) {
            const i128 val = u_tilde[idx] / g;
            if (val < -i128(INT32_MAX) || val > i128(INT32_MAX)) return false;
            U[idx] = int32_t(val);
            const uint64_t av = uint64_t(val < 0 ? -val : val);
            if (av > u_max) u_max = av;
        }

        std::vector<int16_t> V(size_t(cols) * r);
        uint64_t v_max = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t t = 0; t < r; ++t) {
                const int16_t vv = struct_detail::to_i8(basis_data[size_t(P[t]) * cols + j]);
                V[size_t(j) * r + t] = vv;
                const uint64_t av = uint64_t(vv < 0 ? -vv : vv);
                if (av > v_max) v_max = av;
            }
        }

        // Theorem 2: Verify strict int64 overflow safety
        if (!struct_detail::check_lowrank_overflow_safe(r, cols, u_max, v_max)) return false;

        // Theorem 1: Verify exact divisibility by D for ALL (i, j) and build exact residual against true_data
        std::vector<uint32_t> r_ptr(size_t(rows) + 1, 0);
        std::vector<uint32_t> r_col;
        std::vector<int16_t> r_val;
        const uint64_t max_allowed_res = (uint64_t(rows) * cols) / 2;
        for (uint32_t i = 0; i < rows; ++i) {
            const int32_t* ui = U.data() + size_t(i) * r;
            const uint8_t* ai = true_data + size_t(i) * cols;
            for (uint32_t j = 0; j < cols; ++j) {
                const int16_t* vj = V.data() + size_t(j) * r;
                i128 prod = 0;
                for (uint32_t t = 0; t < r; ++t) prod += i128(ui[t]) * i128(vj[t]);
                if (denom > 1 && (prod % denom) != 0) return false;
                const i128 pred = prod / denom;
                const i128 diff = i128(struct_detail::to_i8(ai[j])) - pred;
                if (diff != 0) {
                    if (diff < -32767 || diff > 32767) return false;
                    if (r_col.size() >= max_allowed_res) return false;
                    r_col.push_back(j);
                    r_val.push_back(int16_t(diff));
                }
            }
            r_ptr[size_t(i) + 1] = uint32_t(r_col.size());
        }

        out.rows_ = rows;
        out.cols_ = cols;
        out.rank_ = r;
        out.denominator_ = denom;
        out.u_ = std::move(U);
        out.v_ = std::move(V);
        out.res_row_ptr_ = std::move(r_ptr);
        out.res_col_idx_ = std::move(r_col);
        out.res_values_ = std::move(r_val);
        out.update_element_widths();
        return true;
    }

    // Method B: Deterministic RPCA Alternating-Projection + Exact Integer Skeleton.
    static bool try_rpca_skeleton(const uint8_t* data, uint32_t rows, uint32_t cols,
                                  uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0 || rows < 4 || cols < 4) return false;

        const size_t mn = size_t(rows) * cols;
        std::vector<double> A(mn);
        for (size_t i = 0; i < mn; ++i) A[i] = double(struct_detail::to_i8(data[i]));

        auto project_rank_r = [&](const std::vector<double>& M, uint32_t r, std::vector<double>& out_L) {
            std::vector<double> Q(size_t(cols) * r, 0.0);
            for (uint32_t t = 0; t < r; ++t) {
                for (uint32_t j = 0; j < cols; ++j) {
                    Q[size_t(j) * r + t] = std::cos(3.14159265358979323846 * (double(j) + 0.5) * double(t + 1) / double(cols));
                }
            }
            auto orthonormalize = [&](std::vector<double>& B, uint32_t n_rows) {
                for (uint32_t t = 0; t < r; ++t) {
                    for (uint32_t prev = 0; prev < t; ++prev) {
                        double dot = 0.0;
                        for (uint32_t i = 0; i < n_rows; ++i) dot += B[size_t(i) * r + t] * B[size_t(i) * r + prev];
                        for (uint32_t i = 0; i < n_rows; ++i) B[size_t(i) * r + t] -= dot * B[size_t(i) * r + prev];
                    }
                    double nrm = 0.0;
                    for (uint32_t i = 0; i < n_rows; ++i) nrm += B[size_t(i) * r + t] * B[size_t(i) * r + t];
                    nrm = std::sqrt(nrm);
                    if (nrm > 1e-12) {
                        for (uint32_t i = 0; i < n_rows; ++i) B[size_t(i) * r + t] /= nrm;
                    }
                }
            };
            orthonormalize(Q, cols);

            std::vector<double> Y(size_t(rows) * r, 0.0);
            for (int iter = 0; iter < 5; ++iter) {
                std::fill(Y.begin(), Y.end(), 0.0);
                for (uint32_t i = 0; i < rows; ++i) {
                    const double* mi = M.data() + size_t(i) * cols;
                    double* yi = Y.data() + size_t(i) * r;
                    for (uint32_t j = 0; j < cols; ++j) {
                        const double mij = mi[j];
                        if (mij == 0.0) continue;
                        const double* qj = Q.data() + size_t(j) * r;
                        for (uint32_t t = 0; t < r; ++t) yi[t] += mij * qj[t];
                    }
                }
                orthonormalize(Y, rows);
                std::fill(Q.begin(), Q.end(), 0.0);
                for (uint32_t i = 0; i < rows; ++i) {
                    const double* mi = M.data() + size_t(i) * cols;
                    const double* yi = Y.data() + size_t(i) * r;
                    for (uint32_t j = 0; j < cols; ++j) {
                        const double mij = mi[j];
                        if (mij == 0.0) continue;
                        double* qj = Q.data() + size_t(j) * r;
                        for (uint32_t t = 0; t < r; ++t) qj[t] += mij * yi[t];
                    }
                }
                orthonormalize(Q, cols);
            }
            std::fill(Y.begin(), Y.end(), 0.0);
            for (uint32_t i = 0; i < rows; ++i) {
                const double* mi = M.data() + size_t(i) * cols;
                double* yi = Y.data() + size_t(i) * r;
                for (uint32_t j = 0; j < cols; ++j) {
                    const double mij = mi[j];
                    if (mij == 0.0) continue;
                    const double* qj = Q.data() + size_t(j) * r;
                    for (uint32_t t = 0; t < r; ++t) yi[t] += mij * qj[t];
                }
            }
            out_L.assign(mn, 0.0);
            for (uint32_t i = 0; i < rows; ++i) {
                const double* yi = Y.data() + size_t(i) * r;
                double* li = out_L.data() + size_t(i) * cols;
                for (uint32_t j = 0; j < cols; ++j) {
                    const double* qj = Q.data() + size_t(j) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += yi[t] * qj[t];
                    li[j] = acc;
                }
            }
        };

        bool have_best = false;
        uint64_t best_bytes = UINT64_MAX;
        ExactLowRankMatrix best_cand;

        std::vector<double> L_cur(mn), L_proj(mn);
        std::vector<uint8_t> clean_bytes(mn);

        static constexpr uint32_t kRanks[] = {1, 2, 3, 4, 6, 8};
        for (uint32_t r : kRanks) {
            if (r > r_cap) break;
            L_cur = A;
            double prev_p75 = 1e9;
            for (int iter = 0; iter < 5; ++iter) {
                project_rank_r(L_cur, r, L_proj);
                std::vector<double> sample;
                const size_t stride = std::max<size_t>(1, mn / 512);
                sample.reserve(512);
                for (size_t i = 0; i < mn; i += stride) sample.push_back(std::abs(A[i] - L_proj[i]));
                std::nth_element(sample.begin(), sample.begin() + (sample.size() * 3) / 4, sample.end());
                const double p75 = sample[(sample.size() * 3) / 4];
                prev_p75 = p75;
                if (iter == 0 && p75 > 20.0) break;
                const double thresh = std::max(0.55, 3.0 * p75);
                for (size_t i = 0; i < mn; ++i) {
                    L_cur[i] = (std::abs(A[i] - L_proj[i]) > thresh) ? L_proj[i] : A[i];
                }
                if (p75 < 0.05) break;
            }
            if (prev_p75 > 0.45) continue;

            auto solve_small = [](std::vector<double>& G, std::vector<double>& b, uint32_t dim, std::vector<double>& x) -> bool {
                x.assign(dim, 0.0);
                for (uint32_t p = 0; p < dim; ++p) {
                    uint32_t piv = p;
                    double best_v = std::abs(G[size_t(p) * dim + p]);
                    for (uint32_t i = p + 1; i < dim; ++i) {
                        double av = std::abs(G[size_t(i) * dim + p]);
                        if (av > best_v) { best_v = av; piv = i; }
                    }
                    if (best_v < 1e-12) return false;
                    if (piv != p) {
                        for (uint32_t j = p; j < dim; ++j) std::swap(G[size_t(p) * dim + j], G[size_t(piv) * dim + j]);
                        std::swap(b[p], b[piv]);
                    }
                    const double diag = G[size_t(p) * dim + p];
                    for (uint32_t i = p + 1; i < dim; ++i) {
                        const double f = G[size_t(i) * dim + p] / diag;
                        for (uint32_t j = p; j < dim; ++j) G[size_t(i) * dim + j] -= f * G[size_t(p) * dim + j];
                        b[i] -= f * b[p];
                    }
                }
                for (int i = int(dim) - 1; i >= 0; --i) {
                    double s = b[size_t(i)];
                    for (uint32_t j = uint32_t(i) + 1; j < dim; ++j) s -= G[size_t(i) * dim + j] * x[j];
                    x[size_t(i)] = s / G[size_t(i) * dim + size_t(i)];
                }
                return true;
            };

            std::vector<double> U_f(size_t(rows) * r, 0.0), V_f(size_t(cols) * r, 0.0);
            {
                std::vector<double> Q(size_t(cols) * r, 0.0);
                for (uint32_t t = 0; t < r; ++t)
                    for (uint32_t j = 0; j < cols; ++j)
                        Q[size_t(j) * r + t] = std::cos(3.14159265358979323846 * (double(j) + 0.5) * double(t + 1) / double(cols));
                for (int it = 0; it < 3; ++it) {
                    std::fill(U_f.begin(), U_f.end(), 0.0);
                    for (uint32_t i = 0; i < rows; ++i)
                        for (uint32_t j = 0; j < cols; ++j) {
                            const double v = L_proj[size_t(i) * cols + j];
                            for (uint32_t t = 0; t < r; ++t) U_f[size_t(i) * r + t] += v * Q[size_t(j) * r + t];
                        }
                    for (uint32_t t = 0; t < r; ++t) {
                        for (uint32_t pr = 0; pr < t; ++pr) {
                            double d = 0.0;
                            for (uint32_t i = 0; i < rows; ++i) d += U_f[size_t(i) * r + t] * U_f[size_t(i) * r + pr];
                            for (uint32_t i = 0; i < rows; ++i) U_f[size_t(i) * r + t] -= d * U_f[size_t(i) * r + pr];
                        }
                        double nrm = 0.0;
                        for (uint32_t i = 0; i < rows; ++i) nrm += U_f[size_t(i) * r + t] * U_f[size_t(i) * r + t];
                        nrm = std::sqrt(nrm);
                        if (nrm > 1e-12) for (uint32_t i = 0; i < rows; ++i) U_f[size_t(i) * r + t] /= nrm;
                    }
                    std::fill(Q.begin(), Q.end(), 0.0);
                    for (uint32_t i = 0; i < rows; ++i)
                        for (uint32_t j = 0; j < cols; ++j) {
                            const double v = L_proj[size_t(i) * cols + j];
                            for (uint32_t t = 0; t < r; ++t) Q[size_t(j) * r + t] += v * U_f[size_t(i) * r + t];
                        }
                    for (uint32_t t = 0; t < r; ++t) {
                        for (uint32_t pr = 0; pr < t; ++pr) {
                            double d = 0.0;
                            for (uint32_t j = 0; j < cols; ++j) d += Q[size_t(j) * r + t] * Q[size_t(j) * r + pr];
                            for (uint32_t j = 0; j < cols; ++j) Q[size_t(j) * r + t] -= d * Q[size_t(j) * r + pr];
                        }
                        double nrm = 0.0;
                        for (uint32_t j = 0; j < cols; ++j) nrm += Q[size_t(j) * r + t] * Q[size_t(j) * r + t];
                        nrm = std::sqrt(nrm);
                        if (nrm > 1e-12) for (uint32_t j = 0; j < cols; ++j) Q[size_t(j) * r + t] /= nrm;
                    }
                }
                V_f = std::move(Q);
            }

            std::vector<double> G(size_t(r) * r), rhs(r), sol(r);
            for (int m_pass = 0; m_pass < 3; ++m_pass) {
                const double inlier_th = (m_pass == 0) ? 0.55 : 0.35;
                for (uint32_t i = 0; i < rows; ++i) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t j = 0; j < cols; ++j) {
                        if (std::abs(A[size_t(i) * cols + j] - L_proj[size_t(i) * cols + j]) > inlier_th) continue;
                        const double aij = A[size_t(i) * cols + j];
                        const double* vj = V_f.data() + size_t(j) * r;
                        for (uint32_t a = 0; a < r; ++a) {
                            rhs[a] += vj[a] * aij;
                            for (uint32_t b = 0; b < r; ++b) G[size_t(a) * r + b] += vj[a] * vj[b];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t a = 0; a < r; ++a) U_f[size_t(i) * r + a] = sol[a];
                    }
                }
                for (uint32_t j = 0; j < cols; ++j) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (std::abs(A[size_t(i) * cols + j] - L_proj[size_t(i) * cols + j]) > inlier_th) continue;
                        const double aij = A[size_t(i) * cols + j];
                        const double* ui = U_f.data() + size_t(i) * r;
                        for (uint32_t a = 0; a < r; ++a) {
                            rhs[a] += ui[a] * aij;
                            for (uint32_t b = 0; b < r; ++b) G[size_t(a) * r + b] += ui[a] * ui[b];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t a = 0; a < r; ++a) V_f[size_t(j) * r + a] = sol[a];
                    }
                }
                for (uint32_t i = 0; i < rows; ++i) {
                    const double* ui = U_f.data() + size_t(i) * r;
                    double* li = L_proj.data() + size_t(i) * cols;
                    for (uint32_t j = 0; j < cols; ++j) {
                        const double* vj = V_f.data() + size_t(j) * r;
                        double acc = 0.0;
                        for (uint32_t t = 0; t < r; ++t) acc += ui[t] * vj[t];
                        li[j] = acc;
                    }
                }
            }

            for (size_t i = 0; i < mn; ++i) {
                long long q = std::llround(L_proj[i]);
                q = std::clamp<long long>(q, -128, 127);
                clean_bytes[i] = uint8_t(q & 0xff);
            }
            ExactLowRankMatrix cand;
            if (try_exact_skeleton(clean_bytes.data(), data, rows, cols, r, cand)) {
                const uint64_t sz = cand.serialized_bytes();
                if (!have_best || sz < best_bytes) {
                    have_best = true;
                    best_bytes = sz;
                    best_cand = std::move(cand);
                }
            }
        }

        if (!have_best) return false;
        out = std::move(best_cand);
        return true;
    }

public:
    ExactLowRankMatrix() = default;

    static bool try_encode(const uint8_t* data, uint32_t rows, uint32_t cols,
                           ExactLowRankMatrix& out, uint32_t max_rank = 8) {
        if (!rows || !cols || !max_rank) return false;
        (void)struct_detail::checked_mul64(rows, cols);
        ExactLowRankMatrix skel, als;
        const bool ok_a = try_exact_skeleton(data, data, rows, cols, max_rank, skel);
        const bool ok_b = try_rpca_skeleton(data, rows, cols, max_rank, als);
        if (ok_a && ok_b) {
            out = (skel.serialized_bytes() <= als.serialized_bytes()) ? std::move(skel) : std::move(als);
            return true;
        }
        if (ok_a) { out = std::move(skel); return true; }
        if (ok_b) { out = std::move(als); return true; }
        return false;
    }

    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint32_t rank() const noexcept { return rank_; }
    int64_t denominator() const noexcept { return denominator_; }
    uint32_t nnz_residual() const noexcept { return uint32_t(res_values_.size()); }
    uint8_t u_element_bytes() const noexcept { return u_bytes_; }
    uint8_t v_element_bytes() const noexcept { return v_bytes_; }

    uint64_t payload_bytes() const {
        const uint64_t u_sz = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, rank_), u_bytes_);
        const uint64_t v_sz = struct_detail::checked_mul64(struct_detail::checked_mul64(cols_, rank_), v_bytes_);
        uint64_t total = struct_detail::checked_add64(u_sz, v_sz);
        if (!res_values_.empty()) {
            const uint64_t rp = struct_detail::checked_mul64(uint64_t(rows_) + 1, 4);
            const uint64_t ci = struct_detail::checked_mul64(res_values_.size(), col_u16_ ? 2 : 4);
            const uint64_t rv = struct_detail::checked_mul64(res_values_.size(), 2);
            total = struct_detail::checked_add64(total, struct_detail::checked_add64(rp, struct_detail::checked_add64(ci, rv)));
        }
        return total;
    }

    uint64_t serialized_bytes() const {
        return struct_detail::checked_add64(kStructuredHeaderBytes, payload_bytes());
    }

    LowRankDescriptor descriptor() const noexcept {
        const uint64_t u_sz = uint64_t(rows_) * rank_ * u_bytes_;
        const uint64_t v_sz = uint64_t(cols_) * rank_ * v_bytes_;
        const uint64_t base = kStructuredHeaderBytes;
        if (res_values_.empty()) {
            return LowRankDescriptor{base, base + u_sz, 0, 0, 0, rank_, 0};
        }
        const uint64_t rp_off = base + u_sz + v_sz;
        const uint64_t rp_sz = (uint64_t(rows_) + 1) * 4;
        const uint64_t ci_off = rp_off + rp_sz;
        const uint64_t ci_sz = uint64_t(res_values_.size()) * (col_u16_ ? 2 : 4);
        return LowRankDescriptor{base, base + u_sz, rp_off, ci_off, ci_off + ci_sz, rank_, uint32_t(res_values_.size())};
    }

    std::vector<uint8_t> reconstruct() const {
        if (!rows_ || !cols_ || !rank_) throw std::invalid_argument("ExactLowRankMatrix: empty");
        const uint64_t total = struct_detail::checked_mul64(rows_, cols_);
        std::vector<uint8_t> out(size_t(total), 0);
        for (uint32_t i = 0; i < rows_; ++i) {
            const int32_t* ui = u_.data() + size_t(i) * rank_;
            uint8_t* dst = out.data() + size_t(i) * cols_;
            for (uint32_t j = 0; j < cols_; ++j) {
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                i128 prod = 0;
                for (uint32_t t = 0; t < rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                const int32_t pred = int32_t(prod / denominator_);
                dst[j] = struct_detail::from_i8(pred);
            }
            if (!res_values_.empty()) {
                for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                    const uint32_t j = res_col_idx_[p];
                    const int16_t* vj = v_.data() + size_t(j) * rank_;
                    i128 prod = 0;
                    for (uint32_t t = 0; t < rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                    const int32_t exact = int32_t(prod / denominator_) + int32_t(res_values_[p]);
                    dst[j] = struct_detail::from_i8(exact);
                }
            }
        }
        return out;
    }

    // Exact Direct Factored GEMM: Y = (U * (V^T * X)) / D + R * X
    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !rank_ || !k_cols) {
            throw std::invalid_argument("ExactLowRankMatrix::gemm invalid shape");
        }
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);

        std::vector<int64_t> z(size_t(rank_) * k_cols, 0);
        if (k_cols == 1) {
            for (uint32_t j = 0; j < cols_; ++j) {
                const int64_t xj = struct_detail::to_i8(x[j]);
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    z[t] += int64_t(vj[t]) * xj;
                }
            }
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t acc = 0;
                for (uint32_t t = 0; t < rank_; ++t) acc += int64_t(ui[t]) * z[t];
                y[i] = (denominator_ == 1) ? acc : (acc / denominator_);
            }
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t acc = y[i];
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        acc += int64_t(res_values_[p]) * int64_t(struct_detail::to_i8(x[res_col_idx_[p]]));
                    }
                    y[i] = acc;
                }
            }
        } else {
            for (uint32_t j = 0; j < cols_; ++j) {
                const uint8_t* xj = x + size_t(j) * k_cols;
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    const int64_t vjt = vj[t];
                    if (vjt == 0) continue;
                    int64_t* zt = z.data() + size_t(t) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) {
                        zt[k] += vjt * int64_t(struct_detail::to_i8(xj[k]));
                    }
                }
            }
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t* yi = y.data() + size_t(i) * k_cols;
                for (uint32_t t = 0; t < rank_; ++t) {
                    const int64_t uit = ui[t];
                    if (uit == 0) continue;
                    const int64_t* zt = z.data() + size_t(t) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) yi[k] += uit * zt[k];
                }
                if (denominator_ != 1) {
                    for (uint32_t k = 0; k < k_cols; ++k) yi[k] /= denominator_;
                }
            }
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t* yi = y.data() + size_t(i) * k_cols;
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        const int64_t rv = res_values_[p];
                        const uint8_t* xj = x + size_t(res_col_idx_[p]) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) {
                            yi[k] += rv * int64_t(struct_detail::to_i8(xj[k]));
                        }
                    }
                }
            }
        }

        if (stats) {
            *stats = StructuredGemmStats{};
            stats->dense_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
            stats->factor_proj_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(cols_, rank_), k_cols);
            stats->factor_recon_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, rank_), k_cols);
            stats->sparse_macs = struct_detail::checked_mul64(res_values_.size(), k_cols);
        }
        return y;
    }

    std::vector<uint8_t> serialize() const {
        if (!rows_ || !cols_ || !rank_) throw std::invalid_argument("ExactLowRankMatrix::serialize empty");
        std::vector<uint8_t> payload;
        payload.reserve(size_t(payload_bytes()));

        if (u_bytes_ == 1) {
            for (int32_t v : u_) payload.push_back(struct_detail::from_i8(v));
        } else if (u_bytes_ == 2) {
            for (int32_t v : u_) abi_detail::put_i16(payload, int16_t(v));
        } else {
            for (int32_t v : u_) abi_detail::put_i32(payload, v);
        }

        if (v_bytes_ == 1) {
            for (int16_t v : v_) payload.push_back(struct_detail::from_i8(v));
        } else {
            for (int16_t v : v_) abi_detail::put_i16(payload, v);
        }

        if (!res_values_.empty()) {
            for (uint32_t rp : res_row_ptr_) abi_detail::put_u32(payload, rp);
            if (col_u16_) {
                for (uint32_t c : res_col_idx_) abi_detail::put_u16(payload, uint16_t(c));
            } else {
                for (uint32_t c : res_col_idx_) abi_detail::put_u32(payload, c);
            }
            for (int16_t rv : res_values_) abi_detail::put_i16(payload, rv);
        }

        uint8_t flags = 0;
        if (col_u16_) flags |= kFlagColIdxU16;
        if (u_bytes_ == 1) flags |= kFlagUInt8;
        else if (u_bytes_ == 2) flags |= kFlagUInt16;
        if (v_bytes_ == 1) flags |= kFlagVInt8;

        StructuredBlobHeader h{};
        h.kind = uint8_t(StructuredKind::ExactLowRank);
        h.flags = flags;
        h.rows = rows_;
        h.cols = cols_;
        h.rank = rank_;
        h.nnz = uint32_t(res_values_.size());
        h.denominator = denominator_;
        h.payload_bytes = payload.size();
        h.payload_crc32 = crc32(payload.data(), payload.size());

        std::vector<uint8_t> blob = abi_detail::encode_header(h);
        blob.insert(blob.end(), payload.begin(), payload.end());
        return blob;
    }

    static ExactLowRankMatrix deserialize(const uint8_t* data, size_t size) {
        const StructuredBlobHeader h = abi_detail::decode_and_verify_header(data, size);
        if (h.kind != uint8_t(StructuredKind::ExactLowRank)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize kind mismatch");
        }
        if (h.rank == 0 || h.rank > 64) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid rank");
        }
        if (h.denominator <= 0 || h.denominator > (1ll << 30)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid denominator");
        }
        const bool u16_col = (h.flags & kFlagColIdxU16) != 0;
        const bool u_i8 = (h.flags & kFlagUInt8) != 0;
        const bool u_i16 = (h.flags & kFlagUInt16) != 0;
        if (u_i8 && u_i16) throw std::invalid_argument("ExactLowRankMatrix::deserialize conflicting U width flags");
        if (u16_col && h.cols > 65536u) throw std::invalid_argument("ExactLowRankMatrix::deserialize u16 flag with cols > 65536");
        const uint8_t u_b = u_i8 ? 1 : (u_i16 ? 2 : 4);
        const uint8_t v_b = (h.flags & kFlagVInt8) ? 1 : 2;

        const uint64_t logical = struct_detail::checked_mul64(h.rows, h.cols);
        if (h.nnz > logical) throw std::invalid_argument("ExactLowRankMatrix::deserialize nnz exceeds matrix size");

        const uint64_t u_elems = struct_detail::checked_mul64(h.rows, h.rank);
        const uint64_t v_elems = struct_detail::checked_mul64(h.cols, h.rank);
        uint64_t expected_payload = struct_detail::checked_add64(
            struct_detail::checked_mul64(u_elems, u_b),
            struct_detail::checked_mul64(v_elems, v_b));
        if (h.nnz > 0) {
            const uint64_t rp = struct_detail::checked_mul64(uint64_t(h.rows) + 1, 4);
            const uint64_t ci = struct_detail::checked_mul64(h.nnz, u16_col ? 2 : 4);
            const uint64_t rv = struct_detail::checked_mul64(h.nnz, 2);
            expected_payload = struct_detail::checked_add64(expected_payload,
                struct_detail::checked_add64(rp, struct_detail::checked_add64(ci, rv)));
        }
        if (h.payload_bytes != expected_payload) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize payload size mismatch");
        }

        ExactLowRankMatrix out;
        out.rows_ = h.rows;
        out.cols_ = h.cols;
        out.rank_ = h.rank;
        out.denominator_ = h.denominator;
        out.u_bytes_ = u_b;
        out.v_bytes_ = v_b;
        out.col_u16_ = u16_col;
        out.u_.resize(size_t(u_elems));
        out.v_.resize(size_t(v_elems));

        const uint8_t* p = data + kStructuredHeaderBytes;
        uint64_t u_max = 0;
        for (size_t i = 0; i < out.u_.size(); ++i) {
            int32_t val = 0;
            if (u_b == 1) { val = struct_detail::to_i8(*p); ++p; }
            else if (u_b == 2) { val = abi_detail::get_i16(p); p += 2; }
            else { val = abi_detail::get_i32(p); p += 4; }
            out.u_[i] = val;
            u_max = std::max<uint64_t>(u_max, uint64_t(val < 0 ? -int64_t(val) : int64_t(val)));
        }
        uint64_t v_max = 0;
        for (size_t i = 0; i < out.v_.size(); ++i) {
            int16_t val = 0;
            if (v_b == 1) { val = struct_detail::to_i8(*p); ++p; }
            else { val = abi_detail::get_i16(p); p += 2; }
            out.v_[i] = val;
            v_max = std::max<uint64_t>(v_max, uint64_t(val < 0 ? -int32_t(val) : int32_t(val)));
        }
        if (!struct_detail::check_lowrank_overflow_safe(out.rank_, out.cols_, u_max, v_max)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize exceeds int64 overflow bound");
        }
        if (h.nnz > 0) {
            out.res_row_ptr_.resize(size_t(h.rows) + 1);
            out.res_col_idx_.resize(h.nnz);
            out.res_values_.resize(h.nnz);
            for (size_t i = 0; i < out.res_row_ptr_.size(); ++i, p += 4) {
                out.res_row_ptr_[i] = abi_detail::get_u32(p);
            }
            if (out.res_row_ptr_[0] != 0 || out.res_row_ptr_[h.rows] != h.nnz) {
                throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid res_row_ptr endpoints");
            }
            for (uint32_t r = 0; r < h.rows; ++r) {
                if (out.res_row_ptr_[r] > out.res_row_ptr_[size_t(r) + 1]) {
                    throw std::invalid_argument("ExactLowRankMatrix::deserialize non-monotonic res_row_ptr");
                }
            }
            if (u16_col) {
                for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                    out.res_col_idx_[i] = abi_detail::get_u16(p);
                    if (out.res_col_idx_[i] >= h.cols) throw std::invalid_argument("ExactLowRankMatrix::deserialize col out of bounds");
                }
            } else {
                for (uint32_t i = 0; i < h.nnz; ++i, p += 4) {
                    out.res_col_idx_[i] = abi_detail::get_u32(p);
                    if (out.res_col_idx_[i] >= h.cols) throw std::invalid_argument("ExactLowRankMatrix::deserialize col out of bounds");
                }
            }
            for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                out.res_values_[i] = abi_detail::get_i16(p);
            }
            for (uint32_t r = 0; r < h.rows; ++r) {
                const uint32_t begin = out.res_row_ptr_[r], end = out.res_row_ptr_[size_t(r) + 1];
                for (uint32_t i = begin + 1; i < end; ++i) {
                    if (out.res_col_idx_[i] <= out.res_col_idx_[i - 1]) {
                        throw std::invalid_argument("ExactLowRankMatrix::deserialize unsorted or duplicate residual col");
                    }
                }
            }
        }
        if (out.denominator_ > 1) {
            for (uint32_t i = 0; i < out.rows_; ++i) {
                const int32_t* ui = out.u_.data() + size_t(i) * out.rank_;
                for (uint32_t j = 0; j < out.cols_; ++j) {
                    const int16_t* vj = out.v_.data() + size_t(j) * out.rank_;
                    i128 prod = 0;
                    for (uint32_t t = 0; t < out.rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                    if ((prod % out.denominator_) != 0) {
                        throw std::invalid_argument("ExactLowRankMatrix::deserialize divisibility invariant violated");
                    }
                }
            }
        }
        return out;
    }
};

// ============================================================================
// 3. Unified 5-Route Batch-Aware Structured Dispatch
// ============================================================================
enum class StructuredRoute { Direct, Dictionary, SparseCSR, ExactLowRank, Dense };

inline const char* structured_route_name(StructuredRoute r) noexcept {
    switch (r) {
        case StructuredRoute::Direct: return "direct";
        case StructuredRoute::Dictionary: return "dictionary";
        case StructuredRoute::SparseCSR: return "sparse_csr";
        case StructuredRoute::ExactLowRank: return "exact_lowrank";
        case StructuredRoute::Dense: return "dense";
    }
    return "invalid";
}

struct StructuredDispatchOptions {
    uint64_t max_working_bytes = UINT64_MAX;
    uint32_t batch_cols = 1;
    uint32_t max_rank = 8;
    bool allow_lowrank = true;
    bool allow_sparse = true;
};

struct StructuredRouteEstimate {
    StructuredRoute route;
    uint64_t working_bytes;
    uint64_t stored_bytes;
    uint64_t work_units;
    bool fits;
};

class StructuredDispatch {
    StructuredRoute route_ = StructuredRoute::Dense;
    uint32_t rows_ = 0, cols_ = 0, unique_rows_ = 0;
    uint64_t working_bytes_ = 0;
    uint64_t stored_bytes_ = 0;
    std::vector<StructuredRouteEstimate> estimates_;

    std::unique_ptr<PreparedMatvec> direct_;
    std::unique_ptr<SparseCsrMatrix> sparse_;
    std::unique_ptr<ExactLowRankMatrix> lowrank_;
    std::vector<uint8_t> values_;
    std::vector<uint32_t> row_ids_;

    StructuredDispatch() = default;

    static StructuredDispatch prepare_from_dense_and_optional_direct(
        std::vector<uint8_t> dense,
        std::unique_ptr<PreparedMatvec> direct_opt,
        uint32_t rows, uint32_t cols,
        StructuredDispatchOptions opt) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;

        if (!rows || !cols || !opt.batch_cols) {
            throw std::invalid_argument("StructuredDispatch::prepare invalid dimensions or batch_cols");
        }
        const uint64_t logical = checked_mul64(rows, cols);
        if (dense.size() != logical) {
            throw std::invalid_argument("StructuredDispatch::prepare dense size mismatch");
        }
        const uint64_t K = opt.batch_cols;
        const uint64_t x_bytes = checked_mul64(cols, K);
        const uint64_t y_bytes = checked_mul64(checked_mul64(rows, K), sizeof(int64_t));
        const uint64_t io_bytes = checked_add64(x_bytes, y_bytes);
        const uint64_t records = checked_mul64(5, sizeof(StructuredRouteEstimate));

        StructuredDispatch out;
        out.rows_ = rows;
        out.cols_ = cols;

        if (direct_opt) {
            DirectStats dstats{};
            const std::vector<uint8_t> zero(cols, 0);
            (void)direct_opt->matvec(zero, &dstats);
            const uint64_t per_col_work = dispatch_detail::direct_work(dstats);
            const uint64_t total_work = checked_mul64(per_col_work, K);
            const uint64_t resident = direct_opt->preparation().resident_bytes;
            const uint64_t ws = checked_add64(
                checked_add64(resident, direct_opt->preparation().workspace_bytes),
                checked_add64(io_bytes, records));
            out.estimates_.push_back({StructuredRoute::Direct, ws, direct_opt->preparation().packed_bytes, total_work, false});
        }

        std::map<std::vector<uint8_t>, uint32_t> dict;
        std::vector<uint32_t> row_ids(rows);
        std::vector<uint8_t> row_buf(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            std::copy_n(dense.data() + size_t(r) * cols, cols, row_buf.begin());
            auto it = dict.find(row_buf);
            if (it == dict.end()) {
                it = dict.emplace(row_buf, uint32_t(dict.size())).first;
            }
            row_ids[r] = it->second;
        }
        const uint64_t unique = dict.size();
        const uint64_t dict_vals = checked_mul64(unique, cols);
        const uint64_t dict_stored = checked_add64(dict_vals, checked_mul64(rows, sizeof(uint32_t)));
        const uint64_t dict_ws = checked_add64(
            checked_add64(dict_stored, checked_mul64(checked_mul64(unique, K), sizeof(int64_t))),
            checked_add64(io_bytes, records));
        const uint64_t dict_work = checked_add64(checked_mul64(dict_vals, K), checked_mul64(rows, K));
        out.estimates_.push_back({StructuredRoute::Dictionary, dict_ws, dict_stored, dict_work, false});

        std::unique_ptr<SparseCsrMatrix> sparse;
        if (opt.allow_sparse) {
            sparse = std::make_unique<SparseCsrMatrix>(SparseCsrMatrix::encode(dense.data(), rows, cols));
            const uint64_t sp_stored = sparse->serialized_bytes();
            const uint64_t sp_ws = checked_add64(checked_add64(sp_stored, io_bytes), records);
            const uint64_t sp_work = checked_add64(
                checked_mul64(checked_mul64(2, sparse->nnz()), K),
                checked_mul64(rows, K));
            out.estimates_.push_back({StructuredRoute::SparseCSR, sp_ws, sp_stored, sp_work, false});
        }

        std::unique_ptr<ExactLowRankMatrix> lowrank;
        if (opt.allow_lowrank && rows >= 2 && cols >= 2) {
            ExactLowRankMatrix lr;
            if (ExactLowRankMatrix::try_encode(dense.data(), rows, cols, lr, opt.max_rank)) {
                lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                const uint64_t lr_stored = lowrank->serialized_bytes();
                const uint64_t z_bytes = checked_mul64(checked_mul64(lowrank->rank(), K), sizeof(int64_t));
                const uint64_t lr_ws = checked_add64(checked_add64(lr_stored, z_bytes), checked_add64(io_bytes, records));
                const uint64_t proj_recon = checked_mul64(checked_add64(rows, cols), lowrank->rank());
                const uint64_t res_work = checked_mul64(2, lowrank->nnz_residual());
                const uint64_t lr_work = checked_add64(
                    checked_mul64(checked_add64(proj_recon, res_work), K),
                    checked_mul64(rows, K));
                out.estimates_.push_back({StructuredRoute::ExactLowRank, lr_ws, lr_stored, lr_work, false});
            }
        }

        const uint64_t dense_ws = checked_add64(checked_add64(logical, io_bytes), records);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, K), checked_mul64(rows, K));
        out.estimates_.push_back({StructuredRoute::Dense, dense_ws, logical, dense_work, false});

        const StructuredRouteEstimate* best = nullptr;
        for (auto& est : out.estimates_) {
            est.fits = (est.working_bytes <= opt.max_working_bytes);
            if (est.fits && (!best ||
                std::tie(est.work_units, est.working_bytes, est.route) <
                std::tie(best->work_units, best->working_bytes, best->route))) {
                best = &est;
            }
        }
        if (!best) throw std::length_error("StructuredDispatch: no route fits max_working_bytes");

        out.route_ = best->route;
        out.working_bytes_ = best->working_bytes;
        out.stored_bytes_ = best->stored_bytes;

        switch (out.route_) {
            case StructuredRoute::Direct:
                out.direct_ = std::move(direct_opt);
                break;
            case StructuredRoute::SparseCSR:
                out.sparse_ = std::move(sparse);
                break;
            case StructuredRoute::ExactLowRank:
                out.lowrank_ = std::move(lowrank);
                break;
            case StructuredRoute::Dense:
                out.values_ = std::move(dense);
                break;
            case StructuredRoute::Dictionary:
                out.unique_rows_ = uint32_t(unique);
                out.row_ids_ = std::move(row_ids);
                out.values_.resize(size_t(dict_vals));
                for (const auto& entry : dict) {
                    std::copy(entry.first.begin(), entry.first.end(), out.values_.begin() + size_t(entry.second) * cols);
                }
                break;
        }
        return out;
    }

public:
    StructuredDispatch(const StructuredDispatch&) = delete;
    StructuredDispatch& operator=(const StructuredDispatch&) = delete;
    StructuredDispatch(StructuredDispatch&&) noexcept = default;
    StructuredDispatch& operator=(StructuredDispatch&&) noexcept = default;

    static StructuredDispatch prepare_raw(const std::vector<uint8_t>& data,
                                          uint32_t rows, uint32_t cols,
                                          StructuredDispatchOptions opt = {}) {
        return prepare_from_dense_and_optional_direct(data, nullptr, rows, cols, opt);
    }

    static StructuredDispatch prepare(const PackedMatrix& source,
                                      uint32_t rows, uint32_t cols,
                                      StructuredDispatchOptions opt = {}) {
        (void)plan_upload(source, rows, cols);
        const PackedMatrix owned = source;
        const auto alloc = plan_upload(owned, rows, cols);
        auto direct = std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(owned, rows, cols));
        std::vector<uint8_t> dense(size_t(alloc.logical_bytes));
        const auto view = owned.view();
        for (uint64_t page = 0; page < view.page_count; ++page) {
            TileAccess access{};
            if (!access_tile(view, page, access) || !decode_tile_fast_cpu(access, dense.data() + access.address)) {
                throw std::invalid_argument("StructuredDispatch: page structure or CRC rejected");
            }
        }
        return prepare_from_dense_and_optional_direct(std::move(dense), std::move(direct), rows, cols, opt);
    }

    StructuredRoute route() const noexcept { return route_; }
    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint64_t working_bytes() const noexcept { return working_bytes_; }
    uint64_t stored_bytes() const noexcept { return stored_bytes_; }
    const std::vector<StructuredRouteEstimate>& estimates() const noexcept { return estimates_; }

    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("StructuredDispatch::gemm invalid state");
        if (route_ == StructuredRoute::SparseCSR) return sparse_->gemm(x, k_cols, stats);
        if (route_ == StructuredRoute::ExactLowRank) return lowrank_->gemm(x, k_cols, stats);

        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) {
            *stats = StructuredGemmStats{};
            stats->dense_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
        }

        if (route_ == StructuredRoute::Direct) {
            std::vector<uint8_t> col_x(cols_);
            for (uint32_t k = 0; k < k_cols; ++k) {
                for (uint32_t j = 0; j < cols_; ++j) col_x[j] = x[size_t(j) * k_cols + k];
                DirectStats ds{};
                const auto col_y = direct_->matvec(col_x, &ds);
                for (uint32_t r = 0; r < rows_; ++r) y[size_t(r) * k_cols + k] = col_y[r];
                if (stats) stats->direct_work_units += dispatch_detail::direct_work(ds);
            }
            return y;
        }

        if (route_ == StructuredRoute::Dictionary) {
            std::vector<int64_t> uniq_y(size_t(unique_rows_) * k_cols, 0);
            for (uint32_t u = 0; u < unique_rows_; ++u) {
                const uint8_t* row = values_.data() + size_t(u) * cols_;
                int64_t* dst = uniq_y.data() + size_t(u) * k_cols;
                for (uint32_t c = 0; c < cols_; ++c) {
                    const int64_t a = struct_detail::to_i8(row[c]);
                    const uint8_t* xc = x + size_t(c) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) dst[k] += a * int64_t(struct_detail::to_i8(xc[k]));
                }
            }
            for (uint32_t r = 0; r < rows_; ++r) {
                const int64_t* src = uniq_y.data() + size_t(row_ids_[r]) * k_cols;
                int64_t* dst = y.data() + size_t(r) * k_cols;
                for (uint32_t k = 0; k < k_cols; ++k) dst[k] = src[k];
            }
            if (stats) stats->dict_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(unique_rows_, cols_), k_cols);
            return y;
        }

        for (uint32_t r = 0; r < rows_; ++r) {
            const uint8_t* row = values_.data() + size_t(r) * cols_;
            int64_t* dst = y.data() + size_t(r) * k_cols;
            for (uint32_t c = 0; c < cols_; ++c) {
                const int64_t a = struct_detail::to_i8(row[c]);
                const uint8_t* xc = x + size_t(c) * k_cols;
                for (uint32_t k = 0; k < k_cols; ++k) dst[k] += a * int64_t(struct_detail::to_i8(xc[k]));
            }
        }
        return y;
    }

    std::vector<int64_t> matvec(const std::vector<uint8_t>& x, StructuredGemmStats* stats = nullptr) const {
        if (x.size() != cols_) throw std::invalid_argument("StructuredDispatch::matvec input length mismatch");
        return gemm(x.data(), 1, stats);
    }
};

// ============================================================================
// 4. Hypothetical GPU GEMM & Tensor-Core Analytical Simulator (Section 9)
//    EXPLICITLY HYPOTHETICAL — NOT physical GPU measurement.
// ============================================================================
struct GpuGemmSimConfig {
    uint32_t sm_slots = 128;
    double bandwidth_B_ns = 1000.0;
    double scalar_mac_ns = 64.0;
    double tc_mac_ns = 512.0;
    double csr_gather_penalty = 2.5;
    double launch_ns = 3000.0;
    double l2_x_reuse = 0.25;
};

struct GpuRouteSim {
    StructuredRoute route;
    uint64_t hbm_traffic_bytes = 0;
    double compute_ns = 0.0;
    double memory_ns = 0.0;
    double launch_total_ns = 0.0;
    double overlap_ns = 0.0;
    double additive_ns = 0.0;
};

struct StructuredGpuSimResult {
    bool is_hypothetical = true;
    uint32_t rows = 0, cols = 0, batch_cols = 0;
    GpuRouteSim dense;
    GpuRouteSim sparse;
    GpuRouteSim lowrank;
};

inline StructuredGpuSimResult simulate_structured_gemm(
    uint32_t rows, uint32_t cols, uint32_t batch_cols,
    uint32_t sparse_nnz, uint64_t sparse_bytes,
    uint32_t lr_rank, uint32_t lr_res_nnz, uint64_t lr_bytes,
    const GpuGemmSimConfig& cfg = {}) {
    if (!rows || !cols || !batch_cols || !cfg.sm_slots || cfg.bandwidth_B_ns <= 0.0 ||
        cfg.scalar_mac_ns <= 0.0 || cfg.tc_mac_ns <= 0.0) {
        throw std::invalid_argument("simulate_structured_gemm invalid parameters");
    }
    const double eff_mac_rate = (batch_cols >= 8 ? cfg.tc_mac_ns : cfg.scalar_mac_ns) * cfg.sm_slots;
    const double scalar_total_rate = cfg.scalar_mac_ns * cfg.sm_slots;
    const uint64_t x_bytes = uint64_t(cols) * batch_cols;
    const uint64_t y_bytes = uint64_t(rows) * batch_cols * sizeof(int64_t);
    const double x_hbm = double(x_bytes) * (1.0 + cfg.l2_x_reuse * std::max<double>(0.0, double(rows) / 64.0 - 1.0));

    StructuredGpuSimResult res{};
    res.is_hypothetical = true;
    res.rows = rows; res.cols = cols; res.batch_cols = batch_cols;

    res.dense.route = StructuredRoute::Dense;
    res.dense.hbm_traffic_bytes = uint64_t(rows) * cols + uint64_t(x_hbm) + y_bytes;
    res.dense.compute_ns = (double(rows) * cols * batch_cols) / eff_mac_rate;
    res.dense.memory_ns = double(res.dense.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
    res.dense.launch_total_ns = cfg.launch_ns;
    res.dense.overlap_ns = res.dense.launch_total_ns + std::max(res.dense.compute_ns, res.dense.memory_ns);
    res.dense.additive_ns = res.dense.launch_total_ns + res.dense.compute_ns + res.dense.memory_ns;

    res.sparse.route = StructuredRoute::SparseCSR;
    res.sparse.hbm_traffic_bytes = sparse_bytes + uint64_t(x_hbm) + y_bytes;
    res.sparse.compute_ns = (double(sparse_nnz) * batch_cols * cfg.csr_gather_penalty) / scalar_total_rate;
    res.sparse.memory_ns = double(res.sparse.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
    res.sparse.launch_total_ns = cfg.launch_ns;
    res.sparse.overlap_ns = res.sparse.launch_total_ns + std::max(res.sparse.compute_ns, res.sparse.memory_ns);
    res.sparse.additive_ns = res.sparse.launch_total_ns + res.sparse.compute_ns + res.sparse.memory_ns;

    res.lowrank.route = StructuredRoute::ExactLowRank;
    if (lr_rank > 0) {
        const uint64_t z_bytes = uint64_t(lr_rank) * batch_cols * sizeof(int64_t);
        const int kernels = (lr_res_nnz > 0) ? 3 : 2;
        res.lowrank.hbm_traffic_bytes = lr_bytes + x_bytes + 2 * z_bytes + y_bytes +
            (lr_res_nnz > 0 ? (x_bytes + 2 * y_bytes) : 0);
        const double lr_dense_macs = double(uint64_t(rows) + cols) * lr_rank * batch_cols;
        const double lr_dense_ns = lr_dense_macs / eff_mac_rate;
        const double lr_res_ns = (double(lr_res_nnz) * batch_cols * cfg.csr_gather_penalty) / scalar_total_rate;
        res.lowrank.compute_ns = lr_dense_ns + lr_res_ns;
        res.lowrank.memory_ns = double(res.lowrank.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
        res.lowrank.launch_total_ns = kernels * cfg.launch_ns;
        res.lowrank.overlap_ns = res.lowrank.launch_total_ns + std::max(res.lowrank.compute_ns, res.lowrank.memory_ns);
        res.lowrank.additive_ns = res.lowrank.launch_total_ns + res.lowrank.compute_ns + res.lowrank.memory_ns;
    }
    return res;
}

} // namespace nse
