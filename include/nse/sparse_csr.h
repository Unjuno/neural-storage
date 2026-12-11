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

struct PatchEntry {
    uint32_t row = 0;
    uint32_t col = 0;
    uint8_t old_val = 0;
    uint8_t new_val = 0;
};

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

    uint64_t resident_bytes() const {
        const uint64_t rp = struct_detail::checked_mul64(row_ptr_.size(), sizeof(uint32_t));
        const uint64_t ci = struct_detail::checked_mul64(col_idx_.size(), sizeof(uint32_t));
        const uint64_t vl = values_.size();
        return struct_detail::checked_add64(struct_detail::checked_add64(rp, ci), vl);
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

    // Incrementally patch CSR entries in-place within max_nnz.
    // Returns true if patched (preserving exact lossless parity); returns false
    // without modifying *this if the patched nnz would exceed max_nnz or bounds fail.
    bool try_patch_entries(const std::vector<PatchEntry>& diffs, size_t max_nnz) {
        if (!rows_ || !cols_) return false;
        if (diffs.empty()) return values_.size() <= max_nnz;

        // Sort a local copy by (row, col) and coalesce duplicates (last new_val wins).
        std::vector<PatchEntry> sorted = diffs;
        for (const auto& d : sorted) {
            if (d.row >= rows_ || d.col >= cols_) return false;
        }
        std::stable_sort(sorted.begin(), sorted.end(), [](const PatchEntry& a, const PatchEntry& b) {
            return std::tie(a.row, a.col) < std::tie(b.row, b.col);
        });
        std::vector<PatchEntry> merged;
        merged.reserve(sorted.size());
        for (const auto& d : sorted) {
            if (!merged.empty() && merged.back().row == d.row && merged.back().col == d.col) {
                merged.back().new_val = d.new_val;
            } else {
                merged.push_back(d);
            }
        }

        // First pass: merge each touched row and compute exact new nnz without mutating *this.
        struct PatchedRow {
            uint32_t row = 0;
            std::vector<uint32_t> cols;
            std::vector<int8_t> vals;
        };
        std::vector<PatchedRow> touched;
        int64_t nnz_delta = 0;
        bool structural_change = false;

        size_t idx = 0;
        while (idx < merged.size()) {
            const uint32_t r = merged[idx].row;
            size_t end_idx = idx;
            while (end_idx < merged.size() && merged[end_idx].row == r) ++end_idx;

            const uint32_t r_begin = row_ptr_[r];
            const uint32_t r_end = row_ptr_[size_t(r) + 1];
            const uint32_t old_len = r_end - r_begin;

            PatchedRow pr;
            pr.row = r;
            pr.cols.reserve(old_len + (end_idx - idx));
            pr.vals.reserve(old_len + (end_idx - idx));

            uint32_t p = r_begin;
            size_t d = idx;
            while (p < r_end && d < end_idx) {
                const uint32_t c_old = col_idx_[p];
                const uint32_t c_new = merged[d].col;
                if (c_old < c_new) {
                    pr.cols.push_back(c_old);
                    pr.vals.push_back(values_[p]);
                    ++p;
                } else if (c_new < c_old) {
                    const int8_t nv = struct_detail::to_i8(merged[d].new_val);
                    if (nv != 0) {
                        pr.cols.push_back(c_new);
                        pr.vals.push_back(nv);
                        structural_change = true;
                    }
                    ++d;
                } else {
                    const int8_t nv = struct_detail::to_i8(merged[d].new_val);
                    if (nv != 0) {
                        pr.cols.push_back(c_old);
                        pr.vals.push_back(nv);
                    } else {
                        structural_change = true;
                    }
                    ++p;
                    ++d;
                }
            }
            while (p < r_end) {
                pr.cols.push_back(col_idx_[p]);
                pr.vals.push_back(values_[p]);
                ++p;
            }
            while (d < end_idx) {
                const int8_t nv = struct_detail::to_i8(merged[d].new_val);
                if (nv != 0) {
                    pr.cols.push_back(merged[d].col);
                    pr.vals.push_back(nv);
                    structural_change = true;
                }
                ++d;
            }

            if (pr.cols.size() != old_len) structural_change = true;
            nnz_delta += int64_t(pr.cols.size()) - int64_t(old_len);
            touched.push_back(std::move(pr));
            idx = end_idx;
        }

        const int64_t new_nnz_signed = int64_t(values_.size()) + nnz_delta;
        if (new_nnz_signed < 0 || uint64_t(new_nnz_signed) > max_nnz || uint64_t(new_nnz_signed) > UINT32_MAX) {
            return false;
        }

        if (!structural_change) {
            // Fast path: pure in-place value updates, zero reallocation.
            for (const auto& pr : touched) {
                const uint32_t r_begin = row_ptr_[pr.row];
                std::copy(pr.vals.begin(), pr.vals.end(), values_.begin() + r_begin);
            }
            return true;
        }

        // Rebuild col_idx_ and values_ using contiguous slice copies for untouched rows.
        const size_t new_nnz = size_t(new_nnz_signed);
        std::vector<uint32_t> new_rp(size_t(rows_) + 1, 0);
        std::vector<uint32_t> new_ci;
        std::vector<int8_t> new_vl;
        new_ci.reserve(new_nnz);
        new_vl.reserve(new_nnz);

        uint32_t cur_row = 0;
        for (const auto& pr : touched) {
            if (cur_row < pr.row) {
                const uint32_t seg_begin = row_ptr_[cur_row];
                const uint32_t seg_end = row_ptr_[pr.row];
                const int64_t shift = int64_t(new_ci.size()) - int64_t(seg_begin);
                for (uint32_t r = cur_row; r < pr.row; ++r) {
                    new_rp[size_t(r) + 1] = uint32_t(int64_t(row_ptr_[size_t(r) + 1]) + shift);
                }
                new_ci.insert(new_ci.end(), col_idx_.begin() + seg_begin, col_idx_.begin() + seg_end);
                new_vl.insert(new_vl.end(), values_.begin() + seg_begin, values_.begin() + seg_end);
            }
            new_ci.insert(new_ci.end(), pr.cols.begin(), pr.cols.end());
            new_vl.insert(new_vl.end(), pr.vals.begin(), pr.vals.end());
            new_rp[size_t(pr.row) + 1] = uint32_t(new_ci.size());
            cur_row = pr.row + 1;
        }
        if (cur_row < rows_) {
            const uint32_t seg_begin = row_ptr_[cur_row];
            const uint32_t seg_end = row_ptr_[rows_];
            const int64_t shift = int64_t(new_ci.size()) - int64_t(seg_begin);
            for (uint32_t r = cur_row; r < rows_; ++r) {
                new_rp[size_t(r) + 1] = uint32_t(int64_t(row_ptr_[size_t(r) + 1]) + shift);
            }
            new_ci.insert(new_ci.end(), col_idx_.begin() + seg_begin, col_idx_.begin() + seg_end);
            new_vl.insert(new_vl.end(), values_.begin() + seg_begin, values_.begin() + seg_end);
        }

        row_ptr_ = std::move(new_rp);
        col_idx_ = std::move(new_ci);
        values_ = std::move(new_vl);
        return true;
    }

    static SparseCsrMatrix make_empty(uint32_t rows, uint32_t cols) {
        if (!rows || !cols) throw std::invalid_argument("SparseCsrMatrix: zero dimension");
        (void)struct_detail::checked_mul64(rows, cols);
        SparseCsrMatrix out;
        out.rows_ = rows;
        out.cols_ = cols;
        out.col_u16_ = (cols <= 65536u);
        out.row_ptr_.assign(size_t(rows) + 1, 0);
        return out;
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

    // Accumulate exact signed INT8 x INT8 -> INT64 batched GEMM into y (M x K): Y += A * X.
    void gemm_accumulate(const uint8_t* x, uint32_t k_cols, int64_t* y, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("SparseCsrMatrix::gemm invalid shape");
        if (stats) {
            stats->dense_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
            stats->sparse_macs += struct_detail::checked_mul64(values_.size(), k_cols);
        }
        if (k_cols == 1) {
            for (uint32_t r = 0; r < rows_; ++r) {
                int64_t acc = y[r];
                const uint32_t begin = row_ptr_[r], end = row_ptr_[size_t(r) + 1];
                for (uint32_t p = begin; p < end; ++p) {
                    acc += int64_t(values_[p]) * int64_t(struct_detail::to_i8(x[col_idx_[p]]));
                }
                y[r] = acc;
            }
        } else {
            for (uint32_t r = 0; r < rows_; ++r) {
                int64_t* yr = y + size_t(r) * k_cols;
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
    }

    // Exact signed INT8 x INT8 -> INT64 batched GEMM: Y(M x K) = A(M x N) * X(N x K).
    // X is row-major N x K.
    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("SparseCsrMatrix::gemm invalid shape");
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) *stats = StructuredGemmStats{};
        gemm_accumulate(x, k_cols, y.data(), stats);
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
        // Validate strictly increasing column indices per row for canonical uniqueness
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

} // namespace nse
