#pragma once
#include "compute.h"
#include "gno_abi.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace nse {

// ============================================================================
// Phase B/C/D Hybrid Page-Local Lossless Codecs & Direct Batched GEMM Kernels
// ============================================================================
// All codecs operate strictly within a single <= 4 KiB page (preserving 4 KiB
// random access, 64-entry TLB translation, and page-granular CoW updates),
// except GnoLowRankBasis which holds a compact immutable row-basis V (r x cols)
// shared across pages of the same object snapshot (its byte cost is always
// accounted in total compressed size).

namespace gno_hybrid {

inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0u) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// ============================================================================
// 1. Page-Local LZ77 (kGnoCodecBlockLz)
// Token byte:
//   - bit 7 == 0: literal run of (tok + 1) bytes (1..128)
//   - bit 7 == 1: match of length 3 + (tok & 0x7F) (3..130), followed by u16 LE dist
// ============================================================================
inline bool encode_block_lz(const uint8_t* src, uint32_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (len < 4u || len > kGnoPageSize) return false;
    out.reserve(len);

    std::array<uint16_t, 4096> head{};
    std::array<uint16_t, kGnoPageSize> prev{};
    head.fill(0xFFFFu);
    prev.fill(0xFFFFu);
    auto hash3 = [](const uint8_t* p) noexcept -> uint32_t {
        const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
        return ((v * 2654435761u) >> 20) & 4095u;
    };

    uint32_t pos = 0;
    uint32_t lit_start = 0;
    auto flush_literals = [&](uint32_t end_pos) {
        while (lit_start < end_pos) {
            const uint32_t run = std::min<uint32_t>(128u, end_pos - lit_start);
            out.push_back(uint8_t(run - 1u));
            out.insert(out.end(), src + lit_start, src + lit_start + run);
            lit_start += run;
        }
    };

    while (pos + 3u <= len) {
        const uint32_t h = hash3(src + pos);
        uint16_t cand = head[h];
        prev[pos] = cand;
        head[h] = uint16_t(pos);

        uint32_t best_len = 2u;
        uint32_t best_dist = 0u;
        const uint32_t max_mlen = std::min<uint32_t>(130u, len - pos);
        for (uint32_t depth = 0; depth < 16u && cand != 0xFFFFu; ++depth) {
            const uint32_t dist = pos - uint32_t(cand);
            if (dist == 0u || dist > 4095u) break;
            if (src[cand] == src[pos] && src[cand + 1] == src[pos + 1] &&
                src[cand + 2] == src[pos + 2]) {
                uint32_t mlen = 3u;
                while (mlen < max_mlen && src[cand + mlen] == src[pos + mlen]) ++mlen;
                if (mlen > best_len) {
                    best_len = mlen;
                    best_dist = dist;
                    if (best_len == max_mlen) break;
                }
            }
            cand = prev[cand];
        }

        // Emit match only when it strictly saves bytes (match token is 3 bytes;
        // 3-byte match is only worth it if it doesn't split an active literal run)
        if (best_len >= 4u || (best_len == 3u && pos == lit_start)) {
            flush_literals(pos);
            out.push_back(uint8_t(0x80u | (best_len - 3u)));
            out.push_back(uint8_t(best_dist & 0xFFu));
            out.push_back(uint8_t((best_dist >> 8) & 0xFFu));

            const uint32_t step_end = std::min<uint32_t>(pos + best_len, len >= 3u ? len - 2u : 0u);
            for (uint32_t q = pos + 1u; q < step_end; ++q) {
                const uint32_t qh = hash3(src + q);
                prev[q] = head[qh];
                head[qh] = uint16_t(q);
            }
            pos += best_len;
            lit_start = pos;
            if (out.size() >= len) return false;
            continue;
        }
        ++pos;
    }
    flush_literals(len);
    return out.size() < len;
}

inline bool decode_block_lz(const uint8_t* src, uint32_t src_len, uint8_t* out, uint32_t expected_len) {
    if (!src || !out || expected_len == 0u || expected_len > kGnoPageSize) return false;
    uint32_t ip = 0;
    uint32_t op = 0;
    while (ip < src_len) {
        const uint8_t tok = src[ip++];
        if ((tok & 0x80u) == 0u) {
            const uint32_t run = uint32_t(tok) + 1u;
            if (ip + run > src_len || op + run > expected_len) return false;
            std::memcpy(out + op, src + ip, run);
            ip += run;
            op += run;
        } else {
            if (ip + 2u > src_len) return false;
            const uint32_t mlen = 3u + uint32_t(tok & 0x7Fu);
            const uint32_t dist = uint32_t(src[ip]) | (uint32_t(src[ip + 1]) << 8);
            ip += 2u;
            if (dist == 0u || dist > op || op + mlen > expected_len) return false;
            for (uint32_t i = 0; i < mlen; ++i) {
                out[op + i] = out[op - dist + i];
            }
            op += mlen;
        }
    }
    return op == expected_len;
}

// ============================================================================
// 2. 2-Byte Stride De-Interleaved LZ77 (kGnoCodecBytePlaneLz)
// Separates even/odd bytes (e.g. BF16/FP16 mantissa vs exponent planes)
// before applying page-local BlockLz.
// ============================================================================
inline bool encode_byte_plane_lz(const uint8_t* src, uint32_t len, std::vector<uint8_t>& out) {
    if (len < 4u || len > kGnoPageSize) return false;
    std::array<uint8_t, kGnoPageSize> split{};
    const uint32_t half = (len + 1u) / 2u;
    for (uint32_t i = 0; i < len; ++i) {
        if ((i & 1u) == 0u) {
            split[i >> 1] = src[i];
        } else {
            split[half + (i >> 1)] = src[i];
        }
    }
    return encode_block_lz(split.data(), len, out);
}

inline bool decode_byte_plane_lz(const uint8_t* src, uint32_t src_len, uint8_t* out, uint32_t expected_len) {
    if (expected_len < 4u || expected_len > kGnoPageSize) return false;
    std::array<uint8_t, kGnoPageSize> split{};
    if (!decode_block_lz(src, src_len, split.data(), expected_len)) return false;
    const uint32_t half = (expected_len + 1u) / 2u;
    for (uint32_t i = 0; i < expected_len; ++i) {
        out[i] = ((i & 1u) == 0u) ? split[i >> 1] : split[half + (i >> 1)];
    }
    return true;
}

// ============================================================================
// 3. Page-Local Exact Sparse Codec (kGnoCodecSparsePage)
// Format: u16 LE nnz + nnz * (u16 LE page_offset, u8 value)
// ============================================================================
inline bool encode_sparse_page(const uint8_t* src, uint32_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (len == 0u || len > kGnoPageSize) return false;
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < len; ++i) nnz += (src[i] != 0u);
    const uint32_t total = 2u + 3u * nnz;
    if (total >= len) return false;
    out.resize(total);
    gno_wire::put_u16(out.data(), uint16_t(nnz));
    uint32_t pos = 2u;
    for (uint32_t i = 0; i < len; ++i) {
        if (src[i] != 0u) {
            gno_wire::put_u16(out.data() + pos, uint16_t(i));
            out[pos + 2u] = src[i];
            pos += 3u;
        }
    }
    return true;
}

inline bool decode_sparse_page(const uint8_t* src, uint32_t src_len, uint8_t* out, uint32_t expected_len) {
    if (!src || !out || src_len < 2u || expected_len == 0u || expected_len > kGnoPageSize) return false;
    const uint32_t nnz = gno_wire::get_u16(src);
    if (src_len != 2u + 3u * nnz) return false;
    std::memset(out, 0, expected_len);
    uint32_t prev_off = 0;
    for (uint32_t i = 0; i < nnz; ++i) {
        const uint32_t off = gno_wire::get_u16(src + 2u + 3u * i);
        const uint8_t val = src[2u + 3u * i + 2u];
        if (off >= expected_len || val == 0u || (i > 0u && off <= prev_off)) return false;
        out[off] = val;
        prev_off = off;
    }
    return true;
}

// Direct zero-skipping batched GEMM on kGnoCodecSparsePage:
// X is row-major (cols x batch_cols), Y is row-major (rows x batch_cols).
inline void direct_gemm_sparse_page(const uint8_t* src, uint32_t src_len,
                                    uint64_t page_start, uint32_t cols,
                                    const uint8_t* X, uint32_t batch_cols,
                                    int64_t* Y) noexcept {
    if (src_len < 2u) return;
    const uint32_t nnz = gno_wire::get_u16(src);
    for (uint32_t i = 0; i < nnz; ++i) {
        const uint32_t off = gno_wire::get_u16(src + 2u + 3u * i);
        const int64_t a = int64_t(signed_byte(src[2u + 3u * i + 2u]));
        const uint64_t gpos = page_start + off;
        const uint32_t r = uint32_t(gpos / cols);
        const uint32_t c = uint32_t(gpos % cols);
        int64_t* y_row = Y + size_t(r) * batch_cols;
        const uint8_t* x_row = X + size_t(c) * batch_cols;
        for (uint32_t k = 0; k < batch_cols; ++k) {
            y_row[k] += a * int64_t(signed_byte(x_row[k]));
        }
    }
}

// ============================================================================
// 4. Exact Integer Skeleton Low-Rank Basis & Page Codec (kGnoCodecLowRankPage)
// Algebraic identity (100% exact in Z, zero rounding error):
//   D * M[r, c] = sum_{t=0}^{rank-1} U[r, t] * V[t, c] + Delta[r, c]
// Therefore for ANY input matrix X (cols x K):
//   Y[r, k] = (sum_t U[r, t] * (V * X)[t, k] + sum_{c: Delta!=0} Delta[r,c] * X[c,k]) / D
// where the numerator is mathematically guaranteed to be divisible by D.
// ============================================================================
struct GnoLowRankBasis {
    bool valid = false;
    uint32_t rank = 0;             // 1..4
    uint32_t cols = 0;
    int64_t denom = 1;             // Positive exact integer denominator D
    std::vector<int8_t> V;         // rank x cols (row-major)
    std::vector<uint32_t> pivot_cols; // rank pivot column indices
    std::vector<int64_t> adj_signed;  // rank x rank = sgn(det S) * adj(S)
    int64_t raw_denom = 1;            // |det(S)| before gcd reduction

    uint64_t byte_size() const noexcept {
        return valid ? (16u + uint64_t(V.size())) : 0u;
    }
};

// Exact integer determinant for r x r matrix (1 <= r <= 4)
inline int64_t det_small(const int64_t m[4][4], uint32_t r) noexcept {
    if (r == 1u) return m[0][0];
    if (r == 2u) return m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if (r == 3u) {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }
    int64_t d = 0;
    for (uint32_t c = 0; c < 4u; ++c) {
        int64_t sub[4][4]{};
        for (uint32_t i = 1u; i < 4u; ++i) {
            uint32_t sc = 0;
            for (uint32_t j = 0; j < 4u; ++j) {
                if (j == c) continue;
                sub[i - 1u][sc++] = m[i][j];
            }
        }
        const int64_t term = m[0][c] * det_small(sub, 3u);
        d += (c & 1u) ? -term : term;
    }
    return d;
}

inline void adjugate_small(const int64_t m[4][4], uint32_t r, int64_t adj[4][4]) noexcept {
    if (r == 1u) {
        adj[0][0] = 1;
        return;
    }
    for (uint32_t i = 0; i < r; ++i) {
        for (uint32_t j = 0; j < r; ++j) {
            int64_t sub[4][4]{};
            uint32_t sr = 0;
            for (uint32_t rr = 0; rr < r; ++rr) {
                if (rr == i) continue;
                uint32_t sc = 0;
                for (uint32_t cc = 0; cc < r; ++cc) {
                    if (cc == j) continue;
                    sub[sr][sc++] = m[rr][cc];
                }
                ++sr;
            }
            const int64_t cof = det_small(sub, r - 1u);
            adj[j][i] = ((i + j) & 1u) ? -cof : cof; // transpose for adjugate
        }
    }
}

// Greedy skeleton basis finder for INT8 matrix (rows x cols), max_rank <= 4.
inline GnoLowRankBasis fit_exact_lowrank_basis(const uint8_t* plain, uint32_t rows, uint32_t cols,
                                               uint32_t max_rank = 4u) {
    GnoLowRankBasis basis{};
    if (!plain || rows < 4u || cols < 4u || cols > kGnoPageSize || (kGnoPageSize % cols) != 0u) {
        return basis;
    }
    max_rank = std::min<uint32_t>(4u, std::min(max_rank, std::min(rows, cols)));

    // Use double working copy ONLY to pick linearly independent skeleton pivots (p, q).
    // Sample up to 64 evenly-spaced rows so fitting is O(64 * cols * r) and fast.
    const uint32_t sample_rows = std::min<uint32_t>(rows, 64u);
    std::vector<uint32_t> srow_idx(sample_rows);
    for (uint32_t i = 0; i < sample_rows; ++i) {
        srow_idx[i] = uint32_t((uint64_t(i) * rows) / sample_rows);
    }
    std::vector<double> R(size_t(sample_rows) * cols);
    for (uint32_t i = 0; i < sample_rows; ++i) {
        const uint8_t* src = plain + size_t(srow_idx[i]) * cols;
        for (uint32_t c = 0; c < cols; ++c) R[size_t(i) * cols + c] = double(signed_byte(src[c]));
    }

    std::vector<uint32_t> p_rows, p_cols;
    for (uint32_t k = 0; k < max_rank; ++k) {
        double best_abs = 0.0;
        uint32_t br = 0, bc = 0;
        for (uint32_t i = 0; i < sample_rows; ++i) {
            for (uint32_t c = 0; c < cols; ++c) {
                const double v = std::abs(R[size_t(i) * cols + c]);
                if (v > best_abs) {
                    best_abs = v;
                    br = i;
                    bc = c;
                }
            }
        }
        if (best_abs < 0.5) break;
        const double piv = R[size_t(br) * cols + bc];
        p_rows.push_back(srow_idx[br]);
        p_cols.push_back(bc);

        // Rank-1 Schur complement update
        std::vector<double> col_vec(sample_rows), row_vec(cols);
        for (uint32_t i = 0; i < sample_rows; ++i) col_vec[i] = R[size_t(i) * cols + bc] / piv;
        for (uint32_t c = 0; c < cols; ++c) row_vec[c] = R[size_t(br) * cols + c];
        for (uint32_t i = 0; i < sample_rows; ++i) {
            const double ci = col_vec[i];
            if (ci == 0.0) continue;
            double* rr = R.data() + size_t(i) * cols;
            for (uint32_t c = 0; c < cols; ++c) rr[c] -= ci * row_vec[c];
        }
    }

    const uint32_t r = uint32_t(p_rows.size());
    if (r == 0u) return basis;

    int64_t S[4][4]{};
    for (uint32_t i = 0; i < r; ++i) {
        for (uint32_t j = 0; j < r; ++j) {
            S[i][j] = int64_t(signed_byte(plain[size_t(p_rows[i]) * cols + p_cols[j]]));
        }
    }
    const int64_t det = det_small(S, r);
    if (det == 0 || std::abs(det) > (1LL << 26)) return basis;

    int64_t adj[4][4]{};
    adjugate_small(S, r, adj);
    const int64_t sgn = (det > 0) ? 1 : -1;
    const int64_t raw_D = (det > 0) ? det : -det;

    // Reduce D and adj_signed by their common GCD
    uint64_t g = uint64_t(raw_D);
    for (uint32_t i = 0; i < r; ++i) {
        for (uint32_t j = 0; j < r; ++j) {
            const int64_t v = sgn * adj[i][j];
            if (v != 0) g = gcd_u64(g, uint64_t(v < 0 ? -v : v));
        }
    }
    if (g == 0u) g = 1u;

    basis.valid = true;
    basis.rank = r;
    basis.cols = cols;
    basis.raw_denom = raw_D;
    basis.denom = raw_D / int64_t(g);
    basis.pivot_cols = p_cols;
    basis.adj_signed.resize(size_t(r) * r);
    for (uint32_t i = 0; i < r; ++i) {
        for (uint32_t j = 0; j < r; ++j) {
            basis.adj_signed[size_t(i) * r + j] = (sgn * adj[i][j]) / int64_t(g);
        }
    }
    basis.V.resize(size_t(r) * cols);
    for (uint32_t t = 0; t < r; ++t) {
        const uint8_t* prow = plain + size_t(p_rows[t]) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            basis.V[size_t(t) * cols + c] = int8_t(signed_byte(prow[c]));
        }
    }
    return basis;
}

// Page-local exact low-rank encoding against shared GnoLowRankBasis.
// Format:
//   [0] rank (u8)
//   [1] flags (u8: bit0 = u_is_i16, bit1 = delta_is_i16)
//   [2..3] num_rows (u16 LE)
//   [4..5] nnz_delta (u16 LE)
//   [6..] U matrix (num_rows * rank * (2 or 4) bytes LE)
//   [..]  nnz_delta records of (u16 page_off, i16 or i32 delta)
inline bool encode_lowrank_page(const GnoLowRankBasis& basis, const uint8_t* page_bytes,
                                uint32_t page_len, std::vector<uint8_t>& out) {
    out.clear();
    if (!basis.valid || !page_bytes || page_len == 0u || page_len > kGnoPageSize) return false;
    if ((page_len % basis.cols) != 0u) return false;
    const uint32_t num_rows = page_len / basis.cols;
    const uint32_t r = basis.rank;
    const uint32_t cols = basis.cols;

    std::vector<int32_t> U(size_t(num_rows) * r, 0);
    bool u_fits_i16 = true;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint8_t* row = page_bytes + size_t(i) * cols;
        for (uint32_t t = 0; t < r; ++t) {
            int64_t acc = 0;
            for (uint32_t l = 0; l < r; ++l) {
                acc += int64_t(signed_byte(row[basis.pivot_cols[l]])) *
                       basis.adj_signed[size_t(l) * r + t];
            }
            if (acc < -10000000LL || acc > 10000000LL) return false;
            if (acc < -32768LL || acc > 32767LL) u_fits_i16 = false;
            U[size_t(i) * r + t] = int32_t(acc);
        }
    }

    struct DeltaRec {
        uint16_t off;
        int32_t val;
    };
    std::vector<DeltaRec> deltas;
    bool d_fits_i16 = true;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint8_t* row = page_bytes + size_t(i) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            int64_t pred_scaled = 0;
            for (uint32_t t = 0; t < r; ++t) {
                pred_scaled += int64_t(U[size_t(i) * r + t]) * int64_t(basis.V[size_t(t) * cols + c]);
            }
            const int64_t target_scaled = basis.denom * int64_t(signed_byte(row[c]));
            const int64_t diff = target_scaled - pred_scaled;
            if (diff != 0) {
                if (diff < -10000000LL || diff > 10000000LL) return false;
                if (diff < -32768LL || diff > 32767LL) d_fits_i16 = false;
                deltas.push_back({uint16_t(i * cols + c), int32_t(diff)});
                // Early abort if already larger than raw
                if (deltas.size() * 4u >= page_len) return false;
            }
        }
    }

    const uint32_t u_elem_sz = u_fits_i16 ? 2u : 4u;
    const uint32_t d_elem_sz = d_fits_i16 ? 4u : 6u; // u16 off + i16/i32
    const uint32_t total = 6u + num_rows * r * u_elem_sz + uint32_t(deltas.size()) * d_elem_sz;
    if (total >= page_len) return false;

    out.resize(total);
    out[0] = uint8_t(r);
    out[1] = uint8_t((u_fits_i16 ? 1u : 0u) | (d_fits_i16 ? 2u : 0u));
    gno_wire::put_u16(out.data() + 2u, uint16_t(num_rows));
    gno_wire::put_u16(out.data() + 4u, uint16_t(deltas.size()));
    uint32_t pos = 6u;
    for (int32_t v : U) {
        if (u_fits_i16) {
            gno_wire::put_u16(out.data() + pos, uint16_t(int16_t(v)));
            pos += 2u;
        } else {
            gno_wire::put_u32(out.data() + pos, uint32_t(v));
            pos += 4u;
        }
    }
    for (const auto& d : deltas) {
        gno_wire::put_u16(out.data() + pos, d.off);
        pos += 2u;
        if (d_fits_i16) {
            gno_wire::put_u16(out.data() + pos, uint16_t(int16_t(d.val)));
            pos += 2u;
        } else {
            gno_wire::put_u32(out.data() + pos, uint32_t(d.val));
            pos += 4u;
        }
    }
    return true;
}

inline bool decode_lowrank_page(const GnoLowRankBasis& basis, const uint8_t* src, uint32_t src_len,
                                uint8_t* out, uint32_t expected_len) {
    if (!basis.valid || !src || !out || src_len < 6u || expected_len == 0u ||
        expected_len > kGnoPageSize || (expected_len % basis.cols) != 0u) {
        return false;
    }
    const uint32_t r = src[0];
    const uint8_t flags = src[1];
    const bool u_is_i16 = (flags & 1u) != 0u;
    const bool d_is_i16 = (flags & 2u) != 0u;
    const uint32_t num_rows = gno_wire::get_u16(src + 2u);
    const uint32_t nnz_delta = gno_wire::get_u16(src + 4u);
    if (r != basis.rank || num_rows * basis.cols != expected_len) return false;

    const uint32_t u_elem_sz = u_is_i16 ? 2u : 4u;
    const uint32_t d_elem_sz = d_is_i16 ? 4u : 6u;
    if (src_len != 6u + num_rows * r * u_elem_sz + nnz_delta * d_elem_sz) return false;

    // Decode U
    std::vector<int64_t> U(size_t(num_rows) * r);
    uint32_t pos = 6u;
    for (size_t i = 0; i < U.size(); ++i) {
        if (u_is_i16) {
            U[i] = int64_t(int16_t(gno_wire::get_u16(src + pos)));
            pos += 2u;
        } else {
            U[i] = int64_t(int32_t(gno_wire::get_u32(src + pos)));
            pos += 4u;
        }
    }

    // Reconstruct scaled values into int64 buffer
    std::vector<int64_t> scaled(expected_len, 0);
    const uint32_t cols = basis.cols;
    for (uint32_t i = 0; i < num_rows; ++i) {
        for (uint32_t t = 0; t < r; ++t) {
            const int64_t uit = U[size_t(i) * r + t];
            const int8_t* vt = basis.V.data() + size_t(t) * cols;
            int64_t* srow = scaled.data() + size_t(i) * cols;
            for (uint32_t c = 0; c < cols; ++c) srow[c] += uit * int64_t(vt[c]);
        }
    }

    // Apply sparse exact scaled residuals
    for (uint32_t d = 0; d < nnz_delta; ++d) {
        const uint32_t off = gno_wire::get_u16(src + pos);
        pos += 2u;
        int64_t dv = 0;
        if (d_is_i16) {
            dv = int64_t(int16_t(gno_wire::get_u16(src + pos)));
            pos += 2u;
        } else {
            dv = int64_t(int32_t(gno_wire::get_u32(src + pos)));
            pos += 4u;
        }
        if (off >= expected_len) return false;
        scaled[off] += dv;
    }

    // Exact division by basis.denom
    for (uint32_t i = 0; i < expected_len; ++i) {
        if ((scaled[i] % basis.denom) != 0) return false;
        const int64_t q = scaled[i] / basis.denom;
        if (q < -128 || q > 127) return false;
        out[i] = uint8_t(int8_t(q));
    }
    return true;
}

// Direct batched GEMM on kGnoCodecLowRankPage using job-level precomputed P = V * X (rank x K).
// Zero 4 KiB page decompression; exact integer arithmetic.
inline bool direct_gemm_lowrank_page(const GnoLowRankBasis& basis, const uint8_t* src, uint32_t src_len,
                                     uint32_t first_row, const int64_t* proj_VX,
                                     const uint8_t* X, uint32_t batch_cols, int64_t* Y) noexcept {
    if (!basis.valid || !src || src_len < 6u) return false;
    const uint32_t r = src[0];
    const uint8_t flags = src[1];
    const bool u_is_i16 = (flags & 1u) != 0u;
    const bool d_is_i16 = (flags & 2u) != 0u;
    const uint32_t num_rows = gno_wire::get_u16(src + 2u);
    const uint32_t nnz_delta = gno_wire::get_u16(src + 4u);
    if (r != basis.rank) return false;

    const uint32_t u_elem_sz = u_is_i16 ? 2u : 4u;
    const uint32_t d_elem_sz = d_is_i16 ? 4u : 6u;
    if (src_len != 6u + num_rows * r * u_elem_sz + nnz_delta * d_elem_sz) return false;

    // Accumulate scaled Y_page (num_rows x batch_cols)
    std::vector<int64_t> acc(size_t(num_rows) * batch_cols, 0);
    uint32_t pos = 6u;
    for (uint32_t i = 0; i < num_rows; ++i) {
        int64_t* arow = acc.data() + size_t(i) * batch_cols;
        for (uint32_t t = 0; t < r; ++t) {
            int64_t uit = 0;
            if (u_is_i16) {
                uit = int64_t(int16_t(gno_wire::get_u16(src + pos)));
                pos += 2u;
            } else {
                uit = int64_t(int32_t(gno_wire::get_u32(src + pos)));
                pos += 4u;
            }
            if (uit == 0) continue;
            const int64_t* pt = proj_VX + size_t(t) * batch_cols;
            for (uint32_t k = 0; k < batch_cols; ++k) arow[k] += uit * pt[k];
        }
    }

    // Apply sparse exact scaled residuals
    const uint32_t cols = basis.cols;
    for (uint32_t d = 0; d < nnz_delta; ++d) {
        const uint32_t off = gno_wire::get_u16(src + pos);
        pos += 2u;
        int64_t dv = 0;
        if (d_is_i16) {
            dv = int64_t(int16_t(gno_wire::get_u16(src + pos)));
            pos += 2u;
        } else {
            dv = int64_t(int32_t(gno_wire::get_u32(src + pos)));
            pos += 4u;
        }
        const uint32_t i = off / cols;
        const uint32_t c = off % cols;
        if (i >= num_rows) return false;
        int64_t* arow = acc.data() + size_t(i) * batch_cols;
        const uint8_t* xrow = X + size_t(c) * batch_cols;
        for (uint32_t k = 0; k < batch_cols; ++k) arow[k] += dv * int64_t(signed_byte(xrow[k]));
    }

    // Exact division by basis.denom and store into Y
    for (uint32_t i = 0; i < num_rows; ++i) {
        int64_t* yrow = Y + size_t(first_row + i) * batch_cols;
        const int64_t* arow = acc.data() + size_t(i) * batch_cols;
        for (uint32_t k = 0; k < batch_cols; ++k) {
            if ((arow[k] % basis.denom) != 0) return false;
            yrow[k] += arow[k] / basis.denom;
        }
    }
    return true;
}

} // namespace gno_hybrid
} // namespace nse
