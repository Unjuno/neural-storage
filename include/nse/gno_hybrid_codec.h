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

// Fused single-pass streaming BlockLz decode-and-accumulate batched GEMM.
// Decodes LZ77 tokens into an uninitialized 4 KiB stack window (zero heap alloc)
// and streams completed row segments immediately into Y while hot in L1 cache,
// using exact int32_t page-local accumulation (max |4096 * 128 * 128| = 67M << INT32_MAX)
// with K=1 and K=8 SIMD-friendly register-tiled inner loops.
inline bool fused_gemm_block_lz(const uint8_t* src, uint32_t src_len,
                                uint64_t page_start, uint32_t expected_len,
                                uint32_t cols, const uint8_t* X, uint32_t K,
                                int64_t* Y, bool verify_crc = false,
                                uint32_t expected_crc = 0u) noexcept {
    if (!src || !X || !Y || expected_len == 0u || expected_len > kGnoPageSize || cols == 0u || K == 0u) {
        return false;
    }
    uint8_t win[kGnoPageSize];
    uint32_t ip = 0;
    uint32_t op = 0;
    uint32_t flushed = 0;
    uint32_t r = uint32_t(page_start / cols);
    uint32_t c = uint32_t(page_start % cols);
    int64_t* yrow = Y + size_t(r) * K;
    uint32_t next_flush = std::min(expected_len, cols - c);

    const auto* Xs = reinterpret_cast<const int8_t*>(X);

    auto flush_rows = [&]() noexcept {
        while (op >= next_flush && flushed < expected_len) {
            const uint32_t seg = next_flush - flushed;
            const auto* bp = reinterpret_cast<const int8_t*>(win + flushed);
            if (K == 1u) {
                int32_t acc = 0;
                const int8_t* xp = Xs + c;
                for (uint32_t i = 0; i < seg; ++i) {
                    acc += int32_t(bp[i]) * int32_t(xp[i]);
                }
                yrow[0] += int64_t(acc);
            } else if (K == 8u) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                int32_t a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                const int8_t* xp = Xs + size_t(c) * 8u;
                for (uint32_t i = 0; i < seg; ++i) {
                    const int32_t av = int32_t(bp[i]);
                    a0 += av * int32_t(xp[0]);
                    a1 += av * int32_t(xp[1]);
                    a2 += av * int32_t(xp[2]);
                    a3 += av * int32_t(xp[3]);
                    a4 += av * int32_t(xp[4]);
                    a5 += av * int32_t(xp[5]);
                    a6 += av * int32_t(xp[6]);
                    a7 += av * int32_t(xp[7]);
                    xp += 8u;
                }
                yrow[0] += int64_t(a0); yrow[1] += int64_t(a1);
                yrow[2] += int64_t(a2); yrow[3] += int64_t(a3);
                yrow[4] += int64_t(a4); yrow[5] += int64_t(a5);
                yrow[6] += int64_t(a6); yrow[7] += int64_t(a7);
            } else {
                for (uint32_t i = 0; i < seg; ++i) {
                    const int32_t av = int32_t(bp[i]);
                    const int8_t* xrow = Xs + size_t(c + i) * K;
                    uint32_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        yrow[k + 0u] += int64_t(av * int32_t(xrow[k + 0u]));
                        yrow[k + 1u] += int64_t(av * int32_t(xrow[k + 1u]));
                        yrow[k + 2u] += int64_t(av * int32_t(xrow[k + 2u]));
                        yrow[k + 3u] += int64_t(av * int32_t(xrow[k + 3u]));
                        yrow[k + 4u] += int64_t(av * int32_t(xrow[k + 4u]));
                        yrow[k + 5u] += int64_t(av * int32_t(xrow[k + 5u]));
                        yrow[k + 6u] += int64_t(av * int32_t(xrow[k + 6u]));
                        yrow[k + 7u] += int64_t(av * int32_t(xrow[k + 7u]));
                    }
                    for (; k < K; ++k) {
                        yrow[k] += int64_t(av * int32_t(xrow[k]));
                    }
                }
            }
            flushed = next_flush;
            c += seg;
            if (c == cols) {
                c = 0u;
                ++r;
                yrow += K;
            }
            next_flush = std::min(expected_len, flushed + (cols - c));
        }
    };

    while (ip < src_len) {
        const uint8_t tok = src[ip++];
        if ((tok & 0x80u) == 0u) {
            const uint32_t run = uint32_t(tok) + 1u;
            if (ip + run > src_len || op + run > expected_len) return false;
            std::memcpy(win + op, src + ip, run);
            ip += run;
            op += run;
        } else {
            if (ip + 2u > src_len) return false;
            const uint32_t mlen = 3u + uint32_t(tok & 0x7Fu);
            const uint32_t dist = uint32_t(src[ip]) | (uint32_t(src[ip + 1]) << 8);
            ip += 2u;
            if (dist == 0u || dist > op || op + mlen > expected_len) return false;
            if (dist == 1u) {
                std::memset(win + op, win[op - 1u], mlen);
            } else if (dist >= mlen) {
                std::memcpy(win + op, win + op - dist, mlen);
            } else {
                uint32_t rem = mlen;
                uint32_t dst_i = op;
                while (rem > 0u) {
                    const uint32_t chunk = std::min(rem, dist);
                    std::memcpy(win + dst_i, win + dst_i - dist, chunk);
                    dst_i += chunk;
                    rem -= chunk;
                }
            }
            op += mlen;
        }
        if (op >= next_flush) flush_rows();
    }
    if (op != expected_len) return false;
    if (flushed < expected_len) flush_rows();
    if (verify_crc && crc32(win, expected_len) != expected_crc) return false;
    return true;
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
    int64_t stack_acc[256]{};
    std::vector<int64_t> heap_acc;
    const size_t acc_sz = size_t(num_rows) * batch_cols;
    int64_t* acc_ptr = stack_acc;
    if (acc_sz > 256u) {
        heap_acc.assign(acc_sz, 0);
        acc_ptr = heap_acc.data();
    }
    uint32_t pos = 6u;
    for (uint32_t i = 0; i < num_rows; ++i) {
        int64_t* arow = acc_ptr + size_t(i) * batch_cols;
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
        int64_t* arow = acc_ptr + size_t(i) * batch_cols;
        const uint8_t* xrow = X + size_t(c) * batch_cols;
        for (uint32_t k = 0; k < batch_cols; ++k) arow[k] += dv * int64_t(signed_byte(xrow[k]));
    }

    // Exact division by basis.denom and store into Y
    for (uint32_t i = 0; i < num_rows; ++i) {
        int64_t* yrow = Y + size_t(first_row + i) * batch_cols;
        const int64_t* arow = acc_ptr + size_t(i) * batch_cols;
        for (uint32_t k = 0; k < batch_cols; ++k) {
            if ((arow[k] % basis.denom) != 0) return false;
            yrow[k] += arow[k] / basis.denom;
        }
    }
    return true;
}

// ============================================================================
// 5. Stride-2 Direct-Computable BytePlane Codec (kGnoCodecBytePlaneDirect)
// Splits a <= 4 KiB page into even-byte plane (s=0) and odd-byte plane (s=1).
// Each plane independently selects the smallest exact direct-computable mode:
//   0 = ModeSparse:   u8 base_val + u16 nnz + nnz * (u16 idx, u8 val)
//   1 = RleRuns:      u16 nruns + nruns * (u8 val, u8 len_minus_1)
//   2 = PeriodicRle:  u16 period + u16 nruns + u16 nnz_exc + runs + (u16 idx, u8 actual)
//   3 = RawPlane:     plen_s uncompressed bytes
// Header (4 B): [0]=mode0, [1]=mode1, [2..3]=u16 LE plane0_bytes
// Supports exact O(1)-interval direct batched GEMM via even/odd prefix sums
// for ALL matrix shapes (both even and odd cols) with zero 4 KiB decode.
// ============================================================================
constexpr uint8_t kBpModeSparse = 0u;
constexpr uint8_t kBpModeRle = 1u;
constexpr uint8_t kBpModePeriodicRle = 2u;
constexpr uint8_t kBpModeRaw = 3u;

namespace detail {

inline void encode_rle_bytes(const uint8_t* p, uint32_t n, std::vector<uint8_t>& runs_out,
                             uint32_t& nruns_out) {
    runs_out.clear();
    nruns_out = 0;
    uint32_t i = 0;
    while (i < n) {
        const uint8_t v = p[i];
        uint32_t len = 1u;
        while (i + len < n && len < 256u && p[i + len] == v) ++len;
        runs_out.push_back(v);
        runs_out.push_back(uint8_t(len - 1u));
        ++nruns_out;
        i += len;
    }
}

inline void encode_single_plane(const uint8_t* plane, uint32_t n, uint8_t& out_mode,
                                std::vector<uint8_t>& out_buf) {
    // Baseline: RawPlane
    out_mode = kBpModeRaw;
    out_buf.assign(plane, plane + n);

    // 1. ModeSparse: pick modal byte value
    std::array<uint16_t, 256> hist{};
    for (uint32_t i = 0; i < n; ++i) ++hist[plane[i]];
    uint8_t mode_val = 0;
    uint16_t mode_cnt = 0;
    for (uint32_t v = 0; v < 256u; ++v) {
        if (hist[v] > mode_cnt) {
            mode_cnt = hist[v];
            mode_val = uint8_t(v);
        }
    }
    const uint32_t nnz = n - uint32_t(mode_cnt);
    const uint32_t sparse_sz = 3u + 3u * nnz;
    if (sparse_sz < out_buf.size()) {
        out_mode = kBpModeSparse;
        out_buf.resize(sparse_sz);
        out_buf[0] = mode_val;
        gno_wire::put_u16(out_buf.data() + 1u, uint16_t(nnz));
        uint32_t pos = 3u;
        for (uint32_t i = 0; i < n; ++i) {
            if (plane[i] != mode_val) {
                gno_wire::put_u16(out_buf.data() + pos, uint16_t(i));
                out_buf[pos + 2u] = plane[i];
                pos += 3u;
            }
        }
    }

    // 2. RleRuns
    std::vector<uint8_t> runs;
    uint32_t nruns = 0;
    encode_rle_bytes(plane, n, runs, nruns);
    const uint32_t rle_sz = 2u + uint32_t(runs.size());
    if (rle_sz < out_buf.size()) {
        out_mode = kBpModeRle;
        out_buf.resize(rle_sz);
        gno_wire::put_u16(out_buf.data(), uint16_t(nruns));
        if (!runs.empty()) std::memcpy(out_buf.data() + 2u, runs.data(), runs.size());
    }

    // 3. PeriodicRle: test compact power-of-2 periods
    static constexpr uint32_t kPeriods[] = {8u, 16u, 32u, 64u, 128u, 256u};
    for (uint32_t per : kPeriods) {
        if (per >= n) break;
        std::vector<uint8_t> pruns;
        uint32_t pnruns = 0;
        encode_rle_bytes(plane, per, pruns, pnruns);
        uint32_t exc_cnt = 0;
        for (uint32_t i = per; i < n; ++i) {
            if (plane[i] != plane[i % per]) ++exc_cnt;
        }
        const uint32_t psz = 6u + uint32_t(pruns.size()) + 3u * exc_cnt;
        if (psz < out_buf.size()) {
            out_mode = kBpModePeriodicRle;
            out_buf.resize(psz);
            gno_wire::put_u16(out_buf.data() + 0u, uint16_t(per));
            gno_wire::put_u16(out_buf.data() + 2u, uint16_t(pnruns));
            gno_wire::put_u16(out_buf.data() + 4u, uint16_t(exc_cnt));
            uint32_t pos = 6u;
            if (!pruns.empty()) {
                std::memcpy(out_buf.data() + pos, pruns.data(), pruns.size());
                pos += uint32_t(pruns.size());
            }
            for (uint32_t i = per; i < n; ++i) {
                if (plane[i] != plane[i % per]) {
                    gno_wire::put_u16(out_buf.data() + pos, uint16_t(i));
                    out_buf[pos + 2u] = plane[i];
                    pos += 3u;
                }
            }
        }
    }
}

inline bool decode_single_plane(uint8_t mode, const uint8_t* src, uint32_t src_len,
                                uint8_t* out, uint32_t n) {
    switch (mode) {
        case kBpModeSparse: {
            if (src_len < 3u) return false;
            const uint8_t base_val = src[0];
            const uint32_t nnz = gno_wire::get_u16(src + 1u);
            if (src_len != 3u + 3u * nnz) return false;
            std::memset(out, base_val, n);
            uint32_t prev = 0;
            for (uint32_t i = 0; i < nnz; ++i) {
                const uint32_t idx = gno_wire::get_u16(src + 3u + 3u * i);
                const uint8_t val = src[3u + 3u * i + 2u];
                if (idx >= n || val == base_val || (i > 0u && idx <= prev)) return false;
                out[idx] = val;
                prev = idx;
            }
            return true;
        }
        case kBpModeRle: {
            if (src_len < 2u) return false;
            const uint32_t nruns = gno_wire::get_u16(src);
            if (src_len != 2u + 2u * nruns) return false;
            uint32_t op = 0;
            for (uint32_t r = 0; r < nruns; ++r) {
                const uint8_t val = src[2u + 2u * r];
                const uint32_t rlen = uint32_t(src[2u + 2u * r + 1u]) + 1u;
                if (op + rlen > n) return false;
                std::memset(out + op, val, rlen);
                op += rlen;
            }
            return op == n;
        }
        case kBpModePeriodicRle: {
            if (src_len < 6u) return false;
            const uint32_t per = gno_wire::get_u16(src + 0u);
            const uint32_t nruns = gno_wire::get_u16(src + 2u);
            const uint32_t nnz_exc = gno_wire::get_u16(src + 4u);
            if (per == 0u || per > n) return false;
            if (src_len != 6u + 2u * nruns + 3u * nnz_exc) return false;
            uint32_t op = 0;
            for (uint32_t r = 0; r < nruns; ++r) {
                const uint8_t val = src[6u + 2u * r];
                const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                if (op + rlen > per) return false;
                std::memset(out + op, val, rlen);
                op += rlen;
            }
            if (op != per) return false;
            for (uint32_t i = per; i < n; ++i) out[i] = out[i % per];
            const uint32_t exc_base = 6u + 2u * nruns;
            uint32_t prev = 0;
            for (uint32_t e = 0; e < nnz_exc; ++e) {
                const uint32_t idx = gno_wire::get_u16(src + exc_base + 3u * e);
                const uint8_t val = src[exc_base + 3u * e + 2u];
                if (idx >= n || (e > 0u && idx <= prev)) return false;
                out[idx] = val;
                prev = idx;
            }
            return true;
        }
        case kBpModeRaw:
            if (src_len != n) return false;
            std::memcpy(out, src, n);
            return true;
        default:
            return false;
    }
}

// Compiler-vectorizable K=8 / K-blocked inner accumulation helpers for BytePlaneDirect / BytePlaneDirect4.
// Preserve exact int64_t / int32_t arithmetic parity with zero UB.
inline void accum_prefix_diff_k(int64_t* dst, const int64_t* P, size_t pstride,
                                uint32_t c0, uint32_t c1, int64_t val, uint32_t K) noexcept {
    if (K == 1u) {
        dst[0] += val * (P[c1] - P[c0]);
        return;
    }
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const int64_t* pk0 = P + size_t(k) * pstride;
        const int64_t* pk1 = pk0 + pstride;
        const int64_t* pk2 = pk1 + pstride;
        const int64_t* pk3 = pk2 + pstride;
        const int64_t* pk4 = pk3 + pstride;
        const int64_t* pk5 = pk4 + pstride;
        const int64_t* pk6 = pk5 + pstride;
        const int64_t* pk7 = pk6 + pstride;
        dst[k + 0u] += val * (pk0[c1] - pk0[c0]);
        dst[k + 1u] += val * (pk1[c1] - pk1[c0]);
        dst[k + 2u] += val * (pk2[c1] - pk2[c0]);
        dst[k + 3u] += val * (pk3[c1] - pk3[c0]);
        dst[k + 4u] += val * (pk4[c1] - pk4[c0]);
        dst[k + 5u] += val * (pk5[c1] - pk5[c0]);
        dst[k + 6u] += val * (pk6[c1] - pk6[c0]);
        dst[k + 7u] += val * (pk7[c1] - pk7[c0]);
    }
    for (; k < K; ++k) {
        const int64_t* pk = P + size_t(k) * pstride;
        dst[k] += val * (pk[c1] - pk[c0]);
    }
}

// Exact signed-byte FMA for byte-plane deltas/weights in [-255, 255]:
// |coeff * x[k]| <= 255 * 128 = 32640 << INT32_MAX, so int32_t multiply is 100% overflow-free.
inline void accum_signed_fma_k(int64_t* dst, const uint8_t* xrow, int64_t coeff, uint32_t K) noexcept {
    const auto* xs = reinterpret_cast<const int8_t*>(xrow);
    if (K == 1u) {
        dst[0] += coeff * int64_t(xs[0]);
        return;
    }
    const int32_t c32 = int32_t(coeff);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        dst[k + 0u] += int64_t(c32 * int32_t(xs[k + 0u]));
        dst[k + 1u] += int64_t(c32 * int32_t(xs[k + 1u]));
        dst[k + 2u] += int64_t(c32 * int32_t(xs[k + 2u]));
        dst[k + 3u] += int64_t(c32 * int32_t(xs[k + 3u]));
        dst[k + 4u] += int64_t(c32 * int32_t(xs[k + 4u]));
        dst[k + 5u] += int64_t(c32 * int32_t(xs[k + 5u]));
        dst[k + 6u] += int64_t(c32 * int32_t(xs[k + 6u]));
        dst[k + 7u] += int64_t(c32 * int32_t(xs[k + 7u]));
    }
    for (; k < K; ++k) {
        dst[k] += int64_t(c32 * int32_t(xs[k]));
    }
}

inline void accum_vec_add_k(int64_t* dst, const int64_t* src, uint32_t K) noexcept {
    if (K == 1u) {
        dst[0] += src[0];
        return;
    }
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        dst[k + 0u] += src[k + 0u];
        dst[k + 1u] += src[k + 1u];
        dst[k + 2u] += src[k + 2u];
        dst[k + 3u] += src[k + 3u];
        dst[k + 4u] += src[k + 4u];
        dst[k + 5u] += src[k + 5u];
        dst[k + 6u] += src[k + 6u];
        dst[k + 7u] += src[k + 7u];
    }
    for (; k < K; ++k) {
        dst[k] += src[k];
    }
}

// Accumulate constant signed value `val` over plane `s` indices [t0, t1) into Y
// using O(1) prefix-sum queries on even/odd column prefix sums (exact for even AND odd cols).
inline void add_plane_interval(uint32_t s, uint32_t t0, uint32_t t1, int64_t val,
                               uint64_t page_start, uint32_t cols,
                               const int64_t* prefix_even, const int64_t* prefix_odd,
                               uint32_t K, int64_t* Y) noexcept {
    if (val == 0 || t0 >= t1) return;
    const uint64_t g_lo = page_start + uint64_t(2u * t0 + s);
    const uint64_t g_hi = page_start + uint64_t(2u * (t1 - 1u) + s) + 1u;
    const uint32_t r0 = uint32_t(g_lo / cols);
    const uint32_t r1 = uint32_t((g_hi - 1u) / cols);
    const size_t pstride = size_t(cols) + 1u;
    for (uint32_t r = r0; r <= r1; ++r) {
        const uint64_t r_start = uint64_t(r) * cols;
        const uint64_t seg_lo = std::max(g_lo, r_start);
        const uint64_t seg_hi = std::min(g_hi, r_start + cols);
        const uint32_t c0 = uint32_t(seg_lo - r_start);
        const uint32_t c1 = uint32_t(seg_hi - r_start);
        const uint32_t col_parity = s ^ uint32_t((r_start) & 1u);
        const int64_t* P = (col_parity == 0u) ? prefix_even : prefix_odd;
        accum_prefix_diff_k(Y + size_t(r) * K, P, pstride, c0, c1, val, K);
    }
}

inline bool direct_gemm_single_plane(uint32_t s, uint8_t mode, const uint8_t* src, uint32_t src_len,
                                     uint32_t plen_s, uint64_t page_start, uint32_t page_len,
                                     uint32_t cols, const int64_t* prefix_even,
                                     const int64_t* prefix_odd, const uint8_t* X,
                                     uint32_t K, int64_t* Y) noexcept {
    switch (mode) {
        case kBpModeSparse: {
            if (src_len < 3u) return false;
            const int64_t base_s = int64_t(signed_byte(src[0]));
            const uint32_t nnz = gno_wire::get_u16(src + 1u);
            if (src_len != 3u + 3u * nnz) return false;
            if (base_s != 0) {
                add_plane_interval(s, 0u, plen_s, base_s, page_start, cols, prefix_even, prefix_odd, K, Y);
            }
            for (uint32_t i = 0; i < nnz; ++i) {
                const uint32_t idx = gno_wire::get_u16(src + 3u + 3u * i);
                if (idx >= plen_s) return false;
                const int64_t delta = int64_t(signed_byte(src[3u + 3u * i + 2u])) - base_s;
                if (delta == 0) continue;
                const uint64_t gpos = page_start + uint64_t(2u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, delta, K);
            }
            return true;
        }
        case kBpModeRle: {
            if (src_len < 2u) return false;
            const uint32_t nruns = gno_wire::get_u16(src);
            if (src_len != 2u + 2u * nruns) return false;
            uint32_t t = 0;
            for (uint32_t r = 0; r < nruns; ++r) {
                const int64_t val = int64_t(signed_byte(src[2u + 2u * r]));
                const uint32_t rlen = uint32_t(src[2u + 2u * r + 1u]) + 1u;
                if (t + rlen > plen_s) return false;
                if (val != 0) {
                    add_plane_interval(s, t, t + rlen, val, page_start, cols, prefix_even, prefix_odd, K, Y);
                }
                t += rlen;
            }
            return t == plen_s;
        }
        case kBpModePeriodicRle: {
            if (src_len < 6u) return false;
            const uint32_t per = gno_wire::get_u16(src + 0u);
            const uint32_t nruns = gno_wire::get_u16(src + 2u);
            const uint32_t nnz_exc = gno_wire::get_u16(src + 4u);
            if (per == 0u || per > plen_s || src_len != 6u + 2u * nruns + 3u * nnz_exc) return false;

            // Unpack compact period template (<= 256 B) only if exceptions exist
            std::array<uint8_t, 256> tmpl{};
            if (nnz_exc > 0u) {
                uint32_t op = 0;
                for (uint32_t r = 0; r < nruns; ++r) {
                    const uint8_t v = src[6u + 2u * r];
                    const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                    if (op + rlen > per) return false;
                    std::memset(tmpl.data() + op, v, rlen);
                    op += rlen;
                }
                if (op != per) return false;
            }

            // Fast path: row-aligned page where 2*per divides cols -> identical row dot product!
            const uint32_t row_per_bytes = 2u * per;
            if ((cols % row_per_bytes) == 0u && (page_start % cols) == 0u && (page_len % cols) == 0u) {
                const uint32_t num_rows = page_len / cols;
                const uint32_t first_row = uint32_t(page_start / cols);
                const uint32_t reps_per_row = cols / row_per_bytes;
                const size_t pstride = size_t(cols) + 1u;
                const int64_t* P = (s == 0u) ? prefix_even : prefix_odd;
                int64_t stack_dot[64]{};
                std::vector<int64_t> heap_dot;
                int64_t* row_dot = stack_dot;
                if (K > 64u) {
                    heap_dot.assign(K, 0);
                    row_dot = heap_dot.data();
                }
                for (uint32_t rep = 0; rep < reps_per_row; ++rep) {
                    uint32_t t = rep * per;
                    for (uint32_t r = 0; r < nruns; ++r) {
                        const int64_t val = int64_t(signed_byte(src[6u + 2u * r]));
                        const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                        if (val != 0) {
                            const uint32_t c0 = 2u * t + s;
                            const uint32_t c1 = 2u * (t + rlen - 1u) + s + 1u;
                            accum_prefix_diff_k(row_dot, P, pstride, c0, c1, val, K);
                        }
                        t += rlen;
                    }
                }
                for (uint32_t i = 0; i < num_rows; ++i) {
                    accum_vec_add_k(Y + size_t(first_row + i) * K, row_dot, K);
                }
            } else {
                // General exact path for arbitrary shapes/alignments
                for (uint32_t base = 0; base < plen_s; base += per) {
                    uint32_t off = 0;
                    for (uint32_t r = 0; r < nruns; ++r) {
                        const int64_t val = int64_t(signed_byte(src[6u + 2u * r]));
                        const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                        const uint32_t t0 = base + off;
                        const uint32_t t1 = std::min(plen_s, t0 + rlen);
                        if (val != 0 && t0 < t1) {
                            add_plane_interval(s, t0, t1, val, page_start, cols,
                                               prefix_even, prefix_odd, K, Y);
                        }
                        off += rlen;
                        if (t1 == plen_s) break;
                    }
                }
            }

            // Apply sparse exceptions relative to periodic template
            const uint32_t exc_base = 6u + 2u * nruns;
            for (uint32_t e = 0; e < nnz_exc; ++e) {
                const uint32_t idx = gno_wire::get_u16(src + exc_base + 3u * e);
                if (idx >= plen_s) return false;
                const int64_t delta = int64_t(signed_byte(src[exc_base + 3u * e + 2u])) -
                                      int64_t(signed_byte(tmpl[idx % per]));
                if (delta == 0) continue;
                const uint64_t gpos = page_start + uint64_t(2u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, delta, K);
            }
            return true;
        }
        case kBpModeRaw: {
            if (src_len != plen_s) return false;
            for (uint32_t idx = 0; idx < plen_s; ++idx) {
                const int64_t a = int64_t(signed_byte(src[idx]));
                if (a == 0) continue;
                const uint64_t gpos = page_start + uint64_t(2u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, a, K);
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace detail

inline bool encode_byte_plane_direct(const uint8_t* src, uint32_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (!src || len < 4u || len > kGnoPageSize) return false;
    const uint32_t n0 = (len + 1u) / 2u;
    const uint32_t n1 = len / 2u;
    std::array<uint8_t, (kGnoPageSize + 1u) / 2u> p0{}, p1{};
    for (uint32_t i = 0; i < len; ++i) {
        if ((i & 1u) == 0u) p0[i >> 1] = src[i];
        else p1[i >> 1] = src[i];
    }
    uint8_t m0 = kBpModeRaw, m1 = kBpModeRaw;
    std::vector<uint8_t> b0, b1;
    detail::encode_single_plane(p0.data(), n0, m0, b0);
    detail::encode_single_plane(p1.data(), n1, m1, b1);
    const uint32_t total = 4u + uint32_t(b0.size()) + uint32_t(b1.size());
    if (total >= len) return false;
    out.resize(total);
    out[0] = m0;
    out[1] = m1;
    gno_wire::put_u16(out.data() + 2u, uint16_t(b0.size()));
    std::memcpy(out.data() + 4u, b0.data(), b0.size());
    std::memcpy(out.data() + 4u + b0.size(), b1.data(), b1.size());
    return true;
}

inline bool decode_byte_plane_direct(const uint8_t* src, uint32_t src_len,
                                     uint8_t* out, uint32_t expected_len) {
    if (!src || !out || src_len < 4u || expected_len < 4u || expected_len > kGnoPageSize) return false;
    const uint8_t m0 = src[0];
    const uint8_t m1 = src[1];
    const uint32_t sz0 = gno_wire::get_u16(src + 2u);
    if (4u + sz0 > src_len) return false;
    const uint32_t sz1 = src_len - 4u - sz0;
    const uint32_t n0 = (expected_len + 1u) / 2u;
    const uint32_t n1 = expected_len / 2u;
    std::array<uint8_t, (kGnoPageSize + 1u) / 2u> p0{}, p1{};
    if (!detail::decode_single_plane(m0, src + 4u, sz0, p0.data(), n0)) return false;
    if (!detail::decode_single_plane(m1, src + 4u + sz0, sz1, p1.data(), n1)) return false;
    for (uint32_t i = 0; i < expected_len; ++i) {
        out[i] = ((i & 1u) == 0u) ? p0[i >> 1] : p1[i >> 1];
    }
    return true;
}

inline bool direct_gemm_byte_plane_direct(const uint8_t* src, uint32_t src_len,
                                          uint64_t page_start, uint32_t page_len,
                                          uint32_t cols, const int64_t* prefix_even,
                                          const int64_t* prefix_odd, const uint8_t* X,
                                          uint32_t K, int64_t* Y) noexcept {
    if (!src || src_len < 4u || page_len < 4u || page_len > kGnoPageSize) return false;
    const uint8_t m0 = src[0];
    const uint8_t m1 = src[1];
    const uint32_t sz0 = gno_wire::get_u16(src + 2u);
    if (4u + sz0 > src_len) return false;
    const uint32_t sz1 = src_len - 4u - sz0;
    const uint32_t n0 = (page_len + 1u) / 2u;
    const uint32_t n1 = page_len / 2u;
    if (!detail::direct_gemm_single_plane(0u, m0, src + 4u, sz0, n0, page_start, page_len,
                                          cols, prefix_even, prefix_odd, X, K, Y)) {
        return false;
    }
    return detail::direct_gemm_single_plane(1u, m1, src + 4u + sz0, sz1, n1, page_start, page_len,
                                            cols, prefix_even, prefix_odd, X, K, Y);
}

// ============================================================================
// 6. Stride-4 Direct-Computable BytePlane Codec (kGnoCodecBytePlaneDirect4)
// Splits a <= 4 KiB page into 4 stride-4 byte planes (s = 0, 1, 2, 3) for
// FP32/INT32 weights, activations, KV-cache, and OS 32-bit page/metadata tables.
// Each plane independently selects the smallest exact direct-computable mode:
//   ModeSparse (0), RleRuns (1), PeriodicRle (2), or RawPlane (3).
// Header (10 B):
//   [0..3] modes[0..3]
//   [4..5] u16 LE sz0
//   [6..7] u16 LE sz1
//   [8..9] u16 LE sz2   (sz3 = src_len - 10 - sz0 - sz1 - sz2)
// Supports exact O(1)-interval zero-decode batched GEMM via mod-4 column prefix
// sums (lane = 0, 1, 2, 3) for ALL matrix shapes (cols % 4 == 0, 1, 2, 3).
// ============================================================================
namespace detail {

inline void add_plane4_interval(uint32_t s, uint32_t t0, uint32_t t1, int64_t val,
                                uint64_t page_start, uint32_t cols,
                                const int64_t* const prefix_mod4[4],
                                uint32_t K, int64_t* Y) noexcept {
    if (val == 0 || t0 >= t1) return;
    const uint64_t g_lo = page_start + uint64_t(4u * t0 + s);
    const uint64_t g_hi = page_start + uint64_t(4u * (t1 - 1u) + s) + 1u;
    const uint32_t r0 = uint32_t(g_lo / cols);
    const uint32_t r1 = uint32_t((g_hi - 1u) / cols);
    const size_t pstride = size_t(cols) + 1u;
    for (uint32_t r = r0; r <= r1; ++r) {
        const uint64_t r_start = uint64_t(r) * cols;
        const uint64_t seg_lo = std::max(g_lo, r_start);
        const uint64_t seg_hi = std::min(g_hi, r_start + cols);
        const uint32_t c0 = uint32_t(seg_lo - r_start);
        const uint32_t c1 = uint32_t(seg_hi - r_start);
        const uint32_t lane = uint32_t((page_start + uint64_t(s) - r_start) & 3u);
        const int64_t* P = prefix_mod4[lane];
        accum_prefix_diff_k(Y + size_t(r) * K, P, pstride, c0, c1, val, K);
    }
}

inline bool direct_gemm_single_plane4(uint32_t s, uint8_t mode, const uint8_t* src, uint32_t src_len,
                                      uint32_t plen_s, uint64_t page_start, uint32_t page_len,
                                      uint32_t cols, const int64_t* const prefix_mod4[4],
                                      const uint8_t* X, uint32_t K, int64_t* Y) noexcept {
    switch (mode) {
        case kBpModeSparse: {
            if (src_len < 3u) return false;
            const int64_t base_s = int64_t(signed_byte(src[0]));
            const uint32_t nnz = gno_wire::get_u16(src + 1u);
            if (src_len != 3u + 3u * nnz) return false;
            if (base_s != 0) {
                add_plane4_interval(s, 0u, plen_s, base_s, page_start, cols, prefix_mod4, K, Y);
            }
            for (uint32_t i = 0; i < nnz; ++i) {
                const uint32_t idx = gno_wire::get_u16(src + 3u + 3u * i);
                if (idx >= plen_s) return false;
                const int64_t delta = int64_t(signed_byte(src[3u + 3u * i + 2u])) - base_s;
                if (delta == 0) continue;
                const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, delta, K);
            }
            return true;
        }
        case kBpModeRle: {
            if (src_len < 2u) return false;
            const uint32_t nruns = gno_wire::get_u16(src);
            if (src_len != 2u + 2u * nruns) return false;
            uint32_t t = 0;
            for (uint32_t r = 0; r < nruns; ++r) {
                const int64_t val = int64_t(signed_byte(src[2u + 2u * r]));
                const uint32_t rlen = uint32_t(src[2u + 2u * r + 1u]) + 1u;
                if (t + rlen > plen_s) return false;
                if (val != 0) {
                    add_plane4_interval(s, t, t + rlen, val, page_start, cols, prefix_mod4, K, Y);
                }
                t += rlen;
            }
            return t == plen_s;
        }
        case kBpModePeriodicRle: {
            if (src_len < 6u) return false;
            const uint32_t per = gno_wire::get_u16(src + 0u);
            const uint32_t nruns = gno_wire::get_u16(src + 2u);
            const uint32_t nnz_exc = gno_wire::get_u16(src + 4u);
            if (per == 0u || per > plen_s || src_len != 6u + 2u * nruns + 3u * nnz_exc) return false;

            std::array<uint8_t, 256> tmpl{};
            if (nnz_exc > 0u) {
                uint32_t op = 0;
                for (uint32_t r = 0; r < nruns; ++r) {
                    const uint8_t v = src[6u + 2u * r];
                    const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                    if (op + rlen > per) return false;
                    std::memset(tmpl.data() + op, v, rlen);
                    op += rlen;
                }
                if (op != per) return false;
            }

            // Fast path: row-aligned page where 4*per divides cols -> identical row dot product!
            const uint32_t row_per_bytes = 4u * per;
            if ((cols % row_per_bytes) == 0u && (page_start % cols) == 0u && (page_len % cols) == 0u) {
                const uint32_t num_rows = page_len / cols;
                const uint32_t first_row = uint32_t(page_start / cols);
                const uint32_t reps_per_row = cols / row_per_bytes;
                const size_t pstride = size_t(cols) + 1u;
                const int64_t* P = prefix_mod4[s];
                int64_t stack_dot[64]{};
                std::vector<int64_t> heap_dot;
                int64_t* row_dot = stack_dot;
                if (K > 64u) {
                    heap_dot.assign(K, 0);
                    row_dot = heap_dot.data();
                }
                for (uint32_t rep = 0; rep < reps_per_row; ++rep) {
                    uint32_t t = rep * per;
                    for (uint32_t r = 0; r < nruns; ++r) {
                        const int64_t val = int64_t(signed_byte(src[6u + 2u * r]));
                        const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                        if (val != 0) {
                            const uint32_t c0 = 4u * t + s;
                            const uint32_t c1 = 4u * (t + rlen - 1u) + s + 1u;
                            accum_prefix_diff_k(row_dot, P, pstride, c0, c1, val, K);
                        }
                        t += rlen;
                    }
                }
                for (uint32_t i = 0; i < num_rows; ++i) {
                    accum_vec_add_k(Y + size_t(first_row + i) * K, row_dot, K);
                }
            } else {
                for (uint32_t base = 0; base < plen_s; base += per) {
                    uint32_t off = 0;
                    for (uint32_t r = 0; r < nruns; ++r) {
                        const int64_t val = int64_t(signed_byte(src[6u + 2u * r]));
                        const uint32_t rlen = uint32_t(src[6u + 2u * r + 1u]) + 1u;
                        const uint32_t t0 = base + off;
                        const uint32_t t1 = std::min(plen_s, t0 + rlen);
                        if (val != 0 && t0 < t1) {
                            add_plane4_interval(s, t0, t1, val, page_start, cols,
                                                prefix_mod4, K, Y);
                        }
                        off += rlen;
                        if (t1 == plen_s) break;
                    }
                }
            }

            const uint32_t exc_base = 6u + 2u * nruns;
            for (uint32_t e = 0; e < nnz_exc; ++e) {
                const uint32_t idx = gno_wire::get_u16(src + exc_base + 3u * e);
                if (idx >= plen_s) return false;
                const int64_t delta = int64_t(signed_byte(src[exc_base + 3u * e + 2u])) -
                                      int64_t(signed_byte(tmpl[idx % per]));
                if (delta == 0) continue;
                const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, delta, K);
            }
            return true;
        }
        case kBpModeRaw: {
            if (src_len != plen_s) return false;
            for (uint32_t idx = 0; idx < plen_s; ++idx) {
                const int64_t a = int64_t(signed_byte(src[idx]));
                if (a == 0) continue;
                const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                const uint32_t r = uint32_t(gpos / cols);
                const uint32_t c = uint32_t(gpos % cols);
                accum_signed_fma_k(Y + size_t(r) * K, X + size_t(c) * K, a, K);
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace detail

inline bool encode_byte_plane_direct4(const uint8_t* src, uint32_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (!src || len < 12u || len > kGnoPageSize) return false;
    std::array<std::array<uint8_t, (kGnoPageSize + 3u) / 4u>, 4> planes{};
    std::array<uint32_t, 4> ns{};
    for (uint32_t s = 0; s < 4u; ++s) {
        ns[s] = (len + 3u - s) / 4u;
    }
    for (uint32_t i = 0; i < len; ++i) {
        planes[i & 3u][i >> 2] = src[i];
    }
    std::array<uint8_t, 4> modes{kBpModeRaw, kBpModeRaw, kBpModeRaw, kBpModeRaw};
    std::array<std::vector<uint8_t>, 4> bufs;
    uint32_t total = 10u;
    for (uint32_t s = 0; s < 4u; ++s) {
        detail::encode_single_plane(planes[s].data(), ns[s], modes[s], bufs[s]);
        total += uint32_t(bufs[s].size());
    }
    if (total >= len) return false;
    out.resize(total);
    for (uint32_t s = 0; s < 4u; ++s) out[s] = modes[s];
    gno_wire::put_u16(out.data() + 4u, uint16_t(bufs[0].size()));
    gno_wire::put_u16(out.data() + 6u, uint16_t(bufs[1].size()));
    gno_wire::put_u16(out.data() + 8u, uint16_t(bufs[2].size()));
    uint32_t pos = 10u;
    for (uint32_t s = 0; s < 4u; ++s) {
        if (!bufs[s].empty()) {
            std::memcpy(out.data() + pos, bufs[s].data(), bufs[s].size());
            pos += uint32_t(bufs[s].size());
        }
    }
    return true;
}

inline bool decode_byte_plane_direct4(const uint8_t* src, uint32_t src_len,
                                      uint8_t* out, uint32_t expected_len) {
    if (!src || !out || src_len < 10u || expected_len < 12u || expected_len > kGnoPageSize) return false;
    const uint32_t sz0 = gno_wire::get_u16(src + 4u);
    const uint32_t sz1 = gno_wire::get_u16(src + 6u);
    const uint32_t sz2 = gno_wire::get_u16(src + 8u);
    if (10u + sz0 + sz1 + sz2 > src_len) return false;
    const uint32_t szs[4] = {sz0, sz1, sz2, src_len - 10u - sz0 - sz1 - sz2};
    const uint32_t offs[4] = {10u, 10u + sz0, 10u + sz0 + sz1, 10u + sz0 + sz1 + sz2};
    std::array<std::array<uint8_t, (kGnoPageSize + 3u) / 4u>, 4> planes{};
    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t ns = (expected_len + 3u - s) / 4u;
        if (!detail::decode_single_plane(src[s], src + offs[s], szs[s], planes[s].data(), ns)) {
            return false;
        }
    }
    for (uint32_t i = 0; i < expected_len; ++i) {
        out[i] = planes[i & 3u][i >> 2];
    }
    return true;
}

inline bool direct_gemm_byte_plane_direct4(const uint8_t* src, uint32_t src_len,
                                           uint64_t page_start, uint32_t page_len,
                                           uint32_t cols, const int64_t* const prefix_mod4[4],
                                           const uint8_t* X, uint32_t K, int64_t* Y) noexcept {
    if (!src || src_len < 10u || page_len < 12u || page_len > kGnoPageSize) return false;
    const uint32_t sz0 = gno_wire::get_u16(src + 4u);
    const uint32_t sz1 = gno_wire::get_u16(src + 6u);
    const uint32_t sz2 = gno_wire::get_u16(src + 8u);
    if (10u + sz0 + sz1 + sz2 > src_len) return false;
    const uint32_t szs[4] = {sz0, sz1, sz2, src_len - 10u - sz0 - sz1 - sz2};
    const uint32_t offs[4] = {10u, 10u + sz0, 10u + sz0 + sz1, 10u + sz0 + sz1 + sz2};
    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t ns = (page_len + 3u - s) / 4u;
        if (!detail::direct_gemm_single_plane4(s, src[s], src + offs[s], szs[s], ns,
                                               page_start, page_len, cols, prefix_mod4, X, K, Y)) {
            return false;
        }
    }
    return true;
}

} // namespace gno_hybrid
} // namespace nse
