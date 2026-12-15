#pragma once
#include "byte_plane.h"
#include "sparse_csr.h"
#include "structured_abi.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nse {

// ============================================================================
// H8a / H9b: 1-Kernel Fused Shared-Memory ExactLowRank CTA Architecture
//
// Shared tiling geometry between the exact CPU CTA functional simulator and
// the experimental CUDA kernels (src/structured_cuda.cu).
//
// Baseline (H8a, m_tiles_per_cta = 1):
//   Each 2D CTA (bx, by) covers:
//     - M-tile: rows [by * kFusedLrTileM, min(rows, (by + 1) * kFusedLrTileM))
//     - K-tile: cols [bx * kFusedLrTileK, min(k_cols, (bx + 1) * kFusedLrTileK))
//
// Persistent-CTA Z-Reuse (H9b, m_tiles_per_cta >= 1):
//   Each 2D CTA (bx, by) computes Z_smem[8][64] (4 KiB) ONCE, synchronizes ONCE,
//   and loops over mt in [0, m_tiles_per_cta) covering row tiles:
//     m_base = (by * m_tiles_per_cta + mt) * kFusedLrTileM (breaking at rows),
//   reusing the exact same Z_smem across all row tiles to cut V^T * X
//   replication by up to m_tiles_per_cta while keeping 0 global Z bytes.
//
// Stage 1: Cooperative block projection into CTA-local shared memory:
//   Z_smem[t][lk] = sum_{j=0}^{cols-1} V[j, t] * to_i8(X[j, k0 + lk])
//   for t in [0, rank), lk in [0, k_tile).  (0 global-memory bytes for Z!)
//
// Stage 2: In-CTA fused reconstruction + exact sparse residual:
//   Y[i, k0 + lk] = (sum_{t=0}^{rank-1} U[i, t] * Z_smem[t][lk]) / D
//                 + sum_{p in row i} R_val[p] * to_i8(X[R_col[p], k0 + lk])
// ============================================================================

constexpr uint32_t kFusedLrTileM = 64;
constexpr uint32_t kFusedLrTileK = 64;
constexpr uint32_t kFusedLrMaxRank = 8;
constexpr uint32_t kFusedLrSmemBytes =
    kFusedLrMaxRank * kFusedLrTileK * sizeof(int64_t);

static_assert(kFusedLrSmemBytes == 4096,
              "Z_smem[8][64] of int64_t must occupy exactly 4096 bytes");

// Flat POD device-view struct (no STL, raw pointers only).
// Suitable for pass-by-value to CUDA kernels or CPU CTA simulation.
struct ExactLowRankDeviceView {
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;
    int64_t denominator;
    const int32_t* u;            // rows * rank (row-major)
    const int16_t* v;            // cols * rank (row-major: V[j, t] at j * rank + t)
    const uint32_t* res_row_ptr; // rows + 1 entries when nnz_res > 0, else nullptr
    const uint32_t* res_col_idx; // nnz_res entries when nnz_res > 0, else nullptr
    const int16_t* res_values;   // nnz_res entries when nnz_res > 0, else nullptr
    uint32_t nnz_res;
};

static_assert(std::is_trivially_copyable_v<ExactLowRankDeviceView>,
              "ExactLowRankDeviceView must be trivially copyable POD");

inline ExactLowRankDeviceView make_exact_lowrank_view(
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    int64_t denominator,
    const int32_t* u,
    const int16_t* v,
    const uint32_t* res_row_ptr = nullptr,
    const uint32_t* res_col_idx = nullptr,
    const int16_t* res_values = nullptr,
    uint32_t nnz_res = 0) noexcept {
    ExactLowRankDeviceView view{};
    view.rows = rows;
    view.cols = cols;
    view.rank = rank;
    view.denominator = denominator;
    view.u = u;
    view.v = v;
    view.res_row_ptr = res_row_ptr;
    view.res_col_idx = res_col_idx;
    view.res_values = res_values;
    view.nnz_res = nnz_res;
    return view;
}

struct FusedCtaLaunchConfig {
    uint32_t m_tiles_per_cta = 1;
};

// Closed-form SM-aware selector for persistent-CTA row-tile persistence factor.
// Chooses m_tiles_per_cta in [1, ceil(rows / 64)] to balance wave occupancy
// (grid_x * grid_y_eff <= sm_count when possible) against V^T * X replication
// across row-tile CTAs (capping grid_y_eff when k_cols is large or sm_count is small).
inline uint32_t select_fused_lowrank_m_tiles_per_cta(
    uint32_t rows,
    uint32_t k_cols,
    uint32_t sm_count) noexcept {
    if (rows == 0) return 1u;
    const uint32_t tiles_m = (rows + kFusedLrTileM - 1) / kFusedLrTileM;
    const uint32_t tiles_k =
        (k_cols == 0) ? 1u : ((k_cols + kFusedLrTileK - 1) / kFusedLrTileK);
    const uint32_t sm = (sm_count == 0) ? 1u : sm_count;
    // Cap grid_y_eff by both single-wave SM saturation and Z-projection replication cap.
    const uint32_t wave_gy = std::max<uint32_t>(1u, sm / tiles_k);
    const uint32_t rep_cap_gy = std::max<uint32_t>(1u, 4u / tiles_k);
    const uint32_t target_gy = std::min<uint32_t>(wave_gy, rep_cap_gy);
    const uint32_t m_tiles = (tiles_m + target_gy - 1) / target_gy;
    return std::max<uint32_t>(1u, std::min<uint32_t>(tiles_m, m_tiles));
}

struct FusedLowRankCtaStats {
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t smem_bytes_per_cta = 0;
    uint64_t global_z_bytes = 0;
    uint32_t kernel_launches = 0;
    uint32_t inter_kernel_syncs = 0;
    uint32_t m_tiles_per_cta = 1;
    uint64_t z_projections_computed = 0;
};

using FusedCtaStats = FusedLowRankCtaStats;

// Host-side decoded storage backing an ExactLowRankDeviceView extracted from a
// serialized StructuredBlobHeader + ExactLowRank payload.
struct ExactLowRankDecodedBlob {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t rank = 0;
    int64_t denominator = 1;
    uint8_t u_bytes = 4;
    uint8_t v_bytes = 2;
    bool col_u16 = true;
    std::vector<int32_t> u;
    std::vector<int16_t> v;
    std::vector<uint32_t> res_row_ptr;
    std::vector<uint32_t> res_col_idx;
    std::vector<int16_t> res_values;

    ExactLowRankDeviceView view() const noexcept {
        const uint32_t nnz = static_cast<uint32_t>(res_values.size());
        return make_exact_lowrank_view(
            rows,
            cols,
            rank,
            denominator,
            u.empty() ? nullptr : u.data(),
            v.empty() ? nullptr : v.data(),
            nnz ? res_row_ptr.data() : nullptr,
            nnz ? res_col_idx.data() : nullptr,
            nnz ? res_values.data() : nullptr,
            nnz);
    }
};

// Decodes and strictly validates a flat POD ExactLowRank serialized blob
// (supporting u_bytes in {1, 2, 4}, v_bytes in {1, 2}, col_u16 in {false, true},
// dual CRC-32, overflow safety, CSR validity, and rank <= kFusedLrMaxRank).
inline ExactLowRankDecodedBlob decode_exact_lowrank_blob_for_cta(
    const uint8_t* blob,
    size_t blob_size) {
    if (!blob) {
        throw std::invalid_argument("fused_lowrank_cta: null blob pointer");
    }
    const StructuredBlobHeader h = abi_detail::decode_and_verify_header(blob, blob_size);
    if (h.kind != uint8_t(StructuredKind::ExactLowRank)) {
        throw std::invalid_argument("fused_lowrank_cta: blob kind is not ExactLowRank");
    }
    if (h.rank == 0 || h.rank > kFusedLrMaxRank) {
        throw std::invalid_argument("fused_lowrank_cta: rank must be in [1, kFusedLrMaxRank]");
    }
    if (h.denominator <= 0 || h.denominator > (1ll << 30)) {
        throw std::invalid_argument("fused_lowrank_cta: invalid denominator");
    }

    const bool u16_col = (h.flags & kFlagColIdxU16) != 0;
    const bool u_i8 = (h.flags & kFlagUInt8) != 0;
    const bool u_i16 = (h.flags & kFlagUInt16) != 0;
    if (u_i8 && u_i16) {
        throw std::invalid_argument("fused_lowrank_cta: conflicting U width flags");
    }
    if (u16_col && h.cols > 65536u) {
        throw std::invalid_argument("fused_lowrank_cta: col_u16 flag with cols > 65536");
    }
    const uint8_t u_b = u_i8 ? 1 : (u_i16 ? 2 : 4);
    const uint8_t v_b = (h.flags & kFlagVInt8) ? 1 : 2;

    const uint64_t logical = struct_detail::checked_mul64(h.rows, h.cols);
    if (h.nnz > logical) {
        throw std::invalid_argument("fused_lowrank_cta: residual nnz exceeds matrix size");
    }

    const uint64_t u_elems = struct_detail::checked_mul64(h.rows, h.rank);
    const uint64_t v_elems = struct_detail::checked_mul64(h.cols, h.rank);
    uint64_t expected_payload = struct_detail::checked_add64(
        struct_detail::checked_mul64(u_elems, u_b),
        struct_detail::checked_mul64(v_elems, v_b));
    if (h.nnz > 0) {
        const uint64_t rp = struct_detail::checked_mul64(uint64_t(h.rows) + 1, 4);
        const uint64_t ci = struct_detail::checked_mul64(h.nnz, u16_col ? 2 : 4);
        const uint64_t rv = struct_detail::checked_mul64(h.nnz, 2);
        expected_payload = struct_detail::checked_add64(
            expected_payload,
            struct_detail::checked_add64(rp, struct_detail::checked_add64(ci, rv)));
    }
    if (h.payload_bytes != expected_payload) {
        throw std::invalid_argument("fused_lowrank_cta: payload length mismatch");
    }

    ExactLowRankDecodedBlob out;
    out.rows = h.rows;
    out.cols = h.cols;
    out.rank = h.rank;
    out.denominator = h.denominator;
    out.u_bytes = u_b;
    out.v_bytes = v_b;
    out.col_u16 = u16_col;
    out.u.resize(size_t(u_elems));
    out.v.resize(size_t(v_elems));

    const uint8_t* p = blob + kStructuredHeaderBytes;
    uint64_t u_max = 0;
    for (size_t i = 0; i < out.u.size(); ++i) {
        int32_t val = 0;
        if (u_b == 1) {
            val = struct_detail::to_i8(*p);
            ++p;
        } else if (u_b == 2) {
            val = abi_detail::get_i16(p);
            p += 2;
        } else {
            val = abi_detail::get_i32(p);
            p += 4;
        }
        out.u[i] = val;
        const uint64_t av = uint64_t(val < 0 ? -int64_t(val) : int64_t(val));
        if (av > u_max) u_max = av;
    }

    uint64_t v_max = 0;
    for (size_t i = 0; i < out.v.size(); ++i) {
        int16_t val = 0;
        if (v_b == 1) {
            val = struct_detail::to_i8(*p);
            ++p;
        } else {
            val = abi_detail::get_i16(p);
            p += 2;
        }
        out.v[i] = val;
        const uint64_t av = uint64_t(val < 0 ? -int32_t(val) : int32_t(val));
        if (av > v_max) v_max = av;
    }

    if (!struct_detail::check_lowrank_overflow_safe(out.rank, out.cols, u_max, v_max)) {
        throw std::invalid_argument("fused_lowrank_cta: exceeds int64 overflow bound");
    }

    if (h.nnz > 0) {
        out.res_row_ptr.resize(size_t(h.rows) + 1);
        out.res_col_idx.resize(h.nnz);
        out.res_values.resize(h.nnz);
        for (size_t i = 0; i < out.res_row_ptr.size(); ++i, p += 4) {
            out.res_row_ptr[i] = abi_detail::get_u32(p);
        }
        if (out.res_row_ptr[0] != 0 || out.res_row_ptr[h.rows] != h.nnz) {
            throw std::invalid_argument("fused_lowrank_cta: invalid res_row_ptr endpoints");
        }
        for (uint32_t r = 0; r < h.rows; ++r) {
            if (out.res_row_ptr[r] > out.res_row_ptr[size_t(r) + 1]) {
                throw std::invalid_argument("fused_lowrank_cta: non-monotonic res_row_ptr");
            }
        }
        if (u16_col) {
            for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                out.res_col_idx[i] = abi_detail::get_u16(p);
                if (out.res_col_idx[i] >= h.cols) {
                    throw std::invalid_argument("fused_lowrank_cta: residual col out of bounds");
                }
            }
        } else {
            for (uint32_t i = 0; i < h.nnz; ++i, p += 4) {
                out.res_col_idx[i] = abi_detail::get_u32(p);
                if (out.res_col_idx[i] >= h.cols) {
                    throw std::invalid_argument("fused_lowrank_cta: residual col out of bounds");
                }
            }
        }
        for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
            out.res_values[i] = abi_detail::get_i16(p);
        }
        for (uint32_t r = 0; r < h.rows; ++r) {
            const uint32_t begin = out.res_row_ptr[r];
            const uint32_t end = out.res_row_ptr[size_t(r) + 1];
            for (uint32_t i = begin + 1; i < end; ++i) {
                if (out.res_col_idx[i] <= out.res_col_idx[i - 1]) {
                    throw std::invalid_argument("fused_lowrank_cta: unsorted or duplicate residual col");
                }
            }
        }
    }

    return out;
}

// Persistent-CTA exact CPU functional simulator operating directly on
// ExactLowRankDeviceView. Mirrors gemm_exact_lowrank_fused1k_persistent_kernel:
// each CTA computes z_smem[8][64] ONCE, synchronizes ONCE, and loops over
// mt in [0, cfg.m_tiles_per_cta) row tiles reusing the exact same z_smem.
inline void fused_lowrank_gemm_cta_persistent_view_cpu(
    const ExactLowRankDeviceView& view,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    FusedCtaLaunchConfig cfg = {},
    FusedLowRankCtaStats* stats = nullptr) {
    if (cfg.m_tiles_per_cta == 0) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: m_tiles_per_cta must be >= 1");
    }
    if (!view.rows || !view.cols || !k_cols) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: zero dimension");
    }
    if (!view.rank || view.rank > kFusedLrMaxRank) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: rank out of [1, 8]");
    }
    if (view.denominator <= 0) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: non-positive denominator");
    }
    if (!view.u || !view.v || !x || !y) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: null buffer pointer");
    }
    if (view.nnz_res > 0 && (!view.res_row_ptr || !view.res_col_idx || !view.res_values)) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_view_cpu: null residual buffer");
    }
    (void)struct_detail::checked_mul64(view.rows, k_cols);
    (void)struct_detail::checked_mul64(view.cols, k_cols);

    const uint32_t grid_x = (k_cols + kFusedLrTileK - 1) / kFusedLrTileK;
    const uint32_t total_m_tiles = (view.rows + kFusedLrTileM - 1) / kFusedLrTileM;
    const uint32_t grid_y =
        (total_m_tiles + cfg.m_tiles_per_cta - 1) / cfg.m_tiles_per_cta;
    uint64_t z_projections_computed = 0;

    for (uint32_t by = 0; by < grid_y; ++by) {
        for (uint32_t bx = 0; bx < grid_x; ++bx) {
            const uint32_t k0 = bx * kFusedLrTileK;
            const uint32_t k_tile = std::min<uint32_t>(kFusedLrTileK, k_cols - k0);

            // CTA-local shared memory tile: 8 * 64 * 8 B = 4,096 B
            int64_t z_smem[kFusedLrMaxRank][kFusedLrTileK];
            for (uint32_t t = 0; t < view.rank; ++t) {
                for (uint32_t lk = 0; lk < k_tile; ++lk) {
                    z_smem[t][lk] = 0;
                }
            }

            // Stage 1: Compute Z_smem[t][lk] = sum_j V[j, t] * to_i8(X[j, k0 + lk]) ONCE per CTA.
            for (uint32_t j = 0; j < view.cols; ++j) {
                const int16_t* vj = view.v + size_t(j) * view.rank;
                const uint8_t* xj = x + size_t(j) * k_cols + k0;
                for (uint32_t t = 0; t < view.rank; ++t) {
                    const int64_t vjt = int64_t(vj[t]);
                    if (vjt == 0) continue;
                    int64_t* zt = z_smem[t];
                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                        zt[lk] += vjt * int64_t(struct_detail::to_i8(xj[lk]));
                    }
                }
            }
            ++z_projections_computed;

            // Stage 2: Loop across m_tiles_per_cta row tiles, reusing z_smem.
            for (uint32_t mt = 0; mt < cfg.m_tiles_per_cta; ++mt) {
                const uint64_t m_base64 =
                    (uint64_t(by) * cfg.m_tiles_per_cta + mt) * kFusedLrTileM;
                if (m_base64 >= view.rows) break;
                const uint32_t r0 = static_cast<uint32_t>(m_base64);
                const uint32_t m_tile = std::min<uint32_t>(kFusedLrTileM, view.rows - r0);

                for (uint32_t li = 0; li < m_tile; ++li) {
                    const uint32_t i = r0 + li;
                    const int32_t* ui = view.u + size_t(i) * view.rank;
                    int64_t* yi = y + size_t(i) * k_cols + k0;

                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                        int64_t acc = 0;
                        for (uint32_t t = 0; t < view.rank; ++t) {
                            acc += int64_t(ui[t]) * z_smem[t][lk];
                        }
                        if (view.denominator != 1) {
                            if ((acc % view.denominator) != 0) {
                                throw std::invalid_argument(
                                    "fused_lowrank_gemm_cta_persistent_view_cpu: exact divisibility invariant violated");
                            }
                            acc /= view.denominator;
                        }
                        if (view.nnz_res > 0) {
                            const uint32_t p_begin = view.res_row_ptr[i];
                            const uint32_t p_end = view.res_row_ptr[size_t(i) + 1];
                            for (uint32_t p = p_begin; p < p_end; ++p) {
                                const uint32_t col = view.res_col_idx[p];
                                acc += int64_t(view.res_values[p]) *
                                       int64_t(struct_detail::to_i8(x[size_t(col) * k_cols + k0 + lk]));
                            }
                        }
                        yi[lk] = acc;
                    }
                }
            }
        }
    }

    if (stats) {
        stats->grid_x = grid_x;
        stats->grid_y = grid_y;
        stats->smem_bytes_per_cta = kFusedLrSmemBytes;
        stats->global_z_bytes = 0;
        stats->kernel_launches = 1;
        stats->inter_kernel_syncs = 0;
        stats->m_tiles_per_cta = cfg.m_tiles_per_cta;
        stats->z_projections_computed = z_projections_computed;
    }
}

// Exact CPU CTA functional simulator operating directly on ExactLowRankDeviceView.
// Mirrors gemm_exact_lowrank_fused1k_kernel's exact 2D grid (m_tiles_per_cta = 1)
// and shared-memory Z_smem[8][64] tiling.
inline void fused_lowrank_gemm_cta_view_cpu(
    const ExactLowRankDeviceView& view,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    FusedLowRankCtaStats* stats = nullptr) {
    fused_lowrank_gemm_cta_persistent_view_cpu(view, x, k_cols, y, FusedCtaLaunchConfig{1}, stats);
}

// End-to-end 1-kernel CTA simulator from a flat POD ExactLowRank ABI blob
// (backward-compatible H8a entry point, m_tiles_per_cta = 1).
inline void fused_lowrank_gemm_cta_cpu(
    const uint8_t* blob,
    size_t blob_size,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    FusedLowRankCtaStats* stats = nullptr) {
    const ExactLowRankDecodedBlob decoded = decode_exact_lowrank_blob_for_cta(blob, blob_size);
    fused_lowrank_gemm_cta_view_cpu(decoded.view(), x, k_cols, y, stats);
}

// End-to-end persistent-CTA 1-kernel simulator from a flat POD ExactLowRank
// ABI blob with signed int8_t input pointer (H9b entry point).
inline void fused_exact_lowrank_gemm_cta_persistent(
    const uint8_t* blob,
    size_t blob_size,
    const int8_t* x,
    uint32_t k_cols,
    int64_t* y,
    FusedCtaLaunchConfig cfg = {},
    FusedCtaStats* stats = nullptr) {
    if (cfg.m_tiles_per_cta == 0) {
        throw std::invalid_argument("fused_exact_lowrank_gemm_cta_persistent: m_tiles_per_cta must be >= 1");
    }
    const ExactLowRankDecodedBlob decoded = decode_exact_lowrank_blob_for_cta(blob, blob_size);
    fused_lowrank_gemm_cta_persistent_view_cpu(
        decoded.view(),
        reinterpret_cast<const uint8_t*>(x),
        k_cols,
        y,
        cfg,
        stats);
}

// Convenience uint8_t-typed counterpart to fused_lowrank_gemm_cta_cpu.
inline void fused_lowrank_gemm_cta_persistent_cpu(
    const uint8_t* blob,
    size_t blob_size,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    FusedCtaLaunchConfig cfg = {},
    FusedLowRankCtaStats* stats = nullptr) {
    if (cfg.m_tiles_per_cta == 0) {
        throw std::invalid_argument("fused_lowrank_gemm_cta_persistent_cpu: m_tiles_per_cta must be >= 1");
    }
    const ExactLowRankDecodedBlob decoded = decode_exact_lowrank_blob_for_cta(blob, blob_size);
    fused_lowrank_gemm_cta_persistent_view_cpu(decoded.view(), x, k_cols, y, cfg, stats);
}

// ============================================================================
// H10b: 1-Kernel Fused Shared-Memory BytePlane Unpack-GEMM CTA Architecture
//
// Models a 1-kernel fused CTA where each CTA owns `m_tiles_per_cta` tiles of M
// (each `tile_m` rows) and one `tile_k` of K, streaming X in `tile_n` chunks
// into CTA shared memory (`x_smem[tile_n][tile_k]`):
//   - Constant-plane skipping: precomputes tile column sums `sum_n x_smem[n][k]`
//     once in SMEM and adds `const_val * col_sum` without reading any weight
//     bytes from global memory.
//   - Active-plane on-the-fly unpack: Dense, SparseCSR, and ExactLowRank planes
//     are decoded directly in registers / CTA SMEM with 0 global decompression
//     buffer (global_bytes_written == M * K * sizeof(int64_t)).
// ============================================================================

constexpr uint32_t kFusedBpTileM = 64;
constexpr uint32_t kFusedBpTileK = 64;
constexpr uint32_t kFusedBpTileN = 64;
constexpr uint32_t kFusedBpMaxPlanes = 4;

// Flat POD device-view struct for Constant + Dense BytePlane CUDA kernels.
// Suitable for pass-by-value to CUDA kernels (src/structured_cuda.cu).
struct BytePlaneDeviceView {
    uint32_t rows;
    uint32_t cols;
    uint8_t stride; // 2 or 4; pcols = cols / stride
    uint8_t plane_codec[kFusedBpMaxPlanes];
    int8_t const_val[kFusedBpMaxPlanes];
    const uint8_t* dense_planes[kFusedBpMaxPlanes];
};

static_assert(std::is_trivially_copyable_v<BytePlaneDeviceView>,
              "BytePlaneDeviceView must be trivially copyable POD");

struct FusedBytePlaneCtaConfig {
    int32_t tile_m = 64;
    int32_t tile_k = 64;
    int32_t tile_n = 64;
    int32_t m_tiles_per_cta = 1;
};

struct FusedBytePlaneCtaStats {
    uint64_t global_bytes_read = 0;
    uint64_t global_bytes_written = 0;
    uint64_t smem_bytes_per_cta = 0;
    uint32_t cta_count = 0;
    uint32_t skipped_constant_planes = 0;
    uint32_t active_planes = 0;
    bool zero_global_decompression_bytes = true;
};

// Closed-form SM-aware selector for persistent-CTA BytePlane X_tile reuse.
// Chooses m_tiles_per_cta in [1, min(ceil(m / tile_m), max_m_tiles)] to balance
// SM wave occupancy against X_tile global/L2 read replication across row tiles.
inline int32_t select_fused_byteplane_m_tiles_per_cta(
    int32_t m,
    int32_t k,
    int32_t sm_count,
    int32_t tile_m = 64,
    int32_t tile_k = 64,
    int32_t max_m_tiles = 8) noexcept {
    if (m <= 0 || tile_m <= 0 || max_m_tiles <= 1) return 1;
    const int32_t eff_tile_k = (tile_k <= 0) ? 64 : tile_k;
    const int32_t tiles_m = (m + tile_m - 1) / tile_m;
    const int32_t tiles_k = (k <= 0) ? 1 : ((k + eff_tile_k - 1) / eff_tile_k);
    const int32_t sm = (sm_count <= 0) ? 1 : sm_count;
    // Preserve full SM wave occupancy (grid_x * grid_y_eff >= min(sm, tiles_m * tiles_k))
    // while fusing excess row tiles per CTA to maximize X_tile SMEM reuse.
    const int32_t target_gy = std::max<int32_t>(1, (sm + tiles_k - 1) / tiles_k);
    const int32_t m_tiles = (tiles_m + target_gy - 1) / target_gy;
    const int32_t cap = std::min<int32_t>(tiles_m, max_m_tiles);
    return std::max<int32_t>(1, std::min<int32_t>(cap, m_tiles));
}

namespace bp_cta_detail {

struct DecodedSparsePlane {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool col_u16 = true;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<int8_t> values;
};

inline DecodedSparsePlane decode_sparse_plane_blob(const uint8_t* data, size_t size) {
    const StructuredBlobHeader h = abi_detail::decode_and_verify_header(data, size);
    if (h.kind != uint8_t(StructuredKind::SparseCSR)) {
        throw std::invalid_argument("fused_byteplane_cta: sparse plane kind mismatch");
    }
    const bool u16 = (h.flags & kFlagColIdxU16) != 0;
    const uint64_t rp_bytes = struct_detail::checked_mul64(uint64_t(h.rows) + 1, 4);
    const uint64_t ci_bytes = struct_detail::checked_mul64(h.nnz, u16 ? 2 : 4);
    const uint64_t expected_payload = struct_detail::checked_add64(
        struct_detail::checked_add64(rp_bytes, ci_bytes), h.nnz);
    if (h.payload_bytes != expected_payload) {
        throw std::invalid_argument("fused_byteplane_cta: sparse plane payload mismatch");
    }
    DecodedSparsePlane out;
    out.rows = h.rows;
    out.cols = h.cols;
    out.col_u16 = u16;
    out.row_ptr.resize(size_t(h.rows) + 1);
    out.col_idx.resize(h.nnz);
    out.values.resize(h.nnz);

    const uint8_t* p = data + kStructuredHeaderBytes;
    for (size_t i = 0; i < out.row_ptr.size(); ++i, p += 4) {
        out.row_ptr[i] = abi_detail::get_u32(p);
    }
    if (u16) {
        for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
            out.col_idx[i] = abi_detail::get_u16(p);
        }
    } else {
        for (uint32_t i = 0; i < h.nnz; ++i, p += 4) {
            out.col_idx[i] = abi_detail::get_u32(p);
        }
    }
    for (uint32_t i = 0; i < h.nnz; ++i, ++p) {
        out.values[i] = struct_detail::to_i8(*p);
    }
    return out;
}

struct DecodedBytePlane {
    BytePlaneCodec codec = BytePlaneCodec::Dense;
    int8_t const_val = 0;
    std::vector<uint8_t> dense;
    DecodedSparsePlane sparse;
    ExactLowRankDecodedBlob lowrank;
};

struct DecodedBytePlaneMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t stride = 0;
    std::vector<DecodedBytePlane> planes;
};

inline DecodedBytePlaneMatrix decode_byteplane_for_cta(const BytePlaneMatrix& bp) {
    const std::vector<uint8_t> blob = bp.serialize();
    const StructuredBlobHeader h = abi_detail::decode_and_verify_header(blob.data(), blob.size());
    if (h.kind != uint8_t(StructuredKind::BytePlane)) {
        throw std::invalid_argument("fused_byteplane_cta: blob kind mismatch");
    }
    const uint8_t* p = blob.data() + kStructuredHeaderBytes;
    BytePlaneDescriptor d{};
    d.stride = p[0];
    for (int i = 0; i < 4; ++i) d.plane_codec[i] = p[1 + i];
    for (int i = 0; i < 4; ++i) d.const_val[i] = struct_detail::to_i8(p[5 + i]);
    for (int i = 0; i < 4; ++i) d.plane_bytes[i] = abi_detail::get_u32(p + 16 + 4 * i);

    DecodedBytePlaneMatrix out;
    out.rows = h.rows;
    out.cols = h.cols;
    out.stride = d.stride;
    out.planes.resize(d.stride);

    const uint8_t* cur = p + sizeof(BytePlaneDescriptor);
    for (uint8_t s = 0; s < d.stride; ++s) {
        const uint32_t len = d.plane_bytes[s];
        DecodedBytePlane pl;
        pl.codec = static_cast<BytePlaneCodec>(d.plane_codec[s]);
        if (pl.codec == BytePlaneCodec::Constant) {
            pl.const_val = d.const_val[s];
        } else if (pl.codec == BytePlaneCodec::Dense) {
            pl.dense.assign(cur, cur + len);
        } else if (pl.codec == BytePlaneCodec::SparseCSR) {
            pl.sparse = decode_sparse_plane_blob(cur, len);
        } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
            pl.lowrank = decode_exact_lowrank_blob_for_cta(cur, len);
        } else {
            throw std::invalid_argument("fused_byteplane_cta: unknown plane codec");
        }
        out.planes[s] = std::move(pl);
        cur += len;
    }
    return out;
}

} // namespace bp_cta_detail

// Exact 1-kernel fused BytePlane CTA CPU functional simulator.
// Supports ALL BytePlaneMatrix plane codecs (Constant, Dense, SparseCSR,
// ExactLowRank) with 100% bit-exact parity against dense int64 GEMM and
// 0 global decompression buffer writes.
inline void fused_byteplane_cta_gemm_cpu_sim(
    const BytePlaneMatrix& bp,
    const int8_t* x_nk,
    int32_t k,
    int64_t* y_mk,
    const FusedBytePlaneCtaConfig& cfg = {},
    FusedBytePlaneCtaStats* stats = nullptr) {
    if (!bp.rows() || !bp.cols() || !bp.stride()) {
        throw std::invalid_argument("fused_byteplane_cta_gemm_cpu_sim: empty BytePlaneMatrix");
    }
    if (!x_nk || !y_mk) {
        throw std::invalid_argument("fused_byteplane_cta_gemm_cpu_sim: null buffer pointer");
    }
    if (k <= 0) {
        throw std::invalid_argument("fused_byteplane_cta_gemm_cpu_sim: k must be > 0");
    }
    if (cfg.tile_m <= 0 || cfg.tile_k <= 0 || cfg.tile_n <= 0 || cfg.m_tiles_per_cta <= 0) {
        throw std::invalid_argument("fused_byteplane_cta_gemm_cpu_sim: invalid tile config");
    }

    const uint32_t rows = bp.rows();
    const uint32_t cols = bp.cols();
    const uint32_t k_cols = static_cast<uint32_t>(k);
    const uint8_t stride = bp.stride();
    const uint32_t pcols = cols / stride;

    (void)struct_detail::checked_mul64(rows, k_cols);
    (void)struct_detail::checked_mul64(cols, k_cols);

    const bp_cta_detail::DecodedBytePlaneMatrix decoded =
        bp_cta_detail::decode_byteplane_for_cta(bp);

    uint32_t skipped_constant_planes = 0;
    uint32_t active_planes = 0;
    uint32_t lowrank_plane_count = 0;
    for (uint8_t s = 0; s < stride; ++s) {
        if (decoded.planes[s].codec == BytePlaneCodec::Constant) {
            ++skipped_constant_planes;
        } else {
            ++active_planes;
            if (decoded.planes[s].codec == BytePlaneCodec::ExactLowRank) {
                ++lowrank_plane_count;
            }
        }
    }

    const uint32_t tile_m = static_cast<uint32_t>(cfg.tile_m);
    const uint32_t tile_k = static_cast<uint32_t>(cfg.tile_k);
    const uint32_t tile_n = static_cast<uint32_t>(cfg.tile_n);
    const uint32_t m_tiles_per_cta = static_cast<uint32_t>(cfg.m_tiles_per_cta);

    const uint32_t grid_x = (k_cols + tile_k - 1) / tile_k;
    const uint32_t total_m_tiles = (rows + tile_m - 1) / tile_m;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const uint32_t cta_count = grid_x * grid_y;

    const uint64_t x_smem_bytes = uint64_t(tile_n) * tile_k * sizeof(int8_t);
    const uint64_t col_sum_smem_bytes = uint64_t(stride) * tile_k * sizeof(int64_t);
    const uint64_t lr_z_smem_bytes =
        uint64_t(lowrank_plane_count) * kFusedLrMaxRank * tile_k * sizeof(int64_t);
    const uint64_t smem_bytes_per_cta = x_smem_bytes + col_sum_smem_bytes + lr_z_smem_bytes;

    uint64_t global_bytes_read = 0;
    uint64_t global_bytes_written = 0;

    std::vector<int8_t> x_smem(size_t(tile_n) * tile_k);
    std::vector<int64_t> col_sum_smem(size_t(stride) * tile_k);
    std::vector<std::vector<int64_t>> lr_z_smem(stride);

    for (uint32_t by = 0; by < grid_y; ++by) {
        const uint64_t r_start64 = uint64_t(by) * m_tiles_per_cta * tile_m;
        if (r_start64 >= rows) break;
        const uint32_t r_start = static_cast<uint32_t>(r_start64);
        const uint32_t r_end = static_cast<uint32_t>(
            std::min<uint64_t>(rows, r_start64 + uint64_t(m_tiles_per_cta) * tile_m));
        const uint32_t cta_rows = r_end - r_start;

        for (uint32_t bx = 0; bx < grid_x; ++bx) {
            const uint32_t k0 = bx * tile_k;
            const uint32_t k_tile = std::min<uint32_t>(tile_k, k_cols - k0);

            // Initialize CTA output slice in registers/accumulators.
            for (uint32_t r = r_start; r < r_end; ++r) {
                int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                std::fill_n(yr, k_tile, int64_t(0));
            }

            // Initialize CTA-local Z_smem for any ExactLowRank planes.
            for (uint8_t s = 0; s < stride; ++s) {
                if (decoded.planes[s].codec == BytePlaneCodec::ExactLowRank) {
                    const uint32_t rank = decoded.planes[s].lowrank.rank;
                    lr_z_smem[s].assign(size_t(rank) * k_tile, 0);
                }
            }

            // Account once per CTA for row_ptr reads of any SparseCSR planes.
            for (uint8_t s = 0; s < stride; ++s) {
                if (decoded.planes[s].codec == BytePlaneCodec::SparseCSR) {
                    global_bytes_read += uint64_t(cta_rows + 1) * sizeof(uint32_t);
                } else if (decoded.planes[s].codec == BytePlaneCodec::ExactLowRank) {
                    const auto& lr = decoded.planes[s].lowrank;
                    if (!lr.res_values.empty()) {
                        global_bytes_read += uint64_t(cta_rows + 1) * sizeof(uint32_t);
                    }
                }
            }

            // Stream X in tile_n chunks into CTA shared memory.
            for (uint32_t n0 = 0; n0 < cols; n0 += tile_n) {
                const uint32_t n_tile = std::min<uint32_t>(tile_n, cols - n0);

                // Cooperative load of x_smem[n_tile][k_tile].
                for (uint32_t ln = 0; ln < n_tile; ++ln) {
                    const int8_t* src = x_nk + size_t(n0 + ln) * k_cols + k0;
                    int8_t* dst = x_smem.data() + size_t(ln) * k_tile;
                    std::copy_n(src, k_tile, dst);
                }
                global_bytes_read += uint64_t(n_tile) * k_tile * sizeof(int8_t);

                // 1) Constant-plane skipping: compute SMEM column sum once, 0 weight reads!
                for (uint8_t s = 0; s < stride; ++s) {
                    const auto& pl = decoded.planes[s];
                    if (pl.codec != BytePlaneCodec::Constant) continue;
                    if (pl.const_val == 0) continue;

                    const uint32_t first_ln = (uint32_t(s) + stride - (n0 % stride)) % stride;
                    if (first_ln >= n_tile) continue;

                    int64_t* csum = col_sum_smem.data() + size_t(s) * tile_k;
                    std::fill_n(csum, k_tile, int64_t(0));
                    for (uint32_t ln = first_ln; ln < n_tile; ln += stride) {
                        const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                        for (uint32_t lk = 0; lk < k_tile; ++lk) {
                            csum[lk] += int64_t(xrow[lk]);
                        }
                    }
                    const int64_t c = int64_t(pl.const_val);
                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                        csum[lk] *= c;
                    }
                    for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                        const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                        if (r0_64 >= rows) break;
                        const uint32_t r0 = static_cast<uint32_t>(r0_64);
                        const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);
                        for (uint32_t li = 0; li < m_tile; ++li) {
                            int64_t* yr = y_mk + size_t(r0 + li) * k_cols + k0;
                            for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                yr[lk] += csum[lk];
                            }
                        }
                    }
                }

                // 2) Active-plane on-the-fly unpack directly in registers / SMEM.
                for (uint8_t s = 0; s < stride; ++s) {
                    const auto& pl = decoded.planes[s];
                    if (pl.codec == BytePlaneCodec::Constant) continue;

                    const uint32_t first_ln = (uint32_t(s) + stride - (n0 % stride)) % stride;
                    if (first_ln >= n_tile) continue;
                    const uint32_t j_begin = (n0 + first_ln) / stride;
                    const uint32_t j_count = 1u + (n_tile - 1u - first_ln) / stride;
                    const uint32_t j_end = j_begin + j_count;

                    if (pl.codec == BytePlaneCodec::Dense) {
                        global_bytes_read += uint64_t(cta_rows) * j_count * sizeof(uint8_t);
                        for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                            const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                            if (r0_64 >= rows) break;
                            const uint32_t r0 = static_cast<uint32_t>(r0_64);
                            const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);
                            for (uint32_t li = 0; li < m_tile; ++li) {
                                const uint32_t r = r0 + li;
                                const uint8_t* prow = pl.dense.data() + size_t(r) * pcols;
                                int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                                for (uint32_t ln = first_ln, j = j_begin; j < j_end; ln += stride, ++j) {
                                    const int64_t a = int64_t(struct_detail::to_i8(prow[j]));
                                    const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                        yr[lk] += a * int64_t(xrow[lk]);
                                    }
                                }
                            }
                        }
                    } else if (pl.codec == BytePlaneCodec::SparseCSR) {
                        const auto& sp = pl.sparse;
                        const uint64_t entry_bytes = 1u + (sp.col_u16 ? 2u : 4u);
                        for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                            const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                            if (r0_64 >= rows) break;
                            const uint32_t r0 = static_cast<uint32_t>(r0_64);
                            const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);
                            for (uint32_t li = 0; li < m_tile; ++li) {
                                const uint32_t r = r0 + li;
                                const uint32_t p_begin = sp.row_ptr[r];
                                const uint32_t p_end = sp.row_ptr[size_t(r) + 1];
                                auto it = std::lower_bound(
                                    sp.col_idx.begin() + ptrdiff_t(p_begin),
                                    sp.col_idx.begin() + ptrdiff_t(p_end),
                                    j_begin);
                                int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                                for (; it != sp.col_idx.begin() + ptrdiff_t(p_end) && *it < j_end; ++it) {
                                    const size_t idx = size_t(it - sp.col_idx.begin());
                                    const uint32_t j = *it;
                                    const uint32_t ln = j * stride + s - n0;
                                    const int64_t a = int64_t(sp.values[idx]);
                                    const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                        yr[lk] += a * int64_t(xrow[lk]);
                                    }
                                    global_bytes_read += entry_bytes;
                                }
                            }
                        }
                    } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                        const auto& lr = pl.lowrank;
                        const uint32_t rank = lr.rank;
                        global_bytes_read += uint64_t(j_count) * rank * lr.v_bytes;
                        for (uint32_t ln = first_ln, j = j_begin; j < j_end; ln += stride, ++j) {
                            const int16_t* vj = lr.v.data() + size_t(j) * rank;
                            const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                            for (uint32_t t = 0; t < rank; ++t) {
                                const int64_t vjt = int64_t(vj[t]);
                                if (vjt == 0) continue;
                                int64_t* zt = lr_z_smem[s].data() + size_t(t) * k_tile;
                                for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                    zt[lk] += vjt * int64_t(xrow[lk]);
                                }
                            }
                        }
                        if (!lr.res_values.empty()) {
                            const uint64_t res_entry_bytes = 2u + (lr.col_u16 ? 2u : 4u);
                            for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                                const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                                if (r0_64 >= rows) break;
                                const uint32_t r0 = static_cast<uint32_t>(r0_64);
                                const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);
                                for (uint32_t li = 0; li < m_tile; ++li) {
                                    const uint32_t r = r0 + li;
                                    const uint32_t p_begin = lr.res_row_ptr[r];
                                    const uint32_t p_end = lr.res_row_ptr[size_t(r) + 1];
                                    auto it = std::lower_bound(
                                        lr.res_col_idx.begin() + ptrdiff_t(p_begin),
                                        lr.res_col_idx.begin() + ptrdiff_t(p_end),
                                        j_begin);
                                    int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                                    for (; it != lr.res_col_idx.begin() + ptrdiff_t(p_end) && *it < j_end; ++it) {
                                        const size_t idx = size_t(it - lr.res_col_idx.begin());
                                        const uint32_t j = *it;
                                        const uint32_t ln = j * stride + s - n0;
                                        const int64_t rv = int64_t(lr.res_values[idx]);
                                        const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                                        for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                            yr[lk] += rv * int64_t(xrow[lk]);
                                        }
                                        global_bytes_read += res_entry_bytes;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Finalize ExactLowRank planes (U * Z_smem / D) once full N-reduction completes.
            for (uint8_t s = 0; s < stride; ++s) {
                const auto& pl = decoded.planes[s];
                if (pl.codec != BytePlaneCodec::ExactLowRank) continue;
                const auto& lr = pl.lowrank;
                const uint32_t rank = lr.rank;
                global_bytes_read += uint64_t(cta_rows) * rank * lr.u_bytes;
                for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                    const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                    if (r0_64 >= rows) break;
                    const uint32_t r0 = static_cast<uint32_t>(r0_64);
                    const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);
                    for (uint32_t li = 0; li < m_tile; ++li) {
                        const uint32_t r = r0 + li;
                        const int32_t* ur = lr.u.data() + size_t(r) * rank;
                        int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                        for (uint32_t lk = 0; lk < k_tile; ++lk) {
                            int64_t acc = 0;
                            for (uint32_t t = 0; t < rank; ++t) {
                                acc += int64_t(ur[t]) * lr_z_smem[s][size_t(t) * k_tile + lk];
                            }
                            if (lr.denominator != 1) {
                                if ((acc % lr.denominator) != 0) {
                                    throw std::invalid_argument(
                                        "fused_byteplane_cta_gemm_cpu_sim: low-rank divisibility violated");
                                }
                                acc /= lr.denominator;
                            }
                            yr[lk] += acc;
                        }
                    }
                }
            }

            global_bytes_written += uint64_t(cta_rows) * k_tile * sizeof(int64_t);
        }
    }

    if (stats) {
        stats->global_bytes_read = global_bytes_read;
        stats->global_bytes_written = global_bytes_written;
        stats->smem_bytes_per_cta = smem_bytes_per_cta;
        stats->cta_count = cta_count;
        stats->skipped_constant_planes = skipped_constant_planes;
        stats->active_planes = active_planes;
        stats->zero_global_decompression_bytes = true;
    }
}


// ============================================================================
// H11b: 1-Kernel Fused Shared-Memory SparseCSR Persistent-CTA Architecture
//       + Fused QKV Shared-X Multi-Projection CTA Simulator
//
// Models a 1-kernel fused CTA where each CTA owns `m_tiles_per_cta` tiles of M
// (each `tile_m` rows) and one `tile_k` of K:
//   - Caches accessed rows of X (or streams X tiles) in CTA shared memory
//     (`x_smem`), reusing X across all `m_tiles_per_cta` row tiles.
//   - Skips empty CSR rows (`row_ptr[r] == row_ptr[r + 1]`) in O(1) without
//     touching X.
//   - Accumulates bit-exact int64_t Y with 0 global decompression buffer
//     (`global_bytes_written == M * K * sizeof(int64_t)`).
//   - Fused QKV multi-projection loads X_tile into SMEM ONCE per CTA and
//     computes (Q, K, V) simultaneously, cutting X global memory traffic by 3.0x.
// ============================================================================

constexpr uint32_t kFusedCsrTileM = 64;
constexpr uint32_t kFusedCsrTileK = 64;
constexpr uint32_t kFusedCsrTileN = 64;

// Flat POD device-view struct for SparseCSR CUDA kernels.
// Suitable for pass-by-value to CUDA kernels (src/structured_cuda.cu).
struct SparseCsrDeviceView {
    uint32_t rows;
    uint32_t cols;
    uint32_t nnz;
    const uint32_t* row_ptr; // rows + 1 entries
    const uint32_t* col_idx; // nnz entries
    const int8_t* values;    // nnz entries
};

static_assert(std::is_trivially_copyable_v<SparseCsrDeviceView>,
              "SparseCsrDeviceView must be trivially copyable POD");

inline SparseCsrDeviceView make_sparse_csr_view(
    uint32_t rows,
    uint32_t cols,
    uint32_t nnz,
    const uint32_t* row_ptr,
    const uint32_t* col_idx,
    const int8_t* values) noexcept {
    SparseCsrDeviceView view{};
    view.rows = rows;
    view.cols = cols;
    view.nnz = nnz;
    view.row_ptr = row_ptr;
    view.col_idx = col_idx;
    view.values = values;
    return view;
}

struct FusedSparseCsrCtaConfig {
    int32_t tile_m = 64;
    int32_t tile_k = 64;
    int32_t m_tiles_per_cta = 1;
};

struct FusedSparseCsrCtaStats {
    uint64_t global_bytes_read = 0;
    uint64_t global_bytes_written = 0;
    uint64_t smem_bytes_per_cta = 0;
    uint32_t cta_count = 0;
    uint64_t nnz_processed = 0;
    uint32_t empty_rows_skipped = 0;
    bool zero_global_decompression_bytes = true;
};

struct FusedQkvCtaStats {
    uint64_t shared_x_global_bytes_read = 0;
    uint64_t separate_x_global_bytes_read = 0;
    uint64_t total_global_bytes_read = 0;
    uint64_t total_global_bytes_written = 0;
    double x_traffic_reduction_ratio = 0.0;
    uint32_t cta_count = 0;
};

// Closed-form SM-aware selector for persistent-CTA SparseCSR X_tile reuse.
// Chooses m_tiles_per_cta in [1, min(ceil(m / tile_m), max_m_tiles)] to preserve
// full SM wave occupancy while fusing excess row tiles per CTA to maximize X reuse.
inline int32_t select_fused_sparse_csr_m_tiles_per_cta(
    int32_t m,
    int32_t k,
    int32_t sm_count,
    int32_t tile_m = 64,
    int32_t tile_k = 64,
    int32_t max_m_tiles = 8) noexcept {
    if (m <= 0 || tile_m <= 0 || max_m_tiles <= 1) return 1;
    const int32_t eff_tile_k = (tile_k <= 0) ? 64 : tile_k;
    const int32_t tiles_m = (m + tile_m - 1) / tile_m;
    const int32_t tiles_k = (k <= 0) ? 1 : ((k + eff_tile_k - 1) / eff_tile_k);
    const int32_t sm = (sm_count <= 0) ? 1 : sm_count;
    const int32_t target_gy = std::max<int32_t>(1, (sm + tiles_k - 1) / tiles_k);
    const int32_t m_tiles = (tiles_m + target_gy - 1) / target_gy;
    const int32_t cap = std::min<int32_t>(tiles_m, max_m_tiles);
    return std::max<int32_t>(1, std::min<int32_t>(cap, m_tiles));
}

// Exact 1-kernel fused SparseCSR persistent-CTA CPU functional simulator.
// Each CTA owns `m_tiles_per_cta` tiles of M and one `tile_k` of K, caching
// accessed rows of X in CTA shared memory (`x_smem`), skipping empty CSR rows
// in O(1) without touching X, and accumulating bit-exact int64_t Y with
// 0 global decompression buffer (`global_bytes_written == M * K * sizeof(int64_t)`).
inline void fused_sparse_csr_cta_gemm_cpu_sim(
    const SparseCsrMatrix& csr,
    const int8_t* x_nk,
    int32_t k,
    int64_t* y_mk,
    const FusedSparseCsrCtaConfig& cfg = {},
    FusedSparseCsrCtaStats* stats = nullptr) {
    if (!csr.rows() || !csr.cols()) {
        throw std::invalid_argument("fused_sparse_csr_cta_gemm_cpu_sim: empty SparseCsrMatrix");
    }
    if (!x_nk || !y_mk) {
        throw std::invalid_argument("fused_sparse_csr_cta_gemm_cpu_sim: null buffer pointer");
    }
    if (k <= 0) {
        throw std::invalid_argument("fused_sparse_csr_cta_gemm_cpu_sim: k must be > 0");
    }
    if (cfg.tile_m <= 0 || cfg.tile_k <= 0 || cfg.m_tiles_per_cta <= 0) {
        throw std::invalid_argument("fused_sparse_csr_cta_gemm_cpu_sim: invalid tile config");
    }

    const uint32_t rows = csr.rows();
    const uint32_t cols = csr.cols();
    const uint32_t k_cols = static_cast<uint32_t>(k);

    (void)struct_detail::checked_mul64(rows, k_cols);
    (void)struct_detail::checked_mul64(cols, k_cols);

    const std::vector<uint8_t> blob = csr.serialize();
    const bp_cta_detail::DecodedSparsePlane sp =
        bp_cta_detail::decode_sparse_plane_blob(blob.data(), blob.size());

    const uint32_t tile_m = static_cast<uint32_t>(cfg.tile_m);
    const uint32_t tile_k = static_cast<uint32_t>(cfg.tile_k);
    const uint32_t m_tiles_per_cta = static_cast<uint32_t>(cfg.m_tiles_per_cta);

    const uint32_t grid_x = (k_cols + tile_k - 1) / tile_k;
    const uint32_t total_m_tiles = (rows + tile_m - 1) / tile_m;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const uint32_t cta_count = grid_x * grid_y;

    const uint64_t smem_bytes_per_cta =
        uint64_t(kFusedCsrTileN) * tile_k * sizeof(int8_t);
    const uint64_t entry_bytes = 1u + (sp.col_u16 ? 2u : 4u);

    uint64_t global_bytes_read = 0;
    uint64_t global_bytes_written = 0;
    uint64_t nnz_processed = 0;
    uint32_t empty_rows_skipped = 0;

    std::vector<uint8_t> x_row_cached(cols, 0);
    std::vector<int8_t> x_smem_cache(size_t(cols) * tile_k, 0);

    for (uint32_t by = 0; by < grid_y; ++by) {
        const uint64_t r_start64 = uint64_t(by) * m_tiles_per_cta * tile_m;
        if (r_start64 >= rows) break;
        const uint32_t r_start = static_cast<uint32_t>(r_start64);
        const uint32_t r_end = static_cast<uint32_t>(
            std::min<uint64_t>(rows, r_start64 + uint64_t(m_tiles_per_cta) * tile_m));
        const uint32_t cta_rows = r_end - r_start;

        for (uint32_t bx = 0; bx < grid_x; ++bx) {
            const uint32_t k0 = bx * tile_k;
            const uint32_t k_tile = std::min<uint32_t>(tile_k, k_cols - k0);

            std::fill(x_row_cached.begin(), x_row_cached.end(), uint8_t(0));
            global_bytes_read += uint64_t(cta_rows + 1) * sizeof(uint32_t);

            for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
                const uint64_t r0_64 = (uint64_t(by) * m_tiles_per_cta + mt) * tile_m;
                if (r0_64 >= rows) break;
                const uint32_t r0 = static_cast<uint32_t>(r0_64);
                const uint32_t m_tile = std::min<uint32_t>(tile_m, rows - r0);

                for (uint32_t li = 0; li < m_tile; ++li) {
                    const uint32_t r = r0 + li;
                    int64_t* yr = y_mk + size_t(r) * k_cols + k0;
                    std::fill_n(yr, k_tile, int64_t(0));

                    const uint32_t p_begin = sp.row_ptr[r];
                    const uint32_t p_end = sp.row_ptr[size_t(r) + 1];
                    if (p_begin == p_end) {
                        // O(1) empty-row skip without touching X or col_idx/values.
                        ++empty_rows_skipped;
                        continue;
                    }

                    nnz_processed += uint64_t(p_end - p_begin);
                    global_bytes_read += uint64_t(p_end - p_begin) * entry_bytes;

                    for (uint32_t p = p_begin; p < p_end; ++p) {
                        const uint32_t col = sp.col_idx[p];
                        int8_t* x_cached_row = x_smem_cache.data() + size_t(col) * tile_k;
                        if (!x_row_cached[col]) {
                            const int8_t* src = x_nk + size_t(col) * k_cols + k0;
                            std::copy_n(src, k_tile, x_cached_row);
                            x_row_cached[col] = 1;
                            global_bytes_read += uint64_t(k_tile) * sizeof(int8_t);
                        }
                        const int64_t a = int64_t(sp.values[p]);
                        for (uint32_t lk = 0; lk < k_tile; ++lk) {
                            yr[lk] += a * int64_t(x_cached_row[lk]);
                        }
                    }
                }
            }

            global_bytes_written += uint64_t(cta_rows) * k_tile * sizeof(int64_t);
        }
    }

    if (stats) {
        stats->global_bytes_read = global_bytes_read;
        stats->global_bytes_written = global_bytes_written;
        stats->smem_bytes_per_cta = smem_bytes_per_cta;
        stats->cta_count = cta_count;
        stats->nnz_processed = nnz_processed;
        stats->empty_rows_skipped = empty_rows_skipped;
        stats->zero_global_decompression_bytes = true;
    }
}

// Fused QKV Shared-X Multi-Projection SparseCSR CTA CPU Simulator.
// A single CTA streams each X_tile into CTA shared memory (`x_smem`) ONCE and
// computes all 3 projections (Q, K, V) simultaneously, cutting X global memory
// traffic by exactly 3.0x (`x_traffic_reduction_ratio == 3.0`) with bit-exact
// int64_t parity and 0 global decompression buffer writes.
inline void fused_qkv_sparse_csr_cta_gemm_cpu_sim(
    const SparseCsrMatrix& wq,
    const SparseCsrMatrix& wk,
    const SparseCsrMatrix& wv,
    const int8_t* x_nk,
    int32_t k,
    int64_t* yq_mk,
    int64_t* yk_mk,
    int64_t* yv_mk,
    const FusedSparseCsrCtaConfig& cfg = {},
    FusedQkvCtaStats* stats = nullptr) {
    if (!wq.rows() || !wq.cols() || !wk.rows() || !wk.cols() || !wv.rows() || !wv.cols()) {
        throw std::invalid_argument("fused_qkv_sparse_csr_cta_gemm_cpu_sim: empty SparseCsrMatrix");
    }
    if (wq.rows() != wk.rows() || wq.rows() != wv.rows() ||
        wq.cols() != wk.cols() || wq.cols() != wv.cols()) {
        throw std::invalid_argument("fused_qkv_sparse_csr_cta_gemm_cpu_sim: Q/K/V shape mismatch");
    }
    if (!x_nk || !yq_mk || !yk_mk || !yv_mk) {
        throw std::invalid_argument("fused_qkv_sparse_csr_cta_gemm_cpu_sim: null buffer pointer");
    }
    if (k <= 0) {
        throw std::invalid_argument("fused_qkv_sparse_csr_cta_gemm_cpu_sim: k must be > 0");
    }
    if (cfg.tile_m <= 0 || cfg.tile_k <= 0 || cfg.m_tiles_per_cta <= 0) {
        throw std::invalid_argument("fused_qkv_sparse_csr_cta_gemm_cpu_sim: invalid tile config");
    }

    const uint32_t rows = wq.rows();
    const uint32_t cols = wq.cols();
    const uint32_t k_cols = static_cast<uint32_t>(k);

    (void)struct_detail::checked_mul64(rows, k_cols);
    (void)struct_detail::checked_mul64(cols, k_cols);

    const std::vector<uint8_t> blob_q = wq.serialize();
    const std::vector<uint8_t> blob_k = wk.serialize();
    const std::vector<uint8_t> blob_v = wv.serialize();
    const std::array<bp_cta_detail::DecodedSparsePlane, 3> sp_list = {{
        bp_cta_detail::decode_sparse_plane_blob(blob_q.data(), blob_q.size()),
        bp_cta_detail::decode_sparse_plane_blob(blob_k.data(), blob_k.size()),
        bp_cta_detail::decode_sparse_plane_blob(blob_v.data(), blob_v.size()),
    }};
    const std::array<int64_t*, 3> y_list = {{yq_mk, yk_mk, yv_mk}};
    const std::array<uint64_t, 3> entry_bytes = {{
        1u + (sp_list[0].col_u16 ? 2u : 4u),
        1u + (sp_list[1].col_u16 ? 2u : 4u),
        1u + (sp_list[2].col_u16 ? 2u : 4u),
    }};

    const uint32_t tile_m = static_cast<uint32_t>(cfg.tile_m);
    const uint32_t tile_k = static_cast<uint32_t>(cfg.tile_k);
    const uint32_t tile_n = kFusedCsrTileN;
    const uint32_t m_tiles_per_cta = static_cast<uint32_t>(cfg.m_tiles_per_cta);

    const uint32_t grid_x = (k_cols + tile_k - 1) / tile_k;
    const uint32_t total_m_tiles = (rows + tile_m - 1) / tile_m;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const uint32_t cta_count = grid_x * grid_y;

    uint64_t shared_x_global_bytes_read = 0;
    uint64_t total_global_bytes_read = 0;
    uint64_t total_global_bytes_written = 0;

    std::vector<int8_t> x_smem(size_t(tile_n) * tile_k);
    std::array<std::vector<uint32_t>, 3> row_cursors;

    for (uint32_t by = 0; by < grid_y; ++by) {
        const uint64_t r_start64 = uint64_t(by) * m_tiles_per_cta * tile_m;
        if (r_start64 >= rows) break;
        const uint32_t r_start = static_cast<uint32_t>(r_start64);
        const uint32_t r_end = static_cast<uint32_t>(
            std::min<uint64_t>(rows, r_start64 + uint64_t(m_tiles_per_cta) * tile_m));
        const uint32_t cta_rows = r_end - r_start;

        for (size_t proj = 0; proj < 3; ++proj) {
            row_cursors[proj].resize(cta_rows);
        }

        for (uint32_t bx = 0; bx < grid_x; ++bx) {
            const uint32_t k0 = bx * tile_k;
            const uint32_t k_tile = std::min<uint32_t>(tile_k, k_cols - k0);

            // Initialize outputs and per-row CSR cursors for all 3 projections.
            for (size_t proj = 0; proj < 3; ++proj) {
                for (uint32_t i = 0; i < cta_rows; ++i) {
                    const uint32_t r = r_start + i;
                    int64_t* yr = y_list[proj] + size_t(r) * k_cols + k0;
                    std::fill_n(yr, k_tile, int64_t(0));
                    row_cursors[proj][i] = sp_list[proj].row_ptr[r];
                }
            }
            total_global_bytes_read += 3u * uint64_t(cta_rows + 1) * sizeof(uint32_t);

            // Stream X in tile_n chunks into SMEM ONCE and reuse across Q, K, and V.
            for (uint32_t n0 = 0; n0 < cols; n0 += tile_n) {
                const uint32_t n_tile = std::min<uint32_t>(tile_n, cols - n0);
                const uint32_t n_end = n0 + n_tile;

                for (uint32_t ln = 0; ln < n_tile; ++ln) {
                    const int8_t* src = x_nk + size_t(n0 + ln) * k_cols + k0;
                    int8_t* dst = x_smem.data() + size_t(ln) * k_tile;
                    std::copy_n(src, k_tile, dst);
                }
                const uint64_t x_chunk_bytes = uint64_t(n_tile) * k_tile * sizeof(int8_t);
                shared_x_global_bytes_read += x_chunk_bytes;
                total_global_bytes_read += x_chunk_bytes;

                for (size_t proj = 0; proj < 3; ++proj) {
                    const auto& sp = sp_list[proj];
                    int64_t* y_proj = y_list[proj];
                    const uint64_t eb = entry_bytes[proj];

                    for (uint32_t i = 0; i < cta_rows; ++i) {
                        const uint32_t r = r_start + i;
                        const uint32_t p_end = sp.row_ptr[size_t(r) + 1];
                        uint32_t p = row_cursors[proj][i];
                        if (p >= p_end) continue; // O(1) skip for empty/finished row

                        int64_t* yr = y_proj + size_t(r) * k_cols + k0;
                        while (p < p_end && sp.col_idx[p] < n_end) {
                            const uint32_t ln = sp.col_idx[p] - n0;
                            const int64_t a = int64_t(sp.values[p]);
                            const int8_t* xrow = x_smem.data() + size_t(ln) * k_tile;
                            for (uint32_t lk = 0; lk < k_tile; ++lk) {
                                yr[lk] += a * int64_t(xrow[lk]);
                            }
                            total_global_bytes_read += eb;
                            ++p;
                        }
                        row_cursors[proj][i] = p;
                    }
                }
            }

            total_global_bytes_written += 3u * uint64_t(cta_rows) * k_tile * sizeof(int64_t);
        }
    }

    const uint64_t separate_x_global_bytes_read = shared_x_global_bytes_read * 3u;
    const double ratio = (shared_x_global_bytes_read > 0)
        ? (static_cast<double>(separate_x_global_bytes_read) /
           static_cast<double>(shared_x_global_bytes_read))
        : 0.0;

    if (stats) {
        stats->shared_x_global_bytes_read = shared_x_global_bytes_read;
        stats->separate_x_global_bytes_read = separate_x_global_bytes_read;
        stats->total_global_bytes_read = total_global_bytes_read;
        stats->total_global_bytes_written = total_global_bytes_written;
        stats->x_traffic_reduction_ratio = ratio;
        stats->cta_count = cta_count;
    }
}

// ============================================================================
// H12b: Epilogue-Fused int8_t Requantization & 2-Layer Compressed MLP CTA
//
// Models register-fused epilogue requantization (ReLU + arithmetic right shift
// + int8_t clamp) at the end of the 1-kernel persistent-CTA ExactLowRank loop:
//   - Writes M * K * 1 B (`int8_t`) instead of M * K * 8 B (`int64_t`),
//     cutting intermediate activation global traffic by exactly 8.0x.
//   - Chains Layer 1 (`ExactLowRank` with fused int8_t epilogue) directly into
//     Layer 2 (`SparseCSR` persistent-CTA GEMM) with 0 global weight
//     decompression bytes.
// ============================================================================

struct FusedMlpEpilogueConfig {
    uint32_t requant_shift = 4;
    bool apply_relu = true;
};

static_assert(std::is_trivially_copyable_v<FusedMlpEpilogueConfig>,
              "FusedMlpEpilogueConfig must be trivially copyable POD");

struct FusedMlpCtaStats {
    uint64_t layer1_global_bytes_read = 0;
    uint64_t layer1_global_bytes_written = 0;
    uint64_t layer2_global_bytes_read = 0;
    uint64_t layer2_global_bytes_written = 0;
    uint64_t unfused_intermediate_bytes = 0;
    uint64_t fused_intermediate_bytes = 0;
    double intermediate_traffic_reduction = 0.0;
    bool zero_global_weight_decompression = true;
};

inline int8_t fused_epilogue_requant_i8(
    int64_t acc,
    const FusedMlpEpilogueConfig& ep) noexcept {
    if (ep.apply_relu && acc < 0) {
        acc = 0;
    }
    const int64_t shifted = (ep.requant_shift >= 63u)
        ? (acc < 0 ? int64_t(-1) : int64_t(0))
        : (acc >> ep.requant_shift);
    if (shifted > 127) return int8_t(127);
    if (shifted < -128) return int8_t(-128);
    return static_cast<int8_t>(shifted);
}

// Exact 1-kernel persistent-CTA ExactLowRank simulator with register-fused
// int8_t epilogue (ReLU + arithmetic right shift + clamp to [-128, 127]).
// Writes M * K * 1 B (`int8_t`) directly, cutting global writeback by 8.0x
// compared to writing an int64_t intermediate buffer.
inline void fused_exact_lowrank_epilogue_i8_cta_cpu_sim(
    const ExactLowRankMatrix& lr,
    const int8_t* x_nk,
    int32_t k,
    int8_t* y_mk_i8,
    const FusedMlpEpilogueConfig& ep = {},
    int32_t m_tiles_per_cta = 1,
    FusedCtaStats* stats = nullptr) {
    if (!lr.rows() || !lr.cols()) {
        throw std::invalid_argument(
            "fused_exact_lowrank_epilogue_i8_cta_cpu_sim: empty ExactLowRankMatrix");
    }
    if (!x_nk || !y_mk_i8) {
        throw std::invalid_argument(
            "fused_exact_lowrank_epilogue_i8_cta_cpu_sim: null buffer pointer");
    }
    if (k <= 0) {
        throw std::invalid_argument(
            "fused_exact_lowrank_epilogue_i8_cta_cpu_sim: k must be > 0");
    }
    if (m_tiles_per_cta <= 0) {
        throw std::invalid_argument(
            "fused_exact_lowrank_epilogue_i8_cta_cpu_sim: m_tiles_per_cta must be >= 1");
    }

    const std::vector<uint8_t> blob = lr.serialize();
    const ExactLowRankDecodedBlob decoded =
        decode_exact_lowrank_blob_for_cta(blob.data(), blob.size());
    const ExactLowRankDeviceView view = decoded.view();

    const uint32_t k_cols = static_cast<uint32_t>(k);
    const uint32_t mt_per_cta = static_cast<uint32_t>(m_tiles_per_cta);
    (void)struct_detail::checked_mul64(view.rows, k_cols);
    (void)struct_detail::checked_mul64(view.cols, k_cols);

    const uint32_t grid_x = (k_cols + kFusedLrTileK - 1) / kFusedLrTileK;
    const uint32_t total_m_tiles = (view.rows + kFusedLrTileM - 1) / kFusedLrTileM;
    const uint32_t grid_y = (total_m_tiles + mt_per_cta - 1) / mt_per_cta;
    uint64_t z_projections_computed = 0;

    for (uint32_t by = 0; by < grid_y; ++by) {
        for (uint32_t bx = 0; bx < grid_x; ++bx) {
            const uint32_t k0 = bx * kFusedLrTileK;
            const uint32_t k_tile = std::min<uint32_t>(kFusedLrTileK, k_cols - k0);

            int64_t z_smem[kFusedLrMaxRank][kFusedLrTileK];
            for (uint32_t t = 0; t < view.rank; ++t) {
                for (uint32_t lk = 0; lk < k_tile; ++lk) {
                    z_smem[t][lk] = 0;
                }
            }

            // Stage 1: Compute Z_smem[t][lk] = sum_j V[j, t] * X[j, k0 + lk] ONCE per CTA.
            for (uint32_t j = 0; j < view.cols; ++j) {
                const int16_t* vj = view.v + size_t(j) * view.rank;
                const int8_t* xj = x_nk + size_t(j) * k_cols + k0;
                for (uint32_t t = 0; t < view.rank; ++t) {
                    const int64_t vjt = int64_t(vj[t]);
                    if (vjt == 0) continue;
                    int64_t* zt = z_smem[t];
                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                        zt[lk] += vjt * int64_t(xj[lk]);
                    }
                }
            }
            ++z_projections_computed;

            // Stage 2: Persistent row-tile loop with register-fused int8_t epilogue.
            for (uint32_t mt = 0; mt < mt_per_cta; ++mt) {
                const uint64_t m_base64 =
                    (uint64_t(by) * mt_per_cta + mt) * kFusedLrTileM;
                if (m_base64 >= view.rows) break;
                const uint32_t r0 = static_cast<uint32_t>(m_base64);
                const uint32_t m_tile = std::min<uint32_t>(kFusedLrTileM, view.rows - r0);

                for (uint32_t li = 0; li < m_tile; ++li) {
                    const uint32_t i = r0 + li;
                    const int32_t* ui = view.u + size_t(i) * view.rank;
                    int8_t* yi = y_mk_i8 + size_t(i) * k_cols + k0;

                    for (uint32_t lk = 0; lk < k_tile; ++lk) {
                        int64_t acc = 0;
                        for (uint32_t t = 0; t < view.rank; ++t) {
                            acc += int64_t(ui[t]) * z_smem[t][lk];
                        }
                        if (view.denominator != 1) {
                            if ((acc % view.denominator) != 0) {
                                throw std::invalid_argument(
                                    "fused_exact_lowrank_epilogue_i8_cta_cpu_sim: exact divisibility invariant violated");
                            }
                            acc /= view.denominator;
                        }
                        if (view.nnz_res > 0) {
                            const uint32_t p_begin = view.res_row_ptr[i];
                            const uint32_t p_end = view.res_row_ptr[size_t(i) + 1];
                            for (uint32_t p = p_begin; p < p_end; ++p) {
                                const uint32_t col = view.res_col_idx[p];
                                acc += int64_t(view.res_values[p]) *
                                       int64_t(x_nk[size_t(col) * k_cols + k0 + lk]);
                            }
                        }
                        yi[lk] = fused_epilogue_requant_i8(acc, ep);
                    }
                }
            }
        }
    }

    if (stats) {
        stats->grid_x = grid_x;
        stats->grid_y = grid_y;
        stats->smem_bytes_per_cta = kFusedLrSmemBytes;
        stats->global_z_bytes = 0;
        stats->kernel_launches = 1;
        stats->inter_kernel_syncs = 0;
        stats->m_tiles_per_cta = mt_per_cta;
        stats->z_projections_computed = z_projections_computed;
    }
}

// Exact 2-layer compressed MLP CTA simulator:
//   Layer 1: ExactLowRank W1 with register-fused int8_t epilogue -> h_i8 (M1 x K)
//   Layer 2: SparseCSR W2 persistent-CTA GEMM -> y_out (M2 x K, int64_t)
// Verifies 0 global weight decompression bytes and 8.0x intermediate traffic
// reduction (M1 * K * 1 B fused vs M1 * K * 8 B unfused int64_t).
inline void fused_mlp_2layer_cta_cpu_sim(
    const ExactLowRankMatrix& w1,
    const SparseCsrMatrix& w2,
    const int8_t* x_nk,
    int32_t k,
    int64_t* y_out,
    const FusedMlpEpilogueConfig& ep = {},
    int32_t m_tiles_per_cta = 1,
    FusedMlpCtaStats* stats = nullptr) {
    if (!w1.rows() || !w1.cols() || !w2.rows() || !w2.cols()) {
        throw std::invalid_argument("fused_mlp_2layer_cta_cpu_sim: empty weight matrix");
    }
    if (w1.rows() != w2.cols()) {
        throw std::invalid_argument(
            "fused_mlp_2layer_cta_cpu_sim: W1 rows must match W2 cols");
    }
    if (!x_nk || !y_out) {
        throw std::invalid_argument("fused_mlp_2layer_cta_cpu_sim: null buffer pointer");
    }
    if (k <= 0) {
        throw std::invalid_argument("fused_mlp_2layer_cta_cpu_sim: k must be > 0");
    }
    if (m_tiles_per_cta <= 0) {
        throw std::invalid_argument(
            "fused_mlp_2layer_cta_cpu_sim: m_tiles_per_cta must be >= 1");
    }

    const uint32_t m1 = w1.rows();
    const uint32_t n1 = w1.cols();
    const uint32_t k_cols = static_cast<uint32_t>(k);
    const uint64_t h_elems = struct_detail::checked_mul64(m1, k_cols);
    (void)struct_detail::checked_mul64(w2.rows(), k_cols);

    std::vector<int8_t> h_i8(static_cast<size_t>(h_elems), 0);

    // Layer 1: Persistent-CTA ExactLowRank with register-fused int8_t epilogue.
    FusedCtaStats l1_stats{};
    fused_exact_lowrank_epilogue_i8_cta_cpu_sim(
        w1, x_nk, k, h_i8.data(), ep, m_tiles_per_cta, &l1_stats);

    // Layer 2: Persistent-CTA SparseCSR GEMM consuming h_i8 directly.
    FusedSparseCsrCtaConfig l2_cfg{};
    l2_cfg.m_tiles_per_cta = m_tiles_per_cta;
    FusedSparseCsrCtaStats l2_stats{};
    fused_sparse_csr_cta_gemm_cpu_sim(
        w2, h_i8.data(), k, y_out, l2_cfg, &l2_stats);

    if (stats) {
        const uint64_t u_bytes =
            uint64_t(m1) * w1.rank() * w1.u_element_bytes() * l1_stats.grid_x;
        const uint64_t v_bytes =
            uint64_t(n1) * w1.rank() * w1.v_element_bytes() * l1_stats.z_projections_computed;
        const uint64_t x_bytes =
            uint64_t(n1) * k_cols * sizeof(int8_t) * l1_stats.grid_y;
        uint64_t res_bytes = 0;
        if (w1.nnz_residual() > 0) {
            const uint64_t col_b = (n1 <= 65536u) ? 2u : 4u;
            const uint64_t single_res_bytes =
                (uint64_t(m1) + 1u) * sizeof(uint32_t) +
                uint64_t(w1.nnz_residual()) * (col_b + 2u);
            res_bytes = single_res_bytes * l1_stats.grid_x;
        }

        const uint64_t unfused_inter_bytes = h_elems * sizeof(int64_t);
        const uint64_t fused_inter_bytes = h_elems * sizeof(int8_t);

        stats->layer1_global_bytes_read = u_bytes + v_bytes + x_bytes + res_bytes;
        stats->layer1_global_bytes_written = fused_inter_bytes;
        stats->layer2_global_bytes_read = l2_stats.global_bytes_read;
        stats->layer2_global_bytes_written = l2_stats.global_bytes_written;
        stats->unfused_intermediate_bytes = unfused_inter_bytes;
        stats->fused_intermediate_bytes = fused_inter_bytes;
        stats->intermediate_traffic_reduction =
            (fused_inter_bytes > 0)
                ? (static_cast<double>(unfused_inter_bytes) /
                   static_cast<double>(fused_inter_bytes))
                : 0.0;
        stats->zero_global_weight_decompression =
            (l1_stats.global_z_bytes == 0) && l2_stats.zero_global_decompression_bytes;
    }
}

// ============================================================================
// H13b: 1-Kernel Fused Flash-Compressed KV Attention CTA Architecture
//
// Models a 1-kernel fused attention CTA that consumes compressed K
// (`ExactLowRankDeviceView`, seq_len x d_head) and compressed V^T
// (`SparseCsrDeviceView`, d_head x seq_len) directly from HBM without ever
// materializing dense K/V or a global `seq_len x q_tokens` score matrix:
//   - Stage 1 (ONCE per CTA Q-tile): Computes Z_K = V_K^T * Q^T (`r x q_tile`)
//     in CTA shared memory (`z_smem`).
//   - Stage 2 (Streaming `kv_tile_s` rows of K): Computes exact `int64_t`
//     logits `S[s, q] = (U_K[s] * Z_K[:, q]) / D + R_K[s] * Q^T[:, q]`, applies
//     register-fused ReLU + arithmetic right shift `shift_right` + clamp to
//     `[-128, 127]` to write `p_i8[ls, lq]` directly into CTA SMEM (NEVER
//     written to global HBM), and accumulates `out_context[d, q] +=
//     V_T[d, s] * p_i8[ls, lq]` directly from `vt_csr` (skipping zero V_T
//     entries).
//   - Guarantees 100% bit-exact `int64_t` parity against a 2-pass dense
//     reference (`K_dense * Q^T -> requant_i8 -> V_T_dense * P_i8`).
// ============================================================================

constexpr uint32_t kFusedKvTileQ = 64;
constexpr uint32_t kFusedKvMaxRank = 16;
constexpr uint64_t kFusedKvMaxSmemBytes = 49152; // 48 KiB SMEM budget

struct FusedCompressedKvAttentionConfig {
    uint32_t seq_len = 0;
    uint32_t d_head = 0;
    uint32_t q_tokens = 0;
    uint32_t shift_right = 8;
    bool apply_relu = true;
    uint32_t kv_tile_s = 64;
};

static_assert(std::is_trivially_copyable_v<FusedCompressedKvAttentionConfig>,
              "FusedCompressedKvAttentionConfig must be trivially copyable POD");

struct FusedCompressedKvAttentionStats {
    uint64_t global_bytes_read = 0;
    uint64_t global_bytes_written = 0;
    uint64_t naive_dense_kv_bytes_read = 0;
    uint64_t avoided_score_matrix_bytes = 0;
    uint64_t smem_bytes_used = 0;
    bool zero_global_kv_decompression = true;
    bool zero_global_score_matrix_writeback = true;
};

// Exact 1-kernel fused Flash-Compressed KV Attention CTA CPU simulator.
// Reads compressed K factors (U_K, V_K, R_K), compressed V^T (SparseCSR),
// and Q^T ONCE per Q-tile; NEVER writes or reads a dense `seq_len x d_head`
// K/V matrix or a `seq_len x q_tokens` score matrix in global HBM.
inline void fused_compressed_kv_attention_cta_cpu_sim(
    const ExactLowRankDeviceView& k_lr,
    const SparseCsrDeviceView& vt_csr,
    const int8_t* q_t_dk,
    const FusedCompressedKvAttentionConfig& cfg,
    int64_t* out_context_dk,
    FusedCompressedKvAttentionStats* stats = nullptr) {
    if (!cfg.seq_len || !cfg.d_head || !cfg.q_tokens) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: zero dimension in config");
    }
    if (!cfg.kv_tile_s) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: kv_tile_s must be >= 1");
    }
    if (!q_t_dk || !out_context_dk) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: null Q or output buffer");
    }
    if (k_lr.rows != cfg.seq_len || k_lr.cols != cfg.d_head) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: k_lr shape mismatch");
    }
    if (!k_lr.rank || k_lr.rank > kFusedKvMaxRank) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: k_lr rank out of [1, 16]");
    }
    if (k_lr.denominator <= 0) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: non-positive k_lr denominator");
    }
    if (!k_lr.u || !k_lr.v) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: null k_lr factor pointer");
    }
    if (k_lr.nnz_res > 0 && (!k_lr.res_row_ptr || !k_lr.res_col_idx || !k_lr.res_values)) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: null k_lr residual pointer");
    }
    if (vt_csr.rows != cfg.d_head || vt_csr.cols != cfg.seq_len) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: vt_csr shape mismatch");
    }
    if (!vt_csr.row_ptr) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: null vt_csr.row_ptr");
    }
    if (vt_csr.nnz > 0 && (!vt_csr.col_idx || !vt_csr.values)) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: null vt_csr col_idx/values");
    }

    (void)struct_detail::checked_mul64(cfg.seq_len, cfg.d_head);
    (void)struct_detail::checked_mul64(cfg.d_head, cfg.q_tokens);
    (void)struct_detail::checked_mul64(cfg.seq_len, cfg.q_tokens);

    const uint32_t q_tile_cap = std::min<uint32_t>(cfg.q_tokens, kFusedKvTileQ);
    const uint64_t z_smem_bytes =
        uint64_t(k_lr.rank) * uint64_t(q_tile_cap) * sizeof(int64_t);
    const uint64_t p_smem_bytes =
        uint64_t(cfg.kv_tile_s) * uint64_t(q_tile_cap) * sizeof(int8_t);
    const uint64_t smem_bytes_used = z_smem_bytes + p_smem_bytes;
    if (smem_bytes_used > kFusedKvMaxSmemBytes) {
        throw std::invalid_argument(
            "fused_compressed_kv_attention_cta_cpu_sim: SMEM footprint exceeds 48 KiB");
    }

    // Zero-initialize output context matrix (d_head x q_tokens).
    std::fill_n(out_context_dk, size_t(cfg.d_head) * size_t(cfg.q_tokens), int64_t(0));

    const FusedMlpEpilogueConfig ep{cfg.shift_right, cfg.apply_relu};

    // Precompute per-Q-tile compressed read footprint (no dense K/V, no score HBM).
    const uint64_t vk_bytes = uint64_t(cfg.d_head) * uint64_t(k_lr.rank) * sizeof(int16_t);
    const uint64_t uk_bytes = uint64_t(cfg.seq_len) * uint64_t(k_lr.rank) * sizeof(int32_t);
    const uint64_t rk_bytes = (k_lr.nnz_res > 0)
        ? ((uint64_t(cfg.seq_len) + 1u) * sizeof(uint32_t) +
           uint64_t(k_lr.nnz_res) * (sizeof(uint32_t) + sizeof(int16_t)))
        : 0u;
    const uint64_t vt_bytes =
        (uint64_t(cfg.d_head) + 1u) * sizeof(uint32_t) +
        uint64_t(vt_csr.nnz) * (sizeof(uint32_t) + sizeof(int8_t));

    uint64_t global_bytes_read = 0;

    std::vector<int64_t> z_smem(size_t(k_lr.rank) * size_t(q_tile_cap), 0);
    std::vector<int8_t> p_i8_smem(size_t(cfg.kv_tile_s) * size_t(q_tile_cap), 0);
    std::vector<uint32_t> vt_row_cursor(cfg.d_head, 0);

    for (uint32_t q0 = 0; q0 < cfg.q_tokens; q0 += kFusedKvTileQ) {
        const uint32_t q_tile = std::min<uint32_t>(kFusedKvTileQ, cfg.q_tokens - q0);

        // Stage 1: Compute Z_K = V_K^T * Q^T (rank x q_tile) ONCE in CTA SMEM.
        std::fill_n(z_smem.data(), size_t(k_lr.rank) * size_t(q_tile), int64_t(0));
        for (uint32_t d = 0; d < cfg.d_head; ++d) {
            const int16_t* vd = k_lr.v + size_t(d) * k_lr.rank;
            const int8_t* qd = q_t_dk + size_t(d) * cfg.q_tokens + q0;
            for (uint32_t t = 0; t < k_lr.rank; ++t) {
                const int64_t vdt = int64_t(vd[t]);
                if (vdt == 0) continue;
                int64_t* zt = z_smem.data() + size_t(t) * q_tile;
                for (uint32_t lq = 0; lq < q_tile; ++lq) {
                    zt[lq] += vdt * int64_t(qd[lq]);
                }
            }
        }

        // Initialize per-row SparseCSR cursors for V^T (each row scanned once across s tiles).
        for (uint32_t d = 0; d < cfg.d_head; ++d) {
            vt_row_cursor[d] = vt_csr.row_ptr[d];
        }

        const uint64_t q_tile_bytes = uint64_t(cfg.d_head) * uint64_t(q_tile) * sizeof(int8_t);
        global_bytes_read += vk_bytes + uk_bytes + rk_bytes + vt_bytes + q_tile_bytes;

        // Stage 2: Stream K in `kv_tile_s` row tiles; keep `p_i8` strictly in SMEM.
        for (uint32_t s0 = 0; s0 < cfg.seq_len; s0 += cfg.kv_tile_s) {
            const uint32_t s_tile = std::min<uint32_t>(cfg.kv_tile_s, cfg.seq_len - s0);
            const uint32_t s_end = s0 + s_tile;

            // 2a) Compute exact int64_t logits S[s, q] and register-fuse requant -> p_i8_smem.
            for (uint32_t ls = 0; ls < s_tile; ++ls) {
                const uint32_t s = s0 + ls;
                const int32_t* us = k_lr.u + size_t(s) * k_lr.rank;
                int8_t* p_row = p_i8_smem.data() + size_t(ls) * q_tile;

                for (uint32_t lq = 0; lq < q_tile; ++lq) {
                    int64_t acc = 0;
                    for (uint32_t t = 0; t < k_lr.rank; ++t) {
                        acc += int64_t(us[t]) * z_smem[size_t(t) * q_tile + lq];
                    }
                    if (k_lr.denominator != 1) {
                        if ((acc % k_lr.denominator) != 0) {
                            throw std::invalid_argument(
                                "fused_compressed_kv_attention_cta_cpu_sim: exact divisibility violated");
                        }
                        acc /= k_lr.denominator;
                    }
                    if (k_lr.nnz_res > 0) {
                        const uint32_t p_begin = k_lr.res_row_ptr[s];
                        const uint32_t p_end = k_lr.res_row_ptr[size_t(s) + 1];
                        for (uint32_t p = p_begin; p < p_end; ++p) {
                            const uint32_t col = k_lr.res_col_idx[p];
                            acc += int64_t(k_lr.res_values[p]) *
                                   int64_t(q_t_dk[size_t(col) * cfg.q_tokens + q0 + lq]);
                        }
                    }
                    p_row[lq] = fused_epilogue_requant_i8(acc, ep);
                }
            }

            // 2b) Accumulate out_context[d, q] += V_T[d, s] * p_i8_smem[s - s0, q]
            // directly from sparse vt_csr (skipping zero V_T entries and empty rows).
            for (uint32_t d = 0; d < cfg.d_head; ++d) {
                uint32_t p = vt_row_cursor[d];
                const uint32_t p_end = vt_csr.row_ptr[size_t(d) + 1];
                if (p >= p_end) continue;

                int64_t* out_row = out_context_dk + size_t(d) * cfg.q_tokens + q0;
                while (p < p_end && vt_csr.col_idx[p] < s_end) {
                    const uint32_t s = vt_csr.col_idx[p];
                    const uint32_t ls = s - s0;
                    const int64_t v_ds = int64_t(vt_csr.values[p]);
                    const int8_t* p_row = p_i8_smem.data() + size_t(ls) * q_tile;
                    for (uint32_t lq = 0; lq < q_tile; ++lq) {
                        out_row[lq] += v_ds * int64_t(p_row[lq]);
                    }
                    ++p;
                }
                vt_row_cursor[d] = p;
            }
        }
    }

    if (stats) {
        const uint64_t avoided_score_bytes =
            uint64_t(cfg.seq_len) * uint64_t(cfg.q_tokens) * sizeof(int64_t);
        const uint64_t naive_dense_read =
            (uint64_t(cfg.seq_len) * uint64_t(cfg.d_head) * 2u +
             uint64_t(cfg.d_head) * uint64_t(cfg.q_tokens)) * sizeof(int8_t) +
            avoided_score_bytes;

        stats->global_bytes_read = global_bytes_read;
        stats->global_bytes_written =
            uint64_t(cfg.d_head) * uint64_t(cfg.q_tokens) * sizeof(int64_t);
        stats->naive_dense_kv_bytes_read = naive_dense_read;
        stats->avoided_score_matrix_bytes = avoided_score_bytes;
        stats->smem_bytes_used = smem_bytes_used;
        stats->zero_global_kv_decompression = true;
        stats->zero_global_score_matrix_writeback = true;
    }
}

} // namespace nse
