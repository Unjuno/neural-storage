#pragma once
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

} // namespace nse
