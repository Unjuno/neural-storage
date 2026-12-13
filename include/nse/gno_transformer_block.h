#pragma once
#include "gno_warp_sim.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace nse {

// ============================================================================
// Super-Track 2: End-to-End Zero-Decompression Compressed Transformer Decoder
// Layer Engine (Header-Only C++17)
// ============================================================================
// Executes all 7 GEMM projections of a Transformer decoder layer directly on
// compressed CVAS weight matrices using Track A's zero-bank-conflict Warp-32
// kernels (gno_warp_shared_basis_lowrank_batch_gemm,
// gno_warp_byteplane_direct4_swizzled_gemm, gno_warp_fused_blocklz_coop_gemm):
//   1. Fused Q/K/V Projections (M=3, 1 launch when sharing low-rank basis V)
//   2. Exact Integer Causal Multi-Head Attention Core (int64_t Q*K^T -> shift/clamp -> Attn*V)
//   3. Output Projection W_O + Residual Skip Connection (1 launch)
//   4. Fused MLP Gate + Up Projections (M=2, 1 launch) + Exact Integer Gated Activation
//   5. MLP Down Projection W_down + Residual Skip Connection (1 launch)
//
// Invariants:
// - 100% bit-exact int64_t / int8_t parity across DenseReference,
//   IndependentCompressed, and FusedZeroDecomp modes.
// - Exact 0 shared-memory bank conflicts across all 7 projections.
// - 0 B decompressed weight writeback to HBM.
// - <= 48 KiB (kGnoMaxSharedBytes) max shared memory per thread block.
// - Strictly deterministic analytical Warp-32 HBM/bank counters (physical GPU
//   wall-clock validation is tracked separately in Issue #1).

enum class GnoTransformerExecMode : uint8_t {
    DenseReference = 0,
    IndependentCompressed = 1,
    FusedZeroDecomp = 2,
};

enum class GnoLayerCodecProfile : uint8_t {
    HomogeneousLowRank = 0,  // All 7 projections ExactLowRankPage (QKV shared V, Gate/Up shared V)
    Heterogeneous3Codec = 1, // QKV + Gate/Up ExactLowRankPage, O BytePlaneDirect4, Down BlockLz
};

struct GnoTransformerConfig {
    uint32_t d_model = 256u;
    uint32_t d_ff = 512u;
    uint32_t num_heads = 4u;
    uint32_t max_rank = 2u;
    uint32_t proj_shift = 6u;
    uint32_t attn_score_shift = 7u;
    uint32_t gate_shift = 4u;
    bool causal_mask = true;
};

struct GnoCompressedMatrix {
    std::string name;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint8_t codec_mode = kGnoCodecRaw;
    std::vector<uint8_t> plain; // Uncompressed INT8 matrix (rows x cols, row-major)
    std::vector<uint8_t> arena; // 16-byte aligned compressed page extents
    std::vector<GnoExtentDesc> extents;
    gno_hybrid::GnoLowRankBasis lr_basis{}; // Valid when codec_mode == kGnoCodecLowRankPage
    uint32_t compressed_pages = 0u;
    uint32_t raw_fallback_pages = 0u;

    uint64_t logical_bytes() const noexcept { return uint64_t(plain.size()); }

    uint64_t compressed_extent_bytes() const noexcept {
        uint64_t sum = 0u;
        for (const auto& e : extents) sum += e.compressed_bytes;
        return sum;
    }
};

struct GnoTransformerLayerWeights {
    GnoTransformerConfig cfg{};
    GnoLayerCodecProfile codec_profile = GnoLayerCodecProfile::HomogeneousLowRank;

    gno_hybrid::GnoLowRankBasis qkv_shared_basis{};
    gno_hybrid::GnoLowRankBasis gate_up_shared_basis{};
    gno_hybrid::GnoLowRankBasis o_basis{};
    gno_hybrid::GnoLowRankBasis down_basis{};

    GnoCompressedMatrix W_Q;
    GnoCompressedMatrix W_K;
    GnoCompressedMatrix W_V;
    GnoCompressedMatrix W_O;
    GnoCompressedMatrix W_gate;
    GnoCompressedMatrix W_up;
    GnoCompressedMatrix W_down;

    bool qkv_can_fuse() const noexcept {
        return qkv_shared_basis.valid &&
               W_Q.codec_mode == kGnoCodecLowRankPage &&
               W_K.codec_mode == kGnoCodecLowRankPage &&
               W_V.codec_mode == kGnoCodecLowRankPage &&
               W_Q.compressed_pages == W_Q.extents.size() &&
               W_K.compressed_pages == W_K.extents.size() &&
               W_V.compressed_pages == W_V.extents.size();
    }

    bool gate_up_can_fuse() const noexcept {
        return gate_up_shared_basis.valid &&
               W_gate.codec_mode == kGnoCodecLowRankPage &&
               W_up.codec_mode == kGnoCodecLowRankPage &&
               W_gate.compressed_pages == W_gate.extents.size() &&
               W_up.compressed_pages == W_up.extents.size();
    }

    uint64_t total_logical_weight_bytes() const noexcept {
        return W_Q.logical_bytes() + W_K.logical_bytes() + W_V.logical_bytes() +
               W_O.logical_bytes() + W_gate.logical_bytes() + W_up.logical_bytes() +
               W_down.logical_bytes();
    }

    // Counts each shared low-rank basis V once (deduplicated across fused groups)
    // plus all compressed extent bytes across all 7 weight matrices.
    uint64_t total_compressed_weight_bytes() const noexcept {
        uint64_t total = W_Q.compressed_extent_bytes() + W_K.compressed_extent_bytes() +
                         W_V.compressed_extent_bytes() + W_O.compressed_extent_bytes() +
                         W_gate.compressed_extent_bytes() + W_up.compressed_extent_bytes() +
                         W_down.compressed_extent_bytes();
        if (qkv_shared_basis.valid) total += qkv_shared_basis.byte_size();
        if (gate_up_shared_basis.valid) total += gate_up_shared_basis.byte_size();
        if (W_O.codec_mode == kGnoCodecLowRankPage && o_basis.valid) total += o_basis.byte_size();
        if (W_down.codec_mode == kGnoCodecLowRankPage && down_basis.valid) total += down_basis.byte_size();
        return total;
    }
};

struct GnoTransformerRunResult {
    GnoTransformerExecMode mode = GnoTransformerExecMode::DenseReference;
    bool ok = false;
    uint32_t gemm_launches = 0u;
    GnoWarpProfile total_profile{};
    GnoWarpProfile qkv_profile{};
    GnoWarpProfile o_profile{};
    GnoWarpProfile gate_up_profile{};
    GnoWarpProfile down_profile{};
    double host_cpu_ms = 0.0;

    // Exact intermediate and final outputs for bit-exact verification
    std::vector<int64_t> q_i64;
    std::vector<int64_t> k_i64;
    std::vector<int64_t> v_i64;
    std::vector<uint8_t> attn_out_i8;
    std::vector<int64_t> o_i64;
    std::vector<uint8_t> post_attn_i8;
    std::vector<int64_t> gate_i64;
    std::vector<int64_t> up_i64;
    std::vector<uint8_t> mlp_act_i8;
    std::vector<int64_t> down_i64;
    std::vector<int64_t> output_i64;
    std::vector<uint8_t> output_i8;
};

struct GnoTransformerLayerComparison {
    GnoTransformerRunResult dense;
    GnoTransformerRunResult independent;
    GnoTransformerRunResult fused;
    bool bit_exact_independent_vs_dense = false;
    bool bit_exact_fused_vs_dense = false;
    double hbm_speedup_fused_vs_dense = 1.0;
    double hbm_speedup_fused_vs_independent = 1.0;
    double hbm_speedup_independent_vs_dense = 1.0;
    double hbm_reduction_fused_vs_dense_pct = 0.0;
    double hbm_reduction_fused_vs_independent_pct = 0.0;
};

namespace gno_tx {

// Portable, UBSan-clean deterministic symmetric int64_t -> int8_t requantization.
inline int8_t requantize_i64_to_i8(int64_t v, uint32_t shift) noexcept {
    int64_t scaled = v;
    if (shift >= 63u) {
        scaled = 0;
    } else if (shift > 0u) {
        scaled = v / (int64_t(1) << shift);
    }
    if (scaled > 127) return int8_t(127);
    if (scaled < -127) return int8_t(-127);
    return static_cast<int8_t>(scaled);
}

inline int8_t clamp_i8(int64_t v) noexcept {
    if (v > 127) return int8_t(127);
    if (v < -127) return int8_t(-127);
    return static_cast<int8_t>(v);
}

inline uint8_t i8_to_u8(int8_t v) noexcept {
    return static_cast<uint8_t>(v);
}

inline void requantize_buffer_i64_to_u8(const std::vector<int64_t>& src,
                                        uint32_t shift,
                                        std::vector<uint8_t>& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = i8_to_u8(requantize_i64_to_i8(src[i], shift));
    }
}

// Deterministic integer residual add: clamp_i8(requantize(proj, shift) + skip).
inline void residual_add_i8(const std::vector<int64_t>& proj_i64,
                            const std::vector<uint8_t>& skip_u8,
                            uint32_t shift,
                            std::vector<uint8_t>& out_u8) {
    const size_t n = proj_i64.size();
    out_u8.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t p = int64_t(requantize_i64_to_i8(proj_i64[i], shift));
        const int64_t s = int64_t(signed_byte(skip_u8[i]));
        out_u8[i] = i8_to_u8(clamp_i8(p + s));
    }
}

// Exact integer multi-head self-attention core:
//   Q_i8, K_i8, V_i8: shape d_model x K (row-major: [d * K + t])
//   1. Scaled dot-product scores: s(q, j) = (Q[:, q] . K[:, j]) / (1 << attn_score_shift)
//   2. Deterministic integer positive weight: w(q, j) = clamp(s(q, j) + 128, 1, 255)
//      (with optional causal mask j <= q)
//   3. Exact integer weighted average: Attn[d, q] = (sum_j w(q, j) * V[d, j]) / sum_j w(q, j)
//   4. Symmetric int8_t output requantization.
inline bool exact_integer_attention_core(const std::vector<uint8_t>& Q_u8,
                                         const std::vector<uint8_t>& K_u8,
                                         const std::vector<uint8_t>& V_u8,
                                         uint32_t d_model,
                                         uint32_t K,
                                         uint32_t num_heads,
                                         uint32_t attn_score_shift,
                                         bool causal_mask,
                                         std::vector<uint8_t>& attn_out_u8) {
    if (d_model == 0u || K == 0u || num_heads == 0u || (d_model % num_heads) != 0u) {
        return false;
    }
    const size_t expected = size_t(d_model) * K;
    if (Q_u8.size() != expected || K_u8.size() != expected || V_u8.size() != expected) {
        return false;
    }

    const uint32_t head_dim = d_model / num_heads;
    const int64_t score_div = (attn_score_shift < 63u) ? (int64_t(1) << attn_score_shift) : int64_t(1);
    attn_out_u8.assign(expected, 0u);
    std::vector<int64_t> weights(K, 0);

    for (uint32_t h = 0u; h < num_heads; ++h) {
        const uint32_t d0 = h * head_dim;
        for (uint32_t q = 0u; q < K; ++q) {
            const uint32_t j_limit = causal_mask ? (q + 1u) : K;
            int64_t sum_w = 0;
            for (uint32_t j = 0u; j < j_limit; ++j) {
                int64_t dot = 0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const size_t row_off = size_t(d0 + d) * K;
                    dot += int64_t(signed_byte(Q_u8[row_off + q])) *
                           int64_t(signed_byte(K_u8[row_off + j]));
                }
                const int64_t scaled = (attn_score_shift == 0u) ? dot : (dot / score_div);
                int64_t w = scaled + 128;
                if (w < 1) w = 1;
                if (w > 255) w = 255;
                weights[j] = w;
                sum_w += w;
            }
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const size_t row_off = size_t(d0 + d) * K;
                int64_t acc = 0;
                for (uint32_t j = 0u; j < j_limit; ++j) {
                    acc += weights[j] * int64_t(signed_byte(V_u8[row_off + j]));
                }
                const int64_t avg = acc / sum_w;
                attn_out_u8[row_off + q] = i8_to_u8(clamp_i8(avg));
            }
        }
    }
    return true;
}

// Exact integer gated MLP activation: ReLU(gate_i8) * up_i8 with deterministic shift & clamp.
inline void relu_sq_gate_i8(const std::vector<int64_t>& gate_i64,
                            const std::vector<int64_t>& up_i64,
                            uint32_t proj_shift,
                            uint32_t gate_shift,
                            std::vector<uint8_t>& out_u8) {
    const size_t n = gate_i64.size();
    out_u8.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t g = int64_t(requantize_i64_to_i8(gate_i64[i], proj_shift));
        const int64_t u = int64_t(requantize_i64_to_i8(up_i64[i], proj_shift));
        const int64_t relu_g = (g > 0) ? g : 0;
        const int64_t gated = relu_g * u;
        out_u8[i] = i8_to_u8(requantize_i64_to_i8(gated, gate_shift));
    }
}

// Uncompressed Dense INT8 Warp-32 GEMM Oracle Simulator (1 launch, 0 decompression writeback).
// Uses register-level warp-shuffle reduction (0 bank conflicts) and exact 128B coalesced HBM
// transaction counting via SimWarpCtx so DenseReference establishes a fair uncompressed baseline.
inline bool simulate_dense_uncompressed_gemm(const uint8_t* W,
                                             uint32_t rows,
                                             uint32_t cols,
                                             const uint8_t* X,
                                             uint32_t K,
                                             int64_t* Y_out,
                                             GnoWarpProfile& out_prof) {
    if (!W || !X || !Y_out || rows == 0u || cols == 0u || K == 0u) return false;
    out_prof = GnoWarpProfile{};
    out_prof.kernel_launches = 1u;

    const uint64_t total_bytes = uint64_t(rows) * uint64_t(cols);
    const uint32_t num_pages = uint32_t((total_bytes + kGnoPageSize - 1u) / kGnoPageSize);

    for (uint32_t p = 0u; p < num_pages; ++p) {
        const uint64_t page_start = uint64_t(p) * uint64_t(kGnoPageSize);
        const uint32_t page_len = uint32_t(std::min<uint64_t>(kGnoPageSize, total_bytes - page_start));
        SimWarpCtx ctx;
        ctx.record_smem_footprint(0u);

        uint32_t off = 0u;
        while (off < page_len) {
            const uint64_t gpos = page_start + off;
            const uint32_t r = uint32_t(gpos / cols);
            const uint32_t c = uint32_t(gpos % cols);
            const uint32_t seg = gno_dev::dev_min_u32(page_len - off, cols - c);

            if (K <= kGnoWarpSize && (kGnoWarpSize % K) == 0u) {
                const uint32_t cols_per_wave = kGnoWarpSize / K;
                ctx.begin_wave();
                for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                    ctx.set_lane(lane);
                    ctx.mark_active();
                    ctx.set_acc_i64(0);
                }
                ctx.end_wave();

                for (uint32_t i_base = 0u; i_base < seg; i_base += cols_per_wave) {
                    ctx.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx.set_lane(lane);
                        const uint32_t i = i_base + (lane / K);
                        const uint32_t k_loc = lane % K;
                        if (i < seg) {
                            ctx.mark_active();
                            const int64_t av = int64_t(gno_dev::dev_signed_byte(
                                ctx.ld_global_u8(W + page_start + off + i)));
                            const int64_t xv = int64_t(gno_dev::dev_signed_byte(
                                ctx.ld_global_u8(X + size_t(c + i) * K + k_loc)));
                            ctx.set_acc_i64(ctx.get_acc_i64() + av * xv);
                        }
                    }
                    ctx.end_wave();
                }

                gno_dev::warp_shfl_down_reduce_acc_i64(ctx, K);

                ctx.begin_wave();
                for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                    ctx.set_lane(lane);
                    if (lane < K) {
                        ctx.mark_active();
                        const int64_t sum = ctx.get_acc_i64();
                        if (sum != 0) {
                            ctx.atomic_add_global_i64(Y_out + size_t(r) * K + lane, sum);
                        }
                    }
                }
                ctx.end_wave();
            } else {
                for (uint32_t k = 0u; k < K; ++k) {
                    ctx.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx.set_lane(lane);
                        ctx.mark_active();
                        ctx.set_acc_i64(0);
                    }
                    ctx.end_wave();

                    for (uint32_t i_base = 0u; i_base < seg; i_base += kGnoWarpSize) {
                        ctx.begin_wave();
                        for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                            ctx.set_lane(lane);
                            const uint32_t i = i_base + lane;
                            if (i < seg) {
                                ctx.mark_active();
                                const int64_t av = int64_t(gno_dev::dev_signed_byte(
                                    ctx.ld_global_u8(W + page_start + off + i)));
                                const int64_t xv = int64_t(gno_dev::dev_signed_byte(
                                    ctx.ld_global_u8(X + size_t(c + i) * K + k)));
                                ctx.set_acc_i64(ctx.get_acc_i64() + av * xv);
                            }
                        }
                        ctx.end_wave();
                    }

                    gno_dev::warp_shfl_down_reduce_acc_i64(ctx, 1u);

                    ctx.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx.set_lane(lane);
                        if (lane == 0u) {
                            ctx.mark_active();
                            const int64_t sum = ctx.get_acc_i64();
                            if (sum != 0) {
                                ctx.atomic_add_global_i64(Y_out + size_t(r) * K + k, sum);
                            }
                        }
                    }
                    ctx.end_wave();
                }
            }
            off += seg;
        }
        out_prof.merge(ctx.profile());
    }
    out_prof.kernel_launches = 1u;
    return true;
}

// Helper: execute one compressed weight matrix using Track A zero-bank-conflict kernels.
inline bool run_single_compressed_projection(const GnoCompressedMatrix& mat,
                                             const uint8_t* X,
                                             uint32_t K,
                                             int64_t* Y_out,
                                             GnoWarpProfile& out_prof) {
    if (mat.codec_mode == kGnoCodecLowRankPage && mat.lr_basis.valid &&
        mat.compressed_pages == mat.extents.size()) {
        // Use Track A zero-conflict shared-basis kernel with M = 1 (0 bank conflicts, staged X).
        GnoDeviceLowRankObject obj{};
        obj.arena_base = mat.arena.data();
        obj.extents = mat.extents.data();
        obj.Y = Y_out;
        obj.num_pages = uint32_t(mat.extents.size());
        obj.reserved = 0u;

        GnoDeviceLowRankBatchArgs batch{};
        batch.objects = &obj;
        batch.X = X;
        batch.num_objects = 1u;
        batch.rows = mat.rows;
        batch.cols = mat.cols;
        batch.K = K;
        batch.page_size = kGnoPageSize;
        batch.flags = 0u;

        GnoDeviceLowRankDesc lr{};
        lr.V = mat.lr_basis.V.data();
        lr.proj_VX = nullptr;
        lr.denom = mat.lr_basis.denom;
        lr.rank = mat.lr_basis.rank;
        lr.cols = mat.lr_basis.cols;
        lr.valid = 1u;
        lr.reserved = 0u;

        return simulate_shared_basis_lowrank_batch(batch, lr, uint32_t(mat.extents.size()), out_prof);
    }

    GnoDeviceGemmArgs args{};
    args.arena_base = mat.arena.data();
    args.extents = mat.extents.data();
    args.X = X;
    args.Y = Y_out;
    args.rows = mat.rows;
    args.cols = mat.cols;
    args.K = K;
    args.num_pages = uint32_t(mat.extents.size());
    args.page_size = kGnoPageSize;
    args.flags = 0u;

    GnoDeviceLowRankDesc lr{};
    if (mat.lr_basis.valid) {
        lr.V = mat.lr_basis.V.data();
        lr.proj_VX = nullptr;
        lr.denom = mat.lr_basis.denom;
        lr.rank = mat.lr_basis.rank;
        lr.cols = mat.lr_basis.cols;
        lr.valid = 1u;
    }
    return simulate_fused_direct_gemm_swizzled(args, lr, out_prof);
}

// Helper: execute M compressed LowRank matrices sharing basis `shared_basis` in 1 kernel launch.
inline bool run_fused_lowrank_group(const GnoCompressedMatrix* const* mats,
                                    int64_t* const* ys,
                                    uint32_t M,
                                    const gno_hybrid::GnoLowRankBasis& shared_basis,
                                    const uint8_t* X,
                                    uint32_t K,
                                    GnoWarpProfile& out_prof) {
    if (M == 0u || !mats || !ys || !shared_basis.valid) return false;
    const uint32_t rows = mats[0]->rows;
    const uint32_t cols = mats[0]->cols;
    const uint32_t num_pages = uint32_t(mats[0]->extents.size());

    std::vector<GnoDeviceLowRankObject> objs(M);
    for (uint32_t m = 0u; m < M; ++m) {
        if (!mats[m] || !ys[m] || mats[m]->rows != rows || mats[m]->cols != cols ||
            mats[m]->extents.size() != num_pages) {
            return false;
        }
        objs[m].arena_base = mats[m]->arena.data();
        objs[m].extents = mats[m]->extents.data();
        objs[m].Y = ys[m];
        objs[m].num_pages = num_pages;
        objs[m].reserved = 0u;
    }

    GnoDeviceLowRankBatchArgs batch{};
    batch.objects = objs.data();
    batch.X = X;
    batch.num_objects = M;
    batch.rows = rows;
    batch.cols = cols;
    batch.K = K;
    batch.page_size = kGnoPageSize;
    batch.flags = 0u;

    GnoDeviceLowRankDesc lr{};
    lr.V = shared_basis.V.data();
    lr.proj_VX = nullptr;
    lr.denom = shared_basis.denom;
    lr.rank = shared_basis.rank;
    lr.cols = shared_basis.cols;
    lr.valid = 1u;
    lr.reserved = 0u;

    return simulate_shared_basis_lowrank_batch(batch, lr, num_pages, out_prof);
}

inline void accumulate_stage_profile(GnoWarpProfile& dst,
                                     uint32_t& total_launches,
                                     const GnoWarpProfile& stage) noexcept {
    dst.merge(stage);
    total_launches += stage.kernel_launches;
    dst.kernel_launches = total_launches;
}

// ============================================================================
// Synthetic Structured Weight Generators & Packing Helpers
// ============================================================================

inline std::vector<uint8_t> make_lowrank_weight_matrix(uint32_t rows,
                                                       uint32_t cols,
                                                       uint32_t obj_variant,
                                                       uint32_t basis_seed,
                                                       bool with_residuals,
                                                       uint32_t res_seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(res_seed);
    const uint32_t v_shift1 = (basis_seed % 5u) + 1u;
    const uint32_t v_mod2 = 8u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const int u1 = int(((r / 16u) + obj_variant * 3u + 1u) % 7u) - 3;
        const int u2 = int((r + obj_variant * 5u) % 5u) - 2;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int v1 = int(((c / 32u) + v_shift1) % 7u) - 3;
            const int v2 = int((c % v_mod2)) - 4;
            int val = u1 * v1 + u2 * v2;
            if (with_residuals && (((r * 131u + c * 17u + obj_variant * 29u) % 67u) == 0u)) {
                val += int(rng() % 9u) - 4;
            }
            val = std::max(-127, std::min(127, val));
            plain[size_t(r) * cols + c] = i8_to_u8(int8_t(val));
        }
    }
    return plain;
}

inline std::vector<uint8_t> make_bp4_weight_matrix(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        plain[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        if (i + 1 < plain.size()) plain[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
        if (i + 2 < plain.size()) plain[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        if (i + 3 < plain.size()) plain[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;
    }
    return plain;
}

inline std::vector<uint8_t> make_blocklz_weight_matrix(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    // Structured repeating INT8 weight motifs with sparse perturbations (high LZ77 compressibility)
    std::mt19937 rng(seed);
    int8_t motif[48];
    for (uint32_t i = 0u; i < 48u; ++i) {
        motif[i] = int8_t((int(rng() % 33u)) - 16);
    }
    for (size_t i = 0; i < plain.size(); ++i) {
        const size_t blk = i % 256u;
        int8_t v = 0;
        if (blk < 40u) {
            v = motif[0];
        } else if (blk < 80u) {
            v = motif[1u + (i % 4u)];
        } else {
            v = motif[i % 48u];
        }
        plain[i] = i8_to_u8(v);
    }
    return plain;
}

inline GnoCompressedMatrix pack_compressed_matrix(
    const std::string& name,
    uint8_t target_codec,
    const std::vector<uint8_t>& plain,
    uint32_t rows,
    uint32_t cols,
    const gno_hybrid::GnoLowRankBasis* external_basis = nullptr,
    uint32_t max_rank = 2u) {
    GnoCompressedMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.codec_mode = target_codec;
    m.plain = plain;

    if (target_codec == kGnoCodecLowRankPage) {
        if (external_basis != nullptr && external_basis->valid) {
            m.lr_basis = *external_basis;
        } else {
            m.lr_basis = gno_hybrid::fit_exact_lowrank_basis(plain.data(), rows, cols, max_rank);
        }
    }

    const uint32_t num_pages = uint32_t((plain.size() + kGnoPageSize - 1u) / kGnoPageSize);
    m.extents.reserve(num_pages);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t off = size_t(p) * kGnoPageSize;
        const uint32_t len = uint32_t(std::min<size_t>(kGnoPageSize, plain.size() - off));
        const uint8_t* src = plain.data() + off;

        std::vector<uint8_t> comp;
        bool ok = false;
        if (target_codec == kGnoCodecLowRankPage && m.lr_basis.valid) {
            ok = gno_hybrid::encode_lowrank_page(m.lr_basis, src, len, comp);
        } else if (target_codec == kGnoCodecBytePlaneDirect4) {
            ok = gno_hybrid::encode_byte_plane_direct4(src, len, comp);
        } else if (target_codec == kGnoCodecBlockLz) {
            ok = gno_hybrid::encode_block_lz(src, len, comp);
        }

        while ((m.arena.size() & 15u) != 0u) m.arena.push_back(0u);
        GnoExtentDesc ext{};
        ext.arena_offset = uint64_t(m.arena.size());
        ext.logical_bytes = len;
        ext.crc32 = crc32(src, len);
        ext.content_version = 1u;
        ext.flags = kGnoExtentValid | kGnoExtentDirectCompiled;

        if (ok && !comp.empty()) {
            ext.compressed_bytes = uint32_t(comp.size());
            ext.codec_mode = target_codec;
            m.arena.insert(m.arena.end(), comp.begin(), comp.end());
            ++m.compressed_pages;
        } else {
            ext.compressed_bytes = len;
            ext.codec_mode = kGnoCodecRaw;
            m.arena.insert(m.arena.end(), src, src + len);
            ++m.raw_fallback_pages;
        }
        m.extents.push_back(ext);
    }
    return m;
}

} // namespace gno_tx

// Build a complete 7-projection Transformer decoder layer with either:
//   - HomogeneousLowRank: all 7 projections ExactLowRankPage (QKV share V, Gate/Up share V)
//   - Heterogeneous3Codec: QKV + Gate/Up ExactLowRankPage, O BytePlaneDirect4, Down BlockLz
inline GnoTransformerLayerWeights build_transformer_decoder_layer(
    const GnoTransformerConfig& cfg,
    GnoLayerCodecProfile profile,
    uint32_t seed = 2026u) {
    GnoTransformerLayerWeights layer;
    layer.cfg = cfg;
    layer.codec_profile = profile;

    const uint32_t D = cfg.d_model;
    const uint32_t F = cfg.d_ff;

    // 1. Fit shared QKV low-rank basis V_qkv (rank x d_model) on pure rank-2 skeleton
    const auto qkv_skel = gno_tx::make_lowrank_weight_matrix(D, D, 0u, seed + 1u, false, seed + 11u);
    layer.qkv_shared_basis =
        gno_hybrid::fit_exact_lowrank_basis(qkv_skel.data(), D, D, cfg.max_rank);

    const auto q_plain = gno_tx::make_lowrank_weight_matrix(D, D, 0u, seed + 1u, true, seed + 101u);
    const auto k_plain = gno_tx::make_lowrank_weight_matrix(D, D, 1u, seed + 1u, true, seed + 102u);
    const auto v_plain = gno_tx::make_lowrank_weight_matrix(D, D, 2u, seed + 1u, true, seed + 103u);

    layer.W_Q = gno_tx::pack_compressed_matrix(
        "W_Q", kGnoCodecLowRankPage, q_plain, D, D, &layer.qkv_shared_basis, cfg.max_rank);
    layer.W_K = gno_tx::pack_compressed_matrix(
        "W_K", kGnoCodecLowRankPage, k_plain, D, D, &layer.qkv_shared_basis, cfg.max_rank);
    layer.W_V = gno_tx::pack_compressed_matrix(
        "W_V", kGnoCodecLowRankPage, v_plain, D, D, &layer.qkv_shared_basis, cfg.max_rank);

    // 2. Output projection W_O (d_model x d_model)
    if (profile == GnoLayerCodecProfile::HomogeneousLowRank) {
        const auto o_skel = gno_tx::make_lowrank_weight_matrix(D, D, 3u, seed + 2u, false, seed + 21u);
        layer.o_basis = gno_hybrid::fit_exact_lowrank_basis(o_skel.data(), D, D, cfg.max_rank);
        const auto o_plain = gno_tx::make_lowrank_weight_matrix(D, D, 3u, seed + 2u, true, seed + 104u);
        layer.W_O = gno_tx::pack_compressed_matrix(
            "W_O", kGnoCodecLowRankPage, o_plain, D, D, &layer.o_basis, cfg.max_rank);
    } else {
        const auto o_plain = gno_tx::make_bp4_weight_matrix(D, D, seed + 204u);
        layer.W_O = gno_tx::pack_compressed_matrix(
            "W_O", kGnoCodecBytePlaneDirect4, o_plain, D, D, nullptr, cfg.max_rank);
    }

    // 3. Shared Gate + Up low-rank basis V_mlp (rank x d_model)
    const auto mlp_skel = gno_tx::make_lowrank_weight_matrix(F, D, 4u, seed + 3u, false, seed + 31u);
    layer.gate_up_shared_basis =
        gno_hybrid::fit_exact_lowrank_basis(mlp_skel.data(), F, D, cfg.max_rank);

    const auto gate_plain = gno_tx::make_lowrank_weight_matrix(F, D, 4u, seed + 3u, true, seed + 105u);
    const auto up_plain = gno_tx::make_lowrank_weight_matrix(F, D, 5u, seed + 3u, true, seed + 106u);

    layer.W_gate = gno_tx::pack_compressed_matrix(
        "W_gate", kGnoCodecLowRankPage, gate_plain, F, D, &layer.gate_up_shared_basis, cfg.max_rank);
    layer.W_up = gno_tx::pack_compressed_matrix(
        "W_up", kGnoCodecLowRankPage, up_plain, F, D, &layer.gate_up_shared_basis, cfg.max_rank);

    // 4. MLP Down projection W_down (d_model x d_ff)
    if (profile == GnoLayerCodecProfile::HomogeneousLowRank) {
        const auto d_skel = gno_tx::make_lowrank_weight_matrix(D, F, 6u, seed + 4u, false, seed + 41u);
        layer.down_basis = gno_hybrid::fit_exact_lowrank_basis(d_skel.data(), D, F, cfg.max_rank);
        const auto d_plain = gno_tx::make_lowrank_weight_matrix(D, F, 6u, seed + 4u, true, seed + 107u);
        layer.W_down = gno_tx::pack_compressed_matrix(
            "W_down", kGnoCodecLowRankPage, d_plain, D, F, &layer.down_basis, cfg.max_rank);
    } else {
        const auto d_plain = gno_tx::make_blocklz_weight_matrix(D, F, seed + 207u);
        layer.W_down = gno_tx::pack_compressed_matrix(
            "W_down", kGnoCodecBlockLz, d_plain, D, F, nullptr, cfg.max_rank);
    }

    return layer;
}

// Execute a full 7-projection Transformer decoder layer in the requested mode.
inline GnoTransformerRunResult run_transformer_decoder_layer(
    const GnoTransformerLayerWeights& layer,
    const std::vector<uint8_t>& X,
    uint32_t K,
    GnoTransformerExecMode mode) {
    GnoTransformerRunResult res;
    res.mode = mode;

    const uint32_t D = layer.cfg.d_model;
    const uint32_t F = layer.cfg.d_ff;
    if (D == 0u || F == 0u || K == 0u || X.size() != size_t(D) * K) {
        return res;
    }

    res.q_i64.assign(size_t(D) * K, 0);
    res.k_i64.assign(size_t(D) * K, 0);
    res.v_i64.assign(size_t(D) * K, 0);
    res.o_i64.assign(size_t(D) * K, 0);
    res.gate_i64.assign(size_t(F) * K, 0);
    res.up_i64.assign(size_t(F) * K, 0);
    res.down_i64.assign(size_t(D) * K, 0);
    res.output_i64.assign(size_t(D) * K, 0);

    const auto t0 = std::chrono::steady_clock::now();

    // ---- Stage 1: Q, K, V Projections ----
    if (mode == GnoTransformerExecMode::DenseReference) {
        GnoWarpProfile pq{}, pk{}, pv{};
        if (!gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_Q.plain.data(), D, D, X.data(), K, res.q_i64.data(), pq) ||
            !gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_K.plain.data(), D, D, X.data(), K, res.k_i64.data(), pk) ||
            !gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_V.plain.data(), D, D, X.data(), K, res.v_i64.data(), pv)) {
            return res;
        }
        uint32_t qkv_launches = 0u;
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pq);
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pk);
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pv);
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.qkv_profile);
    } else if (mode == GnoTransformerExecMode::FusedZeroDecomp && layer.qkv_can_fuse()) {
        const GnoCompressedMatrix* mats[3] = {&layer.W_Q, &layer.W_K, &layer.W_V};
        int64_t* ys[3] = {res.q_i64.data(), res.k_i64.data(), res.v_i64.data()};
        if (!gno_tx::run_fused_lowrank_group(
                mats, ys, 3u, layer.qkv_shared_basis, X.data(), K, res.qkv_profile)) {
            return res;
        }
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.qkv_profile);
    } else {
        GnoWarpProfile pq{}, pk{}, pv{};
        if (!gno_tx::run_single_compressed_projection(layer.W_Q, X.data(), K, res.q_i64.data(), pq) ||
            !gno_tx::run_single_compressed_projection(layer.W_K, X.data(), K, res.k_i64.data(), pk) ||
            !gno_tx::run_single_compressed_projection(layer.W_V, X.data(), K, res.v_i64.data(), pv)) {
            return res;
        }
        uint32_t qkv_launches = 0u;
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pq);
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pk);
        gno_tx::accumulate_stage_profile(res.qkv_profile, qkv_launches, pv);
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.qkv_profile);
    }

    // ---- Stage 2: Exact Integer Multi-Head Attention Core ----
    std::vector<uint8_t> q_u8, k_u8, v_u8;
    gno_tx::requantize_buffer_i64_to_u8(res.q_i64, layer.cfg.proj_shift, q_u8);
    gno_tx::requantize_buffer_i64_to_u8(res.k_i64, layer.cfg.proj_shift, k_u8);
    gno_tx::requantize_buffer_i64_to_u8(res.v_i64, layer.cfg.proj_shift, v_u8);
    if (!gno_tx::exact_integer_attention_core(q_u8, k_u8, v_u8, D, K, layer.cfg.num_heads,
                                              layer.cfg.attn_score_shift, layer.cfg.causal_mask,
                                              res.attn_out_i8)) {
        return res;
    }

    // ---- Stage 3: Output Projection W_O + Residual Skip ----
    if (mode == GnoTransformerExecMode::DenseReference) {
        if (!gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_O.plain.data(), D, D, res.attn_out_i8.data(), K, res.o_i64.data(),
                res.o_profile)) {
            return res;
        }
    } else {
        if (!gno_tx::run_single_compressed_projection(
                layer.W_O, res.attn_out_i8.data(), K, res.o_i64.data(), res.o_profile)) {
            return res;
        }
    }
    gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.o_profile);
    gno_tx::residual_add_i8(res.o_i64, X, layer.cfg.proj_shift, res.post_attn_i8);

    // ---- Stage 4: MLP Gate + Up Projections + Exact Integer Gated Activation ----
    if (mode == GnoTransformerExecMode::DenseReference) {
        GnoWarpProfile pg{}, pu{};
        if (!gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_gate.plain.data(), F, D, res.post_attn_i8.data(), K, res.gate_i64.data(), pg) ||
            !gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_up.plain.data(), F, D, res.post_attn_i8.data(), K, res.up_i64.data(), pu)) {
            return res;
        }
        uint32_t gu_launches = 0u;
        gno_tx::accumulate_stage_profile(res.gate_up_profile, gu_launches, pg);
        gno_tx::accumulate_stage_profile(res.gate_up_profile, gu_launches, pu);
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.gate_up_profile);
    } else if (mode == GnoTransformerExecMode::FusedZeroDecomp && layer.gate_up_can_fuse()) {
        const GnoCompressedMatrix* mats[2] = {&layer.W_gate, &layer.W_up};
        int64_t* ys[2] = {res.gate_i64.data(), res.up_i64.data()};
        if (!gno_tx::run_fused_lowrank_group(
                mats, ys, 2u, layer.gate_up_shared_basis, res.post_attn_i8.data(), K,
                res.gate_up_profile)) {
            return res;
        }
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.gate_up_profile);
    } else {
        GnoWarpProfile pg{}, pu{};
        if (!gno_tx::run_single_compressed_projection(
                layer.W_gate, res.post_attn_i8.data(), K, res.gate_i64.data(), pg) ||
            !gno_tx::run_single_compressed_projection(
                layer.W_up, res.post_attn_i8.data(), K, res.up_i64.data(), pu)) {
            return res;
        }
        uint32_t gu_launches = 0u;
        gno_tx::accumulate_stage_profile(res.gate_up_profile, gu_launches, pg);
        gno_tx::accumulate_stage_profile(res.gate_up_profile, gu_launches, pu);
        gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.gate_up_profile);
    }

    gno_tx::relu_sq_gate_i8(res.gate_i64, res.up_i64, layer.cfg.proj_shift,
                            layer.cfg.gate_shift, res.mlp_act_i8);

    // ---- Stage 5: MLP Down Projection W_down + Residual Skip ----
    if (mode == GnoTransformerExecMode::DenseReference) {
        if (!gno_tx::simulate_dense_uncompressed_gemm(
                layer.W_down.plain.data(), D, F, res.mlp_act_i8.data(), K, res.down_i64.data(),
                res.down_profile)) {
            return res;
        }
    } else {
        if (!gno_tx::run_single_compressed_projection(
                layer.W_down, res.mlp_act_i8.data(), K, res.down_i64.data(), res.down_profile)) {
            return res;
        }
    }
    gno_tx::accumulate_stage_profile(res.total_profile, res.gemm_launches, res.down_profile);

    // Final residual connection (both exact int64_t and requantized int8_t outputs)
    const int64_t skip_scale = (layer.cfg.proj_shift < 63u)
                                   ? (int64_t(1) << layer.cfg.proj_shift)
                                   : int64_t(1);
    for (size_t i = 0; i < res.down_i64.size(); ++i) {
        res.output_i64[i] = res.down_i64[i] + int64_t(signed_byte(res.post_attn_i8[i])) * skip_scale;
    }
    gno_tx::residual_add_i8(res.down_i64, res.post_attn_i8, layer.cfg.proj_shift, res.output_i8);

    const auto t1 = std::chrono::steady_clock::now();
    res.host_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ok = true;
    return res;
}

inline bool transformer_results_bit_exact(const GnoTransformerRunResult& a,
                                          const GnoTransformerRunResult& b) noexcept {
    return a.ok && b.ok &&
           a.q_i64 == b.q_i64 &&
           a.k_i64 == b.k_i64 &&
           a.v_i64 == b.v_i64 &&
           a.attn_out_i8 == b.attn_out_i8 &&
           a.o_i64 == b.o_i64 &&
           a.post_attn_i8 == b.post_attn_i8 &&
           a.gate_i64 == b.gate_i64 &&
           a.up_i64 == b.up_i64 &&
           a.mlp_act_i8 == b.mlp_act_i8 &&
           a.down_i64 == b.down_i64 &&
           a.output_i64 == b.output_i64 &&
           a.output_i8 == b.output_i8;
}

inline GnoTransformerLayerComparison compare_transformer_layer_modes(
    const GnoTransformerLayerWeights& layer,
    const std::vector<uint8_t>& X,
    uint32_t K) {
    GnoTransformerLayerComparison cmp;
    cmp.dense = run_transformer_decoder_layer(layer, X, K, GnoTransformerExecMode::DenseReference);
    cmp.independent =
        run_transformer_decoder_layer(layer, X, K, GnoTransformerExecMode::IndependentCompressed);
    cmp.fused =
        run_transformer_decoder_layer(layer, X, K, GnoTransformerExecMode::FusedZeroDecomp);

    cmp.bit_exact_independent_vs_dense = transformer_results_bit_exact(cmp.independent, cmp.dense);
    cmp.bit_exact_fused_vs_dense = transformer_results_bit_exact(cmp.fused, cmp.dense);

    const double db = double(cmp.dense.total_profile.total_hbm_bytes());
    const double ib = double(cmp.independent.total_profile.total_hbm_bytes());
    const double fb = double(cmp.fused.total_profile.total_hbm_bytes());
    if (fb > 0.0 && ib > 0.0 && db > 0.0) {
        cmp.hbm_speedup_fused_vs_dense = db / fb;
        cmp.hbm_speedup_fused_vs_independent = ib / fb;
        cmp.hbm_speedup_independent_vs_dense = db / ib;
        cmp.hbm_reduction_fused_vs_dense_pct = 100.0 * (1.0 - fb / db);
        cmp.hbm_reduction_fused_vs_independent_pct = 100.0 * (1.0 - fb / ib);
    }
    return cmp;
}

} // namespace nse
