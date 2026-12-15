#pragma once
#include "fused_structured_cta.h"
#include <cuda_runtime_api.h>

namespace nse {

// EXPERIMENTAL: CUDA compilation and GPU execution of this header/kernel are
// unverified in environments without a CUDA toolkit and physical GPU (Issue #1).
//
// Asynchronous device-resident 1-kernel fused ExactLowRank GEMM API.
// The host value `v` contains device pointers; caller owns all device buffers,
// lengths, and lifetimes, and inputs/outputs must be disjoint.
// All addresses must remain stable until `stream` completes. No implicit CPU
// fallback.
//
// Computes exact int64 Y(rows x k_cols) = (U * (V^T * X)) / D + R * X
// in a single kernel launch (0 inter-kernel syncs, 0 global-memory Z bytes),
// keeping Z_smem[kFusedLrMaxRank][kFusedLrTileK] (4,096 B) in CTA shared memory.
// Requires 1 <= v.rank <= kFusedLrMaxRank (8) and v.denominator > 0.
cudaError_t gemm_exact_lowrank_fused1k_cuda(
    ExactLowRankDeviceView v,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    cudaStream_t stream = nullptr);

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H9b Persistent-CTA Z-Reuse 1-kernel fused ExactLowRank GEMM API.
// Each CTA computes Z_smem[8][64] (4,096 B) ONCE, synchronizes ONCE, and loops
// across `m_tiles_per_cta` row tiles (64 rows each), reusing Z_smem to cut
// V^T * X replication by up to m_tiles_per_cta while keeping 0 global Z bytes.
// Requires m_tiles_per_cta >= 1, 1 <= v.rank <= kFusedLrMaxRank (8), and v.denominator > 0.
cudaError_t launch_fused_exact_lowrank_persistent_gemm_cuda(
    ExactLowRankDeviceView v,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream = nullptr);

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H10b 1-Kernel Fused BytePlane Shared-Memory Unpack-GEMM API.
// Each CTA owns `m_tiles_per_cta` row tiles (64 rows each) and one 64-col K-tile,
// streaming X in 64-row N-chunks into CTA shared memory (`x_smem[64][64]`).
// Constant planes skip global weight reads entirely via SMEM column-sum reductions;
// Dense planes unpack directly into registers with 0 global decompression buffer.
// Cleanly returns cudaErrorNotSupported if any plane uses a non-flat codec
// (e.g. SparseCSR / ExactLowRank / RLE), so callers can fall back.
cudaError_t launch_fused_byteplane_gemm_cuda(
    BytePlaneDeviceView bp,
    const int8_t* x_nk,
    uint32_t k_cols,
    int64_t* y_mk,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream = nullptr);


// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H11b 1-Kernel Fused SparseCSR Shared-Memory X-Reuse Persistent-CTA GEMM API.
// Each CTA owns `m_tiles_per_cta` row tiles (64 rows each) and one 64-col K-tile,
// streaming X in 64-row N-chunks into CTA shared memory (`x_smem[64][64]`, 4 KiB)
// and skipping empty CSR rows in O(1) with 0 global decompression buffer.
// Requires m_tiles_per_cta >= 1 and valid device pointers in `csr`, `x_nk`, `y_mk`.
cudaError_t launch_fused_sparse_csr_gemm_cuda(
    SparseCsrDeviceView csr,
    const int8_t* x_nk,
    uint32_t k_cols,
    int64_t* y_mk,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream = nullptr);

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H12b 1-Kernel Persistent-CTA ExactLowRank GEMM with Register-Fused int8_t Epilogue.
// Each CTA computes Z_smem[8][64] (4,096 B) ONCE, synchronizes ONCE, loops across
// `m_tiles_per_cta` row tiles (64 rows each), and applies ReLU + arithmetic right shift
// + [-128, 127] clamp directly in registers before writing `int8_t` output (`M * K * 1 B`
// instead of `M * K * 8 B`), so no `int64_t` intermediate buffer is ever written to global
// memory (8.0x intermediate writeback reduction, 0 global Z bytes).
// Requires m_tiles_per_cta >= 1, 1 <= v.rank <= kFusedLrMaxRank (8), and v.denominator > 0.
cudaError_t launch_fused_exact_lowrank_epilogue_i8_cuda(
    ExactLowRankDeviceView v,
    const int8_t* x_nk,
    uint32_t k_cols,
    int8_t* y_mk_i8,
    FusedMlpEpilogueConfig ep,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream = nullptr);

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware;
// gated under NSE_ENABLE_CUDA):
// H13b 1-Kernel Fused Flash-Compressed KV Q*K^T Attention Weights API.
// Computes Z_K = V_K^T * Q^T (rank x q_tile) ONCE in CTA shared memory (`z_smem[16][64]`,
// 8,192 B), synchronizes ONCE, streams K row tiles (`cfg.kv_tile_s` rows), and writes
// epilogue-fused `int8_t` attention weights `p_out_sq_i8` (seq_len x q_tokens) directly
// from registers (0 global `int64_t` score matrix writeback, 0 global K decompression).
// Requires 1 <= k_lr.rank <= kFusedKvMaxRank (16), k_lr.denominator > 0,
// k_lr.rows == cfg.seq_len, k_lr.cols == cfg.d_head, and cfg.kv_tile_s >= 1.
cudaError_t launch_fused_compressed_kv_qk_cuda(
    ExactLowRankDeviceView k_lr,
    const int8_t* q_t_dk,
    FusedCompressedKvAttentionConfig cfg,
    int8_t* p_out_sq_i8,
    cudaStream_t stream = nullptr);

} // namespace nse
