// EXPERIMENTAL: CUDA compilation and GPU execution of these kernels are
// unverified in environments without a CUDA toolkit and physical GPU.
// Functional equivalence of the exact 2D CTA grid, shared-memory Z tiling,
// and H9b persistent-CTA row-tile loop is verified bit-for-bit by the CPU CTA
// simulator in fused_structured_cta.h.

#include "nse/structured_cuda.h"
#include <cuda_runtime.h>

namespace nse {
namespace {

constexpr uint32_t kFusedLrBlockThreads = 256;

__device__ inline int8_t signed_byte_i8(uint8_t b) {
    return static_cast<int8_t>(b < 128u ? static_cast<int>(b) : static_cast<int>(b) - 256);
}

// 1-kernel fused shared-memory ExactLowRank GEMM kernel (H8a):
//   Grid:  dim3(ceil(k_cols / 64), ceil(rows / 64), 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  z_smem[8][64] of int64_t = 4,096 bytes per CTA (0 global Z bytes)
__global__ void gemm_exact_lowrank_fused1k_kernel(
    ExactLowRankDeviceView v,
    const uint8_t* __restrict__ x,
    uint32_t k_cols,
    int64_t* __restrict__ y) {
    __shared__ int64_t z_smem[kFusedLrMaxRank][kFusedLrTileK];

    const uint32_t k0 = blockIdx.x * kFusedLrTileK;
    const uint32_t r0 = blockIdx.y * kFusedLrTileM;
    if (k0 >= k_cols || r0 >= v.rows) return;

    const uint32_t k_rem = k_cols - k0;
    const uint32_t m_rem = v.rows - r0;
    const uint32_t k_tile = (k_rem < kFusedLrTileK) ? k_rem : kFusedLrTileK;
    const uint32_t m_tile = (m_rem < kFusedLrTileM) ? m_rem : kFusedLrTileM;

    const uint32_t tid = threadIdx.x;
    const uint32_t rank = v.rank;

    // Stage 1: Cooperative block projection into CTA-local z_smem[rank][k_tile].
    // Each (t, lk) slot is owned by a single thread -> race-free, zero atomics.
    const uint32_t z_elems = rank * k_tile;
    for (uint32_t idx = tid; idx < z_elems; idx += blockDim.x) {
        const uint32_t t = idx / k_tile;
        const uint32_t lk = idx % k_tile;
        const uint32_t k_col = k0 + lk;
        int64_t acc = 0;
        for (uint32_t j = 0; j < v.cols; ++j) {
            const int64_t vjt = static_cast<int64_t>(v.v[static_cast<size_t>(j) * rank + t]);
            const int64_t xjk = static_cast<int64_t>(
                signed_byte_i8(x[static_cast<size_t>(j) * k_cols + k_col]));
            acc += vjt * xjk;
        }
        z_smem[t][lk] = acc;
    }

    __syncthreads();

    // Stage 2: In-CTA fused reconstruction (U * z_smem) / D + sparse residual R * X.
    const uint32_t out_elems = m_tile * k_tile;
    for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
        const uint32_t li = idx / k_tile;
        const uint32_t lk = idx % k_tile;
        const uint32_t i = r0 + li;
        const uint32_t k_col = k0 + lk;

        const int32_t* ui = v.u + static_cast<size_t>(i) * rank;
        int64_t acc = 0;
        for (uint32_t t = 0; t < rank; ++t) {
            acc += static_cast<int64_t>(ui[t]) * z_smem[t][lk];
        }
        if (v.denominator != 1) {
            acc /= v.denominator;
        }
        if (v.nnz_res > 0) {
            const uint32_t p_begin = v.res_row_ptr[i];
            const uint32_t p_end = v.res_row_ptr[static_cast<size_t>(i) + 1];
            for (uint32_t p = p_begin; p < p_end; ++p) {
                const uint32_t col = v.res_col_idx[p];
                const int64_t rv = static_cast<int64_t>(v.res_values[p]);
                const int64_t xck = static_cast<int64_t>(
                    signed_byte_i8(x[static_cast<size_t>(col) * k_cols + k_col]));
                acc += rv * xck;
            }
        }
        y[static_cast<size_t>(i) * k_cols + k_col] = acc;
    }
}

// EXPERIMENTAL PROTOTYPE (not yet compiled or verified on physical GPU hardware):
// H9b Persistent-CTA Z-Reuse 1-kernel fused ExactLowRank GEMM kernel:
//   Grid:  dim3(ceil(k_cols / 64), ceil(ceil(rows / 64) / m_tiles_per_cta), 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  z_smem[8][64] of int64_t = 4,096 bytes per CTA (0 global Z bytes)
// Each CTA computes z_smem ONCE, synchronizes ONCE, and loops over
// m_tiles_per_cta row tiles reusing z_smem read-only.
__global__ void gemm_exact_lowrank_fused1k_persistent_kernel(
    ExactLowRankDeviceView v,
    const uint8_t* __restrict__ x,
    uint32_t k_cols,
    int64_t* __restrict__ y,
    uint32_t m_tiles_per_cta) {
    __shared__ int64_t z_smem[kFusedLrMaxRank][kFusedLrTileK];

    const uint32_t k0 = blockIdx.x * kFusedLrTileK;
    const uint64_t r0_first64 =
        static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta * kFusedLrTileM;
    if (k0 >= k_cols || r0_first64 >= v.rows) return;

    const uint32_t k_rem = k_cols - k0;
    const uint32_t k_tile = (k_rem < kFusedLrTileK) ? k_rem : kFusedLrTileK;
    const uint32_t tid = threadIdx.x;
    const uint32_t rank = v.rank;

    // Stage 1: Compute z_smem[rank][k_tile] = V^T * X_tile ONCE per CTA.
    const uint32_t z_elems = rank * k_tile;
    for (uint32_t idx = tid; idx < z_elems; idx += blockDim.x) {
        const uint32_t t = idx / k_tile;
        const uint32_t lk = idx % k_tile;
        const uint32_t k_col = k0 + lk;
        int64_t acc = 0;
        for (uint32_t j = 0; j < v.cols; ++j) {
            const int64_t vjt = static_cast<int64_t>(v.v[static_cast<size_t>(j) * rank + t]);
            const int64_t xjk = static_cast<int64_t>(
                signed_byte_i8(x[static_cast<size_t>(j) * k_cols + k_col]));
            acc += vjt * xjk;
        }
        z_smem[t][lk] = acc;
    }

    __syncthreads();

    // Stage 2: Persistent row-tile loop reusing read-only z_smem across
    // m_tiles_per_cta tiles of 64 rows each (no additional __syncthreads needed).
    for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
        const uint64_t r0_64 =
            (static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta + mt) * kFusedLrTileM;
        if (r0_64 >= v.rows) break;
        const uint32_t r0 = static_cast<uint32_t>(r0_64);
        const uint32_t m_rem = v.rows - r0;
        const uint32_t m_tile = (m_rem < kFusedLrTileM) ? m_rem : kFusedLrTileM;

        const uint32_t out_elems = m_tile * k_tile;
        for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
            const uint32_t li = idx / k_tile;
            const uint32_t lk = idx % k_tile;
            const uint32_t i = r0 + li;
            const uint32_t k_col = k0 + lk;

            const int32_t* ui = v.u + static_cast<size_t>(i) * rank;
            int64_t acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += static_cast<int64_t>(ui[t]) * z_smem[t][lk];
            }
            if (v.denominator != 1) {
                acc /= v.denominator;
            }
            if (v.nnz_res > 0) {
                const uint32_t p_begin = v.res_row_ptr[i];
                const uint32_t p_end = v.res_row_ptr[static_cast<size_t>(i) + 1];
                for (uint32_t p = p_begin; p < p_end; ++p) {
                    const uint32_t col = v.res_col_idx[p];
                    const int64_t rv = static_cast<int64_t>(v.res_values[p]);
                    const int64_t xck = static_cast<int64_t>(
                        signed_byte_i8(x[static_cast<size_t>(col) * k_cols + k_col]));
                    acc += rv * xck;
                }
            }
            y[static_cast<size_t>(i) * k_cols + k_col] = acc;
        }
    }
}

} // namespace

cudaError_t gemm_exact_lowrank_fused1k_cuda(
    ExactLowRankDeviceView v,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    cudaStream_t stream) {
    if (!v.rows || !v.cols || !k_cols) {
        return cudaErrorInvalidValue;
    }
    if (!v.rank || v.rank > kFusedLrMaxRank) {
        return cudaErrorInvalidValue;
    }
    if (v.denominator <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!v.u || !v.v || !x || !y) {
        return cudaErrorInvalidValue;
    }
    if (v.nnz_res > 0 && (!v.res_row_ptr || !v.res_col_idx || !v.res_values)) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(
        (k_cols + kFusedLrTileK - 1) / kFusedLrTileK,
        (v.rows + kFusedLrTileM - 1) / kFusedLrTileM,
        1);
    const dim3 block(kFusedLrBlockThreads, 1, 1);

    gemm_exact_lowrank_fused1k_kernel<<<grid, block, 0, stream>>>(v, x, k_cols, y);
    return cudaGetLastError();
}

cudaError_t launch_fused_exact_lowrank_persistent_gemm_cuda(
    ExactLowRankDeviceView v,
    const uint8_t* x,
    uint32_t k_cols,
    int64_t* y,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream) {
    if (m_tiles_per_cta == 0) {
        return cudaErrorInvalidValue;
    }
    if (!v.rows || !v.cols || !k_cols) {
        return cudaErrorInvalidValue;
    }
    if (!v.rank || v.rank > kFusedLrMaxRank) {
        return cudaErrorInvalidValue;
    }
    if (v.denominator <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!v.u || !v.v || !x || !y) {
        return cudaErrorInvalidValue;
    }
    if (v.nnz_res > 0 && (!v.res_row_ptr || !v.res_col_idx || !v.res_values)) {
        return cudaErrorInvalidValue;
    }

    const uint32_t total_m_tiles = (v.rows + kFusedLrTileM - 1) / kFusedLrTileM;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const dim3 grid(
        (k_cols + kFusedLrTileK - 1) / kFusedLrTileK,
        grid_y,
        1);
    const dim3 block(kFusedLrBlockThreads, 1, 1);

    gemm_exact_lowrank_fused1k_persistent_kernel<<<grid, block, 0, stream>>>(
        v, x, k_cols, y, m_tiles_per_cta);
    return cudaGetLastError();
}

} // namespace nse
