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

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H10b 1-Kernel Fused BytePlane Shared-Memory Unpack-GEMM kernel:
//   Grid:  dim3(ceil(k_cols / 64), ceil(ceil(rows / 64) / m_tiles_per_cta), 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  x_smem[64][64] (4,096 B) + col_sum_smem[4][64] (2,048 B) = 6,144 B/CTA
// Streams X in 64-row N-chunks into CTA shared memory and reuses x_smem across
// `m_tiles_per_cta` row tiles. Constant planes skip global weight reads entirely
// via SMEM column-sum reductions; Dense planes unpack directly into registers
// with 0 global decompression buffer.
__global__ void fused_byteplane_gemm_kernel(
    BytePlaneDeviceView bp,
    const int8_t* __restrict__ x_nk,
    uint32_t k_cols,
    int64_t* __restrict__ y_mk,
    uint32_t m_tiles_per_cta) {
    __shared__ int8_t x_smem[kFusedBpTileN][kFusedBpTileK];
    __shared__ int64_t col_sum_smem[kFusedBpMaxPlanes][kFusedBpTileK];

    const uint32_t k0 = blockIdx.x * kFusedBpTileK;
    const uint64_t r0_first64 =
        static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta * kFusedBpTileM;
    if (k0 >= k_cols || r0_first64 >= bp.rows) return;

    const uint32_t k_rem = k_cols - k0;
    const uint32_t k_tile = (k_rem < kFusedBpTileK) ? k_rem : kFusedBpTileK;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = static_cast<uint32_t>(bp.stride);
    const uint32_t pcols = bp.cols / stride;

    for (uint32_t n0 = 0; n0 < bp.cols; n0 += kFusedBpTileN) {
        const uint32_t n_rem = bp.cols - n0;
        const uint32_t n_tile = (n_rem < kFusedBpTileN) ? n_rem : kFusedBpTileN;

        // 1) Cooperative load of x_smem[n_tile][k_tile].
        const uint32_t x_elems = n_tile * k_tile;
        for (uint32_t idx = tid; idx < x_elems; idx += blockDim.x) {
            const uint32_t ln = idx / k_tile;
            const uint32_t lk = idx % k_tile;
            x_smem[ln][lk] = x_nk[static_cast<size_t>(n0 + ln) * k_cols + (k0 + lk)];
        }
        __syncthreads();

        // 2) Constant-plane skipping: compute SMEM column sums once per N-chunk (0 weight reads).
        for (uint32_t s = 0; s < stride; ++s) {
            if (bp.plane_codec[s] != static_cast<uint8_t>(BytePlaneCodec::Constant) ||
                bp.const_val[s] == 0) {
                continue;
            }
            const uint32_t first_ln = (s + stride - (n0 % stride)) % stride;
            for (uint32_t lk = tid; lk < k_tile; lk += blockDim.x) {
                int64_t csum = 0;
                for (uint32_t ln = first_ln; ln < n_tile; ln += stride) {
                    csum += static_cast<int64_t>(x_smem[ln][lk]);
                }
                col_sum_smem[s][lk] = csum * static_cast<int64_t>(bp.const_val[s]);
            }
        }
        __syncthreads();

        // 3) Persistent row-tile loop reusing x_smem and col_sum_smem across m_tiles_per_cta tiles.
        for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
            const uint64_t r0_64 =
                (static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta + mt) * kFusedBpTileM;
            if (r0_64 >= bp.rows) break;
            const uint32_t r0 = static_cast<uint32_t>(r0_64);
            const uint32_t m_rem = bp.rows - r0;
            const uint32_t m_tile = (m_rem < kFusedBpTileM) ? m_rem : kFusedBpTileM;

            const uint32_t out_elems = m_tile * k_tile;
            for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
                const uint32_t li = idx / k_tile;
                const uint32_t lk = idx % k_tile;
                const uint32_t i = r0 + li;
                const uint32_t k_col = k0 + lk;
                const size_t y_idx = static_cast<size_t>(i) * k_cols + k_col;

                int64_t acc = (n0 == 0) ? 0 : y_mk[y_idx];

                for (uint32_t s = 0; s < stride; ++s) {
                    const uint8_t codec = bp.plane_codec[s];
                    if (codec == static_cast<uint8_t>(BytePlaneCodec::Constant)) {
                        if (bp.const_val[s] != 0) {
                            acc += col_sum_smem[s][lk];
                        }
                    } else if (codec == static_cast<uint8_t>(BytePlaneCodec::Dense)) {
                        const uint32_t first_ln = (s + stride - (n0 % stride)) % stride;
                        const uint8_t* prow = bp.dense_planes[s] + static_cast<size_t>(i) * pcols;
                        for (uint32_t ln = first_ln; ln < n_tile; ln += stride) {
                            const uint32_t j = (n0 + ln) / stride;
                            const int64_t w = static_cast<int64_t>(signed_byte_i8(prow[j]));
                            acc += w * static_cast<int64_t>(x_smem[ln][lk]);
                        }
                    }
                }
                y_mk[y_idx] = acc;
            }
        }
        __syncthreads();
    }
}


// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H11b 1-Kernel Fused SparseCSR Shared-Memory X-Reuse Persistent-CTA kernel:
//   Grid:  dim3(ceil(k_cols / 64), ceil(ceil(rows / 64) / m_tiles_per_cta), 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  x_smem[64][64] of int8_t = 4,096 bytes per CTA (0 global decompression bytes)
// Streams X in 64-row N-chunks into CTA shared memory and reuses x_smem across
// `m_tiles_per_cta` row tiles while skipping empty CSR rows in O(1).
__global__ void fused_sparse_csr_gemm_kernel(
    SparseCsrDeviceView csr,
    const int8_t* __restrict__ x_nk,
    uint32_t k_cols,
    int64_t* __restrict__ y_mk,
    uint32_t m_tiles_per_cta) {
    __shared__ int8_t x_smem[kFusedCsrTileN][kFusedCsrTileK];

    const uint32_t k0 = blockIdx.x * kFusedCsrTileK;
    const uint64_t r0_first64 =
        static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta * kFusedCsrTileM;
    if (k0 >= k_cols || r0_first64 >= csr.rows) return;

    const uint32_t k_rem = k_cols - k0;
    const uint32_t k_tile = (k_rem < kFusedCsrTileK) ? k_rem : kFusedCsrTileK;
    const uint32_t tid = threadIdx.x;

    // Zero-initialize output tile for all rows owned by this CTA.
    for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
        const uint64_t r0_64 =
            (static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta + mt) * kFusedCsrTileM;
        if (r0_64 >= csr.rows) break;
        const uint32_t r0 = static_cast<uint32_t>(r0_64);
        const uint32_t m_rem = csr.rows - r0;
        const uint32_t m_tile = (m_rem < kFusedCsrTileM) ? m_rem : kFusedCsrTileM;
        const uint32_t out_elems = m_tile * k_tile;
        for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
            const uint32_t li = idx / k_tile;
            const uint32_t lk = idx % k_tile;
            y_mk[static_cast<size_t>(r0 + li) * k_cols + (k0 + lk)] = 0;
        }
    }
    if (csr.nnz == 0) return;

    for (uint32_t n0 = 0; n0 < csr.cols; n0 += kFusedCsrTileN) {
        const uint32_t n_rem = csr.cols - n0;
        const uint32_t n_tile = (n_rem < kFusedCsrTileN) ? n_rem : kFusedCsrTileN;
        const uint32_t n_end = n0 + n_tile;

        // 1) Cooperative load of x_smem[n_tile][k_tile].
        const uint32_t x_elems = n_tile * k_tile;
        for (uint32_t idx = tid; idx < x_elems; idx += blockDim.x) {
            const uint32_t ln = idx / k_tile;
            const uint32_t lk = idx % k_tile;
            x_smem[ln][lk] = x_nk[static_cast<size_t>(n0 + ln) * k_cols + (k0 + lk)];
        }
        __syncthreads();

        // 2) Persistent row-tile loop reusing x_smem across m_tiles_per_cta tiles.
        for (uint32_t mt = 0; mt < m_tiles_per_cta; ++mt) {
            const uint64_t r0_64 =
                (static_cast<uint64_t>(blockIdx.y) * m_tiles_per_cta + mt) * kFusedCsrTileM;
            if (r0_64 >= csr.rows) break;
            const uint32_t r0 = static_cast<uint32_t>(r0_64);
            const uint32_t m_rem = csr.rows - r0;
            const uint32_t m_tile = (m_rem < kFusedCsrTileM) ? m_rem : kFusedCsrTileM;

            const uint32_t out_elems = m_tile * k_tile;
            for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
                const uint32_t li = idx / k_tile;
                const uint32_t lk = idx % k_tile;
                const uint32_t i = r0 + li;
                const uint32_t p_begin = csr.row_ptr[i];
                const uint32_t p_end = csr.row_ptr[static_cast<size_t>(i) + 1];
                if (p_begin == p_end) continue; // O(1) empty-row skip

                // Binary search for first column >= n0 in sorted CSR row.
                uint32_t lo = p_begin;
                uint32_t hi = p_end;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (csr.col_idx[mid] < n0) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }

                int64_t delta = 0;
                for (uint32_t p = lo; p < p_end; ++p) {
                    const uint32_t col = csr.col_idx[p];
                    if (col >= n_end) break;
                    const uint32_t ln = col - n0;
                    delta += static_cast<int64_t>(csr.values[p]) *
                             static_cast<int64_t>(x_smem[ln][lk]);
                }
                if (delta != 0) {
                    y_mk[static_cast<size_t>(i) * k_cols + (k0 + lk)] += delta;
                }
            }
        }
        __syncthreads();
    }
}

__device__ inline int8_t device_epilogue_requant_i8(
    int64_t acc,
    FusedMlpEpilogueConfig ep) {
    if (ep.apply_relu && acc < 0) {
        acc = 0;
    }
    const int64_t shifted = (ep.requant_shift >= 63u)
        ? (acc < 0 ? static_cast<int64_t>(-1) : static_cast<int64_t>(0))
        : (acc >> ep.requant_shift);
    if (shifted > 127) return static_cast<int8_t>(127);
    if (shifted < -128) return static_cast<int8_t>(-128);
    return static_cast<int8_t>(shifted);
}

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
// H12b 1-Kernel Persistent-CTA ExactLowRank GEMM with Register-Fused int8_t Epilogue:
//   Grid:  dim3(ceil(k_cols / 64), ceil(ceil(rows / 64) / m_tiles_per_cta), 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  z_smem[8][64] of int64_t = 4,096 bytes per CTA (0 global Z bytes)
// Applies ReLU + arithmetic right shift + [-128, 127] clamp directly in registers
// at the end of the persistent-CTA loop so no int64_t intermediate buffer is ever
// written to global memory (8.0x global writeback reduction).
__global__ void fused_exact_lowrank_epilogue_i8_kernel(
    ExactLowRankDeviceView v,
    const int8_t* __restrict__ x_nk,
    uint32_t k_cols,
    int8_t* __restrict__ y_mk_i8,
    FusedMlpEpilogueConfig ep,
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
                x_nk[static_cast<size_t>(j) * k_cols + k_col]);
            acc += vjt * xjk;
        }
        z_smem[t][lk] = acc;
    }

    __syncthreads();

    // Stage 2: Persistent row-tile loop reusing read-only z_smem and applying
    // register-fused int8_t epilogue requantization before global writeback.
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
                        x_nk[static_cast<size_t>(col) * k_cols + k_col]);
                    acc += rv * xck;
                }
            }
            y_mk_i8[static_cast<size_t>(i) * k_cols + k_col] =
                device_epilogue_requant_i8(acc, ep);
        }
    }
}

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware;
// gated under NSE_ENABLE_CUDA):
// H13b 1-Kernel Fused Flash-Compressed KV Q*K^T Attention Weights kernel:
//   Grid:  dim3(ceil(cfg.q_tokens / 64), 1, 1)
//   Block: dim3(256, 1, 1)
//   SMEM:  z_smem[16][64] of int64_t = 8,192 bytes per CTA (0 global Z bytes)
// Computes Z_K = V_K^T * Q^T ONCE in SMEM, streams K row tiles (`cfg.kv_tile_s`),
// and writes epilogue-fused int8_t attention weights `p_out_sq_i8` directly from
// registers (0 global int64_t score matrix writeback, 0 global K decompression).
__global__ void fused_compressed_kv_qk_kernel(
    ExactLowRankDeviceView k_lr,
    const int8_t* __restrict__ q_t_dk,
    FusedCompressedKvAttentionConfig cfg,
    int8_t* __restrict__ p_out_sq_i8) {
    __shared__ int64_t z_smem[kFusedKvMaxRank][kFusedKvTileQ];

    const uint32_t q0 = blockIdx.x * kFusedKvTileQ;
    if (q0 >= cfg.q_tokens) return;

    const uint32_t q_rem = cfg.q_tokens - q0;
    const uint32_t q_tile = (q_rem < kFusedKvTileQ) ? q_rem : kFusedKvTileQ;
    const uint32_t tid = threadIdx.x;
    const uint32_t rank = k_lr.rank;

    // Stage 1: Compute Z_K[rank][q_tile] = V_K^T * Q^T ONCE in CTA SMEM.
    const uint32_t z_elems = rank * q_tile;
    for (uint32_t idx = tid; idx < z_elems; idx += blockDim.x) {
        const uint32_t t = idx / q_tile;
        const uint32_t lq = idx % q_tile;
        const uint32_t q_col = q0 + lq;
        int64_t acc = 0;
        for (uint32_t d = 0; d < cfg.d_head; ++d) {
            const int64_t vdt = static_cast<int64_t>(
                k_lr.v[static_cast<size_t>(d) * rank + t]);
            const int64_t qdq = static_cast<int64_t>(
                q_t_dk[static_cast<size_t>(d) * cfg.q_tokens + q_col]);
            acc += vdt * qdq;
        }
        z_smem[t][lq] = acc;
    }

    __syncthreads();

    // Stage 2: Stream K row tiles (`cfg.kv_tile_s`) and write register-fused int8_t P.
    FusedMlpEpilogueConfig ep{};
    ep.requant_shift = cfg.shift_right;
    ep.apply_relu = cfg.apply_relu;

    for (uint32_t s0 = 0; s0 < cfg.seq_len; s0 += cfg.kv_tile_s) {
        const uint32_t s_rem = cfg.seq_len - s0;
        const uint32_t s_tile = (s_rem < cfg.kv_tile_s) ? s_rem : cfg.kv_tile_s;
        const uint32_t out_elems = s_tile * q_tile;

        for (uint32_t idx = tid; idx < out_elems; idx += blockDim.x) {
            const uint32_t ls = idx / q_tile;
            const uint32_t lq = idx % q_tile;
            const uint32_t s = s0 + ls;
            const uint32_t q_col = q0 + lq;

            const int32_t* us = k_lr.u + static_cast<size_t>(s) * rank;
            int64_t acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += static_cast<int64_t>(us[t]) * z_smem[t][lq];
            }
            if (k_lr.denominator != 1) {
                acc /= k_lr.denominator;
            }
            if (k_lr.nnz_res > 0) {
                const uint32_t p_begin = k_lr.res_row_ptr[s];
                const uint32_t p_end = k_lr.res_row_ptr[static_cast<size_t>(s) + 1];
                for (uint32_t p = p_begin; p < p_end; ++p) {
                    const uint32_t col = k_lr.res_col_idx[p];
                    const int64_t rv = static_cast<int64_t>(k_lr.res_values[p]);
                    const int64_t qcq = static_cast<int64_t>(
                        q_t_dk[static_cast<size_t>(col) * cfg.q_tokens + q_col]);
                    acc += rv * qcq;
                }
            }
            p_out_sq_i8[static_cast<size_t>(s) * cfg.q_tokens + q_col] =
                device_epilogue_requant_i8(acc, ep);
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

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
cudaError_t launch_fused_byteplane_gemm_cuda(
    BytePlaneDeviceView bp,
    const int8_t* x_nk,
    uint32_t k_cols,
    int64_t* y_mk,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream) {
    if (m_tiles_per_cta == 0) {
        return cudaErrorInvalidValue;
    }
    if (!bp.rows || !bp.cols || !k_cols || !x_nk || !y_mk) {
        return cudaErrorInvalidValue;
    }
    if ((bp.stride != 2 && bp.stride != 4) || (bp.cols % bp.stride) != 0) {
        return cudaErrorInvalidValue;
    }
    for (uint8_t s = 0; s < bp.stride; ++s) {
        const uint8_t codec = bp.plane_codec[s];
        if (codec == static_cast<uint8_t>(BytePlaneCodec::Constant)) {
            continue;
        }
        if (codec == static_cast<uint8_t>(BytePlaneCodec::Dense)) {
            if (!bp.dense_planes[s]) {
                return cudaErrorInvalidValue;
            }
            continue;
        }
        // Cleanly signal unsupported/fallback for non-flat planes (SparseCSR / ExactLowRank / RLE).
        return cudaErrorNotSupported;
    }

    const uint32_t total_m_tiles = (bp.rows + kFusedBpTileM - 1) / kFusedBpTileM;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const dim3 grid(
        (k_cols + kFusedBpTileK - 1) / kFusedBpTileK,
        grid_y,
        1);
    const dim3 block(kFusedLrBlockThreads, 1, 1);

    fused_byteplane_gemm_kernel<<<grid, block, 0, stream>>>(
        bp, x_nk, k_cols, y_mk, m_tiles_per_cta);
    return cudaGetLastError();
}


// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
cudaError_t launch_fused_sparse_csr_gemm_cuda(
    SparseCsrDeviceView csr,
    const int8_t* x_nk,
    uint32_t k_cols,
    int64_t* y_mk,
    uint32_t m_tiles_per_cta,
    cudaStream_t stream) {
    if (m_tiles_per_cta == 0) {
        return cudaErrorInvalidValue;
    }
    if (!csr.rows || !csr.cols || !k_cols || !x_nk || !y_mk || !csr.row_ptr) {
        return cudaErrorInvalidValue;
    }
    if (csr.nnz > 0 && (!csr.col_idx || !csr.values)) {
        return cudaErrorInvalidValue;
    }

    const uint32_t total_m_tiles = (csr.rows + kFusedCsrTileM - 1) / kFusedCsrTileM;
    const uint32_t grid_y = (total_m_tiles + m_tiles_per_cta - 1) / m_tiles_per_cta;
    const dim3 grid(
        (k_cols + kFusedCsrTileK - 1) / kFusedCsrTileK,
        grid_y,
        1);
    const dim3 block(kFusedLrBlockThreads, 1, 1);

    fused_sparse_csr_gemm_kernel<<<grid, block, 0, stream>>>(
        csr, x_nk, k_cols, y_mk, m_tiles_per_cta);
    return cudaGetLastError();
}

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware):
cudaError_t launch_fused_exact_lowrank_epilogue_i8_cuda(
    ExactLowRankDeviceView v,
    const int8_t* x_nk,
    uint32_t k_cols,
    int8_t* y_mk_i8,
    FusedMlpEpilogueConfig ep,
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
    if (!v.u || !v.v || !x_nk || !y_mk_i8) {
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

    fused_exact_lowrank_epilogue_i8_kernel<<<grid, block, 0, stream>>>(
        v, x_nk, k_cols, y_mk_i8, ep, m_tiles_per_cta);
    return cudaGetLastError();
}

// EXPERIMENTAL PROTOTYPE (Issue #1: not yet compiled or verified on physical GPU hardware;
// gated under NSE_ENABLE_CUDA):
cudaError_t launch_fused_compressed_kv_qk_cuda(
    ExactLowRankDeviceView k_lr,
    const int8_t* q_t_dk,
    FusedCompressedKvAttentionConfig cfg,
    int8_t* p_out_sq_i8,
    cudaStream_t stream) {
    if (!cfg.seq_len || !cfg.d_head || !cfg.q_tokens || !cfg.kv_tile_s) {
        return cudaErrorInvalidValue;
    }
    if (k_lr.rows != cfg.seq_len || k_lr.cols != cfg.d_head) {
        return cudaErrorInvalidValue;
    }
    if (!k_lr.rank || k_lr.rank > kFusedKvMaxRank) {
        return cudaErrorInvalidValue;
    }
    if (k_lr.denominator <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!k_lr.u || !k_lr.v || !q_t_dk || !p_out_sq_i8) {
        return cudaErrorInvalidValue;
    }
    if (k_lr.nnz_res > 0 && (!k_lr.res_row_ptr || !k_lr.res_col_idx || !k_lr.res_values)) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(
        (cfg.q_tokens + kFusedKvTileQ - 1) / kFusedKvTileQ,
        1,
        1);
    const dim3 block(kFusedLrBlockThreads, 1, 1);

    fused_compressed_kv_qk_kernel<<<grid, block, 0, stream>>>(
        k_lr, q_t_dk, cfg, p_out_sq_i8);
    return cudaGetLastError();
}

} // namespace nse
