#pragma once
#include "fused_structured_cta.h"
#include <cuda_runtime_api.h>

namespace nse {

// EXPERIMENTAL: CUDA compilation and GPU execution of this header/kernel are
// unverified in environments without a CUDA toolkit and physical GPU.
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

} // namespace nse
