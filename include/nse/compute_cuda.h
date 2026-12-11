#pragma once
#include "compute.h"
#include "page_compute.h"
#include <cuda_runtime_api.h>
namespace nse {
// Asynchronous device-resident APIs. The host value v contains device pointers.
// Caller owns all buffers, lengths and lifetimes; input/output/status are disjoint.
// All addresses must remain stable until the stream completes. Check CUDA completion
// AND every status byte before consuming outputs. No implicit fallback to CPU.
// x has cols signed byte representations; y has rows signed int64 results.
// Packed fusion has one 4096-byte shared tile per active block, no dense matrix buffer.
// Invalid pages set each affected row status to zero and y to zero.
cudaError_t matvec_packed_cuda(PackedView v,const uint8_t* x,uint32_t rows,uint32_t cols,
                               int64_t* y,uint8_t* row_status,cudaStream_t stream);
// Page-centric fusion: 128 threads / 4 warps per page CTA, followed by
// a row-collection kernel on the same stream. Caller-owned disjoint scratch:
// at least partial_slots(rows,v.page_count) int64 values and v.page_count bytes.
// No initialization required; only valid written partials are ever read.
// Capacity arguments count elements, not bytes. All row_status must be checked.
cudaError_t matvec_page_shared_cuda(PackedView v,const uint8_t* x,uint32_t rows,uint32_t cols,
                                   int64_t* y,uint8_t* row_status,int64_t* partials,
                                   uint64_t partial_capacity,uint8_t* page_status,
                                   uint64_t page_status_capacity,cudaStream_t stream);
// Phase C.6 single-pass batched-K page-shared GEMM for page-contained rows:
// requires is_single_pass_page_contained(rows, cols). Zero partials HBM scratch,
// zero second pass, exact INT64 output (rows x batch_cols row-major).
cudaError_t gemm_page_shared_single_pass_cuda(PackedView v,const uint8_t* X,uint32_t rows,
                                              uint32_t cols,uint32_t batch_cols,
                                              int64_t* out,uint8_t* row_status,
                                              cudaStream_t stream);
// Baseline: expand the full matrix to device global memory (logical_bytes bytes).
// page_status has page_count bytes. Do not use the dense output until all pass.
cudaError_t unpack_packed_cuda(PackedView v,uint32_t rows,uint32_t cols,uint8_t* dense,
                               uint8_t* page_status,cudaStream_t stream);
// Baseline dense signed-int8 times signed-int8, exact int64 output.
cudaError_t matvec_dense_cuda(const uint8_t* dense,const uint8_t* x,uint32_t rows,uint32_t cols,
                              int64_t* y,cudaStream_t stream);
}
