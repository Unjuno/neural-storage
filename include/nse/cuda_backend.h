#pragma once
#include "codec.h"
#include "score.h"
#include <cuda_runtime_api.h>
namespace nse {
// All buffers device-resident. Each input/output page occupies a fixed 4096-byte
// slot. lengths[i] must be in [1,4096]; no overlapping buffers. One thread/page.
// The model pointer is device-resident and immutable for the launch.
// Asynchronous: check launch result then completion; status[i] 1=success, 0=failure.
cudaError_t encode_cuda(const Model* model, const uint8_t* input, const uint32_t* lengths,
                        uint8_t* output, PageMeta* meta, uint8_t* status, uint32_t count, cudaStream_t stream);
cudaError_t decode_cuda(const Model* model, const uint8_t* input, const uint32_t* lengths,
                        const PageMeta* meta, uint8_t* output, uint8_t* status, uint32_t count, cudaStream_t stream);
// Exact candidate scores across a batch of pages. All arrays device-resident and disjoint.
// models[model_count], totals[model_count], input[count*4096], lengths[count], invalid[1].
// Overwrites totals and invalid asynchronously. If invalid!=0, discard ALL totals.
// count=0 permits null input/lengths, but models/totals/invalid must still be nonnull.
// Caller synchronizes and checks both CUDA completion and invalid flag.
cudaError_t score_cuda(const Model* models,uint32_t model_count,const uint8_t* input,const uint32_t* lengths,
                       uint32_t count,ScoreTotal* totals,uint32_t* invalid,cudaStream_t stream);
}
