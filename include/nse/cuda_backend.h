#pragma once
#include "codec.h"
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
}
