#include "nse/cuda_backend.h"
#include <cuda_runtime.h>
namespace nse {
__global__ void encode_kernel(const Model* m,const uint8_t* in,const uint32_t* lengths,uint8_t* out,PageMeta* meta,uint8_t* status,uint32_t count) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const uint32_t n=lengths[i];
    if(!n || n>kPageSize) { meta[i]={0,0,0}; status[i]=0; return; }
    meta[i]=encode_page(*m,in+i*kPageSize,n,out+i*kPageSize); status[i]=1;
}
__global__ void decode_kernel(const Model* m,const uint8_t* in,const uint32_t* lengths,const PageMeta* meta,uint8_t* out,uint8_t* status,uint32_t count) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count) return;
    status[i]=decode_page(*m,in+i*kPageSize,meta[i],out+i*kPageSize,lengths[i])?1:0;
}
cudaError_t encode_cuda(const Model* m,const uint8_t* in,const uint32_t* lengths,uint8_t* out,PageMeta* meta,uint8_t* status,uint32_t count,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(!m||!in||!lengths||!out||!meta||!status) return cudaErrorInvalidValue;
    encode_kernel<<<uint32_t((uint64_t(count)+127)/128),128,0,stream>>>(m,in,lengths,out,meta,status,count);
    return cudaGetLastError();
}
cudaError_t decode_cuda(const Model* m,const uint8_t* in,const uint32_t* lengths,const PageMeta* meta,uint8_t* out,uint8_t* status,uint32_t count,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(!m||!in||!lengths||!out||!meta||!status) return cudaErrorInvalidValue;
    decode_kernel<<<uint32_t((uint64_t(count)+127)/128),128,0,stream>>>(m,in,lengths,meta,out,status,count);
    return cudaGetLastError();
}
// Each block scores a model against 128 pages; one global sum update per block.
// The maximum block sum is 128*4096, so uint32_t is sufficient for shared reduction.
__global__ void score_kernel(const Model* models,const uint8_t* in,const uint32_t* lengths,
                             uint32_t count,ScoreTotal* totals,uint32_t* invalid) {
    __shared__ uint32_t sums[128];
    const uint32_t t=threadIdx.x;
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+t;
    uint32_t score=0;
    if(i<count) {
        const uint32_t n=lengths[i];
        if(!n || n>kPageSize) atomicOr(invalid,1u);
        else score=score_page(models[blockIdx.y],in+i*kPageSize,n);
    }
    sums[t]=score;
    __syncthreads();
    for(uint32_t stride=64;stride;stride>>=1) {
        if(t<stride) sums[t]+=sums[t+stride];
        __syncthreads();
    }
    if(t==0) atomicAdd(totals+blockIdx.y,static_cast<ScoreTotal>(sums[0]));
}
cudaError_t score_cuda(const Model* models,uint32_t model_count,const uint8_t* in,const uint32_t* lengths,
                       uint32_t count,ScoreTotal* totals,uint32_t* invalid,cudaStream_t stream) {
    if(!models || !model_count || model_count>kMaxScoreModels || !totals || !invalid || (count&&(!in||!lengths)))
        return cudaErrorInvalidValue;
    auto err=cudaMemsetAsync(totals,0,size_t(model_count)*sizeof(ScoreTotal),stream);
    if(err!=cudaSuccess) return err;
    err=cudaMemsetAsync(invalid,0,sizeof(uint32_t),stream);
    if(err!=cudaSuccess || !count) return err;
    score_kernel<<<dim3(uint32_t((uint64_t(count)+127)/128),model_count),128,0,stream>>>(models,in,lengths,count,totals,invalid);
    return cudaGetLastError();
}
}
