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
}
