#include "nse/compute_cuda.h"
#include <cuda_runtime.h>
namespace nse {
namespace {
constexpr uint32_t Threads=128,GridCap=65535;
// All threads in the block call this function, including those with no work.
// Shared access is validated before use; the only serial codec paths are rANS
// and nonempty coordinate residuals. Raw/weight-only prediction is parallel.
__device__ bool load_tile(PackedView v,uint64_t page,uint8_t* tile,TileAccess& a,int& ok){
    if(threadIdx.x==0)ok=access_tile(v,page,a)?1:0;
    __syncthreads();
    // Capture the descriptor result in every lane before lane zero can
    // overwrite the shared flag with the serial decoder's result.
    const bool accessible=ok!=0;
    __syncthreads();
    if(!accessible)return false;
    if(a.meta.mode==kRaw||(a.type==kCoordinateModel&&!a.meta.size)){
        for(uint32_t i=threadIdx.x;i<a.length;i+=blockDim.x)
            tile[i]=a.meta.mode==kRaw?a.payload[i]:coordinate_predict(*a.model,a.address+i);
        __syncthreads();
        if(threadIdx.x==0)ok=crc32(tile,a.length)==a.meta.crc;
    }else if(threadIdx.x==0)ok=decode_tile(a,tile);
    __syncthreads();
    return ok!=0;
}
__device__ int64_t block_sum(int64_t sum,int64_t* scratch){
    const uint32_t t=threadIdx.x;scratch[t]=sum;__syncthreads();
    for(uint32_t s=Threads/2;s;s>>=1){
        if(t<s)scratch[t]+=scratch[t+s];
        __syncthreads();
    }
    return scratch[0];
}
__global__ void fused_kernel(PackedView v,const uint8_t* x,uint32_t rows,uint32_t cols,int64_t* y,uint8_t* status){
    __shared__ uint8_t tile[kPageSize];
    __shared__ TileAccess access;
    __shared__ int ok;
    __shared__ int64_t scratch[Threads];
    for(uint64_t row=blockIdx.x;row<rows;row+=gridDim.x){
        const uint64_t start=row*cols,end=start+cols;
        uint64_t pos=start;int64_t sum=0;bool valid=true;
        while(pos<end){
            if(!load_tile(v,pos/kPageSize,tile,access,ok)){valid=false;break;}
            const uint64_t stop=(access.address+access.length)<end?(access.address+access.length):end;
            for(uint64_t i=pos+threadIdx.x;i<stop;i+=Threads)
                sum+=int64_t(signed_byte(tile[i-access.address]))*signed_byte(x[i-start]);
            __syncthreads(); // no tile overwrite before all consumers finish
            pos=stop;
        }
        const int64_t result=block_sum(valid?sum:0,scratch);
        if(threadIdx.x==0){y[row]=result;status[row]=valid?1:0;}
        __syncthreads();
    }
}
__global__ void unpack_kernel(PackedView v,uint8_t* dense,uint8_t* status){
    __shared__ uint8_t tile[kPageSize];
    __shared__ TileAccess access;
    __shared__ int ok;
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok);
        if(valid)for(uint32_t i=threadIdx.x;i<access.length;i+=Threads)dense[access.address+i]=tile[i];
        if(threadIdx.x==0)status[p]=valid?1:0;
        __syncthreads();
    }
}
__global__ void dense_kernel(const uint8_t* dense,const uint8_t* x,uint32_t rows,uint32_t cols,int64_t* y){
    __shared__ int64_t scratch[Threads];
    for(uint64_t row=blockIdx.x;row<rows;row+=gridDim.x){
        int64_t sum=0;
        for(uint64_t i=threadIdx.x;i<cols;i+=Threads)
            sum+=int64_t(signed_byte(dense[row*cols+i]))*signed_byte(x[i]);
        const int64_t result=block_sum(sum,scratch);
        if(threadIdx.x==0)y[row]=result;
        __syncthreads();
    }
}
uint32_t grid(uint64_t n){return uint32_t(n<GridCap?n:GridCap);}
}
cudaError_t matvec_packed_cuda(PackedView v,const uint8_t* x,uint32_t rows,uint32_t cols,
                               int64_t* y,uint8_t* status,cudaStream_t stream){
    if(!valid_packed_view(v,rows,cols)||!x||!y||!status)return cudaErrorInvalidValue;
    fused_kernel<<<grid(rows),Threads,0,stream>>>(v,x,rows,cols,y,status);
    return cudaGetLastError();
}
cudaError_t unpack_packed_cuda(PackedView v,uint32_t rows,uint32_t cols,uint8_t* dense,
                               uint8_t* status,cudaStream_t stream){
    if(!valid_packed_view(v,rows,cols)||!dense||!status)return cudaErrorInvalidValue;
    unpack_kernel<<<grid(v.page_count),Threads,0,stream>>>(v,dense,status);
    return cudaGetLastError();
}
cudaError_t matvec_dense_cuda(const uint8_t* dense,const uint8_t* x,uint32_t rows,uint32_t cols,
                              int64_t* y,cudaStream_t stream){
    if(!rows||!cols||!dense||!x||!y||uint64_t(rows)*cols>SIZE_MAX)return cudaErrorInvalidValue;
    dense_kernel<<<grid(rows),Threads,0,stream>>>(dense,x,rows,cols,y);
    return cudaGetLastError();
}
}
