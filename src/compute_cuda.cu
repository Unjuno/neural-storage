#include "nse/compute_cuda.h"
#include "nse/tile_fast.h"
#include <cuda_runtime.h>
namespace nse {
namespace {
constexpr uint32_t Threads=128,GridCap=65535;
// Same seven-stage reduction as crc_tree_page, with a barrier after each stage.
__device__ uint32_t block_crc(const uint8_t* tile,uint32_t n,uint32_t* parts){
    const uint32_t t=threadIdx.x,off=t*kCrcChunk,len=crc_chunk_length(n,off,kCrcChunk);
    parts[t]=len?crc32(tile+off,len):0;
    __syncthreads();
    for(uint32_t s=1;s<kCrcLanes;s*=2){
        if(t%(2*s)==0){
            const uint32_t right=crc_chunk_length(n,(t+s)*kCrcChunk,s*kCrcChunk);
            parts[t]=crc_concat_page(parts[t],parts[t+s],right);
        }
        __syncthreads();
    }
    return parts[0];
}
// All lanes enter and leave together. Structural decoding and CRC checking
// are separated, but no consumer sees the tile until both have passed.
__device__ bool load_tile(PackedView v,uint64_t page,uint8_t* tile,TileAccess& a,int& ok,
                          PageHead* heads,uint32_t* crc_parts,uint16_t* huff_lut){
    static_assert(Threads==kCrcLanes,"CRC CTA geometry");
    if(threadIdx.x==0)ok=access_tile(v,page,a)?1:0;
    __syncthreads();
    const bool accessible=ok!=0;
    __syncthreads();
    if(!accessible)return false;
    if(a.meta.mode==kRaw){
        for(uint32_t i=threadIdx.x;i<a.length;i+=blockDim.x)tile[i]=a.payload[i];
    }else if(a.type==kCoordinateModel){
        if(threadIdx.x<kBits)heads[threadIdx.x]=make_page_head(*a.model,threadIdx.x,a.address);
        __syncthreads();
        for(uint32_t i=threadIdx.x;i<a.length;i+=blockDim.x)tile[i]=predict_page(heads,i);
        __syncthreads();
        if(threadIdx.x==0)ok=apply_coordinate_residual(a.payload,a.meta,tile,a.length)?1:0;
    }else if(a.type==kBlockLzModel){
        if(threadIdx.x==0)ok=decode_block_lz_body(a.payload,a.meta,tile,a.length,huff_lut)?1:0;
    }else if(threadIdx.x==0)ok=decode_page_body(*a.model,a.payload,a.meta,tile,a.length)?1:0;
    __syncthreads();
    const bool decoded=ok!=0;
    if(!decoded)return false; // flag is not modified again before caller barrier
    return block_crc(tile,a.length,crc_parts)==a.meta.crc;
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
    __shared__ PageHead heads[kBits];
    __shared__ uint32_t crc_parts[kCrcLanes];
    __shared__ uint16_t huff_lut[block_lz_detail::kHuffLutSize];
    __shared__ int64_t scratch[Threads];
    for(uint64_t row=blockIdx.x;row<rows;row+=gridDim.x){
        const uint64_t start=row*cols,end=start+cols;
        uint64_t pos=start;int64_t sum=0;bool valid=true;
        while(pos<end){
            if(!load_tile(v,pos/kPageSize,tile,access,ok,heads,crc_parts,huff_lut)){valid=false;break;}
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
    __shared__ PageHead heads[kBits];
    __shared__ uint32_t crc_parts[kCrcLanes];
    __shared__ uint16_t huff_lut[block_lz_detail::kHuffLutSize];
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok,heads,crc_parts,huff_lut);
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
// One page decode per logical page; four warps consume independent row segments.
// Partial slot row+page is injective for nonempty intersections. No atomics.
__global__ void page_shared_kernel(PackedView v,const uint8_t* x,uint32_t cols,
                                   int64_t* partials,uint8_t* status){
    __shared__ uint8_t tile[kPageSize];
    __shared__ TileAccess access;
    __shared__ int ok;
    __shared__ PageHead heads[kBits];
    __shared__ uint32_t crc_parts[kCrcLanes];
    __shared__ uint16_t huff_lut[block_lz_detail::kHuffLutSize];
    const uint32_t lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok,heads,crc_parts,huff_lut);
        if(valid){
            const uint64_t end=access.address+access.length,last=(end-1)/cols;
            for(uint64_t row=access.address/cols+warp;row<=last;row+=kPageComputeWarps){
                const uint64_t start=row*cols,lo=start>access.address?start:access.address,
                               hi=start+cols<end?start+cols:end;
                long long sum=0;
                for(uint64_t i=lo+lane;i<hi;i+=32)
                    sum+=static_cast<long long>(signed_byte(tile[i-access.address]))*signed_byte(x[i-start]);
                // The entire warp participates, even lanes with zero elements.
                for(int delta=16;delta;delta>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
                if(!lane)partials[partial_index(row,p)]=int64_t(sum);
            }
        }
        if(threadIdx.x==0)status[p]=valid?1:0;
        __syncthreads(); // keep tile and shared descriptor alive for every warp
    }
}
__global__ void collect_rows_kernel(const int64_t* partials,const uint8_t* page_status,
                                   uint32_t rows,uint32_t cols,int64_t* y,uint8_t* row_status){
    for(uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<rows;row+=uint64_t(gridDim.x)*blockDim.x){
        const uint64_t start=row*cols,end=start+cols;
        int64_t sum=0;bool valid=true;
        for(uint64_t p=start/kPageSize;p<=(end-1)/kPageSize;++p){
            if(page_status[p]!=1){valid=false;break;}
            sum+=partials[partial_index(row,p)];
        }
        y[row]=valid?sum:0;row_status[row]=valid?1:0;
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
cudaError_t matvec_page_shared_cuda(PackedView v,const uint8_t* x,uint32_t rows,uint32_t cols,
                                   int64_t* y,uint8_t* row_status,int64_t* partials,
                                   uint64_t partial_capacity,uint8_t* page_status,
                                   uint64_t page_status_capacity,cudaStream_t stream){
    if(!valid_packed_view(v,rows,cols)||!x||!y||!row_status||!partials||!page_status||
       v.page_count>UINT64_MAX-rows||uint64_t(rows)>SIZE_MAX/sizeof(int64_t)||
       partial_slots(rows,v.page_count)>SIZE_MAX/sizeof(int64_t)||
       partial_capacity<partial_slots(rows,v.page_count)||page_status_capacity<v.page_count)
        return cudaErrorInvalidValue;
    static_assert(Threads==kPageComputeThreads&&Threads==32*kPageComputeWarps,"page CTA geometry");
    page_shared_kernel<<<grid(v.page_count),Threads,0,stream>>>(v,x,cols,partials,page_status);
    const auto err=cudaGetLastError();if(err!=cudaSuccess)return err;
    collect_rows_kernel<<<grid((uint64_t(rows)+Threads-1)/Threads),Threads,0,stream>>>
        (partials,page_status,rows,cols,y,row_status);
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
