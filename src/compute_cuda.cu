#include "nse/compute_cuda.h"
#include "nse/tile_fast.h"
#include <cuda_runtime.h>
namespace nse {
namespace {
constexpr uint32_t Threads=128,GridCap=65535;
// Disjoint-lifetime decode scratch union: heads/blz_scratch are only live
// before the post-decode __syncthreads(), and crc_parts only after it.
// Shrinks static CTA SMEM from 17,300 B to 16,436 B (+1 CTA/SM on SM 8.x/9.0).
union DecodeScratchUnion {
    PageHead heads[kBits];
    uint32_t crc_parts[kCrcLanes];
    BlockLzDecodeScratch blz_scratch;
};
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
// Phase C.7: Zero-extra-SMEM 128-thread cooperative canonical Huffman LUT builder.
// Places 316 B HuffCanonMeta transiently inside dead tile[0..319] before tile output.
struct HuffCanonMeta {
    uint16_t first_code_11[block_lz_detail::kHuffMaxBits + 1u];
    uint16_t limit_11[block_lz_detail::kHuffMaxBits + 1u];
    uint8_t first_rank[block_lz_detail::kHuffMaxBits + 1u];
    uint8_t sym_by_rank[256];
};
static_assert(sizeof(HuffCanonMeta) <= kPageSize, "HuffCanonMeta fits in dead tile buffer");

__device__ bool huff_build_lut_coop(const uint8_t len[256], uint16_t* lut, uint8_t* dead_tile, int& ok) {
    HuffCanonMeta* meta = reinterpret_cast<HuffCanonMeta*>(dead_tile);
    if (threadIdx.x == 0) {
        uint32_t bl_count[block_lz_detail::kHuffMaxBits + 1u];
        for (uint32_t b = 0; b <= block_lz_detail::kHuffMaxBits; ++b) bl_count[b] = 0;
        uint32_t kraft = 0, used = 0;
        bool valid = true;
        for (uint32_t s = 0; s < 256u; ++s) {
            if (!len[s]) continue;
            if (len[s] > block_lz_detail::kHuffMaxBits) { valid = false; break; }
            ++bl_count[len[s]];
            kraft += (1u << (block_lz_detail::kHuffMaxBits - len[s]));
            ++used;
        }
        if (!valid || used < 2u || kraft != block_lz_detail::kHuffLutSize) {
            ok = 0;
        } else {
            uint32_t code_val = 0, rank = 0;
            uint8_t write_rank[block_lz_detail::kHuffMaxBits + 1u];
            meta->first_code_11[0] = 0;
            meta->limit_11[0] = 0;
            meta->first_rank[0] = 0;
            write_rank[0] = 0;
            for (uint32_t b = 1u; b <= block_lz_detail::kHuffMaxBits; ++b) {
                code_val = (code_val + bl_count[b - 1u]) << 1;
                const uint32_t shift = block_lz_detail::kHuffMaxBits - b;
                meta->first_code_11[b] = uint16_t(code_val << shift);
                meta->limit_11[b] = uint16_t((code_val + bl_count[b]) << shift);
                meta->first_rank[b] = uint8_t(rank);
                write_rank[b] = uint8_t(rank);
                rank += bl_count[b];
            }
            for (uint32_t s = 0; s < 256u; ++s) {
                const uint32_t l = len[s];
                if (l) meta->sym_by_rank[write_rank[l]++] = uint8_t(s);
            }
            ok = 1;
        }
    }
    __syncthreads();
    if (!ok) return false;
    for (uint32_t idx = threadIdx.x; idx < block_lz_detail::kHuffLutSize; idx += Threads) {
        const uint32_t code11 = __brev(idx) >> (32u - block_lz_detail::kHuffMaxBits);
        uint32_t b = 1u;
        while (b < block_lz_detail::kHuffMaxBits && code11 >= meta->limit_11[b]) ++b;
        const uint32_t offset = (code11 - meta->first_code_11[b]) >> (block_lz_detail::kHuffMaxBits - b);
        const uint8_t sym = meta->sym_by_rank[meta->first_rank[b] + offset];
        lut[idx] = uint16_t((uint32_t(sym) << 4) | b);
    }
    __syncthreads();
    return true;
}

// Phase C.7: 128-thread cooperative inverse byte transform (all 8 non-identity transforms).
// Uses stage_8k[kPageSize .. kPageSize + Threads - 1] transiently for chunk prefix sums (0 extra SMEM).
__device__ void invert_transform_coop(uint8_t tid, const uint8_t* src, uint8_t* dst, uint32_t n, uint8_t* chunk_sums) {
    if (tid == kBlockTransformIdentity) {
        for (uint32_t i = threadIdx.x; i < n; i += Threads) dst[i] = src[i];
        __syncthreads();
        return;
    }
    if (tid == kBlockTransformShuffle2 || tid == kBlockTransformShuffle4 || tid == kBlockTransformShuffle8) {
        const uint32_t s = tid == kBlockTransformShuffle2 ? 2u : (tid == kBlockTransformShuffle4 ? 4u : 8u);
        const uint32_t m = n / s;
        const uint32_t ms = m * s;
        for (uint32_t idx = threadIdx.x; idx < n; idx += Threads) {
            if (idx < ms) {
                const uint32_t r = idx / m;
                const uint32_t k = idx - r * m;
                dst[k * s + r] = src[idx];
            } else {
                dst[idx] = src[idx];
            }
        }
        __syncthreads();
        return;
    }
    if (tid == kBlockTransformZigZagBitplane8) {
        const uint32_t m = n / 8u;
        const uint32_t ms = m * 8u;
        for (uint32_t idx = threadIdx.x; idx < n; idx += Threads) {
            if (idx < ms) {
                const uint32_t k = idx >> 3;
                const uint32_t j = idx & 7u;
                uint8_t z = 0;
                for (uint32_t bp = 0; bp < 8u; ++bp)
                    z |= uint8_t(((src[bp * m + k] >> j) & 1u) << (7u - bp));
                dst[idx] = block_lz_detail::zigzag_decode_u8(z);
            } else {
                dst[idx] = block_lz_detail::zigzag_decode_u8(src[idx]);
            }
        }
        __syncthreads();
        return;
    }
    // Delta1 and Shuffle{2,4,8}Delta: 3-phase 128-thread parallel prefix sum + optional scatter.
    const uint32_t chunk = (n + Threads - 1u) / Threads;
    const uint32_t start = threadIdx.x * chunk;
    const uint32_t end = (start + chunk) < n ? (start + chunk) : n;
    uint8_t local_sum = 0;
    for (uint32_t i = start; i < end; ++i) local_sum = uint8_t(local_sum + src[i]);
    chunk_sums[threadIdx.x] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint8_t running = 0;
        for (uint32_t t = 0; t < Threads; ++t) {
            const uint8_t v = chunk_sums[t];
            chunk_sums[t] = running;
            running = uint8_t(running + v);
        }
    }
    __syncthreads();
    uint8_t acc = chunk_sums[threadIdx.x];
    if (tid == kBlockTransformDelta1) {
        for (uint32_t i = start; i < end; ++i) {
            acc = uint8_t(acc + src[i]);
            dst[i] = acc;
        }
    } else {
        const uint32_t s = tid == kBlockTransformShuffle2Delta ? 2u : (tid == kBlockTransformShuffle4Delta ? 4u : 8u);
        const uint32_t m = n / s;
        const uint32_t ms = m * s;
        for (uint32_t i = start; i < end; ++i) {
            acc = uint8_t(acc + src[i]);
            if (i < ms) {
                const uint32_t r = i / m;
                const uint32_t k = i - r * m;
                dst[k * s + r] = acc;
            } else {
                dst[i] = acc;
            }
        }
    }
    __syncthreads();
}

// Phase C.7: 128-thread cooperative BlockLZ page decoder (0 extra SMEM).
// Parallelizes canonical Huffman LUT construction and inverse byte transforms
// across all 128 CTA threads while keeping bitstream/LZ77 sequential in thread 0.
__device__ bool load_tile_block_lz_coop(const TileAccess& a, uint8_t* tile, BlockLzDecodeScratch* scratch, int& ok) {
    const uint8_t* in = a.payload;
    const PageMeta meta = a.meta;
    const uint32_t n = a.length;
    uint16_t* lut = scratch->huff_lut;
    uint8_t* stage_8k = scratch->stage;
    if (!n || n > kPageSize || meta.size < 2u || meta.size >= n || !in) return false;
    const uint8_t hdr = in[0];
    const bool use_huff = (hdr & kBlockFlagHuffman) != 0u;
    const bool no_lz = (hdr & kBlockFlagNoLz) != 0u;
    const bool split_lz = (hdr & kBlockFlagSplitLz) != 0u;
    const uint8_t tid = uint8_t(hdr & kBlockTransformMask);
    if (tid >= kBlockTransformCount || (!use_huff && (no_lz || split_lz))) return false;

    if (!use_huff) {
        if (threadIdx.x == 0) {
            ok = block_lz_detail::lz_decompress_stream(
                     in + 1, meta.size - 1u, tid == kBlockTransformIdentity ? tile : stage_8k, n) ? 1 : 0;
        }
        __syncthreads();
        if (!ok) return false;
        if (tid != kBlockTransformIdentity) invert_transform_coop(tid, stage_8k, tile, n, stage_8k + kPageSize);
        return true;
    }

    if (no_lz) {
        uint8_t* len_buf = stage_8k + kPageSize;
        uint32_t hdr_bytes = 0;
        if (threadIdx.x == 0) {
            if (split_lz) {
                ok = block_lz_detail::unpack_shared_huff_table(a.model, 0u, len_buf) ? 1 : 0;
            } else {
                ok = block_lz_detail::huff_parse_local_lengths(in + 1, meta.size - 1u, len_buf, hdr_bytes) ? 1 : 0;
                len_buf[256] = uint8_t(hdr_bytes & 0xFFu);
                len_buf[257] = uint8_t((hdr_bytes >> 8) & 0xFFu);
            }
        }
        __syncthreads();
        if (!ok) return false;
        if (!huff_build_lut_coop(len_buf, lut, tile, ok)) return false;
        if (threadIdx.x == 0) {
            const uint32_t off = split_lz ? 1u : (1u + (uint32_t(len_buf[256]) | (uint32_t(len_buf[257]) << 8)));
            ok = block_lz_detail::huff_decompress_with_lut(
                     in + off, meta.size - off, tid == kBlockTransformIdentity ? tile : stage_8k, n, lut) ? 1 : 0;
        }
        __syncthreads();
        if (!ok) return false;
        if (tid != kBlockTransformIdentity) invert_transform_coop(tid, stage_8k, tile, n, stage_8k + kPageSize);
        return true;
    }

    // For 3-stream split-LZ, 2-stream split-LZ, and unified LZ+Huff, thread 0 decodes
    // into stage_8k/tile and all 128 threads cooperatively run invert_transform_coop.
    if (threadIdx.x == 0) {
        if (tid == kBlockTransformIdentity) {
            ok = decode_block_lz_body_scratch(in, meta, tile, n, lut, stage_8k, a.model) ? 1 : 0;
        } else {
            // Decode with identity header override would mutate const in, so decode into tile
            // when identity, or decode full body via thread 0 and parallelize transform when
            // split3/legacy/unified paths are active.
            PageMeta id_meta = meta;
            if (!split_lz) {
                if (meta.size < 4u) { ok = 0; }
                else {
                    const uint32_t lz_len = uint32_t(in[1]) | (uint32_t(in[2]) << 8);
                    ok = (lz_len && lz_len < n &&
                          block_lz_detail::huff_decompress_stream_lut(in + 3, meta.size - 3u, stage_8k + kPageSize, lz_len, lut) &&
                          block_lz_detail::lz_decompress_stream(stage_8k + kPageSize, lz_len, stage_8k, n)) ? 1 : 0;
                }
            } else {
                ok = decode_block_lz_body_scratch(in, id_meta, tile, n, lut, stage_8k, a.model) ? 1 : 0;
            }
        }
    }
    __syncthreads();
    if (!ok) return false;
    if (tid != kBlockTransformIdentity && !split_lz) {
        invert_transform_coop(tid, stage_8k, tile, n, stage_8k + kPageSize);
    }
    return true;
}

// All lanes enter and leave together. Structural decoding and CRC checking
// are separated, but no consumer sees the tile until both have passed.
__device__ bool load_tile(PackedView v,uint64_t page,uint8_t* tile,TileAccess& a,int& ok,
                          PageHead* heads,uint32_t* crc_parts,BlockLzDecodeScratch* blz_scratch){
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
        const bool blz_ok=load_tile_block_lz_coop(a,tile,blz_scratch,ok);
        if(threadIdx.x==0)ok=blz_ok?1:0;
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
    __shared__ BlockLzDecodeScratch blz_scratch;
    __shared__ int64_t scratch[Threads];
    for(uint64_t row=blockIdx.x;row<rows;row+=gridDim.x){
        const uint64_t start=row*cols,end=start+cols;
        uint64_t pos=start;int64_t sum=0;bool valid=true;
        while(pos<end){
            if(!load_tile(v,pos/kPageSize,tile,access,ok,heads,crc_parts,&blz_scratch)){valid=false;break;}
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
    __shared__ DecodeScratchUnion scratch;
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok,scratch.heads,scratch.crc_parts,&scratch.blz_scratch);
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
    __shared__ DecodeScratchUnion scratch;
    const uint32_t lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok,scratch.heads,scratch.crc_parts,&scratch.blz_scratch);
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
// Phase C.6: single-pass batched-K GEMM for page-contained rows.
// Decodes each 4 KiB page once into __shared__ and accumulates all batch_cols
// directly into global out[row * batch_cols + k] with 0 B partials HBM traffic.
__global__ void page_shared_batched_single_pass_kernel(
    PackedView v,const uint8_t* __restrict__ X,uint32_t cols,uint32_t batch_cols,
    int64_t* __restrict__ out,uint8_t* __restrict__ row_status){
    __shared__ uint8_t tile[kPageSize];
    __shared__ TileAccess access;
    __shared__ int ok;
    __shared__ DecodeScratchUnion scratch;
    const uint32_t lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(uint64_t p=blockIdx.x;p<v.page_count;p+=gridDim.x){
        const bool valid=load_tile(v,p,tile,access,ok,scratch.heads,scratch.crc_parts,&scratch.blz_scratch);
        const uint64_t page_addr=p*kPageSize;
        const uint64_t page_len=(v.logical_bytes-page_addr)<kPageSize?(v.logical_bytes-page_addr):kPageSize;
        const uint64_t first_row=page_addr/cols;
        const uint64_t last_row=(page_addr+page_len-1)/cols;
        if(valid){
            for(uint64_t row=first_row+warp;row<=last_row;row+=kPageComputeWarps){
                const uint32_t row_off=uint32_t(row*cols-page_addr);
                uint32_t k0=0;
                for(;k0+4<=batch_cols;k0+=4){
                    long long a0=0,a1=0,a2=0,a3=0;
                    for(uint32_t c=lane;c<cols;c+=32){
                        const long long av=static_cast<long long>(signed_byte(tile[row_off+c]));
                        const uint8_t* xr=X+uint64_t(c)*batch_cols+k0;
                        a0+=av*signed_byte(xr[0]);
                        a1+=av*signed_byte(xr[1]);
                        a2+=av*signed_byte(xr[2]);
                        a3+=av*signed_byte(xr[3]);
                    }
                    for(int delta=16;delta;delta>>=1){
                        a0+=__shfl_down_sync(0xffffffffu,a0,delta);
                        a1+=__shfl_down_sync(0xffffffffu,a1,delta);
                        a2+=__shfl_down_sync(0xffffffffu,a2,delta);
                        a3+=__shfl_down_sync(0xffffffffu,a3,delta);
                    }
                    if(!lane){
                        int64_t* yrow=out+row*batch_cols+k0;
                        yrow[0]=int64_t(a0);yrow[1]=int64_t(a1);
                        yrow[2]=int64_t(a2);yrow[3]=int64_t(a3);
                    }
                }
                for(;k0<batch_cols;++k0){
                    long long a0=0;
                    for(uint32_t c=lane;c<cols;c+=32){
                        const long long av=static_cast<long long>(signed_byte(tile[row_off+c]));
                        a0+=av*signed_byte(X[uint64_t(c)*batch_cols+k0]);
                    }
                    for(int delta=16;delta;delta>>=1)a0+=__shfl_down_sync(0xffffffffu,a0,delta);
                    if(!lane)out[row*batch_cols+k0]=int64_t(a0);
                }
                if(!lane)row_status[row]=1;
            }
        }else{
            for(uint64_t row=first_row+warp;row<=last_row;row+=kPageComputeWarps){
                for(uint32_t k=lane;k<batch_cols;k+=32)out[row*batch_cols+k]=0;
                if(!lane)row_status[row]=0;
            }
        }
        __syncthreads();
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
cudaError_t gemm_page_shared_single_pass_cuda(PackedView v,const uint8_t* X,uint32_t rows,
                                              uint32_t cols,uint32_t batch_cols,
                                              int64_t* out,uint8_t* row_status,
                                              cudaStream_t stream){
    if(!valid_packed_view(v,rows,cols)||!is_single_pass_page_contained(rows,cols)||
       !batch_cols||!X||!out||!row_status||
       uint64_t(cols)*batch_cols>SIZE_MAX||
       uint64_t(rows)*batch_cols>SIZE_MAX/sizeof(int64_t))
        return cudaErrorInvalidValue;
    static_assert(Threads==kPageComputeThreads&&Threads==32*kPageComputeWarps,"page CTA geometry");
    page_shared_batched_single_pass_kernel<<<grid(v.page_count),Threads,0,stream>>>
        (v,X,cols,batch_cols,out,row_status);
    return cudaGetLastError();
}
bool gemm_page_shared_single_pass_device(PackedView v,const uint8_t* X,uint32_t rows,
                                         uint32_t cols,uint32_t batch_cols,int64_t* out,
                                         uint8_t* row_status,void* cuda_stream){
    return gemm_page_shared_single_pass_cuda(v,X,rows,cols,batch_cols,out,row_status,
                                             static_cast<cudaStream_t>(cuda_stream))==cudaSuccess;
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
