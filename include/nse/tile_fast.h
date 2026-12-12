#pragma once
#include "compute.h"
#ifdef __CUDACC__
#define NSE_TILE_HD __host__ __device__
#else
#define NSE_TILE_HD
#endif
namespace nse {
constexpr uint32_t kCrcLanes=128,kCrcChunk=32,kPageBits=12;
static_assert(kCrcLanes*kCrcChunk==kPageSize&&(1u<<kPageBits)==kPageSize,"fixed page geometry");
// Reflected GF(2) polynomial product modulo CRC-32/ISO-HDLC polynomial.
// In this representation the multiplicative identity is 0x80000000.
NSE_TILE_HD inline uint32_t crc_poly_product(uint32_t a,uint32_t b){
    uint32_t p=0;
    for(uint32_t i=0;i<32;++i){
        if(a&0x80000000u)p^=b;
        a<<=1;b=(b>>1)^(0xedb88320u&(0u-(b&1u)));
    }
    return p;
}
// x^(8*2^k) in reflected representation, derived by successive squaring
// starting at x^8=0x00800000. Switch avoids device access to a host table.
NSE_TILE_HD inline uint32_t crc_byte_power(uint32_t k){
    switch(k){
        case 0:return 0x00800000u;case 1:return 0x00008000u;
        case 2:return 0xedb88320u;case 3:return 0xb1e6b092u;
        case 4:return 0xa06a2517u;case 5:return 0xed627daeu;
        case 6:return 0x88d14467u;case 7:return 0xd7bbfe6au;
        case 8:return 0xec447f11u;case 9:return 0x8e7ea170u;
        case 10:return 0x6427800eu;case 11:return 0x4d47bae0u;
        case 12:return 0x09fe548fu;
        default:return 0;
    }
}
// Finalized CRC(A||B) from finalized CRC(A), CRC(B), |B| <= 4096.
// Empty CRC is zero. Caller guarantees the length bound.
NSE_TILE_HD inline uint32_t crc_concat_page(uint32_t left,uint32_t right,uint32_t right_bytes){
    for(uint32_t k=0;right_bytes;right_bytes>>=1,++k)
        if(right_bytes&1u)left=crc_poly_product(crc_byte_power(k),left);
    return left^right;
}
NSE_TILE_HD inline uint32_t crc_chunk_length(uint32_t n,uint32_t offset,uint32_t cap){
    if(offset>=n)return 0;
    return n-offset<cap?n-offset:cap;
}
// CPU functional equivalent of the CUDA 128-lane chunk/tree algorithm.
inline uint32_t crc_tree_page(const uint8_t* data,uint32_t n){
    if(n>kPageSize||(n&&!data))throw std::invalid_argument("invalid CRC page");
    uint32_t parts[kCrcLanes];
    for(uint32_t t=0;t<kCrcLanes;++t){
        const uint32_t off=t*kCrcChunk,len=crc_chunk_length(n,off,kCrcChunk);
        parts[t]=len?crc32(data+off,len):0;
    }
    for(uint32_t s=1;s<kCrcLanes;s*=2)
        for(uint32_t t=0;t<kCrcLanes;t+=2*s){
            const uint32_t len=crc_chunk_length(n,(t+s)*kCrcChunk,s*kCrcChunk);
            parts[t]=crc_concat_page(parts[t],parts[t+s],len);
        }
    return parts[0];
}
// Frozen per-page head: high-address terms are folded into a bias;
// only nonzero low-address weights are stored in the active prefix.
struct PageHead {
    int32_t bias;
    int16_t weight[kPageBits];
    uint8_t bit[kPageBits],count;
};
static_assert(sizeof(PageHead)==44,"page head ABI/scratch count");
NSE_TILE_HD inline PageHead make_page_head(const Model& m,uint32_t b,uint64_t page_address){
    PageHead h{};
    h.bias=m.w[b][0];
    for(uint32_t j=kPageBits+1;j<kFeatures;++j)
        h.bias+=int(m.w[b][j])*coordinate_feature(page_address,j);
    for(uint32_t j=1;j<=kPageBits;++j)if(m.w[b][j]){
        h.weight[h.count]=m.w[b][j];h.bit[h.count]=uint8_t(j-1);++h.count;
    }
    return h;
}
// page_address must be 4096-aligned when compiling heads; i<4096.
NSE_TILE_HD inline uint8_t predict_page(const PageHead* heads,uint32_t i){
    uint8_t v=0;
    for(uint32_t b=0;b<kBits;++b){
        const PageHead& h=heads[b];int32_t score=h.bias;
        for(uint32_t j=0;j<h.count;++j)
            score+=((i>>h.bit[j])&1u)?int(h.weight[j]):-int(h.weight[j]);
        if(score>0)v|=uint8_t(1u<<(7-b));
    }
    return v;
}
// Functional model of the cooperative GPU loader, using exactly the same
// sparse-head representation, residual parser and CRC tree helpers.
inline bool decode_tile_fast_cpu(const TileAccess& a,uint8_t* out,BlockLzDecodeScratch* blz_scratch=nullptr,
                                 const SharedHuffLutCache* shared_lut=nullptr){
    if(!out||!a.length||a.length>kPageSize||a.address%kPageSize||
       a.address>UINT64_MAX-(a.length-1)||a.meta.size>a.length||
       (a.meta.size&&!a.payload))return false;
    if(a.meta.mode==kRaw){
        if(a.meta.size!=a.length)return false;
        for(uint32_t i=0;i<a.length;++i)out[i]=a.payload[i];
    }else if(a.meta.mode==kNeural&&a.model){
        if(a.type==kCoordinateModel){
            PageHead heads[kBits];
            for(uint32_t b=0;b<kBits;++b)heads[b]=make_page_head(*a.model,b,a.address);
            for(uint32_t i=0;i<a.length;++i)out[i]=predict_page(heads,i);
            if(!apply_coordinate_residual(a.payload,a.meta,out,a.length))return false;
        }else if(a.type==kBlockLzModel){
            if(!decode_block_lz_body(a.payload,a.meta,out,a.length,blz_scratch,a.model,shared_lut))return false;
        }else if(a.type==kEntropyModel){
            if(!decode_page_body(*a.model,a.payload,a.meta,out,a.length))return false;
        }else return false;
    }else return false;
    return crc32(out,a.length)==a.meta.crc;
}
}
#undef NSE_TILE_HD
