#pragma once
#include "tile_fast.h"
#ifdef __CUDACC__
#define NSE_BIT_HD __host__ __device__
#else
#define NSE_BIT_HD
#endif

namespace nse {
// Exact signed-int8 value as a constant plus selected low-address bits.
// mask marks precisely the nonzero coefficients; this is an in-memory ABI,
// not a serialized archive record. Construct using compile_bit_program.
struct BitProgram {
    int16_t constant;
    int16_t coefficient[kPageBits];
    uint16_t mask;
};
static_assert(sizeof(BitProgram)==28,"bit program ABI");

// The full 4096-offset domain is used even for a partial final page. Failure
// means this representation is unsupported, not that the model is invalid.
// Output is zero on every failure. No approximation or training is performed.
NSE_BIT_HD inline bool compile_bit_program(const Model& model,uint64_t page_address,BitProgram& out){
    out=BitProgram{};
    if(page_address%kPageSize)return false;
    BitProgram candidate{};
    for(uint32_t b=0;b<kBits;++b){
        const PageHead h=make_page_head(model,b,page_address);
        int32_t radius=0;
        for(uint32_t j=0;j<h.count;++j){
            const int32_t w=h.weight[j];
            radius+=w<0?-w:w;
        }
        // A signed byte has bit weights -128,64,32,16,8,4,2,1.
        const int weight=b?int(1u<<(7-b)):-128;
        // Each low-address feature is independently -1 or +1. Therefore the
        // attainable extrema of B + sum(w*z) are exactly B +/- sum(abs(w)).
        // The neural threshold is strictly >0: a score of zero is bit zero.
        if(h.bias-radius>0){
            candidate.constant=int16_t(int(candidate.constant)+weight);
            continue;
        }
        if(h.bias+radius<=0)continue;
        bool classified=false;
        for(uint32_t j=0;j<h.count;++j){
            const int32_t w=h.weight[j],magnitude=w<0?-w:w;
            const int32_t other=radius-magnitude;
            // Condition on address bit k being zero (z=-1), then one (z=+1).
            // All remaining low bits remain independent. Both intervals must
            // be entirely positive or entirely nonpositive. These conditions
            // prove constant/bit/inverted-bit behavior over the whole page,
            // including dense models with a sufficiently dominant feature.
            const int32_t low_min=h.bias-w-other,low_max=h.bias-w+other;
            const int32_t high_min=h.bias+w-other,high_max=h.bias+w+other;
            const int low=low_min>0?1:(low_max<=0?0:-1);
            const int high=high_min>0?1:(high_max<=0?0:-1);
            if(low<0||high<0)continue;
            candidate.constant=int16_t(int(candidate.constant)+weight*low);
            const uint32_t k=h.bit[j];
            candidate.coefficient[k]=int16_t(int(candidate.coefficient[k])+weight*(high-low));
            classified=true;
            break;
        }
        if(!classified)return false;
    }
    for(uint32_t k=0;k<kPageBits;++k)
        if(candidate.coefficient[k])candidate.mask|=uint16_t(1u<<k);
    // Scores are bounded by 25*32768=819200 (int32-safe). The constant is
    // the predicted signed byte at offset zero, hence [-128,127]; the sum of
    // absolute coefficients is at most 128+64+...+1=255 (int16-safe).
    out=candidate;
    return true;
}

// Caller supplies a compiled program and page_offset <4096. The exact result
// lies in [-128,127]; intermediate integer additions are also safely bounded.
NSE_BIT_HD inline int eval_bit_program(const BitProgram& program,uint32_t page_offset){
    int value=program.constant;
    for(uint32_t k=0;k<kPageBits;++k)
        if((page_offset>>k)&1u)value+=program.coefficient[k];
    return value;
}
}

#undef NSE_BIT_HD
