#pragma once
#include "codec.h"
#include <array>
#include <stdexcept>
#ifdef __CUDACC__
#define NSE_COORD_HD __host__ __device__
#else
#define NSE_COORD_HD
#endif
namespace nse {
constexpr uint8_t kEntropyModel=0,kCoordinateModel=1,kBlockLzModel=2;
// Eight threshold neurons, one bias and 24 signed low-address-bit features.
// Same 200-int16 storage as the entropy model, but a different interpretation.
NSE_COORD_HD inline int coordinate_feature(uint64_t address,uint32_t j) {
    return !j?1:((address>>(j-1))&1u)?1:-1;
}
NSE_COORD_HD inline uint8_t coordinate_predict(const Model& m,uint64_t address) {
    uint8_t v=0;
    for(uint32_t b=0;b<kBits;++b){
        int score=0;
        for(uint32_t j=0;j<kFeatures;++j){
            const int w=m.w[b][j];
            if(w)score+=w*coordinate_feature(address,j);
        }
        if(score>0)v|=uint8_t(1u<<(7-b));
    }
    return v;
}
// CPU supervised sparse fitting. For each output bit select the signed
// feature with largest absolute correlation; tie prefers lower feature index.
// This exactly minimizes bit errors among one-weight +/-1 classifiers
// (including the constant feature). Does not optimize the byte objective itself.
class CoordinateTrainer {
public:
    void add(uint64_t address,const uint8_t* data,uint32_t n) {
        if(!n||n>kPageSize||!data||address>UINT64_MAX-(n-1)||seen_>uint64_t(INT64_MAX)-n)
            throw std::invalid_argument("invalid coordinate training range");
        seen_+=n;
        for(uint32_t i=0;i<n;++i){
            int f[kFeatures];
            for(uint32_t j=0;j<kFeatures;++j)f[j]=coordinate_feature(address+i,j);
            for(uint32_t b=0;b<kBits;++b){
                const int y=(data[i]&(1u<<(7-b)))?1:-1;
                for(uint32_t j=0;j<kFeatures;++j)c_[b][j]+=y*f[j];
            }
        }
    }
    Model fit() const {
        Model m{};
        for(uint32_t b=0;b<kBits;++b){
            uint32_t best=0;
            auto mag=[](int64_t v){return v<0?-v:v;};
            for(uint32_t j=1;j<kFeatures;++j)if(mag(c_[b][j])>mag(c_[b][best]))best=j;
            if(c_[b][best])m.w[b][best]=c_[b][best]<0?-1:1;
        }
        return m;
    }
private:
    int64_t c_[kBits][kFeatures]{};
    uint64_t seen_=0;
};
constexpr uint8_t kPatchList=1,kPatchBitmap=2;
struct ResidualPlan {uint32_t size;uint8_t tag;};
NSE_COORD_HD inline ResidualPlan residual_plan(uint32_t n,uint32_t mismatches) {
    if(!mismatches)return {0,0};
    const uint32_t list=1+3*mismatches,bitmap=1+(n+7)/8+mismatches;
    const uint32_t size=list<=bitmap?list:bitmap;
    return size<n?ResidualPlan{size,list<=bitmap?kPatchList:kPatchBitmap}:ResidualPlan{n,0};
}
NSE_COORD_HD inline uint32_t count_residual(const Model& m,uint64_t address,const uint8_t* in,uint32_t n) {
    uint32_t count=0;
    for(uint32_t i=0;i<n;++i)count+=coordinate_predict(m,address+i)!=in[i];
    return count;
}
// Caller supplies 1..4096 bytes, valid address range, and disjoint buffers.
NSE_COORD_HD inline uint32_t score_coordinate(const Model& m,uint64_t address,const uint8_t* in,uint32_t n) {
    return residual_plan(n,count_residual(m,address,in,n)).size;
}
NSE_COORD_HD inline PageMeta encode_coordinate(const Model& m,uint64_t address,const uint8_t* in,uint32_t n,uint8_t* out) {
    auto plan=residual_plan(n,count_residual(m,address,in,n));
    PageMeta meta{plan.size,kNeural,crc32(in,n)};
    if(plan.size==n){raw_copy(in,out,n,meta);return meta;}
    if(!plan.size)return meta;
    out[0]=plan.tag;
    uint32_t pos=1;
    if(plan.tag==kPatchBitmap){
        const uint32_t mask_bytes=(n+7)/8;
        for(uint32_t j=0;j<mask_bytes;++j)out[1+j]=0;
        pos+=mask_bytes;
    }
    for(uint32_t i=0;i<n;++i){
        const uint8_t r=in[i]^coordinate_predict(m,address+i);
        if(!r)continue;
        if(plan.tag==kPatchList){out[pos++]=uint8_t(i);out[pos++]=uint8_t(i>>8);}
        else out[1+i/8]|=uint8_t(1u<<(i%8));
        out[pos++]=r;
    }
    return meta;
}
// Apply the checked residual to an already reconstructed coordinate page.
// CRC is deliberately separate; the caller must verify it before consuming.
NSE_COORD_HD inline bool apply_coordinate_residual(const uint8_t* in,const PageMeta& meta,uint8_t* out,uint32_t n){
    if(!n||n>kPageSize||!out||meta.mode!=kNeural||meta.size>=n||(meta.size&&!in))return false;
    if(!meta.size)return true;
    uint32_t pos=1,count=0;
    if(in[0]==kPatchList){
        if(meta.size<4||(meta.size-1)%3)return false;
        uint32_t previous=0;
        while(pos<meta.size){
            const uint32_t i=uint32_t(in[pos])+256u*in[pos+1];
            const uint8_t r=in[pos+2];pos+=3;
            if(i>=n||!r||(count&&i<=previous))return false;
            out[i]^=r;previous=i;++count;
        }
    }else if(in[0]==kPatchBitmap){
        const uint32_t mask_bytes=(n+7)/8;
        pos+=mask_bytes;
        if(pos>=meta.size)return false;
        if(n%8&&(in[mask_bytes]>>(n%8)))return false;
        for(uint32_t i=0;i<n;++i)if(in[1+i/8]&(1u<<(i%8))){
            if(pos>=meta.size||!in[pos])return false;
            out[i]^=in[pos++];++count;
        }
    }else return false;
    return count&&pos==meta.size;
}
NSE_COORD_HD inline bool decode_coordinate(const Model& m,uint64_t address,const uint8_t* in,const PageMeta& meta,uint8_t* out,uint32_t n){
    if(!n||n>kPageSize||!out||address>UINT64_MAX-(n-1)||meta.size>n||(meta.size&&!in))return false;
    if(meta.mode==kRaw){
        if(meta.size!=n)return false;
        for(uint32_t i=0;i<n;++i)out[i]=in[i];
        return crc32(out,n)==meta.crc;
    }
    if(meta.mode!=kNeural||meta.size>=n)return false;
    for(uint32_t i=0;i<n;++i)out[i]=coordinate_predict(m,address+i);
    return apply_coordinate_residual(in,meta,out,n)&&crc32(out,n)==meta.crc;
}
}
#undef NSE_COORD_HD
