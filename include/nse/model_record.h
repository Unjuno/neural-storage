#pragma once
#include "codec.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace nse {
constexpr uint32_t kWeightCount=kBits*kFeatures, kMaskBytes=(kWeightCount+7)/8;
constexpr uint32_t kRecordHeader=4, kMaxModelRecord=kRecordHeader+kModelBytes;
static_assert(kWeightCount==200 && kMaskBytes==25 && kModelBytes==400,"v3 wire constants");
enum ModelEncoding : uint8_t { Dense16=0,Dense8=1,Sparse16=2,Sparse8=3 };
using ModelRecord=std::vector<uint8_t>;
inline int model_weight(const Model& m,uint32_t i){return m.w[i/kFeatures][i%kFeatures];}
inline void set_model_weight(Model& m,uint32_t i,int w){m.w[i/kFeatures][i%kFeatures]=int16_t(w);}
inline bool is_sparse(uint32_t tag){return tag==Sparse16||tag==Sparse8;}
inline bool is_int8(uint32_t tag){return tag==Dense8||tag==Sparse8;}
inline Model short_context_model(Model m) {
    // Retain bias, first previous byte, and available current-byte prefix.
    for(auto& row:m.w)for(uint32_t j=0;j<kFeatures;++j)
        if((j>=9&&j<=16)||j>=23)row[j]=0;
    return m;
}
inline Model quantized_model(Model m,uint32_t shift) {
    if(shift>8)throw std::invalid_argument("invalid quantization shift");
    const int scale=1<<shift;
    for(auto& row:m.w)for(auto& w:row) {
        const int a=w,mag=a<0?-a:a;
        int q=(mag+scale/2)/scale;
        if(a<0)q=-q;
        q=std::max(-128,std::min(127,q));
        w=int16_t(q*scale);
    }
    return m;
}
inline bool exact_int8(const Model& m,uint32_t shift) {
    const int scale=1<<shift;
    for(const auto& row:m.w)for(int w:row)
        if(w%scale||w/scale<-128||w/scale>127)return false;
    return true;
}
// Select the shortest lossless record for the *already frozen* integer weights.
// Quantization changes the model BEFORE scoring, never while serializing.
inline ModelRecord encode_model_record(const Model& m) {
    uint32_t nnz=0;
    for(const auto& row:m.w)for(int w:row)nnz+=w!=0;
    uint32_t tag=Dense16,shift=0,payload=kModelBytes;
    for(uint32_t t=0;t<=Sparse8;++t) {
        const uint32_t size=(is_sparse(t)?kMaskBytes:0u)+(is_sparse(t)?nnz:kWeightCount)*(is_int8(t)?1u:2u);
        if(size>=payload)continue;
        uint32_t s=0;
        if(is_int8(t)) {
            while(s<=8&&!exact_int8(m,s))++s;
            if(s>8)continue;
        }
        tag=t;shift=s;payload=size;
    }
    ModelRecord r(kRecordHeader+(is_sparse(tag)?kMaskBytes:0u),0);
    r[0]=uint8_t(tag);r[1]=uint8_t(shift);r[2]=uint8_t(payload);r[3]=uint8_t(payload>>8);
    for(uint32_t i=0;i<kWeightCount;++i){
        int w=model_weight(m,i);
        if(is_sparse(tag)){
            if(!w)continue;
            r[kRecordHeader+i/8]|=uint8_t(1u<<(i%8));
        }
        if(is_int8(tag))r.push_back(uint8_t(w/(1<<shift)));
        else{const uint16_t v=uint16_t(w);r.push_back(uint8_t(v));r.push_back(uint8_t(v>>8));}
    }
    if(r.size()!=kRecordHeader+payload)throw std::logic_error("record size mismatch");
    return r;
}
inline Model decode_model_record(const uint8_t* in,size_t bytes,size_t& consumed) {
    consumed=0;
    if(!in||bytes<kRecordHeader)throw std::runtime_error("truncated model record header");
    const uint32_t tag=in[0],shift=in[1],payload=uint32_t(in[2])+(uint32_t(in[3])<<8);
    if(tag>Sparse8||shift>8||(!is_int8(tag)&&shift)||payload>kModelBytes||payload>bytes-kRecordHeader)
        throw std::runtime_error("invalid model record header");
    const bool sparse=is_sparse(tag),narrow=is_int8(tag);
    const size_t end=kRecordHeader+payload;
    size_t pos=kRecordHeader+(sparse?kMaskBytes:0u);
    if(pos>end)throw std::runtime_error("truncated sparse mask");
    Model model{};
    for(uint32_t i=0;i<kWeightCount;++i){
        if(sparse&&!(in[kRecordHeader+i/8]&(1u<<(i%8))))continue;
        const size_t width=narrow?1:2;
        if(width>end-pos)throw std::runtime_error("truncated model weight");
        int w=in[pos++];
        if(narrow)w=(w>=128?w-256:w)*(1<<shift);
        else{w+=int(in[pos++])*256;if(w>=32768)w-=65536;}
        if(sparse&&!w)throw std::runtime_error("noncanonical zero sparse weight");
        set_model_weight(model,i,w);
    }
    if(pos!=end)throw std::runtime_error("unexpected model record bytes");
    consumed=end;return model;
}
}
