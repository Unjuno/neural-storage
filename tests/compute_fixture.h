#pragma once
#include "nse/compute.h"
#include "nse/train.h"
#include <algorithm>
#include <random>
#include <stdexcept>
namespace compute_test {
inline void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct Fixture {
    uint32_t rows=7,cols=3001;
    nse::PackedMatrix packed;
    std::vector<uint8_t> plain,x;
};
inline std::vector<int64_t> dense_oracle(const Fixture& f){
    std::vector<int64_t> out(f.rows);
    for(uint32_t r=0;r<f.rows;++r)for(uint32_t c=0;c<f.cols;++c){
        int a=f.plain[size_t(r)*f.cols+c],b=f.x[c];
        if(a>=128)a-=256;if(b>=128)b-=256;
        out[r]+=int64_t(a)*b;
    }
    return out;
}
inline Fixture mixed(){
    Fixture f;const uint64_t total=uint64_t(f.rows)*f.cols;
    f.plain.resize(size_t(total));f.x.resize(f.cols);f.packed.logical_bytes=total;
    f.packed.models.resize(2);f.packed.types={nse::kEntropyModel,nse::kCoordinateModel};
    auto& em=f.packed.models[0];auto& cm=f.packed.models[1];
    uint8_t zero[nse::kPageSize]{},coded[nse::kPageSize];
    nse::train_page(em,zero,nse::kPageSize);
    for(uint32_t b=0;b<8;++b)cm.w[b][8-b]=1;
    std::mt19937 rng(17301);
    for(auto& x:f.x)x=uint8_t(rng());
    for(uint64_t at=0;at<total;at+=nse::kPageSize){
        const uint32_t p=uint32_t(at/nse::kPageSize),n=uint32_t(std::min<uint64_t>(nse::kPageSize,total-at));
        uint8_t* data=f.plain.data()+at;
        for(uint32_t i=0;i<n;++i)data[i]=p==1?0:p>=2&&p<=4?uint8_t(at+i):uint8_t(rng());
        if(p==3){data[12]^=1;data[900]^=255;}
        if(p==4)for(uint32_t i=0;i<512;++i)data[i*2]^=1;
        nse::PageMeta m{n,nse::kRaw,nse::crc32(data,n)};uint32_t selector=0;
        if(p==1){m=nse::encode_page(em,data,n,coded);selector=1;check(m.mode==nse::kNeural,"fixture rANS");}
        else if(p>=2&&p<=4){
            m=nse::encode_coordinate(cm,at,data,n,coded);selector=2;
            check(m.mode==nse::kNeural,"fixture coordinate");
            if(p==2)check(m.size==0,"fixture weight-only");
            if(p==3)check(m.size==7&&coded[0]==nse::kPatchList,"fixture list");
            if(p==4)check(m.size==1025&&coded[0]==nse::kPatchBitmap,"fixture bitmap");
        }
        const uint8_t* bytes=selector?coded:data;
        f.packed.pages.push_back({f.packed.payload.size(),m.size,selector,m.crc,0});
        f.packed.payload.insert(f.packed.payload.end(),bytes,bytes+m.size);
    }
    return f;
}
inline Fixture weight_only(){
    Fixture f;f.rows=2;f.cols=4096;f.plain.resize(8192);f.x.resize(f.cols,128);
    f.packed.logical_bytes=f.plain.size();f.packed.models.resize(1);
    f.packed.types={nse::kCoordinateModel};
    for(uint32_t b=0;b<8;++b)f.packed.models[0].w[b][8-b]=1;
    for(size_t i=0;i<f.plain.size();++i)f.plain[i]=uint8_t(i);
    for(uint32_t p=0;p<2;++p)f.packed.pages.push_back({0,0,1,nse::crc32(f.plain.data()+p*4096,4096),0});
    return f;
}
}
