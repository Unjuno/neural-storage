#pragma once
#include "codec.h"
namespace nse {
// Integer stochastic gradient-like update on the clipped linear output.
// Training is offline; only frozen quantized weights are needed to decode.
inline void train_page(Model& m, const uint8_t* data, uint32_t n) {
    for (uint32_t i=0;i<n;++i) for (uint32_t b=0;b<8;++b) {
        const int target=((data[i]>>(7-b))&1u)?4095:1;
        const int err=target-int(p_one(m,data,i,b,data[i]));
        const int step=err/64; // C++ truncation toward zero
        for (uint32_t k=0;k<kFeatures;++k) {
            const int w=int(m.w[b][k])+step*feature(data,i,b,k,data[i]);
            m.w[b][k]=int16_t(w < -4096 ? -4096 : w > 4096 ? 4096 : w);
        }
    }
}
}
