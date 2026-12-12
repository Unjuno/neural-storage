#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define NSE_HD __host__ __device__
#else
#define NSE_HD
#endif

namespace nse {
// Format v1: eight bit-position-specific linear neural probability heads.
// Integer arithmetic and all state resets are normative for decoding.
constexpr uint32_t kBits = 8, kFeatures = 25, kScale = 4096, kRansL = 1u << 23;
constexpr uint32_t kModelBytes = kBits * kFeatures * 2;
constexpr uint32_t kPageSize = 4096;
constexpr uint32_t kRaw = 0, kNeural = 1;
struct Model { int16_t w[kBits][kFeatures]; };
struct PageMeta { uint32_t size, mode, crc; };
static_assert(sizeof(Model) == kModelBytes, "model layout");
static_assert(sizeof(PageMeta) == 12, "page descriptor layout");

NSE_HD inline int feature(const uint8_t* data, uint32_t i, uint32_t bit, uint32_t k, uint8_t prefix) {
    if (k == 0) return 1;
    // Full previous byte, same bit and seven other bits of byte i-2;
    // the prefix of the current byte; and same bit of byte i-3/i-4.
    if (k <= 16) {
        const uint32_t back = 1 + (k - 1) / 8;
        if (i < back) return 0;
        const uint32_t b = (bit + (k - 1) % 8) % 8;
        return ((data[i-back] >> (7-b)) & 1u) ? 1 : -1;
    }
    if (k <= 22) {
        const uint32_t b = k - 17;
        if (b >= bit) return 0;
        return ((prefix >> (7-b)) & 1u) ? 1 : -1;
    }
    const uint32_t back = k - 20; // 3,4
    if (i < back) return 0;
    return ((data[i-back] >> (7-bit)) & 1u) ? 1 : -1;
}
NSE_HD inline uint32_t p_one(const Model& model, const uint8_t* data, uint32_t i, uint32_t bit, uint8_t prefix) {
    int score = 2048;
    for (uint32_t k=0;k<kFeatures;++k) score += int(model.w[bit][k]) * feature(data,i,bit,k,prefix);
    return score < 1 ? 1u : score > 4095 ? 4095u : uint32_t(score);
}
#ifndef __CUDA_ARCH__
namespace codec_detail {
struct Crc32Slice8Tables {
    uint32_t t[8][256];
    Crc32Slice8Tables() {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
            t[0][i] = c;
        }
        for (uint32_t s = 1; s < 8u; ++s) {
            for (uint32_t i = 0; i < 256u; ++i)
                t[s][i] = (t[s - 1u][i] >> 8) ^ t[0][t[s - 1u][i] & 0xFFu];
        }
    }
};
inline const Crc32Slice8Tables& crc32_tables() {
    static const Crc32Slice8Tables tables;
    return tables;
}
} // namespace codec_detail
#endif
NSE_HD inline uint32_t crc32(const uint8_t* data, uint32_t n) {
#ifndef __CUDA_ARCH__
    const auto& T = codec_detail::crc32_tables().t;
    uint32_t c = 0xffffffffu;
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const uint32_t lo = uint32_t(data[i]) | (uint32_t(data[i + 1u]) << 8) |
                            (uint32_t(data[i + 2u]) << 16) | (uint32_t(data[i + 3u]) << 24);
        const uint32_t hi = uint32_t(data[i + 4u]) | (uint32_t(data[i + 5u]) << 8) |
                            (uint32_t(data[i + 6u]) << 16) | (uint32_t(data[i + 7u]) << 24);
        c ^= lo;
        c = T[7][c & 0xFFu] ^ T[6][(c >> 8) & 0xFFu] ^
            T[5][(c >> 16) & 0xFFu] ^ T[4][(c >> 24) & 0xFFu] ^
            T[3][hi & 0xFFu] ^ T[2][(hi >> 8) & 0xFFu] ^
            T[1][(hi >> 16) & 0xFFu] ^ T[0][(hi >> 24) & 0xFFu];
    }
    for (; i < n; ++i) c = (c >> 8) ^ T[0][(c ^ data[i]) & 0xFFu];
    return ~c;
#else
    uint32_t c = 0xffffffffu;
    for (uint32_t i=0;i<n;++i) {
        c ^= data[i];
        for (int j=0;j<8;++j) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
#endif
}
NSE_HD inline void raw_copy(const uint8_t* in, uint8_t* out, uint32_t n, PageMeta& meta) {
    for (uint32_t i=0;i<n;++i) out[i]=in[i];
    meta.size=n; meta.mode=kRaw;
}
// Shared rANS state machine. With Write=false no output bytes or CRC are generated.
// Returning n means raw fallback. Caller supplies 1 <= n <= kPageSize.
template<bool Write>
NSE_HD inline uint32_t encode_payload(const Model& m, const uint8_t* in, uint32_t n, uint8_t* out) {
    if (n <= 4) return n;
    uint32_t pos=n, x=kRansL;
    for (uint32_t ii=n;ii>0;--ii) {
        const uint32_t i=ii-1;
        for (uint32_t bb=8;bb>0;--bb) {
            const uint32_t bit=bb-1;
            const uint32_t one=p_one(m,in,i,bit,in[i]);
            const uint32_t zero=kScale-one;
            const bool v=((in[i] >> (7-bit)) & 1u)!=0;
            const uint32_t f=v?one:zero, start=v?zero:0;
            const uint32_t limit=((kRansL >> 12)<<8)*f;
            while (x>=limit) {
                if (pos<=4) return n;
                --pos;
                if constexpr (Write) out[pos]=uint8_t(x);
                x >>= 8;
            }
            x=((x/f)<<12)+(x%f)+start;
        }
    }
    if (pos<=4) return n;
    pos-=4;
    const uint32_t size=n-pos;
    if constexpr (Write) {
        for (uint32_t j=0;j<4;++j) out[pos+j]=uint8_t(x>>(8*j));
        for (uint32_t i=0;i<size;++i) out[i]=out[pos+i];
    }
    return size;
}
// Exact serialized payload length, including raw fallback; no output buffer needed.
NSE_HD inline uint32_t score_page(const Model& m, const uint8_t* in, uint32_t n) {
    return encode_payload<false>(m,in,n,nullptr);
}
// Disjoint input/output; out capacity >= n; 1 <= n <= kPageSize.
NSE_HD inline PageMeta encode_page(const Model& m, const uint8_t* in, uint32_t n, uint8_t* out) {
    PageMeta meta{encode_payload<true>(m,in,n,out),kNeural,crc32(in,n)};
    if (meta.size==n) raw_copy(in,out,n,meta);
    return meta;
}
// Structural decode only. Internal building block for cooperative CRC checking.
// Never consume its output without verifying the original page CRC.
NSE_HD inline bool decode_page_body(const Model& m, const uint8_t* in, const PageMeta& meta, uint8_t* out, uint32_t n) {
    if (n==0 || n>kPageSize || meta.size==0 || meta.size>n) return false;
    if (meta.mode==kRaw) {
        if (meta.size!=n) return false;
        for (uint32_t i=0;i<n;++i) out[i]=in[i];
    } else if (meta.mode==kNeural) {
        if (meta.size<4 || meta.size>=n) return false;
        uint32_t x=0;
        for (uint32_t j=0;j<4;++j) x |= uint32_t(in[j])<<(8*j);
        if (x<kRansL || x>=(kRansL<<8)) return false;
        uint32_t pos=4;
        for (uint32_t i=0;i<n;++i) {
            uint8_t prefix=0;
            for (uint32_t bit=0;bit<8;++bit) {
                const uint32_t one=p_one(m,out,i,bit,prefix), zero=kScale-one;
                const uint32_t slot=x&(kScale-1);
                const bool v=slot>=zero;
                const uint32_t f=v?one:zero, start=v?zero:0;
                if (v) prefix=uint8_t(prefix|(1u<<(7-bit)));
                x=f*(x>>12)+slot-start;
                while (x<kRansL) {
                    if (pos>=meta.size) return false;
                    x=(x<<8)|in[pos++];
                }
            }
            out[i]=prefix;
        }
        if (x!=kRansL || pos!=meta.size) return false;
    } else return false;
    return true;
}
// Checked public decoder; unchanged wire format and checksum semantics.
NSE_HD inline bool decode_page(const Model& m,const uint8_t* in,const PageMeta& meta,uint8_t* out,uint32_t n){
    return decode_page_body(m,in,meta,out,n)&&crc32(out,n)==meta.crc;
}
} // namespace nse
#undef NSE_HD
