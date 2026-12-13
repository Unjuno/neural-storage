#pragma once
#include "codec.h"
#include <cstdint>
#ifdef __CUDACC__
#define NSE_BLZ_HD __host__ __device__
#else
#define NSE_BLZ_HD
#endif
namespace nse {
constexpr uint8_t kBlockTransformIdentity = 0;
constexpr uint8_t kBlockTransformShuffle2 = 1;
constexpr uint8_t kBlockTransformShuffle4 = 2;
constexpr uint8_t kBlockTransformShuffle8 = 3;
constexpr uint8_t kBlockTransformZigZagBitplane8 = 4;
constexpr uint8_t kBlockTransformDelta1 = 5;
constexpr uint8_t kBlockTransformShuffle2Delta = 6;
constexpr uint8_t kBlockTransformShuffle4Delta = 7;
constexpr uint8_t kBlockTransformShuffle8Delta = 8;
constexpr uint8_t kBlockTransformCount = 9;

constexpr uint8_t kBlockFlagHuffman = 0x80u;
constexpr uint8_t kBlockFlagNoLz = 0x40u;
constexpr uint8_t kBlockFlagSplitLz = 0x20u;
constexpr uint8_t kBlockTransformMask = 0x1Fu;

namespace block_lz_detail {
constexpr uint32_t kHuffMaxBits = 11u;
constexpr uint32_t kHuffLutSize = 1u << kHuffMaxBits; // 2048

NSE_BLZ_HD inline uint8_t zigzag_encode_u8(uint8_t b) {
    return uint8_t(uint8_t(b << 1) ^ uint8_t(0u - uint8_t(b >> 7)));
}
NSE_BLZ_HD inline uint8_t zigzag_decode_u8(uint8_t z) {
    return uint8_t((z >> 1) ^ uint8_t(0u - uint8_t(z & 1u)));
}
NSE_BLZ_HD inline void apply_delta_inplace(uint8_t* dst, uint32_t n) {
    for (uint32_t i = n; i > 1u; --i) dst[i - 1u] = uint8_t(dst[i - 1u] - dst[i - 2u]);
}
NSE_BLZ_HD inline void apply_transform(uint8_t tid, const uint8_t* src, uint8_t* dst, uint32_t n) {
    if (tid == kBlockTransformIdentity) {
        for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
        return;
    }
    if (tid == kBlockTransformDelta1) {
        if (!n) return;
        dst[0] = src[0];
        for (uint32_t i = 1; i < n; ++i) dst[i] = uint8_t(src[i] - src[i - 1u]);
        return;
    }
    if (tid == kBlockTransformShuffle2 || tid == kBlockTransformShuffle4 || tid == kBlockTransformShuffle8 ||
        tid == kBlockTransformShuffle2Delta || tid == kBlockTransformShuffle4Delta || tid == kBlockTransformShuffle8Delta) {
        const bool do_delta = (tid >= kBlockTransformShuffle2Delta);
        const uint32_t s = (tid == kBlockTransformShuffle2 || tid == kBlockTransformShuffle2Delta) ? 2u
                         : ((tid == kBlockTransformShuffle4 || tid == kBlockTransformShuffle4Delta) ? 4u : 8u);
        const uint32_t m = n / s;
        for (uint32_t k = 0; k < m; ++k)
            for (uint32_t r = 0; r < s; ++r)
                dst[r * m + k] = src[k * s + r];
        for (uint32_t i = m * s; i < n; ++i) dst[i] = src[i];
        if (do_delta) apply_delta_inplace(dst, n);
        return;
    }
    // kBlockTransformZigZagBitplane8: MSB plane first so small signed values form long zero runs.
    const uint32_t m = n / 8u;
    for (uint32_t i = 0; i < m * 8u; ++i) dst[i] = 0;
    for (uint32_t k = 0; k < m; ++k) {
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t z = zigzag_encode_u8(src[k * 8u + j]);
            for (uint32_t p = 0; p < 8u; ++p)
                dst[p * m + k] |= uint8_t(((z >> (7u - p)) & 1u) << j);
        }
    }
    for (uint32_t i = m * 8u; i < n; ++i) dst[i] = zigzag_encode_u8(src[i]);
}
NSE_BLZ_HD inline void invert_transform(uint8_t tid, const uint8_t* src, uint8_t* dst, uint32_t n) {
    if (tid == kBlockTransformIdentity) {
        for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
        return;
    }
    if (tid == kBlockTransformDelta1) {
        uint8_t acc = 0;
        for (uint32_t i = 0; i < n; ++i) {
            acc = uint8_t(acc + src[i]);
            dst[i] = acc;
        }
        return;
    }
    if (tid == kBlockTransformShuffle2 || tid == kBlockTransformShuffle4 || tid == kBlockTransformShuffle8) {
        const uint32_t s = tid == kBlockTransformShuffle2 ? 2u : (tid == kBlockTransformShuffle4 ? 4u : 8u);
        const uint32_t m = n / s;
        for (uint32_t k = 0; k < m; ++k)
            for (uint32_t r = 0; r < s; ++r)
                dst[k * s + r] = src[r * m + k];
        for (uint32_t i = m * s; i < n; ++i) dst[i] = src[i];
        return;
    }
    if (tid == kBlockTransformShuffle2Delta || tid == kBlockTransformShuffle4Delta || tid == kBlockTransformShuffle8Delta) {
        const uint32_t s = tid == kBlockTransformShuffle2Delta ? 2u : (tid == kBlockTransformShuffle4Delta ? 4u : 8u);
        const uint32_t m = n / s;
        uint8_t acc = 0;
        for (uint32_t r = 0; r < s; ++r) {
            for (uint32_t k = 0; k < m; ++k) {
                acc = uint8_t(acc + src[r * m + k]);
                dst[k * s + r] = acc;
            }
        }
        for (uint32_t i = m * s; i < n; ++i) {
            acc = uint8_t(acc + src[i]);
            dst[i] = acc;
        }
        return;
    }
    const uint32_t m = n / 8u;
    for (uint32_t k = 0; k < m; ++k) {
        for (uint32_t j = 0; j < 8u; ++j) {
            uint8_t z = 0;
            for (uint32_t p = 0; p < 8u; ++p)
                z |= uint8_t(((src[p * m + k] >> j) & 1u) << (7u - p));
            dst[k * 8u + j] = zigzag_decode_u8(z);
        }
    }
    for (uint32_t i = m * 8u; i < n; ++i) dst[i] = zigzag_decode_u8(src[i]);
}
NSE_BLZ_HD inline uint32_t bit_reverse(uint32_t code, uint32_t len) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < len; ++i) {
        r = (r << 1) | (code & 1u);
        code >>= 1;
    }
    return r;
}

constexpr uint32_t kSharedHuffMagic = 0x48534C42u; // "BLSH" little-endian
constexpr uint8_t kSharedHuffVersion = 1u;

// Phase B.7: deterministic half-octave log-quantized frequency stabilization
// for cross-page shared Huffman training. Absorbs small +-1..3 count jitter
// from localized page edits so independent clones generate identical BLSH
// canonical tables while keeping Huffman rate overhead < 0.5%.
inline void stabilize_shared_huff_freq(const uint32_t raw_freq[256], uint32_t out_freq[256]) {
    uint64_t total = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        out_freq[s] = 0;
        total += raw_freq[s];
    }
    if (!total) return;
    for (uint32_t s = 0; s < 256u; ++s) {
        if (!raw_freq[s]) continue;
        const uint32_t m = uint32_t((uint64_t(raw_freq[s]) << 16) / total);
        if (m < 4u) {
            out_freq[s] = 1u;
            continue;
        }
        uint32_t msb = 0;
        for (uint32_t tmp = m; tmp >>= 1;) ++msb;
        const uint32_t half = (m >> (msb - 1u)) & 1u;
        out_freq[s] = (2u + half) << (msb - 1u);
    }
}

inline bool huff_build_lengths(const uint32_t freq[256], uint8_t len[256], uint32_t& used_out) {
    uint32_t used = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        len[s] = 0;
        if (freq[s]) ++used;
    }
    used_out = used;
    if (used < 2u) return false;

    uint32_t weight[512];
    int16_t parent[512];
    uint8_t active[512];
    uint32_t node_count = 0;
    uint16_t sym_node[256];
    for (uint32_t s = 0; s < 256u; ++s) {
        if (freq[s]) {
            sym_node[s] = uint16_t(node_count);
            weight[node_count] = freq[s];
            parent[node_count] = -1;
            active[node_count] = 1;
            ++node_count;
        } else {
            sym_node[s] = 0xFFFFu;
        }
    }
    uint32_t remaining = node_count;
    while (remaining > 1u) {
        uint32_t m1 = 0xFFFFFFFFu, m2 = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < node_count; ++i) {
            if (!active[i]) continue;
            if (m1 == 0xFFFFFFFFu || weight[i] < weight[m1]) {
                m2 = m1;
                m1 = i;
            } else if (m2 == 0xFFFFFFFFu || weight[i] < weight[m2]) {
                m2 = i;
            }
        }
        active[m1] = 0;
        active[m2] = 0;
        const uint32_t p = node_count++;
        weight[p] = weight[m1] + weight[m2];
        parent[p] = -1;
        parent[m1] = int16_t(p);
        parent[m2] = int16_t(p);
        active[p] = 1;
        --remaining;
    }

    uint32_t kraft = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        if (sym_node[s] == 0xFFFFu) continue;
        uint32_t d = 0;
        int16_t cur = int16_t(sym_node[s]);
        while (parent[cur] != -1) {
            cur = parent[cur];
            ++d;
        }
        if (d > kHuffMaxBits) d = kHuffMaxBits;
        len[s] = uint8_t(d);
        kraft += (1u << (kHuffMaxBits - d));
    }
    while (kraft > kHuffLutSize) {
        int best_s = -1;
        for (uint32_t s = 0; s < 256u; ++s) {
            if (!len[s] || len[s] >= kHuffMaxBits) continue;
            if (best_s < 0 || len[s] > len[best_s] || (len[s] == len[best_s] && freq[s] < freq[best_s]))
                best_s = int(s);
        }
        if (best_s < 0) return false;
        kraft -= (1u << (kHuffMaxBits - len[best_s] - 1u));
        ++len[best_s];
    }
    while (kraft < kHuffLutSize) {
        int best_s = -1;
        for (uint32_t s = 0; s < 256u; ++s) {
            if (len[s] <= 1u) continue;
            const uint32_t add = 1u << (kHuffMaxBits - len[s]);
            if (kraft + add > kHuffLutSize) continue;
            if (best_s < 0 || freq[s] > freq[best_s]) best_s = int(s);
        }
        if (best_s < 0) return false;
        kraft += (1u << (kHuffMaxBits - len[best_s]));
        --len[best_s];
    }
    return kraft == kHuffLutSize;
}

inline uint32_t huff_compress_with_lengths(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap,
                                           const uint8_t len[256]) {
    if (!n || !cap) return 0;
    uint32_t bl_count[kHuffMaxBits + 1u] = {};
    for (uint32_t s = 0; s < 256u; ++s) {
        if (len[s] > kHuffMaxBits) return 0;
        if (len[s]) ++bl_count[len[s]];
    }
    uint32_t next_code[kHuffMaxBits + 1u] = {};
    uint32_t code_val = 0;
    for (uint32_t b = 1u; b <= kHuffMaxBits; ++b) {
        code_val = (code_val + bl_count[b - 1u]) << 1;
        next_code[b] = code_val;
    }
    uint16_t rev_code[256] = {};
    for (uint32_t s = 0; s < 256u; ++s) {
        if (len[s]) rev_code[s] = uint16_t(bit_reverse(next_code[len[s]]++, len[s]));
    }
    uint64_t total_bits = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t l = len[src[i]];
        if (!l) return 0;
        total_bits += l;
    }
    const uint32_t body_bytes = uint32_t((total_bits + 7u) / 8u);
    if (!body_bytes || body_bytes > cap) return 0;

    uint32_t out_pos = 0;
    uint64_t bitbuf = 0;
    uint32_t bits = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t s = src[i];
        bitbuf |= uint64_t(rev_code[s]) << bits;
        bits += len[s];
        while (bits >= 8u) {
            dst[out_pos++] = uint8_t(bitbuf & 0xFFu);
            bitbuf >>= 8;
            bits -= 8u;
        }
    }
    if (bits > 0u) dst[out_pos++] = uint8_t(bitbuf & 0xFFu);
    return out_pos;
}

// Length-limited (<= 11 bits) Canonical Huffman encoder for byte streams <= 4096 B.
// Returns encoded size (<= cap) on success, or 0 if it cannot fit in cap or < 2 symbols.
inline uint32_t huff_compress_stream(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap) {
    if (n < 16u || cap < 8u) return 0;
    uint32_t freq[256] = {};
    for (uint32_t i = 0; i < n; ++i) ++freq[src[i]];
    uint8_t len[256];
    uint32_t used = 0;
    if (!huff_build_lengths(freq, len, used)) return 0;

    const bool sparse = (used <= 63u);
    const uint32_t hdr_bytes = sparse ? (2u + 2u * used) : 129u;
    if (hdr_bytes >= cap) return 0;
    const uint32_t body_bytes = huff_compress_with_lengths(src, n, dst + hdr_bytes, cap - hdr_bytes, len);
    if (!body_bytes) return 0;

    uint32_t out_pos = 0;
    if (sparse) {
        dst[out_pos++] = 1u;
        dst[out_pos++] = uint8_t(used);
        for (uint32_t s = 0; s < 256u; ++s) {
            if (!len[s]) continue;
            dst[out_pos++] = uint8_t(s);
            dst[out_pos++] = len[s];
        }
    } else {
        dst[out_pos++] = 0u;
        for (uint32_t s = 0; s < 256u; s += 2u)
            dst[out_pos++] = uint8_t((len[s] & 0x0Fu) | ((len[s + 1u] & 0x0Fu) << 4));
    }
    return hdr_bytes + body_bytes;
}

NSE_BLZ_HD inline bool huff_build_lut(const uint8_t len[256], uint16_t* lut) {
    if (!lut) return false;
    uint32_t bl_count[kHuffMaxBits + 1u];
    for (uint32_t b = 0; b <= kHuffMaxBits; ++b) bl_count[b] = 0;
    uint32_t kraft = 0;
    uint32_t used = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        if (!len[s]) continue;
        if (len[s] > kHuffMaxBits) return false;
        ++bl_count[len[s]];
        kraft += (1u << (kHuffMaxBits - len[s]));
        ++used;
    }
    if (used < 2u || kraft != kHuffLutSize) return false;

    uint32_t next_code[kHuffMaxBits + 1u];
    next_code[0] = 0;
    uint32_t code_val = 0;
    for (uint32_t b = 1u; b <= kHuffMaxBits; ++b) {
        code_val = (code_val + bl_count[b - 1u]) << 1;
        next_code[b] = code_val;
    }

    for (uint32_t i = 0; i < kHuffLutSize; ++i) lut[i] = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        const uint32_t l = len[s];
        if (!l) continue;
        const uint32_t rev = bit_reverse(next_code[l]++, l);
        const uint16_t entry = uint16_t((s << 4) | l);
        const uint32_t step = 1u << l;
        for (uint32_t idx = rev; idx < kHuffLutSize; idx += step) lut[idx] = entry;
    }
    return true;
}

NSE_BLZ_HD inline bool huff_decompress_with_lut(const uint8_t* src, uint32_t src_size, uint8_t* dst,
                                                uint32_t out_len, const uint16_t* lut) {
    if (!src_size || !out_len || out_len > kPageSize || !lut) return false;
    uint32_t pos = 0;
    uint64_t bitbuf = 0;
    uint32_t bits = 0;
    for (uint32_t i = 0; i < out_len; ++i) {
#ifndef __CUDA_ARCH__
        if (bits < kHuffMaxBits) {
            if (pos + 6u <= src_size) {
                const uint64_t w = uint64_t(src[pos]) | (uint64_t(src[pos + 1u]) << 8) |
                                   (uint64_t(src[pos + 2u]) << 16) | (uint64_t(src[pos + 3u]) << 24) |
                                   (uint64_t(src[pos + 4u]) << 32) | (uint64_t(src[pos + 5u]) << 40);
                bitbuf |= w << bits;
                pos += 6u;
                bits += 48u;
            } else {
                while (bits < kHuffMaxBits && pos < src_size) {
                    bitbuf |= uint64_t(src[pos++]) << bits;
                    bits += 8u;
                }
            }
        }
#else
        while (bits < kHuffMaxBits && pos < src_size) {
            bitbuf |= uint64_t(src[pos++]) << bits;
            bits += 8u;
        }
#endif
        const uint16_t entry = lut[bitbuf & (kHuffLutSize - 1u)];
        const uint32_t l = entry & 0x0Fu;
        if (!l || bits < l) return false;
        dst[i] = uint8_t(entry >> 4);
        bitbuf >>= l;
        bits -= l;
    }
    return pos == src_size && bits < 8u && bitbuf == 0u;
}

NSE_BLZ_HD inline bool huff_decompress_with_lengths(const uint8_t* src, uint32_t src_size, uint8_t* dst,
                                                    uint32_t out_len, const uint8_t len[256], uint16_t* lut) {
    if (!src_size || !out_len || out_len > kPageSize || !lut) return false;
    if (!huff_build_lut(len, lut)) return false;
    return huff_decompress_with_lut(src, src_size, dst, out_len, lut);
}

NSE_BLZ_HD inline bool huff_parse_local_lengths(const uint8_t* src, uint32_t src_size,
                                                uint8_t len[256], uint32_t& hdr_bytes_out) {
    if (!src_size) return false;
    for (uint32_t s = 0; s < 256u; ++s) len[s] = 0;
    uint32_t pos = 0;
    const uint8_t mode = src[pos++];
    if (mode == 0u) {
        if (src_size - pos < 128u) return false;
        for (uint32_t s = 0; s < 256u; s += 2u) {
            const uint8_t b = src[pos++];
            len[s] = uint8_t(b & 0x0Fu);
            len[s + 1u] = uint8_t(b >> 4);
        }
    } else if (mode == 1u) {
        if (pos >= src_size) return false;
        const uint32_t count = src[pos++];
        if (count < 2u || count > 63u || src_size - pos < 2u * count) return false;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t sym = src[pos++];
            const uint8_t l = src[pos++];
            if (!l || l > kHuffMaxBits || len[sym]) return false;
            len[sym] = l;
        }
    } else {
        return false;
    }
    hdr_bytes_out = pos;
    return true;
}

NSE_BLZ_HD inline bool huff_decompress_stream_lut(const uint8_t* src, uint32_t src_size, uint8_t* dst,
                                                  uint32_t out_len, uint16_t* lut) {
    if (!src_size || !out_len || out_len > kPageSize || !lut) return false;
    uint8_t len[256];
    uint32_t pos = 0;
    if (!huff_parse_local_lengths(src, src_size, len, pos)) return false;
    return huff_decompress_with_lengths(src + pos, src_size - pos, dst, out_len, len, lut);
}

NSE_BLZ_HD inline bool huff_decompress_stream(const uint8_t* src, uint32_t src_size, uint8_t* dst,
                                              uint32_t out_len, uint16_t* lut_scratch = nullptr) {
    if (lut_scratch) return huff_decompress_stream_lut(src, src_size, dst, out_len, lut_scratch);
    uint16_t local_lut[kHuffLutSize];
    return huff_decompress_stream_lut(src, src_size, dst, out_len, local_lut);
}

// Endian-safe serialization of 400-byte Cross-Page Shared Static Huffman Model into Model::w[8][25].
// Layout (400 B exact):
//   [0..3]   magic   = 0x48534C42 ("BLSH")
//   [4]      version = 1
//   [5]      valid_mask (bit 0 = lit/direct, bit 1 = seq, bit 2 = off_lo)
//   [6..7]   reserved = 0
//   [8..11]  crc32 of bytes [16..399]
//   [12..15] reserved = 0
//   [16..143]  table 0 (lit/direct): 256 x 4-bit code lengths (128 B)
//   [144..271] table 1 (seq):        256 x 4-bit code lengths (128 B)
//   [272..399] table 2 (off_lo):     256 x 4-bit code lengths (128 B)
NSE_BLZ_HD inline void model_to_bytes_le(const Model& m, uint8_t raw[kModelBytes]) {
    uint32_t idx = 0;
    for (uint32_t b = 0; b < kBits; ++b) {
        for (uint32_t k = 0; k < kFeatures; ++k) {
            const uint16_t u = uint16_t(m.w[b][k]);
            raw[idx++] = uint8_t(u & 0xFFu);
            raw[idx++] = uint8_t((u >> 8) & 0xFFu);
        }
    }
}
inline void bytes_le_to_model(const uint8_t raw[kModelBytes], Model& m) {
    uint32_t idx = 0;
    for (uint32_t b = 0; b < kBits; ++b) {
        for (uint32_t k = 0; k < kFeatures; ++k) {
            const uint16_t u = uint16_t(raw[idx]) | (uint16_t(raw[idx + 1u]) << 8);
            m.w[b][k] = int16_t(u);
            idx += 2u;
        }
    }
}
inline Model pack_shared_huff_model(uint8_t valid_mask, const uint8_t len0[256],
                                    const uint8_t len1[256], const uint8_t len2[256]) {
    Model out{};
    if (!(valid_mask & 0x07u)) return out;
    uint8_t raw[kModelBytes] = {};
    const uint8_t* tables[3] = {len0, len1, len2};
    for (uint32_t t = 0; t < 3u; ++t) {
        if (!(valid_mask & (1u << t))) continue;
        const uint32_t base = 16u + t * 128u;
        for (uint32_t s = 0; s < 256u; s += 2u) {
            raw[base + (s >> 1)] = uint8_t((tables[t][s] & 0x0Fu) | ((tables[t][s + 1u] & 0x0Fu) << 4));
        }
    }
    const uint32_t table_crc = crc32(raw + 16u, 384u);
    raw[0] = uint8_t(kSharedHuffMagic & 0xFFu);
    raw[1] = uint8_t((kSharedHuffMagic >> 8) & 0xFFu);
    raw[2] = uint8_t((kSharedHuffMagic >> 16) & 0xFFu);
    raw[3] = uint8_t((kSharedHuffMagic >> 24) & 0xFFu);
    raw[4] = kSharedHuffVersion;
    raw[5] = uint8_t(valid_mask & 0x07u);
    raw[8] = uint8_t(table_crc & 0xFFu);
    raw[9] = uint8_t((table_crc >> 8) & 0xFFu);
    raw[10] = uint8_t((table_crc >> 16) & 0xFFu);
    raw[11] = uint8_t((table_crc >> 24) & 0xFFu);
    bytes_le_to_model(raw, out);
    return out;
}
NSE_BLZ_HD inline bool unpack_shared_huff_table(const Model* m, uint8_t stream_idx, uint8_t len[256]) {
    if (!m || stream_idx >= 3u) return false;
    uint8_t raw[kModelBytes];
    model_to_bytes_le(*m, raw);
    const uint32_t magic = uint32_t(raw[0]) | (uint32_t(raw[1]) << 8) |
                           (uint32_t(raw[2]) << 16) | (uint32_t(raw[3]) << 24);
    if (magic != kSharedHuffMagic || raw[4] != kSharedHuffVersion) return false;
    if ((raw[5] & ~uint8_t(0x07u)) != 0u || !(raw[5] & (1u << stream_idx))) return false;
    if (raw[6] || raw[7] || raw[12] || raw[13] || raw[14] || raw[15]) return false;
    const uint32_t stored_crc = uint32_t(raw[8]) | (uint32_t(raw[9]) << 8) |
                                (uint32_t(raw[10]) << 16) | (uint32_t(raw[11]) << 24);
    if (crc32(raw + 16u, 384u) != stored_crc) return false;
    const uint32_t base = 16u + uint32_t(stream_idx) * 128u;
    for (uint32_t s = 0; s < 256u; s += 2u) {
        const uint8_t b = raw[base + (s >> 1)];
        len[s] = uint8_t(b & 0x0Fu);
        len[s + 1u] = uint8_t(b >> 4);
    }
    return true;
}
// Fail-closed unpack + Kraft validation of all 3 shared Huffman tables.
inline bool unpack_shared_huff_all(const Model* m, uint8_t& valid_mask_out,
                                   uint32_t& crc_out, uint8_t len_out[3][256]) {
    if (!m) return false;
    uint8_t raw[kModelBytes];
    model_to_bytes_le(*m, raw);
    const uint32_t magic = uint32_t(raw[0]) | (uint32_t(raw[1]) << 8) |
                           (uint32_t(raw[2]) << 16) | (uint32_t(raw[3]) << 24);
    if (magic != kSharedHuffMagic || raw[4] != kSharedHuffVersion) return false;
    const uint8_t mask = raw[5];
    if (!mask || (mask & ~uint8_t(0x07u)) != 0u) return false;
    if (raw[6] || raw[7] || raw[12] || raw[13] || raw[14] || raw[15]) return false;
    const uint32_t stored_crc = uint32_t(raw[8]) | (uint32_t(raw[9]) << 8) |
                                (uint32_t(raw[10]) << 16) | (uint32_t(raw[11]) << 24);
    if (crc32(raw + 16u, 384u) != stored_crc) return false;
    for (uint32_t t = 0; t < 3u; ++t) {
        for (uint32_t s = 0; s < 256u; ++s) len_out[t][s] = 0u;
        if (!(mask & (1u << t))) continue;
        const uint32_t base = 16u + t * 128u;
        uint32_t kraft = 0;
        for (uint32_t s = 0; s < 256u; s += 2u) {
            const uint8_t b = raw[base + (s >> 1)];
            const uint8_t l0 = uint8_t(b & 0x0Fu);
            const uint8_t l1 = uint8_t(b >> 4);
            if (l0 > kHuffMaxBits || l1 > kHuffMaxBits) return false;
            len_out[t][s] = l0;
            len_out[t][s + 1u] = l1;
            if (l0) kraft += (kHuffLutSize >> l0);
            if (l1) kraft += (kHuffLutSize >> l1);
        }
        if (kraft != kHuffLutSize) return false;
    }
    valid_mask_out = mask;
    crc_out = stored_crc;
    return true;
}

inline uint32_t hash4(const uint8_t* p) {
    const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return ((v * 2654435761u) >> 22) & 1023u;
}
inline uint32_t hash3(const uint8_t* p) {
    const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    return ((v * 2654435761u) >> 22) & 1023u;
}
inline uint32_t best_match_at(const uint8_t* src, uint32_t n, uint32_t ip, uint16_t cand,
                              const uint16_t* chain, uint32_t max_chain, uint32_t& best_off) {
    constexpr uint32_t kMinMatch = 4u;
    constexpr uint16_t kEmpty = 0xFFFFu;
    uint32_t best_len = 0;
    best_off = 0;
    uint32_t steps = 0;
    while (cand != kEmpty && steps < max_chain) {
        const uint32_t ref = cand;
        if (src[ref] == src[ip] && src[ref + 1] == src[ip + 1] &&
            src[ref + 2] == src[ip + 2] && src[ref + 3] == src[ip + 3]) {
            uint32_t mlen = kMinMatch;
            while (ip + mlen < n && src[ref + mlen] == src[ip + mlen]) ++mlen;
            if (mlen > best_len) {
                best_len = mlen;
                best_off = ip - ref;
                if (ip + mlen == n) break;
            }
        }
        cand = chain[ref];
        ++steps;
    }
    return best_len;
}
inline uint32_t best_match_at3(const uint8_t* src, uint32_t n, uint32_t ip, uint16_t cand,
                               const uint16_t* chain, uint32_t max_chain, uint32_t& best_off) {
    constexpr uint32_t kMinMatch = 3u;
    constexpr uint16_t kEmpty = 0xFFFFu;
    uint32_t best_len = 0;
    best_off = 0;
    uint32_t steps = 0;
    while (cand != kEmpty && steps < max_chain) {
        const uint32_t ref = cand;
        if (src[ref] == src[ip] && src[ref + 1] == src[ip + 1] && src[ref + 2] == src[ip + 2]) {
            uint32_t mlen = kMinMatch;
            while (ip + mlen < n && src[ref + mlen] == src[ip + mlen]) ++mlen;
            if (mlen > best_len) {
                best_len = mlen;
                best_off = ip - ref;
                if (ip + mlen == n) break;
            }
        }
        cand = chain[ref];
        ++steps;
    }
    return best_len;
}

// Unified LZ4-style byte-oriented token stream with 8-way hash chain + 1-step lazy match.
inline uint32_t lz_compress_stream(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap) {
    if (!n || !cap) return 0;
    constexpr uint32_t kMinMatch = 4u;
    constexpr uint32_t kMaxChain = 8u;
    constexpr uint16_t kEmpty = 0xFFFFu;
    uint16_t head[1024];
    uint16_t chain[kPageSize];
    for (uint32_t i = 0; i < 1024u; ++i) head[i] = kEmpty;

    uint32_t out_pos = 0;
    uint32_t anchor = 0;
    uint32_t ip = 0;
    const uint32_t match_limit = n > kMinMatch ? n - kMinMatch : 0u;

    auto emit_ext = [&](uint32_t len) -> bool {
        while (len >= 255u) {
            if (out_pos >= cap) return false;
            dst[out_pos++] = 255u;
            len -= 255u;
        }
        if (out_pos >= cap) return false;
        dst[out_pos++] = uint8_t(len);
        return true;
    };

    while (ip < match_limit) {
        const uint32_t h = hash4(src + ip);
        const uint16_t cand = head[h];
        chain[ip] = cand;
        head[h] = uint16_t(ip);

        uint32_t best_off = 0;
        const uint32_t best_len = best_match_at(src, n, ip, cand, chain, kMaxChain, best_off);
        if (best_len < kMinMatch) {
            ++ip;
            continue;
        }
        if (ip + 1u < match_limit && ip + best_len < n) {
            uint32_t next_off = 0;
            const uint32_t h1 = hash4(src + ip + 1u);
            const uint32_t next_len = best_match_at(src, n, ip + 1u, head[h1], chain, kMaxChain, next_off);
            if (next_len >= best_len + 2u) {
                ++ip;
                continue;
            }
        }

        const uint32_t lit_len = ip - anchor;
        const uint32_t ml_code = best_len - kMinMatch;
        const uint8_t tok = uint8_t(((lit_len < 15u ? lit_len : 15u) << 4) | (ml_code < 15u ? ml_code : 15u));
        if (out_pos >= cap) return 0;
        dst[out_pos++] = tok;
        if (lit_len >= 15u && !emit_ext(lit_len - 15u)) return 0;
        if (lit_len > cap - out_pos) return 0;
        for (uint32_t i = 0; i < lit_len; ++i) dst[out_pos++] = src[anchor + i];
        if (2u > cap - out_pos) return 0;
        dst[out_pos++] = uint8_t(best_off & 0xFFu);
        dst[out_pos++] = uint8_t((best_off >> 8) & 0xFFu);
        if (ml_code >= 15u && !emit_ext(ml_code - 15u)) return 0;

        const uint32_t next_ip = ip + best_len;
        const uint32_t idx_end = next_ip < match_limit ? next_ip : match_limit;
        for (uint32_t k = ip + 1; k < idx_end; ++k) {
            const uint32_t kh = hash4(src + k);
            chain[k] = head[kh];
            head[kh] = uint16_t(k);
        }
        ip = next_ip;
        anchor = ip;
    }

    if (anchor < n) {
        const uint32_t lit_len = n - anchor;
        const uint8_t tok = uint8_t((lit_len < 15u ? lit_len : 15u) << 4);
        if (out_pos >= cap) return 0;
        dst[out_pos++] = tok;
        if (lit_len >= 15u && !emit_ext(lit_len - 15u)) return 0;
        if (lit_len > cap - out_pos) return 0;
        for (uint32_t i = 0; i < lit_len; ++i) dst[out_pos++] = src[anchor + i];
    }
    return out_pos;
}

// 3-stream split LZ77 encoder (min_match = 3): separates literals,
// skewed control stream (tokens + length extensions + 4-bit off_hi),
// and offset low bytes (off_lo) for independent 11-bit Canonical Huffman tables.
inline bool lz_compress_split3(const uint8_t* src, uint32_t n, uint8_t* lit_out, uint32_t& lit_out_len,
                               uint8_t* seq_out, uint32_t& seq_out_len,
                               uint8_t* off_out, uint32_t& off_out_len) {
    if (!n || n > kPageSize) return false;
    constexpr uint32_t kMinMatch = 3u;
    constexpr uint32_t kMaxChain = 8u;
    constexpr uint16_t kEmpty = 0xFFFFu;
    uint16_t head[1024];
    uint16_t chain[kPageSize];
    for (uint32_t i = 0; i < 1024u; ++i) head[i] = kEmpty;

    uint32_t lpos = 0;
    uint32_t spos = 0;
    uint32_t opos = 0;
    uint32_t anchor = 0;
    uint32_t ip = 0;
    const uint32_t match_limit = n > kMinMatch ? n - kMinMatch : 0u;

    auto emit_ext = [&](uint32_t len) -> bool {
        while (len >= 255u) {
            if (spos >= n) return false;
            seq_out[spos++] = 255u;
            len -= 255u;
        }
        if (spos >= n) return false;
        seq_out[spos++] = uint8_t(len);
        return true;
    };

    while (ip < match_limit) {
        const uint32_t h = hash3(src + ip);
        const uint16_t cand = head[h];
        chain[ip] = cand;
        head[h] = uint16_t(ip);

        uint32_t best_off = 0;
        const uint32_t best_len = best_match_at3(src, n, ip, cand, chain, kMaxChain, best_off);
        if (best_len < kMinMatch) {
            ++ip;
            continue;
        }
        if (ip + 1u < match_limit && ip + best_len < n) {
            uint32_t next_off = 0;
            const uint32_t h1 = hash3(src + ip + 1u);
            const uint32_t next_len = best_match_at3(src, n, ip + 1u, head[h1], chain, kMaxChain, next_off);
            if (next_len >= best_len + 2u) {
                ++ip;
                continue;
            }
        }

        const uint32_t lit_len = ip - anchor;
        const uint32_t ml_code = best_len - kMinMatch;
        const uint8_t tok = uint8_t(((lit_len < 15u ? lit_len : 15u) << 4) | (ml_code < 15u ? ml_code : 15u));
        if (spos >= n) return false;
        seq_out[spos++] = tok;
        if (lit_len >= 15u && !emit_ext(lit_len - 15u)) return false;
        if (lit_len > n - lpos) return false;
        for (uint32_t i = 0; i < lit_len; ++i) lit_out[lpos++] = src[anchor + i];
        if (spos >= n || opos >= n) return false;
        seq_out[spos++] = uint8_t((best_off >> 8) & 0xFFu);
        off_out[opos++] = uint8_t(best_off & 0xFFu);
        if (ml_code >= 15u && !emit_ext(ml_code - 15u)) return false;

        const uint32_t next_ip = ip + best_len;
        const uint32_t idx_end = next_ip < match_limit ? next_ip : match_limit;
        for (uint32_t k = ip + 1; k < idx_end; ++k) {
            const uint32_t kh = hash3(src + k);
            chain[k] = head[kh];
            head[kh] = uint16_t(k);
        }
        ip = next_ip;
        anchor = ip;
    }

    if (anchor < n) {
        const uint32_t lit_len = n - anchor;
        const uint8_t tok = uint8_t((lit_len < 15u ? lit_len : 15u) << 4);
        if (spos >= n) return false;
        seq_out[spos++] = tok;
        if (lit_len >= 15u && !emit_ext(lit_len - 15u)) return false;
        if (lit_len > n - lpos) return false;
        for (uint32_t i = 0; i < lit_len; ++i) lit_out[lpos++] = src[anchor + i];
    }
    if (!spos) return false;
    lit_out_len = lpos;
    seq_out_len = spos;
    off_out_len = opos;
    return true;
}

NSE_BLZ_HD inline bool lz_decompress_stream(const uint8_t* src, uint32_t src_size, uint8_t* dst, uint32_t n) {
    uint32_t pos = 0;
    uint32_t out_pos = 0;
    while (pos < src_size) {
        const uint8_t tok = src[pos++];
        uint32_t lit_len = tok >> 4;
        if (lit_len == 15u) {
            for (;;) {
                if (pos >= src_size) return false;
                const uint8_t b = src[pos++];
                if (b > n - out_pos || lit_len > n - out_pos - b) return false;
                lit_len += b;
                if (b != 255u) break;
            }
        }
        if (lit_len > src_size - pos || lit_len > n - out_pos) return false;
        for (uint32_t i = 0; i < lit_len; ++i) dst[out_pos++] = src[pos++];
        if (pos == src_size) {
            if ((tok & 0x0Fu) != 0u) return false;
            break;
        }
        if (src_size - pos < 2u) return false;
        const uint32_t offset = uint32_t(src[pos]) | (uint32_t(src[pos + 1]) << 8);
        pos += 2u;
        if (!offset || offset > out_pos) return false;
        uint32_t match_len = uint32_t(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (pos >= src_size) return false;
                const uint8_t b = src[pos++];
                if (b > n - out_pos || match_len > n - out_pos - b) return false;
                match_len += b;
                if (b != 255u) break;
            }
        }
        if (match_len > n - out_pos) return false;
        for (uint32_t i = 0; i < match_len; ++i) {
            dst[out_pos] = dst[out_pos - offset];
            ++out_pos;
        }
    }
    return pos == src_size && out_pos == n;
}

NSE_BLZ_HD inline bool lz_decompress_split(const uint8_t* lit, uint32_t lit_size,
                                           const uint8_t* seq, uint32_t seq_size,
                                           uint8_t* dst, uint32_t n) {
    uint32_t lpos = 0;
    uint32_t spos = 0;
    uint32_t out_pos = 0;
    while (spos < seq_size) {
        const uint8_t tok = seq[spos++];
        uint32_t lit_len = tok >> 4;
        if (lit_len == 15u) {
            for (;;) {
                if (spos >= seq_size) return false;
                const uint8_t b = seq[spos++];
                if (b > n - out_pos || lit_len > n - out_pos - b) return false;
                lit_len += b;
                if (b != 255u) break;
            }
        }
        if (lit_len > lit_size - lpos || lit_len > n - out_pos) return false;
        for (uint32_t i = 0; i < lit_len; ++i) dst[out_pos++] = lit[lpos++];
        if (spos == seq_size) {
            if ((tok & 0x0Fu) != 0u) return false;
            break;
        }
        if (seq_size - spos < 2u) return false;
        const uint32_t offset = uint32_t(seq[spos]) | (uint32_t(seq[spos + 1]) << 8);
        spos += 2u;
        if (!offset || offset > out_pos) return false;
        uint32_t match_len = uint32_t(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (spos >= seq_size) return false;
                const uint8_t b = seq[spos++];
                if (b > n - out_pos || match_len > n - out_pos - b) return false;
                match_len += b;
                if (b != 255u) break;
            }
        }
        if (match_len > n - out_pos) return false;
        for (uint32_t i = 0; i < match_len; ++i) {
            dst[out_pos] = dst[out_pos - offset];
            ++out_pos;
        }
    }
    return spos == seq_size && lpos == lit_size && out_pos == n;
}

NSE_BLZ_HD inline bool lz_decompress_split3(const uint8_t* lit, uint32_t lit_size,
                                            const uint8_t* seq, uint32_t seq_size,
                                            const uint8_t* off_lo, uint32_t off_size,
                                            uint8_t* dst, uint32_t n) {
    uint32_t lpos = 0;
    uint32_t spos = 0;
    uint32_t opos = 0;
    uint32_t out_pos = 0;
    while (spos < seq_size) {
        const uint8_t tok = seq[spos++];
        uint32_t lit_len = tok >> 4;
        if (lit_len == 15u) {
            for (;;) {
                if (spos >= seq_size) return false;
                const uint8_t b = seq[spos++];
                if (b > n - out_pos || lit_len > n - out_pos - b) return false;
                lit_len += b;
                if (b != 255u) break;
            }
        }
        if (lit_len > lit_size - lpos || lit_len > n - out_pos) return false;
        for (uint32_t i = 0; i < lit_len; ++i) dst[out_pos++] = lit[lpos++];
        if (spos == seq_size) {
            if ((tok & 0x0Fu) != 0u) return false;
            break;
        }
        if (spos >= seq_size || opos >= off_size) return false;
        const uint32_t offset = uint32_t(off_lo[opos++]) | (uint32_t(seq[spos++]) << 8);
        if (!offset || offset > out_pos) return false;
        uint32_t match_len = uint32_t(tok & 0x0Fu) + 3u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (spos >= seq_size) return false;
                const uint8_t b = seq[spos++];
                if (b > n - out_pos || match_len > n - out_pos - b) return false;
                match_len += b;
                if (b != 255u) break;
            }
        }
        if (match_len > n - out_pos) return false;
        for (uint32_t i = 0; i < match_len; ++i) {
            dst[out_pos] = dst[out_pos - offset];
            ++out_pos;
        }
    }
    return spos == seq_size && lpos == lit_size && opos == off_size && out_pos == n;
}
} // namespace block_lz_detail

// Caller-provided 12 KiB decode scratch (4 KiB LUT + 8 KiB proven staging pool).
// Eliminates the 16 KiB per-thread stack spill on GPU (__shared__ placement) and
// amortizes stack/scratch setup across pages in PageFused GEMM on CPU.
struct BlockLzDecodeScratch {
    uint16_t huff_lut[block_lz_detail::kHuffLutSize];
    uint8_t stage[2u * kPageSize];
};
static_assert(sizeof(BlockLzDecodeScratch) == 12288u, "12 KiB decode scratch layout");

// Phase B.8: Pre-built 12 KiB host-side LUT cache for Cross-Page Shared Static Huffman Models.
// Built once per PreparedDispatch (or caller-scoped batch) to eliminate per-page
// unpack_shared_huff_table + crc32(384 B) + 2048-entry huff_build_lut on hot PageFused paths.
struct SharedHuffLutCache {
    uint16_t lut[3][block_lz_detail::kHuffLutSize];
    const Model* model = nullptr;
    uint32_t model_crc = 0;
    uint8_t valid_mask = 0;
    bool ready = false;
};

inline bool build_shared_huff_lut_cache(const Model* m, SharedHuffLutCache& out) {
    out.model = nullptr;
    out.model_crc = 0;
    out.valid_mask = 0;
    out.ready = false;
    if (!m) return false;
    uint8_t mask = 0;
    for (uint8_t t = 0; t < 3u; ++t) {
        uint8_t len[256];
        if (block_lz_detail::unpack_shared_huff_table(m, t, len)) {
            if (!block_lz_detail::huff_build_lut(len, out.lut[t])) return false;
            mask |= uint8_t(1u << t);
        }
    }
    if (!mask) return false;
    out.model = m;
    out.model_crc = uint32_t(uint16_t(m->w[0][4])) | (uint32_t(uint16_t(m->w[0][5])) << 16);
    out.valid_mask = mask;
    out.ready = true;
    return true;
}

namespace block_lz_detail {
NSE_BLZ_HD inline const uint16_t* match_shared_lut(const SharedHuffLutCache* c, const Model* m, uint8_t stream_idx) {
    if (!c || !c->ready || !m || stream_idx >= 3u) return nullptr;
    if (c->model != m || !(c->valid_mask & (1u << stream_idx))) return nullptr;
    const uint32_t hdr_crc = uint32_t(uint16_t(m->w[0][4])) | (uint32_t(uint16_t(m->w[0][5])) << 16);
    return hdr_crc == c->model_crc ? c->lut[stream_idx] : nullptr;
}
} // namespace block_lz_detail

// Encodes a 1..4096 byte page using the smallest of:
//   (a) Direct 11-bit Canonical Huffman (per-page or shared Model table 0) on Identity/Delta transforms,
//   (b) 9 bijective transforms + lazy LZ77,
//   (c) 9 bijective transforms + lazy LZ77 + unified 11-bit Canonical Huffman,
//   (d) 9 bijective transforms + 3-stream split lazy LZ77 (min_match=3, independent
//       Literal / Sequence+OffHi / OffLo per-page or shared Model Canonical Huffman tables).
// Guarantees encoded size < n when mode == kNeural, otherwise falls back to kRaw.
inline PageMeta encode_block_lz(const uint8_t* in, uint32_t n, uint8_t* out,
                                const Model* shared_model = nullptr) {
    PageMeta meta{n, kRaw, crc32(in, n)};
    if (n <= 2u) {
        raw_copy(in, out, n, meta);
        return meta;
    }
    uint8_t shared_len[3][256] = {};
    bool has_shared[3] = {false, false, false};
    if (shared_model) {
        for (uint8_t s = 0; s < 3u; ++s)
            has_shared[s] = block_lz_detail::unpack_shared_huff_table(shared_model, s, shared_len[s]);
    }

    uint8_t transformed[kPageSize];
    uint8_t lz_buf[kPageSize];
    uint8_t huff_buf[kPageSize];
    uint8_t lit_buf[kPageSize];
    uint8_t seq_buf[kPageSize];
    uint8_t off_buf[kPageSize];
    uint8_t lit_hbuf[kPageSize];
    uint8_t seq_hbuf[kPageSize];
    uint8_t off_hbuf[kPageSize];
    uint8_t alt_hbuf[kPageSize];
    uint32_t best_size = n;

    for (uint8_t tid = 0; tid < kBlockTransformCount; ++tid) {
        if ((tid == kBlockTransformShuffle2 || tid == kBlockTransformShuffle2Delta) && n < 4u) continue;
        if ((tid == kBlockTransformShuffle4 || tid == kBlockTransformShuffle4Delta) && n < 8u) continue;
        if ((tid == kBlockTransformShuffle8 || tid == kBlockTransformShuffle8Delta ||
             tid == kBlockTransformZigZagBitplane8) && n < 16u) continue;
        const uint8_t* src = in;
        if (tid != kBlockTransformIdentity) {
            block_lz_detail::apply_transform(tid, in, transformed, n);
            src = transformed;
        }
        // 1) Direct Canonical Huffman (per-page or shared Table 0) on raw/delta-transformed bytes.
        if (n >= 16u && best_size > 2u &&
            (tid == kBlockTransformIdentity || tid >= kBlockTransformDelta1)) {
            const uint32_t hsz = block_lz_detail::huff_compress_stream(src, n, huff_buf, best_size - 2u);
            if (hsz && hsz + 1u < best_size) {
                out[0] = uint8_t(kBlockFlagHuffman | kBlockFlagNoLz | tid);
                for (uint32_t i = 0; i < hsz; ++i) out[1u + i] = huff_buf[i];
                best_size = hsz + 1u;
            }
            if (has_shared[0] && best_size > 2u) {
                const uint32_t shsz = block_lz_detail::huff_compress_with_lengths(src, n, huff_buf, best_size - 2u, shared_len[0]);
                if (shsz && shsz + 1u < best_size) {
                    out[0] = uint8_t(kBlockFlagHuffman | kBlockFlagNoLz | kBlockFlagSplitLz | tid);
                    for (uint32_t i = 0; i < shsz; ++i) out[1u + i] = huff_buf[i];
                    best_size = shsz + 1u;
                }
            }
        }
        // 2) Unified LZ77 and LZ77 + Canonical Huffman.
        const uint32_t lz_sz = block_lz_detail::lz_compress_stream(src, n, lz_buf, n - 1u);
        if (lz_sz) {
            if (lz_sz + 1u < best_size) {
                out[0] = tid;
                for (uint32_t i = 0; i < lz_sz; ++i) out[1u + i] = lz_buf[i];
                best_size = lz_sz + 1u;
            }
            if (lz_sz >= 32u && best_size > 4u) {
                const uint32_t hsz = block_lz_detail::huff_compress_stream(lz_buf, lz_sz, huff_buf, best_size - 4u);
                if (hsz && hsz + 3u < best_size) {
                    out[0] = uint8_t(kBlockFlagHuffman | tid);
                    out[1] = uint8_t(lz_sz & 0xFFu);
                    out[2] = uint8_t((lz_sz >> 8) & 0xFFu);
                    for (uint32_t i = 0; i < hsz; ++i) out[3u + i] = huff_buf[i];
                    best_size = hsz + 3u;
                }
            }
        }
        // 3) 3-stream split LZ77 (min_match=3) + per-page OR shared Model Canonical Huffman.
        uint32_t lit_len = 0, seq_len = 0, off_len = 0;
        if (n >= 64u && best_size > 13u &&
            block_lz_detail::lz_compress_split3(src, n, lit_buf, lit_len, seq_buf, seq_len, off_buf, off_len) &&
            lit_len + seq_len + off_len <= 2u * kPageSize) {
            uint8_t sub_flags = 0x04u;
            const uint8_t* lit_src = lit_buf;
            uint32_t lit_csz = lit_len;
            if (lit_len >= 16u) {
                const uint32_t lh = block_lz_detail::huff_compress_stream(lit_buf, lit_len, lit_hbuf, lit_len - 1u);
                if (lh && lh < lit_csz) {
                    sub_flags |= 0x01u;
                    lit_src = lit_hbuf;
                    lit_csz = lh;
                }
            }
            if (lit_len >= 1u && has_shared[0] && lit_csz > 1u) {
                const uint32_t lsh = block_lz_detail::huff_compress_with_lengths(lit_buf, lit_len, alt_hbuf, lit_csz - 1u, shared_len[0]);
                if (lsh && lsh < lit_csz) {
                    sub_flags = uint8_t((sub_flags & ~uint8_t(0x01u)) | 0x10u);
                    for (uint32_t i = 0; i < lsh; ++i) lit_hbuf[i] = alt_hbuf[i];
                    lit_src = lit_hbuf;
                    lit_csz = lsh;
                }
            }

            const uint8_t* seq_src = seq_buf;
            uint32_t seq_csz = seq_len;
            if (seq_len >= 16u) {
                const uint32_t sh = block_lz_detail::huff_compress_stream(seq_buf, seq_len, seq_hbuf, seq_len - 1u);
                if (sh && sh < seq_csz) {
                    sub_flags |= 0x02u;
                    seq_src = seq_hbuf;
                    seq_csz = sh;
                }
            }
            if (seq_len >= 1u && has_shared[1] && seq_csz > 1u) {
                const uint32_t ssh = block_lz_detail::huff_compress_with_lengths(seq_buf, seq_len, alt_hbuf, seq_csz - 1u, shared_len[1]);
                if (ssh && ssh < seq_csz) {
                    sub_flags = uint8_t((sub_flags & ~uint8_t(0x02u)) | 0x20u);
                    for (uint32_t i = 0; i < ssh; ++i) seq_hbuf[i] = alt_hbuf[i];
                    seq_src = seq_hbuf;
                    seq_csz = ssh;
                }
            }

            const uint8_t* off_src = off_buf;
            uint32_t off_csz = off_len;
            if (off_len >= 16u) {
                const uint32_t oh = block_lz_detail::huff_compress_stream(off_buf, off_len, off_hbuf, off_len - 1u);
                if (oh && oh < off_csz) {
                    sub_flags |= 0x08u;
                    off_src = off_hbuf;
                    off_csz = oh;
                }
            }
            if (off_len >= 1u && has_shared[2] && off_csz > 1u) {
                const uint32_t osh = block_lz_detail::huff_compress_with_lengths(off_buf, off_len, alt_hbuf, off_csz - 1u, shared_len[2]);
                if (osh && osh < off_csz) {
                    sub_flags = uint8_t((sub_flags & ~uint8_t(0x08u)) | 0x40u);
                    for (uint32_t i = 0; i < osh; ++i) off_hbuf[i] = alt_hbuf[i];
                    off_src = off_hbuf;
                    off_csz = osh;
                }
            }

            const uint32_t total = 12u + lit_csz + seq_csz + off_csz;
            if ((sub_flags & 0x7Bu) && total < best_size) {
                out[0] = uint8_t(kBlockFlagHuffman | kBlockFlagSplitLz | tid);
                out[1] = sub_flags;
                out[2] = uint8_t(lit_len & 0xFFu);
                out[3] = uint8_t((lit_len >> 8) & 0xFFu);
                out[4] = uint8_t(lit_csz & 0xFFu);
                out[5] = uint8_t((lit_csz >> 8) & 0xFFu);
                out[6] = uint8_t(seq_len & 0xFFu);
                out[7] = uint8_t((seq_len >> 8) & 0xFFu);
                out[8] = uint8_t(seq_csz & 0xFFu);
                out[9] = uint8_t((seq_csz >> 8) & 0xFFu);
                out[10] = uint8_t(off_len & 0xFFu);
                out[11] = uint8_t((off_len >> 8) & 0xFFu);
                for (uint32_t i = 0; i < lit_csz; ++i) out[12u + i] = lit_src[i];
                for (uint32_t i = 0; i < seq_csz; ++i) out[12u + lit_csz + i] = seq_src[i];
                for (uint32_t i = 0; i < off_csz; ++i) out[12u + lit_csz + seq_csz + i] = off_src[i];
                best_size = total;
            }
        }
    }
    if (best_size < n) {
        meta.size = best_size;
        meta.mode = kNeural;
        return meta;
    }
    raw_copy(in, out, n, meta);
    return meta;
}

struct SharedHuffTrainStats {
    uint32_t freq[3][256] = {};
    uint64_t total[3] = {};
    uint8_t valid_mask = 0;
};

namespace block_lz_detail {
inline bool eval_shared_huff_bits(const SharedHuffTrainStats& stats, uint8_t cand_mask,
                                  const uint8_t cand_len[3][256], uint64_t& bits_out) {
    uint64_t bits = 0;
    for (uint32_t t = 0; t < 3u; ++t) {
        if (!stats.total[t]) continue;
        if (!(cand_mask & (1u << t))) {
            bits += stats.total[t] * 8ull;
            continue;
        }
        uint64_t missing = 0;
        for (uint32_t s = 0; s < 256u; ++s) {
            const uint32_t f = stats.freq[t][s];
            if (!f) continue;
            const uint8_t l = cand_len[t][s];
            if (l == 0u) missing += f;
            else bits += uint64_t(f) * uint64_t(l);
        }
        if (missing) {
            if (missing * 100ull > stats.total[t]) return false;
            bits += missing * 16ull;
        }
    }
    bits_out = bits;
    return true;
}
} // namespace block_lz_detail

// Trains a 400-byte Cross-Page Shared Static Huffman Model across up to 16 sampled pages.
// Populates Model::w[8][25] with 3 nibble-packed 11-bit canonical tables (lit/direct, seq, off_lo).
// Uses half-octave log-quantized frequencies (Phase B.7) for edit-invariant canonical lengths.
// Returns an all-zero Model if fewer than 2 pages exist.
inline Model train_block_lz_shared_model_with_stats(const uint8_t* data, uint64_t logical_bytes,
                                                    SharedHuffTrainStats* stats_out) {
    Model empty{};
    if (stats_out) *stats_out = SharedHuffTrainStats{};
    if (!data || logical_bytes <= kPageSize) return empty;
    const uint64_t page_count = logical_bytes / kPageSize + (logical_bytes % kPageSize != 0u);
    if (page_count < 2u) return empty;

    uint32_t freq_lit[256] = {};
    uint32_t freq_seq[256] = {};
    uint32_t freq_off[256] = {};
    uint8_t coded[kPageSize];
    uint8_t transformed[kPageSize];
    uint8_t lit_buf[kPageSize];
    uint8_t seq_buf[kPageSize];
    uint8_t off_buf[kPageSize];

    const uint64_t max_samples = 16u;
    const uint64_t samples = page_count < max_samples ? page_count : max_samples;
    for (uint64_t si = 0; si < samples; ++si) {
        const uint64_t p = (samples == page_count) ? si : ((si * page_count) / samples);
        const uint64_t at = p * kPageSize;
        const uint32_t n = uint32_t((logical_bytes - at) < kPageSize ? (logical_bytes - at) : kPageSize);
        if (n < 64u) continue;
        const PageMeta m = encode_block_lz(data + at, n, coded, nullptr);
        if (m.mode != kNeural) continue;
        const uint8_t hdr = coded[0];
        const uint8_t tid = uint8_t(hdr & kBlockTransformMask);
        const uint8_t* src = data + at;
        if (tid != kBlockTransformIdentity) {
            block_lz_detail::apply_transform(tid, data + at, transformed, n);
            src = transformed;
        }
        if ((hdr & kBlockFlagNoLz) != 0u) {
            for (uint32_t i = 0; i < n; ++i) ++freq_lit[src[i]];
        } else {
            uint32_t ll = 0, sl = 0, ol = 0;
            if (block_lz_detail::lz_compress_split3(src, n, lit_buf, ll, seq_buf, sl, off_buf, ol)) {
                for (uint32_t i = 0; i < ll; ++i) ++freq_lit[lit_buf[i]];
                for (uint32_t i = 0; i < sl; ++i) ++freq_seq[seq_buf[i]];
                for (uint32_t i = 0; i < ol; ++i) ++freq_off[off_buf[i]];
            }
        }
    }

    if (stats_out) {
        for (uint32_t s = 0; s < 256u; ++s) {
            stats_out->freq[0][s] = freq_lit[s]; stats_out->total[0] += freq_lit[s];
            stats_out->freq[1][s] = freq_seq[s]; stats_out->total[1] += freq_seq[s];
            stats_out->freq[2][s] = freq_off[s]; stats_out->total[2] += freq_off[s];
        }
    }
    uint32_t q_lit[256], q_seq[256], q_off[256];
    block_lz_detail::stabilize_shared_huff_freq(freq_lit, q_lit);
    block_lz_detail::stabilize_shared_huff_freq(freq_seq, q_seq);
    block_lz_detail::stabilize_shared_huff_freq(freq_off, q_off);

    uint8_t len0[256] = {}, len1[256] = {}, len2[256] = {};
    uint32_t u0 = 0, u1 = 0, u2 = 0;
    uint8_t valid_mask = 0;
    if (block_lz_detail::huff_build_lengths(q_lit, len0, u0)) valid_mask |= 0x01u;
    if (block_lz_detail::huff_build_lengths(q_seq, len1, u1)) valid_mask |= 0x02u;
    if (block_lz_detail::huff_build_lengths(q_off, len2, u2)) valid_mask |= 0x04u;
    if (stats_out) stats_out->valid_mask = valid_mask;
    return block_lz_detail::pack_shared_huff_model(valid_mask, len0, len1, len2);
}

inline Model train_block_lz_shared_model(const uint8_t* data, uint64_t logical_bytes) {
    return train_block_lz_shared_model_with_stats(data, logical_bytes, nullptr);
}

inline uint32_t score_block_lz(const uint8_t* in, uint32_t n, const Model* shared_model = nullptr) {
    uint8_t out[kPageSize];
    return encode_block_lz(in, n, out, shared_model).size;
}

NSE_BLZ_HD inline bool decode_block_lz_body_scratch(const uint8_t* in, PageMeta meta, uint8_t* out, uint32_t n,
                                                    uint16_t* lut_scratch, uint8_t* stage_8k,
                                                    const Model* shared_model = nullptr,
                                                    const SharedHuffLutCache* shared_lut = nullptr) {
    if (!n || n > kPageSize || !out || !lut_scratch || !stage_8k || meta.size > n || (meta.size && !in)) return false;
    if (meta.mode == kRaw) {
        if (meta.size != n) return false;
        for (uint32_t i = 0; i < n; ++i) out[i] = in[i];
        return true;
    }
    if (meta.mode != kNeural || meta.size < 2u || meta.size >= n) return false;
    const uint8_t hdr = in[0];
    const bool use_huff = (hdr & kBlockFlagHuffman) != 0u;
    const bool no_lz = (hdr & kBlockFlagNoLz) != 0u;
    const bool split_lz = (hdr & kBlockFlagSplitLz) != 0u;
    const uint8_t tid = uint8_t(hdr & kBlockTransformMask);
    if (tid >= kBlockTransformCount || (!use_huff && (no_lz || split_lz))) return false;

    if (!use_huff) {
        if (tid == kBlockTransformIdentity)
            return block_lz_detail::lz_decompress_stream(in + 1, meta.size - 1u, out, n);
        if (!block_lz_detail::lz_decompress_stream(in + 1, meta.size - 1u, stage_8k, n)) return false;
        block_lz_detail::invert_transform(tid, stage_8k, out, n);
        return true;
    }

    if (no_lz && split_lz) {
        // Shared-model Direct Canonical Huffman (0 B per-page header, Table 0).
        const uint16_t* lut_ptr = block_lz_detail::match_shared_lut(shared_lut, shared_model, 0u);
        if (!lut_ptr) {
            uint8_t slen[256];
            if (!block_lz_detail::unpack_shared_huff_table(shared_model, 0u, slen)) return false;
            if (!block_lz_detail::huff_build_lut(slen, lut_scratch)) return false;
            lut_ptr = lut_scratch;
        }
        if (tid == kBlockTransformIdentity)
            return block_lz_detail::huff_decompress_with_lut(in + 1, meta.size - 1u, out, n, lut_ptr);
        if (!block_lz_detail::huff_decompress_with_lut(in + 1, meta.size - 1u, stage_8k, n, lut_ptr))
            return false;
        block_lz_detail::invert_transform(tid, stage_8k, out, n);
        return true;
    }

    if (no_lz) {
        if (tid == kBlockTransformIdentity)
            return block_lz_detail::huff_decompress_stream_lut(in + 1, meta.size - 1u, out, n, lut_scratch);
        if (!block_lz_detail::huff_decompress_stream_lut(in + 1, meta.size - 1u, stage_8k, n, lut_scratch)) return false;
        block_lz_detail::invert_transform(tid, stage_8k, out, n);
        return true;
    }

    if (split_lz) {
        if (meta.size < 9u) return false;
        const uint8_t sub_flags = in[1];
        if ((sub_flags & 0x04u) != 0u) {
            // 3-stream split mode (min_match = 3): lit + seq(tok,ext,off_hi) + off_lo
            if (meta.size < 13u || (sub_flags & 0x80u) != 0u || (sub_flags & 0x7Bu) == 0u) return false;
            const bool lit_huff = (sub_flags & 0x01u) != 0u;
            const bool seq_huff = (sub_flags & 0x02u) != 0u;
            const bool off_huff = (sub_flags & 0x08u) != 0u;
            const bool lit_shuf = (sub_flags & 0x10u) != 0u;
            const bool seq_shuf = (sub_flags & 0x20u) != 0u;
            const bool off_shuf = (sub_flags & 0x40u) != 0u;
            if ((lit_huff && lit_shuf) || (seq_huff && seq_shuf) || (off_huff && off_shuf)) return false;

            const uint32_t lit_ulen = uint32_t(in[2]) | (uint32_t(in[3]) << 8);
            const uint32_t lit_clen = uint32_t(in[4]) | (uint32_t(in[5]) << 8);
            const uint32_t seq_ulen = uint32_t(in[6]) | (uint32_t(in[7]) << 8);
            const uint32_t seq_clen = uint32_t(in[8]) | (uint32_t(in[9]) << 8);
            const uint32_t off_ulen = uint32_t(in[10]) | (uint32_t(in[11]) << 8);
            if (lit_ulen > n || !seq_ulen || seq_ulen > n || off_ulen > n) return false;
            if (lit_ulen + seq_ulen + off_ulen > 2u * kPageSize) return false;
            if (lit_clen > meta.size - 12u || seq_clen > meta.size - 12u - lit_clen) return false;
            const uint32_t off_clen = meta.size - 12u - lit_clen - seq_clen;

            uint8_t* lit_tmp = stage_8k;
            uint8_t* seq_tmp = stage_8k + lit_ulen;
            uint8_t* off_tmp = seq_tmp + seq_ulen;

            const uint8_t* lit_ptr = in + 12u;
            if (lit_huff) {
                if (!lit_ulen || !lit_clen) return false;
                if (!block_lz_detail::huff_decompress_stream_lut(lit_ptr, lit_clen, lit_tmp, lit_ulen, lut_scratch))
                    return false;
                lit_ptr = lit_tmp;
            } else if (lit_shuf) {
                if (!lit_ulen || !lit_clen) return false;
                const uint16_t* lut_ptr = block_lz_detail::match_shared_lut(shared_lut, shared_model, 0u);
                if (!lut_ptr) {
                    uint8_t slen[256];
                    if (!block_lz_detail::unpack_shared_huff_table(shared_model, 0u, slen)) return false;
                    if (!block_lz_detail::huff_build_lut(slen, lut_scratch)) return false;
                    lut_ptr = lut_scratch;
                }
                if (!block_lz_detail::huff_decompress_with_lut(lit_ptr, lit_clen, lit_tmp, lit_ulen, lut_ptr))
                    return false;
                lit_ptr = lit_tmp;
            } else if (lit_clen != lit_ulen) {
                return false;
            }

            const uint8_t* seq_ptr = in + 12u + lit_clen;
            if (seq_huff) {
                if (!seq_clen) return false;
                if (!block_lz_detail::huff_decompress_stream_lut(seq_ptr, seq_clen, seq_tmp, seq_ulen, lut_scratch))
                    return false;
                seq_ptr = seq_tmp;
            } else if (seq_shuf) {
                if (!seq_clen) return false;
                const uint16_t* lut_ptr = block_lz_detail::match_shared_lut(shared_lut, shared_model, 1u);
                if (!lut_ptr) {
                    uint8_t slen[256];
                    if (!block_lz_detail::unpack_shared_huff_table(shared_model, 1u, slen)) return false;
                    if (!block_lz_detail::huff_build_lut(slen, lut_scratch)) return false;
                    lut_ptr = lut_scratch;
                }
                if (!block_lz_detail::huff_decompress_with_lut(seq_ptr, seq_clen, seq_tmp, seq_ulen, lut_ptr))
                    return false;
                seq_ptr = seq_tmp;
            } else if (seq_clen != seq_ulen) {
                return false;
            }

            const uint8_t* off_ptr = in + 12u + lit_clen + seq_clen;
            if (off_huff) {
                if (!off_ulen || !off_clen) return false;
                if (!block_lz_detail::huff_decompress_stream_lut(off_ptr, off_clen, off_tmp, off_ulen, lut_scratch))
                    return false;
                off_ptr = off_tmp;
            } else if (off_shuf) {
                if (!off_ulen || !off_clen) return false;
                const uint16_t* lut_ptr = block_lz_detail::match_shared_lut(shared_lut, shared_model, 2u);
                if (!lut_ptr) {
                    uint8_t slen[256];
                    if (!block_lz_detail::unpack_shared_huff_table(shared_model, 2u, slen)) return false;
                    if (!block_lz_detail::huff_build_lut(slen, lut_scratch)) return false;
                    lut_ptr = lut_scratch;
                }
                if (!block_lz_detail::huff_decompress_with_lut(off_ptr, off_clen, off_tmp, off_ulen, lut_ptr))
                    return false;
                off_ptr = off_tmp;
            } else if (off_clen != off_ulen) {
                return false;
            }

            if (!block_lz_detail::lz_decompress_split3(lit_ptr, lit_ulen, seq_ptr, seq_ulen, off_ptr, off_ulen, out, n))
                return false;
            if (tid != kBlockTransformIdentity) {
                for (uint32_t i = 0; i < n; ++i) stage_8k[i] = out[i];
                block_lz_detail::invert_transform(tid, stage_8k, out, n);
            }
            return true;
        }
        // Legacy 2-stream split mode (Cycle 4A backward compatibility).
        if ((sub_flags & ~uint8_t(0x03u)) != 0u || sub_flags == 0u) return false;
        const bool lit_huff = (sub_flags & 0x01u) != 0u;
        const bool seq_huff = (sub_flags & 0x02u) != 0u;
        const uint32_t lit_ulen = uint32_t(in[2]) | (uint32_t(in[3]) << 8);
        const uint32_t lit_clen = uint32_t(in[4]) | (uint32_t(in[5]) << 8);
        const uint32_t seq_ulen = uint32_t(in[6]) | (uint32_t(in[7]) << 8);
        if (lit_ulen > n || !seq_ulen || seq_ulen > n) return false;
        if (lit_clen > meta.size - 8u) return false;
        const uint32_t seq_clen = meta.size - 8u - lit_clen;
        if (!seq_clen) return false;

        uint8_t* lit_tmp = stage_8k;
        uint8_t* seq_tmp = stage_8k + lit_ulen;
        const uint8_t* lit_ptr = in + 8u;
        if (lit_huff) {
            if (!lit_ulen || !lit_clen) return false;
            if (!block_lz_detail::huff_decompress_stream_lut(in + 8u, lit_clen, lit_tmp, lit_ulen, lut_scratch))
                return false;
            lit_ptr = lit_tmp;
        } else if (lit_clen != lit_ulen) {
            return false;
        }

        const uint8_t* seq_ptr = in + 8u + lit_clen;
        if (seq_huff) {
            if (!seq_clen) return false;
            if (!block_lz_detail::huff_decompress_stream_lut(seq_ptr, seq_clen, seq_tmp, seq_ulen, lut_scratch))
                return false;
            seq_ptr = seq_tmp;
        } else if (seq_clen != seq_ulen) {
            return false;
        }

        if (!block_lz_detail::lz_decompress_split(lit_ptr, lit_ulen, seq_ptr, seq_ulen, out, n)) return false;
        if (tid != kBlockTransformIdentity) {
            for (uint32_t i = 0; i < n; ++i) stage_8k[i] = out[i];
            block_lz_detail::invert_transform(tid, stage_8k, out, n);
        }
        return true;
    }

    if (meta.size < 4u) return false;
    const uint32_t lz_len = uint32_t(in[1]) | (uint32_t(in[2]) << 8);
    if (!lz_len || lz_len >= n) return false;
    if (!block_lz_detail::huff_decompress_stream_lut(in + 3, meta.size - 3u, stage_8k, lz_len, lut_scratch))
        return false;
    if (!block_lz_detail::lz_decompress_stream(stage_8k, lz_len, out, n)) return false;
    if (tid != kBlockTransformIdentity) {
        for (uint32_t i = 0; i < n; ++i) stage_8k[i] = out[i];
        block_lz_detail::invert_transform(tid, stage_8k, out, n);
    }
    return true;
}

NSE_BLZ_HD inline bool decode_block_lz_body(const uint8_t* in, PageMeta meta, uint8_t* out, uint32_t n,
                                            BlockLzDecodeScratch* scratch, const Model* shared_model = nullptr,
                                            const SharedHuffLutCache* shared_lut = nullptr) {
    if (scratch)
        return decode_block_lz_body_scratch(in, meta, out, n, scratch->huff_lut, scratch->stage, shared_model, shared_lut);
    BlockLzDecodeScratch local_scratch;
    return decode_block_lz_body_scratch(in, meta, out, n, local_scratch.huff_lut, local_scratch.stage, shared_model, shared_lut);
}

NSE_BLZ_HD inline bool decode_block_lz_body(const uint8_t* in, PageMeta meta, uint8_t* out, uint32_t n,
                                            uint16_t* lut_scratch = nullptr, const Model* shared_model = nullptr,
                                            const SharedHuffLutCache* shared_lut = nullptr) {
    uint8_t local_stage[2u * kPageSize];
    if (lut_scratch)
        return decode_block_lz_body_scratch(in, meta, out, n, lut_scratch, local_stage, shared_model, shared_lut);
    uint16_t local_lut[block_lz_detail::kHuffLutSize];
    return decode_block_lz_body_scratch(in, meta, out, n, local_lut, local_stage, shared_model, shared_lut);
}

NSE_BLZ_HD inline bool decode_block_lz(const uint8_t* in, PageMeta meta, uint8_t* out, uint32_t n,
                                       BlockLzDecodeScratch* scratch, const Model* shared_model = nullptr,
                                       const SharedHuffLutCache* shared_lut = nullptr) {
    return decode_block_lz_body(in, meta, out, n, scratch, shared_model, shared_lut) && crc32(out, n) == meta.crc;
}

NSE_BLZ_HD inline bool decode_block_lz(const uint8_t* in, PageMeta meta, uint8_t* out, uint32_t n,
                                       uint16_t* lut_scratch = nullptr, const Model* shared_model = nullptr,
                                       const SharedHuffLutCache* shared_lut = nullptr) {
    return decode_block_lz_body(in, meta, out, n, lut_scratch, shared_model, shared_lut) && crc32(out, n) == meta.crc;
}
} // namespace nse
#undef NSE_BLZ_HD
