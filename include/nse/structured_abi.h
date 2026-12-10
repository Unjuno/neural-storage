#pragma once
#include "codec.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nse {

// Flat, pointer-free ABI for structured compressed storage and direct compute.
// Matches docs/gpu-native-os-contract.md Section 3: fixed-width integer fields,
// explicit little-endian wire encoding, arena-relative offsets, dual CRC-32.
enum class StructuredKind : uint8_t {
    Dense = 0,
    SparseCSR = 1,
    ExactLowRank = 2,
    BytePlane = 3
};

enum class BytePlaneCodec : uint8_t {
    Constant = 0,
    SparseCSR = 1,
    ExactLowRank = 2,
    Dense = 3
};

enum StructuredFlag : uint8_t {
    kFlagColIdxU16 = 1u << 0,
    kFlagUInt8 = 1u << 1,
    kFlagUInt16 = 1u << 2,
    kFlagVInt8 = 1u << 3
};

constexpr uint16_t kStructuredAbiVersion = 1;
constexpr uint64_t kStructuredHeaderBytes = 64;

struct StructuredBlobHeader {
    char magic[4];
    uint16_t version;
    uint8_t kind;
    uint8_t flags;
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;
    uint32_t nnz;
    int64_t denominator;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t header_crc32;
    uint64_t reserved0;
    uint64_t reserved1;
};
static_assert(sizeof(StructuredBlobHeader) == 64, "StructuredBlobHeader ABI must be 64 bytes");
static_assert(std::is_trivially_copyable_v<StructuredBlobHeader>, "StructuredBlobHeader must be trivially copyable");

struct SparseCsrDescriptor {
    uint64_t row_ptr_offset;
    uint64_t col_idx_offset;
    uint64_t values_offset;
    uint32_t rows;
    uint32_t nnz;
};
static_assert(sizeof(SparseCsrDescriptor) == 32, "SparseCsrDescriptor ABI must be 32 bytes");
static_assert(std::is_trivially_copyable_v<SparseCsrDescriptor>, "SparseCsrDescriptor must be trivially copyable");

struct LowRankDescriptor {
    uint64_t u_offset;
    uint64_t v_offset;
    uint64_t res_row_ptr_offset;
    uint64_t res_col_idx_offset;
    uint64_t res_values_offset;
    uint32_t rank;
    uint32_t nnz_res;
};
static_assert(sizeof(LowRankDescriptor) == 48, "LowRankDescriptor ABI must be 48 bytes");
static_assert(std::is_trivially_copyable_v<LowRankDescriptor>, "LowRankDescriptor must be trivially copyable");

struct BytePlaneDescriptor {
    uint8_t stride;          // 2 (BF16/FP16/INT16) or 4 (FP32/INT32)
    uint8_t plane_codec[4];  // BytePlaneCodec per plane (unused entries 0)
    int8_t const_val[4];     // Constant int8 value when plane_codec[s] == Constant, else 0
    uint8_t reserved[7];     // Must be 0
    uint32_t plane_bytes[4]; // Serialized byte length of plane s in payload (0 for Constant)
};
static_assert(sizeof(BytePlaneDescriptor) == 32, "BytePlaneDescriptor ABI must be 32 bytes");
static_assert(std::is_trivially_copyable_v<BytePlaneDescriptor>, "BytePlaneDescriptor must be trivially copyable");

namespace abi_detail {

inline void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(uint8_t(v & 0xffu));
    out.push_back(uint8_t((v >> 8) & 0xffu));
}

inline void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xffu));
}

inline void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xffu));
}

inline void put_i16(std::vector<uint8_t>& out, int16_t v) {
    put_u16(out, static_cast<uint16_t>(v));
}

inline void put_i32(std::vector<uint8_t>& out, int32_t v) {
    put_u32(out, static_cast<uint32_t>(v));
}

inline void put_i64(std::vector<uint8_t>& out, int64_t v) {
    put_u64(out, static_cast<uint64_t>(v));
}

inline uint16_t get_u16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t get_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t get_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

inline int16_t get_i16(const uint8_t* p) {
    return static_cast<int16_t>(get_u16(p));
}

inline int32_t get_i32(const uint8_t* p) {
    return static_cast<int32_t>(get_u32(p));
}

inline int64_t get_i64(const uint8_t* p) {
    return static_cast<int64_t>(get_u64(p));
}

inline std::vector<uint8_t> encode_header(StructuredBlobHeader h) {
    h.magic[0] = 'N'; h.magic[1] = 'S'; h.magic[2] = 'E'; h.magic[3] = 'S';
    h.version = kStructuredAbiVersion;
    h.reserved0 = 0;
    h.reserved1 = 0;
    std::vector<uint8_t> buf;
    buf.reserve(kStructuredHeaderBytes);
    for (char c : h.magic) buf.push_back(uint8_t(c));
    put_u16(buf, h.version);
    buf.push_back(h.kind);
    buf.push_back(h.flags);
    put_u32(buf, h.rows);
    put_u32(buf, h.cols);
    put_u32(buf, h.rank);
    put_u32(buf, h.nnz);
    put_i64(buf, h.denominator);
    put_u64(buf, h.payload_bytes);
    put_u32(buf, h.payload_crc32);
    // Wire layout strictly matches struct fields:
    // [0..3] magic, [4..5] version, [6] kind, [7] flags, [8..11] rows, [12..15] cols,
    // [16..19] rank, [20..23] nnz, [24..31] denominator, [32..39] payload_bytes,
    // [40..43] payload_crc32, [44..47] header_crc32, [48..55] reserved0, [56..63] reserved1.
    // header_crc32 covers bytes [0..43] (44 bytes). Reserved fields must be 0.
    const uint32_t hcrc = crc32(buf.data(), buf.size());
    put_u32(buf, hcrc);
    put_u64(buf, h.reserved0);
    put_u64(buf, h.reserved1);
    return buf;
}

inline StructuredBlobHeader decode_and_verify_header(const uint8_t* data, size_t size) {
    if (size < kStructuredHeaderBytes) {
        throw std::invalid_argument("structured blob shorter than 64-byte header");
    }
    if (data[0] != 'N' || data[1] != 'S' || data[2] != 'E' || data[3] != 'S') {
        throw std::invalid_argument("structured blob invalid magic");
    }
    StructuredBlobHeader h{};
    std::memcpy(h.magic, data, 4);
    h.version = get_u16(data + 4);
    h.kind = data[6];
    h.flags = data[7];
    h.rows = get_u32(data + 8);
    h.cols = get_u32(data + 12);
    h.rank = get_u32(data + 16);
    h.nnz = get_u32(data + 20);
    h.denominator = get_i64(data + 24);
    h.payload_bytes = get_u64(data + 32);
    h.payload_crc32 = get_u32(data + 40);
    h.header_crc32 = get_u32(data + 44);
    h.reserved0 = get_u64(data + 48);
    h.reserved1 = get_u64(data + 56);

    if (h.version != kStructuredAbiVersion) {
        throw std::invalid_argument("structured blob unsupported ABI version");
    }
    if (h.reserved0 != 0 || h.reserved1 != 0) {
        throw std::invalid_argument("structured blob non-zero reserved header fields");
    }
    if ((h.flags & ~0x0fu) != 0) {
        throw std::invalid_argument("structured blob unknown flags");
    }
    const uint32_t expected_hcrc = crc32(data, 44);
    if (h.header_crc32 != expected_hcrc) {
        throw std::invalid_argument("structured blob header CRC-32 mismatch");
    }
    if (!h.rows || !h.cols) {
        throw std::invalid_argument("structured blob zero matrix dimension");
    }
    if (h.payload_bytes != size - kStructuredHeaderBytes) {
        throw std::invalid_argument("structured blob payload length mismatch");
    }
    const uint32_t expected_pcrc = crc32(data + kStructuredHeaderBytes, size - kStructuredHeaderBytes);
    if (h.payload_crc32 != expected_pcrc) {
        throw std::invalid_argument("structured blob payload CRC-32 mismatch");
    }
    return h;
}

} // namespace abi_detail
} // namespace nse
