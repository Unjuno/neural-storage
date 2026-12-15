#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace nse {

// Phase D.7: Stable flat POD C/device ABI for GPU-Native OS (GNO) integration.
// Grounded in inspected Unjuno/gpu-native-os interfaces (GNO-VM v4.2 4 KiB
// 64x64 page table + 64-entry TLB, GNO-MM v3.8 64-bit generation|slot handles,
// GNO-SCHED v3.7 4-band x 8-slot tile scheduler, GNO-HOIST v5.9 16 ASIDs).
//
// Invariants:
// - Zero host pointers, zero std::vector, zero allocator state.
// - Explicit fixed-width integer fields, explicit padding, explicit endian
//   serialization helpers for persistence/IPC boundaries.
// - Generation wrap is prevented by permanently retiring a slot at
//   kGnoMaxGeneration before wraparound.

constexpr uint32_t kGnoAbiMagic = 0x4F4E474Eu; // "NGNO" little-endian
constexpr uint32_t kGnoAbiVersion = 1u;
constexpr uint32_t kGnoPageSize = 4096u;
constexpr uint32_t kGnoMaxAsids = 16u;
constexpr uint32_t kGnoPtLevelSize = 64u;
constexpr uint32_t kGnoPagesPerAsid = kGnoPtLevelSize * kGnoPtLevelSize; // 4096 pages = 16 MiB
constexpr uint32_t kGnoTlbEntries = 64u;
constexpr uint32_t kGnoSchedBands = 4u;
constexpr uint32_t kGnoSchedSlotsPerBand = 8u;
constexpr uint32_t kGnoMaxObjects = 256u;
constexpr uint32_t kGnoMaxGeneration = 0xFFFFFFFEu; // Retire slot before UINT32_MAX wrap

// Access rights bitmask (separate from content version)
constexpr uint32_t kGnoRightsNone = 0u;
constexpr uint32_t kGnoRightsRead = 1u << 0;
constexpr uint32_t kGnoRightsWrite = 1u << 1;
constexpr uint32_t kGnoRightsCompute = 1u << 2;
constexpr uint32_t kGnoRightsAdmin = 1u << 3;
constexpr uint32_t kGnoRightsAll =
    kGnoRightsRead | kGnoRightsWrite | kGnoRightsCompute | kGnoRightsAdmin;

// Extent flags
constexpr uint32_t kGnoExtentValid = 1u << 0;
constexpr uint32_t kGnoExtentCowShared = 1u << 1;
constexpr uint32_t kGnoExtentDirectCompiled = 1u << 2;

// Page-local codec modes stored in GnoExtentDesc::codec_mode (backward-compatible with kRaw/kNeural)
constexpr uint8_t kGnoCodecRaw = 0u;
constexpr uint8_t kGnoCodecNeural = 1u;
constexpr uint8_t kGnoCodecBlockLz = 2u;
constexpr uint8_t kGnoCodecBytePlaneLz = 3u;
constexpr uint8_t kGnoCodecSparsePage = 4u;
constexpr uint8_t kGnoCodecLowRankPage = 5u;
constexpr uint8_t kGnoCodecBytePlaneDirect = 6u;
constexpr uint8_t kGnoCodecBytePlaneDirect4 = 7u;

// Tensor element type / layout constants
constexpr uint16_t kGnoElemInt8 = 1u;
constexpr uint16_t kGnoLayoutRowMajor = 1u;

// Job status codes
enum class GnoJobStatus : uint32_t {
    Empty = 0,
    Queued = 1,
    Running = 2,
    Completed = 3,
    Cancelled = 4,
    Failed = 5
};

// GPU-initiated binary command ring opcodes
enum class GnoOpcode : uint32_t {
    Nop = 0,
    LoadRange = 1,
    StoreCowPage = 2,
    DirectMatvec = 3,
    RevokeEpoch = 4,
    CompactArena = 5,
    RetireObject = 6,
    DirectGemm = 7
};

// 64-bit generation-tagged capability handle matching GNO-MM v3.8:
// high 32 bits = generation (>= 1), low 32 bits = slot index.
struct GnoHandle {
    uint64_t raw;

    static constexpr GnoHandle invalid() noexcept { return GnoHandle{0}; }
    static constexpr GnoHandle make(uint32_t generation, uint32_t slot) noexcept {
        return GnoHandle{(uint64_t(generation) << 32) | uint64_t(slot)};
    }
    constexpr uint32_t slot() const noexcept { return uint32_t(raw & 0xFFFFFFFFu); }
    constexpr uint32_t generation() const noexcept { return uint32_t(raw >> 32); }
    constexpr bool is_valid() const noexcept { return generation() != 0u; }
    constexpr bool operator==(const GnoHandle& o) const noexcept { return raw == o.raw; }
    constexpr bool operator!=(const GnoHandle& o) const noexcept { return raw != o.raw; }
};
static_assert(sizeof(GnoHandle) == 8, "GnoHandle ABI size");
static_assert(alignof(GnoHandle) == 8, "GnoHandle ABI align");
static_assert(std::is_standard_layout<GnoHandle>::value && std::is_trivially_copyable<GnoHandle>::value,
              "GnoHandle must be flat POD");

// Arena-relative compressed extent descriptor (no host pointers).
struct GnoExtentDesc {
    uint64_t arena_offset;     // Byte offset from device/storage arena base
    uint32_t compressed_bytes; // Stored compressed payload bytes in arena
    uint32_t logical_bytes;    // Logical uncompressed page bytes (1..4096)
    uint32_t crc32;            // CRC-32 of uncompressed logical bytes
    uint32_t content_version;  // Immutable content version this extent belongs to
    uint32_t flags;            // kGnoExtent* bitmask
    uint16_t model_slot;       // 0 = raw/non-neural, 1..N = 1-based model index
    uint8_t codec_mode;        // kGnoCodec* (0..7)
    uint8_t model_type;        // 0 = kEntropyModel, 1 = kCoordinateModel (when codec_mode == kGnoCodecNeural)
};
static_assert(sizeof(GnoExtentDesc) == 32, "GnoExtentDesc ABI size");
static_assert(alignof(GnoExtentDesc) == 8, "GnoExtentDesc ABI align");
static_assert(std::is_standard_layout<GnoExtentDesc>::value && std::is_trivially_copyable<GnoExtentDesc>::value,
              "GnoExtentDesc must be flat POD");

// Compressed Virtual Address Space (CVAS) Page Table Entry.
struct GnoCvasPte {
    GnoExtentDesc extent;      // 32 B
    uint64_t extent_id;        // Internal refcounted extent identifier (0 = unmapped)
    uint32_t asid_epoch;       // Mapping/capability epoch when mapped
    uint32_t rights_mask;      // Permitted access rights
};
static_assert(sizeof(GnoCvasPte) == 48, "GnoCvasPte ABI size");
static_assert(alignof(GnoCvasPte) == 8, "GnoCvasPte ABI align");
static_assert(std::is_standard_layout<GnoCvasPte>::value && std::is_trivially_copyable<GnoCvasPte>::value,
              "GnoCvasPte must be flat POD");

// 64-entry software TLB cache line (matching GNO-VM v4.2).
struct GnoTlbEntry {
    uint64_t arena_offset;     // Cached arena byte offset
    uint64_t last_use_tick;    // Monotonic LRU tick
    uint32_t asid_epoch;       // ASID epoch at fill time
    uint32_t rights_mask;      // Cached rights mask
    uint16_t asid;             // Owner address space ID
    uint16_t vpn;              // Virtual page number within ASID (0..4095)
    uint16_t compressed_bytes; // Cached compressed payload length (0..4096)
    uint16_t logical_bytes;    // Cached logical page length (1..4096)
};
static_assert(sizeof(GnoTlbEntry) == 32, "GnoTlbEntry ABI size");
static_assert(alignof(GnoTlbEntry) == 8, "GnoTlbEntry ABI align");
static_assert(std::is_standard_layout<GnoTlbEntry>::value && std::is_trivially_copyable<GnoTlbEntry>::value,
              "GnoTlbEntry must be flat POD");

// Separate tensor view descriptor (storage bytes != tensor shape).
struct GnoTensorView {
    GnoHandle object_handle; // 8 B
    uint32_t rows;           // Positive row count
    uint32_t cols;           // Positive col count
    uint32_t row_stride;     // Must equal cols for contiguous row-major INT8
    uint32_t base_vpn;       // Starting virtual page number in ASID
    uint16_t elem_type;      // kGnoElemInt8
    uint16_t layout;         // kGnoLayoutRowMajor
    uint16_t asid;           // Owning ASID
    uint16_t reserved;       // Must be 0
};
static_assert(sizeof(GnoTensorView) == 32, "GnoTensorView ABI size");
static_assert(alignof(GnoTensorView) == 8, "GnoTensorView ABI align");
static_assert(std::is_standard_layout<GnoTensorView>::value && std::is_trivially_copyable<GnoTensorView>::value,
              "GnoTensorView must be flat POD");

// Flat preemptive tile-scheduler job descriptor (GNO-SCHED v3.7 compatible).
struct GnoTileJobDesc {
    uint64_t job_id;
    GnoHandle handle;
    uint32_t asid;
    uint32_t priority_band;    // 0 (highest) .. 3 (lowest)
    uint32_t required_rights;  // e.g. kGnoRightsCompute
    uint32_t admitted_epoch;   // ASID epoch checked at job admission
    uint32_t content_version;  // Pinned immutable content version
    uint32_t total_tiles;      // Total page tiles to process
    uint32_t next_tile;        // Atomic/monotonic next-tile cursor
    uint32_t completed_tiles;  // Completed tiles count
    uint32_t status;           // GnoJobStatus
    uint32_t cancelled;        // Nonzero if cancelled before publication
    uint32_t rows;
    uint32_t cols;
};
static_assert(sizeof(GnoTileJobDesc) == 64, "GnoTileJobDesc ABI size");
static_assert(alignof(GnoTileJobDesc) == 8, "GnoTileJobDesc ABI align");
static_assert(std::is_standard_layout<GnoTileJobDesc>::value && std::is_trivially_copyable<GnoTileJobDesc>::value,
              "GnoTileJobDesc must be flat POD");

// GPU-initiated binary command ring entry (56 B flat POD).
struct GnoCommandEntry {
    uint32_t abi_magic;     // Must equal kGnoAbiMagic
    uint32_t abi_version;   // Must equal kGnoAbiVersion
    uint32_t opcode;        // GnoOpcode
    uint32_t asid;
    GnoHandle handle;
    uint64_t arg0;          // e.g. byte offset / page index / priority band
    uint64_t arg1;          // e.g. byte length / batch_cols / flags
    uint64_t arg2;          // e.g. auxiliary parameter
    uint32_t status;        // 0 = OK, nonzero = error code
    uint32_t reserved;      // Must be 0
};
static_assert(sizeof(GnoCommandEntry) == 56, "GnoCommandEntry ABI size");
static_assert(alignof(GnoCommandEntry) == 8, "GnoCommandEntry ABI align");
static_assert(std::is_standard_layout<GnoCommandEntry>::value && std::is_trivially_copyable<GnoCommandEntry>::value,
              "GnoCommandEntry must be flat POD");

// Explicit little-endian wire serialization for ABI descriptors (never raw struct dumps).
namespace gno_wire {

inline void put_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
}
inline void put_u32(uint8_t* p, uint32_t v) noexcept {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
    p[2] = uint8_t((v >> 16) & 0xFFu);
    p[3] = uint8_t((v >> 24) & 0xFFu);
}
inline void put_u64(uint8_t* p, uint64_t v) noexcept {
    put_u32(p, uint32_t(v & 0xFFFFFFFFu));
    put_u32(p + 4, uint32_t(v >> 32));
}
inline uint16_t get_u16(const uint8_t* p) noexcept {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t get_u32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t get_u64(const uint8_t* p) noexcept {
    return uint64_t(get_u32(p)) | (uint64_t(get_u32(p + 4)) << 32);
}

inline void encode_extent(const GnoExtentDesc& d, uint8_t out[32]) noexcept {
    put_u64(out + 0, d.arena_offset);
    put_u32(out + 8, d.compressed_bytes);
    put_u32(out + 12, d.logical_bytes);
    put_u32(out + 16, d.crc32);
    put_u32(out + 20, d.content_version);
    put_u32(out + 24, d.flags);
    put_u16(out + 28, d.model_slot);
    out[30] = d.codec_mode;
    out[31] = d.model_type;
}

inline GnoExtentDesc decode_extent(const uint8_t in[32]) noexcept {
    GnoExtentDesc d{};
    d.arena_offset = get_u64(in + 0);
    d.compressed_bytes = get_u32(in + 8);
    d.logical_bytes = get_u32(in + 12);
    d.crc32 = get_u32(in + 16);
    d.content_version = get_u32(in + 20);
    d.flags = get_u32(in + 24);
    d.model_slot = get_u16(in + 28);
    d.codec_mode = in[30];
    d.model_type = in[31];
    return d;
}

inline bool validate_tensor_view(const GnoTensorView& v) noexcept {
    if (!v.object_handle.is_valid()) return false;
    if (!v.rows || !v.cols) return false;
    if (v.row_stride != v.cols) return false;
    if (v.elem_type != kGnoElemInt8 || v.layout != kGnoLayoutRowMajor) return false;
    if (v.asid >= kGnoMaxAsids || v.reserved != 0u) return false;
    const uint64_t total_bytes = uint64_t(v.rows) * uint64_t(v.cols);
    const uint64_t pages = (total_bytes + kGnoPageSize - 1u) / kGnoPageSize;
    if (uint64_t(v.base_vpn) + pages > kGnoPagesPerAsid) return false;
    return true;
}

} // namespace gno_wire

} // namespace nse
