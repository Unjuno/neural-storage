#pragma once
#include "gno_abi.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#ifndef NSE_HD
#ifdef __CUDACC__
#define NSE_HD __host__ __device__
#else
#define NSE_HD
#endif
#endif

namespace nse {

// ============================================================================
// Dual-Compile (__host__ __device__) Warp-Cooperative Fused Direct GEMM Kernels
// ============================================================================
// Flat-POD device ABI + 32-lane warp-cooperative kernels targeting GNO CVAS
// compressed extents (include/nse/gno_abi.h).
//
// Invariants:
// - Zero std::vector, zero dynamic allocation, zero exceptions inside kernels.
// - Identical algorithmic code executes on both CUDA warps (__CUDACC__) and
//   the deterministic Warp-32 / Shared-Memory CPU Simulator (gno_warp_sim.h).
// - 0 bytes of decompressed 4 KiB page writeback to global HBM for all 3
//   fused kernels (BytePlaneDirect4, ExactLowRankPage, BlockLz).
// - Shared-memory footprint strictly bounded to <= 48 KiB per thread block.

constexpr uint32_t kGnoWarpSize = 32u;
constexpr uint32_t kGnoMaxSharedBytes = 49152u;     // 48 KiB per block
constexpr uint32_t kGnoDeviceFlagVerifyCrc = 1u << 0;
constexpr uint32_t kGnoDeviceFlagHasPrefixMod4 = 1u << 1;

// Flat-POD device GEMM descriptor (88 B, 8-byte aligned, trivially copyable).
struct GnoDeviceGemmArgs {
    const uint8_t* arena_base;      // Device/host pointer to compressed arena bytes
    const GnoExtentDesc* extents;   // Array of `num_pages` extent descriptors
    const uint8_t* X;               // Dense INT8 input matrix (cols x K, row-major)
    const int64_t* prefix_mod4[4];  // Optional precomputed mod-4 prefix sums (or nullptr)
    int64_t* Y;                     // Output matrix (rows x K, row-major, zeroed before launch)
    uint32_t rows;                  // Matrix rows (> 0)
    uint32_t cols;                  // Matrix cols (> 0)
    uint32_t K;                     // Batch columns (> 0)
    uint32_t num_pages;             // Number of logical pages
    uint32_t page_size;             // Logical page size (kGnoPageSize = 4096)
    uint32_t flags;                 // kGnoDeviceFlag* bitmask
};
static_assert(std::is_standard_layout<GnoDeviceGemmArgs>::value,
              "GnoDeviceGemmArgs must be standard layout");
static_assert(std::is_trivially_copyable<GnoDeviceGemmArgs>::value,
              "GnoDeviceGemmArgs must be trivially copyable");
static_assert(alignof(GnoDeviceGemmArgs) == 8u, "GnoDeviceGemmArgs ABI align");

// Flat-POD device descriptor for ExactLowRankPage shared basis (40 B, 8-byte aligned).
struct GnoDeviceLowRankDesc {
    const int8_t* V;          // Shared basis matrix (rank x cols, row-major)
    const int64_t* proj_VX;   // Optional precomputed P = V * X (rank x K); nullptr => fuse in smem
    int64_t denom;            // Positive exact integer denominator D
    uint32_t rank;            // 1..4
    uint32_t cols;            // Must match GnoDeviceGemmArgs::cols
    uint32_t valid;           // Nonzero if basis is valid
    uint32_t reserved;        // Must be 0
};
static_assert(sizeof(GnoDeviceLowRankDesc) == 40u, "GnoDeviceLowRankDesc ABI size");
static_assert(alignof(GnoDeviceLowRankDesc) == 8u, "GnoDeviceLowRankDesc ABI align");
static_assert(std::is_standard_layout<GnoDeviceLowRankDesc>::value,
              "GnoDeviceLowRankDesc must be standard layout");
static_assert(std::is_trivially_copyable<GnoDeviceLowRankDesc>::value,
              "GnoDeviceLowRankDesc must be trivially copyable");

// Shared-memory workspace structs (fixed POD, <= 48 KiB total per block).
// BytePlaneDirect4: 0 bytes of 4 KiB page materialization in global HBM or shared memory.
// Stores only mod-4 column prefix sums (int32_t, exact for cols <= 16M) + compact Y_tile + 256B PeriodicRle template.
struct GnoBp4SharedState {
    static constexpr uint32_t kMaxPrefixEntries = 9216u; // 9216 * 4 B = 36 KiB
    static constexpr uint32_t kMaxYTileEntries = 512u;   // 512 * 8 B = 4 KiB
    int32_t prefix_smem[kMaxPrefixEntries];              // 36,864 B
    int64_t y_tile[kMaxYTileEntries];                    //  4,096 B
    int64_t row_dot[16];                                 //    128 B
    uint32_t run_t0[kGnoWarpSize];                       //    128 B
    uint32_t run_len[kGnoWarpSize];                      //    128 B
    uint32_t scan_u32[kGnoWarpSize];                     //    128 B (double-buffer for race-free Hillis-Steele scan)
    int32_t scan_tmp[kGnoWarpSize];                      //    128 B
    uint8_t tmpl[256];                                   //    256 B (PeriodicRle period template only)
    uint32_t ok;                                         //      4 B
    uint32_t reserved;                                   //      4 B
};
static_assert(sizeof(GnoBp4SharedState) <= kGnoMaxSharedBytes,
              "GnoBp4SharedState must fit within 48 KiB shared memory");
static_assert(std::is_trivially_copyable<GnoBp4SharedState>::value,
              "GnoBp4SharedState must be trivially copyable");

// ExactLowRankPage: fuses V*X, U*(V*X), sparse exact residuals, and /denom in 1 launch.
struct GnoLowRankSharedState {
    static constexpr uint32_t kMaxProjEntries = 64u;     // 4 * 16 * 8 B = 512 B
    static constexpr uint32_t kMaxAccEntries = 4096u;    // 4096 * 8 B = 32 KiB
    int64_t proj_vx[kMaxProjEntries];                    //    512 B
    int64_t acc_tile[kMaxAccEntries];                    // 32,768 B
    int64_t reduce_buf[kGnoWarpSize];                    //    256 B
    uint32_t ok;                                         //      4 B
    uint32_t reserved;                                   //      4 B
};
static_assert(sizeof(GnoLowRankSharedState) <= kGnoMaxSharedBytes,
              "GnoLowRankSharedState must fit within 48 KiB shared memory");
static_assert(std::is_trivially_copyable<GnoLowRankSharedState>::value,
              "GnoLowRankSharedState must be trivially copyable");

// Fused BlockLz: coalesced compressed input staging + 4 KiB shared-memory ring buffer,
// 0 B decompressed global-memory writeback!
struct GnoBlockLzSharedState {
    int64_t reduce_buf[kGnoWarpSize];  //   256 B
    uint8_t comp_buf[kGnoPageSize];    // 4,096 B (coalesced compressed payload staging)
    uint8_t win[kGnoPageSize];         // 4,096 B (4 KiB streaming ring/window buffer)
    uint32_t ip;
    uint32_t op;
    uint32_t flushed;
    uint32_t next_flush;
    uint32_t cur_row;
    uint32_t cur_col;
    uint32_t tok_is_match;
    uint32_t tok_len;
    uint32_t tok_dist;
    uint32_t ok;
};
static_assert(sizeof(GnoBlockLzSharedState) <= kGnoMaxSharedBytes,
              "GnoBlockLzSharedState must fit within 48 KiB shared memory");
static_assert(std::is_trivially_copyable<GnoBlockLzSharedState>::value,
              "GnoBlockLzSharedState must be trivially copyable");

namespace gno_dev {

NSE_HD inline int8_t dev_signed_byte(uint8_t b) noexcept {
    return static_cast<int8_t>(b);
}

NSE_HD inline uint32_t dev_min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

NSE_HD inline uint64_t dev_min_u64(uint64_t a, uint64_t b) noexcept {
    return (a < b) ? a : b;
}

NSE_HD inline uint64_t dev_max_u64(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? a : b;
}

constexpr uint8_t kDevBpModeSparse = 0u;
constexpr uint8_t kDevBpModeRle = 1u;
constexpr uint8_t kDevBpModePeriodicRle = 2u;
constexpr uint8_t kDevBpModeRaw = 3u;

#ifdef __CUDACC__
#define NSE_WARP_BEGIN(ctx, lane_var)                    \
    do {                                                 \
        const uint32_t lane_var = (ctx).lane_id();
#define NSE_WARP_END(ctx)                                \
        (ctx).sync_warp();                               \
    } while (0)
#else
#define NSE_WARP_BEGIN(ctx, lane_var)                                              \
    do {                                                                           \
        (ctx).begin_wave();                                                        \
        for (uint32_t lane_var = 0u; lane_var < ::nse::kGnoWarpSize; ++lane_var) { \
            (ctx).set_lane(lane_var);
#define NSE_WARP_END(ctx)                                                          \
        }                                                                          \
        (ctx).end_wave();                                                          \
    } while (0)
#endif

// CUDA hardware warp context (zero overhead, direct __syncwarp / atomicAdd).
#ifdef __CUDACC__
struct CudaWarpCtx {
    uint32_t lane;

    __device__ __forceinline__ explicit CudaWarpCtx(uint32_t l) : lane(l) {}
    __device__ __forceinline__ uint32_t lane_id() const noexcept { return lane; }
    __device__ __forceinline__ void sync_warp() const noexcept { __syncwarp(); }
    __device__ __forceinline__ void mark_active() const noexcept {}
    __device__ __forceinline__ void record_smem_footprint(uint32_t) const noexcept {}

    __device__ __forceinline__ uint8_t ld_global_u8(const uint8_t* p) const noexcept { return *p; }
    __device__ __forceinline__ int8_t ld_global_i8(const int8_t* p) const noexcept { return *p; }
    __device__ __forceinline__ uint16_t ld_global_u16_le(const uint8_t* p) const noexcept {
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    }
    __device__ __forceinline__ uint32_t ld_global_u32_le(const uint8_t* p) const noexcept {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    __device__ __forceinline__ int64_t ld_global_i64(const int64_t* p) const noexcept { return *p; }
    __device__ __forceinline__ void atomic_add_global_i64(int64_t* p, int64_t v) const noexcept {
        atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
    }

    __device__ __forceinline__ uint8_t ld_smem_u8(const uint8_t* base, uint32_t idx) const noexcept {
        return base[idx];
    }
    __device__ __forceinline__ void st_smem_u8(uint8_t* base, uint32_t idx, uint8_t v) const noexcept {
        base[idx] = v;
    }
    __device__ __forceinline__ int32_t ld_smem_i32(const int32_t* base, uint32_t idx) const noexcept {
        return base[idx];
    }
    __device__ __forceinline__ void st_smem_i32(int32_t* base, uint32_t idx, int32_t v) const noexcept {
        base[idx] = v;
    }
    __device__ __forceinline__ uint32_t ld_smem_u32(const uint32_t* base, uint32_t idx) const noexcept {
        return base[idx];
    }
    __device__ __forceinline__ void st_smem_u32(uint32_t* base, uint32_t idx, uint32_t v) const noexcept {
        base[idx] = v;
    }
    __device__ __forceinline__ int64_t ld_smem_i64(const int64_t* base, uint32_t idx) const noexcept {
        return base[idx];
    }
    __device__ __forceinline__ void st_smem_i64(int64_t* base, uint32_t idx, int64_t v) const noexcept {
        base[idx] = v;
    }
    __device__ __forceinline__ void atomic_add_smem_i64(int64_t* base, uint32_t idx, int64_t v) const noexcept {
        atomicAdd(reinterpret_cast<unsigned long long*>(base + idx), static_cast<unsigned long long>(v));
    }
};
#endif

// ============================================================================
// Helper: Branchless, race-free Warp-32 inclusive scan on uint32_t[32]
// ============================================================================
template <typename WarpCtx>
NSE_HD inline void warp_inclusive_scan_u32(WarpCtx& ctx, uint32_t* vals, uint32_t* tmp,
                                           uint32_t chunk) noexcept {
    for (uint32_t off = 1u; off < kGnoWarpSize; off <<= 1) {
        NSE_WARP_BEGIN(ctx, lane) {
            if (lane < chunk) {
                ctx.mark_active();
                const uint32_t cur = ctx.ld_smem_u32(vals, lane);
                const uint32_t left = ctx.ld_smem_u32(vals, (lane >= off) ? (lane - off) : lane);
                ctx.st_smem_u32(tmp, lane, (lane >= off) ? (cur + left) : cur);
            }
        } NSE_WARP_END(ctx);
        NSE_WARP_BEGIN(ctx, lane) {
            if (lane < chunk) {
                ctx.mark_active();
                const uint32_t v = ctx.ld_smem_u32(tmp, lane);
                ctx.st_smem_u32(vals, lane, v);
            }
        } NSE_WARP_END(ctx);
    }
}

// ============================================================================
// Helper: Warp-32 shared-memory sum reduction (dual-compile)
// ============================================================================
template <typename WarpCtx>
NSE_HD inline int64_t warp_reduce_sum_smem_i64(WarpCtx& ctx, int64_t* reduce_buf) noexcept {
    for (uint32_t stride = kGnoWarpSize >> 1; stride > 0u; stride >>= 1) {
        NSE_WARP_BEGIN(ctx, lane) {
            if (lane < stride) {
                ctx.mark_active();
                const int64_t a = ctx.ld_smem_i64(reduce_buf, lane);
                const int64_t b = ctx.ld_smem_i64(reduce_buf, lane + stride);
                ctx.st_smem_i64(reduce_buf, lane, a + b);
            }
        } NSE_WARP_END(ctx);
    }
    return reduce_buf[0];
}

// ============================================================================
// Helper: Build mod-4 column prefix sums in shared memory for X[:, k0..k0+k_tile)
// Layout: prefix_smem[((kl * 4 + m) * pstride) + c], where pstride = cols + 1
// Exact int32_t sums (|sum| <= cols * 128 << INT32_MAX).
// ============================================================================
template <typename WarpCtx>
NSE_HD inline void bp4_build_prefix_mod4_smem(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                              uint32_t k0, uint32_t k_tile,
                                              GnoBp4SharedState& smem) noexcept {
    const uint32_t cols = args.cols;
    const uint32_t K = args.K;
    const uint32_t pstride = cols + 1u;

    for (uint32_t kl = 0u; kl < k_tile; ++kl) {
        const uint32_t k = k0 + kl;
        NSE_WARP_BEGIN(ctx, lane) {
            if (lane < 4u) {
                ctx.mark_active();
                ctx.st_smem_i32(smem.prefix_smem, (kl * 4u + lane) * pstride + 0u, 0);
            }
        } NSE_WARP_END(ctx);

        int32_t carry[4] = {0, 0, 0, 0};
        for (uint32_t c_base = 0u; c_base < cols; c_base += kGnoWarpSize) {
            const uint32_t chunk = dev_min_u32(kGnoWarpSize, cols - c_base);
            NSE_WARP_BEGIN(ctx, lane) {
                if (lane < chunk) {
                    ctx.mark_active();
                    const uint8_t xb = ctx.ld_global_u8(args.X + size_t(c_base + lane) * K + k);
                    ctx.st_smem_i32(smem.scan_tmp, lane, int32_t(dev_signed_byte(xb)));
                } else {
                    ctx.st_smem_i32(smem.scan_tmp, lane, 0);
                }
            } NSE_WARP_END(ctx);

            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t pbase = (kl * 4u + m) * pstride + c_base + 1u;
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane < chunk) {
                        ctx.mark_active();
                        const uint32_t c = c_base + lane;
                        const int32_t xv = ctx.ld_smem_i32(smem.scan_tmp, lane);
                        const int32_t v = ((c & 3u) == m) ? xv : 0;
                        ctx.st_smem_i32(smem.prefix_smem, pbase + lane, v);
                    }
                } NSE_WARP_END(ctx);

                // Branchless Hillis-Steele 5-step warp inclusive scan (0 bank conflicts!)
                for (uint32_t off = 1u; off < kGnoWarpSize; off <<= 1) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < chunk) {
                            ctx.mark_active();
                            const int32_t cur = ctx.ld_smem_i32(smem.prefix_smem, pbase + lane);
                            const int32_t left = ctx.ld_smem_i32(
                                smem.prefix_smem, pbase + ((lane >= off) ? (lane - off) : lane));
                            const int32_t val = (lane >= off) ? (cur + left) : cur;
                            ctx.st_smem_u32(smem.scan_u32, lane, uint32_t(val));
                        }
                    } NSE_WARP_END(ctx);
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < chunk) {
                            ctx.mark_active();
                            const int32_t v = int32_t(ctx.ld_smem_u32(smem.scan_u32, lane));
                            ctx.st_smem_i32(smem.prefix_smem, pbase + lane, v);
                        }
                    } NSE_WARP_END(ctx);
                }

                const int32_t prev_carry = carry[m];
                if (prev_carry != 0) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < chunk) {
                            ctx.mark_active();
                            const int32_t v = ctx.ld_smem_i32(smem.prefix_smem, pbase + lane);
                            ctx.st_smem_i32(smem.prefix_smem, pbase + lane, v + prev_carry);
                        }
                    } NSE_WARP_END(ctx);
                }
                carry[m] = smem.prefix_smem[pbase + chunk - 1u];
            }
        }
    }
}

// Helper: Accumulate constant signed value `val` over plane `s` indices [t0, t1)
// into either shared-memory `y_tile` (when use_y_tile == true) or global `Y`.
template <typename WarpCtx>
NSE_HD inline void bp4_add_interval_lane(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                         uint32_t s, uint32_t t0, uint32_t t1, int64_t val,
                                         uint64_t page_start, uint32_t first_row,
                                         uint32_t k0, uint32_t k_tile, bool use_y_tile,
                                         GnoBp4SharedState& smem) noexcept {
    if (val == 0 || t0 >= t1) return;
    const uint32_t cols = args.cols;
    const uint32_t pstride = cols + 1u;
    const uint64_t g_lo = page_start + uint64_t(4u * t0 + s);
    const uint64_t g_hi = page_start + uint64_t(4u * (t1 - 1u) + s) + 1u;
    const uint32_t r0 = uint32_t(g_lo / cols);
    const uint32_t r1 = uint32_t((g_hi - 1u) / cols);
    for (uint32_t r = r0; r <= r1; ++r) {
        const uint64_t r_start = uint64_t(r) * cols;
        const uint64_t seg_lo = dev_max_u64(g_lo, r_start);
        const uint64_t seg_hi = dev_min_u64(g_hi, r_start + cols);
        const uint32_t c0 = uint32_t(seg_lo - r_start);
        const uint32_t c1 = uint32_t(seg_hi - r_start);
        const uint32_t mod_lane = uint32_t((page_start + uint64_t(s) - r_start) & 3u);
        for (uint32_t kl = 0u; kl < k_tile; ++kl) {
            const uint32_t pbase = (kl * 4u + mod_lane) * pstride;
            const int64_t diff = int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c1)) -
                                 int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c0));
            const int64_t prod = val * diff;
            if (use_y_tile) {
                ctx.atomic_add_smem_i64(smem.y_tile, (r - first_row) * k_tile + kl, prod);
            } else {
                ctx.atomic_add_global_i64(args.Y + size_t(r) * args.K + (k0 + kl), prod);
            }
        }
    }
}

// ============================================================================
// KERNEL 1: gno_warp_byteplane_direct4_gemm
// 32-lane warp-cooperative Stride-4 FP32/INT32 direct GEMM directly over
// compressed BytePlaneDirect4 runs using shared-memory mod-4 prefix sums.
// 0 bytes of 4 KiB page materialization in global HBM OR shared memory!
// ============================================================================
template <typename WarpCtx>
NSE_HD inline bool gno_warp_byteplane_direct4_gemm(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                                   uint32_t page_idx,
                                                   GnoBp4SharedState& smem) noexcept {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        args.cols == 0u || args.K == 0u || page_idx >= args.num_pages) {
        return false;
    }
    const GnoExtentDesc& ext = args.extents[page_idx];
    if (ext.codec_mode != kGnoCodecBytePlaneDirect4 ||
        ext.compressed_bytes < 10u || ext.logical_bytes < 12u ||
        ext.logical_bytes > kGnoPageSize) {
        return false;
    }

    const uint8_t* src = args.arena_base + ext.arena_offset;
    const uint32_t src_len = ext.compressed_bytes;
    const uint32_t page_len = ext.logical_bytes;
    const uint64_t page_start = uint64_t(page_idx) * uint64_t(args.page_size);
    const uint32_t cols = args.cols;
    const uint32_t K = args.K;
    const uint32_t pstride = cols + 1u;

    if (4u * pstride > GnoBp4SharedState::kMaxPrefixEntries) {
        return false;
    }
    const uint32_t max_k_tile = dev_min_u32(
        16u, GnoBp4SharedState::kMaxPrefixEntries / (4u * pstride));

    uint8_t modes[4] = {0, 0, 0, 0};
    uint32_t szs[4] = {0, 0, 0, 0};
    uint32_t offs[4] = {0, 0, 0, 0};
    uint32_t ns[4] = {0, 0, 0, 0};
    NSE_WARP_BEGIN(ctx, lane) {
        if (lane == 0u) {
            ctx.mark_active();
            smem.ok = 1u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                smem.tmpl[s] = ctx.ld_global_u8(src + s);
            }
            const uint32_t sz0 = ctx.ld_global_u16_le(src + 4u);
            const uint32_t sz1 = ctx.ld_global_u16_le(src + 6u);
            const uint32_t sz2 = ctx.ld_global_u16_le(src + 8u);
            if (10u + sz0 + sz1 + sz2 > src_len) {
                smem.ok = 0u;
            } else {
                smem.run_len[0] = sz0;
                smem.run_len[1] = sz1;
                smem.run_len[2] = sz2;
                smem.run_len[3] = src_len - 10u - sz0 - sz1 - sz2;
            }
        }
    } NSE_WARP_END(ctx);
    if (smem.ok == 0u) return false;

    for (uint32_t s = 0u; s < 4u; ++s) {
        modes[s] = smem.tmpl[s];
        szs[s] = smem.run_len[s];
        ns[s] = (page_len + 3u - s) / 4u;
    }
    offs[0] = 10u;
    offs[1] = offs[0] + szs[0];
    offs[2] = offs[1] + szs[1];
    offs[3] = offs[2] + szs[2];

    const uint32_t first_row = uint32_t(page_start / cols);
    const uint32_t last_row = uint32_t((page_start + page_len - 1u) / cols);
    const uint32_t page_rows = last_row - first_row + 1u;

    const uint32_t eff_k_tile = dev_min_u32(K, max_k_tile);
    const uint32_t prefix_bytes = 4u * pstride * eff_k_tile * uint32_t(sizeof(int32_t));
    const bool can_use_y_tile = (page_rows * eff_k_tile <= GnoBp4SharedState::kMaxYTileEntries);
    const uint32_t y_tile_bytes = can_use_y_tile ? (page_rows * eff_k_tile * uint32_t(sizeof(int64_t))) : 0u;
    const uint32_t aux_bytes = 256u + 128u + 4u * 128u + 8u;
    ctx.record_smem_footprint(prefix_bytes + y_tile_bytes + aux_bytes);

    for (uint32_t k0 = 0u; k0 < K; k0 += max_k_tile) {
        const uint32_t k_tile = dev_min_u32(max_k_tile, K - k0);
        const bool use_y_tile = (page_rows * k_tile <= GnoBp4SharedState::kMaxYTileEntries);

        bp4_build_prefix_mod4_smem(ctx, args, k0, k_tile, smem);

        if (use_y_tile) {
            const uint32_t y_elems = page_rows * k_tile;
            for (uint32_t idx_base = 0u; idx_base < y_elems; idx_base += kGnoWarpSize) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t idx = idx_base + lane;
                    if (idx < y_elems) {
                        ctx.mark_active();
                        ctx.st_smem_i64(smem.y_tile, idx, 0);
                    }
                } NSE_WARP_END(ctx);
            }
        }

        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint8_t* psrc = src + offs[s];
            const uint32_t plen_bytes = szs[s];
            const uint32_t plen_s = ns[s];
            const uint8_t mode = modes[s];

            if (mode == kDevBpModeSparse) {
                if (plen_bytes < 3u) return false;
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane == 0u) {
                        ctx.mark_active();
                        smem.scan_tmp[0] = int32_t(dev_signed_byte(ctx.ld_global_u8(psrc + 0u)));
                        smem.run_len[0] = ctx.ld_global_u16_le(psrc + 1u);
                    }
                } NSE_WARP_END(ctx);
                const int64_t base_s = int64_t(smem.scan_tmp[0]);
                const uint32_t nnz = smem.run_len[0];
                if (plen_bytes != 3u + 3u * nnz) return false;

                if (base_s != 0) {
                    const uint64_t g_lo = page_start + uint64_t(s);
                    const uint64_t g_hi = page_start + uint64_t(4u * (plen_s - 1u) + s) + 1u;
                    const uint32_t r0 = uint32_t(g_lo / cols);
                    const uint32_t r1 = uint32_t((g_hi - 1u) / cols);
                    const uint32_t n_pairs = (r1 - r0 + 1u) * k_tile;
                    for (uint32_t p_base = 0u; p_base < n_pairs; p_base += kGnoWarpSize) {
                        NSE_WARP_BEGIN(ctx, lane) {
                            const uint32_t pid = p_base + lane;
                            if (pid < n_pairs) {
                                ctx.mark_active();
                                const uint32_t r = r0 + pid / k_tile;
                                const uint32_t kl = pid % k_tile;
                                const uint64_t r_start = uint64_t(r) * cols;
                                const uint64_t seg_lo = dev_max_u64(g_lo, r_start);
                                const uint64_t seg_hi = dev_min_u64(g_hi, r_start + cols);
                                const uint32_t c0 = uint32_t(seg_lo - r_start);
                                const uint32_t c1 = uint32_t(seg_hi - r_start);
                                const uint32_t mod_lane = uint32_t((page_start + uint64_t(s) - r_start) & 3u);
                                const uint32_t pbase = (kl * 4u + mod_lane) * pstride;
                                const int64_t diff = int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c1)) -
                                                     int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c0));
                                const int64_t prod = base_s * diff;
                                if (use_y_tile) {
                                    ctx.atomic_add_smem_i64(smem.y_tile, (r - first_row) * k_tile + kl, prod);
                                } else {
                                    ctx.atomic_add_global_i64(args.Y + size_t(r) * K + (k0 + kl), prod);
                                }
                            }
                        } NSE_WARP_END(ctx);
                    }
                }

                for (uint32_t i_base = 0u; i_base < nnz; i_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t i = i_base + lane;
                        if (i < nnz) {
                            ctx.mark_active();
                            const uint32_t idx = ctx.ld_global_u16_le(psrc + 3u + 3u * i);
                            const uint8_t raw_v = ctx.ld_global_u8(psrc + 3u + 3u * i + 2u);
                            if (idx >= plen_s) {
                                smem.ok = 0u;
                            } else {
                                const int64_t delta = int64_t(dev_signed_byte(raw_v)) - base_s;
                                if (delta != 0) {
                                    const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                                    const uint32_t r = uint32_t(gpos / cols);
                                    const uint32_t c = uint32_t(gpos % cols);
                                    for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                                        const uint8_t xb = ctx.ld_global_u8(args.X + size_t(c) * K + (k0 + kl));
                                        const int64_t prod = delta * int64_t(dev_signed_byte(xb));
                                        if (use_y_tile) {
                                            ctx.atomic_add_smem_i64(smem.y_tile, (r - first_row) * k_tile + kl, prod);
                                        } else {
                                            ctx.atomic_add_global_i64(args.Y + size_t(r) * K + (k0 + kl), prod);
                                        }
                                    }
                                }
                            }
                        }
                    } NSE_WARP_END(ctx);
                    if (smem.ok == 0u) return false;
                }
            } else if (mode == kDevBpModeRle) {
                if (plen_bytes < 2u) return false;
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane == 0u) {
                        ctx.mark_active();
                        smem.run_len[0] = ctx.ld_global_u16_le(psrc);
                    }
                } NSE_WARP_END(ctx);
                const uint32_t nruns = smem.run_len[0];
                if (plen_bytes != 2u + 2u * nruns) return false;

                uint32_t t_carry = 0u;
                for (uint32_t r_base = 0u; r_base < nruns; r_base += kGnoWarpSize) {
                    const uint32_t chunk = dev_min_u32(kGnoWarpSize, nruns - r_base);
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < chunk) {
                            ctx.mark_active();
                            const uint32_t ridx = r_base + lane;
                            const uint8_t v = ctx.ld_global_u8(psrc + 2u + 2u * ridx);
                            const uint32_t rl = uint32_t(ctx.ld_global_u8(psrc + 2u + 2u * ridx + 1u)) + 1u;
                            ctx.st_smem_i32(smem.scan_tmp, lane, int32_t(dev_signed_byte(v)));
                            ctx.st_smem_u32(smem.run_len, lane, rl);
                            ctx.st_smem_u32(smem.run_t0, lane, rl);
                        } else {
                            ctx.st_smem_i32(smem.scan_tmp, lane, 0);
                            ctx.st_smem_u32(smem.run_len, lane, 0u);
                            ctx.st_smem_u32(smem.run_t0, lane, 0u);
                        }
                    } NSE_WARP_END(ctx);

                    warp_inclusive_scan_u32(ctx, smem.run_t0, smem.scan_u32, chunk);

                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < chunk) {
                            ctx.mark_active();
                            const uint32_t t1 = t_carry + ctx.ld_smem_u32(smem.run_t0, lane);
                            const uint32_t rl = ctx.ld_smem_u32(smem.run_len, lane);
                            const uint32_t t0 = t1 - rl;
                            const int64_t val = int64_t(ctx.ld_smem_i32(smem.scan_tmp, lane));
                            if (t1 > plen_s) {
                                smem.ok = 0u;
                            } else if (val != 0) {
                                bp4_add_interval_lane(ctx, args, s, t0, t1, val, page_start,
                                                      first_row, k0, k_tile, use_y_tile, smem);
                            }
                        }
                    } NSE_WARP_END(ctx);
                    if (smem.ok == 0u) return false;
                    t_carry += smem.run_t0[chunk - 1u];
                }
                if (t_carry != plen_s) return false;
            } else if (mode == kDevBpModePeriodicRle) {
                if (plen_bytes < 6u) return false;
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane == 0u) {
                        ctx.mark_active();
                        smem.run_len[0] = ctx.ld_global_u16_le(psrc + 0u);
                        smem.run_len[1] = ctx.ld_global_u16_le(psrc + 2u);
                        smem.run_len[2] = ctx.ld_global_u16_le(psrc + 4u);
                    }
                } NSE_WARP_END(ctx);
                const uint32_t per = smem.run_len[0];
                const uint32_t nruns = smem.run_len[1];
                const uint32_t nnz_exc = smem.run_len[2];
                if (per == 0u || per > plen_s || per > 256u ||
                    plen_bytes != 6u + 2u * nruns + 3u * nnz_exc) {
                    return false;
                }

                if (nnz_exc > 0u) {
                    uint32_t op = 0u;
                    for (uint32_t r = 0u; r < nruns; ++r) {
                        NSE_WARP_BEGIN(ctx, lane) {
                            if (lane == 0u) {
                                ctx.mark_active();
                                smem.scan_tmp[0] = int32_t(ctx.ld_global_u8(psrc + 6u + 2u * r));
                                smem.run_len[0] = uint32_t(ctx.ld_global_u8(psrc + 6u + 2u * r + 1u)) + 1u;
                            }
                        } NSE_WARP_END(ctx);
                        const uint8_t v = uint8_t(smem.scan_tmp[0]);
                        const uint32_t rl = smem.run_len[0];
                        if (op + rl > per) return false;
                        for (uint32_t j_base = 0u; j_base < rl; j_base += kGnoWarpSize) {
                            NSE_WARP_BEGIN(ctx, lane) {
                                const uint32_t j = j_base + lane;
                                if (j < rl) {
                                    ctx.mark_active();
                                    ctx.st_smem_u8(smem.tmpl, op + j, v);
                                }
                            } NSE_WARP_END(ctx);
                        }
                        op += rl;
                    }
                    if (op != per) return false;
                }

                const uint32_t row_per_bytes = 4u * per;
                if ((cols % row_per_bytes) == 0u && (page_start % cols) == 0u && (page_len % cols) == 0u) {
                    const uint32_t num_rows = page_len / cols;
                    const uint32_t reps_per_row = cols / row_per_bytes;
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane < k_tile) {
                            ctx.mark_active();
                            ctx.st_smem_i64(smem.row_dot, lane, 0);
                        }
                    } NSE_WARP_END(ctx);

                    uint32_t off_carry = 0u;
                    for (uint32_t r_base = 0u; r_base < nruns; r_base += kGnoWarpSize) {
                        const uint32_t chunk = dev_min_u32(kGnoWarpSize, nruns - r_base);
                        NSE_WARP_BEGIN(ctx, lane) {
                            if (lane < chunk) {
                                ctx.mark_active();
                                const uint32_t ridx = r_base + lane;
                                const uint8_t v = ctx.ld_global_u8(psrc + 6u + 2u * ridx);
                                const uint32_t rl = uint32_t(ctx.ld_global_u8(psrc + 6u + 2u * ridx + 1u)) + 1u;
                                ctx.st_smem_i32(smem.scan_tmp, lane, int32_t(dev_signed_byte(v)));
                                ctx.st_smem_u32(smem.run_len, lane, rl);
                                ctx.st_smem_u32(smem.run_t0, lane, rl);
                            } else {
                                ctx.st_smem_u32(smem.run_t0, lane, 0u);
                            }
                        } NSE_WARP_END(ctx);
                        warp_inclusive_scan_u32(ctx, smem.run_t0, smem.scan_u32, chunk);

                        const uint32_t total_work = reps_per_row * chunk;
                        for (uint32_t w_base = 0u; w_base < total_work; w_base += kGnoWarpSize) {
                            NSE_WARP_BEGIN(ctx, lane) {
                                const uint32_t wid = w_base + lane;
                                if (wid < total_work) {
                                    ctx.mark_active();
                                    const uint32_t rep = wid / chunk;
                                    const uint32_t r_loc = wid % chunk;
                                    const int64_t val = int64_t(ctx.ld_smem_i32(smem.scan_tmp, r_loc));
                                    if (val != 0) {
                                        const uint32_t rl = ctx.ld_smem_u32(smem.run_len, r_loc);
                                        const uint32_t t_end = off_carry + ctx.ld_smem_u32(smem.run_t0, r_loc);
                                        const uint32_t t_start = t_end - rl;
                                        const uint32_t t = rep * per + t_start;
                                        const uint32_t c0 = 4u * t + s;
                                        const uint32_t c1 = 4u * (t + rl - 1u) + s + 1u;
                                        for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                                            const uint32_t pbase = (kl * 4u + s) * pstride;
                                            const int64_t diff = int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c1)) -
                                                                 int64_t(ctx.ld_smem_i32(smem.prefix_smem, pbase + c0));
                                            ctx.atomic_add_smem_i64(smem.row_dot, kl, val * diff);
                                        }
                                    }
                                }
                            } NSE_WARP_END(ctx);
                        }
                        off_carry += smem.run_t0[chunk - 1u];
                    }

                    const uint32_t n_pairs = num_rows * k_tile;
                    for (uint32_t p_base = 0u; p_base < n_pairs; p_base += kGnoWarpSize) {
                        NSE_WARP_BEGIN(ctx, lane) {
                            const uint32_t pid = p_base + lane;
                            if (pid < n_pairs) {
                                ctx.mark_active();
                                const uint32_t i = pid / k_tile;
                                const uint32_t kl = pid % k_tile;
                                const int64_t rd = ctx.ld_smem_i64(smem.row_dot, kl);
                                if (use_y_tile) {
                                    ctx.atomic_add_smem_i64(smem.y_tile, i * k_tile + kl, rd);
                                } else {
                                    ctx.atomic_add_global_i64(args.Y + size_t(first_row + i) * K + (k0 + kl), rd);
                                }
                            }
                        } NSE_WARP_END(ctx);
                    }
                } else {
                    const uint32_t n_periods = (plen_s + per - 1u) / per;
                    uint32_t off_carry = 0u;
                    for (uint32_t r_base = 0u; r_base < nruns; r_base += kGnoWarpSize) {
                        const uint32_t chunk = dev_min_u32(kGnoWarpSize, nruns - r_base);
                        NSE_WARP_BEGIN(ctx, lane) {
                            if (lane < chunk) {
                                ctx.mark_active();
                                const uint32_t ridx = r_base + lane;
                                const uint8_t v = ctx.ld_global_u8(psrc + 6u + 2u * ridx);
                                const uint32_t rl = uint32_t(ctx.ld_global_u8(psrc + 6u + 2u * ridx + 1u)) + 1u;
                                ctx.st_smem_i32(smem.scan_tmp, lane, int32_t(dev_signed_byte(v)));
                                ctx.st_smem_u32(smem.run_len, lane, rl);
                                ctx.st_smem_u32(smem.run_t0, lane, rl);
                            } else {
                                ctx.st_smem_u32(smem.run_t0, lane, 0u);
                            }
                        } NSE_WARP_END(ctx);
                        warp_inclusive_scan_u32(ctx, smem.run_t0, smem.scan_u32, chunk);

                        const uint32_t total_work = n_periods * chunk;
                        for (uint32_t w_base = 0u; w_base < total_work; w_base += kGnoWarpSize) {
                            NSE_WARP_BEGIN(ctx, lane) {
                                const uint32_t wid = w_base + lane;
                                if (wid < total_work) {
                                    ctx.mark_active();
                                    const uint32_t p_rep = wid / chunk;
                                    const uint32_t r_loc = wid % chunk;
                                    const int64_t val = int64_t(ctx.ld_smem_i32(smem.scan_tmp, r_loc));
                                    if (val != 0) {
                                        const uint32_t rl = ctx.ld_smem_u32(smem.run_len, r_loc);
                                        const uint32_t t_end = off_carry + ctx.ld_smem_u32(smem.run_t0, r_loc);
                                        const uint32_t t_start = t_end - rl;
                                        const uint32_t t0 = p_rep * per + t_start;
                                        const uint32_t t1 = dev_min_u32(plen_s, t0 + rl);
                                        if (t0 < t1) {
                                            bp4_add_interval_lane(ctx, args, s, t0, t1, val, page_start,
                                                                  first_row, k0, k_tile, use_y_tile, smem);
                                        }
                                    }
                                }
                            } NSE_WARP_END(ctx);
                        }
                        off_carry += smem.run_t0[chunk - 1u];
                    }
                }

                const uint32_t exc_base = 6u + 2u * nruns;
                for (uint32_t e_base = 0u; e_base < nnz_exc; e_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t e = e_base + lane;
                        if (e < nnz_exc) {
                            ctx.mark_active();
                            const uint32_t idx = ctx.ld_global_u16_le(psrc + exc_base + 3u * e);
                            const uint8_t act_v = ctx.ld_global_u8(psrc + exc_base + 3u * e + 2u);
                            if (idx >= plen_s) {
                                smem.ok = 0u;
                            } else {
                                const uint8_t tv = ctx.ld_smem_u8(smem.tmpl, idx % per);
                                const int64_t delta = int64_t(dev_signed_byte(act_v)) -
                                                      int64_t(dev_signed_byte(tv));
                                if (delta != 0) {
                                    const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                                    const uint32_t r = uint32_t(gpos / cols);
                                    const uint32_t c = uint32_t(gpos % cols);
                                    for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                                        const uint8_t xb = ctx.ld_global_u8(args.X + size_t(c) * K + (k0 + kl));
                                        const int64_t prod = delta * int64_t(dev_signed_byte(xb));
                                        if (use_y_tile) {
                                            ctx.atomic_add_smem_i64(smem.y_tile, (r - first_row) * k_tile + kl, prod);
                                        } else {
                                            ctx.atomic_add_global_i64(args.Y + size_t(r) * K + (k0 + kl), prod);
                                        }
                                    }
                                }
                            }
                        }
                    } NSE_WARP_END(ctx);
                    if (smem.ok == 0u) return false;
                }
            } else if (mode == kDevBpModeRaw) {
                if (plen_bytes != plen_s) return false;
                for (uint32_t i_base = 0u; i_base < plen_s; i_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t idx = i_base + lane;
                        if (idx < plen_s) {
                            ctx.mark_active();
                            const int64_t a = int64_t(dev_signed_byte(ctx.ld_global_u8(psrc + idx)));
                            if (a != 0) {
                                const uint64_t gpos = page_start + uint64_t(4u * idx + s);
                                const uint32_t r = uint32_t(gpos / cols);
                                const uint32_t c = uint32_t(gpos % cols);
                                for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                                    const uint8_t xb = ctx.ld_global_u8(args.X + size_t(c) * K + (k0 + kl));
                                    const int64_t prod = a * int64_t(dev_signed_byte(xb));
                                    if (use_y_tile) {
                                        ctx.atomic_add_smem_i64(smem.y_tile, (r - first_row) * k_tile + kl, prod);
                                    } else {
                                        ctx.atomic_add_global_i64(args.Y + size_t(r) * K + (k0 + kl), prod);
                                    }
                                }
                            }
                        }
                    } NSE_WARP_END(ctx);
                }
            } else {
                return false;
            }
        }

        if (use_y_tile) {
            const uint32_t y_elems = page_rows * k_tile;
            for (uint32_t idx_base = 0u; idx_base < y_elems; idx_base += kGnoWarpSize) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t idx = idx_base + lane;
                    if (idx < y_elems) {
                        ctx.mark_active();
                        const uint32_t r_rel = idx / k_tile;
                        const uint32_t kl = idx % k_tile;
                        const int64_t v = ctx.ld_smem_i64(smem.y_tile, idx);
                        if (v != 0) {
                            ctx.atomic_add_global_i64(args.Y + size_t(first_row + r_rel) * K + (k0 + kl), v);
                        }
                    }
                } NSE_WARP_END(ctx);
            }
        }
    }
    return true;
}

// ============================================================================
// KERNEL 2: gno_warp_lowrank_gemm
// Single-kernel fused ExactLowRankPage GEMM:
//   1. Computes (or reads) P = V * X in shared memory
//   2. Accumulates U * P in shared memory
//   3. Fuses exact sparse CSR/COO residual accumulation in shared memory
//   4. Exact integer division by denom and coalesced write to Y
// 1 kernel launch, 0 bytes of decompressed or intermediate HBM writeback!
// ============================================================================
template <typename WarpCtx>
NSE_HD inline bool gno_warp_lowrank_gemm(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                         const GnoDeviceLowRankDesc& lr, uint32_t page_idx,
                                         GnoLowRankSharedState& smem) noexcept {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        !lr.valid || !lr.V || lr.rank == 0u || lr.rank > 4u || lr.denom <= 0 ||
        lr.cols != args.cols || args.K == 0u || page_idx >= args.num_pages) {
        return false;
    }
    const GnoExtentDesc& ext = args.extents[page_idx];
    if (ext.codec_mode != kGnoCodecLowRankPage || ext.compressed_bytes < 6u ||
        ext.logical_bytes == 0u || ext.logical_bytes > kGnoPageSize) {
        return false;
    }

    const uint8_t* src = args.arena_base + ext.arena_offset;
    const uint32_t src_len = ext.compressed_bytes;
    const uint32_t page_len = ext.logical_bytes;
    const uint64_t page_start = uint64_t(page_idx) * uint64_t(args.page_size);
    const uint32_t cols = args.cols;
    const uint32_t K = args.K;
    if ((page_start % cols) != 0u || (page_len % cols) != 0u) return false;
    const uint32_t first_row = uint32_t(page_start / cols);

    NSE_WARP_BEGIN(ctx, lane) {
        if (lane == 0u) {
            ctx.mark_active();
            smem.ok = 1u;
            smem.reduce_buf[0] = int64_t(ctx.ld_global_u8(src + 0u));
            smem.reduce_buf[1] = int64_t(ctx.ld_global_u8(src + 1u));
            smem.reduce_buf[2] = int64_t(ctx.ld_global_u16_le(src + 2u));
            smem.reduce_buf[3] = int64_t(ctx.ld_global_u16_le(src + 4u));
        }
    } NSE_WARP_END(ctx);
    const uint32_t r = uint32_t(smem.reduce_buf[0]);
    const uint32_t flags = uint32_t(smem.reduce_buf[1]);
    const uint32_t num_rows = uint32_t(smem.reduce_buf[2]);
    const uint32_t nnz_delta = uint32_t(smem.reduce_buf[3]);

    const bool u_is_i16 = (flags & 1u) != 0u;
    const bool d_is_i16 = (flags & 2u) != 0u;
    const uint32_t u_elem_sz = u_is_i16 ? 2u : 4u;
    const uint32_t d_elem_sz = d_is_i16 ? 4u : 6u;
    if (r != lr.rank || num_rows * cols != page_len ||
        src_len != 6u + num_rows * r * u_elem_sz + nnz_delta * d_elem_sz) {
        return false;
    }

    const uint32_t delta_base = 6u + num_rows * r * u_elem_sz;
    const uint32_t max_k_tile = dev_min_u32(
        16u, dev_min_u32(GnoLowRankSharedState::kMaxProjEntries / r,
                         GnoLowRankSharedState::kMaxAccEntries / num_rows));
    if (max_k_tile == 0u) return false;

    const uint32_t eff_k_tile = dev_min_u32(K, max_k_tile);
    ctx.record_smem_footprint(
        (r * eff_k_tile + num_rows * eff_k_tile + kGnoWarpSize) * uint32_t(sizeof(int64_t)) + 8u);

    for (uint32_t k0 = 0u; k0 < K; k0 += max_k_tile) {
        const uint32_t k_tile = dev_min_u32(max_k_tile, K - k0);

        if (lr.proj_VX != nullptr) {
            const uint32_t p_elems = r * k_tile;
            for (uint32_t p_base = 0u; p_base < p_elems; p_base += kGnoWarpSize) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t pid = p_base + lane;
                    if (pid < p_elems) {
                        ctx.mark_active();
                        const uint32_t t = pid / k_tile;
                        const uint32_t kl = pid % k_tile;
                        const int64_t pv = ctx.ld_global_i64(lr.proj_VX + size_t(t) * K + (k0 + kl));
                        ctx.st_smem_i64(smem.proj_vx, pid, pv);
                    }
                } NSE_WARP_END(ctx);
            }
        } else {
            for (uint32_t t = 0u; t < r; ++t) {
                for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                    const uint32_t k = k0 + kl;
                    NSE_WARP_BEGIN(ctx, lane) {
                        ctx.mark_active();
                        ctx.st_smem_i64(smem.reduce_buf, lane, 0);
                    } NSE_WARP_END(ctx);

                    for (uint32_t c_base = 0u; c_base < cols; c_base += kGnoWarpSize) {
                        NSE_WARP_BEGIN(ctx, lane) {
                            const uint32_t c = c_base + lane;
                            if (c < cols) {
                                ctx.mark_active();
                                const int64_t vt = int64_t(ctx.ld_global_i8(lr.V + size_t(t) * cols + c));
                                const int64_t xk = int64_t(dev_signed_byte(
                                    ctx.ld_global_u8(args.X + size_t(c) * K + k)));
                                const int64_t prev = ctx.ld_smem_i64(smem.reduce_buf, lane);
                                ctx.st_smem_i64(smem.reduce_buf, lane, prev + vt * xk);
                            }
                        } NSE_WARP_END(ctx);
                    }
                    const int64_t sum = warp_reduce_sum_smem_i64(ctx, smem.reduce_buf);
                    NSE_WARP_BEGIN(ctx, lane) {
                        if (lane == 0u) {
                            ctx.mark_active();
                            ctx.st_smem_i64(smem.proj_vx, t * k_tile + kl, sum);
                        }
                    } NSE_WARP_END(ctx);
                }
            }
        }

        const uint32_t total_out = num_rows * k_tile;
        for (uint32_t o_base = 0u; o_base < total_out; o_base += kGnoWarpSize) {
            NSE_WARP_BEGIN(ctx, lane) {
                const uint32_t oid = o_base + lane;
                if (oid < total_out) {
                    ctx.mark_active();
                    const uint32_t i = oid / k_tile;
                    const uint32_t kl = oid % k_tile;
                    int64_t acc = 0;
                    for (uint32_t t = 0u; t < r; ++t) {
                        const uint32_t u_pos = 6u + (i * r + t) * u_elem_sz;
                        const int64_t uit = u_is_i16
                            ? int64_t(int16_t(ctx.ld_global_u16_le(src + u_pos)))
                            : int64_t(int32_t(ctx.ld_global_u32_le(src + u_pos)));
                        if (uit != 0) {
                            acc += uit * ctx.ld_smem_i64(smem.proj_vx, t * k_tile + kl);
                        }
                    }
                    ctx.st_smem_i64(smem.acc_tile, oid, acc);
                }
            } NSE_WARP_END(ctx);
        }

        for (uint32_t d_base = 0u; d_base < nnz_delta; d_base += kGnoWarpSize) {
            NSE_WARP_BEGIN(ctx, lane) {
                const uint32_t d = d_base + lane;
                if (d < nnz_delta) {
                    ctx.mark_active();
                    const uint32_t dpos = delta_base + d * d_elem_sz;
                    const uint32_t off = ctx.ld_global_u16_le(src + dpos);
                    const int64_t dv = d_is_i16
                        ? int64_t(int16_t(ctx.ld_global_u16_le(src + dpos + 2u)))
                        : int64_t(int32_t(ctx.ld_global_u32_le(src + dpos + 2u)));
                    const uint32_t i = off / cols;
                    const uint32_t c = off % cols;
                    if (i >= num_rows) {
                        smem.ok = 0u;
                    } else {
                        for (uint32_t kl = 0u; kl < k_tile; ++kl) {
                            const uint8_t xb = ctx.ld_global_u8(args.X + size_t(c) * K + (k0 + kl));
                            const int64_t prod = dv * int64_t(dev_signed_byte(xb));
                            ctx.atomic_add_smem_i64(smem.acc_tile, i * k_tile + kl, prod);
                        }
                    }
                }
            } NSE_WARP_END(ctx);
            if (smem.ok == 0u) return false;
        }

        for (uint32_t o_base = 0u; o_base < total_out; o_base += kGnoWarpSize) {
            NSE_WARP_BEGIN(ctx, lane) {
                const uint32_t oid = o_base + lane;
                if (oid < total_out) {
                    ctx.mark_active();
                    const uint32_t i = oid / k_tile;
                    const uint32_t kl = oid % k_tile;
                    const int64_t num = ctx.ld_smem_i64(smem.acc_tile, oid);
                    if ((num % lr.denom) != 0) {
                        smem.ok = 0u;
                    } else {
                        ctx.atomic_add_global_i64(
                            args.Y + size_t(first_row + i) * K + (k0 + kl), num / lr.denom);
                    }
                }
            } NSE_WARP_END(ctx);
            if (smem.ok == 0u) return false;
        }
    }
    return true;
}

// ============================================================================
// KERNEL 3: gno_warp_fused_blocklz_gemm
// Warp-cooperative streaming BlockLz decode-and-accumulate using coalesced
// shared-memory compressed staging + 4 KiB shared-memory ring buffer.
// 0 B decompressed global-memory writeback!
// ============================================================================
template <typename WarpCtx>
NSE_HD inline void blocklz_flush_ready_rows(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                            uint32_t expected_len,
                                            GnoBlockLzSharedState& smem) noexcept {
    const uint32_t cols = args.cols;
    const uint32_t K = args.K;
    while (smem.op >= smem.next_flush && smem.flushed < expected_len) {
        const uint32_t seg = smem.next_flush - smem.flushed;
        const uint32_t win_off = smem.flushed;
        const uint32_t r = smem.cur_row;
        const uint32_t c = smem.cur_col;

        if (K <= kGnoWarpSize && (kGnoWarpSize % K) == 0u) {
            const uint32_t rows_per_wave = kGnoWarpSize / K;
            NSE_WARP_BEGIN(ctx, lane) {
                ctx.mark_active();
                ctx.st_smem_i64(smem.reduce_buf, lane, 0);
            } NSE_WARP_END(ctx);

            for (uint32_t i_base = 0u; i_base < seg; i_base += rows_per_wave) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t i_loc = lane / K;
                    const uint32_t k_loc = lane % K;
                    const uint32_t i = i_base + i_loc;
                    if (i < seg) {
                        ctx.mark_active();
                        const int64_t av = int64_t(dev_signed_byte(ctx.ld_smem_u8(smem.win, win_off + i)));
                        const int64_t xv = int64_t(dev_signed_byte(
                            ctx.ld_global_u8(args.X + size_t(c + i) * K + k_loc)));
                        const int64_t prev = ctx.ld_smem_i64(smem.reduce_buf, lane);
                        ctx.st_smem_i64(smem.reduce_buf, lane, prev + av * xv);
                    }
                } NSE_WARP_END(ctx);
            }

            for (uint32_t stride = kGnoWarpSize >> 1; stride >= K; stride >>= 1) {
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane < stride) {
                        ctx.mark_active();
                        const int64_t a = ctx.ld_smem_i64(smem.reduce_buf, lane);
                        const int64_t b = ctx.ld_smem_i64(smem.reduce_buf, lane + stride);
                        ctx.st_smem_i64(smem.reduce_buf, lane, a + b);
                    }
                } NSE_WARP_END(ctx);
            }

            NSE_WARP_BEGIN(ctx, lane) {
                if (lane < K) {
                    ctx.mark_active();
                    const int64_t sum = ctx.ld_smem_i64(smem.reduce_buf, lane);
                    if (sum != 0) {
                        ctx.atomic_add_global_i64(args.Y + size_t(r) * K + lane, sum);
                    }
                }
            } NSE_WARP_END(ctx);
        } else {
            for (uint32_t k = 0u; k < K; ++k) {
                NSE_WARP_BEGIN(ctx, lane) {
                    ctx.mark_active();
                    ctx.st_smem_i64(smem.reduce_buf, lane, 0);
                } NSE_WARP_END(ctx);

                for (uint32_t i_base = 0u; i_base < seg; i_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t i = i_base + lane;
                        if (i < seg) {
                            ctx.mark_active();
                            const int64_t av = int64_t(dev_signed_byte(ctx.ld_smem_u8(smem.win, win_off + i)));
                            const int64_t xv = int64_t(dev_signed_byte(
                                ctx.ld_global_u8(args.X + size_t(c + i) * K + k)));
                            const int64_t prev = ctx.ld_smem_i64(smem.reduce_buf, lane);
                            ctx.st_smem_i64(smem.reduce_buf, lane, prev + av * xv);
                        }
                    } NSE_WARP_END(ctx);
                }
                const int64_t sum = warp_reduce_sum_smem_i64(ctx, smem.reduce_buf);
                NSE_WARP_BEGIN(ctx, lane) {
                    if (lane == 0u && sum != 0) {
                        ctx.mark_active();
                        ctx.atomic_add_global_i64(args.Y + size_t(r) * K + k, sum);
                    }
                } NSE_WARP_END(ctx);
            }
        }

        NSE_WARP_BEGIN(ctx, lane) {
            if (lane == 0u) {
                ctx.mark_active();
                smem.flushed = smem.next_flush;
                smem.cur_col += seg;
                if (smem.cur_col == cols) {
                    smem.cur_col = 0u;
                    ++smem.cur_row;
                }
                smem.next_flush = dev_min_u32(expected_len, smem.flushed + (cols - smem.cur_col));
            }
        } NSE_WARP_END(ctx);
    }
}

template <typename WarpCtx>
NSE_HD inline bool gno_warp_fused_blocklz_gemm(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                               uint32_t page_idx,
                                               GnoBlockLzSharedState& smem) noexcept {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        args.cols == 0u || args.K == 0u || page_idx >= args.num_pages) {
        return false;
    }
    const GnoExtentDesc& ext = args.extents[page_idx];
    if (ext.codec_mode != kGnoCodecBlockLz ||
        ext.compressed_bytes == 0u || ext.compressed_bytes > kGnoPageSize ||
        ext.logical_bytes == 0u || ext.logical_bytes > kGnoPageSize) {
        return false;
    }

    const uint8_t* src = args.arena_base + ext.arena_offset;
    const uint32_t src_len = ext.compressed_bytes;
    const uint32_t expected_len = ext.logical_bytes;
    const uint64_t page_start = uint64_t(page_idx) * uint64_t(args.page_size);
    const uint32_t cols = args.cols;

    ctx.record_smem_footprint(uint32_t(sizeof(GnoBlockLzSharedState)));

    // Coalesced warp-cooperative stage of compressed payload into shared memory
    // (eliminates per-token uncoalesced 128B HBM reads during LZ77 parsing!).
    for (uint32_t i_base = 0u; i_base < src_len; i_base += kGnoWarpSize) {
        NSE_WARP_BEGIN(ctx, lane) {
            const uint32_t i = i_base + lane;
            if (i < src_len) {
                ctx.mark_active();
                const uint8_t b = ctx.ld_global_u8(src + i);
                ctx.st_smem_u8(smem.comp_buf, i, b);
            }
        } NSE_WARP_END(ctx);
    }

    NSE_WARP_BEGIN(ctx, lane) {
        if (lane == 0u) {
            ctx.mark_active();
            smem.ip = 0u;
            smem.op = 0u;
            smem.flushed = 0u;
            smem.cur_row = uint32_t(page_start / cols);
            smem.cur_col = uint32_t(page_start % cols);
            smem.next_flush = dev_min_u32(expected_len, cols - smem.cur_col);
            smem.ok = 1u;
        }
    } NSE_WARP_END(ctx);

    while (smem.ip < src_len) {
        NSE_WARP_BEGIN(ctx, lane) {
            if (lane == 0u) {
                ctx.mark_active();
                const uint8_t tok = ctx.ld_smem_u8(smem.comp_buf, smem.ip);
                smem.ip += 1u;
                if ((tok & 0x80u) == 0u) {
                    const uint32_t run = uint32_t(tok) + 1u;
                    if (smem.ip + run > src_len || smem.op + run > expected_len) {
                        smem.ok = 0u;
                    } else {
                        smem.tok_is_match = 0u;
                        smem.tok_len = run;
                        smem.tok_dist = 0u;
                    }
                } else {
                    if (smem.ip + 2u > src_len) {
                        smem.ok = 0u;
                    } else {
                        const uint32_t mlen = 3u + uint32_t(tok & 0x7Fu);
                        const uint32_t d0 = uint32_t(ctx.ld_smem_u8(smem.comp_buf, smem.ip));
                        const uint32_t d1 = uint32_t(ctx.ld_smem_u8(smem.comp_buf, smem.ip + 1u));
                        const uint32_t dist = d0 | (d1 << 8);
                        smem.ip += 2u;
                        if (dist == 0u || dist > smem.op || smem.op + mlen > expected_len) {
                            smem.ok = 0u;
                        } else {
                            smem.tok_is_match = 1u;
                            smem.tok_len = mlen;
                            smem.tok_dist = dist;
                        }
                    }
                }
            }
        } NSE_WARP_END(ctx);
        if (smem.ok == 0u) return false;

        const uint32_t op0 = smem.op;
        const uint32_t len = smem.tok_len;
        if (smem.tok_is_match == 0u) {
            const uint32_t ip0 = smem.ip;
            for (uint32_t j_base = 0u; j_base < len; j_base += kGnoWarpSize) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t j = j_base + lane;
                    if (j < len) {
                        ctx.mark_active();
                        const uint8_t b = ctx.ld_smem_u8(smem.comp_buf, ip0 + j);
                        ctx.st_smem_u8(smem.win, op0 + j, b);
                    }
                } NSE_WARP_END(ctx);
            }
            NSE_WARP_BEGIN(ctx, lane) {
                if (lane == 0u) {
                    ctx.mark_active();
                    smem.ip += len;
                    smem.op += len;
                }
            } NSE_WARP_END(ctx);
        } else {
            const uint32_t dist = smem.tok_dist;
            if (dist == 1u) {
                for (uint32_t j_base = 0u; j_base < len; j_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t j = j_base + lane;
                        if (j < len) {
                            ctx.mark_active();
                            const uint8_t b = ctx.ld_smem_u8(smem.win, op0 - 1u);
                            ctx.st_smem_u8(smem.win, op0 + j, b);
                        }
                    } NSE_WARP_END(ctx);
                }
            } else if (dist >= len) {
                for (uint32_t j_base = 0u; j_base < len; j_base += kGnoWarpSize) {
                    NSE_WARP_BEGIN(ctx, lane) {
                        const uint32_t j = j_base + lane;
                        if (j < len) {
                            ctx.mark_active();
                            const uint8_t b = ctx.ld_smem_u8(smem.win, op0 - dist + j);
                            ctx.st_smem_u8(smem.win, op0 + j, b);
                        }
                    } NSE_WARP_END(ctx);
                }
            } else {
                uint32_t rem = len;
                uint32_t dst_i = op0;
                while (rem > 0u) {
                    const uint32_t chunk = dev_min_u32(rem, dist);
                    for (uint32_t j_base = 0u; j_base < chunk; j_base += kGnoWarpSize) {
                        NSE_WARP_BEGIN(ctx, lane) {
                            const uint32_t j = j_base + lane;
                            if (j < chunk) {
                                ctx.mark_active();
                                const uint8_t b = ctx.ld_smem_u8(smem.win, dst_i - dist + j);
                                ctx.st_smem_u8(smem.win, dst_i + j, b);
                            }
                        } NSE_WARP_END(ctx);
                    }
                    dst_i += chunk;
                    rem -= chunk;
                }
            }
            NSE_WARP_BEGIN(ctx, lane) {
                if (lane == 0u) {
                    ctx.mark_active();
                    smem.op += len;
                }
            } NSE_WARP_END(ctx);
        }

        if (smem.op >= smem.next_flush) {
            blocklz_flush_ready_rows(ctx, args, expected_len, smem);
        }
    }

    if (smem.op != expected_len) return false;
    if (smem.flushed < expected_len) {
        blocklz_flush_ready_rows(ctx, args, expected_len, smem);
    }
    return true;
}

// Raw page fallback kernel (for heterogeneous pages in unified CUDA dispatch)
template <typename WarpCtx>
NSE_HD inline bool gno_warp_raw_page_gemm(WarpCtx& ctx, const GnoDeviceGemmArgs& args,
                                          uint32_t page_idx, int64_t* reduce_buf) noexcept {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        args.cols == 0u || args.K == 0u || page_idx >= args.num_pages) {
        return false;
    }
    const GnoExtentDesc& ext = args.extents[page_idx];
    if (ext.codec_mode != kGnoCodecRaw || ext.compressed_bytes != ext.logical_bytes) {
        return false;
    }
    const uint8_t* src = args.arena_base + ext.arena_offset;
    const uint32_t len = ext.logical_bytes;
    const uint64_t page_start = uint64_t(page_idx) * uint64_t(args.page_size);
    const uint32_t cols = args.cols;
    const uint32_t K = args.K;

    uint32_t off = 0u;
    while (off < len) {
        const uint64_t gpos = page_start + off;
        const uint32_t r = uint32_t(gpos / cols);
        const uint32_t c = uint32_t(gpos % cols);
        const uint32_t seg = dev_min_u32(len - off, cols - c);
        for (uint32_t k = 0u; k < K; ++k) {
            NSE_WARP_BEGIN(ctx, lane) {
                ctx.mark_active();
                ctx.st_smem_i64(reduce_buf, lane, 0);
            } NSE_WARP_END(ctx);
            for (uint32_t i_base = 0u; i_base < seg; i_base += kGnoWarpSize) {
                NSE_WARP_BEGIN(ctx, lane) {
                    const uint32_t i = i_base + lane;
                    if (i < seg) {
                        ctx.mark_active();
                        const int64_t av = int64_t(dev_signed_byte(ctx.ld_global_u8(src + off + i)));
                        const int64_t xv = int64_t(dev_signed_byte(
                            ctx.ld_global_u8(args.X + size_t(c + i) * K + k)));
                        const int64_t prev = ctx.ld_smem_i64(reduce_buf, lane);
                        ctx.st_smem_i64(reduce_buf, lane, prev + av * xv);
                    }
                } NSE_WARP_END(ctx);
            }
            const int64_t sum = warp_reduce_sum_smem_i64(ctx, reduce_buf);
            NSE_WARP_BEGIN(ctx, lane) {
                if (lane == 0u && sum != 0) {
                    ctx.mark_active();
                    ctx.atomic_add_global_i64(args.Y + size_t(r) * K + k, sum);
                }
            } NSE_WARP_END(ctx);
        }
        off += seg;
    }
    return true;
}

} // namespace gno_dev

// Host-callable CUDA launch wrapper (implemented in cuda/gno_direct_gemm_kernels.cu
// when built with -DNSE_ENABLE_CUDA=ON for Issue #1 physical GPU validation).
bool launch_gno_direct_gemm_cuda(const GnoDeviceGemmArgs& args,
                                 const GnoDeviceLowRankDesc& lr,
                                 uint32_t* d_status,
                                 void* cuda_stream = nullptr);

} // namespace nse
