#pragma once
#include "gno_device_kernels.h"
#include "gno_hybrid_codec.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nse {

// ============================================================================
// Deterministic Warp-32 / 128B-Coalesced HBM / 32-Bank Shared-Memory Profiler
// ============================================================================
// Executes the EXACT same NSE_HD kernel functions from gno_device_kernels.h
// across all 32 lanes in deterministic SIMT lockstep while instrumenting:
//   - Exact 128-byte coalesced HBM read/write transactions (per warp instruction)
//   - Exact decompressed HBM writeback bytes (0 B invariant for all 3 fused kernels)
//   - Exact shared-memory footprint (bytes/block) & 32-bank conflict count
//     (4-byte banks; 64-bit accesses split into 16-lane half-warp phases as on
//     Volta/Ampere/Hopper; same-word reads broadcast with 0 conflicts)
//   - Exact active-lane utilization (%)
//   - Analytical HBM-bandwidth speedup (roofline traffic ratio vs naive
//     decompress-to-HBM-then-GEMM baseline; NOT physical GPU wall-clock time).

struct GnoWarpProfile {
    uint64_t warp_waves = 0u;
    uint64_t active_lane_slots = 0u;
    uint64_t total_lane_slots = 0u;
    uint64_t hbm_read_tx_128b = 0u;
    uint64_t hbm_write_tx_128b = 0u;
    uint64_t hbm_read_bytes_coalesced = 0u;
    uint64_t hbm_write_bytes_coalesced = 0u;
    uint64_t decompressed_hbm_writeback_bytes = 0u;
    uint64_t smem_access_waves = 0u;
    uint64_t smem_bank_conflicts = 0u;
    uint32_t smem_footprint_bytes = 0u;
    uint32_t kernel_launches = 0u;

    double active_lane_utilization_pct() const noexcept {
        return (total_lane_slots > 0u)
                   ? (100.0 * double(active_lane_slots) / double(total_lane_slots))
                   : 0.0;
    }

    uint64_t total_hbm_bytes() const noexcept {
        return hbm_read_bytes_coalesced + hbm_write_bytes_coalesced;
    }

    void merge(const GnoWarpProfile& o) noexcept {
        warp_waves += o.warp_waves;
        active_lane_slots += o.active_lane_slots;
        total_lane_slots += o.total_lane_slots;
        hbm_read_tx_128b += o.hbm_read_tx_128b;
        hbm_write_tx_128b += o.hbm_write_tx_128b;
        hbm_read_bytes_coalesced += o.hbm_read_bytes_coalesced;
        hbm_write_bytes_coalesced += o.hbm_write_bytes_coalesced;
        decompressed_hbm_writeback_bytes += o.decompressed_hbm_writeback_bytes;
        smem_access_waves += o.smem_access_waves;
        smem_bank_conflicts += o.smem_bank_conflicts;
        if (o.smem_footprint_bytes > smem_footprint_bytes) {
            smem_footprint_bytes = o.smem_footprint_bytes;
        }
        if (o.kernel_launches > kernel_launches) {
            kernel_launches = o.kernel_launches;
        }
    }
};

struct GnoWarpSimComparison {
    GnoWarpProfile fused;
    GnoWarpProfile baseline;
    double analytical_hbm_speedup = 1.0; // baseline.total_hbm_bytes / fused.total_hbm_bytes
    double hbm_traffic_reduction_pct = 0.0;
};

// Instrumented deterministic Warp-32 CPU simulation context implementing the
// exact same WarpCtx interface as gno_dev::CudaWarpCtx.
class SimWarpCtx {
public:
    explicit SimWarpCtx(const void* smem_base_ptr = nullptr) noexcept
        : smem_base_(reinterpret_cast<uintptr_t>(smem_base_ptr)) {}

    void set_smem_base(const void* smem_base_ptr) noexcept {
        smem_base_ = reinterpret_cast<uintptr_t>(smem_base_ptr);
    }

    const GnoWarpProfile& profile() const noexcept { return prof_; }
    GnoWarpProfile& profile_mut() noexcept { return prof_; }

    void reset_profile() noexcept { prof_ = GnoWarpProfile{}; }

    uint32_t lane_id() const noexcept { return cur_lane_; }

    void begin_wave() {
        active_mask_ = 0u;
        lane_rd_idx_.fill(0u);
        lane_wr_idx_.fill(0u);
        lane_sm_idx_.fill(0u);
        max_rd_ops_ = 0u;
        max_wr_ops_ = 0u;
        max_sm_ops_ = 0u;
    }

    void set_lane(uint32_t lane) noexcept { cur_lane_ = lane; }

    void mark_active() noexcept { active_mask_ |= (uint32_t(1u) << cur_lane_); }

    // Per-lane register accumulator + __shfl_down_sync warp-shuffle semantics
    void set_acc_i64(int64_t v) noexcept { lane_acc_[cur_lane_] = v; }
    int64_t get_acc_i64() const noexcept { return lane_acc_[cur_lane_]; }
    void snapshot_acc_for_shfl() noexcept { shfl_snap_ = lane_acc_; }
    int64_t shfl_down_i64(int64_t v, uint32_t delta) const noexcept {
        const uint32_t src = cur_lane_ + delta;
        return (src < kGnoWarpSize) ? shfl_snap_[src] : v;
    }

    void record_smem_footprint(uint32_t bytes) noexcept {
        if (bytes > prof_.smem_footprint_bytes) {
            prof_.smem_footprint_bytes = bytes;
        }
    }

    void end_wave() {
        ++prof_.warp_waves;
        prof_.total_lane_slots += kGnoWarpSize;
        uint32_t m = active_mask_;
        uint32_t active_cnt = 0u;
        while (m != 0u) {
            active_cnt += (m & 1u);
            m >>= 1;
        }
        prof_.active_lane_slots += active_cnt;

        // 1. Coalesce global reads per instruction step into unique 128-byte cache lines
        for (uint32_t op = 0u; op < max_rd_ops_; ++op) {
            auto& lines = rd_lines_[op];
            if (lines.empty()) continue;
            std::sort(lines.begin(), lines.end());
            const size_t uniq = size_t(std::unique(lines.begin(), lines.end()) - lines.begin());
            prof_.hbm_read_tx_128b += uint64_t(uniq);
            prof_.hbm_read_bytes_coalesced += uint64_t(uniq) * 128u;
            lines.clear();
        }

        // 2. Coalesce global writes per instruction step into unique 128-byte cache lines
        for (uint32_t op = 0u; op < max_wr_ops_; ++op) {
            auto& lines = wr_lines_[op];
            if (lines.empty()) continue;
            std::sort(lines.begin(), lines.end());
            const size_t uniq = size_t(std::unique(lines.begin(), lines.end()) - lines.begin());
            prof_.hbm_write_tx_128b += uint64_t(uniq);
            prof_.hbm_write_bytes_coalesced += uint64_t(uniq) * 128u;
            lines.clear();
        }

        // 3. Evaluate 32-bank shared-memory conflicts per instruction step
        if (max_sm_ops_ > 0u) {
            ++prof_.smem_access_waves;
            for (uint32_t op = 0u; op < max_sm_ops_; ++op) {
                auto& accs = sm_accs_[op];
                if (accs.empty()) continue;
                prof_.smem_bank_conflicts += count_bank_conflicts(accs);
                accs.clear();
            }
        }
    }

    // --- Global memory loads/stores (with exact 128B line tracking) ---
    uint8_t ld_global_u8(const uint8_t* p) {
        record_global_read(p, 1u);
        return *p;
    }
    int8_t ld_global_i8(const int8_t* p) {
        record_global_read(p, 1u);
        return *p;
    }
    uint16_t ld_global_u16_le(const uint8_t* p) {
        record_global_read(p, 2u);
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    }
    uint32_t ld_global_u32_le(const uint8_t* p) {
        record_global_read(p, 4u);
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    int64_t ld_global_i64(const int64_t* p) {
        record_global_read(p, 8u);
        return *p;
    }
    void st_global_u8_decompressed(uint8_t* p, uint8_t v) {
        record_global_write(p, 1u);
        prof_.decompressed_hbm_writeback_bytes += 1u;
        *p = v;
    }
    void atomic_add_global_i64(int64_t* p, int64_t v) {
        record_global_write(p, 8u);
        *p += v;
    }

    // --- Shared memory loads/stores (with exact 32-bank conflict tracking) ---
    uint8_t ld_smem_u8(const uint8_t* base, uint32_t idx) {
        record_smem_access(base + idx, false);
        return base[idx];
    }
    void st_smem_u8(uint8_t* base, uint32_t idx, uint8_t v) {
        record_smem_access(base + idx, false);
        base[idx] = v;
    }
    int32_t ld_smem_i32(const int32_t* base, uint32_t idx) {
        record_smem_access(base + idx, false);
        return base[idx];
    }
    void st_smem_i32(int32_t* base, uint32_t idx, int32_t v) {
        record_smem_access(base + idx, false);
        base[idx] = v;
    }
    uint32_t ld_smem_u32(const uint32_t* base, uint32_t idx) {
        record_smem_access(base + idx, false);
        return base[idx];
    }
    void st_smem_u32(uint32_t* base, uint32_t idx, uint32_t v) {
        record_smem_access(base + idx, false);
        base[idx] = v;
    }
    int64_t ld_smem_i64(const int64_t* base, uint32_t idx) {
        record_smem_access(base + idx, true);
        return base[idx];
    }
    void st_smem_i64(int64_t* base, uint32_t idx, int64_t v) {
        record_smem_access(base + idx, true);
        base[idx] = v;
    }
    void atomic_add_smem_i64(int64_t* base, uint32_t idx, int64_t v) {
        record_smem_access(base + idx, true);
        base[idx] += v;
    }

private:
    struct SmemAcc {
        uint32_t word_addr; // 4-byte word index relative to smem_base_
        uint8_t lane;
        uint8_t is_64bit;
    };

    void record_global_read(const void* ptr, uint32_t nbytes) {
        const uint32_t op = lane_rd_idx_[cur_lane_]++;
        if (op >= rd_lines_.size()) rd_lines_.resize(op + 1u);
        if (op + 1u > max_rd_ops_) max_rd_ops_ = op + 1u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uint64_t line0 = uint64_t(addr >> 7);
        const uint64_t line1 = uint64_t((addr + nbytes - 1u) >> 7);
        rd_lines_[op].push_back(line0);
        if (line1 != line0) rd_lines_[op].push_back(line1);
    }

    void record_global_write(const void* ptr, uint32_t nbytes) {
        const uint32_t op = lane_wr_idx_[cur_lane_]++;
        if (op >= wr_lines_.size()) wr_lines_.resize(op + 1u);
        if (op + 1u > max_wr_ops_) max_wr_ops_ = op + 1u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uint64_t line0 = uint64_t(addr >> 7);
        const uint64_t line1 = uint64_t((addr + nbytes - 1u) >> 7);
        wr_lines_[op].push_back(line0);
        if (line1 != line0) wr_lines_[op].push_back(line1);
    }

    void record_smem_access(const void* ptr, bool is_64bit) {
        const uint32_t op = lane_sm_idx_[cur_lane_]++;
        if (op >= sm_accs_.size()) sm_accs_.resize(op + 1u);
        if (op + 1u > max_sm_ops_) max_sm_ops_ = op + 1u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t rel = (smem_base_ != 0u && addr >= smem_base_)
                                 ? uint32_t(addr - smem_base_)
                                 : uint32_t(addr & 0xFFFFu);
        sm_accs_[op].push_back(SmemAcc{rel >> 2, uint8_t(cur_lane_), uint8_t(is_64bit ? 1u : 0u)});
    }

    static uint64_t count_phase_conflicts(const std::array<uint32_t, 32>& bank_cnt,
                                          const std::array<std::array<uint32_t, 32>, 32>& bank_words) noexcept {
        uint32_t max_way = 0u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            if (bank_cnt[b] > max_way) max_way = bank_cnt[b];
        }
        (void)bank_words;
        return (max_way > 1u) ? uint64_t(max_way - 1u) : 0u;
    }

    static void add_word_to_bank(uint32_t word, std::array<uint32_t, 32>& bank_cnt,
                                 std::array<std::array<uint32_t, 32>, 32>& bank_words) noexcept {
        const uint32_t b = word & 31u;
        const uint32_t cnt = bank_cnt[b];
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (bank_words[b][i] == word) return; // Hardware broadcast: same word => 0 conflict
        }
        if (cnt < 32u) {
            bank_words[b][cnt] = word;
            bank_cnt[b] = cnt + 1u;
        }
    }

    static uint64_t count_bank_conflicts(const std::vector<SmemAcc>& accs) noexcept {
        bool any_64 = false;
        for (const auto& a : accs) {
            if (a.is_64bit != 0u) {
                any_64 = true;
                break;
            }
        }
        if (!any_64) {
            std::array<uint32_t, 32> bank_cnt{};
            std::array<std::array<uint32_t, 32>, 32> bank_words{};
            for (const auto& a : accs) {
                add_word_to_bank(a.word_addr, bank_cnt, bank_words);
            }
            return count_phase_conflicts(bank_cnt, bank_words);
        }
        // 64-bit shared memory accesses execute in two 16-lane half-warp phases
        // (lanes 0..15 and lanes 16..31), each touching word and word+1.
        uint64_t total_conflicts = 0u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            std::array<uint32_t, 32> bank_cnt{};
            std::array<std::array<uint32_t, 32>, 32> bank_words{};
            bool any_in_half = false;
            for (const auto& a : accs) {
                if ((a.lane >> 4) != half) continue;
                any_in_half = true;
                add_word_to_bank(a.word_addr, bank_cnt, bank_words);
                if (a.is_64bit != 0u) {
                    add_word_to_bank(a.word_addr + 1u, bank_cnt, bank_words);
                }
            }
            if (any_in_half) {
                total_conflicts += count_phase_conflicts(bank_cnt, bank_words);
            }
        }
        return total_conflicts;
    }

    uintptr_t smem_base_ = 0u;
    uint32_t cur_lane_ = 0u;
    uint32_t active_mask_ = 0u;
    std::array<int64_t, kGnoWarpSize> lane_acc_{};
    std::array<int64_t, kGnoWarpSize> shfl_snap_{};
    std::array<uint32_t, kGnoWarpSize> lane_rd_idx_{};
    std::array<uint32_t, kGnoWarpSize> lane_wr_idx_{};
    std::array<uint32_t, kGnoWarpSize> lane_sm_idx_{};
    uint32_t max_rd_ops_ = 0u;
    uint32_t max_wr_ops_ = 0u;
    uint32_t max_sm_ops_ = 0u;
    std::vector<std::vector<uint64_t>> rd_lines_;
    std::vector<std::vector<uint64_t>> wr_lines_;
    std::vector<std::vector<SmemAcc>> sm_accs_;
    GnoWarpProfile prof_{};
};

// ============================================================================
// Run Fused Warp-Cooperative Direct GEMM over all pages via SimWarpCtx
// ============================================================================
inline bool simulate_fused_direct_gemm(const GnoDeviceGemmArgs& args,
                                       const GnoDeviceLowRankDesc& lr,
                                       GnoWarpProfile& out_prof) {
    out_prof = GnoWarpProfile{};
    out_prof.kernel_launches = 1u;

    GnoBp4SharedState bp4_smem{};
    GnoLowRankSharedState lr_smem{};
    GnoBlockLzSharedState lz_smem{};

    for (uint32_t p = 0u; p < args.num_pages; ++p) {
        const uint8_t mode = args.extents[p].codec_mode;
        SimWarpCtx ctx;
        bool ok = false;
        if (mode == kGnoCodecBytePlaneDirect4) {
            ctx.set_smem_base(&bp4_smem);
            ok = gno_dev::gno_warp_byteplane_direct4_gemm(ctx, args, p, bp4_smem);
        } else if (mode == kGnoCodecLowRankPage) {
            ctx.set_smem_base(&lr_smem);
            ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, p, lr_smem);
        } else if (mode == kGnoCodecBlockLz) {
            ctx.set_smem_base(&lz_smem);
            ok = gno_dev::gno_warp_fused_blocklz_gemm(ctx, args, p, lz_smem);
        } else if (mode == kGnoCodecRaw) {
            ctx.set_smem_base(&lz_smem);
            ctx.record_smem_footprint(uint32_t(sizeof(lz_smem.reduce_buf)));
            ok = gno_dev::gno_warp_raw_page_gemm(ctx, args, p, lz_smem.reduce_buf);
        } else {
            return false;
        }
        if (!ok) return false;
        out_prof.merge(ctx.profile());
    }
    return true;
}

// ============================================================================
// Naive 2-Kernel Decompress-to-HBM-then-GEMM Baseline Simulator
// Kernel 1: reads compressed page from HBM, decodes, writes uncompressed 4 KiB
//           page to global HBM staging buffer.
// Kernel 2: reads uncompressed 4 KiB page + X from HBM, writes Y to HBM.
// Uses the exact same SimWarpCtx 128B coalescing & bank-conflict model.
// ============================================================================
inline bool simulate_naive_decompress_then_gemm(const GnoDeviceGemmArgs& args,
                                                const gno_hybrid::GnoLowRankBasis* lr_basis,
                                                int64_t* Y_out,
                                                GnoWarpProfile& out_prof) {
    out_prof = GnoWarpProfile{};
    out_prof.kernel_launches = 2u;

    const uint64_t total_bytes = uint64_t(args.rows) * uint64_t(args.cols);
    std::vector<uint8_t> hbm_staging(total_bytes, 0u);
    int64_t reduce_buf[kGnoWarpSize]{};

    for (uint32_t p = 0u; p < args.num_pages; ++p) {
        const GnoExtentDesc& ext = args.extents[p];
        const uint8_t* src = args.arena_base + ext.arena_offset;
        const uint32_t src_len = ext.compressed_bytes;
        const uint32_t page_len = ext.logical_bytes;
        const uint64_t page_start = uint64_t(p) * uint64_t(args.page_size);
        if (page_start + page_len > total_bytes) return false;

        // Decode page functionally into temporary buffer
        std::array<uint8_t, kGnoPageSize> decoded{};
        bool dec_ok = false;
        if (ext.codec_mode == kGnoCodecBytePlaneDirect4) {
            dec_ok = gno_hybrid::decode_byte_plane_direct4(src, src_len, decoded.data(), page_len);
        } else if (ext.codec_mode == kGnoCodecLowRankPage) {
            if (!lr_basis || !lr_basis->valid) return false;
            dec_ok = gno_hybrid::decode_lowrank_page(*lr_basis, src, src_len, decoded.data(), page_len);
        } else if (ext.codec_mode == kGnoCodecBlockLz) {
            dec_ok = gno_hybrid::decode_block_lz(src, src_len, decoded.data(), page_len);
        } else if (ext.codec_mode == kGnoCodecRaw) {
            if (src_len != page_len) return false;
            std::memcpy(decoded.data(), src, page_len);
            dec_ok = true;
        }
        if (!dec_ok) return false;

        // Kernel 1 (Decompress-to-HBM): coalesced read of compressed bytes + writeback of uncompressed page
        SimWarpCtx ctx1(decoded.data());
        ctx1.record_smem_footprint(kGnoPageSize);
        for (uint32_t i_base = 0u; i_base < src_len; i_base += kGnoWarpSize) {
            ctx1.begin_wave();
            for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                ctx1.set_lane(lane);
                const uint32_t i = i_base + lane;
                if (i < src_len) {
                    ctx1.mark_active();
                    (void)ctx1.ld_global_u8(src + i);
                }
            }
            ctx1.end_wave();
        }
        // Also read shared basis V if LowRank decode
        if (ext.codec_mode == kGnoCodecLowRankPage && lr_basis) {
            const uint32_t v_len = uint32_t(lr_basis->V.size());
            for (uint32_t i_base = 0u; i_base < v_len; i_base += kGnoWarpSize) {
                ctx1.begin_wave();
                for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                    ctx1.set_lane(lane);
                    const uint32_t i = i_base + lane;
                    if (i < v_len) {
                        ctx1.mark_active();
                        (void)ctx1.ld_global_i8(lr_basis->V.data() + i);
                    }
                }
                ctx1.end_wave();
            }
        }
        for (uint32_t i_base = 0u; i_base < page_len; i_base += kGnoWarpSize) {
            ctx1.begin_wave();
            for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                ctx1.set_lane(lane);
                const uint32_t i = i_base + lane;
                if (i < page_len) {
                    ctx1.mark_active();
                    ctx1.st_global_u8_decompressed(hbm_staging.data() + page_start + i, decoded[i]);
                }
            }
            ctx1.end_wave();
        }
        out_prof.merge(ctx1.profile());

        // Kernel 2 (Dense GEMM on decompressed HBM staging buffer)
        SimWarpCtx ctx2(reduce_buf);
        ctx2.record_smem_footprint(uint32_t(sizeof(reduce_buf)));
        const uint32_t cols = args.cols;
        const uint32_t K = args.K;
        uint32_t off = 0u;
        while (off < page_len) {
            const uint64_t gpos = page_start + off;
            const uint32_t r = uint32_t(gpos / cols);
            const uint32_t c = uint32_t(gpos % cols);
            const uint32_t seg = gno_dev::dev_min_u32(page_len - off, cols - c);

            if (K <= kGnoWarpSize && (kGnoWarpSize % K) == 0u) {
                const uint32_t rows_per_wave = kGnoWarpSize / K;
                ctx2.begin_wave();
                for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                    ctx2.set_lane(lane);
                    ctx2.mark_active();
                    ctx2.st_smem_i64(reduce_buf, lane, 0);
                }
                ctx2.end_wave();

                for (uint32_t i_base = 0u; i_base < seg; i_base += rows_per_wave) {
                    ctx2.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx2.set_lane(lane);
                        const uint32_t i = i_base + (lane / K);
                        const uint32_t k_loc = lane % K;
                        if (i < seg) {
                            ctx2.mark_active();
                            const int64_t av = int64_t(gno_dev::dev_signed_byte(
                                ctx2.ld_global_u8(hbm_staging.data() + page_start + off + i)));
                            const int64_t xv = int64_t(gno_dev::dev_signed_byte(
                                ctx2.ld_global_u8(args.X + size_t(c + i) * K + k_loc)));
                            const int64_t prev = ctx2.ld_smem_i64(reduce_buf, lane);
                            ctx2.st_smem_i64(reduce_buf, lane, prev + av * xv);
                        }
                    }
                    ctx2.end_wave();
                }

                for (uint32_t stride = kGnoWarpSize >> 1; stride >= K; stride >>= 1) {
                    ctx2.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx2.set_lane(lane);
                        if (lane < stride) {
                            ctx2.mark_active();
                            const int64_t a = ctx2.ld_smem_i64(reduce_buf, lane);
                            const int64_t b = ctx2.ld_smem_i64(reduce_buf, lane + stride);
                            ctx2.st_smem_i64(reduce_buf, lane, a + b);
                        }
                    }
                    ctx2.end_wave();
                }

                ctx2.begin_wave();
                for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                    ctx2.set_lane(lane);
                    if (lane < K) {
                        ctx2.mark_active();
                        const int64_t sum = ctx2.ld_smem_i64(reduce_buf, lane);
                        if (sum != 0) {
                            ctx2.atomic_add_global_i64(Y_out + size_t(r) * K + lane, sum);
                        }
                    }
                }
                ctx2.end_wave();
            } else {
                for (uint32_t k = 0u; k < K; ++k) {
                    ctx2.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx2.set_lane(lane);
                        ctx2.mark_active();
                        ctx2.st_smem_i64(reduce_buf, lane, 0);
                    }
                    ctx2.end_wave();

                    for (uint32_t i_base = 0u; i_base < seg; i_base += kGnoWarpSize) {
                        ctx2.begin_wave();
                        for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                            ctx2.set_lane(lane);
                            const uint32_t i = i_base + lane;
                            if (i < seg) {
                                ctx2.mark_active();
                                const int64_t av = int64_t(gno_dev::dev_signed_byte(
                                    ctx2.ld_global_u8(hbm_staging.data() + page_start + off + i)));
                                const int64_t xv = int64_t(gno_dev::dev_signed_byte(
                                    ctx2.ld_global_u8(args.X + size_t(c + i) * K + k)));
                                const int64_t prev = ctx2.ld_smem_i64(reduce_buf, lane);
                                ctx2.st_smem_i64(reduce_buf, lane, prev + av * xv);
                            }
                        }
                        ctx2.end_wave();
                    }
                    const int64_t sum = gno_dev::warp_reduce_sum_smem_i64(ctx2, reduce_buf);
                    ctx2.begin_wave();
                    for (uint32_t lane = 0u; lane < kGnoWarpSize; ++lane) {
                        ctx2.set_lane(lane);
                        if (lane == 0u && sum != 0) {
                            ctx2.mark_active();
                            ctx2.atomic_add_global_i64(Y_out + size_t(r) * K + k, sum);
                        }
                    }
                    ctx2.end_wave();
                }
            }
            off += seg;
        }
        out_prof.merge(ctx2.profile());
    }
    return true;
}

inline GnoWarpSimComparison compare_fused_vs_baseline(const GnoDeviceGemmArgs& args,
                                                      const GnoDeviceLowRankDesc& lr,
                                                      const gno_hybrid::GnoLowRankBasis* lr_basis,
                                                      std::vector<int64_t>& y_baseline_out,
                                                      bool& ok_out) {
    GnoWarpSimComparison cmp{};
    y_baseline_out.assign(size_t(args.rows) * args.K, 0);
    const bool ok_fused = simulate_fused_direct_gemm(args, lr, cmp.fused);
    const bool ok_base = simulate_naive_decompress_then_gemm(args, lr_basis, y_baseline_out.data(), cmp.baseline);
    ok_out = ok_fused && ok_base;
    if (ok_out && cmp.fused.total_hbm_bytes() > 0u) {
        cmp.analytical_hbm_speedup =
            double(cmp.baseline.total_hbm_bytes()) / double(cmp.fused.total_hbm_bytes());
        cmp.hbm_traffic_reduction_pct =
            100.0 * (1.0 - double(cmp.fused.total_hbm_bytes()) /
                               double(std::max<uint64_t>(1u, cmp.baseline.total_hbm_bytes())));
    }
    return cmp;
}

// ============================================================================
// Track A: Swizzled / Cooperative Fused Direct GEMM Simulator
// ============================================================================
inline bool simulate_fused_direct_gemm_swizzled(const GnoDeviceGemmArgs& args,
                                                const GnoDeviceLowRankDesc& lr,
                                                GnoWarpProfile& out_prof) {
    out_prof = GnoWarpProfile{};
    out_prof.kernel_launches = 1u;

    GnoBp4SwizzledSharedState bp4_smem{};
    GnoLowRankSharedState lr_smem{};
    GnoBlockLzCoopSharedState lz_smem{};

    for (uint32_t p = 0u; p < args.num_pages; ++p) {
        const uint8_t mode = args.extents[p].codec_mode;
        SimWarpCtx ctx;
        bool ok = false;
        if (mode == kGnoCodecBytePlaneDirect4) {
            ctx.set_smem_base(&bp4_smem);
            ok = gno_dev::gno_warp_byteplane_direct4_swizzled_gemm(ctx, args, p, bp4_smem);
        } else if (mode == kGnoCodecLowRankPage) {
            ctx.set_smem_base(&lr_smem);
            ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, p, lr_smem);
        } else if (mode == kGnoCodecBlockLz) {
            ctx.set_smem_base(&lz_smem);
            ok = gno_dev::gno_warp_fused_blocklz_coop_gemm(ctx, args, p, lz_smem);
        } else if (mode == kGnoCodecRaw) {
            ctx.set_smem_base(&lr_smem);
            ctx.record_smem_footprint(uint32_t(sizeof(lr_smem.reduce_buf)));
            ok = gno_dev::gno_warp_raw_page_gemm(ctx, args, p, lr_smem.reduce_buf);
        } else {
            return false;
        }
        if (!ok) return false;
        out_prof.merge(ctx.profile());
    }
    return true;
}

// ============================================================================
// Track A: Multi-Object Shared-Basis V*X Fused Batch LowRank Simulator
// ============================================================================
inline bool simulate_shared_basis_lowrank_batch(const GnoDeviceLowRankBatchArgs& batch,
                                                const GnoDeviceLowRankDesc& lr,
                                                uint32_t num_pages,
                                                GnoWarpProfile& out_prof) {
    out_prof = GnoWarpProfile{};
    out_prof.kernel_launches = 1u;

    GnoLowRankBatchSharedState smem{};
    for (uint32_t p = 0u; p < num_pages; ++p) {
        SimWarpCtx ctx(&smem);
        if (!gno_dev::gno_warp_shared_basis_lowrank_batch_gemm(ctx, batch, lr, p, smem)) {
            return false;
        }
        out_prof.merge(ctx.profile());
    }
    return true;
}

struct GnoLowRankBatchComparison {
    GnoWarpProfile fused_batch;         // 1 launch: shared V*X + staged X across M objects
    GnoWarpProfile independent_lowrank; // M independent gno_warp_lowrank_gemm launches
    GnoWarpProfile dense_baseline;      // M naive 2-kernel decompress-to-HBM-then-GEMM baselines
    double speedup_vs_independent = 1.0;
    double speedup_vs_dense = 1.0;
    double hbm_reduction_vs_independent_pct = 0.0;
    double hbm_reduction_vs_dense_pct = 0.0;
};

inline GnoLowRankBatchComparison compare_shared_basis_lowrank_batch(
    const GnoDeviceLowRankBatchArgs& batch,
    const GnoDeviceLowRankDesc& lr,
    const gno_hybrid::GnoLowRankBasis& lr_basis,
    uint32_t num_pages,
    std::vector<std::vector<int64_t>>& y_indep_out,
    std::vector<std::vector<int64_t>>& y_dense_out,
    bool& ok_out) {
    GnoLowRankBatchComparison cmp{};
    const uint32_t M = batch.num_objects;
    y_indep_out.assign(M, std::vector<int64_t>(size_t(batch.rows) * batch.K, 0));
    y_dense_out.assign(M, std::vector<int64_t>(size_t(batch.rows) * batch.K, 0));

    bool ok = simulate_shared_basis_lowrank_batch(batch, lr, num_pages, cmp.fused_batch);
    cmp.independent_lowrank = GnoWarpProfile{};
    cmp.independent_lowrank.kernel_launches = M;
    cmp.dense_baseline = GnoWarpProfile{};
    cmp.dense_baseline.kernel_launches = 2u * M;

    for (uint32_t m = 0u; ok && m < M; ++m) {
        GnoDeviceGemmArgs a_ind{};
        a_ind.arena_base = batch.objects[m].arena_base;
        a_ind.extents = batch.objects[m].extents;
        a_ind.X = batch.X;
        a_ind.Y = y_indep_out[m].data();
        a_ind.rows = batch.rows;
        a_ind.cols = batch.cols;
        a_ind.K = batch.K;
        a_ind.num_pages = batch.objects[m].num_pages;
        a_ind.page_size = batch.page_size;

        GnoWarpProfile p_ind{};
        GnoWarpProfile p_den{};
        ok = ok && simulate_fused_direct_gemm(a_ind, lr, p_ind);
        ok = ok && simulate_naive_decompress_then_gemm(a_ind, &lr_basis, y_dense_out[m].data(), p_den);
        cmp.independent_lowrank.merge(p_ind);
        cmp.dense_baseline.merge(p_den);
    }
    cmp.independent_lowrank.kernel_launches = M;
    cmp.dense_baseline.kernel_launches = 2u * M;
    ok_out = ok;
    if (ok && cmp.fused_batch.total_hbm_bytes() > 0u) {
        const double fb = double(cmp.fused_batch.total_hbm_bytes());
        const double ib = double(cmp.independent_lowrank.total_hbm_bytes());
        const double db = double(cmp.dense_baseline.total_hbm_bytes());
        cmp.speedup_vs_independent = ib / fb;
        cmp.speedup_vs_dense = db / fb;
        cmp.hbm_reduction_vs_independent_pct = 100.0 * (1.0 - fb / std::max(1.0, ib));
        cmp.hbm_reduction_vs_dense_pct = 100.0 * (1.0 - fb / std::max(1.0, db));
    }
    return cmp;
}

} // namespace nse
