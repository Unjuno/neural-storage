#pragma once
#include "bit_program.h"
#include "compute.h"
#include "coordinate.h"
#include "gno_abi.h"
#include "gno_hybrid_codec.h"
#include "storage_arena.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nse {

// ============================================================================
// Phase D.1 - D.6: GPU-Native OS Compressed Virtual Address Space (CVAS),
// Refcounted Best-Fit Compressed Extent Allocator with CoW & Sliding Compaction,
// 4-Band x 8-Slot Preemptive Tile Scheduler, Capability/Epoch/Pin-Drain Lifecycle,
// GPU-Initiated Command Ring, and Hypothetical Async I/O-Compute Overlap Model.
// ============================================================================

struct GnoTelemetry {
    uint64_t tlb_hits = 0;
    uint64_t tlb_misses = 0;
    uint64_t tlb_epoch_shootdowns = 0;
    uint64_t rights_rejections = 0;
    uint64_t stale_handle_rejections = 0;
    uint64_t crc_rejections = 0;
    uint64_t direct_tiles_executed = 0;
    uint64_t direct_neural_tiles = 0;
    uint64_t direct_sparse_tiles = 0;
    uint64_t direct_lowrank_tiles = 0;
    uint64_t direct_byteplane_tiles = 0;
    uint64_t direct_byteplane4_tiles = 0;
    uint64_t fused_blocklz_tiles = 0;
    uint64_t fallback_tiles_executed = 0;
    uint64_t jobs_submitted = 0;
    uint64_t jobs_completed = 0;
    uint64_t jobs_cancelled = 0;
    uint64_t cow_updates = 0;
    uint64_t cow_pages_reencoded = 0;
    uint64_t cow_pages_shared = 0;
    uint64_t cow_compressed_bytes_written = 0;
    uint64_t cow_logical_bytes_if_full_rewrite = 0;
    uint64_t compactions = 0;
    uint64_t compaction_moved_bytes = 0;
    uint64_t retired_slots_permanent = 0;
    uint64_t dedup_hits = 0;
    uint64_t dedup_saved_bytes = 0;
    uint64_t shared_extents = 0;
    uint64_t prepared_gemm_jobs = 0;
    uint64_t lowrank_vx_hits = 0;
    uint64_t lowrank_vx_misses = 0;
};

using GnoCvasStats = GnoTelemetry;

// Exact, zero-collision content-addressed compressed page deduplication key & index.
// Maps (codec_mode, compressed_bytes, raw_crc32, payload_crc32) -> live extent IDs.
// Callers MUST verify full descriptor compatibility and byte-for-byte payload equality
// before sharing any physical extent so hash collisions can never cause corruption.
struct PageDedupKey {
    uint8_t codec_mode = 0;
    uint32_t compressed_bytes = 0;
    uint32_t raw_crc32 = 0;
    uint32_t payload_crc32 = 0;

    bool operator==(const PageDedupKey& o) const noexcept {
        return codec_mode == o.codec_mode &&
               compressed_bytes == o.compressed_bytes &&
               raw_crc32 == o.raw_crc32 &&
               payload_crc32 == o.payload_crc32;
    }
};

struct PageDedupKeyHash {
    size_t operator()(const PageDedupKey& k) const noexcept {
        uint64_t h = uint64_t(k.codec_mode) * UINT64_C(0x9E3779B97F4A7C15);
        h ^= uint64_t(k.compressed_bytes) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
        h ^= uint64_t(k.raw_crc32) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
        h ^= uint64_t(k.payload_crc32) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
        return size_t(h);
    }
};

class PageDedupIndex {
public:
    using Bucket = std::vector<uint64_t>;

    const Bucket* find_candidates(const PageDedupKey& key) const noexcept {
        auto it = map_.find(key);
        return (it == map_.end() || it->second.empty()) ? nullptr : &it->second;
    }

    void insert(const PageDedupKey& key, uint64_t eid) {
        auto& vec = map_[key];
        if (std::find(vec.begin(), vec.end(), eid) == vec.end()) {
            vec.push_back(eid);
        }
    }

    void erase(const PageDedupKey& key, uint64_t eid) {
        auto it = map_.find(key);
        if (it == map_.end()) return;
        auto& vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), eid), vec.end());
        if (vec.empty()) {
            map_.erase(it);
        }
    }

    void clear() { map_.clear(); }
    size_t bucket_count() const noexcept { return map_.size(); }

private:
    std::unordered_map<PageDedupKey, Bucket, PageDedupKeyHash> map_;
};

// Reusable input matrix with lazy on-demand column prefix-sum materialization
// (full, stride-2, stride-4) and shared-basis ExactLowRank V*X projection cache
// for cross-object / multi-ASID / multi-head direct GEMM reuse (Phase C.2).
struct PreparedGemmInput {
    static constexpr uint8_t kPlaneFullMask    = 1u << 0;
    static constexpr uint8_t kPlaneStride2Mask = 1u << 1;
    static constexpr uint8_t kPlaneStride4Mask = 1u << 2;

    struct LowRankBasisKey {
        uint32_t rank = 0;
        uint32_t cols = 0;
        int64_t denom = 1;
        int64_t raw_denom = 1;
        uint32_t v_crc32 = 0;

        bool operator==(const LowRankBasisKey& o) const noexcept {
            return rank == o.rank && cols == o.cols && denom == o.denom &&
                   raw_denom == o.raw_denom && v_crc32 == o.v_crc32;
        }
    };

    struct LowRankBasisKeyHash {
        size_t operator()(const LowRankBasisKey& k) const noexcept {
            uint64_t h = uint64_t(k.rank) * UINT64_C(0x9E3779B97F4A7C15);
            h ^= uint64_t(k.cols) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
            h ^= uint64_t(k.denom) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
            h ^= uint64_t(k.raw_denom) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
            h ^= uint64_t(k.v_crc32) + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };

    struct LowRankVxEntry {
        std::vector<int8_t> basis_V; // exact V bytes for zero-collision check
        std::vector<int64_t> vx;     // rank x batch_cols (row-major)
    };

    uint32_t cols = 0;
    uint32_t batch_cols = 0;
    std::vector<uint8_t> x_bytes;                            // row-major (cols x K)
    mutable uint8_t ready_mask = 0u;                         // bitmask of materialized prefix planes
    mutable std::vector<int64_t> prefix_full;                // K x (cols + 1)
    mutable std::vector<int64_t> prefix_even;                // K x (cols + 1)
    mutable std::vector<int64_t> prefix_odd;                 // K x (cols + 1)
    mutable std::array<std::vector<int64_t>, 4> prefix_mod4; // 4 x (K x (cols + 1))
    mutable std::unordered_map<LowRankBasisKey, std::vector<std::shared_ptr<const LowRankVxEntry>>,
                               LowRankBasisKeyHash>
        lowrank_vx_cache;
    mutable uint64_t lowrank_vx_hits = 0;
    mutable uint64_t lowrank_vx_misses = 0;

    bool valid() const noexcept {
        return cols > 0u && batch_cols > 0u &&
               x_bytes.size() == size_t(cols) * size_t(batch_cols);
    }

    bool has_full_prefix() const noexcept { return (ready_mask & kPlaneFullMask) != 0u; }
    bool has_stride2_prefix() const noexcept { return (ready_mask & kPlaneStride2Mask) != 0u; }
    bool has_stride4_prefix() const noexcept { return (ready_mask & kPlaneStride4Mask) != 0u; }

    uint32_t materialized_plane_count() const noexcept {
        return (has_full_prefix() ? 1u : 0u) +
               (has_stride2_prefix() ? 2u : 0u) +
               (has_stride4_prefix() ? 4u : 0u);
    }

    size_t lowrank_vx_cache_entries() const noexcept {
        size_t n = 0;
        for (const auto& kv : lowrank_vx_cache) n += kv.second.size();
        return n;
    }

    const int64_t* ensure_full_prefix() const {
        if ((ready_mask & kPlaneFullMask) != 0u) return prefix_full.data();
        const size_t stride = size_t(cols) + 1u;
        prefix_full.assign(size_t(batch_cols) * stride, 0);
        const auto* Xs = reinterpret_cast<const int8_t*>(x_bytes.data());
        for (uint32_t k = 0; k < batch_cols; ++k) {
            int64_t* pf = prefix_full.data() + size_t(k) * stride;
            int64_t sf = 0;
            uint32_t c = 0;
            for (; c + 4u <= cols; c += 4u) {
                sf += int64_t(Xs[size_t(c + 0u) * batch_cols + k]); pf[c + 1u] = sf;
                sf += int64_t(Xs[size_t(c + 1u) * batch_cols + k]); pf[c + 2u] = sf;
                sf += int64_t(Xs[size_t(c + 2u) * batch_cols + k]); pf[c + 3u] = sf;
                sf += int64_t(Xs[size_t(c + 3u) * batch_cols + k]); pf[c + 4u] = sf;
            }
            for (; c < cols; ++c) {
                sf += int64_t(Xs[size_t(c) * batch_cols + k]);
                pf[c + 1u] = sf;
            }
        }
        ready_mask |= kPlaneFullMask;
        return prefix_full.data();
    }

    void ensure_stride2_prefix() const {
        if ((ready_mask & kPlaneStride2Mask) != 0u) return;
        const size_t stride = size_t(cols) + 1u;
        const size_t psize = size_t(batch_cols) * stride;
        prefix_even.assign(psize, 0);
        prefix_odd.assign(psize, 0);
        const auto* Xs = reinterpret_cast<const int8_t*>(x_bytes.data());
        for (uint32_t k = 0; k < batch_cols; ++k) {
            const size_t base = size_t(k) * stride;
            int64_t* pe = prefix_even.data() + base;
            int64_t* po = prefix_odd.data() + base;
            int64_t se = 0, so = 0;
            uint32_t c = 0;
            for (; c + 4u <= cols; c += 4u) {
                se += int64_t(Xs[size_t(c + 0u) * batch_cols + k]);
                pe[c + 1u] = se; po[c + 1u] = so;
                so += int64_t(Xs[size_t(c + 1u) * batch_cols + k]);
                pe[c + 2u] = se; po[c + 2u] = so;
                se += int64_t(Xs[size_t(c + 2u) * batch_cols + k]);
                pe[c + 3u] = se; po[c + 3u] = so;
                so += int64_t(Xs[size_t(c + 3u) * batch_cols + k]);
                pe[c + 4u] = se; po[c + 4u] = so;
            }
            for (; c < cols; ++c) {
                const int64_t xv = int64_t(Xs[size_t(c) * batch_cols + k]);
                if ((c & 1u) == 0u) se += xv; else so += xv;
                pe[c + 1u] = se;
                po[c + 1u] = so;
            }
        }
        ready_mask |= kPlaneStride2Mask;
    }

    void ensure_stride4_prefix() const {
        if ((ready_mask & kPlaneStride4Mask) != 0u) return;
        const size_t stride = size_t(cols) + 1u;
        const size_t psize = size_t(batch_cols) * stride;
        for (uint32_t lane = 0; lane < 4u; ++lane) {
            prefix_mod4[lane].assign(psize, 0);
        }
        const auto* Xs = reinterpret_cast<const int8_t*>(x_bytes.data());
        for (uint32_t k = 0; k < batch_cols; ++k) {
            const size_t base = size_t(k) * stride;
            int64_t* p0 = prefix_mod4[0].data() + base;
            int64_t* p1 = prefix_mod4[1].data() + base;
            int64_t* p2 = prefix_mod4[2].data() + base;
            int64_t* p3 = prefix_mod4[3].data() + base;
            int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint32_t c = 0;
            for (; c + 4u <= cols; c += 4u) {
                s0 += int64_t(Xs[size_t(c + 0u) * batch_cols + k]);
                p0[c + 1u] = s0; p1[c + 1u] = s1; p2[c + 1u] = s2; p3[c + 1u] = s3;
                s1 += int64_t(Xs[size_t(c + 1u) * batch_cols + k]);
                p0[c + 2u] = s0; p1[c + 2u] = s1; p2[c + 2u] = s2; p3[c + 2u] = s3;
                s2 += int64_t(Xs[size_t(c + 2u) * batch_cols + k]);
                p0[c + 3u] = s0; p1[c + 3u] = s1; p2[c + 3u] = s2; p3[c + 3u] = s3;
                s3 += int64_t(Xs[size_t(c + 3u) * batch_cols + k]);
                p0[c + 4u] = s0; p1[c + 4u] = s1; p2[c + 4u] = s2; p3[c + 4u] = s3;
            }
            for (; c < cols; ++c) {
                const int64_t xv = int64_t(Xs[size_t(c) * batch_cols + k]);
                const uint32_t clane = c & 3u;
                if (clane == 0u) s0 += xv;
                else if (clane == 1u) s1 += xv;
                else if (clane == 2u) s2 += xv;
                else s3 += xv;
                p0[c + 1u] = s0; p1[c + 1u] = s1; p2[c + 1u] = s2; p3[c + 1u] = s3;
            }
        }
        ready_mask |= kPlaneStride4Mask;
    }

    std::shared_ptr<const LowRankVxEntry> get_or_compute_lowrank_vx(
        const gno_hybrid::GnoLowRankBasis& basis, bool* out_hit = nullptr) const {
        const uint32_t vcrc =
            basis.V.empty()
                ? 0u
                : crc32(reinterpret_cast<const uint8_t*>(basis.V.data()), uint32_t(basis.V.size()));
        return get_or_compute_lowrank_vx_with_crc(basis, vcrc, out_hit);
    }

    std::shared_ptr<const LowRankVxEntry> get_or_compute_lowrank_vx_with_crc(
        const gno_hybrid::GnoLowRankBasis& basis, uint32_t vcrc, bool* out_hit = nullptr) const {
        if (!basis.valid || basis.cols != cols || basis.V.size() != size_t(basis.rank) * cols) {
            if (out_hit) *out_hit = false;
            return nullptr;
        }
        const LowRankBasisKey key{basis.rank, basis.cols, basis.denom, basis.raw_denom, vcrc};
        auto& bucket = lowrank_vx_cache[key];
        for (const auto& cand : bucket) {
            if (cand->basis_V.size() == basis.V.size() &&
                (basis.V.empty() || std::memcmp(cand->basis_V.data(), basis.V.data(), basis.V.size()) == 0)) {
                ++lowrank_vx_hits;
                if (out_hit) *out_hit = true;
                return cand;
            }
        }

        auto entry = std::make_shared<LowRankVxEntry>();
        entry->basis_V = basis.V;
        entry->vx.assign(size_t(basis.rank) * batch_cols, 0);
        const auto* Xs = reinterpret_cast<const int8_t*>(x_bytes.data());
        for (uint32_t t = 0; t < basis.rank; ++t) {
            const int8_t* vt = basis.V.data() + size_t(t) * cols;
            int64_t* pt = entry->vx.data() + size_t(t) * batch_cols;
            for (uint32_t c = 0; c < cols; ++c) {
                const int64_t vc = int64_t(vt[c]);
                if (vc == 0) continue;
                const int8_t* xrow = Xs + size_t(c) * batch_cols;
                if (batch_cols == 1u) {
                    pt[0] += vc * int64_t(xrow[0]);
                } else {
                    const int32_t vc32 = int32_t(vc);
                    uint32_t k = 0;
                    for (; k + 8u <= batch_cols; k += 8u) {
                        pt[k + 0u] += int64_t(vc32 * int32_t(xrow[k + 0u]));
                        pt[k + 1u] += int64_t(vc32 * int32_t(xrow[k + 1u]));
                        pt[k + 2u] += int64_t(vc32 * int32_t(xrow[k + 2u]));
                        pt[k + 3u] += int64_t(vc32 * int32_t(xrow[k + 3u]));
                        pt[k + 4u] += int64_t(vc32 * int32_t(xrow[k + 4u]));
                        pt[k + 5u] += int64_t(vc32 * int32_t(xrow[k + 5u]));
                        pt[k + 6u] += int64_t(vc32 * int32_t(xrow[k + 6u]));
                        pt[k + 7u] += int64_t(vc32 * int32_t(xrow[k + 7u]));
                    }
                    for (; k < batch_cols; ++k) {
                        pt[k] += int64_t(vc32 * int32_t(xrow[k]));
                    }
                }
            }
        }
        bucket.push_back(entry);
        ++lowrank_vx_misses;
        if (out_hit) *out_hit = false;
        return entry;
    }
};

// Analytical hypothetical GPU async I/O-compute overlap pipeline configuration.
// All rates and latencies are explicitly configurable hypothetical parameters,
// NOT measured physical GPU kernel timings.
struct GnoAsyncPipelineConfig {
    double nvme_bw_B_ns = 14.0;          // 14 GB/s PCIe Gen4/Gen5 direct storage DMA
    double hbm_bw_B_ns = 1555.0;         // 1.555 TB/s HBM2e/HBM3 bandwidth
    double l2_hit_rate = 0.70;           // L2 cache hit rate on resident compressed extents
    double tlb_hit_rate = 0.95;          // 64-entry software TLB hit rate
    double tlb_miss_ns = 45.0;           // 2-level 64x64 page walk latency on TLB miss
    double launch_ns = 3500.0;           // Kernel launch overhead (ns)
    double sync_barrier_ns = 1200.0;     // Tile-to-row-collection barrier sync (ns)
    uint32_t sm_count = 108;             // SM count
    uint32_t active_warps_per_sm = 32;   // Occupancy proxy (warps/SM)
    double warp_efficiency_direct = 0.80;// Warp execution efficiency on direct path
    double warp_efficiency_dense = 0.95; // Warp execution efficiency on dense path
    double sm_ops_per_ns = 64.0;         // INT8/INT64 ops per SM per ns (effective)
    uint32_t pipeline_stages = 2;        // 1 = sync, 2 = double-buffered, 4 = quad-buffered
};

struct GnoAsyncPipelineResult {
    bool is_hypothetical_simulation = true;
    double raw_sync_ns = 0.0;
    double cvas_sync_ns = 0.0;
    double cvas_async_overlap_ns = 0.0;
    double io_bytes_raw = 0.0;
    double io_bytes_cvas = 0.0;
    double hbm_bytes_raw = 0.0;
    double hbm_bytes_cvas = 0.0;
    double io_reduction_ratio = 1.0;
    double hbm_reduction_ratio = 1.0;
    double speedup_cvas_vs_raw_sync = 1.0;
    double speedup_async_vs_sync = 1.0;
    double speedup_cvas_async_vs_raw_sync = 1.0;
};

inline GnoAsyncPipelineResult simulate_gno_async_pipeline(
    uint64_t logical_bytes,
    uint64_t compressed_bytes,
    uint32_t total_tiles,
    uint32_t direct_tiles,
    uint64_t direct_work_ops,
    uint64_t dense_work_ops,
    double page_reuse_factor,
    const GnoAsyncPipelineConfig& cfg = GnoAsyncPipelineConfig{}) {
    GnoAsyncPipelineResult r{};
    if (!total_tiles || !logical_bytes) return r;

    const double reuse = std::max(1.0, page_reuse_factor);
    const double eff_nvme = std::max(1e-6, cfg.nvme_bw_B_ns);
    const double eff_hbm = std::max(1e-6, cfg.hbm_bw_B_ns);
    const double l2_miss = std::max(0.05, 1.0 - std::min(0.99, std::max(0.0, cfg.l2_hit_rate)));
    const double tlb_miss = std::max(0.0, 1.0 - std::min(1.0, std::max(0.0, cfg.tlb_hit_rate)));

    // Cold storage DMA (amortized by page reuse across repeated queries)
    r.io_bytes_raw = double(logical_bytes) / reuse;
    r.io_bytes_cvas = double(compressed_bytes) / reuse;

    // HBM traffic: L2 misses on resident bytes
    r.hbm_bytes_raw = double(logical_bytes) * l2_miss;
    const double fallback_frac = double(total_tiles - direct_tiles) / double(total_tiles);
    // Direct tiles read only compressed payload + small metadata; fallback tiles decode 4 KiB
    r.hbm_bytes_cvas =
        (double(compressed_bytes) + fallback_frac * double(logical_bytes) * 0.25) * l2_miss;

    const double raw_io_ns = r.io_bytes_raw / eff_nvme;
    const double cvas_io_ns = r.io_bytes_cvas / eff_nvme;
    const double raw_hbm_ns = r.hbm_bytes_raw / eff_hbm;
    const double cvas_hbm_ns = r.hbm_bytes_cvas / eff_hbm;

    const double occ_scale = std::min(1.0, double(cfg.active_warps_per_sm) / 32.0);
    const double raw_compute_rate =
        std::max(1e-6, double(cfg.sm_count) * cfg.sm_ops_per_ns * occ_scale * cfg.warp_efficiency_dense);
    const double cvas_compute_rate =
        std::max(1e-6, double(cfg.sm_count) * cfg.sm_ops_per_ns * occ_scale * cfg.warp_efficiency_direct);

    const double raw_comp_ns = double(dense_work_ops) / raw_compute_rate;
    const double cvas_comp_ns = double(direct_work_ops) / cvas_compute_rate;
    const double tlb_walk_ns = double(total_tiles) * tlb_miss * cfg.tlb_miss_ns;

    r.raw_sync_ns = cfg.launch_ns + raw_io_ns + raw_hbm_ns + raw_comp_ns + cfg.sync_barrier_ns;
    r.cvas_sync_ns = cfg.launch_ns + tlb_walk_ns + cvas_io_ns + cvas_hbm_ns + cvas_comp_ns + cfg.sync_barrier_ns;

    // S-stage async pipeline overlap over tiles:
    // Tile-level overlap hides min(t_io, t_exec) across (total_tiles - 1) steady-state steps.
    const uint32_t stages = std::max<uint32_t>(1u, cfg.pipeline_stages);
    if (stages == 1u || total_tiles <= 1u) {
        r.cvas_async_overlap_ns = r.cvas_sync_ns;
    } else {
        const double t_io_tile = cvas_io_ns / double(total_tiles);
        const double t_exec_tile = (tlb_walk_ns + cvas_hbm_ns + cvas_comp_ns) / double(total_tiles);
        const double steady = double(total_tiles - 1u) * std::max(t_io_tile, t_exec_tile);
        const double prologue_epilogue = t_io_tile + t_exec_tile;
        // Additional async stream/ring coordination scales gently with stage depth
        const double ring_overhead = 60.0 * double(stages - 1u);
        r.cvas_async_overlap_ns =
            cfg.launch_ns + prologue_epilogue + steady + ring_overhead + cfg.sync_barrier_ns;
    }

    r.io_reduction_ratio = r.io_bytes_raw / std::max(1.0, r.io_bytes_cvas);
    r.hbm_reduction_ratio = r.hbm_bytes_raw / std::max(1.0, r.hbm_bytes_cvas);
    r.speedup_cvas_vs_raw_sync = r.raw_sync_ns / std::max(1.0, r.cvas_sync_ns);
    r.speedup_async_vs_sync = r.cvas_sync_ns / std::max(1.0, r.cvas_async_overlap_ns);
    r.speedup_cvas_async_vs_raw_sync = r.raw_sync_ns / std::max(1.0, r.cvas_async_overlap_ns);
    return r;
}

class GnoCvasAdapter {
public:
    explicit GnoCvasAdapter(uint64_t arena_capacity_bytes,
                            StorageArena::AllocationPolicy policy = StorageArena::AllocationPolicy::BestFit)
        : arena_(arena_capacity_bytes, policy) {
        asid_epochs_.fill(1u);
        for (uint32_t i = 0; i < kGnoMaxObjects; ++i) {
            slots_[i].slot_index = i;
            slots_[i].generation = 1u;
        }
    }

    // Configure a slot's generation near kGnoMaxGeneration for wrap-retirement verification.
    void set_slot_generation_for_test(uint32_t slot_idx, uint32_t gen) {
        if (slot_idx >= kGnoMaxObjects || !gen || gen > kGnoMaxGeneration)
            throw std::invalid_argument("invalid test generation");
        auto& s = slots_[slot_idx];
        if (s.occupied || s.retired_forever) throw std::logic_error("slot not idle");
        s.generation = gen;
    }

    // ========================================================================
    // Admission & Publication (Phase D.1, D.2, D.5)
    // Validates every page CRC before publishing a handle or CVAS mapping.
    // Strong exception safety: on arena OOM or CRC failure, zero state mutates.
    // ========================================================================
    GnoHandle admit_object(uint32_t asid, const PackedMatrix& packed,
                           uint32_t rows, uint32_t cols, uint32_t rights_mask,
                           uint32_t requested_base_vpn = UINT32_MAX) {
        if (asid >= kGnoMaxAsids) throw std::invalid_argument("invalid ASID");
        if (!rows || !cols) throw std::invalid_argument("empty matrix shape");
        const uint64_t logical_bytes = uint64_t(rows) * uint64_t(cols);
        if (logical_bytes != packed.logical_bytes)
            throw std::invalid_argument("packed logical_bytes mismatch");
        if (packed.models.size() != packed.types.size())
            throw std::invalid_argument("model/type count mismatch");
        const uint32_t num_pages = uint32_t((logical_bytes + kGnoPageSize - 1u) / kGnoPageSize);
        if (packed.pages.size() != num_pages)
            throw std::invalid_argument("page directory size mismatch");
        if (num_pages > kGnoPagesPerAsid)
            throw std::invalid_argument("object exceeds ASID 4096-page limit");

        // Find free non-retired object slot
        uint32_t slot_idx = UINT32_MAX;
        for (uint32_t i = 0; i < kGnoMaxObjects; ++i) {
            if (!slots_[i].occupied && !slots_[i].retired_forever && slots_[i].versions.empty()) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx == UINT32_MAX) throw std::runtime_error("object slot table exhausted");

        // Allocate contiguous virtual page range in ASID
        const uint32_t base_vpn = find_free_vpn_range(asid, num_pages, requested_base_vpn);
        if (base_vpn == UINT32_MAX) throw std::runtime_error("ASID virtual address space exhausted");

        // Phase 1: Validate every page's layout, codec, and decoded CRC-32 BEFORE arena alloc.
        std::array<uint8_t, kGnoPageSize> scratch{};
        std::vector<BitProgram> compiled(num_pages);
        std::vector<bool> is_compiled(num_pages, false);
        for (uint32_t p = 0; p < num_pages; ++p) {
            const auto& pd = packed.pages[p];
            const uint32_t page_len = page_byte_len(logical_bytes, p);
            if (pd.offset > packed.payload.size() || pd.size > packed.payload.size() - pd.offset)
                throw std::invalid_argument("packed page extent out of bounds");
            const uint8_t* ptr = pd.size ? (packed.payload.data() + pd.offset) : nullptr;
            const PageMeta meta{pd.size, pd.selector ? kNeural : kRaw, pd.crc};
            bool ok = false;
            if (!pd.selector) {
                ok = (pd.size == page_len) && (crc32(ptr, page_len) == pd.crc);
            } else {
                if (pd.selector > packed.models.size())
                    throw std::invalid_argument("model index out of bounds");
                const uint32_t mi = pd.selector - 1u;
                if (packed.types[mi] == kCoordinateModel) {
                    ok = decode_coordinate(packed.models[mi], uint64_t(p) * kGnoPageSize,
                                           ptr, meta, scratch.data(), page_len);
                    if (ok && compile_bit_program(packed.models[mi], uint64_t(p) * kGnoPageSize, compiled[p])) {
                        is_compiled[p] = true;
                    }
                } else if (packed.types[mi] == kEntropyModel) {
                    ok = decode_page(packed.models[mi], ptr, meta, scratch.data(), page_len);
                } else {
                    throw std::invalid_argument("unknown model type");
                }
            }
            if (!ok) {
                ++telemetry_.crc_rejections;
                throw std::runtime_error("admission CRC or codec verification failed");
            }
        }

        // Phase 2: Allocate compressed extents in StorageArena with rollback on OOM.
        std::vector<uint64_t> allocated_ids;
        allocated_ids.reserve(num_pages);
        try {
            for (uint32_t p = 0; p < num_pages; ++p) {
                const auto& pd = packed.pages[p];
                const uint32_t page_len = page_byte_len(logical_bytes, p);
                const uint8_t* ptr = pd.size ? (packed.payload.data() + pd.offset) : nullptr;
                uint8_t mtype = 0;
                if (pd.selector) mtype = packed.types[pd.selector - 1u];
                const uint32_t flags =
                    kGnoExtentValid | (is_compiled[p] ? kGnoExtentDirectCompiled : 0u);
                const uint64_t eid = alloc_extent_record(
                    ptr, pd.size, page_len, pd.crc, 1u, flags,
                    uint16_t(pd.selector), pd.selector ? kNeural : kRaw, mtype,
                    is_compiled[p], compiled[p]);
                allocated_ids.push_back(eid);
            }
        } catch (...) {
            for (uint64_t eid : allocated_ids) release_extent_ref(eid);
            throw;
        }

        // Phase 3: Publish object slot, version 1, and CVAS 64x64 PTEs.
        auto ver = std::make_shared<VersionSnapshot>();
        ver->content_version = 1u;
        ver->rows = rows;
        ver->cols = cols;
        ver->logical_bytes = logical_bytes;
        ver->models = packed.models;
        ver->types = packed.types;
        ver->page_extent_ids = std::move(allocated_ids);
        ver->pin_count = 0u;

        auto& slot = slots_[slot_idx];
        slot.occupied = true;
        slot.retiring = false;
        slot.hybrid_codecs_enabled = false;
        slot.owner_asid = asid;
        slot.rights_mask = rights_mask;
        slot.base_vpn = base_vpn;
        slot.num_pages = num_pages;
        slot.current_version = ver;
        slot.versions.push_back(ver);

        const uint32_t cur_epoch = asid_epochs_[asid];
        for (uint32_t p = 0; p < num_pages; ++p) {
            map_pte(asid, base_vpn + p, ver->page_extent_ids[p], cur_epoch, rights_mask);
        }
        return GnoHandle::make(slot.generation, slot_idx);
    }

    struct CodecSummary {
        uint32_t raw_pages = 0;
        uint32_t neural_pages = 0;
        uint32_t block_lz_pages = 0;
        uint32_t byte_plane_lz_pages = 0;
        uint32_t byte_plane_direct_pages = 0;
        uint32_t byte_plane_direct4_pages = 0;
        uint32_t sparse_pages = 0;
        uint32_t lowrank_pages = 0;
        uint64_t arena_payload_bytes = 0;
        uint64_t shared_basis_bytes = 0;
        uint64_t total_compressed_bytes() const noexcept {
            return arena_payload_bytes + shared_basis_bytes;
        }
    };

    CodecSummary object_codec_summary(GnoHandle h, uint32_t asid) const {
        const auto& slot = resolve_live_slot(h, asid, kGnoRightsNone);
        const auto& ver = *slot.current_version;
        CodecSummary cs{};
        cs.shared_basis_bytes = ver.lowrank_basis.byte_size();
        for (uint64_t eid : ver.page_extent_ids) {
            const auto& rec = extents_.at(eid);
            cs.arena_payload_bytes += rec.desc.compressed_bytes;
            switch (rec.desc.codec_mode) {
                case kGnoCodecRaw: ++cs.raw_pages; break;
                case kGnoCodecNeural: ++cs.neural_pages; break;
                case kGnoCodecBlockLz: ++cs.block_lz_pages; break;
                case kGnoCodecBytePlaneLz: ++cs.byte_plane_lz_pages; break;
                case kGnoCodecBytePlaneDirect: ++cs.byte_plane_direct_pages; break;
                case kGnoCodecBytePlaneDirect4: ++cs.byte_plane_direct4_pages; break;
                case kGnoCodecSparsePage: ++cs.sparse_pages; break;
                case kGnoCodecLowRankPage: ++cs.lowrank_pages; break;
                default: break;
            }
        }
        return cs;
    }

    // ========================================================================
    // Phase B/C/D: Hybrid Multi-Codec Auto-Admission (Pareto-Aware Per-Page)
    // Evaluates Neural (Coordinate/Entropy), ExactLowRankPage (with shared V),
    // SparsePage, BytePlaneLz (BF16/FP16 stride-2), BlockLz, and Raw.
    // Accounts for shared_basis_bytes in total size before adopting LowRank.
    // Verifies every encoded page against plaintext + CRC-32 before arena alloc.
    // ========================================================================
    GnoHandle admit_hybrid_object(uint32_t asid, const std::vector<uint8_t>& plain,
                                  uint32_t rows, uint32_t cols, uint32_t rights_mask,
                                  const std::vector<Model>& models = {},
                                  const std::vector<uint8_t>& types = {},
                                  uint32_t requested_base_vpn = UINT32_MAX) {
        if (asid >= kGnoMaxAsids) throw std::invalid_argument("invalid ASID");
        if (!rows || !cols) throw std::invalid_argument("empty matrix shape");
        const uint64_t logical_bytes = uint64_t(rows) * uint64_t(cols);
        if (logical_bytes != plain.size())
            throw std::invalid_argument("plain logical_bytes mismatch");
        if (models.size() != types.size())
            throw std::invalid_argument("model/type count mismatch");
        const uint32_t num_pages = uint32_t((logical_bytes + kGnoPageSize - 1u) / kGnoPageSize);
        if (num_pages > kGnoPagesPerAsid)
            throw std::invalid_argument("object exceeds ASID 4096-page limit");

        uint32_t slot_idx = UINT32_MAX;
        for (uint32_t i = 0; i < kGnoMaxObjects; ++i) {
            if (!slots_[i].occupied && !slots_[i].retired_forever && slots_[i].versions.empty()) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx == UINT32_MAX) throw std::runtime_error("object slot table exhausted");

        const uint32_t base_vpn = find_free_vpn_range(asid, num_pages, requested_base_vpn);
        if (base_vpn == UINT32_MAX) throw std::runtime_error("ASID virtual address space exhausted");

        // Fit optional exact integer low-rank basis (only for row-aligned pages)
        gno_hybrid::GnoLowRankBasis cand_basis =
            gno_hybrid::fit_exact_lowrank_basis(plain.data(), rows, cols, 4u);

        struct EncodedPageCand {
            std::vector<uint8_t> payload;
            uint32_t crc = 0;
            uint16_t model_slot = 0;
            uint8_t codec_mode = kGnoCodecRaw;
            uint8_t model_type = 0;
            bool direct_compiled = false;
            BitProgram prog{};
        };

        auto encode_one_page = [&](uint32_t p, const gno_hybrid::GnoLowRankBasis* lr_basis) -> EncodedPageCand {
            const uint64_t p_addr = uint64_t(p) * kGnoPageSize;
            const uint32_t plen = page_byte_len(logical_bytes, p);
            const uint8_t* src = plain.data() + p_addr;
            const uint32_t page_crc = crc32(src, plen);

            EncodedPageCand best{};
            best.payload.assign(src, src + plen);
            best.crc = page_crc;
            best.codec_mode = kGnoCodecRaw;

            auto consider = [&](const uint8_t* data, uint32_t sz, uint8_t cmode,
                                uint16_t mslot, uint8_t mtype, bool is_direct,
                                const BitProgram* bp) {
                const bool strictly_smaller = sz < best.payload.size();
                const bool tie_better_direct =
                    (sz == best.payload.size()) && is_direct && !best.direct_compiled;
                if (strictly_smaller || tie_better_direct) {
                    best.payload.assign(data, data + sz);
                    best.codec_mode = cmode;
                    best.model_slot = mslot;
                    best.model_type = mtype;
                    best.direct_compiled = is_direct;
                    if (bp) best.prog = *bp;
                }
            };

            // 1. Neural candidates (Coordinate / Entropy)
            std::array<uint8_t, kGnoPageSize> nbuf{};
            for (size_t m = 0; m < models.size(); ++m) {
                PageMeta cm = (types[m] == kCoordinateModel)
                                  ? encode_coordinate(models[m], p_addr, src, plen, nbuf.data())
                                  : encode_page(models[m], src, plen, nbuf.data());
                if (cm.mode == kNeural) {
                    BitProgram bp{};
                    const bool comp = (types[m] == kCoordinateModel) &&
                                      compile_bit_program(models[m], p_addr, bp);
                    consider(nbuf.data(), cm.size, kGnoCodecNeural, uint16_t(m + 1u),
                             types[m], comp, comp ? &bp : nullptr);
                }
            }

            // 2. Exact SparsePage (direct zero-skipping GEMM)
            std::vector<uint8_t> tmp;
            if (gno_hybrid::encode_sparse_page(src, plen, tmp)) {
                consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecSparsePage, 0u, 0u, true, nullptr);
            }

            // 3. Exact LowRankPage (direct projection-reusing GEMM)
            if (lr_basis && lr_basis->valid && (p_addr % cols == 0u) && (plen % cols == 0u)) {
                if (gno_hybrid::encode_lowrank_page(*lr_basis, src, plen, tmp)) {
                    consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecLowRankPage, 0u, 0u, true, nullptr);
                }
            }

            // 3b. 2-byte stride BytePlaneDirect (direct batched GEMM for BF16/FP16)
            if (gno_hybrid::encode_byte_plane_direct(src, plen, tmp)) {
                consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecBytePlaneDirect, 0u, 0u, true, nullptr);
            }

            // 3c. 4-byte stride BytePlaneDirect4 (direct batched GEMM for FP32/INT32/OS PTEs)
            if (gno_hybrid::encode_byte_plane_direct4(src, plen, tmp)) {
                consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecBytePlaneDirect4, 0u, 0u, true, nullptr);
            }

            // 4. 2-byte stride BytePlaneLz (BF16/FP16)
            if (gno_hybrid::encode_byte_plane_lz(src, plen, tmp)) {
                consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecBytePlaneLz, 0u, 0u, false, nullptr);
            }

            // 5. Page-local BlockLz (general source/docs/structured bytes)
            if (gno_hybrid::encode_block_lz(src, plen, tmp)) {
                consider(tmp.data(), uint32_t(tmp.size()), kGnoCodecBlockLz, 0u, 0u, false, nullptr);
            }
            return best;
        };

        // Evaluate total compressed bytes without LowRank vs with LowRank (counting shared V!)
        std::vector<EncodedPageCand> chosen_no_lr(num_pages);
        uint64_t bytes_no_lr = 0;
        for (uint32_t p = 0; p < num_pages; ++p) {
            chosen_no_lr[p] = encode_one_page(p, nullptr);
            bytes_no_lr += chosen_no_lr[p].payload.size();
        }

        bool use_lr = false;
        std::vector<EncodedPageCand> chosen_with_lr;
        if (cand_basis.valid) {
            chosen_with_lr.resize(num_pages);
            uint64_t bytes_with_lr = cand_basis.byte_size();
            uint32_t lr_pages_used = 0;
            for (uint32_t p = 0; p < num_pages; ++p) {
                chosen_with_lr[p] = encode_one_page(p, &cand_basis);
                bytes_with_lr += chosen_with_lr[p].payload.size();
                if (chosen_with_lr[p].codec_mode == kGnoCodecLowRankPage) ++lr_pages_used;
            }
            if (lr_pages_used > 0u && bytes_with_lr < bytes_no_lr) {
                use_lr = true;
            }
        }

        auto& chosen = use_lr ? chosen_with_lr : chosen_no_lr;
        gno_hybrid::GnoLowRankBasis final_basis = use_lr ? std::move(cand_basis) : gno_hybrid::GnoLowRankBasis{};

        // Phase 1: Round-trip verify every encoded page BEFORE arena allocation
        std::array<uint8_t, kGnoPageSize> verify_buf{};
        for (uint32_t p = 0; p < num_pages; ++p) {
            const uint64_t p_addr = uint64_t(p) * kGnoPageSize;
            const uint32_t plen = page_byte_len(logical_bytes, p);
            const auto& cp = chosen[p];
            const uint8_t* ptr = cp.payload.empty() ? nullptr : cp.payload.data();
            bool ok = false;
            switch (cp.codec_mode) {
                case kGnoCodecRaw:
                    ok = (cp.payload.size() == plen) && (std::memcmp(ptr, plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecNeural: {
                    const PageMeta meta{uint32_t(cp.payload.size()), kNeural, cp.crc};
                    const uint32_t mi = cp.model_slot - 1u;
                    ok = (cp.model_type == kCoordinateModel)
                             ? decode_coordinate(models[mi], p_addr, ptr, meta, verify_buf.data(), plen)
                             : decode_page(models[mi], ptr, meta, verify_buf.data(), plen);
                    ok = ok && (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                }
                case kGnoCodecBlockLz:
                    ok = gno_hybrid::decode_block_lz(ptr, uint32_t(cp.payload.size()), verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecBytePlaneLz:
                    ok = gno_hybrid::decode_byte_plane_lz(ptr, uint32_t(cp.payload.size()), verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecBytePlaneDirect:
                    ok = gno_hybrid::decode_byte_plane_direct(ptr, uint32_t(cp.payload.size()), verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecBytePlaneDirect4:
                    ok = gno_hybrid::decode_byte_plane_direct4(ptr, uint32_t(cp.payload.size()), verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecSparsePage:
                    ok = gno_hybrid::decode_sparse_page(ptr, uint32_t(cp.payload.size()), verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                case kGnoCodecLowRankPage:
                    ok = gno_hybrid::decode_lowrank_page(final_basis, ptr, uint32_t(cp.payload.size()),
                                                         verify_buf.data(), plen) &&
                         (std::memcmp(verify_buf.data(), plain.data() + p_addr, plen) == 0);
                    break;
                default:
                    ok = false;
                    break;
            }
            if (!ok) {
                ++telemetry_.crc_rejections;
                throw std::runtime_error("hybrid admission round-trip verification failed");
            }
        }

        // Phase 2: Allocate compressed extents in StorageArena with rollback on OOM
        std::vector<uint64_t> allocated_ids;
        allocated_ids.reserve(num_pages);
        try {
            for (uint32_t p = 0; p < num_pages; ++p) {
                const auto& cp = chosen[p];
                const uint32_t plen = page_byte_len(logical_bytes, p);
                const uint8_t* ptr = cp.payload.empty() ? nullptr : cp.payload.data();
                const uint32_t flags =
                    kGnoExtentValid | (cp.direct_compiled ? kGnoExtentDirectCompiled : 0u);
                const bool has_bp = (cp.codec_mode == kGnoCodecNeural) && cp.direct_compiled;
                const uint64_t eid = alloc_extent_record(
                    ptr, uint32_t(cp.payload.size()), plen, cp.crc, 1u, flags,
                    cp.model_slot, cp.codec_mode, cp.model_type, has_bp, cp.prog);
                allocated_ids.push_back(eid);
            }
        } catch (...) {
            for (uint64_t eid : allocated_ids) release_extent_ref(eid);
            throw;
        }

        // Phase 3: Publish immutable version 1 and CVAS PTEs
        auto ver = std::make_shared<VersionSnapshot>();
        ver->content_version = 1u;
        ver->rows = rows;
        ver->cols = cols;
        ver->logical_bytes = logical_bytes;
        ver->models = models;
        ver->types = types;
        ver->lowrank_basis = std::move(final_basis);
        ver->lowrank_v_crc32 =
            (ver->lowrank_basis.valid && !ver->lowrank_basis.V.empty())
                ? crc32(reinterpret_cast<const uint8_t*>(ver->lowrank_basis.V.data()),
                        uint32_t(ver->lowrank_basis.V.size()))
                : 0u;
        ver->page_extent_ids = std::move(allocated_ids);
        ver->pin_count = 0u;

        auto& slot = slots_[slot_idx];
        slot.occupied = true;
        slot.retiring = false;
        slot.hybrid_codecs_enabled = true;
        slot.owner_asid = asid;
        slot.rights_mask = rights_mask;
        slot.base_vpn = base_vpn;
        slot.num_pages = num_pages;
        slot.current_version = ver;
        slot.versions.push_back(ver);

        const uint32_t cur_epoch = asid_epochs_[asid];
        for (uint32_t p = 0; p < num_pages; ++p) {
            map_pte(asid, base_vpn + p, ver->page_extent_ids[p], cur_epoch, rights_mask);
        }
        return GnoHandle::make(slot.generation, slot_idx);
    }

    // Separate TensorView builder (explicitly validates shape/stride/asid).
    GnoTensorView make_tensor_view(GnoHandle h, uint32_t asid) const {
        const auto& slot = resolve_live_slot(h, asid, kGnoRightsNone);
        GnoTensorView tv{};
        tv.object_handle = h;
        tv.rows = slot.current_version->rows;
        tv.cols = slot.current_version->cols;
        tv.row_stride = slot.current_version->cols;
        tv.base_vpn = slot.base_vpn;
        tv.elem_type = kGnoElemInt8;
        tv.layout = kGnoLayoutRowMajor;
        tv.asid = uint16_t(asid);
        tv.reserved = 0u;
        return tv;
    }

    // ========================================================================
    // Phase D.1: Compressed Virtual Address Translation + 64-entry Software TLB
    // ========================================================================
    bool translate_vpn(uint32_t asid, uint32_t vpn, uint32_t required_rights,
                       GnoExtentDesc& out_extent) {
        if (asid >= kGnoMaxAsids || vpn >= kGnoPagesPerAsid) return false;
        const uint32_t cur_epoch = asid_epochs_[asid];
        ++tlb_tick_;

        // 1. Check 64-entry software TLB
        for (auto& e : tlb_) {
            if (e.logical_bytes && e.asid == asid && e.vpn == vpn) {
                if (e.asid_epoch != cur_epoch) {
                    // Stale ASID epoch: shoot down entry
                    e = GnoTlbEntry{};
                    ++telemetry_.tlb_epoch_shootdowns;
                    break;
                }
                if ((e.rights_mask & required_rights) != required_rights) {
                    ++telemetry_.rights_rejections;
                    return false;
                }
                e.last_use_tick = tlb_tick_;
                ++telemetry_.tlb_hits;
                const GnoCvasPte* pte = get_pte_const(asid, vpn);
                if (!pte || !pte->extent_id) return false;
                out_extent = pte->extent;
                return true;
            }
        }

        // 2. TLB miss: walk 64x64 two-level CVAS page table
        ++telemetry_.tlb_misses;
        const GnoCvasPte* pte = get_pte_const(asid, vpn);
        if (!pte || !pte->extent_id) return false;
        if ((pte->rights_mask & required_rights) != required_rights) {
            ++telemetry_.rights_rejections;
            return false;
        }
        // Refill LRU slot in 64-entry TLB
        size_t victim = 0;
        for (size_t i = 0; i < kGnoTlbEntries; ++i) {
            if (!tlb_[i].logical_bytes) {
                victim = i;
                break;
            }
            if (tlb_[i].last_use_tick < tlb_[victim].last_use_tick) victim = i;
        }
        GnoTlbEntry ne{};
        ne.arena_offset = pte->extent.arena_offset;
        ne.last_use_tick = tlb_tick_;
        ne.asid_epoch = cur_epoch;
        ne.rights_mask = pte->rights_mask;
        ne.asid = uint16_t(asid);
        ne.vpn = uint16_t(vpn);
        ne.compressed_bytes = uint16_t(pte->extent.compressed_bytes);
        ne.logical_bytes = uint16_t(pte->extent.logical_bytes);
        tlb_[victim] = ne;
        out_extent = pte->extent;
        return true;
    }

    // ========================================================================
    // Phase D.6: GPU-Initiated Compressed Range Read (decodes ONLY intersecting pages)
    // ========================================================================
    std::vector<uint8_t> read_range(GnoHandle h, uint32_t asid,
                                    uint64_t byte_offset, uint64_t byte_len) {
        const auto& slot = resolve_live_slot(h, asid, kGnoRightsRead);
        const auto& ver = *slot.current_version;
        if (byte_offset > ver.logical_bytes || byte_len > ver.logical_bytes - byte_offset)
            throw std::out_of_range("read_range out of bounds");
        std::vector<uint8_t> out(static_cast<size_t>(byte_len));
        if (!byte_len) return out;

        const uint32_t first_p = uint32_t(byte_offset / kGnoPageSize);
        const uint32_t last_p = uint32_t((byte_offset + byte_len - 1u) / kGnoPageSize);
        std::array<uint8_t, kGnoPageSize> page_buf{};
        uint64_t dst_pos = 0;
        for (uint32_t p = first_p; p <= last_p; ++p) {
            GnoExtentDesc ext{};
            if (!translate_vpn(asid, slot.base_vpn + p, kGnoRightsRead, ext))
                throw std::runtime_error("CVAS translation/rights failed on read_range");
            const uint64_t eid = ver.page_extent_ids[p];
            if (!decode_extent_checked(eid, ver, uint64_t(p) * kGnoPageSize, page_buf.data())) {
                ++telemetry_.crc_rejections;
                throw std::runtime_error("page CRC verification failed on read_range");
            }
            const uint64_t p_start = uint64_t(p) * kGnoPageSize;
            const uint64_t seg_lo = std::max(byte_offset, p_start);
            const uint64_t seg_hi = std::min(byte_offset + byte_len, p_start + ext.logical_bytes);
            const uint64_t n = seg_hi - seg_lo;
            std::memcpy(out.data() + size_t(dst_pos), page_buf.data() + size_t(seg_lo - p_start), size_t(n));
            dst_pos += n;
        }
        return out;
    }

    // ========================================================================
    // Phase D.2 / D.5 / D.6: Page-Granular CoW Update (O(1) re-encode scope)
    // Shares all unmodified compressed page extents via refcounting.
    // Pinned older versions stay completely intact until their pins drain.
    // ========================================================================
    uint32_t update_page_cow(GnoHandle h, uint32_t asid, uint32_t page_idx,
                             const std::vector<uint8_t>& new_page_bytes) {
        auto& slot = resolve_live_slot_mut(h, asid, kGnoRightsWrite);
        auto old_ver = slot.current_version;
        if (page_idx >= slot.num_pages) throw std::out_of_range("page_idx out of range");
        const uint32_t expected_len = page_byte_len(old_ver->logical_bytes, page_idx);
        if (new_page_bytes.size() != expected_len)
            throw std::invalid_argument("new_page_bytes length mismatch");

        // Re-encode ONLY the modified page against the object's model bank.
        std::array<uint8_t, kGnoPageSize> best_buf{}, cand_buf{};
        PageMeta best_meta{expected_len, kRaw, crc32(new_page_bytes.data(), expected_len)};
        uint16_t best_model = 0;
        uint8_t best_mtype = 0;
        BitProgram best_prog{};
        bool best_compiled = false;
        const uint64_t page_addr = uint64_t(page_idx) * kGnoPageSize;

        for (size_t m = 0; m < old_ver->models.size(); ++m) {
            PageMeta cand{};
            if (old_ver->types[m] == kCoordinateModel) {
                cand = encode_coordinate(old_ver->models[m], page_addr,
                                         new_page_bytes.data(), expected_len, cand_buf.data());
            } else {
                cand = encode_page(old_ver->models[m],
                                   new_page_bytes.data(), expected_len, cand_buf.data());
            }
            if (cand.mode == kNeural && cand.size < best_meta.size) {
                best_meta = cand;
                best_model = uint16_t(m + 1u);
                best_mtype = old_ver->types[m];
                std::copy_n(cand_buf.data(), cand.size, best_buf.data());
                best_compiled = (best_mtype == kCoordinateModel) &&
                                compile_bit_program(old_ver->models[m], page_addr, best_prog);
            }
        }

        uint8_t best_codec = best_model ? kGnoCodecNeural : kGnoCodecRaw;
        bool best_direct = best_compiled;
        std::vector<uint8_t> best_hybrid_buf;
        auto consider_hybrid = [&](const std::vector<uint8_t>& cand, uint8_t cmode, bool is_direct) {
            const uint32_t sz = uint32_t(cand.size());
            if (sz < best_meta.size || (sz == best_meta.size && is_direct && !best_direct)) {
                best_meta.size = sz;
                best_codec = cmode;
                best_model = 0u;
                best_mtype = 0u;
                best_compiled = false;
                best_direct = is_direct;
                best_hybrid_buf = cand;
            }
        };
        if (slot.hybrid_codecs_enabled) {
        std::vector<uint8_t> htmp;
        if (gno_hybrid::encode_sparse_page(new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecSparsePage, true);
        }
        if (old_ver->lowrank_basis.valid && (page_addr % old_ver->cols == 0u) &&
            (expected_len % old_ver->cols == 0u) &&
            gno_hybrid::encode_lowrank_page(old_ver->lowrank_basis, new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecLowRankPage, true);
        }
        if (gno_hybrid::encode_byte_plane_direct(new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecBytePlaneDirect, true);
        }
        if (gno_hybrid::encode_byte_plane_direct4(new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecBytePlaneDirect4, true);
        }
        if (gno_hybrid::encode_byte_plane_lz(new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecBytePlaneLz, false);
        }
        if (gno_hybrid::encode_block_lz(new_page_bytes.data(), expected_len, htmp)) {
            consider_hybrid(htmp, kGnoCodecBlockLz, false);
        }
        }

        const uint32_t next_ver_num = old_ver->content_version + 1u;
        const uint32_t flags =
            kGnoExtentValid | (best_direct ? kGnoExtentDirectCompiled : 0u);
        const uint8_t* payload_ptr = nullptr;
        if (best_codec == kGnoCodecRaw) {
            payload_ptr = new_page_bytes.data();
        } else if (best_codec == kGnoCodecNeural) {
            payload_ptr = best_meta.size ? best_buf.data() : nullptr;
        } else {
            payload_ptr = best_hybrid_buf.data();
        }

        // Allocate ONLY the single new page extent (throws before mutation on OOM).
        const uint64_t new_eid = alloc_extent_record(
            payload_ptr, best_meta.size, expected_len, best_meta.crc,
            next_ver_num, flags, best_model, best_codec,
            best_mtype, best_compiled, best_prog);

        auto new_ver = std::make_shared<VersionSnapshot>();
        new_ver->content_version = next_ver_num;
        new_ver->rows = old_ver->rows;
        new_ver->cols = old_ver->cols;
        new_ver->logical_bytes = old_ver->logical_bytes;
        new_ver->models = old_ver->models;
        new_ver->types = old_ver->types;
        new_ver->lowrank_basis = old_ver->lowrank_basis;
        new_ver->lowrank_v_crc32 = old_ver->lowrank_v_crc32;
        new_ver->page_extent_ids = old_ver->page_extent_ids;
        new_ver->page_extent_ids[page_idx] = new_eid;
        new_ver->pin_count = 0u;

        // Share all unmodified extents (+1 refcount, mark CowShared).
        for (uint32_t p = 0; p < slot.num_pages; ++p) {
            if (p == page_idx) continue;
            retain_extent_ref(new_ver->page_extent_ids[p]);
        }

        // Publish new immutable version & update ONLY the modified PTE + TLB entry.
        slot.current_version = new_ver;
        slot.versions.push_back(new_ver);
        map_pte(asid, slot.base_vpn + page_idx, new_eid, asid_epochs_[asid], slot.rights_mask);
        invalidate_tlb_entry(asid, slot.base_vpn + page_idx);

        // Telemetry for CoW write amplification
        ++telemetry_.cow_updates;
        ++telemetry_.cow_pages_reencoded;
        telemetry_.cow_pages_shared += (slot.num_pages > 0 ? slot.num_pages - 1u : 0u);
        telemetry_.cow_compressed_bytes_written += best_meta.size;
        telemetry_.cow_logical_bytes_if_full_rewrite += old_ver->logical_bytes;

        // Reclaim old version immediately if unpinned
        reclaim_unpinned_versions(slot);
        return next_ver_num;
    }

    // ========================================================================
    // Phase D.5: Capability/Mapping Epoch Revocation & Rights Update
    // Does NOT alter stored bytes or re-CRC immutable pages.
    // ========================================================================
    void revoke_asid_epoch(uint32_t asid) {
        if (asid >= kGnoMaxAsids) throw std::invalid_argument("invalid ASID");
        ++asid_epochs_[asid];
        if (!asid_epochs_[asid]) asid_epochs_[asid] = 1u;
    }

    void set_object_rights(GnoHandle h, uint32_t asid, uint32_t new_rights) {
        auto& slot = resolve_live_slot_mut(h, asid, kGnoRightsAdmin);
        slot.rights_mask = new_rights;
        revoke_asid_epoch(asid);
        const uint32_t ep = asid_epochs_[asid];
        for (uint32_t p = 0; p < slot.num_pages; ++p) {
            auto* pte = get_pte_mut(asid, slot.base_vpn + p);
            if (pte && pte->extent_id) {
                pte->rights_mask = new_rights;
                pte->asid_epoch = ep;
            }
        }
    }

    // ========================================================================
    // Phase D.5: Pin-Drain Retirement & Generation-Wrap Slot Retirement
    // ========================================================================
    void retire_object(GnoHandle h, uint32_t asid) {
        auto& slot = resolve_live_slot_mut(h, asid, kGnoRightsAdmin);
        slot.retiring = true;
        // Unmap CVAS PTEs & shoot down TLB for this object immediately
        for (uint32_t p = 0; p < slot.num_pages; ++p) {
            unmap_pte(asid, slot.base_vpn + p);
            invalidate_tlb_entry(asid, slot.base_vpn + p);
        }
        try_finalize_retirement(slot);
    }

    // ========================================================================
    // Phase D.2: Arena Sliding Compaction (builds on merged PR #6 StorageArena)
    // Atomically updates all live extent offsets, CVAS PTEs, and TLB entries.
    // ========================================================================
    StorageArena::CompactionResult compact_arena() {
        auto res = arena_.compact();
        if (!res.relocations.empty()) {
            std::unordered_map<uint64_t, uint64_t> tok_to_off;
            tok_to_off.reserve(res.relocations.size());
            for (const auto& rel : res.relocations) tok_to_off[rel.token] = rel.new_offset;

            for (auto& kv : extents_) {
                auto& rec = kv.second;
                if (rec.has_arena_extent) {
                    auto it = tok_to_off.find(rec.arena_extent.token);
                    if (it != tok_to_off.end()) {
                        rec.arena_extent.offset = it->second;
                        rec.desc.arena_offset = it->second;
                    }
                }
            }
            // Refresh PTEs and invalidate TLB so no stale arena_offset survives
            for (uint32_t a = 0; a < kGnoMaxAsids; ++a) {
                for (uint32_t l1 = 0; l1 < kGnoPtLevelSize; ++l1) {
                    if (!page_tables_[a][l1]) continue;
                    for (uint32_t l2 = 0; l2 < kGnoPtLevelSize; ++l2) {
                        auto& pte = (*page_tables_[a][l1])[l2];
                        if (pte.extent_id) {
                            pte.extent.arena_offset = extents_.at(pte.extent_id).desc.arena_offset;
                        }
                    }
                }
            }
            tlb_.fill(GnoTlbEntry{});
            ++telemetry_.compactions;
            telemetry_.compaction_moved_bytes += res.moved_bytes;
        }
        return res;
    }

    // ========================================================================
    // Phase D.3: 4-Band x 8-Slot Preemptive Tile Scheduler (GNO-SCHED v3.7)
    // ========================================================================
    uint64_t submit_matvec_job(GnoHandle h, uint32_t asid, uint32_t priority_band,
                               const std::vector<uint8_t>& x) {
        return submit_gemm_job(h, asid, priority_band, x, 1u);
    }

    // Batched direct GEMM: X is row-major (cols x batch_cols), output is row-major (rows x batch_cols).
    uint64_t submit_gemm_job(GnoHandle h, uint32_t asid, uint32_t priority_band,
                             const std::vector<uint8_t>& X, uint32_t batch_cols) {
        if (priority_band >= kGnoSchedBands) throw std::invalid_argument("invalid priority band");
        if (batch_cols == 0u) throw std::invalid_argument("batch_cols must be positive");
        auto& slot = resolve_live_slot_mut(h, asid, kGnoRightsCompute);
        auto ver = slot.current_version;
        if (X.size() != size_t(ver->cols) * size_t(batch_cols))
            throw std::invalid_argument("input matrix size mismatch");

        // Find free slot in requested band
        auto& band = sched_bands_[priority_band];
        uint32_t sidx = UINT32_MAX;
        for (uint32_t i = 0; i < kGnoSchedSlotsPerBand; ++i) {
            if (!band[i].active) {
                sidx = i;
                break;
            }
        }
        if (sidx == UINT32_MAX) throw std::runtime_error("scheduler priority band full");

        const uint64_t jid = next_job_id_++;
        ++ver->pin_count;

        ActiveJob job{};
        job.active = true;
        job.slot_index = h.slot();
        job.base_vpn = slot.base_vpn;
        job.batch_cols = batch_cols;
        job.version = ver;
        job.x = X;

        // Precompute input prefix sums ONLY if any page uses BitProgram direct evaluation
        bool need_prefix = false;
        bool need_lr_proj = false;
        bool need_bp_prefix = false;
        bool need_bp4_prefix = false;
        for (uint64_t eid : ver->page_extent_ids) {
            const auto& rec = extents_.at(eid);
            if (rec.has_bit_program && rec.desc.codec_mode == kGnoCodecNeural &&
                rec.desc.model_type == kCoordinateModel) {
                need_prefix = true;
            } else if (rec.desc.codec_mode == kGnoCodecLowRankPage) {
                need_lr_proj = true;
            } else if (rec.desc.codec_mode == kGnoCodecBytePlaneDirect) {
                need_bp_prefix = true;
            } else if (rec.desc.codec_mode == kGnoCodecBytePlaneDirect4) {
                need_bp4_prefix = true;
            }
        }
        if (need_prefix) {
            const size_t stride = size_t(ver->cols) + 1u;
            job.prefix_x.assign(size_t(batch_cols) * stride, 0);
            for (uint32_t c = 0; c < ver->cols; ++c) {
                const uint8_t* xrow = X.data() + size_t(c) * batch_cols;
                for (uint32_t k = 0; k < batch_cols; ++k) {
                    job.prefix_x[size_t(k) * stride + c + 1u] =
                        job.prefix_x[size_t(k) * stride + c] + int64_t(signed_byte(xrow[k]));
                }
            }
        }
        if (need_lr_proj && ver->lowrank_basis.valid) {
            const uint32_t r = ver->lowrank_basis.rank;
            const uint32_t cols = ver->cols;
            job.lowrank_proj.assign(size_t(r) * batch_cols, 0);
            for (uint32_t t = 0; t < r; ++t) {
                const int8_t* vt = ver->lowrank_basis.V.data() + size_t(t) * cols;
                int64_t* pt = job.lowrank_proj.data() + size_t(t) * batch_cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    const int64_t vc = int64_t(vt[c]);
                    if (vc == 0) continue;
                    const uint8_t* xrow = X.data() + size_t(c) * batch_cols;
                    for (uint32_t k = 0; k < batch_cols; ++k) {
                        pt[k] += vc * int64_t(signed_byte(xrow[k]));
                    }
                }
            }
        }
        if (need_bp_prefix) {
            const size_t stride = size_t(ver->cols) + 1u;
            job.prefix_x_even.assign(size_t(batch_cols) * stride, 0);
            job.prefix_x_odd.assign(size_t(batch_cols) * stride, 0);
            for (uint32_t c = 0; c < ver->cols; ++c) {
                const uint8_t* xrow = X.data() + size_t(c) * batch_cols;
                const bool is_even = ((c & 1u) == 0u);
                for (uint32_t k = 0; k < batch_cols; ++k) {
                    const int64_t xv = int64_t(signed_byte(xrow[k]));
                    const size_t base = size_t(k) * stride;
                    job.prefix_x_even[base + c + 1u] = job.prefix_x_even[base + c] + (is_even ? xv : 0);
                    job.prefix_x_odd[base + c + 1u] = job.prefix_x_odd[base + c] + (is_even ? 0 : xv);
                }
            }
        }
        if (need_bp4_prefix) {
            const size_t stride = size_t(ver->cols) + 1u;
            for (uint32_t lane = 0; lane < 4u; ++lane) {
                job.prefix_x_mod4[lane].assign(size_t(batch_cols) * stride, 0);
            }
            for (uint32_t c = 0; c < ver->cols; ++c) {
                const uint8_t* xrow = X.data() + size_t(c) * batch_cols;
                const uint32_t clane = c & 3u;
                for (uint32_t k = 0; k < batch_cols; ++k) {
                    const int64_t xv = int64_t(signed_byte(xrow[k]));
                    const size_t base = size_t(k) * stride;
                    for (uint32_t lane = 0; lane < 4u; ++lane) {
                        job.prefix_x_mod4[lane][base + c + 1u] =
                            job.prefix_x_mod4[lane][base + c] + (lane == clane ? xv : 0);
                    }
                }
            }
        }
        job.partial_y.assign(size_t(ver->rows) * batch_cols, 0);

        GnoTileJobDesc& d = job.desc;
        d.job_id = jid;
        d.handle = h;
        d.asid = asid;
        d.priority_band = priority_band;
        d.required_rights = kGnoRightsCompute;
        d.admitted_epoch = asid_epochs_[asid];
        d.content_version = ver->content_version;
        d.total_tiles = uint32_t(ver->page_extent_ids.size());
        d.next_tile = 0u;
        d.completed_tiles = 0u;
        d.status = uint32_t(GnoJobStatus::Queued);
        d.cancelled = 0u;
        d.rows = ver->rows;
        d.cols = ver->cols;

        band[sidx] = std::move(job);
        ++telemetry_.jobs_submitted;
        return jid;
    }

    // ========================================================================
    // Phase C.2: Cross-Object / Multi-ASID Lazy Input Prefix-Sum & LowRank Reuse
    // Captures X upfront with zero prefix-sum work; full, stride-2, stride-4
    // prefix planes and shared-basis ExactLowRank V*X projections are materialized
    // lazily on first tile touch and reused across all subsequent objects/ASIDs.
    // ========================================================================
    static PreparedGemmInput prepare_gemm_input(const int8_t* X, uint32_t cols, uint32_t K) {
        if (!X || cols == 0u || K == 0u) {
            throw std::invalid_argument("invalid prepare_gemm_input dimensions");
        }
        PreparedGemmInput prep{};
        prep.cols = cols;
        prep.batch_cols = K;
        prep.ready_mask = 0u;
        const size_t total = size_t(cols) * size_t(K);
        prep.x_bytes.resize(total);
        std::memcpy(prep.x_bytes.data(), X, total);
        return prep;
    }

    static PreparedGemmInput prepare_gemm_input(const std::vector<uint8_t>& X,
                                                uint32_t cols, uint32_t K) {
        if (X.size() != size_t(cols) * size_t(K)) {
            throw std::invalid_argument("prepare_gemm_input vector size mismatch");
        }
        return prepare_gemm_input(reinterpret_cast<const int8_t*>(X.data()), cols, K);
    }

    // Async scheduler submission reusing a shared PreparedGemmInput with zero copy.
    uint64_t submit_gemm_job_prepared(GnoHandle h, uint32_t asid, uint32_t priority_band,
                                      std::shared_ptr<const PreparedGemmInput> prepared_x) {
        if (!prepared_x || !prepared_x->valid()) {
            throw std::invalid_argument("invalid PreparedGemmInput");
        }
        const PreparedGemmInput* raw = prepared_x.get();
        return submit_prepared_job_internal(h, asid, priority_band, raw, std::move(prepared_x));
    }

    // Synchronous zero-copy prepared GEMM execution writing into y_out (rows x K).
    void submit_gemm_job_prepared(uint32_t asid, GnoHandle h,
                                  const PreparedGemmInput& prepared_x,
                                  std::vector<int64_t>& y_out,
                                  uint32_t priority_band = 0u) {
        if (!prepared_x.valid()) {
            throw std::invalid_argument("invalid PreparedGemmInput");
        }
        const uint64_t jid = submit_prepared_job_internal(h, asid, priority_band, &prepared_x, nullptr);
        while (finished_jobs_.find(jid) == finished_jobs_.end()) {
            if (!step_scheduler(64u)) break;
        }
        auto it = finished_jobs_.find(jid);
        if (it == finished_jobs_.end() || !it->second.published) {
            if (it != finished_jobs_.end()) finished_jobs_.erase(it);
            throw std::runtime_error("prepared GEMM job did not complete");
        }
        y_out = std::move(it->second.output);
        finished_jobs_.erase(it);
    }

    // Synchronous zero-copy prepared GEMM execution writing into caller-owned int64_t* buffer.
    void submit_gemm_job_prepared(uint32_t asid, GnoHandle h,
                                  const PreparedGemmInput& prepared_x,
                                  int64_t* y_out,
                                  uint32_t priority_band = 0u) {
        if (!y_out) throw std::invalid_argument("null y_out buffer");
        std::vector<int64_t> tmp;
        submit_gemm_job_prepared(asid, h, prepared_x, tmp, priority_band);
        if (!tmp.empty()) {
            std::memcpy(y_out, tmp.data(), tmp.size() * sizeof(int64_t));
        }
    }

    void cancel_job(uint64_t job_id) {
        for (uint32_t b = 0; b < kGnoSchedBands; ++b) {
            for (uint32_t s = 0; s < kGnoSchedSlotsPerBand; ++s) {
                auto& j = sched_bands_[b][s];
                if (j.active && j.desc.job_id == job_id) {
                    j.desc.cancelled = 1u;
                    return;
                }
            }
        }
    }

    // Advance up to max_tiles page-tile work items in strict priority band order.
    // Returns number of tiles executed (or cancelled transitions processed).
    uint32_t step_scheduler(uint32_t max_tiles = 1u) {
        uint32_t steps = 0;
        while (steps < max_tiles) {
            ActiveJob* chosen = nullptr;
            for (uint32_t b = 0; b < kGnoSchedBands && !chosen; ++b) {
                for (uint32_t s = 0; s < kGnoSchedSlotsPerBand; ++s) {
                    if (sched_bands_[b][s].active) {
                        chosen = &sched_bands_[b][s];
                        break;
                    }
                }
            }
            if (!chosen) break;

            auto& job = *chosen;
            auto& slot = slots_[job.slot_index];
            const bool epoch_revoked = (asid_epochs_[job.desc.asid] != job.desc.admitted_epoch);
            const bool rights_lost =
                slot.occupied && ((slot.rights_mask & job.desc.required_rights) != job.desc.required_rights);

            // Cooperative page-boundary cancellation check
            if (job.desc.cancelled || epoch_revoked || rights_lost) {
                finalize_job(job, GnoJobStatus::Cancelled, false);
                ++steps;
                continue;
            }

            job.desc.status = uint32_t(GnoJobStatus::Running);
            const uint32_t tile = job.desc.next_tile++;
            const bool ok = execute_page_tile(job, tile);
            if (!ok) {
                finalize_job(job, GnoJobStatus::Failed, false);
                ++steps;
                continue;
            }
            ++job.desc.completed_tiles;
            ++steps;

            if (job.desc.completed_tiles == job.desc.total_tiles) {
                // Dependent row-collection barrier: re-check cancellation/revocation before publish
                const bool revoked_at_barrier =
                    job.desc.cancelled ||
                    (asid_epochs_[job.desc.asid] != job.desc.admitted_epoch) ||
                    (slot.occupied && ((slot.rights_mask & job.desc.required_rights) != job.desc.required_rights));
                if (revoked_at_barrier) {
                    finalize_job(job, GnoJobStatus::Cancelled, false);
                } else {
                    finalize_job(job, GnoJobStatus::Completed, true);
                }
            }
        }
        return steps;
    }

    uint32_t drain_scheduler() {
        uint32_t total = 0;
        while (uint32_t s = step_scheduler(64u)) total += s;
        return total;
    }

    struct JobRecord {
        GnoTileJobDesc desc{};
        bool published = false;
        std::vector<int64_t> output;
    };

    const JobRecord* find_completed_job(uint64_t job_id) const {
        auto it = finished_jobs_.find(job_id);
        return it == finished_jobs_.end() ? nullptr : &it->second;
    }

    // ========================================================================
    // Phase D.6: GPU-Initiated Binary Command Ring Dispatch
    // ========================================================================
    uint32_t execute_command(GnoCommandEntry& cmd,
                             const std::vector<uint8_t>* in_buf = nullptr,
                             std::vector<uint8_t>* out_buf = nullptr,
                             uint64_t* out_job_id = nullptr) {
        if (cmd.abi_magic != kGnoAbiMagic || cmd.abi_version != kGnoAbiVersion || cmd.reserved != 0u) {
            cmd.status = 1u;
            return cmd.status;
        }
        try {
            switch (static_cast<GnoOpcode>(cmd.opcode)) {
                case GnoOpcode::Nop:
                    cmd.status = 0u;
                    return 0u;
                case GnoOpcode::LoadRange: {
                    if (!out_buf) { cmd.status = 2u; return 2u; }
                    *out_buf = read_range(cmd.handle, cmd.asid, cmd.arg0, cmd.arg1);
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::StoreCowPage: {
                    if (!in_buf) { cmd.status = 2u; return 2u; }
                    (void)update_page_cow(cmd.handle, cmd.asid, uint32_t(cmd.arg0), *in_buf);
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::DirectMatvec: {
                    if (!in_buf || !out_job_id) { cmd.status = 2u; return 2u; }
                    *out_job_id = submit_matvec_job(cmd.handle, cmd.asid, uint32_t(cmd.arg0), *in_buf);
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::DirectGemm: {
                    if (!in_buf || !out_job_id) { cmd.status = 2u; return 2u; }
                    *out_job_id = submit_gemm_job(cmd.handle, cmd.asid, uint32_t(cmd.arg0),
                                                  *in_buf, uint32_t(cmd.arg1));
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::RevokeEpoch: {
                    revoke_asid_epoch(cmd.asid);
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::CompactArena: {
                    (void)compact_arena();
                    cmd.status = 0u;
                    return 0u;
                }
                case GnoOpcode::RetireObject: {
                    retire_object(cmd.handle, cmd.asid);
                    cmd.status = 0u;
                    return 0u;
                }
                default:
                    cmd.status = 3u;
                    return 3u;
            }
        } catch (...) {
            cmd.status = 4u;
            return 4u;
        }
    }

    // Inspection helpers
    const GnoTelemetry& telemetry() const noexcept { return telemetry_; }
    const GnoCvasStats& stats() const noexcept { return telemetry_; }
    void set_enable_page_dedup(bool enable) {
        enable_page_dedup_ = enable;
        if (enable_page_dedup_) {
            for (auto& kv : extents_) {
                auto& rec = kv.second;
                if (!rec.indexed_in_dedup) {
                    const uint32_t pcrc = (rec.has_arena_extent && rec.desc.compressed_bytes > 0u)
                                              ? crc32(arena_.data(rec.arena_extent),
                                                      rec.desc.compressed_bytes)
                                              : 0u;
                    rec.dedup_key = PageDedupKey{
                        rec.desc.codec_mode, rec.desc.compressed_bytes, rec.desc.crc32, pcrc};
                    rec.indexed_in_dedup = true;
                    dedup_index_.insert(rec.dedup_key, kv.first);
                }
            }
        }
    }
    bool page_dedup_enabled() const noexcept { return enable_page_dedup_; }
    size_t dedup_bucket_count() const noexcept { return dedup_index_.bucket_count(); }
    StorageArena::FragmentationStats arena_stats() const noexcept { return arena_.stats(); }
    uint32_t current_asid_epoch(uint32_t asid) const {
        if (asid >= kGnoMaxAsids) throw std::invalid_argument("invalid ASID");
        return asid_epochs_[asid];
    }
    bool is_slot_permanently_retired(uint32_t slot_idx) const {
        return slot_idx < kGnoMaxObjects && slots_[slot_idx].retired_forever;
    }
    uint32_t object_version(GnoHandle h, uint32_t asid) const {
        return resolve_live_slot(h, asid, kGnoRightsNone).current_version->content_version;
    }
    uint32_t live_extent_count() const noexcept { return uint32_t(extents_.size()); }
    void set_verify_crc_on_compute(bool enable) noexcept { verify_crc_on_compute_ = enable; }
    bool verify_crc_on_compute() const noexcept { return verify_crc_on_compute_; }
    uint32_t object_asid(GnoHandle h) const {
        if (!h.is_valid() || h.slot() >= kGnoMaxObjects) throw std::invalid_argument("invalid handle");
        const auto& slot = slots_[h.slot()];
        if (!slot.occupied || slot.retiring || slot.retired_forever || slot.generation != h.generation())
            throw std::runtime_error("stale handle");
        return slot.owner_asid;
    }

    struct ExportedPage {
        GnoExtentDesc desc{};
        std::vector<uint8_t> payload;
    };
    struct ExportedSnapshot {
        uint32_t asid = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint32_t rights_mask = 0;
        uint32_t content_version = 1;
        bool hybrid_codecs_enabled = false;
        std::vector<Model> models;
        std::vector<uint8_t> types;
        gno_hybrid::GnoLowRankBasis lowrank_basis;
        std::vector<ExportedPage> pages;
    };

    ExportedPage export_page(GnoHandle h, uint32_t asid, uint32_t page_idx) const {
        const auto& slot = resolve_live_slot(h, asid, kGnoRightsRead);
        const auto& ver = *slot.current_version;
        if (page_idx >= ver.page_extent_ids.size()) throw std::out_of_range("page_idx out of range");
        const auto& rec = extents_.at(ver.page_extent_ids[page_idx]);
        ExportedPage ep{};
        ep.desc = rec.desc;
        if (rec.has_arena_extent && rec.desc.compressed_bytes > 0u) {
            const uint8_t* ptr = arena_.data(rec.arena_extent);
            ep.payload.assign(ptr, ptr + rec.desc.compressed_bytes);
        }
        return ep;
    }

    ExportedSnapshot export_snapshot(GnoHandle h, uint32_t asid) const {
        const auto& slot = resolve_live_slot(h, asid, kGnoRightsRead);
        const auto& ver = *slot.current_version;
        ExportedSnapshot snap{};
        snap.asid = asid;
        snap.rows = ver.rows;
        snap.cols = ver.cols;
        snap.rights_mask = slot.rights_mask;
        snap.content_version = ver.content_version;
        snap.hybrid_codecs_enabled = slot.hybrid_codecs_enabled;
        snap.models = ver.models;
        snap.types = ver.types;
        snap.lowrank_basis = ver.lowrank_basis;
        snap.pages.reserve(ver.page_extent_ids.size());
        for (uint32_t p = 0; p < ver.page_extent_ids.size(); ++p) {
            snap.pages.push_back(export_page(h, asid, p));
        }
        return snap;
    }

    GnoHandle admit_exported_snapshot(const ExportedSnapshot& snap,
                                      uint32_t requested_base_vpn = UINT32_MAX) {
        if (snap.asid >= kGnoMaxAsids || !snap.rows || !snap.cols)
            throw std::invalid_argument("invalid snapshot metadata");
        const uint64_t logical_bytes = uint64_t(snap.rows) * uint64_t(snap.cols);
        const uint32_t num_pages = uint32_t((logical_bytes + kGnoPageSize - 1u) / kGnoPageSize);
        if (snap.pages.size() != num_pages || snap.models.size() != snap.types.size())
            throw std::invalid_argument("snapshot page/model mismatch");

        uint32_t slot_idx = UINT32_MAX;
        for (uint32_t i = 0; i < kGnoMaxObjects; ++i) {
            if (!slots_[i].occupied && !slots_[i].retired_forever && slots_[i].versions.empty()) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx == UINT32_MAX) throw std::runtime_error("object slot table exhausted");
        const uint32_t base_vpn = find_free_vpn_range(snap.asid, num_pages, requested_base_vpn);
        if (base_vpn == UINT32_MAX) throw std::runtime_error("ASID virtual address space exhausted");

        // Verify every page's decode + CRC-32 before arena allocation
        std::array<uint8_t, kGnoPageSize> scratch{};
        std::vector<BitProgram> progs(num_pages);
        std::vector<bool> has_bp(num_pages, false);
        for (uint32_t p = 0; p < num_pages; ++p) {
            const auto& pg = snap.pages[p];
            const uint32_t plen = page_byte_len(logical_bytes, p);
            const uint64_t p_addr = uint64_t(p) * kGnoPageSize;
            if (pg.desc.logical_bytes != plen || pg.payload.size() != pg.desc.compressed_bytes)
                throw std::runtime_error("snapshot page length mismatch");
            const uint8_t* ptr = pg.payload.empty() ? nullptr : pg.payload.data();
            bool ok = false;
            switch (pg.desc.codec_mode) {
                case kGnoCodecRaw:
                    ok = (pg.payload.size() == plen) && (crc32(ptr, plen) == pg.desc.crc32);
                    break;
                case kGnoCodecNeural: {
                    if (!pg.desc.model_slot || pg.desc.model_slot > snap.models.size()) break;
                    const PageMeta meta{pg.desc.compressed_bytes, kNeural, pg.desc.crc32};
                    const uint32_t mi = pg.desc.model_slot - 1u;
                    if (pg.desc.model_type == kCoordinateModel) {
                        ok = decode_coordinate(snap.models[mi], p_addr, ptr, meta, scratch.data(), plen);
                        if (ok && compile_bit_program(snap.models[mi], p_addr, progs[p])) has_bp[p] = true;
                    } else {
                        ok = decode_page(snap.models[mi], ptr, meta, scratch.data(), plen);
                    }
                    break;
                }
                case kGnoCodecBlockLz:
                    ok = gno_hybrid::decode_block_lz(ptr, pg.desc.compressed_bytes, scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                case kGnoCodecBytePlaneLz:
                    ok = gno_hybrid::decode_byte_plane_lz(ptr, pg.desc.compressed_bytes, scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                case kGnoCodecSparsePage:
                    ok = gno_hybrid::decode_sparse_page(ptr, pg.desc.compressed_bytes, scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                case kGnoCodecLowRankPage:
                    ok = gno_hybrid::decode_lowrank_page(snap.lowrank_basis, ptr, pg.desc.compressed_bytes,
                                                         scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                case kGnoCodecBytePlaneDirect:
                    ok = gno_hybrid::decode_byte_plane_direct(ptr, pg.desc.compressed_bytes, scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                case kGnoCodecBytePlaneDirect4:
                    ok = gno_hybrid::decode_byte_plane_direct4(ptr, pg.desc.compressed_bytes, scratch.data(), plen) &&
                         (crc32(scratch.data(), plen) == pg.desc.crc32);
                    break;
                default:
                    ok = false;
                    break;
            }
            if (!ok) {
                ++telemetry_.crc_rejections;
                throw std::runtime_error("snapshot restore CRC/codec verification failed");
            }
        }

        std::vector<uint64_t> allocated_ids;
        allocated_ids.reserve(num_pages);
        try {
            for (uint32_t p = 0; p < num_pages; ++p) {
                const auto& pg = snap.pages[p];
                const uint8_t* ptr = pg.payload.empty() ? nullptr : pg.payload.data();
                const uint64_t eid = alloc_extent_record(
                    ptr, pg.desc.compressed_bytes, pg.desc.logical_bytes, pg.desc.crc32,
                    pg.desc.content_version, pg.desc.flags & ~kGnoExtentCowShared,
                    pg.desc.model_slot, pg.desc.codec_mode, pg.desc.model_type, has_bp[p], progs[p]);
                allocated_ids.push_back(eid);
            }
        } catch (...) {
            for (uint64_t eid : allocated_ids) release_extent_ref(eid);
            throw;
        }

        auto ver = std::make_shared<VersionSnapshot>();
        ver->content_version = snap.content_version;
        ver->rows = snap.rows;
        ver->cols = snap.cols;
        ver->logical_bytes = logical_bytes;
        ver->models = snap.models;
        ver->types = snap.types;
        ver->lowrank_basis = snap.lowrank_basis;
        ver->lowrank_v_crc32 =
            (ver->lowrank_basis.valid && !ver->lowrank_basis.V.empty())
                ? crc32(reinterpret_cast<const uint8_t*>(ver->lowrank_basis.V.data()),
                        uint32_t(ver->lowrank_basis.V.size()))
                : 0u;
        ver->page_extent_ids = std::move(allocated_ids);
        ver->pin_count = 0u;

        auto& slot = slots_[slot_idx];
        slot.occupied = true;
        slot.retiring = false;
        slot.hybrid_codecs_enabled = snap.hybrid_codecs_enabled;
        slot.owner_asid = snap.asid;
        slot.rights_mask = snap.rights_mask;
        slot.base_vpn = base_vpn;
        slot.num_pages = num_pages;
        slot.current_version = ver;
        slot.versions.push_back(ver);

        const uint32_t cur_epoch = asid_epochs_[snap.asid];
        for (uint32_t p = 0; p < num_pages; ++p) {
            map_pte(snap.asid, base_vpn + p, ver->page_extent_ids[p], cur_epoch, snap.rights_mask);
        }
        return GnoHandle::make(slot.generation, slot_idx);
    }

private:
    struct ExtentRecord {
        GnoExtentDesc desc{};
        StorageArena::Extent arena_extent{};
        bool has_arena_extent = false;
        bool has_bit_program = false;
        BitProgram program{};
        uint32_t refcount = 0;
        bool indexed_in_dedup = false;
        PageDedupKey dedup_key{};
    };

    struct VersionSnapshot {
        uint32_t content_version = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint64_t logical_bytes = 0;
        std::vector<Model> models;
        std::vector<uint8_t> types;
        gno_hybrid::GnoLowRankBasis lowrank_basis;
        uint32_t lowrank_v_crc32 = 0;
        std::vector<uint64_t> page_extent_ids;
        uint32_t pin_count = 0;
    };

    struct ObjectSlot {
        uint32_t slot_index = 0;
        uint32_t generation = 1u;
        bool occupied = false;
        bool retiring = false;
        bool retired_forever = false;
        bool hybrid_codecs_enabled = false;
        uint32_t owner_asid = 0;
        uint32_t rights_mask = 0;
        uint32_t base_vpn = 0;
        uint32_t num_pages = 0;
        std::shared_ptr<VersionSnapshot> current_version;
        std::vector<std::shared_ptr<VersionSnapshot>> versions;
    };

    struct ActiveJob {
        bool active = false;
        uint32_t slot_index = 0;
        uint32_t base_vpn = 0;
        uint32_t batch_cols = 1;
        GnoTileJobDesc desc{};
        std::shared_ptr<VersionSnapshot> version;
        std::shared_ptr<const PreparedGemmInput> prepared_shared;
        const PreparedGemmInput* prepared_raw = nullptr;
        std::vector<uint8_t> x;
        std::vector<int64_t> prefix_x;
        std::vector<int64_t> prefix_x_even;
        std::vector<int64_t> prefix_x_odd;
        std::array<std::vector<int64_t>, 4> prefix_x_mod4;
        std::vector<int64_t> lowrank_proj;
        std::shared_ptr<const PreparedGemmInput::LowRankVxEntry> lowrank_proj_cached;
        std::vector<int64_t> partial_y;

        const uint8_t* x_data() const noexcept {
            return prepared_raw ? prepared_raw->x_bytes.data() : x.data();
        }
        const int64_t* lowrank_proj_data() const noexcept {
            if (lowrank_proj_cached) return lowrank_proj_cached->vx.data();
            return lowrank_proj.empty() ? nullptr : lowrank_proj.data();
        }
        const int64_t* prefix_x_data() const {
            return prepared_raw ? prepared_raw->ensure_full_prefix()
                                : (prefix_x.empty() ? nullptr : prefix_x.data());
        }
        const int64_t* prefix_even_data() const {
            if (prepared_raw) {
                prepared_raw->ensure_stride2_prefix();
                return prepared_raw->prefix_even.data();
            }
            return prefix_x_even.empty() ? nullptr : prefix_x_even.data();
        }
        const int64_t* prefix_odd_data() const {
            if (prepared_raw) {
                prepared_raw->ensure_stride2_prefix();
                return prepared_raw->prefix_odd.data();
            }
            return prefix_x_odd.empty() ? nullptr : prefix_x_odd.data();
        }
        const int64_t* prefix_mod4_data(uint32_t lane) const {
            if (prepared_raw) {
                prepared_raw->ensure_stride4_prefix();
                return prepared_raw->prefix_mod4[lane].data();
            }
            return prefix_x_mod4[lane].empty() ? nullptr : prefix_x_mod4[lane].data();
        }
    };

    static uint32_t page_byte_len(uint64_t logical_bytes, uint32_t page_idx) noexcept {
        const uint64_t off = uint64_t(page_idx) * kGnoPageSize;
        return uint32_t(std::min<uint64_t>(kGnoPageSize, logical_bytes - off));
    }

    static bool bit_program_equal(const BitProgram& a, const BitProgram& b) noexcept {
        return a.constant == b.constant &&
               std::memcmp(a.coefficient, b.coefficient, sizeof(a.coefficient)) == 0;
    }

    void retain_extent_ref(uint64_t eid) {
        auto& rec = extents_.at(eid);
        if (rec.refcount == 1u) {
            ++telemetry_.shared_extents;
        }
        ++rec.refcount;
        rec.desc.flags |= kGnoExtentCowShared;
    }

    uint64_t alloc_extent_record(const uint8_t* payload, uint32_t comp_bytes,
                                 uint32_t logical_bytes, uint32_t crc,
                                 uint32_t content_version, uint32_t flags,
                                 uint16_t model_slot, uint8_t codec_mode, uint8_t model_type,
                                 bool has_prog, const BitProgram& prog) {
        PageDedupKey key{};
        if (enable_page_dedup_) {
            const uint32_t payload_crc =
                (comp_bytes > 0u && payload != nullptr) ? crc32(payload, comp_bytes) : 0u;
            key = PageDedupKey{codec_mode, comp_bytes, crc, payload_crc};
            if (const auto* bucket = dedup_index_.find_candidates(key)) {
                const uint32_t norm_flags = flags & ~kGnoExtentCowShared;
                for (uint64_t cand_eid : *bucket) {
                    auto it = extents_.find(cand_eid);
                    if (it == extents_.end()) continue;
                    const auto& existing = it->second;
                    if (existing.desc.codec_mode != codec_mode ||
                        existing.desc.compressed_bytes != comp_bytes ||
                        existing.desc.logical_bytes != logical_bytes ||
                        existing.desc.crc32 != crc ||
                        existing.desc.model_slot != model_slot ||
                        existing.desc.model_type != model_type ||
                        (existing.desc.flags & ~kGnoExtentCowShared) != norm_flags ||
                        existing.has_bit_program != has_prog) {
                        continue;
                    }
                    if (has_prog && !bit_program_equal(existing.program, prog)) {
                        continue;
                    }
                    // Always verify exact byte-for-byte compressed payload equality
                    if (comp_bytes == 0u) {
                        if (existing.has_arena_extent) continue;
                    } else {
                        if (!existing.has_arena_extent || payload == nullptr) continue;
                        const uint8_t* existing_ptr = arena_.data(existing.arena_extent);
                        if (std::memcmp(existing_ptr, payload, comp_bytes) != 0) continue;
                    }
                    retain_extent_ref(cand_eid);
                    ++telemetry_.dedup_hits;
                    telemetry_.dedup_saved_bytes += comp_bytes;
                    return cand_eid;
                }
            }
        }

        ExtentRecord rec{};
        rec.desc.compressed_bytes = comp_bytes;
        rec.desc.logical_bytes = logical_bytes;
        rec.desc.crc32 = crc;
        rec.desc.content_version = content_version;
        rec.desc.flags = flags;
        rec.desc.model_slot = model_slot;
        rec.desc.codec_mode = codec_mode;
        rec.desc.model_type = model_type;
        rec.has_bit_program = has_prog;
        rec.program = prog;
        rec.refcount = 1u;

        if (comp_bytes > 0u) {
            std::vector<uint8_t> tmp(payload, payload + comp_bytes);
            rec.arena_extent = arena_.allocate(tmp);
            rec.has_arena_extent = true;
            rec.desc.arena_offset = rec.arena_extent.offset;
        } else {
            rec.has_arena_extent = false;
            rec.desc.arena_offset = 0u;
        }

        const uint64_t eid = next_extent_id_++;
        if (enable_page_dedup_) {
            rec.indexed_in_dedup = true;
            rec.dedup_key = key;
        }
        extents_.emplace(eid, rec);
        if (enable_page_dedup_) {
            dedup_index_.insert(key, eid);
        }
        return eid;
    }

    void release_extent_ref(uint64_t eid) {
        auto it = extents_.find(eid);
        if (it == extents_.end()) return;
        auto& rec = it->second;
        if (rec.refcount > 1u) {
            --rec.refcount;
            if (rec.refcount == 1u) {
                if (telemetry_.shared_extents > 0u) --telemetry_.shared_extents;
                rec.desc.flags &= ~kGnoExtentCowShared;
            }
            return;
        }
        if (rec.indexed_in_dedup) {
            dedup_index_.erase(rec.dedup_key, eid);
        }
        if (rec.has_arena_extent) {
            arena_.release(rec.arena_extent);
        }
        extents_.erase(it);
    }

    uint64_t submit_prepared_job_internal(GnoHandle h, uint32_t asid, uint32_t priority_band,
                                          const PreparedGemmInput* prepared_raw,
                                          std::shared_ptr<const PreparedGemmInput> prepared_shared) {
        if (priority_band >= kGnoSchedBands) throw std::invalid_argument("invalid priority band");
        if (!prepared_raw || !prepared_raw->valid()) {
            throw std::invalid_argument("invalid PreparedGemmInput");
        }
        auto& slot = resolve_live_slot_mut(h, asid, kGnoRightsCompute);
        auto ver = slot.current_version;
        if (prepared_raw->cols != ver->cols) {
            throw std::invalid_argument("PreparedGemmInput cols mismatch");
        }

        auto& band = sched_bands_[priority_band];
        uint32_t sidx = UINT32_MAX;
        for (uint32_t i = 0; i < kGnoSchedSlotsPerBand; ++i) {
            if (!band[i].active) {
                sidx = i;
                break;
            }
        }
        if (sidx == UINT32_MAX) throw std::runtime_error("scheduler priority band full");

        const uint64_t jid = next_job_id_++;
        const uint32_t batch_cols = prepared_raw->batch_cols;
        ++ver->pin_count;

        ActiveJob job{};
        job.active = true;
        job.slot_index = h.slot();
        job.base_vpn = slot.base_vpn;
        job.batch_cols = batch_cols;
        job.version = ver;
        job.prepared_shared = std::move(prepared_shared);
        job.prepared_raw = prepared_raw;

        // Reuse or lazily compute shared-basis ExactLowRank V * X projection inside PreparedGemmInput.
        if (ver->lowrank_basis.valid) {
            bool need_lr_proj = false;
            for (uint64_t eid : ver->page_extent_ids) {
                if (extents_.at(eid).desc.codec_mode == kGnoCodecLowRankPage) {
                    need_lr_proj = true;
                    break;
                }
            }
            if (need_lr_proj) {
                bool cache_hit = false;
                job.lowrank_proj_cached = prepared_raw->get_or_compute_lowrank_vx_with_crc(
                    ver->lowrank_basis, ver->lowrank_v_crc32, &cache_hit);
                if (cache_hit) {
                    ++telemetry_.lowrank_vx_hits;
                } else {
                    ++telemetry_.lowrank_vx_misses;
                }
            }
        }

        job.partial_y.assign(size_t(ver->rows) * batch_cols, 0);

        GnoTileJobDesc& d = job.desc;
        d.job_id = jid;
        d.handle = h;
        d.asid = asid;
        d.priority_band = priority_band;
        d.required_rights = kGnoRightsCompute;
        d.admitted_epoch = asid_epochs_[asid];
        d.content_version = ver->content_version;
        d.total_tiles = uint32_t(ver->page_extent_ids.size());
        d.next_tile = 0u;
        d.completed_tiles = 0u;
        d.status = uint32_t(GnoJobStatus::Queued);
        d.cancelled = 0u;
        d.rows = ver->rows;
        d.cols = ver->cols;

        band[sidx] = std::move(job);
        ++telemetry_.jobs_submitted;
        ++telemetry_.prepared_gemm_jobs;
        return jid;
    }

    const ObjectSlot& resolve_live_slot(GnoHandle h, uint32_t asid, uint32_t req_rights) const {
        if (!h.is_valid() || h.slot() >= kGnoMaxObjects || asid >= kGnoMaxAsids) {
            ++telemetry_.stale_handle_rejections;
            throw std::invalid_argument("invalid GNO handle or ASID");
        }
        const auto& slot = slots_[h.slot()];
        if (!slot.occupied || slot.retiring || slot.retired_forever ||
            slot.generation != h.generation() || slot.owner_asid != asid) {
            ++telemetry_.stale_handle_rejections;
            throw std::runtime_error("stale, retired, or unauthorized GNO handle");
        }
        if ((slot.rights_mask & req_rights) != req_rights) {
            ++telemetry_.rights_rejections;
            throw std::runtime_error("missing required GNO rights");
        }
        return slot;
    }

    ObjectSlot& resolve_live_slot_mut(GnoHandle h, uint32_t asid, uint32_t req_rights) {
        (void)resolve_live_slot(h, asid, req_rights);
        return slots_[h.slot()];
    }

    uint32_t find_free_vpn_range(uint32_t asid, uint32_t count, uint32_t requested) const {
        auto is_free = [&](uint32_t start) {
            if (start + count > kGnoPagesPerAsid) return false;
            for (uint32_t p = 0; p < count; ++p) {
                const auto* pte = get_pte_const(asid, start + p);
                if (pte && pte->extent_id) return false;
            }
            return true;
        };
        if (requested != UINT32_MAX) {
            return is_free(requested) ? requested : UINT32_MAX;
        }
        for (uint32_t start = 0; start + count <= kGnoPagesPerAsid; ) {
            bool ok = true;
            for (uint32_t p = 0; p < count; ++p) {
                const auto* pte = get_pte_const(asid, start + p);
                if (pte && pte->extent_id) {
                    start = start + p + 1u;
                    ok = false;
                    break;
                }
            }
            if (ok) return start;
        }
        return UINT32_MAX;
    }

    const GnoCvasPte* get_pte_const(uint32_t asid, uint32_t vpn) const noexcept {
        const uint32_t l1 = vpn >> 6;
        const uint32_t l2 = vpn & 63u;
        if (!page_tables_[asid][l1]) return nullptr;
        return &(*page_tables_[asid][l1])[l2];
    }

    GnoCvasPte* get_pte_mut(uint32_t asid, uint32_t vpn) {
        const uint32_t l1 = vpn >> 6;
        const uint32_t l2 = vpn & 63u;
        if (!page_tables_[asid][l1]) {
            page_tables_[asid][l1] = std::make_unique<std::array<GnoCvasPte, kGnoPtLevelSize>>();
            page_tables_[asid][l1]->fill(GnoCvasPte{});
        }
        return &(*page_tables_[asid][l1])[l2];
    }

    void map_pte(uint32_t asid, uint32_t vpn, uint64_t eid, uint32_t epoch, uint32_t rights) {
        auto* pte = get_pte_mut(asid, vpn);
        pte->extent = extents_.at(eid).desc;
        pte->extent_id = eid;
        pte->asid_epoch = epoch;
        pte->rights_mask = rights;
    }

    void unmap_pte(uint32_t asid, uint32_t vpn) {
        auto* pte = get_pte_mut(asid, vpn);
        *pte = GnoCvasPte{};
    }

    void invalidate_tlb_entry(uint32_t asid, uint32_t vpn) noexcept {
        for (auto& e : tlb_) {
            if (e.logical_bytes && e.asid == asid && e.vpn == vpn) {
                e = GnoTlbEntry{};
                return;
            }
        }
    }

    bool decode_extent_checked(uint64_t eid, const VersionSnapshot& ver,
                               uint64_t page_addr, uint8_t* out, bool verify_crc = true) const {
        const auto& rec = extents_.at(eid);
        const uint8_t* ptr = rec.has_arena_extent ? arena_.data(rec.arena_extent) : nullptr;
        const uint32_t len = rec.desc.logical_bytes;
        switch (rec.desc.codec_mode) {
            case kGnoCodecRaw: {
                if (len != rec.desc.compressed_bytes || !ptr) return false;
                std::memcpy(out, ptr, len);
                return !verify_crc || (crc32(out, len) == rec.desc.crc32);
            }
            case kGnoCodecNeural: {
                if (!rec.desc.model_slot || rec.desc.model_slot > ver.models.size()) return false;
                const PageMeta meta{rec.desc.compressed_bytes, kNeural, rec.desc.crc32};
                const uint32_t mi = rec.desc.model_slot - 1u;
                if (rec.desc.model_type == kCoordinateModel) {
                    return decode_coordinate(ver.models[mi], page_addr, ptr, meta, out, len);
                }
                return decode_page(ver.models[mi], ptr, meta, out, len);
            }
            case kGnoCodecBlockLz:
                return gno_hybrid::decode_block_lz(ptr, rec.desc.compressed_bytes, out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            case kGnoCodecBytePlaneLz:
                return gno_hybrid::decode_byte_plane_lz(ptr, rec.desc.compressed_bytes, out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            case kGnoCodecSparsePage:
                return gno_hybrid::decode_sparse_page(ptr, rec.desc.compressed_bytes, out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            case kGnoCodecLowRankPage:
                return gno_hybrid::decode_lowrank_page(ver.lowrank_basis, ptr, rec.desc.compressed_bytes,
                                                       out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            case kGnoCodecBytePlaneDirect:
                return gno_hybrid::decode_byte_plane_direct(ptr, rec.desc.compressed_bytes, out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            case kGnoCodecBytePlaneDirect4:
                return gno_hybrid::decode_byte_plane_direct4(ptr, rec.desc.compressed_bytes, out, len) &&
                       (!verify_crc || (crc32(out, len) == rec.desc.crc32));
            default:
                return false;
        }
    }

    // Exact direct evaluation of BitProgram over [p0, p1) mapped to columns [c0, c1)
    // using O(1) prefix-sum interval differences, zero 4 KiB page decode.
    static int64_t eval_bit_program_segment(const BitProgram& prog,
                                            const int64_t* prefix_x,
                                            uint32_t p0, uint32_t p1, uint32_t c0) noexcept {
        int64_t acc = int64_t(prog.constant) * (prefix_x[c0 + (p1 - p0)] - prefix_x[c0]);
        for (uint32_t k = 0; k < kPageBits; ++k) {
            const int16_t coeff = prog.coefficient[k];
            if (!coeff) continue;
            const uint32_t half = 1u << k;
            const uint32_t period = half << 1;
            int64_t bit_sum = 0;
            uint32_t base = (p0 / period) * period;
            while (base < p1) {
                const uint32_t lo = std::max(p0, base + half);
                const uint32_t hi = std::min(p1, base + period);
                if (lo < hi) {
                    bit_sum += prefix_x[c0 + (hi - p0)] - prefix_x[c0 + (lo - p0)];
                }
                base += period;
            }
            acc += int64_t(coeff) * bit_sum;
        }
        return acc;
    }

    bool execute_page_tile(ActiveJob& job, uint32_t page_idx) {
        const auto& ver = *job.version;
        const uint64_t eid = ver.page_extent_ids[page_idx];
        const auto& rec = extents_.at(eid);
        const uint32_t K = job.batch_cols;

        // Exercise CVAS/TLB translation when object is still mapped (non-retiring)
        if (!slots_[job.slot_index].retiring) {
            GnoExtentDesc ext{};
            (void)translate_vpn(job.desc.asid, job.base_vpn + page_idx, kGnoRightsCompute, ext);
        }

        const uint64_t p_start = uint64_t(page_idx) * kGnoPageSize;
        const uint64_t p_end = p_start + rec.desc.logical_bytes;
        const uint32_t first_row = uint32_t(p_start / ver.cols);
        const uint32_t last_row = uint32_t((p_end - 1u) / ver.cols);

        // Route 1: Direct BitProgram coordinate execution (zero 4 KiB decode)
        if (rec.has_bit_program && rec.desc.codec_mode == kGnoCodecNeural &&
            rec.desc.model_type == kCoordinateModel) {
            bool is_zero_prog = (rec.program.constant == 0);
            for (uint32_t bk = 0; is_zero_prog && bk < kPageBits; ++bk) {
                if (rec.program.coefficient[bk] != 0) is_zero_prog = false;
            }
            if (!is_zero_prog) {
                const size_t pstride = size_t(ver.cols) + 1u;
                const int64_t* px = job.prefix_x_data();
                for (uint32_t r = first_row; r <= last_row; ++r) {
                    const uint64_t r_start = uint64_t(r) * ver.cols;
                    const uint64_t seg_lo = std::max(p_start, r_start);
                    const uint64_t seg_hi = std::min(p_end, r_start + ver.cols);
                    const uint32_t p0 = uint32_t(seg_lo - p_start);
                    const uint32_t p1 = uint32_t(seg_hi - p_start);
                    const uint32_t c0 = uint32_t(seg_lo - r_start);
                    int64_t* yrow = job.partial_y.data() + size_t(r) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        yrow[k] += eval_bit_program_segment(rec.program,
                                                            px + size_t(k) * pstride,
                                                            p0, p1, c0);
                    }
                }
            }
            if (rec.desc.compressed_bytes > 0u) {
                const uint8_t* in = arena_.data(rec.arena_extent);
                const uint32_t sz = rec.desc.compressed_bytes;
                const uint32_t n = rec.desc.logical_bytes;
                auto apply_corr = [&](uint32_t off, uint8_t xr) {
                    const uint64_t gpos = p_start + off;
                    const uint32_t r = uint32_t(gpos / ver.cols);
                    const uint32_t c = uint32_t(gpos % ver.cols);
                    int64_t delta = 0;
                    if (is_zero_prog) {
                        delta = int64_t(signed_byte(xr));
                    } else {
                        const int pred_s = eval_bit_program(rec.program, off);
                        const uint8_t pred_u = uint8_t(int8_t(pred_s));
                        const int actual_s = signed_byte(uint8_t(pred_u ^ xr));
                        delta = int64_t(actual_s - pred_s);
                    }
                    int64_t* yrow = job.partial_y.data() + size_t(r) * K;
                    const uint8_t* xrow = job.x_data() + size_t(c) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        yrow[k] += delta * int64_t(signed_byte(xrow[k]));
                    }
                };
                if (in[0] == kPatchList) {
                    for (uint32_t pos = 1; pos + 2 < sz; pos += 3) {
                        const uint32_t off = uint32_t(in[pos]) + 256u * uint32_t(in[pos + 1]);
                        apply_corr(off, in[pos + 2]);
                    }
                } else if (in[0] == kPatchBitmap) {
                    const uint32_t mask_bytes = (n + 7u) / 8u;
                    uint32_t pos = 1u + mask_bytes;
                    for (uint32_t off = 0; off < n; ++off) {
                        if (in[1u + (off >> 3)] & (1u << (off & 7u))) {
                            apply_corr(off, in[pos++]);
                        }
                    }
                }
            }
            ++telemetry_.direct_tiles_executed;
            ++telemetry_.direct_neural_tiles;
            return true;
        }

        // Route 2: Direct zero-skipping SparsePage GEMM (zero 4 KiB decode)
        if (rec.desc.codec_mode == kGnoCodecSparsePage && rec.has_arena_extent) {
            gno_hybrid::direct_gemm_sparse_page(
                arena_.data(rec.arena_extent), rec.desc.compressed_bytes,
                p_start, ver.cols, job.x_data(), K, job.partial_y.data());
            ++telemetry_.direct_tiles_executed;
            ++telemetry_.direct_sparse_tiles;
            return true;
        }

        // Route 3: Direct ExactLowRankPage GEMM reusing job/prepared-level P = V * X (zero 4 KiB decode)
        if (rec.desc.codec_mode == kGnoCodecLowRankPage && rec.has_arena_extent &&
            ver.lowrank_basis.valid && job.lowrank_proj_data() != nullptr) {
            const bool ok = gno_hybrid::direct_gemm_lowrank_page(
                ver.lowrank_basis, arena_.data(rec.arena_extent), rec.desc.compressed_bytes,
                first_row, job.lowrank_proj_data(), job.x_data(), K, job.partial_y.data());
            if (!ok) {
                ++telemetry_.crc_rejections;
                return false;
            }
            ++telemetry_.direct_tiles_executed;
            ++telemetry_.direct_lowrank_tiles;
            return true;
        }

        // Route 3b: Direct Stride-2 BytePlaneDirect GEMM (zero 4 KiB decode)
        if (rec.desc.codec_mode == kGnoCodecBytePlaneDirect && rec.has_arena_extent &&
            job.prefix_even_data() != nullptr) {
            const bool ok = gno_hybrid::direct_gemm_byte_plane_direct(
                arena_.data(rec.arena_extent), rec.desc.compressed_bytes,
                p_start, rec.desc.logical_bytes, ver.cols,
                job.prefix_even_data(), job.prefix_odd_data(),
                job.x_data(), K, job.partial_y.data());
            if (!ok) {
                ++telemetry_.crc_rejections;
                return false;
            }
            ++telemetry_.direct_tiles_executed;
            ++telemetry_.direct_byteplane_tiles;
            return true;
        }

        // Route 3c: Direct Stride-4 BytePlaneDirect4 GEMM (zero 4 KiB decode)
        if (rec.desc.codec_mode == kGnoCodecBytePlaneDirect4 && rec.has_arena_extent &&
            job.prefix_mod4_data(0u) != nullptr) {
            const int64_t* const p4[4] = {
                job.prefix_mod4_data(0u),
                job.prefix_mod4_data(1u),
                job.prefix_mod4_data(2u),
                job.prefix_mod4_data(3u),
            };
            const bool ok = gno_hybrid::direct_gemm_byte_plane_direct4(
                arena_.data(rec.arena_extent), rec.desc.compressed_bytes,
                p_start, rec.desc.logical_bytes, ver.cols,
                p4, job.x_data(), K, job.partial_y.data());
            if (!ok) {
                ++telemetry_.crc_rejections;
                return false;
            }
            ++telemetry_.direct_tiles_executed;
            ++telemetry_.direct_byteplane4_tiles;
            return true;
        }

        // Route 3d: Fused single-pass streaming BlockLz decode-and-accumulate GEMM
        if (rec.desc.codec_mode == kGnoCodecBlockLz && rec.has_arena_extent) {
            const bool ok = gno_hybrid::fused_gemm_block_lz(
                arena_.data(rec.arena_extent), rec.desc.compressed_bytes,
                p_start, rec.desc.logical_bytes, ver.cols,
                job.x_data(), K, job.partial_y.data(),
                verify_crc_on_compute_, rec.desc.crc32);
            if (!ok) {
                ++telemetry_.crc_rejections;
                return false;
            }
            ++telemetry_.fused_blocklz_tiles;
            ++telemetry_.fallback_tiles_executed;
            return true;
        }

        // Route 4: Fallback (zero-copy scan for admitted Raw when !verify_crc_on_compute_, else decode)
        uint8_t page_buf[kGnoPageSize];
        const uint8_t* page_ptr = nullptr;
        if (rec.desc.codec_mode == kGnoCodecRaw && !verify_crc_on_compute_ &&
            rec.has_arena_extent && rec.desc.compressed_bytes == rec.desc.logical_bytes) {
            page_ptr = arena_.data(rec.arena_extent);
        } else {
            if (!decode_extent_checked(eid, ver, p_start, page_buf, verify_crc_on_compute_)) {
                ++telemetry_.crc_rejections;
                return false;
            }
            page_ptr = page_buf;
        }
        for (uint32_t r = first_row; r <= last_row; ++r) {
            const uint64_t r_start = uint64_t(r) * ver.cols;
            const uint64_t seg_lo = std::max(p_start, r_start);
            const uint64_t seg_hi = std::min(p_end, r_start + ver.cols);
            const uint32_t p0 = uint32_t(seg_lo - p_start);
            const uint32_t c0 = uint32_t(seg_lo - r_start);
            const uint32_t len = uint32_t(seg_hi - seg_lo);
            int64_t* yrow = job.partial_y.data() + size_t(r) * K;
            for (uint32_t i = 0; i < len; ++i) {
                const int64_t a = int64_t(signed_byte(page_ptr[p0 + i]));
                const uint8_t* xrow = job.x_data() + size_t(c0 + i) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    yrow[k] += a * int64_t(signed_byte(xrow[k]));
                }
            }
        }
        ++telemetry_.fallback_tiles_executed;
        return true;
    }

    void finalize_job(ActiveJob& job, GnoJobStatus status, bool publish) {
        job.desc.status = uint32_t(status);
        JobRecord rec{};
        rec.desc = job.desc;
        rec.published = publish;
        if (publish) {
            rec.output = std::move(job.partial_y);
            ++telemetry_.jobs_completed;
        } else if (status == GnoJobStatus::Cancelled) {
            ++telemetry_.jobs_cancelled;
        }
        finished_jobs_[job.desc.job_id] = std::move(rec);

        // Unpin immutable version & trigger deferred reclamation if retiring/superseded
        auto ver = job.version;
        const uint32_t sidx = job.slot_index;
        job = ActiveJob{};
        if (ver && ver->pin_count > 0u) --ver->pin_count;

        auto& slot = slots_[sidx];
        reclaim_unpinned_versions(slot);
        if (slot.retiring) try_finalize_retirement(slot);
    }

    void reclaim_unpinned_versions(ObjectSlot& slot) {
        auto it = slot.versions.begin();
        while (it != slot.versions.end()) {
            const bool is_live_current = (!slot.retiring && (*it == slot.current_version));
            if (!is_live_current && (*it)->pin_count == 0u) {
                for (uint64_t eid : (*it)->page_extent_ids) release_extent_ref(eid);
                it = slot.versions.erase(it);
            } else {
                ++it;
            }
        }
    }

    void try_finalize_retirement(ObjectSlot& slot) {
        reclaim_unpinned_versions(slot);
        if (!slot.versions.empty()) return; // Still pinned by in-flight job(s)
        slot.current_version.reset();
        slot.occupied = false;
        slot.retiring = false;
        slot.rights_mask = 0u;
        slot.num_pages = 0u;
        if (slot.generation >= kGnoMaxGeneration) {
            slot.retired_forever = true;
            ++telemetry_.retired_slots_permanent;
        } else {
            ++slot.generation;
        }
    }

    StorageArena arena_;
    std::array<uint32_t, kGnoMaxAsids> asid_epochs_{};
    std::array<std::array<std::unique_ptr<std::array<GnoCvasPte, kGnoPtLevelSize>>, kGnoPtLevelSize>,
               kGnoMaxAsids>
        page_tables_{};
    std::array<GnoTlbEntry, kGnoTlbEntries> tlb_{};
    uint64_t tlb_tick_ = 0;

    std::array<ObjectSlot, kGnoMaxObjects> slots_{};
    std::unordered_map<uint64_t, ExtentRecord> extents_;
    uint64_t next_extent_id_ = 1u;

    std::array<std::array<ActiveJob, kGnoSchedSlotsPerBand>, kGnoSchedBands> sched_bands_{};
    uint64_t next_job_id_ = 1u;
    std::unordered_map<uint64_t, JobRecord> finished_jobs_;

    PageDedupIndex dedup_index_;
    bool enable_page_dedup_ = false;
    bool verify_crc_on_compute_ = false;
    mutable GnoTelemetry telemetry_{};
};

} // namespace nse
