#pragma once
#include "gno_cvas.h"
#include "gno_device_kernels.h"
#include "gno_hybrid_codec.h"
#include "gno_warp_sim.h"
#include "unified_envelope.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nse {

// Canonical alias for CVAS engine integration.
using GnoCvasEngine = GnoCvasAdapter;

// ============================================================================
// Preemptive Multi-Tenant QoS/SLA Tile Scheduler & Analytical Roofline Dispatcher
// ============================================================================
// Integrates GnoCvasAdapter (CVAS), PR #34/#37 dual-compile Host/CUDA Warp-32
// zero-bank-conflict swizzled & cooperative kernels (gno_device_kernels.h /
// gno_warp_sim.h), and UnifiedStorageEnvelope into a deterministic,
// tile-preemptive multi-tenant GEMM runtime.
//
// Invariants:
// - 100% bit-exact int64_t GEMM parity across all preempted and preempting jobs.
// - 0 bytes decompressed HBM writeback on all three Warp-32 fused routes
//   (WarpBytePlaneDirect4, WarpLowRank, WarpFusedBlockLZ).
// - Deterministic tile-boundary preemption: a Realtime job arriving while a
//   lower-priority job is active waits at most 1 tile quantum (0 tiles if
//   submitted at a tile boundary, <= 1 tile if arriving mid-tile), eliminating
//   unbounded FIFO head-of-line blocking.
// - Physical GPU execution remains pending Issue #1; HBM speedup figures are
//   deterministic Warp-32 128B-coalesced analytical roofline traffic ratios,
//   and latency percentiles are indicative host CPU measurements.

enum class QoSTier : uint8_t {
    Realtime = 0,
    Interactive = 1,
    Batch = 2,
};

inline const char* qos_tier_name(QoSTier t) noexcept {
    switch (t) {
        case QoSTier::Realtime: return "Realtime";
        case QoSTier::Interactive: return "Interactive";
        case QoSTier::Batch: return "Batch";
    }
    return "Unknown";
}

enum class DirectKernelRoute : uint8_t {
    WarpBytePlaneDirect4 = 0,
    WarpLowRank = 1,
    WarpFusedBlockLZ = 2,
    HostFallback = 3,
};

inline const char* direct_kernel_route_name(DirectKernelRoute r) noexcept {
    switch (r) {
        case DirectKernelRoute::WarpBytePlaneDirect4: return "WarpBytePlaneDirect4";
        case DirectKernelRoute::WarpLowRank: return "WarpLowRank";
        case DirectKernelRoute::WarpFusedBlockLZ: return "WarpFusedBlockLZ";
        case DirectKernelRoute::HostFallback: return "HostFallback";
    }
    return "Unknown";
}

enum class SchedulingPolicy : uint8_t {
    PreemptiveQoS = 0,
    NonPreemptiveFifo = 1,
};

inline const char* scheduling_policy_name(SchedulingPolicy p) noexcept {
    switch (p) {
        case SchedulingPolicy::PreemptiveQoS: return "PreemptiveQoS";
        case SchedulingPolicy::NonPreemptiveFifo: return "NonPreemptiveFifo";
    }
    return "Unknown";
}

struct RooflineDecision {
    DirectKernelRoute route = DirectKernelRoute::HostFallback;
    uint64_t estimated_fused_hbm_bytes = 0u;
    uint64_t estimated_baseline_hbm_bytes = 0u;
    double estimated_hbm_speedup = 1.0;
    uint32_t estimated_smem_bytes = 0u;
    bool zero_hbm_writeback = false;
    const char* reason = "host_fallback";
};

namespace qos_detail {

inline uint64_t round_up_128(uint64_t bytes) noexcept {
    return (bytes == 0u) ? 0u : ((bytes + 127u) & ~uint64_t(127u));
}

inline double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted[0];
    const double idx = (p / 100.0) * double(sorted.size() - 1u);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(sorted.size() - 1u, lo + 1u);
    const double frac = idx - double(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline bool decode_snapshot_page_host(const GnoCvasAdapter::ExportedSnapshot& snap,
                                      uint32_t page_idx, uint8_t* dst) {
    const auto& pg = snap.pages[page_idx];
    const uint32_t plen = pg.desc.logical_bytes;
    const uint8_t* ptr = pg.payload.empty() ? nullptr : pg.payload.data();
    const uint64_t p_addr = uint64_t(page_idx) * uint64_t(kGnoPageSize);

    switch (pg.desc.codec_mode) {
        case kGnoCodecRaw:
            if (pg.payload.size() != plen) return false;
            if (plen > 0u) std::memcpy(dst, ptr, plen);
            return true;
        case kGnoCodecNeural: {
            if (!pg.desc.model_slot || pg.desc.model_slot > snap.models.size()) return false;
            const PageMeta meta{pg.desc.compressed_bytes, kNeural, pg.desc.crc32};
            const uint32_t mi = pg.desc.model_slot - 1u;
            if (pg.desc.model_type == kCoordinateModel) {
                return decode_coordinate(snap.models[mi], p_addr, ptr, meta, dst, plen);
            }
            return decode_page(snap.models[mi], ptr, meta, dst, plen);
        }
        case kGnoCodecBlockLz:
            return gno_hybrid::decode_block_lz(ptr, pg.desc.compressed_bytes, dst, plen);
        case kGnoCodecBytePlaneLz:
            return gno_hybrid::decode_byte_plane_lz(ptr, pg.desc.compressed_bytes, dst, plen);
        case kGnoCodecSparsePage:
            return gno_hybrid::decode_sparse_page(ptr, pg.desc.compressed_bytes, dst, plen);
        case kGnoCodecBytePlaneDirect:
            return gno_hybrid::decode_byte_plane_direct(ptr, pg.desc.compressed_bytes, dst, plen);
        case kGnoCodecBytePlaneDirect4:
            return gno_hybrid::decode_byte_plane_direct4(ptr, pg.desc.compressed_bytes, dst, plen);
        case kGnoCodecLowRankPage:
            if (!snap.lowrank_basis.valid) return false;
            return gno_hybrid::decode_lowrank_page(snap.lowrank_basis, ptr,
                                                   pg.desc.compressed_bytes, dst, plen);
        default:
            return false;
    }
}

} // namespace qos_detail

// ============================================================================
// Analytical Roofline Route Selector (Zero-Overhead Cost Model)
// ============================================================================
// Inspects the compressed page codecs, shared-memory bounds, batch width K,
// and analytical 128B-coalesced Warp-32 HBM traffic model to pick the optimal
// direct-compute kernel route without decompressing to HBM.
inline RooflineDecision select_optimal_kernel(const GnoCvasAdapter::ExportedSnapshot& snap,
                                              uint32_t K) noexcept {
    RooflineDecision dec{};
    if (snap.rows == 0u || snap.cols == 0u || K == 0u || snap.pages.empty()) {
        dec.route = DirectKernelRoute::HostFallback;
        dec.reason = "empty_or_invalid_shape";
        return dec;
    }

    uint32_t bp4_pages = 0u;
    uint32_t lr_pages = 0u;
    uint32_t lz_pages = 0u;
    uint32_t raw_pages = 0u;
    uint32_t host_only_pages = 0u;
    uint64_t comp_bytes = 0u;
    uint64_t logical_bytes = 0u;

    for (const auto& pg : snap.pages) {
        comp_bytes += pg.desc.compressed_bytes;
        logical_bytes += pg.desc.logical_bytes;
        switch (pg.desc.codec_mode) {
            case kGnoCodecBytePlaneDirect4: ++bp4_pages; break;
            case kGnoCodecLowRankPage: ++lr_pages; break;
            case kGnoCodecBlockLz: ++lz_pages; break;
            case kGnoCodecRaw: ++raw_pages; break;
            default: ++host_only_pages; break;
        }
    }

    const uint64_t x_bytes = uint64_t(snap.cols) * uint64_t(K);
    const uint64_t y_bytes = uint64_t(snap.rows) * uint64_t(K) * uint64_t(sizeof(int64_t));
    const uint64_t num_pages = uint64_t(snap.pages.size());

    // Naive 2-kernel baseline HBM traffic:
    //   Kernel 1: read compressed (+ shared V if lowrank) + write decompressed logical_bytes
    //   Kernel 2: read decompressed logical_bytes + read X (per page) + write Y
    const uint64_t v_bytes = snap.lowrank_basis.valid ? uint64_t(snap.lowrank_basis.V.size()) : 0u;
    const uint64_t baseline_hbm =
        qos_detail::round_up_128(comp_bytes) +
        (lr_pages > 0u ? num_pages * qos_detail::round_up_128(v_bytes) : 0u) +
        2u * qos_detail::round_up_128(logical_bytes) +
        num_pages * qos_detail::round_up_128(x_bytes) +
        qos_detail::round_up_128(y_bytes);

    dec.estimated_baseline_hbm_bytes = baseline_hbm;

    // Host fallback if any page requires a non-Warp-32 codec or if all pages are Raw.
    if (host_only_pages > 0u || (bp4_pages == 0u && lr_pages == 0u && lz_pages == 0u)) {
        dec.route = DirectKernelRoute::HostFallback;
        dec.estimated_fused_hbm_bytes = baseline_hbm;
        dec.estimated_hbm_speedup = 1.0;
        dec.zero_hbm_writeback = false;
        dec.reason = (host_only_pages > 0u) ? "host_only_codec_present" : "raw_only_host_fallback";
        return dec;
    }

    // Verify per-kernel shared-memory and descriptor invariants for all present Warp codecs.
    const uint32_t pstride = snap.cols + 1u;
    if (bp4_pages > 0u && 4u * pstride > GnoBp4SwizzledSharedState::kMaxPrefixEntries) {
        dec.route = DirectKernelRoute::HostFallback;
        dec.estimated_fused_hbm_bytes = baseline_hbm;
        dec.estimated_hbm_speedup = 1.0;
        dec.zero_hbm_writeback = false;
        dec.reason = "bp4_prefix_exceeds_48kib_smem";
        return dec;
    }
    if (lr_pages > 0u) {
        const auto& b = snap.lowrank_basis;
        if (!b.valid || b.rank == 0u || b.rank > 4u || b.cols != snap.cols || b.denom <= 0) {
            dec.route = DirectKernelRoute::HostFallback;
            dec.estimated_fused_hbm_bytes = baseline_hbm;
            dec.estimated_hbm_speedup = 1.0;
            dec.zero_hbm_writeback = false;
            dec.reason = "invalid_lowrank_basis";
            return dec;
        }
    }

    // Select dominant Warp-32 fused route and compute analytical HBM traffic + smem footprint.
    uint32_t est_smem = 0u;
    uint64_t est_fused_hbm = 0u;
    if (bp4_pages >= lr_pages && bp4_pages >= lz_pages) {
        dec.route = DirectKernelRoute::WarpBytePlaneDirect4;
        const uint32_t max_k_tile =
            std::min<uint32_t>(16u, GnoBp4SwizzledSharedState::kMaxPrefixEntries / (4u * pstride));
        const uint32_t eff_k_tile = std::min<uint32_t>(K, max_k_tile);
        const uint32_t k_passes = (K + max_k_tile - 1u) / max_k_tile;
        est_smem = 4u * pstride * eff_k_tile * uint32_t(sizeof(int32_t)) +
                   uint32_t(sizeof(GnoBp4SwizzledSharedState) -
                            GnoBp4SwizzledSharedState::kMaxPrefixEntries * sizeof(int32_t));
        est_fused_hbm = qos_detail::round_up_128(comp_bytes) * k_passes +
                        num_pages * qos_detail::round_up_128(x_bytes) +
                        qos_detail::round_up_128(y_bytes);
        dec.reason = "warp_bp4_swizzled_zero_conflict_roofline";
    } else if (lr_pages >= bp4_pages && lr_pages >= lz_pages) {
        dec.route = DirectKernelRoute::WarpLowRank;
        const uint32_t eff_k_tile = std::min<uint32_t>(K, 16u);
        est_smem = uint32_t(snap.lowrank_basis.rank) * eff_k_tile * uint32_t(sizeof(int64_t)) +
                   256u + 8u + 4096u;
        est_fused_hbm = qos_detail::round_up_128(comp_bytes) +
                        num_pages * qos_detail::round_up_128(v_bytes) +
                        num_pages * qos_detail::round_up_128(x_bytes) +
                        qos_detail::round_up_128(y_bytes);
        dec.reason = "warp_lowrank_zero_writeback_roofline";
    } else {
        dec.route = DirectKernelRoute::WarpFusedBlockLZ;
        est_smem = uint32_t(sizeof(GnoBlockLzCoopSharedState));
        est_fused_hbm = qos_detail::round_up_128(comp_bytes) +
                        num_pages * qos_detail::round_up_128(x_bytes) +
                        qos_detail::round_up_128(y_bytes);
        dec.reason = "warp_blocklz_coop_zero_conflict_roofline";
    }

    if (est_smem > kGnoMaxSharedBytes) {
        dec.route = DirectKernelRoute::HostFallback;
        dec.estimated_fused_hbm_bytes = baseline_hbm;
        dec.estimated_hbm_speedup = 1.0;
        dec.estimated_smem_bytes = est_smem;
        dec.zero_hbm_writeback = false;
        dec.reason = "smem_budget_exceeded";
        return dec;
    }

    dec.estimated_fused_hbm_bytes = est_fused_hbm;
    dec.estimated_hbm_speedup =
        (est_fused_hbm > 0u) ? (double(baseline_hbm) / double(est_fused_hbm)) : 1.0;
    dec.estimated_smem_bytes = est_smem;
    dec.zero_hbm_writeback = true;
    return dec;
}

inline RooflineDecision select_optimal_kernel(const GnoCvasAdapter& adapter, GnoHandle h,
                                              uint32_t asid, uint32_t K) {
    const auto snap = adapter.export_snapshot(h, asid);
    return select_optimal_kernel(snap, K);
}

// ============================================================================
// QoS Job Spec, Result, and Telemetry Structs
// ============================================================================

struct QoSJobSpec {
    uint32_t tenant_asid = 1u;
    GnoHandle handle{};
    QoSTier tier = QoSTier::Batch;
    const uint8_t* X = nullptr; // Row-major INT8 input (cols x K)
    uint32_t K = 1u;
    uint32_t tile_rows = 0u;    // 0 => use scheduler default_tile_rows
    std::string label;
};

struct QoSJobResult {
    uint64_t job_id = 0u;
    uint32_t tenant_asid = 0u;
    QoSTier tier = QoSTier::Batch;
    std::string label;
    DirectKernelRoute route = DirectKernelRoute::HostFallback;
    RooflineDecision roofline{};
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t K = 0u;
    uint32_t tile_rows = 16u;
    uint32_t total_tiles = 0u;
    uint32_t tiles_executed = 0u;
    uint64_t arrival_tile = 0u;
    uint64_t first_start_tile = 0u;
    uint64_t finish_tile = 0u;
    uint64_t wait_tiles = 0u;
    uint64_t turnaround_tiles = 0u;
    uint32_t times_preempted = 0u;
    double host_cpu_us = 0.0;
    double host_wait_plus_exec_us = 0.0;
    GnoWarpProfile fused_profile{};
    GnoWarpProfile baseline_profile{};
    uint64_t hbm_bytes_fused = 0u;
    uint64_t hbm_bytes_baseline = 0u;
    uint64_t writeback_bytes = 0u;
    std::vector<int64_t> Y;
    bool completed = false;
};

struct QoSTierMetrics {
    uint64_t jobs_submitted = 0u;
    uint64_t jobs_completed = 0u;
    uint64_t tiles_executed = 0u;
    uint64_t max_wait_tiles = 0u;
    uint64_t total_wait_tiles = 0u;
    uint64_t max_turnaround_tiles = 0u;
    uint64_t preemptions_suffered = 0u;
    double p50_host_latency_us = 0.0;
    double p99_host_latency_us = 0.0;
};

struct QoSSchedulerStats {
    SchedulingPolicy policy = SchedulingPolicy::PreemptiveQoS;
    uint64_t total_jobs_submitted = 0u;
    uint64_t total_jobs_completed = 0u;
    uint64_t total_tiles_executed = 0u;
    uint64_t preemptions_count = 0u;
    uint64_t max_realtime_wait_tiles = 0u;
    uint64_t max_interactive_wait_tiles = 0u;
    uint64_t max_batch_wait_tiles = 0u;
    std::array<QoSTierMetrics, 3> tier_metrics{};
    uint64_t hbm_bytes_fused = 0u;
    uint64_t hbm_bytes_baseline = 0u;
    uint64_t writeback_bytes = 0u;
    double analytical_hbm_speedup = 1.0;
    uint32_t max_smem_footprint_bytes = 0u;
    uint64_t smem_bank_conflicts = 0u;
    double host_p50_job_us = 0.0;
    double host_p99_job_us = 0.0;
};

struct QoSSchedulerConfig {
    SchedulingPolicy policy = SchedulingPolicy::PreemptiveQoS;
    uint32_t default_tile_rows = 16u;
    bool simulate_baseline = true;
};

// ============================================================================
// GnoQoSScheduler: Deterministic Tile-Boundary Preemptive Multi-Tenant Engine
// ============================================================================
class GnoQoSScheduler {
public:
    explicit GnoQoSScheduler(QoSSchedulerConfig cfg = QoSSchedulerConfig{}) : cfg_(cfg) {
        if (cfg_.default_tile_rows == 0u) cfg_.default_tile_rows = 16u;
    }

    const QoSSchedulerConfig& config() const noexcept { return cfg_; }
    uint64_t tile_clock() const noexcept { return global_tile_clock_; }

    void reset() {
        jobs_.clear();
        for (auto& q : tier_queues_) q.clear();
        fifo_queue_.clear();
        next_job_id_ = 1u;
        current_job_id_ = 0u;
        global_tile_clock_ = 0u;
        preemptions_count_ = 0u;
    }

    bool has_pending_jobs() const noexcept {
        if (cfg_.policy == SchedulingPolicy::NonPreemptiveFifo) {
            return !fifo_queue_.empty();
        }
        return !tier_queues_[0].empty() || !tier_queues_[1].empty() || !tier_queues_[2].empty();
    }

    uint64_t submit_gemm(const GnoCvasAdapter& adapter, const QoSJobSpec& spec) {
        if (!spec.X || spec.K == 0u) {
            throw std::invalid_argument("GnoQoSScheduler::submit_gemm: null X or K == 0");
        }
        auto snap = adapter.export_snapshot(spec.handle, spec.tenant_asid);
        if (snap.rows == 0u || snap.cols == 0u) {
            throw std::invalid_argument("GnoQoSScheduler::submit_gemm: empty matrix");
        }

        const uint64_t jid = next_job_id_++;
        JobState st{};
        st.res.job_id = jid;
        st.res.tenant_asid = spec.tenant_asid;
        st.res.tier = spec.tier;
        st.res.label = spec.label;
        st.res.rows = snap.rows;
        st.res.cols = snap.cols;
        st.res.K = spec.K;
        st.res.tile_rows = (spec.tile_rows > 0u) ? spec.tile_rows : cfg_.default_tile_rows;
        st.res.total_tiles = (snap.rows + st.res.tile_rows - 1u) / st.res.tile_rows;
        st.res.arrival_tile = global_tile_clock_;
        st.res.roofline = select_optimal_kernel(snap, spec.K);
        st.res.route = st.res.roofline.route;
        st.res.Y.assign(size_t(snap.rows) * size_t(spec.K), 0);
        st.submit_tp = Clock::now();

        // Copy input X so caller buffer lifetime cannot invalidate queued jobs.
        st.x_buf.assign(spec.X, spec.X + size_t(snap.cols) * size_t(spec.K));

        // Pack compressed extents into a contiguous per-job arena buffer so
        // GnoDeviceGemmArgs has stable pointers independent of CVAS compaction.
        st.extents.reserve(snap.pages.size());
        size_t total_comp = 0u;
        for (const auto& pg : snap.pages) total_comp += pg.payload.size();
        st.arena_buf.reserve(total_comp + 64u);
        for (const auto& pg : snap.pages) {
            GnoExtentDesc d = pg.desc;
            d.arena_offset = uint64_t(st.arena_buf.size());
            st.arena_buf.insert(st.arena_buf.end(), pg.payload.begin(), pg.payload.end());
            st.extents.push_back(d);
        }
        if (st.arena_buf.empty()) st.arena_buf.push_back(0u);
        st.snap = std::move(snap);

        jobs_.emplace(jid, std::move(st));
        if (cfg_.policy == SchedulingPolicy::NonPreemptiveFifo) {
            fifo_queue_.push_back(jid);
        } else {
            tier_queues_[size_t(spec.tier)].push_back(jid);
        }
        return jid;
    }

    // Executes exactly one deterministic row-tile quantum on the highest-priority
    // eligible job (or current FIFO job under NonPreemptiveFifo).
    // Returns true if a tile was executed, false if all queues are empty.
    bool step_tile() {
        const uint64_t selected_id = pick_next_job_id();
        if (selected_id == 0u) return false;

        // Detect preemption of an in-progress lower-priority job at tile boundary.
        if (current_job_id_ != 0u && current_job_id_ != selected_id) {
            auto prev_it = jobs_.find(current_job_id_);
            if (prev_it != jobs_.end() && !prev_it->second.res.completed) {
                ++preemptions_count_;
                ++prev_it->second.res.times_preempted;
            }
        }
        current_job_id_ = selected_id;

        JobState& job = jobs_.at(selected_id);
        if (!job.started) {
            job.started = true;
            job.res.first_start_tile = global_tile_clock_;
            job.res.wait_tiles = job.res.first_start_tile - job.res.arrival_tile;
        }

        const uint32_t r0 = job.next_row;
        const uint32_t r1 = std::min<uint32_t>(job.res.rows, r0 + job.res.tile_rows);
        const uint64_t tile_byte_hi = uint64_t(r1) * uint64_t(job.res.cols);
        const uint32_t num_pages = uint32_t(job.extents.size());

        const auto t_start = Clock::now();

        GnoDeviceGemmArgs args = make_device_args(job);
        GnoDeviceLowRankDesc lr = make_lowrank_desc(job);

        uint32_t p = job.next_page;
        while (p < num_pages && uint64_t(p) * uint64_t(kGnoPageSize) < tile_byte_hi) {
            if (job.res.route != DirectKernelRoute::HostFallback) {
                execute_warp_page(job, args, lr, p);
            } else {
                execute_host_page(job, p);
            }
            ++p;
        }
        job.next_page = p;
        job.next_row = r1;
        ++job.res.tiles_executed;
        ++global_tile_clock_;

        const auto t_end = Clock::now();
        job.res.host_cpu_us +=
            std::chrono::duration<double, std::micro>(t_end - t_start).count();

        if (job.next_row >= job.res.rows) {
            finalize_job(job, args);
            pop_front_job(selected_id, job.res.tier);
            current_job_id_ = 0u;
        }
        return true;
    }

    uint64_t run_until_empty() {
        uint64_t steps = 0u;
        while (step_tile()) {
            ++steps;
        }
        return steps;
    }

    bool is_job_completed(uint64_t job_id) const {
        auto it = jobs_.find(job_id);
        if (it == jobs_.end()) throw std::out_of_range("GnoQoSScheduler: unknown job_id");
        return it->second.res.completed;
    }

    const QoSJobResult& job_result(uint64_t job_id) const {
        auto it = jobs_.find(job_id);
        if (it == jobs_.end()) throw std::out_of_range("GnoQoSScheduler: unknown job_id");
        return it->second.res;
    }

    QoSSchedulerStats stats() const {
        QoSSchedulerStats st{};
        st.policy = cfg_.policy;
        st.total_tiles_executed = global_tile_clock_;
        st.preemptions_count = preemptions_count_;

        std::array<std::vector<double>, 3> tier_lat;
        std::vector<double> all_lat;

        for (const auto& kv : jobs_) {
            const QoSJobResult& r = kv.second.res;
            const size_t ti = size_t(r.tier);
            auto& tm = st.tier_metrics[ti];
            ++st.total_jobs_submitted;
            ++tm.jobs_submitted;
            tm.tiles_executed += r.tiles_executed;
            tm.preemptions_suffered += r.times_preempted;

            if (r.completed) {
                ++st.total_jobs_completed;
                ++tm.jobs_completed;
                tm.total_wait_tiles += r.wait_tiles;
                if (r.wait_tiles > tm.max_wait_tiles) tm.max_wait_tiles = r.wait_tiles;
                if (r.turnaround_tiles > tm.max_turnaround_tiles) {
                    tm.max_turnaround_tiles = r.turnaround_tiles;
                }
                st.hbm_bytes_fused += r.hbm_bytes_fused;
                st.hbm_bytes_baseline += r.hbm_bytes_baseline;
                st.writeback_bytes += r.writeback_bytes;
                if (r.fused_profile.smem_footprint_bytes > st.max_smem_footprint_bytes) {
                    st.max_smem_footprint_bytes = r.fused_profile.smem_footprint_bytes;
                }
                st.smem_bank_conflicts += r.fused_profile.smem_bank_conflicts;
                tier_lat[ti].push_back(r.host_wait_plus_exec_us);
                all_lat.push_back(r.host_wait_plus_exec_us);
            }
        }

        st.max_realtime_wait_tiles = st.tier_metrics[size_t(QoSTier::Realtime)].max_wait_tiles;
        st.max_interactive_wait_tiles = st.tier_metrics[size_t(QoSTier::Interactive)].max_wait_tiles;
        st.max_batch_wait_tiles = st.tier_metrics[size_t(QoSTier::Batch)].max_wait_tiles;

        for (size_t ti = 0u; ti < 3u; ++ti) {
            std::sort(tier_lat[ti].begin(), tier_lat[ti].end());
            st.tier_metrics[ti].p50_host_latency_us =
                qos_detail::percentile_sorted(tier_lat[ti], 50.0);
            st.tier_metrics[ti].p99_host_latency_us =
                qos_detail::percentile_sorted(tier_lat[ti], 99.0);
        }
        std::sort(all_lat.begin(), all_lat.end());
        st.host_p50_job_us = qos_detail::percentile_sorted(all_lat, 50.0);
        st.host_p99_job_us = qos_detail::percentile_sorted(all_lat, 99.0);

        if (st.hbm_bytes_fused > 0u) {
            st.analytical_hbm_speedup =
                double(st.hbm_bytes_baseline) / double(st.hbm_bytes_fused);
        }
        return st;
    }

#if defined(__unix__) || defined(__APPLE__)
    // Commits multi-tenant CVAS + StorageService state via UnifiedStorageEnvelope.
    EnvelopeCommitStats checkpoint_envelope(UnifiedStorageEnvelope& env,
                                            const GnoCvasAdapter& adapter,
                                            const StorageService& svc) const {
        return env.commit_epoch(adapter, svc);
    }

    // Performs warm crash-safe recovery via UnifiedStorageEnvelope and resets
    // transient scheduler queues so post-recovery jobs run cleanly on restored handles.
    EnvelopeRecoveryStats recover_envelope(UnifiedStorageEnvelope& env,
                                           GnoCvasAdapter& adapter,
                                           StorageService& svc) {
        reset();
        return env.recover_all(adapter, svc);
    }
#endif

private:
    using Clock = std::chrono::steady_clock;

    struct JobState {
        QoSJobResult res{};
        GnoCvasAdapter::ExportedSnapshot snap{};
        std::vector<uint8_t> arena_buf;
        std::vector<GnoExtentDesc> extents;
        std::vector<uint8_t> x_buf;
        uint32_t next_row = 0u;
        uint32_t next_page = 0u;
        bool started = false;
        Clock::time_point submit_tp{};
        GnoWarpProfile fused_profile_acc{};
    };

    uint64_t pick_next_job_id() const noexcept {
        if (cfg_.policy == SchedulingPolicy::NonPreemptiveFifo) {
            if (current_job_id_ != 0u) return current_job_id_;
            return fifo_queue_.empty() ? 0u : fifo_queue_.front();
        }
        for (size_t ti = 0u; ti < 3u; ++ti) {
            if (!tier_queues_[ti].empty()) return tier_queues_[ti].front();
        }
        return 0u;
    }

    void pop_front_job(uint64_t job_id, QoSTier tier) {
        if (cfg_.policy == SchedulingPolicy::NonPreemptiveFifo) {
            if (!fifo_queue_.empty() && fifo_queue_.front() == job_id) {
                fifo_queue_.pop_front();
            }
        } else {
            auto& q = tier_queues_[size_t(tier)];
            if (!q.empty() && q.front() == job_id) {
                q.pop_front();
            }
        }
    }

    static GnoDeviceGemmArgs make_device_args(JobState& job) noexcept {
        GnoDeviceGemmArgs args{};
        args.arena_base = job.arena_buf.data();
        args.extents = job.extents.data();
        args.X = job.x_buf.data();
        for (int i = 0; i < 4; ++i) args.prefix_mod4[i] = nullptr;
        args.Y = job.res.Y.data();
        args.rows = job.res.rows;
        args.cols = job.res.cols;
        args.K = job.res.K;
        args.num_pages = uint32_t(job.extents.size());
        args.page_size = kGnoPageSize;
        args.flags = 0u;
        return args;
    }

    static GnoDeviceLowRankDesc make_lowrank_desc(const JobState& job) noexcept {
        GnoDeviceLowRankDesc lr{};
        const auto& b = job.snap.lowrank_basis;
        if (b.valid && !b.V.empty()) {
            lr.V = b.V.data();
            lr.proj_VX = nullptr;
            lr.denom = b.denom;
            lr.rank = b.rank;
            lr.cols = b.cols;
            lr.valid = 1u;
            lr.reserved = 0u;
        }
        return lr;
    }

    void execute_warp_page(JobState& job, const GnoDeviceGemmArgs& args,
                           const GnoDeviceLowRankDesc& lr, uint32_t page_idx) {
        const uint8_t mode = job.extents[page_idx].codec_mode;
        SimWarpCtx ctx;
        bool ok = false;
        if (mode == kGnoCodecBytePlaneDirect4) {
            ctx.set_smem_base(&bp4_smem_);
            ok = gno_dev::gno_warp_byteplane_direct4_swizzled_gemm(ctx, args, page_idx, bp4_smem_);
        } else if (mode == kGnoCodecLowRankPage) {
            ctx.set_smem_base(&lr_smem_);
            ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, page_idx, lr_smem_);
        } else if (mode == kGnoCodecBlockLz) {
            ctx.set_smem_base(&lz_smem_);
            ok = gno_dev::gno_warp_fused_blocklz_coop_gemm(ctx, args, page_idx, lz_smem_);
        } else if (mode == kGnoCodecRaw) {
            ctx.set_smem_base(&lr_smem_);
            ctx.record_smem_footprint(uint32_t(sizeof(lr_smem_.reduce_buf)));
            ok = gno_dev::gno_warp_raw_page_gemm(ctx, args, page_idx, lr_smem_.reduce_buf);
        }
        if (!ok) {
            throw std::runtime_error("GnoQoSScheduler: Warp-32 kernel failed on page " +
                                     std::to_string(page_idx));
        }
        job.fused_profile_acc.merge(ctx.profile());
    }

    static void execute_host_page(JobState& job, uint32_t page_idx) {
        std::array<uint8_t, kGnoPageSize> decoded{};
        if (!qos_detail::decode_snapshot_page_host(job.snap, page_idx, decoded.data())) {
            throw std::runtime_error("GnoQoSScheduler: host fallback decode failed on page " +
                                     std::to_string(page_idx));
        }
        const uint32_t plen = job.extents[page_idx].logical_bytes;
        const uint64_t page_start = uint64_t(page_idx) * uint64_t(kGnoPageSize);
        const uint32_t cols = job.res.cols;
        const uint32_t K = job.res.K;
        for (uint32_t i = 0u; i < plen; ++i) {
            const uint64_t gpos = page_start + uint64_t(i);
            const uint32_t r = uint32_t(gpos / cols);
            const uint32_t c = uint32_t(gpos % cols);
            const int64_t a = int64_t(signed_byte(decoded[i]));
            if (a == 0) continue;
            int64_t* y_row = job.res.Y.data() + size_t(r) * K;
            const uint8_t* x_row = job.x_buf.data() + size_t(c) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                y_row[k] += a * int64_t(signed_byte(x_row[k]));
            }
        }
    }

    void finalize_job(JobState& job, const GnoDeviceGemmArgs& args) {
        job.res.completed = true;
        job.res.finish_tile = global_tile_clock_;
        job.res.turnaround_tiles = job.res.finish_tile - job.res.arrival_tile;
        job.res.host_wait_plus_exec_us =
            std::chrono::duration<double, std::micro>(Clock::now() - job.submit_tp).count();

        if (job.res.route != DirectKernelRoute::HostFallback) {
            job.fused_profile_acc.kernel_launches = 1u;
            job.res.fused_profile = job.fused_profile_acc;
            job.res.hbm_bytes_fused = job.res.fused_profile.total_hbm_bytes();
            job.res.writeback_bytes = job.res.fused_profile.decompressed_hbm_writeback_bytes;

            if (cfg_.simulate_baseline) {
                std::vector<int64_t> y_base(size_t(args.rows) * size_t(args.K), 0);
                const gno_hybrid::GnoLowRankBasis* basis_ptr =
                    job.snap.lowrank_basis.valid ? &job.snap.lowrank_basis : nullptr;
                const bool ok = simulate_naive_decompress_then_gemm(
                    args, basis_ptr, y_base.data(), job.res.baseline_profile);
                if (!ok) {
                    throw std::runtime_error("GnoQoSScheduler: baseline simulation failed");
                }
                job.res.hbm_bytes_baseline = job.res.baseline_profile.total_hbm_bytes();
            } else {
                job.res.hbm_bytes_baseline = job.res.roofline.estimated_baseline_hbm_bytes;
            }
        } else {
            job.res.hbm_bytes_fused = job.res.roofline.estimated_fused_hbm_bytes;
            job.res.hbm_bytes_baseline = job.res.roofline.estimated_baseline_hbm_bytes;
            job.res.writeback_bytes = 0u;
        }
    }

    QoSSchedulerConfig cfg_{};
    std::unordered_map<uint64_t, JobState> jobs_;
    std::array<std::deque<uint64_t>, 3> tier_queues_{};
    std::deque<uint64_t> fifo_queue_;
    uint64_t next_job_id_ = 1u;
    uint64_t current_job_id_ = 0u;
    uint64_t global_tile_clock_ = 0u;
    uint64_t preemptions_count_ = 0u;

    // Reusable POD shared-memory workspaces for Warp-32 zero-conflict simulation (zero per-tile heap alloc).
    GnoBp4SwizzledSharedState bp4_smem_{};
    GnoLowRankSharedState lr_smem_{};
    GnoBlockLzCoopSharedState lz_smem_{};
};

} // namespace nse
