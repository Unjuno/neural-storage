#include "nse/gno_qos_scheduler.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        auto base = std::filesystem::temp_directory_path();
        std::string suffix = tag + "_" + std::to_string(uint64_t(::getpid()));
        dir = base / suffix;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * size_t(K), 0);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(A[size_t(r) * cols + c]));
            for (uint32_t k = 0u; k < K; ++k) {
                Y[size_t(r) * K + k] += a * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

std::vector<uint8_t> make_fp32_bp4_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i + 3u < out.size(); i += 4u) {
        const uint32_t elem = uint32_t(i >> 2);
        out[i + 0u] = ((rng() % 32u) == 0u) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        out[i + 1u] = uint8_t(((elem >> 2) & 0x07u) << 4);
        out[i + 2u] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        out[i + 3u] = ((rng() % 16u) == 0u) ? 0xBFu : 0x3Fu;
    }
    return out;
}

std::vector<uint8_t> make_lowrank_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const int u1 = int(r / 16u) - 4;
        const int u2 = int(r % 4u) - 2;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int v1 = int(c / 32u) - 4;
            const int v2 = int(c % 8u) - 4;
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    std::mt19937 rng(seed);
    const uint32_t n_res = std::max<uint32_t>(4u, rows / 4u);
    for (uint32_t i = 0u; i < n_res; ++i) {
        const uint32_t blk = (rows > 16u) ? ((rng() % (rows / 16u)) * 16u) : 0u;
        const uint32_t rr = std::min<uint32_t>(rows - 1u, blk + 5u + (rng() % 10u));
        const uint32_t cc = rng() % cols;
        plain[size_t(rr) * cols + cc] ^= uint8_t(1u + (rng() % 7u));
    }
    return plain;
}

std::vector<uint8_t> make_blocklz_tensor(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    const char* phrase = "GNO-QoS-Warp32-Fused-BlockLZ-Tenant-Workload-2026! ";
    const size_t plen = 51u;
    for (size_t i = 0; i < out.size(); ++i) {
        if ((i % 256u) < 48u) {
            out[i] = uint8_t('A');
        } else if ((i % 256u) < 96u) {
            out[i] = uint8_t("QOS"[i % 3u]);
        } else {
            out[i] = uint8_t(phrase[i % plen]);
        }
    }
    return out;
}

std::vector<uint8_t> make_incompressible_raw(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (auto& b : out) b = uint8_t(rng() & 0xFFu);
    return out;
}

std::vector<uint8_t> make_input_x(uint32_t cols, uint32_t K, uint32_t seed) {
    std::vector<uint8_t> x(size_t(cols) * K, 0u);
    std::mt19937 rng(seed);
    for (auto& v : x) v = uint8_t(rng() & 0xFFu);
    return x;
}

// Helper to admit an object with an explicit codec via ExportedSnapshot so each
// Warp-32 kernel route (BytePlaneDirect4, ExactLowRank, BlockLZ, Raw) is tested directly.
nse::GnoHandle admit_forced_codec(nse::GnoCvasAdapter& cvas, uint32_t asid,
                                  const std::vector<uint8_t>& plain, uint32_t rows, uint32_t cols,
                                  uint8_t codec_mode) {
    nse::GnoCvasAdapter::ExportedSnapshot snap{};
    snap.asid = asid;
    snap.rows = rows;
    snap.cols = cols;
    snap.rights_mask = nse::kGnoRightsRead | nse::kGnoRightsWrite | nse::kGnoRightsCompute;
    snap.content_version = 1u;
    snap.hybrid_codecs_enabled = true;

    if (codec_mode == nse::kGnoCodecLowRankPage) {
        auto basis = nse::gno_hybrid::fit_exact_lowrank_basis(plain.data(), rows, cols, 4u);
        NSE_CHECK(basis.valid);
        snap.lowrank_basis = basis;
    }

    const uint32_t num_pages =
        uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
    snap.pages.reserve(num_pages);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t off = size_t(p) * nse::kGnoPageSize;
        const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plain.size() - off));
        nse::GnoCvasAdapter::ExportedPage ep{};
        ep.desc.logical_bytes = len;
        ep.desc.crc32 = nse::crc32(plain.data() + off, len);
        ep.desc.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;

        bool ok = false;
        if (codec_mode == nse::kGnoCodecBytePlaneDirect4) {
            ok = nse::gno_hybrid::encode_byte_plane_direct4(plain.data() + off, len, ep.payload);
            ep.desc.codec_mode = nse::kGnoCodecBytePlaneDirect4;
        } else if (codec_mode == nse::kGnoCodecLowRankPage) {
            ok = nse::gno_hybrid::encode_lowrank_page(snap.lowrank_basis, plain.data() + off, len,
                                                      ep.payload);
            ep.desc.codec_mode = nse::kGnoCodecLowRankPage;
        } else if (codec_mode == nse::kGnoCodecBlockLz) {
            ok = nse::gno_hybrid::encode_block_lz(plain.data() + off, len, ep.payload);
            ep.desc.codec_mode = nse::kGnoCodecBlockLz;
        } else {
            ep.payload.assign(plain.data() + off, plain.data() + off + len);
            ep.desc.codec_mode = nse::kGnoCodecRaw;
            ep.desc.flags = nse::kGnoExtentValid;
            ok = true;
        }
        NSE_CHECK(ok && !ep.payload.empty());
        ep.desc.compressed_bytes = uint32_t(ep.payload.size());
        snap.pages.push_back(std::move(ep));
    }
    return cvas.admit_exported_snapshot(snap);
}

// ============================================================================
// Test 1: PR #34 CUDA Warp-32 kernels seamlessly on CVAS objects + Roofline
// ============================================================================
void test_roofline_and_warp32_cvas_integration() {
    nse::GnoCvasAdapter cvas(8ull << 20);
    cvas.set_enable_page_dedup(true);

    const uint32_t rows = 64u, cols = 256u, K = 8u;
    const auto p_bp4 = make_fp32_bp4_tensor(rows, cols, 101u);
    const auto p_lr = make_lowrank_tensor(rows, cols, 202u);
    const auto p_lz = make_blocklz_tensor(rows, cols);
    const auto p_raw = make_incompressible_raw(rows, cols, 303u);

    const auto h_bp4 = admit_forced_codec(cvas, 1u, p_bp4, rows, cols, nse::kGnoCodecBytePlaneDirect4);
    const auto h_lr = admit_forced_codec(cvas, 2u, p_lr, rows, cols, nse::kGnoCodecLowRankPage);
    const auto h_lz = admit_forced_codec(cvas, 3u, p_lz, rows, cols, nse::kGnoCodecBlockLz);
    const auto h_raw = admit_forced_codec(cvas, 4u, p_raw, rows, cols, nse::kGnoCodecRaw);

    // Verify analytical roofline route selector picks exact optimal route
    const auto d_bp4 = nse::select_optimal_kernel(cvas, h_bp4, 1u, K);
    const auto d_lr = nse::select_optimal_kernel(cvas, h_lr, 2u, K);
    const auto d_lz = nse::select_optimal_kernel(cvas, h_lz, 3u, K);
    const auto d_raw = nse::select_optimal_kernel(cvas, h_raw, 4u, K);

    NSE_CHECK(d_bp4.route == nse::DirectKernelRoute::WarpBytePlaneDirect4);
    NSE_CHECK(d_bp4.zero_hbm_writeback && d_bp4.estimated_smem_bytes <= nse::kGnoMaxSharedBytes);
    NSE_CHECK(d_lr.route == nse::DirectKernelRoute::WarpLowRank);
    NSE_CHECK(d_lr.zero_hbm_writeback && d_lr.estimated_smem_bytes <= nse::kGnoMaxSharedBytes);
    NSE_CHECK(d_lz.route == nse::DirectKernelRoute::WarpFusedBlockLZ);
    NSE_CHECK(d_lz.zero_hbm_writeback && d_lz.estimated_smem_bytes <= nse::kGnoMaxSharedBytes);
    NSE_CHECK(d_raw.route == nse::DirectKernelRoute::HostFallback);

    const auto X = make_input_x(cols, K, 404u);
    nse::GnoQoSScheduler sched;
    const uint64_t j_bp4 = sched.submit_gemm(cvas, {1u, h_bp4, nse::QoSTier::Realtime, X.data(), K, 16u, "bp4"});
    const uint64_t j_lr = sched.submit_gemm(cvas, {2u, h_lr, nse::QoSTier::Interactive, X.data(), K, 16u, "lr"});
    const uint64_t j_lz = sched.submit_gemm(cvas, {3u, h_lz, nse::QoSTier::Batch, X.data(), K, 16u, "lz"});
    const uint64_t j_raw = sched.submit_gemm(cvas, {4u, h_raw, nse::QoSTier::Batch, X.data(), K, 16u, "raw"});
    sched.run_until_empty();

    NSE_CHECK(sched.job_result(j_bp4).Y == dense_gemm_oracle(p_bp4, rows, cols, X, K));
    NSE_CHECK(sched.job_result(j_lr).Y == dense_gemm_oracle(p_lr, rows, cols, X, K));
    NSE_CHECK(sched.job_result(j_lz).Y == dense_gemm_oracle(p_lz, rows, cols, X, K));
    NSE_CHECK(sched.job_result(j_raw).Y == dense_gemm_oracle(p_raw, rows, cols, X, K));

    const auto st = sched.stats();
    NSE_CHECK(st.writeback_bytes == 0u);
    NSE_CHECK(sched.job_result(j_bp4).fused_profile.smem_bank_conflicts == 0u);
    NSE_CHECK(sched.job_result(j_lz).fused_profile.smem_bank_conflicts == 0u);
    NSE_CHECK(st.max_smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
    NSE_CHECK(st.analytical_hbm_speedup > 1.0);
    std::cout << "[PASS] Test 1: Roofline dispatcher + Warp-32 Zero-Conflict CVAS integration (speedup="
              << st.analytical_hbm_speedup << "x, writeback=0 B, bp4_conflicts=0, lz_conflicts=0)\n";
}

// ============================================================================
// Test 2: Multi-tenant tile-boundary preemption stress test
// ============================================================================
void test_multitenant_preemption_stress() {
    nse::GnoCvasAdapter cvas(16ull << 20);
    const uint32_t cols = 256u, K = 8u;

    // Batch tenant: 256 rows = 16 tiles (16 rows/tile)
    const auto p_batch = make_fp32_bp4_tensor(256u, cols, 501u);
    // Interactive tenant: 64 rows = 4 tiles
    const auto p_inter = make_blocklz_tensor(64u, cols);
    // Realtime tenants: 32 rows = 2 tiles each
    const auto p_rt1 = make_lowrank_tensor(32u, cols, 502u);
    const auto p_rt2 = make_fp32_bp4_tensor(32u, cols, 503u);

    const auto h_batch = admit_forced_codec(cvas, 1u, p_batch, 256u, cols, nse::kGnoCodecBytePlaneDirect4);
    const auto h_inter = admit_forced_codec(cvas, 2u, p_inter, 64u, cols, nse::kGnoCodecBlockLz);
    const auto h_rt1 = admit_forced_codec(cvas, 3u, p_rt1, 32u, cols, nse::kGnoCodecLowRankPage);
    const auto h_rt2 = admit_forced_codec(cvas, 4u, p_rt2, 32u, cols, nse::kGnoCodecBytePlaneDirect4);

    const auto X = make_input_x(cols, K, 505u);

    nse::GnoQoSScheduler sched({nse::SchedulingPolicy::PreemptiveQoS, 16u, true});
    const uint64_t j_batch =
        sched.submit_gemm(cvas, {1u, h_batch, nse::QoSTier::Batch, X.data(), K, 16u, "batch_256"});

    // Advance Batch by 2 tiles (rows 0..32)
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(!sched.is_job_completed(j_batch));

    // Preemption #1: Realtime job #1 arrives mid-flight while Batch is at row 32
    const uint64_t j_rt1 =
        sched.submit_gemm(cvas, {3u, h_rt1, nse::QoSTier::Realtime, X.data(), K, 16u, "rt_1"});
    // Execute 2 tiles -> Realtime #1 must complete immediately
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.is_job_completed(j_rt1));
    NSE_CHECK(sched.job_result(j_rt1).wait_tiles == 0u);

    // Resume Batch for 2 more tiles (rows 32..64)
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(!sched.is_job_completed(j_batch));

    // Preemption #2: Interactive arrives mid-flight while Batch is at row 64
    const uint64_t j_inter =
        sched.submit_gemm(cvas, {2u, h_inter, nse::QoSTier::Interactive, X.data(), K, 16u, "inter_1"});
    // Advance Interactive by 1 tile
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(!sched.is_job_completed(j_inter));

    // Preemption #3: Realtime job #2 arrives while Interactive is mid-flight!
    const uint64_t j_rt2 =
        sched.submit_gemm(cvas, {4u, h_rt2, nse::QoSTier::Realtime, X.data(), K, 16u, "rt_2"});
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.step_tile());
    NSE_CHECK(sched.is_job_completed(j_rt2));
    NSE_CHECK(sched.job_result(j_rt2).wait_tiles == 0u);

    // Finish remaining Interactive + Batch tiles
    sched.run_until_empty();

    NSE_CHECK(sched.is_job_completed(j_batch));
    NSE_CHECK(sched.is_job_completed(j_inter));

    // Verify 100% bit-exact int64_t parity on ALL preempted and preempting jobs
    NSE_CHECK(sched.job_result(j_batch).Y == dense_gemm_oracle(p_batch, 256u, cols, X, K));
    NSE_CHECK(sched.job_result(j_inter).Y == dense_gemm_oracle(p_inter, 64u, cols, X, K));
    NSE_CHECK(sched.job_result(j_rt1).Y == dense_gemm_oracle(p_rt1, 32u, cols, X, K));
    NSE_CHECK(sched.job_result(j_rt2).Y == dense_gemm_oracle(p_rt2, 32u, cols, X, K));

    const auto st = sched.stats();
    NSE_CHECK(st.max_realtime_wait_tiles <= 1u);
    NSE_CHECK(st.preemptions_count >= 3u);
    NSE_CHECK(sched.job_result(j_batch).times_preempted == 2u);
    NSE_CHECK(sched.job_result(j_inter).times_preempted == 1u);
    NSE_CHECK(st.writeback_bytes == 0u);
    std::cout << "[PASS] Test 2: Preemption stress (preemptions=" << st.preemptions_count
              << ", max_rt_wait_tiles=" << st.max_realtime_wait_tiles
              << ", writeback=0 B, 100% bit-exact)\n";
}

// ============================================================================
// Test 3: Non-Preemptive FIFO vs Preemptive QoS head-of-line elimination
// ============================================================================
void test_fifo_vs_preemptive_qos() {
    nse::GnoCvasAdapter cvas(16ull << 20);
    const uint32_t cols = 256u, K = 8u;
    const auto p_batch = make_fp32_bp4_tensor(256u, cols, 601u); // 16 tiles
    const auto p_rt = make_lowrank_tensor(32u, cols, 602u);      // 2 tiles
    const auto p_inter = make_blocklz_tensor(48u, cols);         // 3 tiles

    const auto h_batch = admit_forced_codec(cvas, 1u, p_batch, 256u, cols, nse::kGnoCodecBytePlaneDirect4);
    const auto h_rt = admit_forced_codec(cvas, 2u, p_rt, 32u, cols, nse::kGnoCodecLowRankPage);
    const auto h_inter = admit_forced_codec(cvas, 3u, p_inter, 48u, cols, nse::kGnoCodecBlockLz);
    const auto X = make_input_x(cols, K, 603u);

    auto run_schedule = [&](nse::SchedulingPolicy policy,
                            std::vector<int64_t>& y_batch,
                            std::vector<int64_t>& y_rt,
                            std::vector<int64_t>& y_inter) -> nse::QoSSchedulerStats {
        nse::GnoQoSScheduler sched({policy, 16u, true});
        const uint64_t jb = sched.submit_gemm(cvas, {1u, h_batch, nse::QoSTier::Batch, X.data(), K, 16u, "batch"});
        // Run 2 tiles of Batch
        sched.step_tile();
        sched.step_tile();
        // Realtime arrives at tile 2
        const uint64_t jr = sched.submit_gemm(cvas, {2u, h_rt, nse::QoSTier::Realtime, X.data(), K, 16u, "rt"});
        // Advance 3 tiles (Realtime finishes its 2 tiles, Batch resumes for 1 tile)
        sched.step_tile();
        sched.step_tile();
        sched.step_tile();
        // Interactive arrives at tile 5 while Batch is active
        const uint64_t ji = sched.submit_gemm(cvas, {3u, h_inter, nse::QoSTier::Interactive, X.data(), K, 16u, "inter"});
        sched.run_until_empty();

        y_batch = sched.job_result(jb).Y;
        y_rt = sched.job_result(jr).Y;
        y_inter = sched.job_result(ji).Y;
        return sched.stats();
    };

    std::vector<int64_t> fb, fr, fi, pb, pr, pi;
    const auto st_fifo = run_schedule(nse::SchedulingPolicy::NonPreemptiveFifo, fb, fr, fi);
    const auto st_qos = run_schedule(nse::SchedulingPolicy::PreemptiveQoS, pb, pr, pi);

    // Exact output parity between FIFO, Preemptive QoS, and dense oracle
    NSE_CHECK(fb == pb && fb == dense_gemm_oracle(p_batch, 256u, cols, X, K));
    NSE_CHECK(fr == pr && fr == dense_gemm_oracle(p_rt, 32u, cols, X, K));
    NSE_CHECK(fi == pi && fi == dense_gemm_oracle(p_inter, 48u, cols, X, K));

    // Deterministic head-of-line blocking proof:
    // FIFO forces Realtime to wait for all 14 remaining tiles of Batch!
    NSE_CHECK(st_fifo.preemptions_count == 0u);
    NSE_CHECK(st_fifo.max_realtime_wait_tiles == 14u);
    // Preemptive QoS drops Realtime wait from 14 tiles -> 0 tiles (<= 1 tile bound)!
    NSE_CHECK(st_qos.preemptions_count >= 2u);
    NSE_CHECK(st_qos.max_realtime_wait_tiles <= 1u);
    NSE_CHECK(st_qos.max_interactive_wait_tiles < st_fifo.max_interactive_wait_tiles);
    NSE_CHECK(st_qos.writeback_bytes == 0u);

    std::cout << "[PASS] Test 3: FIFO vs Preemptive QoS (RT wait: "
              << st_fifo.max_realtime_wait_tiles << " -> " << st_qos.max_realtime_wait_tiles
              << " tiles, Inter wait: " << st_fifo.max_interactive_wait_tiles << " -> "
              << st_qos.max_interactive_wait_tiles << " tiles)\n";
}

// ============================================================================
// Test 4: UnifiedStorageEnvelope commit, simulated crash, recovery & QoS rerun
// ============================================================================
void test_envelope_crash_recovery_continuity() {
    TempDirGuard guard("nse_grand_unified_qos_crash");

    const uint32_t cols = 256u, K = 8u;
    const auto p_bp4 = make_fp32_bp4_tensor(128u, cols, 701u); // 8 tiles
    const auto p_lr = make_lowrank_tensor(64u, cols, 702u);    // 4 tiles
    const auto p_lz = make_blocklz_tensor(64u, cols);          // 4 tiles
    const auto X = make_input_x(cols, K, 703u);

    std::vector<int64_t> expected_bp4, expected_lr, expected_lz;

    nse::StorageOptions svc_opts{};
    svc_opts.arena_bytes = 2ull << 20;
    svc_opts.max_objects = 32u;
    svc_opts.max_grants = 64u;
    svc_opts.max_prepared_cache_bytes = 2ull << 20;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);

        nse::GnoCvasAdapter cvas(16ull << 20);
        cvas.set_enable_page_dedup(true);
        nse::StorageService svc(svc_opts);
        svc.attach_journal(env.service_journal_path());

        const auto h_bp4 = admit_forced_codec(cvas, 1u, p_bp4, 128u, cols, nse::kGnoCodecBytePlaneDirect4);
        const auto h_lr = admit_forced_codec(cvas, 2u, p_lr, 64u, cols, nse::kGnoCodecLowRankPage);
        const auto h_lz = admit_forced_codec(cvas, 3u, p_lz, 64u, cols, nse::kGnoCodecBlockLz);

        // Log checkpoints for all 3 tenants in CVAS journal
        env.append_cvas_checkpoint(cvas, h_bp4, 1u, 1001u);
        env.append_cvas_checkpoint(cvas, h_lr, 2u, 1002u);
        env.append_cvas_checkpoint(cvas, h_lz, 3u, 1003u);

        // Also store a companion object in StorageService so both stores commit in lockstep
        nse::PackedMatrix pm{};
        pm.logical_bytes = p_bp4.size();
        for (uint64_t off = 0; off < p_bp4.size(); off += nse::kGnoPageSize) {
            const uint32_t len = uint32_t(std::min<uint64_t>(nse::kGnoPageSize, p_bp4.size() - off));
            pm.pages.push_back({pm.payload.size(), len, 0u, nse::crc32(p_bp4.data() + off, len), 0u});
            pm.payload.insert(pm.payload.end(), p_bp4.data() + off, p_bp4.data() + off + len);
        }
        (void)svc.create(pm, 128u, cols, 1u);

        // Run pre-crash QoS schedule
        nse::GnoQoSScheduler sched({nse::SchedulingPolicy::PreemptiveQoS, 16u, true});
        const uint64_t jb = sched.submit_gemm(cvas, {1u, h_bp4, nse::QoSTier::Batch, X.data(), K, 16u, "bp4"});
        sched.step_tile();
        const uint64_t jr = sched.submit_gemm(cvas, {2u, h_lr, nse::QoSTier::Realtime, X.data(), K, 16u, "lr"});
        sched.step_tile();
        const uint64_t ji = sched.submit_gemm(cvas, {3u, h_lz, nse::QoSTier::Interactive, X.data(), K, 16u, "lz"});
        sched.run_until_empty();

        expected_bp4 = sched.job_result(jb).Y;
        expected_lr = sched.job_result(jr).Y;
        expected_lz = sched.job_result(ji).Y;

        const auto commit = sched.checkpoint_envelope(env, cvas, svc);
        NSE_CHECK(commit.epoch == 1u);

        // Simulate crash: append uncommitted garbage tail to cvas.gnoj + orphan manifest.tmp
        {
            std::ofstream ofs(env.cvas_journal_path(), std::ios::binary | std::ios::app);
            const char junk[37] = "UNCOMMITTED_POST_MANIFEST_CRASH_TAIL";
            ofs.write(junk, sizeof(junk));
        }
        {
            std::ofstream ofs(env.manifest_tmp_path(), std::ios::binary | std::ios::trunc);
            const char tmpjunk[16] = "ORPHAN_TMP_FILE";
            ofs.write(tmpjunk, sizeof(tmpjunk));
        }
    }

    // Warm crash-safe recovery into fresh CVAS + StorageService + QoS Scheduler
    nse::UnifiedStorageEnvelope env2;
    env2.open_or_create(guard.dir);
    nse::GnoCvasAdapter cvas2(16ull << 20);
    cvas2.set_enable_page_dedup(true);
    nse::StorageService svc2(svc_opts);
    nse::GnoQoSScheduler sched2({nse::SchedulingPolicy::PreemptiveQoS, 16u, true});

    const auto rec = sched2.recover_envelope(env2, cvas2, svc2);
    NSE_CHECK(rec.recovered_epoch == 1u);
    NSE_CHECK(rec.cvas_truncated_uncommitted_tail);
    NSE_CHECK(rec.cvas_discarded_tail_bytes == 37u);
    NSE_CHECK(rec.cvas_stats.restored_handles.size() == 3u);

    const auto h_bp4_r = rec.cvas_stats.restored_handles.at(1001u);
    const auto h_lr_r = rec.cvas_stats.restored_handles.at(1002u);
    const auto h_lz_r = rec.cvas_stats.restored_handles.at(1003u);

    // Re-run preemptive QoS scheduling with Warp-32 kernels on recovered handles
    const uint64_t jb2 = sched2.submit_gemm(cvas2, {1u, h_bp4_r, nse::QoSTier::Batch, X.data(), K, 16u, "bp4_rec"});
    sched2.step_tile();
    const uint64_t jr2 = sched2.submit_gemm(cvas2, {2u, h_lr_r, nse::QoSTier::Realtime, X.data(), K, 16u, "lr_rec"});
    sched2.step_tile();
    const uint64_t ji2 = sched2.submit_gemm(cvas2, {3u, h_lz_r, nse::QoSTier::Interactive, X.data(), K, 16u, "lz_rec"});
    sched2.run_until_empty();

    NSE_CHECK(sched2.job_result(jb2).Y == expected_bp4);
    NSE_CHECK(sched2.job_result(jr2).Y == expected_lr);
    NSE_CHECK(sched2.job_result(ji2).Y == expected_lz);

    const auto st2 = sched2.stats();
    NSE_CHECK(st2.max_realtime_wait_tiles <= 1u);
    NSE_CHECK(st2.preemptions_count >= 1u);
    NSE_CHECK(st2.writeback_bytes == 0u);
    std::cout << "[PASS] Test 4: Crash-recovery continuity (epoch=" << rec.recovered_epoch
              << ", truncated=" << rec.cvas_discarded_tail_bytes
              << " B, 100% bit-exact post-recovery QoS + Warp-32)\n";
}

} // namespace

int main() {
    try {
        test_roofline_and_warp32_cvas_integration();
        test_multitenant_preemption_stress();
        test_fifo_vs_preemptive_qos();
        test_envelope_crash_recovery_continuity();
        std::cout << "ALL GRAND UNIFIED QOS + CUDA WARP-32 TESTS PASSED (4/4)\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "TEST FAILED: " << ex.what() << "\n";
        return 1;
    }
}
