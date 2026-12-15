#include "nse/gno_qos_scheduler.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {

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

std::vector<uint8_t> make_fp32_bp4(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<uint8_t> make_lowrank(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<uint8_t> make_blocklz(uint32_t rows, uint32_t cols) {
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

std::vector<uint8_t> make_input_x(uint32_t cols, uint32_t K, uint32_t seed) {
    std::vector<uint8_t> x(size_t(cols) * K, 0u);
    std::mt19937 rng(seed);
    for (auto& v : x) v = uint8_t(rng() & 0xFFu);
    return x;
}

nse::GnoHandle admit_codec(nse::GnoCvasAdapter& cvas, uint32_t asid,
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
        if (!basis.valid) throw std::runtime_error("lowrank fit failed");
        snap.lowrank_basis = basis;
    }

    const uint32_t num_pages =
        uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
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
        } else {
            ok = nse::gno_hybrid::encode_block_lz(plain.data() + off, len, ep.payload);
            ep.desc.codec_mode = nse::kGnoCodecBlockLz;
        }
        if (!ok || ep.payload.empty()) throw std::runtime_error("codec encode failed");
        ep.desc.compressed_bytes = uint32_t(ep.payload.size());
        snap.pages.push_back(std::move(ep));
    }
    return cvas.admit_exported_snapshot(snap);
}

struct ScheduledArrival {
    uint64_t arrival_tile;
    nse::QoSJobSpec spec;
    const std::vector<int64_t>* oracle;
};

struct PolicyRunSummary {
    nse::QoSSchedulerStats stats{};
    std::vector<nse::QoSJobResult> jobs;
    bool all_bit_exact = true;
};

PolicyRunSummary run_mixed_workload(const nse::GnoCvasAdapter& cvas,
                                    nse::SchedulingPolicy policy,
                                    const std::vector<ScheduledArrival>& arrivals) {
    nse::GnoQoSScheduler sched({policy, 16u, true});
    std::vector<std::pair<uint64_t, const std::vector<int64_t>*>> submitted;
    size_t next_idx = 0u;

    auto enqueue_due = [&]() {
        while (next_idx < arrivals.size() && arrivals[next_idx].arrival_tile <= sched.tile_clock()) {
            const uint64_t jid = sched.submit_gemm(cvas, arrivals[next_idx].spec);
            submitted.push_back({jid, arrivals[next_idx].oracle});
            ++next_idx;
        }
    };

    enqueue_due();
    while (sched.has_pending_jobs() || next_idx < arrivals.size()) {
        if (!sched.step_tile()) {
            enqueue_due();
            if (!sched.has_pending_jobs()) break;
        } else {
            enqueue_due();
        }
    }

    PolicyRunSummary out{};
    out.stats = sched.stats();
    for (const auto& pair : submitted) {
        const auto& r = sched.job_result(pair.first);
        if (!r.completed || r.Y != *pair.second) {
            out.all_bit_exact = false;
        }
        out.jobs.push_back(r);
    }
    return out;
}

void write_policy_json(std::ostream& os, const PolicyRunSummary& run, const std::string& indent) {
    const auto& s = run.stats;
    os << "{\n";
    os << indent << "  \"policy\": \"" << nse::scheduling_policy_name(s.policy) << "\",\n";
    os << indent << "  \"all_bit_exact\": " << (run.all_bit_exact ? "true" : "false") << ",\n";
    os << indent << "  \"total_jobs\": " << s.total_jobs_completed << ",\n";
    os << indent << "  \"total_tiles_executed\": " << s.total_tiles_executed << ",\n";
    os << indent << "  \"preemptions_count\": " << s.preemptions_count << ",\n";
    os << indent << "  \"max_realtime_wait_tiles\": " << s.max_realtime_wait_tiles << ",\n";
    os << indent << "  \"max_interactive_wait_tiles\": " << s.max_interactive_wait_tiles << ",\n";
    os << indent << "  \"max_batch_wait_tiles\": " << s.max_batch_wait_tiles << ",\n";
    os << indent << "  \"hbm_bytes_fused\": " << s.hbm_bytes_fused << ",\n";
    os << indent << "  \"hbm_bytes_baseline\": " << s.hbm_bytes_baseline << ",\n";
    os << indent << "  \"writeback_bytes\": " << s.writeback_bytes << ",\n";
    os << indent << "  \"analytical_hbm_speedup\": " << std::fixed << std::setprecision(4)
       << s.analytical_hbm_speedup << ",\n";
    os << indent << "  \"max_smem_footprint_bytes\": " << s.max_smem_footprint_bytes << ",\n";
    os << indent << "  \"smem_bank_conflicts\": " << s.smem_bank_conflicts << ",\n";
    os << indent << "  \"indicative_host_cpu_p50_job_us\": " << std::fixed << std::setprecision(2)
       << s.host_p50_job_us << ",\n";
    os << indent << "  \"indicative_host_cpu_p99_job_us\": " << std::fixed << std::setprecision(2)
       << s.host_p99_job_us << ",\n";
    os << indent << "  \"tiers\": {\n";
    for (size_t ti = 0u; ti < 3u; ++ti) {
        const auto& tm = s.tier_metrics[ti];
        os << indent << "    \"" << nse::qos_tier_name(static_cast<nse::QoSTier>(ti)) << "\": {\n";
        os << indent << "      \"jobs_completed\": " << tm.jobs_completed << ",\n";
        os << indent << "      \"tiles_executed\": " << tm.tiles_executed << ",\n";
        os << indent << "      \"max_wait_tiles\": " << tm.max_wait_tiles << ",\n";
        os << indent << "      \"max_turnaround_tiles\": " << tm.max_turnaround_tiles << ",\n";
        os << indent << "      \"preemptions_suffered\": " << tm.preemptions_suffered << ",\n";
        os << indent << "      \"indicative_host_p50_us\": " << std::fixed << std::setprecision(2)
           << tm.p50_host_latency_us << ",\n";
        os << indent << "      \"indicative_host_p99_us\": " << std::fixed << std::setprecision(2)
           << tm.p99_host_latency_us << "\n";
        os << indent << "    }" << (ti + 1u < 3u ? "," : "") << "\n";
    }
    os << indent << "  }\n";
    os << indent << "}";
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out_path = "docs/grand-unified-qos-eval.json";
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            json_out_path = argv[++i];
        } else if (arg == "--smoke") {
            smoke = true;
            json_out_path.clear();
        }
    }

    try {
        nse::GnoCvasAdapter cvas(32ull << 20);
        cvas.set_enable_page_dedup(true);

        const uint32_t cols = 256u;
        const uint32_t K = 8u;
        const auto X = make_input_x(cols, K, 2026u);

        // 4-tenant mixed codec datasets
        const auto p_t1_batch_bp4 = make_fp32_bp4(256u, cols, 11u);  // 16 tiles
        const auto p_t2_batch_lz = make_blocklz(192u, cols);         // 12 tiles
        const auto p_t3_inter_lr = make_lowrank(64u, cols, 33u);     // 4 tiles
        const auto p_t3_inter_lz = make_blocklz(64u, cols);          // 4 tiles
        const auto p_t4_rt_lr = make_lowrank(32u, cols, 44u);        // 2 tiles
        const auto p_t4_rt_bp4 = make_fp32_bp4(32u, cols, 55u);      // 2 tiles

        const auto h_t1_bp4 = admit_codec(cvas, 1u, p_t1_batch_bp4, 256u, cols, nse::kGnoCodecBytePlaneDirect4);
        const auto h_t2_lz = admit_codec(cvas, 2u, p_t2_batch_lz, 192u, cols, nse::kGnoCodecBlockLz);
        const auto h_t3_lr = admit_codec(cvas, 3u, p_t3_inter_lr, 64u, cols, nse::kGnoCodecLowRankPage);
        const auto h_t3_lz = admit_codec(cvas, 3u, p_t3_inter_lz, 64u, cols, nse::kGnoCodecBlockLz);
        const auto h_t4_lr = admit_codec(cvas, 4u, p_t4_rt_lr, 32u, cols, nse::kGnoCodecLowRankPage);
        const auto h_t4_bp4 = admit_codec(cvas, 4u, p_t4_rt_bp4, 32u, cols, nse::kGnoCodecBytePlaneDirect4);

        const auto o_t1_bp4 = dense_gemm_oracle(p_t1_batch_bp4, 256u, cols, X, K);
        const auto o_t2_lz = dense_gemm_oracle(p_t2_batch_lz, 192u, cols, X, K);
        const auto o_t3_lr = dense_gemm_oracle(p_t3_inter_lr, 64u, cols, X, K);
        const auto o_t3_lz = dense_gemm_oracle(p_t3_inter_lz, 64u, cols, X, K);
        const auto o_t4_lr = dense_gemm_oracle(p_t4_rt_lr, 32u, cols, X, K);
        const auto o_t4_bp4 = dense_gemm_oracle(p_t4_rt_bp4, 32u, cols, X, K);

        std::vector<ScheduledArrival> arrivals = {
            {0u,  {1u, h_t1_bp4, nse::QoSTier::Batch,       X.data(), K, 16u, "T1_Batch_BP4_256x256"},    &o_t1_bp4},
            {0u,  {2u, h_t2_lz,  nse::QoSTier::Batch,       X.data(), K, 16u, "T2_Batch_BlockLZ_192x256"}, &o_t2_lz},
            {2u,  {4u, h_t4_lr,  nse::QoSTier::Realtime,    X.data(), K, 16u, "T4_RT1_LowRank_32x256"},    &o_t4_lr},
            {4u,  {3u, h_t3_lr,  nse::QoSTier::Interactive, X.data(), K, 16u, "T3_Inter1_LowRank_64x256"}, &o_t3_lr},
            {7u,  {4u, h_t4_bp4, nse::QoSTier::Realtime,    X.data(), K, 16u, "T4_RT2_BP4_32x256"},        &o_t4_bp4},
            {12u, {3u, h_t3_lz,  nse::QoSTier::Interactive, X.data(), K, 16u, "T3_Inter2_BlockLZ_64x256"}, &o_t3_lz},
            {15u, {4u, h_t4_bp4, nse::QoSTier::Realtime,    X.data(), K, 16u, "T4_RT3_BP4_32x256"},        &o_t4_bp4},
            {22u, {4u, h_t4_lr,  nse::QoSTier::Realtime,    X.data(), K, 16u, "T4_RT4_LowRank_32x256"},    &o_t4_lr},
        };

        const auto fifo_run = run_mixed_workload(cvas, nse::SchedulingPolicy::NonPreemptiveFifo, arrivals);
        const auto qos_run = run_mixed_workload(cvas, nse::SchedulingPolicy::PreemptiveQoS, arrivals);

        if (!fifo_run.all_bit_exact || !qos_run.all_bit_exact) {
            throw std::runtime_error("Bit-exact parity mismatch detected in benchmark!");
        }

        // Per-codec Warp-32 breakdown from PreemptiveQoS run
        struct CodecAgg {
            uint64_t jobs = 0u;
            uint64_t hbm_fused = 0u;
            uint64_t hbm_base = 0u;
            uint64_t writeback = 0u;
            uint32_t max_smem = 0u;
            uint64_t bank_conflicts = 0u;
        };
        std::array<CodecAgg, 4> codec_agg{};
        for (const auto& j : qos_run.jobs) {
            auto& ca = codec_agg[size_t(j.route)];
            ++ca.jobs;
            ca.hbm_fused += j.hbm_bytes_fused;
            ca.hbm_base += j.hbm_bytes_baseline;
            ca.writeback += j.writeback_bytes;
            if (j.fused_profile.smem_footprint_bytes > ca.max_smem) {
                ca.max_smem = j.fused_profile.smem_footprint_bytes;
            }
            ca.bank_conflicts += j.fused_profile.smem_bank_conflicts;
        }

        // Verify UnifiedStorageEnvelope commit + warm recovery continuity
        uint64_t env_commit_bytes = 0u;
        double env_recover_ms = 0.0;
        bool env_post_recovery_exact = true;
#if defined(__unix__) || defined(__APPLE__)
        {
            const auto tmp_dir = std::filesystem::temp_directory_path() /
                                 ("nse_qos_bench_env_" + std::to_string(uint64_t(::getpid())));
            std::error_code ec;
            std::filesystem::remove_all(tmp_dir, ec);

            nse::StorageOptions svc_opts{};
            svc_opts.arena_bytes = 2ull << 20;
            svc_opts.max_objects = 32u;
            svc_opts.max_grants = 64u;
            svc_opts.max_prepared_cache_bytes = 2ull << 20;

            {
                nse::UnifiedStorageEnvelope env;
                env.open_or_create(tmp_dir);
                nse::StorageService svc(svc_opts);
                svc.attach_journal(env.service_journal_path());
                env.append_cvas_checkpoint(cvas, h_t1_bp4, 1u, 101u);
                env.append_cvas_checkpoint(cvas, h_t2_lz, 2u, 102u);
                env.append_cvas_checkpoint(cvas, h_t3_lr, 3u, 103u);
                env.append_cvas_checkpoint(cvas, h_t4_lr, 4u, 104u);
                const auto cst = env.commit_epoch(cvas, svc);
                env_commit_bytes = cst.total_envelope_bytes;
            }
            {
                nse::UnifiedStorageEnvelope env2;
                env2.open_or_create(tmp_dir);
                nse::GnoCvasAdapter cvas2(32ull << 20);
                cvas2.set_enable_page_dedup(true);
                nse::StorageService svc2(svc_opts);
                nse::GnoQoSScheduler sched2({nse::SchedulingPolicy::PreemptiveQoS, 16u, true});
                const auto t0 = std::chrono::steady_clock::now();
                const auto rec = sched2.recover_envelope(env2, cvas2, svc2);
                env_recover_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                const uint64_t j1 = sched2.submit_gemm(
                    cvas2, {1u, rec.cvas_stats.restored_handles.at(101u), nse::QoSTier::Batch, X.data(), K, 16u, "rec_bp4"});
                const uint64_t j4 = sched2.submit_gemm(
                    cvas2, {4u, rec.cvas_stats.restored_handles.at(104u), nse::QoSTier::Realtime, X.data(), K, 16u, "rec_lr"});
                sched2.run_until_empty();
                env_post_recovery_exact =
                    (sched2.job_result(j1).Y == o_t1_bp4) && (sched2.job_result(j4).Y == o_t4_lr);
            }
            std::filesystem::remove_all(tmp_dir, ec);
        }
#endif

        if (!env_post_recovery_exact) {
            throw std::runtime_error("Envelope post-recovery parity check failed!");
        }

        std::ostringstream js;
        js << "{\n";
        js << "  \"benchmark\": \"grand_unified_qos_cuda_v2\",\n";
        js << "  \"methodology_note\": \"Tile wait bounds, preemption counts, writeback bytes (0 B), and 128B-coalesced Warp-32 HBM traffic ratios are deterministic analytical/simulator metrics. Host latency percentiles are indicative x86_64 CPU timings. Physical GPU wall-clock validation is tracked in Issue #1.\",\n";
        js << "  \"workload\": {\n";
        js << "    \"tenants\": 4,\n";
        js << "    \"jobs\": " << arrivals.size() << ",\n";
        js << "    \"cols\": " << cols << ",\n";
        js << "    \"K\": " << K << ",\n";
        js << "    \"tile_rows\": 16\n";
        js << "  },\n";
        js << "  \"non_preemptive_fifo\": ";
        write_policy_json(js, fifo_run, "  ");
        js << ",\n";
        js << "  \"preemptive_qos\": ";
        write_policy_json(js, qos_run, "  ");
        js << ",\n";
        js << "  \"per_codec_warp32\": {\n";
        bool first_c = true;
        for (size_t ci = 0u; ci < 3u; ++ci) {
            const auto& ca = codec_agg[ci];
            if (ca.jobs == 0u) continue;
            if (!first_c) js << ",\n";
            first_c = false;
            const double sp = (ca.hbm_fused > 0u) ? (double(ca.hbm_base) / double(ca.hbm_fused)) : 1.0;
            js << "    \"" << nse::direct_kernel_route_name(static_cast<nse::DirectKernelRoute>(ci)) << "\": {\n";
            js << "      \"jobs\": " << ca.jobs << ",\n";
            js << "      \"hbm_bytes_fused\": " << ca.hbm_fused << ",\n";
            js << "      \"hbm_bytes_baseline\": " << ca.hbm_base << ",\n";
            js << "      \"analytical_hbm_speedup\": " << std::fixed << std::setprecision(4) << sp << ",\n";
            js << "      \"writeback_bytes\": " << ca.writeback << ",\n";
            js << "      \"max_smem_footprint_bytes\": " << ca.max_smem << ",\n";
            js << "      \"smem_bank_conflicts\": " << ca.bank_conflicts << "\n";
            js << "    }";
        }
        js << "\n  },\n";
        js << "  \"envelope_recovery\": {\n";
        js << "    \"committed_envelope_bytes\": " << env_commit_bytes << ",\n";
        js << "    \"indicative_warm_recovery_ms\": " << std::fixed << std::setprecision(3) << env_recover_ms << ",\n";
        js << "    \"post_recovery_bit_exact\": " << (env_post_recovery_exact ? "true" : "false") << "\n";
        js << "  }\n";
        js << "}\n";

        if (!json_out_path.empty()) {
            const auto p = std::filesystem::path(json_out_path);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            std::ofstream ofs(json_out_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open JSON output: " + json_out_path);
            ofs << js.str();
            std::cout << "Wrote benchmark evaluation to " << json_out_path << "\n";
        }

        std::cout << "FIFO: max_rt_wait_tiles=" << fifo_run.stats.max_realtime_wait_tiles
                  << " max_inter_wait_tiles=" << fifo_run.stats.max_interactive_wait_tiles
                  << " preemptions=" << fifo_run.stats.preemptions_count << "\n";
        std::cout << "QoS:  max_rt_wait_tiles=" << qos_run.stats.max_realtime_wait_tiles
                  << " max_inter_wait_tiles=" << qos_run.stats.max_interactive_wait_tiles
                  << " preemptions=" << qos_run.stats.preemptions_count
                  << " analytical_hbm_speedup=" << std::fixed << std::setprecision(4)
                  << qos_run.stats.analytical_hbm_speedup << "x"
                  << " writeback_bytes=" << qos_run.stats.writeback_bytes << "\n";
        if (smoke) std::cout << "[SMOKE PASS]\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "BENCHMARK FAILED: " << ex.what() << "\n";
        return 1;
    }
}
