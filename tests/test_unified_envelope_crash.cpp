#include "nse/gno_cvas.h"
#include "nse/gno_delta_journal.h"
#include "nse/storage.h"
#include "nse/structured_compute.h"
#include "nse/unified_envelope.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#define NSE_CHECK(cond)                                                                      \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "NSE_CHECK FAILED: " << #cond << " at " << __FILE__ << ":"         \
                      << __LINE__ << "\n";                                                   \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() /
              ("nse_envelope_test_" + tag + "_" + std::to_string(long(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

std::vector<uint8_t> make_random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n);
    for (auto& b : out) b = uint8_t(rng() & 0xFFu);
    return out;
}

std::vector<uint8_t> make_fp32_weights(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        out[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        if (i + 1 < out.size()) out[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
        if (i + 2 < out.size()) out[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        if (i + 3 < out.size()) out[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;
    }
    return out;
}

std::vector<uint8_t> make_bf16_dense(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            d[size_t(r) * cols + 2 * e] = uint8_t(1 + (rng() % 250));
            d[size_t(r) * cols + 2 * e + 1] = 0x3Fu;
        }
    }
    return d;
}

std::vector<uint8_t> make_lora_r4(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint32_t rank = 4;
    std::vector<int8_t> u(size_t(rows) * rank), v(size_t(rank) * cols);
    for (auto& e : u) e = int8_t(int(rng() % 5) - 2);
    for (auto& e : v) e = int8_t(int(rng() % 5) - 2);
    std::vector<uint8_t> d(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            int acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += int(u[size_t(r) * rank + t]) * int(v[size_t(t) * cols + c]);
            }
            d[size_t(r) * cols + c] = uint8_t(int8_t(std::clamp(acc, -128, 127)));
        }
    }
    const uint32_t outliers = uint32_t(size_t(rows) * cols * 3 / 1000);
    for (uint32_t i = 0; i < outliers; ++i) {
        d[rng() % d.size()] ^= uint8_t(1 + (rng() % 90));
    }
    return d;
}

std::vector<uint8_t> make_pruned_98(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    const uint32_t nnz = uint32_t(size_t(rows) * cols * 2 / 100);
    for (uint32_t i = 0; i < nnz; ++i) {
        d[rng() % d.size()] = uint8_t(1 + (rng() % 120));
    }
    return d;
}

std::vector<uint8_t> make_bf16_structured(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            const bool nz = (rng() % 25) == 0;
            d[size_t(r) * cols + 2 * e] = nz ? uint8_t(1 + (rng() % 63)) : 0;
            d[size_t(r) * cols + 2 * e + 1] = (rng() % 50 == 0) ? 0x40u : 0x3Fu;
        }
    }
    return d;
}

nse::PackedMatrix pack_raw_only(const std::vector<uint8_t>& plain) {
    nse::PackedMatrix pm;
    pm.logical_bytes = plain.size();
    for (uint64_t off = 0; off < plain.size(); off += nse::kGnoPageSize) {
        const uint32_t len = uint32_t(std::min<uint64_t>(nse::kGnoPageSize, plain.size() - off));
        const uint32_t c = nse::crc32(plain.data() + off, len);
        pm.pages.push_back({pm.payload.size(), len, 0u, c, 0u});
        pm.payload.insert(pm.payload.end(), plain.data() + off, plain.data() + off + len);
    }
    return pm;
}


std::vector<int64_t> run_cvas_gemm(nse::GnoCvasAdapter& cvas, nse::GnoHandle h, uint32_t asid,
                                   const nse::PreparedGemmInput& prep) {
    std::vector<int64_t> y;
    cvas.submit_gemm_job_prepared(asid, h, prep, y);
    return y;
}

std::vector<int64_t> run_job(const std::shared_ptr<nse::ComputeJob>& job) {
    job->step();
    job->step();
    job->step();
    NSE_CHECK(job->status() == nse::JobStatus::Completed);
    return job->result();
}

nse::StorageOptions make_storage_opts() {
    nse::StorageOptions opts{};
    opts.arena_bytes = 32ull * 1024 * 1024;
    opts.max_logical_bytes = 16ull * 1024 * 1024;
    opts.max_objects = 128;
    opts.max_grants = 16;
    opts.max_prepared_cache_bytes = 16ull * 1024 * 1024;
    opts.selective_cache_invalidation = true;
    opts.incremental_plan_patching = true;
    opts.incremental_patch_max_fraction = 0.05;
    return opts;
}

void flip_byte_in_file(const std::filesystem::path& path, size_t offset) {
    std::fstream fs(path, std::ios::binary | std::ios::in | std::ios::out);
    NSE_CHECK(bool(fs));
    fs.seekg(std::streamoff(offset), std::ios::beg);
    char b = 0;
    fs.read(&b, 1);
    NSE_CHECK(bool(fs));
    b = char(uint8_t(b) ^ 0x5Au);
    fs.seekp(std::streamoff(offset), std::ios::beg);
    fs.write(&b, 1);
    fs.flush();
    NSE_CHECK(bool(fs));
}

// ============================================================================
// Scenario 1: Clean multi-epoch commit + fast warm recovery of BOTH CVAS
// (with cross-ASID dedup restored) AND StorageService (400/400 hot hits,
// 0 cold prepares, 100% bit-exact GEMM parity).
// ============================================================================
void test_scenario1_clean_multi_epoch_warm_recovery() {
    TempDirGuard guard("s1_warm");
    const uint32_t cvas_rows = 64, cvas_cols = 256; // 16 KiB = 4 pages
    const uint32_t svc_dim = 64, svc_k = 8;
    const auto fp32_base = make_fp32_weights(cvas_rows, cvas_cols, 1101);
    const std::array<std::vector<uint8_t>, 4> layers = {
        make_bf16_dense(svc_dim, svc_dim, 1201),
        make_lora_r4(svc_dim, svc_dim, 1202),
        make_pruned_98(svc_dim, svc_dim, 1203),
        make_bf16_structured(svc_dim, svc_dim, 1204)
    };
    const auto cvas_X = make_random_bytes(size_t(cvas_cols) * 4u, 1301);
    const auto svc_X = make_random_bytes(size_t(svc_dim) * svc_k, 1302);

    std::array<uint64_t, 4> svc_handles{};
    std::array<std::vector<int64_t>, 4> expected_cvas_y;
    std::array<std::vector<int64_t>, 4> expected_svc_y;
    uint64_t expected_dedup_hits = 0;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);

        nse::GnoCvasAdapter cvas(4ull << 20);
        cvas.set_enable_page_dedup(true);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        std::array<nse::GnoHandle, 4> cvas_h{};
        for (uint32_t t = 0; t < 4; ++t) {
            cvas_h[t] = cvas.admit_hybrid_object(t + 1u, fp32_base, cvas_rows, cvas_cols, nse::kGnoRightsAll);
            env.append_cvas_checkpoint(cvas, cvas_h[t], t + 1u, t + 100u);
        }
        std::array<nse::StorageCapability, 4> caps{};
        for (uint32_t i = 0; i < 4; ++i) {
            caps[i] = svc.create(pack_raw_only(layers[i]), svc_dim, svc_dim, 1u);
            svc_handles[i] = caps[i].handle;
            (void)run_job(svc.submit_gemm(caps[i], 1u, svc_X, svc_k));
        }

        // Epoch 1 commit
        const auto c1 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c1.epoch == 1u);
        NSE_CHECK(c1.cvas_valid_bytes > 0u);
        NSE_CHECK(c1.svc_valid_bytes > 0u);
        NSE_CHECK(c1.sidecar_bytes > 0u);

        // Mutate 1 CoW page on CVAS tenant 0 + 1 incremental patch on StorageService layer 1
        auto delta_page = make_fp32_weights(16, cvas_cols, 1401);
        cvas.update_page_cow(cvas_h[0], 1u, 0u, delta_page);
        env.append_cvas_cow_delta(cvas, cvas_h[0], 1u, 100u, 0u);

        std::array<uint8_t, 4> patch_bytes = {13, 27, 41, 55};
        caps[1] = svc.patch_region(caps[1], 1u, 0u, patch_bytes.data(), patch_bytes.size());

        // Compute expected epoch-2 GEMM outputs
        auto prep = cvas.prepare_gemm_input(cvas_X, cvas_cols, 4u);
        for (uint32_t t = 0; t < 4; ++t) {
            expected_cvas_y[t] = run_cvas_gemm(cvas, cvas_h[t], t + 1u, prep);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            expected_svc_y[i] = run_job(svc.submit_gemm(caps[i], 1u, svc_X, svc_k));
        }
        expected_dedup_hits = cvas.telemetry().dedup_hits;
        NSE_CHECK(expected_dedup_hits > 0u);

        // Epoch 2 commit
        const auto c2 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c2.epoch == 2u);
        NSE_CHECK(c2.cvas_valid_bytes > c1.cvas_valid_bytes);
        NSE_CHECK(c2.svc_valid_bytes > c1.svc_valid_bytes);
    }

    // Fresh warm recovery
    nse::UnifiedStorageEnvelope env2;
    env2.open_or_create(guard.dir);
    nse::GnoCvasAdapter cvas2(4ull << 20);
    cvas2.set_enable_page_dedup(true);
    nse::StorageService svc2(make_storage_opts());

    const auto t0 = Clock::now();
    const auto rec = env2.recover_all(cvas2, svc2);
    const double recover_ms = ms_since(t0);

    NSE_CHECK(rec.recovered_epoch == 2u);
    NSE_CHECK(!rec.sidecar_degraded);
    NSE_CHECK(!rec.cvas_truncated_uncommitted_tail);
    NSE_CHECK(!rec.svc_truncated_uncommitted_tail);
    NSE_CHECK(rec.cvas_stats.restored_handles.size() == 4u);
    NSE_CHECK(rec.sidecar_stats.header_valid);
    NSE_CHECK(rec.sidecar_stats.loaded == 4u);
    NSE_CHECK(cvas2.telemetry().dedup_hits > 0u);

    // Verify 100% bit-exact CVAS GEMM parity
    auto prep2 = cvas2.prepare_gemm_input(cvas_X, cvas_cols, 4u);
    for (uint32_t t = 0; t < 4; ++t) {
        const auto h = rec.cvas_stats.restored_handles.at(t + 100u);
        const auto y = run_cvas_gemm(cvas2, h, t + 1u, prep2);
        NSE_CHECK(y == expected_cvas_y[t]);
    }

    // Verify 400/400 hot hits (0 cold prepares) and 100% bit-exact StorageService GEMM parity
    uint32_t hot_hits = 0;
    uint32_t cold_prepares = 0;
    for (uint32_t step = 0; step < 100u; ++step) {
        for (uint32_t i = 0; i < 4u; ++i) {
            const auto cap = svc2.capability(svc_handles[i], 1u);
            auto job = svc2.submit_gemm(cap, 1u, svc_X, svc_k);
            const auto y = run_job(job);
            if (job->reused_preparation()) {
                ++hot_hits;
            } else {
                ++cold_prepares;
            }
            if (step == 0u) {
                NSE_CHECK(y == expected_svc_y[i]);
            }
        }
    }
    NSE_CHECK(hot_hits == 400u);
    NSE_CHECK(cold_prepares == 0u);

    std::cout << "[PASS] Scenario 1: Clean multi-epoch commit + warm recovery ("
              << std::fixed << std::setprecision(3) << recover_ms
              << " ms, dedup_hits=" << cvas2.telemetry().dedup_hits
              << ", warm_hits=" << hot_hits << "/400)\n";
}

// ============================================================================
// Scenario 2: Cross-store skew crash — uncommitted CoW delta in cvas.gnoj
// without manifest.nseenv commit must roll back to committed watermark so
// CVAS and StorageService remain in exact lockstep epoch parity.
// ============================================================================
void test_scenario2_cross_store_skew_crash() {
    TempDirGuard guard("s2_skew");
    const uint32_t rows = 64, cols = 256;
    const auto base = make_fp32_weights(rows, cols, 2101);
    const auto layer = make_pruned_98(64, 64, 2102);
    const auto X_cvas = make_random_bytes(size_t(cols) * 4u, 2103);

    std::vector<int64_t> epoch1_cvas_y;
    std::vector<int64_t> mutated_cvas_y;
    uint64_t svc_handle = 0;
    uint64_t epoch1_cvas_bytes = 0;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas(4ull << 20);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        const auto ch = cvas.admit_hybrid_object(1u, base, rows, cols, nse::kGnoRightsAll);
        env.append_cvas_checkpoint(cvas, ch, 1u, 10u);

        const auto scap = svc.create(pack_raw_only(layer), 64, 64, 1u);
        svc_handle = scap.handle;

        auto prep = cvas.prepare_gemm_input(X_cvas, cols, 4u);
        epoch1_cvas_y = run_cvas_gemm(cvas, ch, 1u, prep);

        // Commit epoch 1
        const auto c1 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c1.epoch == 1u);
        epoch1_cvas_bytes = c1.cvas_valid_bytes;

        // Now inject an UNCOMMITTED CoW delta into cvas.gnoj WITHOUT committing manifest.nseenv!
        auto bad_page = make_random_bytes(nse::kGnoPageSize, 2999);
        cvas.update_page_cow(ch, 1u, 0u, bad_page);
        const size_t delta_bytes = env.append_cvas_cow_delta(cvas, ch, 1u, 10u, 0u);
        NSE_CHECK(delta_bytes > 0u);
        mutated_cvas_y = run_cvas_gemm(cvas, ch, 1u, prep);
        NSE_CHECK(mutated_cvas_y != epoch1_cvas_y);
        // Crash here: env goes out of scope WITHOUT commit_epoch()!
    }

    // Recover fresh instances
    nse::UnifiedStorageEnvelope env2;
    env2.open_or_create(guard.dir);
    nse::GnoCvasAdapter cvas2(4ull << 20);
    nse::StorageService svc2(make_storage_opts());

    const auto rec = env2.recover_all(cvas2, svc2);
    NSE_CHECK(rec.recovered_epoch == 1u);
    NSE_CHECK(rec.cvas_truncated_uncommitted_tail);
    NSE_CHECK(rec.cvas_discarded_tail_bytes > 0u);
    NSE_CHECK(env2.cvas_journal().size_bytes() == epoch1_cvas_bytes);

    auto prep2 = cvas2.prepare_gemm_input(X_cvas, cols, 4u);
    const auto h2 = rec.cvas_stats.restored_handles.at(10u);
    const auto y2 = run_cvas_gemm(cvas2, h2, 1u, prep2);
    NSE_CHECK(y2 == epoch1_cvas_y);
    NSE_CHECK(y2 != mutated_cvas_y);
    NSE_CHECK(svc2.capability(svc_handle, 1u).handle == svc_handle);

    std::cout << "[PASS] Scenario 2: Cross-store skew crash rolled back "
              << rec.cvas_discarded_tail_bytes << " uncommitted CVAS bytes to epoch 1\n";
}

// ============================================================================
// Scenario 3: Torn manifest.nseenv.tmp left behind while manifest.nseenv is
// intact — recover_all() ignores orphan temp file and recovers cleanly.
// ============================================================================
void test_scenario3_torn_manifest_tmp() {
    TempDirGuard guard("s3_tmp");
    const uint32_t rows = 64, cols = 256;
    const auto base = make_fp32_weights(rows, cols, 3101);
    const auto layer = make_lora_r4(64, 64, 3102);
    const auto X_svc = make_random_bytes(64u * 8u, 3103);

    std::vector<int64_t> expected_y;
    uint64_t svc_handle = 0;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas(4ull << 20);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        const auto ch = cvas.admit_hybrid_object(1u, base, rows, cols, nse::kGnoRightsAll);
        env.append_cvas_checkpoint(cvas, ch, 1u, 20u);
        const auto scap = svc.create(pack_raw_only(layer), 64, 64, 1u);
        svc_handle = scap.handle;
        expected_y = run_job(svc.submit_gemm(scap, 1u, X_svc, 8u));

        const auto c1 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c1.epoch == 1u);

        // Leave a corrupted/truncated manifest.nseenv.tmp behind
        std::ofstream tmp(env.manifest_tmp_path(), std::ios::binary | std::ios::trunc);
        const char garbage[] = "NSEENV01_PARTIAL_CRASH_GARBAGE";
        tmp.write(garbage, sizeof(garbage));
        tmp.close();
    }

    nse::UnifiedStorageEnvelope env2;
    env2.open_or_create(guard.dir);
    nse::GnoCvasAdapter cvas2(4ull << 20);
    nse::StorageService svc2(make_storage_opts());

    const auto rec = env2.recover_all(cvas2, svc2);
    NSE_CHECK(rec.recovered_epoch == 1u);
    NSE_CHECK(!rec.sidecar_degraded);
    NSE_CHECK(rec.cvas_stats.restored_handles.count(20u) == 1u);
    const auto cap2 = svc2.capability(svc_handle, 1u);
    auto job2 = svc2.submit_gemm(cap2, 1u, X_svc, 8u);
    NSE_CHECK(run_job(job2) == expected_y);
    NSE_CHECK(job2->reused_preparation());

    std::cout << "[PASS] Scenario 3: Torn manifest.nseenv.tmp ignored; epoch 1 recovered intact\n";
}

// ============================================================================
// Scenario 4: Corrupted AND missing plans.sidecar graceful degradation —
// sets sidecar_degraded = true, skips bad sidecar, restores 100% bit-exact
// CVAS + StorageService GEMM via cold prepare.
// ============================================================================
void test_scenario4_corrupted_and_missing_sidecar() {
    TempDirGuard guard("s4_sidecar");
    const uint32_t rows = 64, cols = 256;
    const auto base = make_fp32_weights(rows, cols, 4101);
    const auto layer = make_bf16_structured(64, 64, 4102);
    const auto X_cvas = make_random_bytes(size_t(cols) * 4u, 4103);
    const auto X_svc = make_random_bytes(64u * 8u, 4104);

    std::vector<int64_t> expected_cvas_y;
    std::vector<int64_t> expected_svc_y;
    uint64_t svc_handle = 0;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas(4ull << 20);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        const auto ch = cvas.admit_hybrid_object(1u, base, rows, cols, nse::kGnoRightsAll);
        env.append_cvas_checkpoint(cvas, ch, 1u, 30u);
        auto prep = cvas.prepare_gemm_input(X_cvas, cols, 4u);
        expected_cvas_y = run_cvas_gemm(cvas, ch, 1u, prep);

        const auto scap = svc.create(pack_raw_only(layer), 64, 64, 1u);
        svc_handle = scap.handle;
        expected_svc_y = run_job(svc.submit_gemm(scap, 1u, X_svc, 8u));
        NSE_CHECK(svc.prepared_cache_entries() == 1u);

        const auto c1 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c1.epoch == 1u);
    }

    // Subcase 4a: Bit-flip inside plans.sidecar
    flip_byte_in_file(guard.dir / "plans.sidecar", 12u);
    {
        nse::UnifiedStorageEnvelope env2;
        env2.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas2(4ull << 20);
        nse::StorageService svc2(make_storage_opts());

        const auto rec = env2.recover_all(cvas2, svc2);
        NSE_CHECK(rec.recovered_epoch == 1u);
        NSE_CHECK(rec.sidecar_degraded);
        NSE_CHECK(svc2.prepared_cache_entries() == 0u);

        auto prep2 = cvas2.prepare_gemm_input(X_cvas, cols, 4u);
        NSE_CHECK(run_cvas_gemm(cvas2, rec.cvas_stats.restored_handles.at(30u), 1u, prep2) ==
                  expected_cvas_y);

        auto job2 = svc2.submit_gemm(svc2.capability(svc_handle, 1u), 1u, X_svc, 8u);
        NSE_CHECK(run_job(job2) == expected_svc_y);
        NSE_CHECK(!job2->reused_preparation()); // degraded cleanly to cold prepare
    }

    // Subcase 4b: Delete plans.sidecar completely
    std::filesystem::remove(guard.dir / "plans.sidecar");
    {
        nse::UnifiedStorageEnvelope env3;
        env3.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas3(4ull << 20);
        nse::StorageService svc3(make_storage_opts());

        const auto rec = env3.recover_all(cvas3, svc3);
        NSE_CHECK(rec.recovered_epoch == 1u);
        NSE_CHECK(rec.sidecar_degraded);
        NSE_CHECK(svc3.prepared_cache_entries() == 0u);

        auto prep3 = cvas3.prepare_gemm_input(X_cvas, cols, 4u);
        NSE_CHECK(run_cvas_gemm(cvas3, rec.cvas_stats.restored_handles.at(30u), 1u, prep3) ==
                  expected_cvas_y);

        auto job3 = svc3.submit_gemm(svc3.capability(svc_handle, 1u), 1u, X_svc, 8u);
        NSE_CHECK(run_job(job3) == expected_svc_y);
        NSE_CHECK(!job3->reused_preparation());
    }

    std::cout << "[PASS] Scenario 4: Corrupted & missing plans.sidecar degraded cleanly with bit-exact parity\n";
}

// ============================================================================
// Scenario 5: Corrupted committed manifest.nseenv fails closed and publishes
// 0 handles in both CVAS and StorageService.
// ============================================================================
void test_scenario5_corrupted_manifest_fail_closed() {
    TempDirGuard guard("s5_corrupt_manifest");
    const auto base = make_fp32_weights(64, 256, 5101);
    const auto layer = make_pruned_98(64, 64, 5102);

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas(4ull << 20);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        const auto ch = cvas.admit_hybrid_object(1u, base, 64, 256, nse::kGnoRightsAll);
        env.append_cvas_checkpoint(cvas, ch, 1u, 40u);
        (void)svc.create(pack_raw_only(layer), 64, 64, 1u);
        const auto c1 = env.commit_epoch(cvas, svc);
        NSE_CHECK(c1.epoch == 1u);
    }

    // Flip a bit inside manifest.nseenv
    flip_byte_in_file(guard.dir / "manifest.nseenv", 20u);

    nse::UnifiedStorageEnvelope env2;
    env2.open_or_create(guard.dir);
    nse::GnoCvasAdapter cvas2(4ull << 20);
    nse::StorageService svc2(make_storage_opts());

    bool threw = false;
    try {
        (void)env2.recover_all(cvas2, svc2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    NSE_CHECK(threw);
    NSE_CHECK(cvas2.arena_stats().used_bytes == 0u);
    NSE_CHECK(svc2.list(1u).empty());

    std::cout << "[PASS] Scenario 5: Corrupted manifest.nseenv failed closed with 0 published handles\n";
}

// ============================================================================
// Scenario 6: Atomic compact_all() after 16 CoW deltas + 4 service mutations,
// verifying byte shrinkage, bit-exact recovery, AND mid-compaction crash
// fallback via hardlink backup.
// ============================================================================
void test_scenario6_atomic_compact_all() {
    TempDirGuard guard("s6_compact");
    const uint32_t cvas_rows = 64, cvas_cols = 256;
    const uint32_t svc_dim = 64, svc_k = 8;
    const auto fp32_base = make_fp32_weights(cvas_rows, cvas_cols, 6101);
    const std::array<std::vector<uint8_t>, 4> layers = {
        make_bf16_dense(svc_dim, svc_dim, 6201),
        make_lora_r4(svc_dim, svc_dim, 6202),
        make_pruned_98(svc_dim, svc_dim, 6203),
        make_bf16_structured(svc_dim, svc_dim, 6204)
    };
    const auto cvas_X = make_random_bytes(size_t(cvas_cols) * 4u, 6301);
    const auto svc_X = make_random_bytes(size_t(svc_dim) * svc_k, 6302);

    std::array<uint64_t, 4> svc_handles{};
    std::array<std::vector<int64_t>, 4> expected_cvas_y;
    std::array<std::vector<int64_t>, 4> expected_svc_y;
    nse::EnvelopeCompactStats cstats{};

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas(8ull << 20);
        cvas.set_enable_page_dedup(true);
        nse::StorageService svc(make_storage_opts(), env.service_journal_path());

        std::array<nse::GnoHandle, 4> cvas_h{};
        for (uint32_t t = 0; t < 4; ++t) {
            cvas_h[t] = cvas.admit_hybrid_object(t + 1u, fp32_base, cvas_rows, cvas_cols, nse::kGnoRightsAll);
            env.append_cvas_checkpoint(cvas, cvas_h[t], t + 1u, t + 200u);
        }
        std::array<nse::StorageCapability, 4> caps{};
        for (uint32_t i = 0; i < 4; ++i) {
            caps[i] = svc.create(pack_raw_only(layers[i]), svc_dim, svc_dim, 1u);
            svc_handles[i] = caps[i].handle;
            (void)run_job(svc.submit_gemm(caps[i], 1u, svc_X, svc_k));
        }
        (void)env.commit_epoch(cvas, svc);

        // Apply 16 CoW deltas across 4 CVAS tenants (4 deltas per tenant)
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t page_idx = (t + d) % 4u;
                auto delta_pg = make_fp32_weights(16, cvas_cols, 6400u + d * 10u + t);
                cvas.update_page_cow(cvas_h[t], t + 1u, page_idx, delta_pg);
                env.append_cvas_cow_delta(cvas, cvas_h[t], t + 1u, t + 200u, page_idx);
            }
        }

        // Apply 4 StorageService mutations (1 per layer)
        for (uint32_t i = 0; i < 4; ++i) {
            std::array<uint8_t, 4> patch = {
                uint8_t(10 + i), uint8_t(20 + i), uint8_t(30 + i), uint8_t(40 + i)};
            caps[i] = svc.patch_region(caps[i], 1u, uint64_t(i) * 4u, patch.data(), patch.size());
        }

        (void)env.commit_epoch(cvas, svc);

        // Record expected outputs before compaction
        auto prep = cvas.prepare_gemm_input(cvas_X, cvas_cols, 4u);
        for (uint32_t t = 0; t < 4; ++t) {
            expected_cvas_y[t] = run_cvas_gemm(cvas, cvas_h[t], t + 1u, prep);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            expected_svc_y[i] = run_job(svc.submit_gemm(caps[i], 1u, svc_X, svc_k));
        }

        // Compact everything atomically
        cstats = env.compact_all(cvas, svc);
        NSE_CHECK(cstats.new_epoch == 3u);
        NSE_CHECK(cstats.cvas_bytes_after < cstats.cvas_bytes_before);
        NSE_CHECK(cstats.svc_bytes_after < cstats.svc_bytes_before);
        NSE_CHECK(cstats.total_bytes_after < cstats.total_bytes_before);
        NSE_CHECK(svc.journal_sequence() == 1u);

        // Verify existing capabilities remain valid in-place after compact_all()
        for (uint32_t i = 0; i < 4; ++i) {
            auto job = svc.submit_gemm(caps[i], 1u, svc_X, svc_k);
            NSE_CHECK(run_job(job) == expected_svc_y[i]);
            NSE_CHECK(job->reused_preparation());
        }
    }

    // Reopen fresh instances and verify 100% bit-exact parity + hot sidecar
    {
        nse::UnifiedStorageEnvelope env2;
        env2.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas2(8ull << 20);
        cvas2.set_enable_page_dedup(true);
        nse::StorageService svc2(make_storage_opts());

        const auto rec = env2.recover_all(cvas2, svc2);
        NSE_CHECK(rec.recovered_epoch == 3u);
        NSE_CHECK(!rec.sidecar_degraded);
        NSE_CHECK(rec.svc_journal_sequence == 1u);
        NSE_CHECK(rec.sidecar_stats.loaded == 4u);

        auto prep2 = cvas2.prepare_gemm_input(cvas_X, cvas_cols, 4u);
        for (uint32_t t = 0; t < 4; ++t) {
            const auto h = rec.cvas_stats.restored_handles.at(t + 200u);
            NSE_CHECK(run_cvas_gemm(cvas2, h, t + 1u, prep2) == expected_cvas_y[t]);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            auto job = svc2.submit_gemm(svc2.capability(svc_handles[i], 1u), 1u, svc_X, svc_k);
            NSE_CHECK(run_job(job) == expected_svc_y[i]);
            NSE_CHECK(job->reused_preparation());
        }
    }

    // Bonus sub-check: simulate a mid-compaction crash (live files overwritten before manifest swap,
    // while .bak holds the committed epoch-3 files)
    {
        std::filesystem::copy_file(guard.dir / "cvas.gnoj", guard.dir / "cvas.gnoj.bak",
                                   std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy_file(guard.dir / "service.nsj", guard.dir / "service.nsj.bak",
                                   std::filesystem::copy_options::overwrite_existing);
        // Overwrite live files with un-manifested bytes (simulating mid-swap crash)
        {
            std::ofstream f1(guard.dir / "cvas.gnoj", std::ios::binary | std::ios::trunc);
            f1 << "UNCOMMITTED_COMPACT_LIVE";
            std::ofstream f2(guard.dir / "service.nsj", std::ios::binary | std::ios::trunc);
            f2 << "UNCOMMITTED_SVC_LIVE";
        }

        nse::UnifiedStorageEnvelope env3;
        env3.open_or_create(guard.dir);
        nse::GnoCvasAdapter cvas3(8ull << 20);
        cvas3.set_enable_page_dedup(true);
        nse::StorageService svc3(make_storage_opts());

        const auto rec3 = env3.recover_all(cvas3, svc3);
        NSE_CHECK(rec3.recovered_epoch == 3u);
        NSE_CHECK(rec3.restored_from_compaction_backup);
        NSE_CHECK(!rec3.sidecar_degraded);
        auto prep3 = cvas3.prepare_gemm_input(cvas_X, cvas_cols, 4u);
        for (uint32_t t = 0; t < 4; ++t) {
            const auto h = rec3.cvas_stats.restored_handles.at(t + 200u);
            NSE_CHECK(run_cvas_gemm(cvas3, h, t + 1u, prep3) == expected_cvas_y[t]);
        }
    }

    std::cout << "[PASS] Scenario 6: Atomic compact_all() shrank cvas " << cstats.cvas_bytes_before
              << "->" << cstats.cvas_bytes_after << " B, svc " << cstats.svc_bytes_before
              << "->" << cstats.svc_bytes_after << " B, total " << cstats.total_bytes_before
              << "->" << cstats.total_bytes_after << " B (+ mid-compact backup recovery)\n";
}

} // namespace

int main() {
    test_scenario1_clean_multi_epoch_warm_recovery();
    test_scenario2_cross_store_skew_crash();
    test_scenario3_torn_manifest_tmp();
    test_scenario4_corrupted_and_missing_sidecar();
    test_scenario5_corrupted_manifest_fail_closed();
    test_scenario6_atomic_compact_all();
    std::cout << "ALL 6 UNIFIED STORAGE ENVELOPE FAULT-INJECTION SCENARIOS PASSED!\n";
    return 0;
}
