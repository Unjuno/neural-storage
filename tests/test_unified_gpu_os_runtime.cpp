#include "nse/gno_cvas.h"
#include "nse/gno_delta_journal.h"
#include "nse/storage.h"
#include "nse/structured_compute.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Active in both Debug and Release (-DNDEBUG) builds; never rely on assert().
#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::ostringstream nse_oss_;                                                           \
            nse_oss_ << "NSE_CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " #cond;       \
            throw std::runtime_error(nse_oss_.str());                                              \
        }                                                                                          \
    } while (0)

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    NSE_CHECK(A.size() == size_t(rows) * cols);
    NSE_CHECK(X.size() == size_t(cols) * K);
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(A[size_t(r) * cols + c]));
            for (uint32_t k = 0; k < K; ++k) {
                Y[size_t(r) * K + k] += a * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

std::vector<uint8_t> make_random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n);
    for (auto& b : out) b = uint8_t(rng() & 0xFFu);
    return out;
}

std::vector<uint8_t> make_fp32_weight_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<uint8_t> make_os_page_table_32bit(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 4) {
        const uint32_t pte_idx = uint32_t(i >> 2);
        out[i + 0] = uint8_t((pte_idx & 0x3Fu) << 2);
        if (i + 1 < out.size()) out[i + 1] = uint8_t(((pte_idx >> 6) & 0x03u) * 0x11u);
        if (i + 2 < out.size()) out[i + 2] = ((rng() % 24) == 0) ? 0x03u : 0x01u;
        if (i + 3 < out.size()) out[i + 3] = ((rng() % 32) == 0) ? 0x83u : 0x80u;
    }
    return out;
}

std::vector<uint8_t> make_bf16_weight_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 2) {
        out[i] = uint8_t((i >> 4) & 0x0Fu);
        if (i + 1 < out.size()) out[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
    }
    return out;
}

std::vector<uint8_t> make_blocklz_metadata(uint32_t rows, uint32_t cols) {
    static constexpr const char kPattern[] =
        "struct GnoUnifiedCvasPte { uint64_t extent_id; uint32_t asid; uint32_t flags; };\n";
    const size_t plen = sizeof(kPattern) - 1u;
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = uint8_t(kPattern[i % plen]);
    }
    return out;
}

std::vector<uint8_t> make_bf16_dense_mantissa(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<uint8_t> make_lora_r4_outliers(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<int64_t> run_structured_job(const std::shared_ptr<nse::ComputeJob>& job) {
    NSE_CHECK(job->is_structured());
    job->step();
    NSE_CHECK(job->status() == nse::JobStatus::Prepared);
    job->step();
    NSE_CHECK(job->status() == nse::JobStatus::Computed);
    job->step();
    NSE_CHECK(job->status() == nse::JobStatus::Completed);
    return job->result();
}

void run_unified_4tenant_lifecycle() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("nse_unified_gpu_os_test_" + std::to_string(long(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir);
    TempDirGuard dir_guard{tmp_dir};

    const std::string cvas_journal_path = (tmp_dir / "cvas_4tenant.gnoj").string();
    const auto store_journal_path = tmp_dir / "storage_4layer.journal";
    const auto plan_sidecar_path = tmp_dir / "storage_4layer.sidecar";

    // =========================================================================
    // STAGE 1: Phase A.2/A.3 + B + D.1/D.5
    // Multi-Tenant CVAS Admission, Cross-ASID Dedup, CoW Isolation & POSIX Checkpoint
    // =========================================================================
    constexpr uint32_t kNumTenants = 4;
    constexpr uint32_t kCvasRows = 256;
    constexpr uint32_t kCvasCols = 512; // 131,072 B = 32 pages per object
    constexpr uint32_t kPagesPerObj = (kCvasRows * kCvasCols) / nse::kGnoPageSize;
    static_assert(kPagesPerObj == 32u, "Expected 32 pages per 256x512 tensor");

    const auto fp32_base = make_fp32_weight_tensor(kCvasRows, kCvasCols, 7101);
    const auto pte32_base = make_os_page_table_32bit(kCvasRows, kCvasCols, 7102);
    const auto bf16_base = make_bf16_weight_tensor(kCvasRows, kCvasCols, 7103);
    const auto blocklz_base = make_blocklz_metadata(64, kCvasCols); // 32 KiB = 8 pages

    // Measure non-deduped 4-tenant physical arena baseline for FP32 + 32-bit OS page table
    uint64_t no_dedup_base_bytes = 0;
    uint64_t no_dedup_cow_bytes = 0;
    {
        nse::GnoCvasAdapter baseline(8ULL << 20);
        NSE_CHECK(!baseline.page_dedup_enabled());
        std::array<nse::GnoHandle, kNumTenants> h_fp32{};
        std::array<nse::GnoHandle, kNumTenants> h_pte{};
        for (uint32_t a = 0; a < kNumTenants; ++a) {
            h_fp32[a] = baseline.admit_hybrid_object(a, fp32_base, kCvasRows, kCvasCols,
                                                     nse::kGnoRightsAll);
            h_pte[a] = baseline.admit_hybrid_object(a, pte32_base, kCvasRows, kCvasCols,
                                                    nse::kGnoRightsAll);
        }
        no_dedup_base_bytes = baseline.arena_stats().used_bytes;
        NSE_CHECK(no_dedup_base_bytes > 0u);
        NSE_CHECK(baseline.stats().dedup_hits == 0u);

        // Apply 2 distinct CoW page mutations per tenant on FP32 and PTE32
        for (uint32_t a = 0; a < kNumTenants; ++a) {
            for (uint32_t d = 0; d < 2u; ++d) {
                const uint32_t pidx = (a * 5u + d * 7u) % kPagesPerObj;
                std::vector<uint8_t> pg_f(fp32_base.begin() + size_t(pidx) * nse::kGnoPageSize,
                                          fp32_base.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
                pg_f[16u + a * 4u + d] ^= uint8_t(0x31u + a * 11u + d * 5u);
                (void)baseline.update_page_cow(h_fp32[a], a, pidx, pg_f);

                std::vector<uint8_t> pg_p(pte32_base.begin() + size_t(pidx) * nse::kGnoPageSize,
                                          pte32_base.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
                pg_p[32u + a * 4u + d] ^= uint8_t(0x1Du + a * 7u + d * 3u);
                (void)baseline.update_page_cow(h_pte[a], a, pidx, pg_p);
            }
        }
        no_dedup_cow_bytes = baseline.arena_stats().used_bytes;
    }

    // Unified dedup-enabled CVAS adapter
    nse::GnoCvasAdapter cvas(8ULL << 20);
    cvas.set_enable_page_dedup(true);
    NSE_CHECK(cvas.page_dedup_enabled());

    std::array<nse::GnoHandle, kNumTenants> h_fp32{};
    std::array<nse::GnoHandle, kNumTenants> h_pte{};
    std::array<std::vector<uint8_t>, kNumTenants> fp32_cur;
    std::array<std::vector<uint8_t>, kNumTenants> pte_cur;

    for (uint32_t a = 0; a < kNumTenants; ++a) {
        h_fp32[a] = cvas.admit_hybrid_object(a, fp32_base, kCvasRows, kCvasCols, nse::kGnoRightsAll);
        h_pte[a] = cvas.admit_hybrid_object(a, pte32_base, kCvasRows, kCvasCols, nse::kGnoRightsAll);
        fp32_cur[a] = fp32_base;
        pte_cur[a] = pte32_base;
        NSE_CHECK(cvas.object_codec_summary(h_fp32[a], a).byte_plane_direct4_pages == kPagesPerObj);
        NSE_CHECK(cvas.object_codec_summary(h_pte[a], a).byte_plane_direct4_pages == kPagesPerObj);
    }

    const uint64_t dedup_base_bytes = cvas.arena_stats().used_bytes;
    NSE_CHECK(dedup_base_bytes * kNumTenants == no_dedup_base_bytes);
    NSE_CHECK(cvas.stats().dedup_hits == (kNumTenants - 1u) * 2u * kPagesPerObj);

    // Apply 2 distinct CoW page mutations per tenant (16 private delta pages total)
    for (uint32_t a = 0; a < kNumTenants; ++a) {
        for (uint32_t d = 0; d < 2u; ++d) {
            const uint32_t pidx = (a * 5u + d * 7u) % kPagesPerObj;
            std::vector<uint8_t> pg_f(fp32_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize,
                                      fp32_cur[a].begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
            pg_f[16u + a * 4u + d] ^= uint8_t(0x31u + a * 11u + d * 5u);
            (void)cvas.update_page_cow(h_fp32[a], a, pidx, pg_f);
            std::copy(pg_f.begin(), pg_f.end(),
                      fp32_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize);

            std::vector<uint8_t> pg_p(pte_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize,
                                      pte_cur[a].begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
            pg_p[32u + a * 4u + d] ^= uint8_t(0x1Du + a * 7u + d * 3u);
            (void)cvas.update_page_cow(h_pte[a], a, pidx, pg_p);
            std::copy(pg_p.begin(), pg_p.end(),
                      pte_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize);
        }
    }

    const uint64_t dedup_cow_bytes = cvas.arena_stats().used_bytes;
    const uint64_t raw_4tenant_bytes =
        uint64_t(kNumTenants) * (fp32_base.size() + pte32_base.size());
    const double post_cow_dedup_ratio = double(no_dedup_cow_bytes) / double(dedup_cow_bytes);
    const double effective_vs_raw = double(raw_4tenant_bytes) / double(dedup_cow_bytes);

    NSE_CHECK(post_cow_dedup_ratio >= 3.0);
    NSE_CHECK(effective_vs_raw >= 25.0);

    // Verify 100% cross-ASID CoW isolation
    for (uint32_t a = 0; a < kNumTenants; ++a) {
        NSE_CHECK(cvas.read_range(h_fp32[a], a, 0, fp32_cur[a].size()) == fp32_cur[a]);
        NSE_CHECK(cvas.read_range(h_pte[a], a, 0, pte_cur[a].size()) == pte_cur[a]);
    }

    // Also admit BF16 (BytePlaneDirect) and BlockLz metadata objects into the unified CVAS
    const auto h_bf16 =
        cvas.admit_hybrid_object(0, bf16_base, kCvasRows, kCvasCols, nse::kGnoRightsAll);
    const auto h_blz =
        cvas.admit_hybrid_object(0, blocklz_base, 64, kCvasCols, nse::kGnoRightsAll);
    NSE_CHECK(cvas.object_codec_summary(h_bf16, 0).byte_plane_direct_pages > 0u);
    NSE_CHECK(cvas.object_codec_summary(h_blz, 0).block_lz_pages > 0u);

    // POSIX FileDeltaJournal checkpointing (fsync) of all 4 tenants' FP32 handles
    size_t ckpt_total_bytes = 0;
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(cvas_journal_path);
        NSE_CHECK(fj.is_open());
        for (uint32_t a = 0; a < kNumTenants; ++a) {
            ckpt_total_bytes += fj.append_checkpoint(cvas, h_fp32[a], a, 100u + a);
        }
        NSE_CHECK(ckpt_total_bytes > 0u);
        NSE_CHECK(fj.size_bytes() == ckpt_total_bytes);
        fj.close();
    }

    std::cout << "Stage 1 PASS: post_cow_dedup=" << post_cow_dedup_ratio
              << "x effective_vs_raw=" << effective_vs_raw
              << "x ckpt_bytes=" << ckpt_total_bytes << "\n";

    // =========================================================================
    // STAGE 2: Phase C — Direct Zero-Decode GEMM + PreparedGemmInput Reuse
    //          + StorageService 4-Layer H7a/H7b/H8a Structured Compute
    // =========================================================================
    constexpr uint32_t kCvasK = 8;
    const auto X_cvas = make_random_bytes(size_t(kCvasCols) * kCvasK, 7201);
    const auto prep_x = nse::GnoCvasAdapter::prepare_gemm_input(X_cvas, kCvasCols, kCvasK);

    // 2a. Batched PreparedGemmInput reuse across BytePlaneDirect4 (4 ASIDs x 2 objs),
    //     BytePlaneDirect (BF16), and Fused BlockLz
    std::vector<int64_t> y_out;
    for (uint32_t a = 0; a < kNumTenants; ++a) {
        cvas.submit_gemm_job_prepared(a, h_fp32[a], prep_x, y_out);
        NSE_CHECK(y_out == dense_gemm_oracle(fp32_cur[a], kCvasRows, kCvasCols, X_cvas, kCvasK));

        cvas.submit_gemm_job_prepared(a, h_pte[a], prep_x, y_out);
        NSE_CHECK(y_out == dense_gemm_oracle(pte_cur[a], kCvasRows, kCvasCols, X_cvas, kCvasK));
    }
    cvas.submit_gemm_job_prepared(0, h_bf16, prep_x, y_out);
    NSE_CHECK(y_out == dense_gemm_oracle(bf16_base, kCvasRows, kCvasCols, X_cvas, kCvasK));

    cvas.submit_gemm_job_prepared(0, h_blz, prep_x, y_out);
    NSE_CHECK(y_out == dense_gemm_oracle(blocklz_base, 64, kCvasCols, X_cvas, kCvasK));

    NSE_CHECK(cvas.telemetry().direct_byteplane4_tiles > 0u);
    NSE_CHECK(cvas.telemetry().direct_byteplane_tiles > 0u);
    NSE_CHECK(cvas.telemetry().fused_blocklz_tiles > 0u);
    NSE_CHECK(cvas.telemetry().prepared_gemm_jobs == 10u);

    // 2b. StorageService 4-Layer Transformer: H7a fast skeleton + H7b selective LRU + H8a delta patch
    constexpr uint32_t kLayerR = 128;
    constexpr uint32_t kLayerC = 128;
    constexpr uint32_t kLayerK = 8;

    std::array<std::vector<uint8_t>, 4> layers = {
        make_bf16_dense_mantissa(kLayerR, kLayerC, 7301), // BytePlane
        make_lora_r4_outliers(kLayerR, kLayerC, 7302),    // ExactLowRank
        make_pruned_98(kLayerR, kLayerC, 7303),           // SparseCSR
        make_bf16_structured(kLayerR, kLayerC, 7304)      // ExactLowRank
    };
    const std::array<nse::StructuredRoute, 4> expected_routes = {
        nse::StructuredRoute::BytePlane,
        nse::StructuredRoute::ExactLowRank,
        nse::StructuredRoute::SparseCSR,
        nse::StructuredRoute::ExactLowRank
    };

    nse::StorageOptions sopt;
    sopt.arena_bytes = 16ULL << 20;
    sopt.max_logical_bytes = 16ULL << 20;
    sopt.max_prepared_cache_bytes = 16ULL << 20;
    sopt.selective_cache_invalidation = true;
    sopt.incremental_plan_patching = true;
    sopt.incremental_patch_max_fraction = 0.02;

    std::array<uint64_t, 4> layer_handles{};
    const auto X_layer0 = make_random_bytes(size_t(kLayerC) * kLayerK, 7401);
    const auto X_layer1 = make_random_bytes(size_t(kLayerC) * kLayerK, 7402);
    const auto X_layer_restart = make_random_bytes(size_t(kLayerC) * kLayerK, 7403);

    {
        nse::StorageService store(sopt, store_journal_path);
        std::array<nse::StorageCapability, 4> caps{};
        for (size_t i = 0; i < 4; ++i) {
            caps[i] = store.create_bytes(layers[i], kLayerR, kLayerC, 1);
            layer_handles[i] = caps[i].handle;
            auto job = store.submit_gemm(caps[i], 1, X_layer0, kLayerK);
            NSE_CHECK(run_structured_job(job) ==
                      dense_gemm_oracle(layers[i], kLayerR, kLayerC, X_layer0, kLayerK));
            NSE_CHECK(job->structured_route() == expected_routes[i]);
            NSE_CHECK(!job->reused_preparation());
        }
        NSE_CHECK(store.prepared_cache_entries() == 4u);
        NSE_CHECK(store.incremental_plan_patches() == 0u);

        // H8a CoW-safe write() on Layer 1 while an in-flight job is pinned at Prepared
        const auto old_layer1 = layers[1];
        auto inflight = store.submit_gemm(caps[1], 1, X_layer1, kLayerK);
        inflight->step();
        NSE_CHECK(inflight->status() == nse::JobStatus::Prepared);
        NSE_CHECK(inflight->reused_preparation());

        std::vector<uint8_t> patch1(16, 0x2Au);
        std::copy(patch1.begin(), patch1.end(), layers[1].begin() + 128);
        caps[1] = store.write(caps[1], 1, 128, patch1);
        NSE_CHECK(store.incremental_plan_patches() == 1u);

        // Finish in-flight job -> exact old oracle
        inflight->step();
        inflight->step();
        NSE_CHECK(inflight->status() == nse::JobStatus::Completed);
        NSE_CHECK(inflight->result() ==
                  dense_gemm_oracle(old_layer1, kLayerR, kLayerC, X_layer1, kLayerK));

        // Post-patch job on Layer 1 -> HOT hit + exact new oracle
        auto j1_new = store.submit_gemm(caps[1], 1, X_layer1, kLayerK);
        NSE_CHECK(run_structured_job(j1_new) ==
                  dense_gemm_oracle(layers[1], kLayerR, kLayerC, X_layer1, kLayerK));
        NSE_CHECK(j1_new->reused_preparation());

        // H8a patch_region() on Layers 0, 2, 3 -> zero-reprepare hot hits
        for (size_t idx : {size_t(0), size_t(2), size_t(3)}) {
            std::vector<uint8_t> p(12, uint8_t(0x15u + idx * 9u));
            std::copy(p.begin(), p.end(), layers[idx].begin() + 256);
            caps[idx] = store.patch_region(caps[idx], 1, 256, p.data(), p.size());
            auto j = store.submit_gemm(caps[idx], 1, X_layer1, kLayerK);
            NSE_CHECK(run_structured_job(j) ==
                      dense_gemm_oracle(layers[idx], kLayerR, kLayerC, X_layer1, kLayerK));
            NSE_CHECK(j->reused_preparation());
        }
        NSE_CHECK(store.incremental_plan_patches() == 4u);
        NSE_CHECK(store.prepared_cache_entries() == 4u);

        // H7b selective per-handle LRU invalidation: large (>2%) mutation on Layer 3
        const uint64_t fb_before = store.incremental_plan_fallbacks();
        std::vector<uint8_t> big_patch(400);
        for (size_t i = 0; i < big_patch.size(); ++i) {
            big_patch[i] = uint8_t(layers[3][512 + i] ^ 0x5Au);
        }
        std::copy(big_patch.begin(), big_patch.end(), layers[3].begin() + 512);
        caps[3] = store.write(caps[3], 1, 512, big_patch);
        NSE_CHECK(store.incremental_plan_fallbacks() == fb_before + 1u);
        NSE_CHECK(store.prepared_cache_entries() == 3u); // Only Layer 3 evicted

        // Untouched layers 0, 1, 2 remain HOT
        for (size_t idx : {size_t(0), size_t(1), size_t(2)}) {
            auto j = store.submit_gemm(caps[idx], 1, X_layer1, kLayerK);
            NSE_CHECK(run_structured_job(j) ==
                      dense_gemm_oracle(layers[idx], kLayerR, kLayerC, X_layer1, kLayerK));
            NSE_CHECK(j->reused_preparation());
        }
        // Layer 3 cold-reprepares cleanly
        auto j3 = store.submit_gemm(caps[3], 1, X_layer1, kLayerK);
        NSE_CHECK(run_structured_job(j3) ==
                  dense_gemm_oracle(layers[3], kLayerR, kLayerC, X_layer1, kLayerK));
        NSE_CHECK(!j3->reused_preparation());
        NSE_CHECK(store.prepared_cache_entries() == 4u);

        // Save H8b persistent plan sidecar for Stage 3 warm restart
        const size_t saved = store.save_plan_cache(plan_sidecar_path);
        NSE_CHECK(saved == 4u);
    }

    std::cout << "Stage 2 PASS: CVAS direct+reuse (10 prepared jobs) + StorageService 4-layer H7a/H7b/H8a\n";

    // =========================================================================
    // STAGE 3: Phase A.1/A.4 + H8b
    // Crash Simulation, Torn-Tail Recovery, Atomic Compaction & Warm Sidecar Restart
    // =========================================================================

    // 3a. Per-tenant CVAS CoW updates + POSIX FileDeltaJournal::append_cow_delta
    size_t clean_journal_bytes = 0;
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(cvas_journal_path);
        for (uint32_t a = 0; a < kNumTenants; ++a) {
            for (uint32_t step = 0; step < 3u; ++step) {
                const uint32_t pidx = (a * 3u + step * 5u + 1u) % kPagesPerObj;
                std::vector<uint8_t> pg(fp32_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize,
                                        fp32_cur[a].begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
                pg[64u + step * 8u + a] ^= uint8_t(0x47u + step * 13u + a * 3u);
                (void)cvas.update_page_cow(h_fp32[a], a, pidx, pg);
                std::copy(pg.begin(), pg.end(),
                          fp32_cur[a].begin() + size_t(pidx) * nse::kGnoPageSize);
                (void)fj.append_cow_delta(cvas, h_fp32[a], a, 100u + a, pidx);
            }
        }
        clean_journal_bytes = fj.size_bytes();

        // Append one more delta then simulate power-loss torn tail on disk
        std::vector<uint8_t> torn_pg(fp32_cur[0].begin(), fp32_cur[0].begin() + nse::kGnoPageSize);
        torn_pg[9] ^= 0xC3u;
        (void)cvas.update_page_cow(h_fp32[0], 0, 0, torn_pg);
        const size_t extra = fj.append_cow_delta(cvas, h_fp32[0], 0, 100u, 0);
        NSE_CHECK(fj.size_bytes() == clean_journal_bytes + extra);
        fj.close();

        NSE_CHECK(::truncate(cvas_journal_path.c_str(), off_t(clean_journal_bytes + extra - 13u)) == 0);
    }

    // 3b. Reopen + recover() -> verify torn-tail repair, dedup on recovery, and exact GEMM across all 4 ASIDs
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(cvas_journal_path);
        nse::GnoCvasAdapter recovered(8ULL << 20);
        recovered.set_enable_page_dedup(true);
        const auto st = fj.recover(recovered);
        NSE_CHECK(st.repaired_torn_tail);
        NSE_CHECK(st.checkpoints_replayed == kNumTenants);
        NSE_CHECK(st.deltas_replayed == kNumTenants * 3u);
        NSE_CHECK(st.valid_bytes == clean_journal_bytes);
        NSE_CHECK(fj.size_bytes() == clean_journal_bytes);
        NSE_CHECK(recovered.stats().dedup_hits > 0u);

        for (uint32_t a = 0; a < kNumTenants; ++a) {
            const auto rh = st.restored_handles.at(100u + a);
            NSE_CHECK(recovered.object_asid(rh) == a);
            NSE_CHECK(recovered.read_range(rh, a, 0, fp32_cur[a].size()) == fp32_cur[a]);
            recovered.submit_gemm_job_prepared(a, rh, prep_x, y_out);
            NSE_CHECK(y_out == dense_gemm_oracle(fp32_cur[a], kCvasRows, kCvasCols, X_cvas, kCvasK));
        }

        // 3c. Atomic compact() -> verify shrinkage, no leftover temp file, and post-compaction parity
        const size_t before_compact = fj.size_bytes();
        const size_t after_compact = fj.compact(recovered);
        NSE_CHECK(after_compact < before_compact);
        NSE_CHECK(fj.size_bytes() == after_compact);
        struct stat st_tmp{};
        NSE_CHECK(::stat((cvas_journal_path + ".compact.tmp").c_str(), &st_tmp) != 0);
        fj.close();

        fj.open_or_create(cvas_journal_path);
        nse::GnoCvasAdapter post_compact(8ULL << 20);
        post_compact.set_enable_page_dedup(true);
        const auto cst = fj.recover(post_compact);
        NSE_CHECK(!cst.repaired_torn_tail);
        NSE_CHECK(cst.checkpoints_replayed == kNumTenants);
        NSE_CHECK(cst.deltas_replayed == 0u);
        for (uint32_t a = 0; a < kNumTenants; ++a) {
            const auto rh = cst.restored_handles.at(100u + a);
            NSE_CHECK(post_compact.read_range(rh, a, 0, fp32_cur[a].size()) == fp32_cur[a]);
            post_compact.submit_gemm_job_prepared(a, rh, prep_x, y_out);
            NSE_CHECK(y_out == dense_gemm_oracle(fp32_cur[a], kCvasRows, kCvasCols, X_cvas, kCvasK));
        }
        fj.close();
    }

    // 3d. StorageService H8b Warm Sidecar Restart: 100% hot hits (0 cold prepares) & exact parity
    {
        nse::StorageService restarted(sopt, store_journal_path);
        NSE_CHECK(restarted.prepared_cache_entries() == 0u);
        const auto t0 = std::chrono::steady_clock::now();
        const auto lstats = restarted.load_plan_cache(plan_sidecar_path);
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        NSE_CHECK(lstats.header_valid);
        NSE_CHECK(lstats.loaded == 4u);
        NSE_CHECK(lstats.skipped_stale == 0u);
        NSE_CHECK(lstats.skipped_budget == 0u);
        NSE_CHECK(lstats.skipped_corrupt == 0u);
        NSE_CHECK(restarted.prepared_cache_entries() == 4u);

        for (size_t i = 0; i < 4; ++i) {
            auto cap = restarted.capability(layer_handles[i], 1);
            auto job = restarted.submit_gemm(cap, 1, X_layer_restart, kLayerK);
            NSE_CHECK(run_structured_job(job) ==
                      dense_gemm_oracle(layers[i], kLayerR, kLayerC, X_layer_restart, kLayerK));
            NSE_CHECK(job->reused_preparation());
        }
        std::cout << "Stage 3 PASS: POSIX torn-tail+compact recovery (4 ASIDs) + H8b warm sidecar ("
                  << load_ms << " ms, 4/4 hot hits)\n";
    }
}

} // namespace

int main() {
    try {
        run_unified_4tenant_lifecycle();
        std::cout << "test_unified_gpu_os_runtime: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_unified_gpu_os_runtime FAIL: " << e.what() << '\n';
        return 1;
    }
}
