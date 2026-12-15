#include "nse/storage.h"
#include "nse/structured_compute.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Active in both Debug and Release (-DNDEBUG) builds; never use assert() for checks.
#define NSE_CHECK(cond)                                                              \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::ostringstream nse_oss_;                                             \
            nse_oss_ << "NSE_CHECK failed at " << __FILE__ << ":" << __LINE__        \
                     << ": " << #cond;                                               \
            throw std::runtime_error(nse_oss_.str());                                \
        }                                                                            \
    } while (0)

namespace {

std::vector<int64_t> dense_oracle(const std::vector<uint8_t>& a, uint32_t rows, uint32_t cols,
                                  const std::vector<uint8_t>& x, uint32_t k_cols) {
    NSE_CHECK(a.size() == uint64_t(rows) * cols);
    NSE_CHECK(x.size() == uint64_t(cols) * k_cols);
    std::vector<int64_t> y(size_t(rows) * k_cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const int av = int(a[size_t(r) * cols + c]);
            const int64_t ai = (av < 128) ? av : av - 256;
            for (uint32_t k = 0; k < k_cols; ++k) {
                const int bv = int(x[size_t(c) * k_cols + k]);
                const int64_t bi = (bv < 128) ? bv : bv - 256;
                y[size_t(r) * k_cols + k] += ai * bi;
            }
        }
    }
    return y;
}

std::vector<uint8_t> make_random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n);
    for (auto& b : out) b = uint8_t(rng() & 0xFFu);
    return out;
}

std::vector<uint8_t> make_exact_lowrank(uint32_t rows, uint32_t cols, uint32_t rank,
                                        int bound, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-bound, bound);
    std::vector<int> U(size_t(rows) * rank), V(size_t(cols) * rank);
    for (auto& v : U) v = dist(rng);
    for (auto& v : V) v = dist(rng);
    std::vector<uint8_t> a(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            int acc = 0;
            for (uint32_t t = 0; t < rank; ++t) acc += U[size_t(r) * rank + t] * V[size_t(c) * rank + t];
            acc = std::clamp(acc, -128, 127);
            a[size_t(r) * cols + c] = uint8_t(acc & 0xFF);
        }
    }
    return a;
}

std::vector<uint8_t> make_sparse(uint32_t rows, uint32_t cols, uint32_t nnz, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(rows) * cols, 0);
    for (uint32_t i = 0; i < nnz; ++i) {
        a[rng() % a.size()] = uint8_t(1 + (rng() % 120));
    }
    return a;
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

// H8a Unit Test 1: Direct matrix-level incremental patching for ExactLowRank, SparseCSR, BytePlane, Dense
void test_h8a_matrix_incremental_patching() {
    const uint32_t M = 64, N = 64, K = 8;
    const auto x = make_random_bytes(size_t(N) * K, 1001);

    // 1. ExactLowRank: 0 residual -> 1 mutation -> 10 mutations -> 20 mutations -> cancel back to 0 -> overflow
    {
        auto a = make_exact_lowrank(M, N, 3, 2, 1101);
        nse::ExactLowRankMatrix lr;
        NSE_CHECK(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 8));
        NSE_CHECK(lr.nnz_residual() == 0);
        NSE_CHECK(lr.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));

        // 1 mutation
        std::vector<nse::PatchEntry> d1;
        {
            const uint8_t old_v = a[size_t(5) * N + 7];
            const uint8_t new_v = uint8_t(old_v ^ 0x55u);
            a[size_t(5) * N + 7] = new_v;
            d1.push_back({5, 7, old_v, new_v});
        }
        NSE_CHECK(lr.try_patch_entries(d1, 256));
        NSE_CHECK(lr.nnz_residual() == 1);
        NSE_CHECK(lr.reconstruct() == a);
        NSE_CHECK(lr.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));

        // Cancel back to 0 residual
        {
            std::vector<nse::PatchEntry> revert = {{5, 7, d1[0].new_val, d1[0].old_val}};
            a[size_t(5) * N + 7] = d1[0].old_val;
            NSE_CHECK(lr.try_patch_entries(revert, 256));
            NSE_CHECK(lr.nnz_residual() == 0);
            NSE_CHECK(lr.reconstruct() == a);
            NSE_CHECK(lr.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));
        }

        // 20 sequential mutations (checking parity after 1, 4, 10, 20)
        std::mt19937 rng(1202);
        for (int step = 1; step <= 20; ++step) {
            std::vector<nse::PatchEntry> diffs;
            for (int j = 0; j < 6; ++j) {
                const uint32_t r = rng() % M;
                const uint32_t c = rng() % N;
                const uint8_t old_v = a[size_t(r) * N + c];
                const uint8_t new_v = uint8_t((old_v + 17 + step + j) & 0xFFu);
                a[size_t(r) * N + c] = new_v;
                diffs.push_back({r, c, old_v, new_v});
            }
            NSE_CHECK(lr.try_patch_entries(diffs, 512));
            if (step == 1 || step == 4 || step == 10 || step == 20) {
                NSE_CHECK(lr.reconstruct() == a);
                NSE_CHECK(lr.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));
            }
        }

        // Overflow test: tight max_residual_nnz must return false and leave lr completely unchanged!
        const auto before_gemm = lr.gemm(x.data(), K);
        const uint32_t before_nnz = lr.nnz_residual();
        std::vector<nse::PatchEntry> overflow_diffs;
        for (uint32_t c = 0; c < 20; ++c) {
            const uint8_t old_v = a[c];
            overflow_diffs.push_back({0, c, old_v, uint8_t(old_v ^ 0x33u)});
        }
        NSE_CHECK(!lr.try_patch_entries(overflow_diffs, before_nnz));
        NSE_CHECK(lr.nnz_residual() == before_nnz);
        NSE_CHECK(lr.gemm(x.data(), K) == before_gemm);
    }

    // 2. SparseCSR: 1, 10, 20 mutations (0->nz, nz->nz, nz->0) + overflow
    {
        auto a = make_sparse(M, N, 80, 1301);
        auto sp = nse::SparseCsrMatrix::encode(a.data(), M, N);
        NSE_CHECK(sp.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));

        std::mt19937 rng(1302);
        for (int step = 1; step <= 20; ++step) {
            std::vector<nse::PatchEntry> diffs;
            for (int j = 0; j < 8; ++j) {
                const uint32_t r = rng() % M;
                const uint32_t c = rng() % N;
                const uint8_t old_v = a[size_t(r) * N + c];
                // Mix zeroing and setting nonzero
                const uint8_t new_v = (j % 3 == 0) ? 0u : uint8_t(1 + ((step * 13 + j * 7) % 120));
                a[size_t(r) * N + c] = new_v;
                diffs.push_back({r, c, old_v, new_v});
            }
            NSE_CHECK(sp.try_patch_entries(diffs, 512));
            if (step == 1 || step == 10 || step == 20) {
                NSE_CHECK(sp.reconstruct() == a);
                NSE_CHECK(sp.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));
            }
        }

        // Overflow test: must fail atomically
        const uint32_t before_nnz = sp.nnz();
        const auto before_gemm = sp.gemm(x.data(), K);
        std::vector<nse::PatchEntry> big_diffs;
        for (uint32_t r = 0; r < 10; ++r) {
            for (uint32_t c = 0; c < 10; ++c) {
                big_diffs.push_back({r, c, a[size_t(r) * N + c], 77});
            }
        }
        NSE_CHECK(!sp.try_patch_entries(big_diffs, before_nnz));
        NSE_CHECK(sp.nnz() == before_nnz);
        NSE_CHECK(sp.gemm(x.data(), K) == before_gemm);
    }

    // 3. BytePlane (Constant plane promotion + Dense plane in-place update)
    {
        auto a = make_bf16_dense_mantissa(M, N, 1401);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, K, 8, true, true, true});
        NSE_CHECK(sd.route() == nse::StructuredRoute::BytePlane);
        NSE_CHECK(sd.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));

        std::mt19937 rng(1402);
        for (int step = 1; step <= 10; ++step) {
            std::vector<nse::PatchEntry> diffs;
            for (int j = 0; j < 8; ++j) {
                const uint32_t r = rng() % M;
                const uint32_t c = rng() % N;
                const uint8_t old_v = a[size_t(r) * N + c];
                const uint8_t new_v = uint8_t(old_v ^ 0x1Fu);
                a[size_t(r) * N + c] = new_v;
                diffs.push_back({r, c, old_v, new_v});
            }
            NSE_CHECK(sd.try_patch_entries(diffs, K));
            NSE_CHECK(sd.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));
        }
    }

    // 4. Dense plan in-place patching
    {
        auto a = make_random_bytes(size_t(M) * N, 1501);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, K, 8, false, false, false, false, false});
        NSE_CHECK(sd.route() == nse::StructuredRoute::Dense);
        std::vector<nse::PatchEntry> diffs;
        for (uint32_t c = 0; c < 16; ++c) {
            const uint8_t old_v = a[c];
            const uint8_t new_v = uint8_t(old_v + 5);
            a[c] = new_v;
            diffs.push_back({0, c, old_v, new_v});
        }
        NSE_CHECK(sd.try_patch_entries(diffs, K));
        NSE_CHECK(sd.gemm(x.data(), K) == dense_oracle(a, M, N, x, K));
    }

    std::cout << "H8a matrix-level incremental patching (ExactLowRank/SparseCSR/BytePlane/Dense + overflow) PASS\n";
}

// H8a Unit Test 2: StorageService write() & patch_region() auto-delta patching, CoW pinning, fallback
void test_h8a_storage_incremental_patching() {
    const uint32_t R = 64, C = 64, K = 8;
    auto mLR = make_exact_lowrank(R, C, 3, 2, 2001);
    auto mSP = make_sparse(R, C, 80, 2002);
    auto mBP = make_bf16_dense_mantissa(R, C, 2003);
    auto mDN = make_random_bytes(size_t(R) * C, 2004);

    nse::StorageOptions opt;
    opt.arena_bytes = 8ull << 20;
    opt.max_logical_bytes = 8ull << 20;
    opt.max_prepared_cache_bytes = 8ull << 20;
    opt.selective_cache_invalidation = true;
    opt.incremental_plan_patching = true;
    opt.incremental_patch_max_fraction = 0.02; // 2% of 4096 = 81 elements

    nse::StorageService store(opt);
    auto capLR = store.create_bytes(mLR, R, C, 1);
    auto capSP = store.create_bytes(mSP, R, C, 1);
    auto capBP = store.create_bytes(mBP, R, C, 1);
    auto capDN = store.create_bytes(mDN, R, C, 1);

    const auto x0 = make_random_bytes(size_t(C) * K, 2100);
    auto jLR0 = store.submit_gemm(capLR, 1, x0, K);
    NSE_CHECK(run_structured_job(jLR0) == dense_oracle(mLR, R, C, x0, K));
    NSE_CHECK(jLR0->structured_route() == nse::StructuredRoute::ExactLowRank);

    auto jSP0 = store.submit_gemm(capSP, 1, x0, K);
    NSE_CHECK(run_structured_job(jSP0) == dense_oracle(mSP, R, C, x0, K));
    NSE_CHECK(jSP0->structured_route() == nse::StructuredRoute::SparseCSR);

    auto jBP0 = store.submit_gemm(capBP, 1, x0, K);
    NSE_CHECK(run_structured_job(jBP0) == dense_oracle(mBP, R, C, x0, K));
    NSE_CHECK(jBP0->structured_route() == nse::StructuredRoute::BytePlane);

    auto jDN0 = store.submit_gemm(capDN, 1, x0, K);
    NSE_CHECK(run_structured_job(jDN0) == dense_oracle(mDN, R, C, x0, K));
    NSE_CHECK(jDN0->structured_route() == nse::StructuredRoute::Dense);

    NSE_CHECK(store.prepared_cache_entries() == 4);
    NSE_CHECK(store.incremental_plan_patches() == 0);

    // 1. CoW safety: prepare an in-flight job on capLR (so shared_ptr use_count > 1),
    //    then mutate capLR via write(). Old job must get old oracle; new capLR must be HOT hit!
    const auto x1 = make_random_bytes(size_t(C) * K, 2101);
    const auto old_mLR = mLR;
    auto inflight = store.submit_gemm(capLR, 1, x1, K);
    inflight->step(); // Prepared! Now holds shared_ptr<const StructuredDispatch> to old plan!
    NSE_CHECK(inflight->status() == nse::JobStatus::Prepared);
    NSE_CHECK(inflight->reused_preparation());

    std::vector<uint8_t> small_patch(16, 0x3Au);
    std::copy(small_patch.begin(), small_patch.end(), mLR.begin() + 64);
    capLR = store.write(capLR, 1, 64, small_patch);

    NSE_CHECK(store.incremental_plan_patches() == 1);
    NSE_CHECK(store.prepared_cache_entries() == 4);

    // Finish in-flight job -> must produce exact OLD oracle!
    inflight->step();
    inflight->step();
    NSE_CHECK(inflight->status() == nse::JobStatus::Completed);
    NSE_CHECK(inflight->result() == dense_oracle(old_mLR, R, C, x1, K));

    // Next call on mutated capLR -> MUST BE A HOT HIT with exact NEW oracle!
    auto jLR1 = store.submit_gemm(capLR, 1, x1, K);
    NSE_CHECK(run_structured_job(jLR1) == dense_oracle(mLR, R, C, x1, K));
    NSE_CHECK(jLR1->reused_preparation());

    // 2. patch_region() on SparseCSR, BytePlane, and Dense -> all hot hits, untouched handles stay hot
    const uint64_t bytes_before_sp = store.prepared_cache_bytes();
    std::vector<uint8_t> sp_patch(12, 0x19u);
    std::copy(sp_patch.begin(), sp_patch.end(), mSP.begin() + 128);
    capSP = store.patch_region(capSP, 1, 128, sp_patch.data(), sp_patch.size());
    NSE_CHECK(store.incremental_plan_patches() == 2);
    NSE_CHECK(store.prepared_cache_entries() == 4);
    // Adding nonzero entries to SparseCSR increases its resident bytes accurately
    NSE_CHECK(store.prepared_cache_bytes() >= bytes_before_sp);

    auto jSP1 = store.submit_gemm(capSP, 1, x1, K);
    NSE_CHECK(run_structured_job(jSP1) == dense_oracle(mSP, R, C, x1, K));
    NSE_CHECK(jSP1->reused_preparation());

    std::vector<uint8_t> bp_patch(16, 0x22u);
    std::copy(bp_patch.begin(), bp_patch.end(), mBP.begin() + 256);
    capBP = store.patch_region(capBP, 1, 256, bp_patch.data(), bp_patch.size());
    NSE_CHECK(store.incremental_plan_patches() == 3);
    auto jBP1 = store.submit_gemm(capBP, 1, x1, K);
    NSE_CHECK(run_structured_job(jBP1) == dense_oracle(mBP, R, C, x1, K));
    NSE_CHECK(jBP1->reused_preparation());

    std::vector<uint8_t> dn_patch(16, 0x77u);
    std::copy(dn_patch.begin(), dn_patch.end(), mDN.begin() + 300);
    capDN = store.patch_region(capDN, 1, 300, dn_patch.data(), dn_patch.size());
    NSE_CHECK(store.incremental_plan_patches() == 4);
    auto jDN1 = store.submit_gemm(capDN, 1, x1, K);
    NSE_CHECK(run_structured_job(jDN1) == dense_oracle(mDN, R, C, x1, K));
    NSE_CHECK(jDN1->reused_preparation());

    // 3. Large mutation (>2% diff = 200 bytes) on capLR must fall back cleanly to H7b selective invalidation!
    const uint64_t fb_before = store.incremental_plan_fallbacks();
    std::vector<uint8_t> large_patch(200);
    for (size_t i = 0; i < large_patch.size(); ++i) large_patch[i] = uint8_t(mLR[512 + i] ^ 0xAAu);
    std::copy(large_patch.begin(), large_patch.end(), mLR.begin() + 512);
    capLR = store.write(capLR, 1, 512, large_patch);

    NSE_CHECK(store.incremental_plan_fallbacks() == fb_before + 1);
    NSE_CHECK(store.prepared_cache_entries() == 3); // ONLY capLR evicted; SP, BP, DN remain hot!

    // Untouched handles remain hot
    auto jSP2 = store.submit_gemm(capSP, 1, x1, K);
    NSE_CHECK(run_structured_job(jSP2) == dense_oracle(mSP, R, C, x1, K));
    NSE_CHECK(jSP2->reused_preparation());

    // capLR cold re-prepares with exact parity
    auto jLR2 = store.submit_gemm(capLR, 1, x1, K);
    NSE_CHECK(run_structured_job(jLR2) == dense_oracle(mLR, R, C, x1, K));
    NSE_CHECK(!jLR2->reused_preparation());
    NSE_CHECK(store.prepared_cache_entries() == 4);

    std::cout << "H8a StorageService write()/patch_region() auto-delta + CoW + fallback PASS\n";
}

// H8b Unit Test 3: Persistent Plan-Sidecar save/load, warm restart, stale rejection, CRC corruption, budget
void test_h8b_plan_sidecar() {
    const uint32_t R = 64, C = 64, K = 8;
    const auto mBP = make_bf16_dense_mantissa(R, C, 3001);
    const auto mLR = make_exact_lowrank(R, C, 3, 2, 3002);
    const auto mSP = make_sparse(R, C, 80, 3003);
    const auto mDN = make_random_bytes(size_t(R) * C, 3004);
    const std::vector<std::vector<uint8_t>> mats = {mBP, mLR, mSP, mDN};

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nse_h8b_sidecar_test";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const auto journal_path = tmp_dir / "store.journal";
    const auto sidecar_path = tmp_dir / "plans.sidecar";

    nse::StorageOptions opt;
    opt.arena_bytes = 8ull << 20;
    opt.max_logical_bytes = 8ull << 20;
    opt.max_prepared_cache_bytes = 8ull << 20;

    std::vector<uint64_t> handles;
    const auto x0 = make_random_bytes(size_t(C) * K, 3100);
    const auto x1 = make_random_bytes(size_t(C) * K, 3101);

    // 1. Populate 4 layers, warm cache, save plan sidecar
    {
        nse::StorageService store(opt, journal_path);
        for (const auto& m : mats) {
            auto cap = store.create_bytes(m, R, C, 1);
            handles.push_back(cap.handle);
            auto j = store.submit_gemm(cap, 1, x0, K);
            NSE_CHECK(run_structured_job(j) == dense_oracle(m, R, C, x0, K));
            NSE_CHECK(!j->reused_preparation());
        }
        NSE_CHECK(store.prepared_cache_entries() == 4);
        const size_t saved = store.save_plan_cache(sidecar_path);
        NSE_CHECK(saved == 4);
    }

    // 2. Warm restart: reopen from journal + load_plan_cache -> 100% hot hits (4/4) & exact parity
    {
        nse::StorageService store(opt, journal_path);
        NSE_CHECK(store.prepared_cache_entries() == 0);
        const auto stats = store.load_plan_cache(sidecar_path);
        NSE_CHECK(stats.header_valid);
        NSE_CHECK(stats.loaded == 4);
        NSE_CHECK(stats.skipped_stale == 0);
        NSE_CHECK(stats.skipped_budget == 0);
        NSE_CHECK(stats.skipped_corrupt == 0);
        NSE_CHECK(store.prepared_cache_entries() == 4);

        for (size_t i = 0; i < 4; ++i) {
            auto cap = store.capability(handles[i], 1);
            auto j = store.submit_gemm(cap, 1, x1, K);
            NSE_CHECK(run_structured_job(j) == dense_oracle(mats[i], R, C, x1, K));
            NSE_CHECK(j->reused_preparation());
        }
    }

    // 3. Stale-version rejection: mutate layer 1 in journal, then load old sidecar -> 3 loaded, 1 stale skipped!
    auto mLR_mut = mLR;
    {
        nse::StorageService store(opt, journal_path);
        auto cap1 = store.capability(handles[1], 1);
        std::vector<uint8_t> p(8, 0x41u);
        std::copy(p.begin(), p.end(), mLR_mut.begin() + 32);
        cap1 = store.write(cap1, 1, 32, p);
        (void)cap1;
    }
    {
        nse::StorageService store(opt, journal_path);
        const auto stats = store.load_plan_cache(sidecar_path);
        NSE_CHECK(stats.header_valid);
        NSE_CHECK(stats.loaded == 3);
        NSE_CHECK(stats.skipped_stale == 1);
        NSE_CHECK(store.prepared_cache_entries() == 3);

        // Mutated layer 1 must NOT serve stale math; must cold-prepare updated result
        auto cap1 = store.capability(handles[1], 1);
        auto j1 = store.submit_gemm(cap1, 1, x1, K);
        NSE_CHECK(run_structured_job(j1) == dense_oracle(mLR_mut, R, C, x1, K));
        NSE_CHECK(!j1->reused_preparation());

        // Untouched layers 0, 2, 3 must still be hot hits
        for (size_t i : {size_t(0), size_t(2), size_t(3)}) {
            auto cap = store.capability(handles[i], 1);
            auto j = store.submit_gemm(cap, 1, x1, K);
            NSE_CHECK(run_structured_job(j) == dense_oracle(mats[i], R, C, x1, K));
            NSE_CHECK(j->reused_preparation());
        }
    }

    // 4. raw_crc32 mismatch rejection: fresh store with same handles & content_version=1 but DIFFERENT bytes
    {
        nse::StorageService fresh(opt);
        for (size_t i = 0; i < 4; ++i) {
            auto diff_m = make_random_bytes(size_t(R) * C, 4000u + uint32_t(i));
            (void)fresh.create_bytes(diff_m, R, C, 1);
        }
        const auto stats = fresh.load_plan_cache(sidecar_path);
        NSE_CHECK(stats.header_valid);
        NSE_CHECK(stats.loaded == 0);
        NSE_CHECK(stats.skipped_stale == 4);
        NSE_CHECK(fresh.prepared_cache_entries() == 0);
    }

    // 5. Bit-flip CRC rejection (header flip & payload flip) -> fail closed
    {
        nse::StorageService store(opt, journal_path);
        auto cap0 = store.capability(handles[0], 1);
        (void)run_structured_job(store.submit_gemm(cap0, 1, x0, K));
        auto raw_blob = store.serialize_plan_cache();
        NSE_CHECK(raw_blob.size() > 64);

        // Flip header byte -> header_valid must be false, 0 loaded
        auto bad_hdr = raw_blob;
        bad_hdr[10] ^= 0x01u;
        const auto st_hdr = store.load_plan_cache_bytes(bad_hdr);
        NSE_CHECK(!st_hdr.header_valid && st_hdr.loaded == 0);

        // Flip payload byte -> header_valid must be false (payload CRC check fails closed), 0 loaded
        auto bad_pay = raw_blob;
        bad_pay[raw_blob.size() - 5] ^= 0x80u;
        const auto st_pay = store.load_plan_cache_bytes(bad_pay);
        NSE_CHECK(!st_pay.header_valid && st_pay.loaded == 0);

        // Missing file -> fail closed gracefully
        const auto st_miss = store.load_plan_cache(tmp_dir / "nonexistent.sidecar");
        NSE_CHECK(!st_miss.header_valid && st_miss.loaded == 0);
    }

    // 6. Budget enforcement on load_plan_cache
    {
        nse::StorageOptions tight_opt = opt;
        tight_opt.max_prepared_cache_bytes = 0; // disabled cache
        nse::StorageService store0(tight_opt, journal_path);
        const auto st0 = store0.load_plan_cache(sidecar_path);
        NSE_CHECK(st0.header_valid);
        NSE_CHECK(st0.loaded == 0);
        NSE_CHECK(st0.skipped_budget == 3); // 3 non-stale entries skipped by budget
        NSE_CHECK(store0.prepared_cache_entries() == 0);
        NSE_CHECK(store0.prepared_cache_bytes() == 0);
    }
    {
        // Budget that fits only ~1-2 entries
        nse::StorageOptions small_opt = opt;
        small_opt.max_prepared_cache_bytes = 20000;
        nse::StorageService store_small(small_opt, journal_path);
        const auto st_sm = store_small.load_plan_cache(sidecar_path);
        NSE_CHECK(st_sm.header_valid);
        NSE_CHECK(store_small.prepared_cache_bytes() <= small_opt.max_prepared_cache_bytes);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "H8b persistent plan-sidecar (warm restart, stale/CRC rejection, budget) PASS\n";
}

} // namespace

int main() {
    try {
        test_h8a_matrix_incremental_patching();
        test_h8a_storage_incremental_patching();
        test_h8b_plan_sidecar();
        std::cout << "incremental_delta_sidecar PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "incremental_delta_sidecar FAIL: " << e.what() << '\n';
        return 1;
    }
}
