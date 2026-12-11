#include "nse/storage.h"
#include "nse/structured_compute.h"
#include <algorithm>
#include <cstdint>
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

std::vector<uint8_t> make_bf16_like(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            const bool nz = (rng() % 20) == 0;
            a[size_t(r) * cols + 2 * e] = nz ? uint8_t(1 + (rng() % 63)) : 0;
            a[size_t(r) * cols + 2 * e + 1] = (rng() % 40 == 0) ? 0x40u : 0x3Fu;
        }
    }
    return a;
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

// H7a Test 1: ExactLowRankMatrix across ranks 1..8 (clean + outliers) and rectangular/odd shapes
void test_h7a_ranks_shapes_and_outliers() {
    // 1. Clean exact low-rank matrices for ranks 1..8 on 96x96
    for (uint32_t rank = 1; rank <= 8; ++rank) {
        const uint32_t M = 96, N = 96, K = 7;
        const int bound = (rank <= 4) ? 2 : 1;
        auto a = make_exact_lowrank(M, N, rank, bound, 1000u + rank);
        auto x = make_random_bytes(size_t(N) * K, 2000u + rank);
        const auto ref = dense_oracle(a, M, N, x, K);

        nse::ExactLowRankMatrix lr;
        NSE_CHECK(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 8));
        NSE_CHECK(lr.rank() <= rank);
        NSE_CHECK(lr.nnz_residual() == 0);
        NSE_CHECK(lr.reconstruct() == a);
        NSE_CHECK(lr.gemm(x.data(), K) == ref);

        auto blob = lr.serialize();
        auto rt = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
        NSE_CHECK(rt.reconstruct() == a);
        NSE_CHECK(rt.gemm(x.data(), K) == ref);
    }

    // 2. Low-rank + sparse outliers across ranks 1..6 (0.5% to 2% heavy INT8 outliers)
    for (uint32_t rank = 1; rank <= 6; ++rank) {
        const uint32_t M = 128, N = 128, K = 8;
        const int bound = (rank <= 4) ? 2 : 1;
        auto a = make_exact_lowrank(M, N, rank, bound, 3000u + rank);
        std::mt19937 rng(4000u + rank);
        const size_t n_out = (rank <= 4) ? (size_t(M) * N / 100) : (size_t(M) * N / 250);
        for (size_t i = 0; i < n_out; ++i) {
            a[rng() % a.size()] ^= uint8_t(1 + (rng() % 120));
        }
        auto x = make_random_bytes(size_t(N) * K, 5000u + rank);
        const auto ref = dense_oracle(a, M, N, x, K);

        nse::ExactLowRankMatrix lr;
        NSE_CHECK(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 8));
        NSE_CHECK(lr.rank() <= rank);
        NSE_CHECK(lr.reconstruct() == a);
        NSE_CHECK(lr.gemm(x.data(), K) == ref);
        NSE_CHECK(lr.serialized_bytes() < a.size());

        auto blob = lr.serialize();
        auto rt = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
        NSE_CHECK(rt.reconstruct() == a);
        NSE_CHECK(rt.gemm(x.data(), K) == ref);
    }

    // 3. Rectangular & odd shapes (tall, wide, prime dimensions)
    struct Shape { uint32_t m, n, rank; };
    const std::vector<Shape> shapes = {
        {17, 257, 3},
        {257, 19, 3},
        {33, 66, 2},
        {129, 7, 2},
        {5, 131, 2},
        {73, 101, 4},
    };
    for (size_t idx = 0; idx < shapes.size(); ++idx) {
        const auto s = shapes[idx];
        auto a = make_exact_lowrank(s.m, s.n, s.rank, 2, 6000u + uint32_t(idx));
        // Inject 0.5% outliers when large enough
        if (s.m >= 16 && s.n >= 16) {
            std::mt19937 rng(6500u + uint32_t(idx));
            const size_t n_out = std::max<size_t>(1, a.size() / 200);
            for (size_t i = 0; i < n_out; ++i) a[rng() % a.size()] ^= uint8_t(17 + (rng() % 80));
        }
        auto x = make_random_bytes(size_t(s.n) * 5, 7000u + uint32_t(idx));
        const auto ref = dense_oracle(a, s.m, s.n, x, 5);

        nse::ExactLowRankMatrix lr;
        NSE_CHECK(nse::ExactLowRankMatrix::try_encode(a.data(), s.m, s.n, lr, 8));
        NSE_CHECK(lr.reconstruct() == a);
        NSE_CHECK(lr.gemm(x.data(), 5) == ref);

        auto blob = lr.serialize();
        auto rt = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
        NSE_CHECK(rt.reconstruct() == a);
        NSE_CHECK(rt.gemm(x.data(), 5) == ref);
    }

    // 4. BytePlane parity on odd-row BF16 & stride-4 INT32 shapes
    {
        const uint32_t M = 77, N = 130, K = 6; // odd rows, even cols (stride 2)
        auto bf16 = make_bf16_like(M, N, 8001);
        auto x = make_random_bytes(size_t(N) * K, 8002);
        const auto ref = dense_oracle(bf16, M, N, x, K);

        nse::BytePlaneMatrix bp;
        NSE_CHECK(nse::BytePlaneMatrix::try_encode(bf16.data(), M, N, bp, 8, K));
        NSE_CHECK(bp.reconstruct() == bf16);
        NSE_CHECK(bp.gemm(x.data(), K) == ref);

        auto blob = bp.serialize();
        auto rt = nse::BytePlaneMatrix::deserialize(blob.data(), blob.size());
        NSE_CHECK(rt.reconstruct() == bf16);
        NSE_CHECK(rt.gemm(x.data(), K) == ref);
    }

    // 5. Incompressible random fallback: must reject low-rank/byte-plane cleanly & route to Dense with exact parity
    {
        const uint32_t M = 128, N = 128, K = 8;
        auto rnd = make_random_bytes(size_t(M) * N, 9001);
        auto x = make_random_bytes(size_t(N) * K, 9002);
        const auto ref = dense_oracle(rnd, M, N, x, K);

        nse::ExactLowRankMatrix lr;
        NSE_CHECK(!nse::ExactLowRankMatrix::try_encode(rnd.data(), M, N, lr, 8));

        auto sd = nse::StructuredDispatch::prepare_raw(rnd, M, N, {UINT64_MAX, K, 8, true, true, true});
        NSE_CHECK(sd.route() == nse::StructuredRoute::Dense);
        NSE_CHECK(sd.gemm(x.data(), K) == ref);
    }

    std::cout << "H7a fast subsampled skeleton: ranks 1..8, outliers, odd shapes, BytePlane, random fallback PASS\n";
}

// H7b Test 2: Selective per-handle invalidation on write(), erase(), create(), grant(), revoke(), and CoW
void test_h7b_selective_invalidation() {
    const uint32_t R = 64, C = 64, K = 8;
    auto mA = make_exact_lowrank(R, C, 2, 2, 101);
    auto mB = make_bf16_like(R, C, 102);
    auto mC = make_exact_lowrank(R, C, 3, 2, 103);
    auto mD = make_bf16_like(R, C, 104);

    nse::StorageOptions opt;
    opt.arena_bytes = 8ull << 20;
    opt.max_logical_bytes = 8ull << 20;
    opt.max_prepared_cache_bytes = 8ull << 20;
    opt.selective_cache_invalidation = true;
    opt.incremental_plan_patching = false;

    nse::StorageService store(opt);
    auto capA = store.create_bytes(mA, R, C, 1);
    auto capB = store.create_bytes(mB, R, C, 1);
    auto capC = store.create_bytes(mC, R, C, 1);
    auto capD = store.create_bytes(mD, R, C, 1);

    auto x0 = make_random_bytes(size_t(C) * K, 200);

    // Cold populate all 4 handles and record individual charges
    auto jA0 = store.submit_gemm(capA, 1, x0, K);
    NSE_CHECK(run_structured_job(jA0) == dense_oracle(mA, R, C, x0, K));
    NSE_CHECK(!jA0->reused_preparation());
    const uint64_t chargeA = store.prepared_cache_bytes();
    NSE_CHECK(chargeA > 0 && chargeA == store.prepared_cache_charge());
    NSE_CHECK(store.prepared_cache_entries() == 1);

    auto jB0 = store.submit_gemm(capB, 1, x0, K);
    NSE_CHECK(run_structured_job(jB0) == dense_oracle(mB, R, C, x0, K));
    NSE_CHECK(!jB0->reused_preparation());
    const uint64_t chargeAB = store.prepared_cache_bytes();
    const uint64_t chargeB = chargeAB - chargeA;
    NSE_CHECK(chargeB > 0 && store.prepared_cache_entries() == 2);

    auto jC0 = store.submit_gemm(capC, 1, x0, K);
    NSE_CHECK(run_structured_job(jC0) == dense_oracle(mC, R, C, x0, K));
    const uint64_t chargeABC = store.prepared_cache_bytes();
    const uint64_t chargeC = chargeABC - chargeAB;
    NSE_CHECK(chargeC > 0 && store.prepared_cache_entries() == 3);

    auto jD0 = store.submit_gemm(capD, 1, x0, K);
    NSE_CHECK(run_structured_job(jD0) == dense_oracle(mD, R, C, x0, K));
    const uint64_t chargeABCD = store.prepared_cache_bytes();
    const uint64_t chargeD = chargeABCD - chargeABC;
    NSE_CHECK(chargeD > 0 && store.prepared_cache_entries() == 4);

    // 1. Mutate handle A via write() while pinning an old-version CoW job on A
    auto x1 = make_random_bytes(size_t(C) * K, 201);
    auto pinnedA = store.submit_gemm(capA, 1, x1, K);
    const auto old_mA = mA;
    std::vector<uint8_t> patch(32, 0x2Au);
    std::copy(patch.begin(), patch.end(), mA.begin() + 128);
    capA = store.write(capA, 1, 128, patch);

    // ONLY A must be evicted; B, C, D must remain resident with exact byte accounting!
    NSE_CHECK(store.prepared_cache_entries() == 3);
    NSE_CHECK(store.prepared_cache_bytes() == chargeB + chargeC + chargeD);

    // Untouched handles B, C, D must all be HOT cache hits (0 cold re-prepares)
    auto jB1 = store.submit_gemm(capB, 1, x1, K);
    NSE_CHECK(run_structured_job(jB1) == dense_oracle(mB, R, C, x1, K));
    NSE_CHECK(jB1->reused_preparation());

    auto jC1 = store.submit_gemm(capC, 1, x1, K);
    NSE_CHECK(run_structured_job(jC1) == dense_oracle(mC, R, C, x1, K));
    NSE_CHECK(jC1->reused_preparation());

    auto jD1 = store.submit_gemm(capD, 1, x1, K);
    NSE_CHECK(run_structured_job(jD1) == dense_oracle(mD, R, C, x1, K));
    NSE_CHECK(jD1->reused_preparation());

    // Old pinned job on A completes with old oracle and does not pollute cache
    NSE_CHECK(run_structured_job(pinnedA) == dense_oracle(old_mA, R, C, x1, K));
    NSE_CHECK(!pinnedA->reused_preparation());
    NSE_CHECK(store.prepared_cache_entries() == 3);
    NSE_CHECK(store.prepared_cache_bytes() == chargeB + chargeC + chargeD);

    // New version of A misses once, recomputes exact updated GEMM, and re-populates cache
    auto jA1 = store.submit_gemm(capA, 1, x1, K);
    NSE_CHECK(run_structured_job(jA1) == dense_oracle(mA, R, C, x1, K));
    NSE_CHECK(!jA1->reused_preparation());
    NSE_CHECK(store.prepared_cache_entries() == 4);
    const uint64_t new_chargeA = store.prepared_cache_bytes() - (chargeB + chargeC + chargeD);
    NSE_CHECK(new_chargeA > 0);

    // Immediate next call on updated A is now a hot hit
    auto x2 = make_random_bytes(size_t(C) * K, 202);
    auto jA2 = store.submit_gemm(capA, 1, x2, K);
    NSE_CHECK(run_structured_job(jA2) == dense_oracle(mA, R, C, x2, K));
    NSE_CHECK(jA2->reused_preparation());

    // 2. create_bytes(E) must NOT evict B, C, D, or A
    auto mE = make_bf16_like(R, C, 105);
    auto capE = store.create_bytes(mE, R, C, 1);
    (void)capE;
    NSE_CHECK(store.prepared_cache_entries() == 4);
    NSE_CHECK(store.prepared_cache_bytes() == new_chargeA + chargeB + chargeC + chargeD);

    // 3. grant() and revoke() on A invalidate ONLY A, keeping B, C, D hot
    auto guestA = store.grant(capA, 1, 7, nse::Compute);
    (void)guestA;
    NSE_CHECK(store.prepared_cache_entries() == 3);
    NSE_CHECK(store.prepared_cache_bytes() == chargeB + chargeC + chargeD);
    auto jA3 = store.submit_gemm(capA, 1, x2, K);
    NSE_CHECK(run_structured_job(jA3) == dense_oracle(mA, R, C, x2, K));
    NSE_CHECK(!jA3->reused_preparation());
    NSE_CHECK(store.prepared_cache_entries() == 4);

    store.revoke(capA, 1, 7);
    NSE_CHECK(store.prepared_cache_entries() == 3);
    NSE_CHECK(store.prepared_cache_bytes() == chargeB + chargeC + chargeD);

    // Re-populate A, then erase(A): must reclaim A's cache bytes accurately and keep B, C, D hot!
    auto jA4 = store.submit_gemm(capA, 1, x2, K);
    NSE_CHECK(run_structured_job(jA4) == dense_oracle(mA, R, C, x2, K));
    NSE_CHECK(store.prepared_cache_entries() == 4);
    store.erase(capA, 1);
    NSE_CHECK(store.prepared_cache_entries() == 3);
    NSE_CHECK(store.prepared_cache_bytes() == chargeB + chargeC + chargeD);

    auto jB2 = store.submit_gemm(capB, 1, x2, K);
    NSE_CHECK(run_structured_job(jB2) == dense_oracle(mB, R, C, x2, K));
    NSE_CHECK(jB2->reused_preparation());
    auto jC2 = store.submit_gemm(capC, 1, x2, K);
    NSE_CHECK(run_structured_job(jC2) == dense_oracle(mC, R, C, x2, K));
    NSE_CHECK(jC2->reused_preparation());
    auto jD2 = store.submit_gemm(capD, 1, x2, K);
    NSE_CHECK(run_structured_job(jD2) == dense_oracle(mD, R, C, x2, K));
    NSE_CHECK(jD2->reused_preparation());

    // 4. Verify baseline full-flush mode (selective_cache_invalidation = false) flushes all entries
    nse::StorageOptions flush_opt = opt;
    flush_opt.selective_cache_invalidation = false;
    nse::StorageService flush_store(flush_opt);
    auto fA = flush_store.create_bytes(mB, R, C, 1);
    auto fB = flush_store.create_bytes(mC, R, C, 1);
    NSE_CHECK(run_structured_job(flush_store.submit_gemm(fA, 1, x0, K)) == dense_oracle(mB, R, C, x0, K));
    NSE_CHECK(run_structured_job(flush_store.submit_gemm(fB, 1, x0, K)) == dense_oracle(mC, R, C, x0, K));
    NSE_CHECK(flush_store.prepared_cache_entries() == 2);
    fA = flush_store.write(fA, 1, 0, {1, 2, 3, 4});
    NSE_CHECK(flush_store.prepared_cache_entries() == 0);
    NSE_CHECK(flush_store.prepared_cache_bytes() == 0);
    auto fB_after = flush_store.submit_gemm(fB, 1, x0, K);
    NSE_CHECK(run_structured_job(fB_after) == dense_oracle(mC, R, C, x0, K));
    NSE_CHECK(!fB_after->reused_preparation());

    std::cout << "H7b selective per-handle LRU invalidation (write/erase/create/grant/revoke/CoW) PASS\n";
}

} // namespace

int main() {
    try {
        test_h7a_ranks_shapes_and_outliers();
        test_h7b_selective_invalidation();
        std::cout << "fast_skeleton_selective_lru PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fast_skeleton_selective_lru FAIL: " << e.what() << '\n';
        return 1;
    }
}
