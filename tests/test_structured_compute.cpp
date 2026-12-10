#include "nse/structured_compute.h"
#include "nse/archive.h"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

template <class F>
void expect_throw(F&& f, const char* msg) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) throw std::runtime_error(msg);
}

std::vector<int64_t> dense_oracle(const std::vector<uint8_t>& a, const std::vector<uint8_t>& x,
                                  uint32_t rows, uint32_t cols, uint32_t k_cols) {
    std::vector<int64_t> y(size_t(rows) * k_cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const int av = a[size_t(r) * cols + c];
            const int64_t ai = (av < 128) ? av : av - 256;
            for (uint32_t k = 0; k < k_cols; ++k) {
                const int xv = x[size_t(c) * k_cols + k];
                const int64_t xi = (xv < 128) ? xv : xv - 256;
                y[size_t(r) * k_cols + k] += ai * xi;
            }
        }
    }
    return y;
}

std::vector<uint8_t> make_random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = uint8_t(rng() & 0xffu);
    return out;
}

std::vector<uint8_t> make_sparse_matrix(uint32_t rows, uint32_t cols, double density, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> val_dist(-128, 127);
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        if (u01(rng) < density) {
            int v = val_dist(rng);
            if (v == 0) v = 1;
            out[i] = uint8_t(v & 0xff);
        }
    }
    return out;
}

std::vector<uint8_t> make_exact_lowrank(uint32_t rows, uint32_t cols, uint32_t rank,
                                        int u_bound, int v_bound, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> ud(-u_bound, u_bound);
    std::uniform_int_distribution<int> vd(-v_bound, v_bound);
    std::vector<int> U(size_t(rows) * rank), V(size_t(cols) * rank);
    for (auto& x : U) x = ud(rng);
    for (auto& x : V) x = vd(rng);
    std::vector<uint8_t> out(size_t(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            int acc = 0;
            for (uint32_t t = 0; t < rank; ++t) acc += U[size_t(i) * rank + t] * V[size_t(j) * rank + t];
            acc = std::clamp(acc, -128, 127);
            out[size_t(i) * cols + j] = uint8_t(acc & 0xff);
        }
    }
    return out;
}

void test_edge_cases() {
    {
        std::vector<uint8_t> a = {0x80};
        std::vector<uint8_t> x = {0x80};
        auto sp = nse::SparseCsrMatrix::encode(a.data(), 1, 1);
        check(sp.reconstruct() == a, "1x1 sparse reconstruct");
        check(sp.gemm(x.data(), 1) == dense_oracle(a, x, 1, 1, 1), "1x1 sparse gemm");
        auto sd = nse::StructuredDispatch::prepare_raw(a, 1, 1);
        check(sd.matvec(x) == dense_oracle(a, x, 1, 1, 1), "1x1 dispatch matvec");
    }
    {
        std::vector<uint8_t> a(64 * 128, 0);
        auto x = make_random_bytes(128 * 4, 11);
        auto sp = nse::SparseCsrMatrix::encode(a.data(), 64, 128);
        check(sp.nnz() == 0, "all-zero nnz");
        check(sp.reconstruct() == a, "all-zero reconstruct");
        check(sp.gemm(x.data(), 4) == dense_oracle(a, x, 64, 128, 4), "all-zero gemm");
        auto blob = sp.serialize();
        auto sp2 = nse::SparseCsrMatrix::deserialize(blob.data(), blob.size());
        check(sp2.reconstruct() == a, "all-zero roundtrip");
    }
    for (uint8_t fill : {uint8_t(0x80), uint8_t(0x7f)}) {
        std::vector<uint8_t> a(37 * 53, fill);
        auto x = make_random_bytes(53 * 5, 22 + fill);
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(), 37, 53, lr, 4), "const lowrank encode");
        check(lr.rank() == 1 && lr.nnz_residual() == 0, "const lowrank rank=1 zero residual");
        check(lr.reconstruct() == a, "const lowrank reconstruct");
        check(lr.gemm(x.data(), 5) == dense_oracle(a, x, 37, 53, 5), "const lowrank gemm");
    }
    {
        std::vector<uint8_t> a(32 * 64, 0x7f);
        a[7 * 64 + 13] = 0x80;
        auto x = make_random_bytes(64 * 8, 99);
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(), 32, 64, lr, 4), "sign-crossing lowrank");
        check(lr.reconstruct() == a, "sign-crossing reconstruct");
        check(lr.gemm(x.data(), 8) == dense_oracle(a, x, 32, 64, 8), "sign-crossing gemm");
        auto blob = lr.serialize();
        auto lr2 = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
        check(lr2.reconstruct() == a, "sign-crossing roundtrip reconstruct");
        check(lr2.gemm(x.data(), 8) == dense_oracle(a, x, 32, 64, 8), "sign-crossing roundtrip gemm");
    }
}

void test_non_unimodular_exact_skeleton() {
    const uint32_t M = 64, N = 96, R = 3;
    std::mt19937 rng(20261210);
    std::uniform_int_distribution<int> ud(-3, 3), vd(-3, 3);
    std::vector<int> U(M * R), V(N * R);
    for (auto& u : U) u = ud(rng) * 2;
    for (auto& v : V) v = vd(rng);
    U[0] = 2; U[1] = 0; U[2] = 0;
    U[3] = 0; U[4] = 4; U[5] = 0;
    U[6] = 0; U[7] = 0; U[8] = 6;
    V[0] = 3; V[1] = 0; V[2] = 0;
    V[3] = 0; V[4] = 5; V[5] = 0;
    V[6] = 0; V[7] = 0; V[8] = 7;

    std::vector<uint8_t> a(M * N);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            int acc = 0;
            for (uint32_t t = 0; t < R; ++t) acc += U[i * R + t] * V[j * R + t];
            check(acc >= -128 && acc <= 127, "fixture must not clip");
            a[i * N + j] = uint8_t(acc & 0xff);
        }
    }

    nse::ExactLowRankMatrix lr;
    check(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 6), "non-unimodular skeleton encode");
    check(lr.rank() <= R, "non-unimodular rank bound");
    check(lr.nnz_residual() == 0, "non-unimodular exact zero residual");
    check(lr.reconstruct() == a, "non-unimodular reconstruct");
    check(lr.serialized_bytes() < a.size() / 4, "non-unimodular compression > 4x");

    auto blob = lr.serialize();
    auto lr2 = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
    check(lr2.reconstruct() == a, "non-unimodular roundtrip reconstruct");
    for (uint32_t k : {1u, 4u, 16u}) {
        auto x = make_random_bytes(N * k, 500 + k);
        nse::StructuredGemmStats st{};
        auto y = lr2.gemm(x.data(), k, &st);
        check(y == dense_oracle(a, x, M, N, k), "non-unimodular gemm exact");
        check(st.effective_macs() < st.dense_macs / 5, "non-unimodular MAC reduction");
    }
}

void test_lowrank_plus_sparse_outliers() {
    const uint32_t M = 128, N = 128, R = 4;
    auto a = make_exact_lowrank(M, N, R, 3, 3, 777);
    std::mt19937 rng(888);
    std::uniform_int_distribution<uint32_t> pos(0, M * N - 1);
    std::uniform_int_distribution<int> val(-128, 127);
    const size_t n_out = (M * N) / 50;
    for (size_t i = 0; i < n_out; ++i) a[pos(rng)] = uint8_t(val(rng) & 0xff);

    nse::ExactLowRankMatrix lr;
    check(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 6), "lowrank+outliers encode");
    check(lr.reconstruct() == a, "lowrank+outliers reconstruct");
    check(lr.serialized_bytes() < a.size(), "lowrank+outliers smaller than raw");

    auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 16, 6, true, true});
    check(sd.route() == nse::StructuredRoute::ExactLowRank, "dispatch selects ExactLowRank on lowrank+outliers");
    auto x = make_random_bytes(N * 16, 999);
    nse::StructuredGemmStats st{};
    auto y = sd.gemm(x.data(), 16, &st);
    check(y == dense_oracle(a, x, M, N, 16), "lowrank+outliers dispatch gemm exact");
    check(st.effective_macs() < st.dense_macs / 3, "lowrank+outliers MAC reduction");
}

void test_dispatch_routing_and_budgets() {
    {
        const uint32_t M = 128, N = 128;
        auto a = make_sparse_matrix(M, N, 0.04, 101);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 8, 6, true, true});
        check(sd.route() == nse::StructuredRoute::SparseCSR, "96% sparse selects SparseCSR");
        auto x = make_random_bytes(N * 8, 102);
        check(sd.gemm(x.data(), 8) == dense_oracle(a, x, M, N, 8), "sparse dispatch exact");

        const uint64_t tight_budget = sd.working_bytes();
        auto sd_tight = nse::StructuredDispatch::prepare_raw(a, M, N, {tight_budget, 8, 6, true, true});
        check(sd_tight.route() == nse::StructuredRoute::SparseCSR, "tight budget admits SparseCSR");
        expect_throw([&] {
            (void)nse::StructuredDispatch::prepare_raw(a, M, N, {tight_budget - 1, 8, 6, true, true});
        }, "budget below minimum throws length_error");
    }
    {
        const uint32_t M = 64, N = 128;
        auto a = make_random_bytes(M * N, 303);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 4, 6, true, true});
        check(sd.route() == nse::StructuredRoute::Dense, "random selects Dense fallback");
        auto x = make_random_bytes(N * 4, 304);
        check(sd.gemm(x.data(), 4) == dense_oracle(a, x, M, N, 4), "random dense fallback exact");
    }
    {
        const uint32_t M = 64, N = 128;
        auto base = make_random_bytes(4 * N, 404);
        std::vector<uint8_t> a(M * N);
        for (uint32_t r = 0; r < M; ++r) {
            std::copy_n(base.data() + (r % 4) * N, N, a.data() + r * N);
        }
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 4, 6, true, true});
        check(sd.route() == nse::StructuredRoute::Dictionary, "repeated rows selects Dictionary");
        auto x = make_random_bytes(N * 4, 405);
        check(sd.gemm(x.data(), 4) == dense_oracle(a, x, M, N, 4), "dict dispatch exact");
    }
}

void test_serialization_and_corruption() {
    auto sp_data = make_sparse_matrix(32, 48, 0.1, 601);
    auto sp = nse::SparseCsrMatrix::encode(sp_data.data(), 32, 48);
    auto sp_blob = sp.serialize();

    for (size_t cut = 0; cut < sp_blob.size(); ++cut) {
        expect_throw([&] {
            (void)nse::SparseCsrMatrix::deserialize(sp_blob.data(), cut);
        }, "truncated sparse blob must throw");
    }
    for (size_t pos = 0; pos < sp_blob.size(); pos += 7) {
        auto bad = sp_blob;
        bad[pos] ^= 0x01u;
        expect_throw([&] {
            (void)nse::SparseCsrMatrix::deserialize(bad.data(), bad.size());
        }, "bit-flipped sparse blob must throw");
    }

    auto lr_data = make_exact_lowrank(32, 48, 3, 2, 2, 602);
    lr_data[5] ^= 0x55;
    nse::ExactLowRankMatrix lr;
    check(nse::ExactLowRankMatrix::try_encode(lr_data.data(), 32, 48, lr, 4), "corrupt fixture encode");
    auto lr_blob = lr.serialize();
    for (size_t cut = 0; cut < lr_blob.size(); cut += 11) {
        expect_throw([&] {
            (void)nse::ExactLowRankMatrix::deserialize(lr_blob.data(), cut);
        }, "truncated lowrank blob must throw");
    }
    for (size_t pos = 0; pos < lr_blob.size(); pos += 13) {
        auto bad = lr_blob;
        bad[pos] ^= 0x80u;
        expect_throw([&] {
            (void)nse::ExactLowRankMatrix::deserialize(bad.data(), bad.size());
        }, "bit-flipped lowrank blob must throw");
    }
    expect_throw([&] {
        (void)nse::ExactLowRankMatrix::deserialize(sp_blob.data(), sp_blob.size());
    }, "lowrank deserializer must reject sparse blob");
    expect_throw([&] {
        (void)nse::SparseCsrMatrix::deserialize(lr_blob.data(), lr_blob.size());
    }, "sparse deserializer must reject lowrank blob");
}

void test_256_randomized_property_suite() {
    std::mt19937 rng(20261210u);
    for (int t = 0; t < 256; ++t) {
        const uint32_t rows = 1 + (rng() % 48);
        const uint32_t cols = 1 + (rng() % 64);
        const uint32_t k_cols = 1 + (rng() % 8);
        const int kind = t % 4;
        std::vector<uint8_t> a;
        if (kind == 0) {
            a = make_sparse_matrix(rows, cols, 0.05 + 0.05 * (t % 3), 1000u + t);
        } else if (kind == 1) {
            const uint32_t r = 1 + (rng() % std::min<uint32_t>({4u, rows, cols}));
            a = make_exact_lowrank(rows, cols, r, 3, 3, 2000u + t);
        } else if (kind == 2) {
            const uint32_t r = 1 + (rng() % std::min<uint32_t>({3u, rows, cols}));
            a = make_exact_lowrank(rows, cols, r, 3, 3, 3000u + t);
            const size_t n_out = std::max<size_t>(1, (size_t(rows) * cols) / 40);
            for (size_t i = 0; i < n_out; ++i) a[rng() % a.size()] = uint8_t(rng() & 0xffu);
        } else {
            a = make_random_bytes(size_t(rows) * cols, 4000u + t);
        }
        auto x = make_random_bytes(size_t(cols) * k_cols, 5000u + t);
        const auto ref = dense_oracle(a, x, rows, cols, k_cols);

        auto sp = nse::SparseCsrMatrix::encode(a.data(), rows, cols);
        auto sp_rt = nse::SparseCsrMatrix::deserialize(sp.serialize().data(), sp.serialize().size());
        check(sp_rt.reconstruct() == a, "prop sparse reconstruct");
        check(sp_rt.gemm(x.data(), k_cols) == ref, "prop sparse gemm");

        nse::ExactLowRankMatrix lr;
        if (nse::ExactLowRankMatrix::try_encode(a.data(), rows, cols, lr, 4)) {
            auto blob = lr.serialize();
            auto lr_rt = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
            check(lr_rt.reconstruct() == a, "prop lowrank reconstruct");
            check(lr_rt.gemm(x.data(), k_cols) == ref, "prop lowrank gemm");
        }

        auto sd = nse::StructuredDispatch::prepare_raw(a, rows, cols, {UINT64_MAX, k_cols, 4, true, true});
        check(sd.gemm(x.data(), k_cols) == ref, "prop dispatch gemm");
    }
}

void test_gpu_simulator_invariants() {
    nse::GpuGemmSimConfig low_bw; low_bw.bandwidth_B_ns = 250.0;
    nse::GpuGemmSimConfig high_bw; high_bw.bandwidth_B_ns = 2000.0;
    auto s_low = nse::simulate_structured_gemm(256, 256, 16, 1310, 4966, 4, 0, 2112, low_bw);
    auto s_high = nse::simulate_structured_gemm(256, 256, 16, 1310, 4966, 4, 0, 2112, high_bw);
    check(s_low.is_hypothetical && s_high.is_hypothetical, "sim marked hypothetical");
    check(s_low.dense.memory_ns > s_high.dense.memory_ns, "higher HBM BW reduces memory_ns");
    check(s_low.lowrank.hbm_traffic_bytes < s_low.dense.hbm_traffic_bytes, "lowrank reduces HBM traffic");
    check(s_low.sparse.hbm_traffic_bytes < s_low.dense.hbm_traffic_bytes, "sparse reduces HBM traffic");
}

} // namespace

int main() {
    try {
        test_edge_cases();
        test_non_unimodular_exact_skeleton();
        test_lowrank_plus_sparse_outliers();
        test_dispatch_routing_and_budgets();
        test_serialization_and_corruption();
        test_256_randomized_property_suite();
        test_gpu_simulator_invariants();
        std::cout << "structured compute tests: all edge, skeleton, outlier, corruption, and 256 randomized property checks PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "structured compute test FAIL: " << e.what() << '\n';
        return 1;
    }
}
