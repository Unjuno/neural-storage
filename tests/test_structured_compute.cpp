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

// Independent naive exact dense oracle: INT8 x INT8 -> INT64, row-major X (N x K)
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

// Build exact rank-r integer matrix A = U * V^T with values staying strictly in [-128, 127].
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
    // 1x1 extreme negative (-128 * -128 = +16384)
    {
        std::vector<uint8_t> a = {0x80}; // -128
        std::vector<uint8_t> x = {0x80}; // -128
        auto sp = nse::SparseCsrMatrix::encode(a.data(), 1, 1);
        check(sp.reconstruct() == a, "1x1 sparse reconstruct");
        check(sp.gemm(x.data(), 1) == dense_oracle(a, x, 1, 1, 1), "1x1 sparse gemm");
        auto sd = nse::StructuredDispatch::prepare_raw(a, 1, 1);
        check(sd.matvec(x) == dense_oracle(a, x, 1, 1, 1), "1x1 dispatch matvec");
    }
    // All zeros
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
    // All -128 and all +127 (rank-1 constant matrices)
    for (uint8_t fill : {uint8_t(0x80), uint8_t(0x7f)}) {
        std::vector<uint8_t> a(37 * 53, fill);
        auto x = make_random_bytes(53 * 5, 22 + fill);
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(), 37, 53, lr, 4), "const lowrank encode");
        check(lr.rank() == 1 && lr.nnz_residual() == 0, "const lowrank rank=1 zero residual");
        check(lr.reconstruct() == a, "const lowrank reconstruct");
        check(lr.gemm(x.data(), 5) == dense_oracle(a, x, 37, 53, 5), "const lowrank gemm");
    }
    // Sign-bit crossing outlier: rank-1 +127 with a single -128 outlier (R = -255!)
    {
        std::vector<uint8_t> a(32 * 64, 0x7f); // +127
        a[7 * 64 + 13] = 0x80; // -128 -> delta = -255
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
    // Construct an exact rank-2 matrix whose pivot core has det != +/-1 (e.g., det = 6 or 10)
    // U has entries in {-6..6}, V has entries in {-5..5}, ensuring no clipping in [-128, 127].
    const uint32_t M = 64, N = 96, R = 3;
    std::mt19937 rng(20261210);
    std::uniform_int_distribution<int> ud(-3, 3), vd(-3, 3);
    std::vector<int> U(M * R), V(N * R);
    for (auto& u : U) u = ud(rng) * 2; // even entries force non-unit core determinants!
    for (auto& v : V) v = vd(rng);
    // Guarantee full rank-3 with non-unimodular core on first 3 rows/cols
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
    // Inject 2% sparse outliers across full INT8 range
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
    // 1. 96% sparse matrix -> SparseCSR wins
    {
        const uint32_t M = 128, N = 128;
        auto a = make_sparse_matrix(M, N, 0.04, 101);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 8, 6, true, true});
        check(sd.route() == nse::StructuredRoute::SparseCSR, "96% sparse selects SparseCSR");
        auto x = make_random_bytes(N * 8, 102);
        check(sd.gemm(x.data(), 8) == dense_oracle(a, x, M, N, 8), "sparse dispatch exact");

        // Tight budget that rejects Dense (16384 + IO) but admits SparseCSR
        const uint64_t tight_budget = sd.working_bytes();
        auto sd_tight = nse::StructuredDispatch::prepare_raw(a, M, N, {tight_budget, 8, 6, true, true});
        check(sd_tight.route() == nse::StructuredRoute::SparseCSR, "tight budget admits SparseCSR");
        expect_throw([&] {
            (void)nse::StructuredDispatch::prepare_raw(a, M, N, {tight_budget - 1, 8, 6, true, true});
        }, "budget below minimum throws length_error");
    }
    // 2. Uniform random incompressible matrix -> Dense fallback (negative control)
    {
        const uint32_t M = 64, N = 128;
        auto a = make_random_bytes(M * N, 303);
        auto sd = nse::StructuredDispatch::prepare_raw(a, M, N, {UINT64_MAX, 4, 6, true, true});
        check(sd.route() == nse::StructuredRoute::Dense, "random selects Dense fallback");
        auto x = make_random_bytes(N * 4, 304);
        check(sd.gemm(x.data(), 4) == dense_oracle(a, x, M, N, 4), "random dense fallback exact");
    }
    // 3. Repeated rows -> Dictionary wins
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

    // Truncation at every byte up to full size - 1
    for (size_t cut = 0; cut < sp_blob.size(); ++cut) {
        expect_throw([&] {
            (void)nse::SparseCsrMatrix::deserialize(sp_blob.data(), cut);
        }, "truncated sparse blob must throw");
    }
    // Single-bit flip at sampled positions across header and payload
    for (size_t pos = 0; pos < sp_blob.size(); pos += 7) {
        auto bad = sp_blob;
        bad[pos] ^= 0x01u;
        expect_throw([&] {
            (void)nse::SparseCsrMatrix::deserialize(bad.data(), bad.size());
        }, "bit-flipped sparse blob must throw");
    }

    // Same for ExactLowRank
    auto lr_data = make_exact_lowrank(32, 48, 3, 2, 2, 602);
    lr_data[5] ^= 0x55; // force non-empty residual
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
    // Cross-kind rejection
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

        // Check SparseCSR roundtrip + GEMM
        auto sp = nse::SparseCsrMatrix::encode(a.data(), rows, cols);
        auto sp_rt = nse::SparseCsrMatrix::deserialize(sp.serialize().data(), sp.serialize().size());
        check(sp_rt.reconstruct() == a, "prop sparse reconstruct");
        check(sp_rt.gemm(x.data(), k_cols) == ref, "prop sparse gemm");

        // Check ExactLowRank roundtrip + GEMM whenever it succeeds
        nse::ExactLowRankMatrix lr;
        if (nse::ExactLowRankMatrix::try_encode(a.data(), rows, cols, lr, 4)) {
            auto blob = lr.serialize();
            auto lr_rt = nse::ExactLowRankMatrix::deserialize(blob.data(), blob.size());
            check(lr_rt.reconstruct() == a, "prop lowrank reconstruct");
            check(lr_rt.gemm(x.data(), k_cols) == ref, "prop lowrank gemm");
        }

        // Check unified StructuredDispatch
        auto sd = nse::StructuredDispatch::prepare_raw(a, rows, cols, {UINT64_MAX, k_cols, 4, true, true});
        check(sd.gemm(x.data(), k_cols) == ref, "prop dispatch gemm");
    }
}


void test_resident_budget_and_runtime_batch_enforcement() {
    // 128x128 identity matrix prepared at K=1 with exact working_bytes budget:
    // Verify resident_bytes() is accounted for (col_idx is 4B in RAM, not 2B wire width)
    // and that gemm() rejects K=100 exceeding max_working_bytes before allocating.
    const uint32_t N = 128;
    std::vector<uint8_t> eye(size_t(N) * N, 0);
    for (uint32_t i = 0; i < N; ++i) eye[size_t(i) * N + i] = 1;

    auto sp = nse::SparseCsrMatrix::encode(eye.data(), N, N);
    // Resident arrays: (129*4) + (128*4) + 128 = 1156 B vs serialized payload: (129*4)+(128*2)+128 = 900 B (+64 hdr = 964 B)
    check(sp.resident_bytes() > sp.serialized_bytes(), "CSR resident_bytes reflects 4B col_idx");

    auto sd_unbounded = nse::StructuredDispatch::prepare_raw(eye, N, N, {UINT64_MAX, 1, 4, true, true, true});
    check(sd_unbounded.route() == nse::StructuredRoute::SparseCSR, "identity selects SparseCSR");
    const uint64_t exact_ws = sd_unbounded.working_bytes();
    check(exact_ws == sd_unbounded.runtime_working_bytes(1), "prepare working_bytes matches runtime_working_bytes(1)");
    check(exact_ws >= sp.resident_bytes() + N + N * sizeof(int64_t), "working_bytes includes full resident arrays + I/O");

    // Preparing with budget = exact_ws - 1 must fail for SparseCSR (and Dense is even larger)
    bool threw_prep = false;
    try {
        (void)nse::StructuredDispatch::prepare_raw(eye, N, N, {exact_ws - 1, 1, 4, false, true, false});
    } catch (const std::length_error&) {
        threw_prep = true;
    }
    check(threw_prep, "prepare rejects budget smaller than actual resident working set");

    // Preparing with exact_ws succeeds for K=1, then gemm with K=100 must throw std::length_error
    auto sd_tight = nse::StructuredDispatch::prepare_raw(eye, N, N, {exact_ws, 1, 4, false, true, false});
    auto x1 = make_random_bytes(N, 701);
    check(sd_tight.gemm(x1.data(), 1) == dense_oracle(eye, x1, N, N, 1), "tight budget K=1 succeeds");

    auto x100 = make_random_bytes(size_t(N) * 100, 702);
    bool threw_runtime = false;
    try {
        (void)sd_tight.gemm(x100.data(), 100);
    } catch (const std::length_error&) {
        threw_runtime = true;
    }
    check(threw_runtime, "gemm rejects runtime batch K=100 exceeding max_working_bytes");
}

void test_byte_plane_bf16_and_int32_and_corruption() {
    // 1. Stride-2 BF16-like matrix: constant exponent 0x3f + rank-2/1% outlier mantissa
    const uint32_t M = 64, N = 64;
    auto mant = make_exact_lowrank(M, N / 2, 2, 3, 3, 801);
    mant[7] = uint8_t(int8_t(-120));
    mant[511] = uint8_t(int8_t(125));
    std::vector<uint8_t> bf16(size_t(M) * N);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N / 2; ++j) {
            bf16[size_t(i) * N + 2 * j] = 0x3f;
            bf16[size_t(i) * N + 2 * j + 1] = mant[size_t(i) * (N / 2) + j];
        }
    }

    nse::BytePlaneMatrix bp;
    check(nse::BytePlaneMatrix::try_encode(bf16.data(), M, N, bp, 4, 8), "BF16 BytePlane encodes");
    check(bp.stride() == 2, "BF16 selects stride 2");
    check(bp.plane_codec(0) == nse::BytePlaneCodec::Constant, "BF16 plane 0 is Constant");
    check(bp.plane_codec(1) == nse::BytePlaneCodec::ExactLowRank, "BF16 plane 1 is ExactLowRank");
    check(bp.reconstruct() == bf16, "BF16 BytePlane lossless reconstruct");
    check(bp.serialized_bytes() < bf16.size() / 4, "BF16 BytePlane achieves >4x compression");

    auto blob = bp.serialize();
    auto bp_rt = nse::BytePlaneMatrix::deserialize(blob.data(), blob.size());
    check(bp_rt.reconstruct() == bf16, "BF16 BytePlane deserialize reconstruct");

    for (uint32_t K : {1u, 16u}) {
        auto x = make_random_bytes(size_t(N) * K, 810u + K);
        const auto ref = dense_oracle(bf16, x, M, N, K);
        nse::StructuredGemmStats st{};
        check(bp_rt.gemm(x.data(), K, &st) == ref, "BF16 BytePlane exact GEMM");
        check(st.effective_macs() * 5 < st.dense_macs, "BF16 BytePlane reduces MACs >5x");

        auto sd = nse::StructuredDispatch::prepare_raw(bf16, M, N, {UINT64_MAX, K, 4, true, true, true});
        check(sd.route() == nse::StructuredRoute::BytePlane, "StructuredDispatch selects BytePlane on BF16");
        check(sd.gemm(x.data(), K) == ref, "StructuredDispatch BytePlane exact GEMM");
    }

    // 2. Stride-4 INT32-like matrix: planes 0,1 = Constant(0), plane 2 = Sparse, plane 3 = Dense
    std::mt19937 rng(820);
    std::vector<uint8_t> i32(size_t(M) * N, 0);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N / 4; ++j) {
            if ((rng() % 20) == 0) i32[size_t(i) * N + 4 * j + 2] = uint8_t(1 + (rng() % 10));
            i32[size_t(i) * N + 4 * j + 3] = uint8_t(rng() & 0xffu);
        }
    }
    nse::BytePlaneMatrix bp4;
    check(nse::BytePlaneMatrix::try_encode(i32.data(), M, N, bp4, 4, 4), "INT32 BytePlane encodes");
    check(bp4.stride() == 4, "INT32 selects stride 4");
    auto bp4_rt = nse::BytePlaneMatrix::deserialize(bp4.serialize().data(), bp4.serialize().size());
    check(bp4_rt.reconstruct() == i32, "INT32 BytePlane reconstruct");
    auto x4 = make_random_bytes(size_t(N) * 8, 821);
    check(bp4_rt.gemm(x4.data(), 8) == dense_oracle(i32, x4, M, N, 8), "INT32 BytePlane exact GEMM");

    // 3. Corruption rejection on BytePlane blob (truncation + bit flips + cross-kind)
    for (size_t trunc : {size_t(0), size_t(63), size_t(64), size_t(95), blob.size() - 1}) {
        bool threw = false;
        try { (void)nse::BytePlaneMatrix::deserialize(blob.data(), trunc); }
        catch (const std::exception&) { threw = true; }
        check(threw, "BytePlane rejects truncated blob");
    }
    for (size_t pos : {size_t(0), size_t(6), size_t(64), size_t(75), blob.size() - 1}) {
        auto bad = blob;
        bad[pos] ^= 0x40u;
        bool threw = false;
        try { (void)nse::BytePlaneMatrix::deserialize(bad.data(), bad.size()); }
        catch (const std::exception&) { threw = true; }
        check(threw, "BytePlane rejects bit-flipped blob");
    }
    bool wrong_kind = false;
    try { (void)nse::SparseCsrMatrix::deserialize(blob.data(), blob.size()); }
    catch (const std::exception&) { wrong_kind = true; }
    check(wrong_kind, "SparseCSR rejects BytePlane blob");
}

void test_adversarial_grid_outliers_h8b() {
    // H8b: 256x256 exact rank-4 matrix where ALL 48 primary strided rows S_r[a] = (a * 256) / 48
    // are overwritten with large random outliers. Primary 48x48 grid is 100% corrupted, while
    // the half-stride shifted grid recovers the exact rank-4 factorization losslessly.
    const uint32_t M = 256, N = 256, R = 4;
    auto base = make_exact_lowrank(M, N, R, 3, 3, 20261211);
    auto x = make_random_bytes(size_t(N) * 16, 20261212);

    // Case 1: All 48 primary strided rows corrupted (18.75% of matrix)
    {
        auto a = base;
        std::mt19937 rng(9001);
        std::uniform_int_distribution<int> big_out(-128, 127);
        for (uint32_t idx = 0; idx < 48; ++idx) {
            const uint32_t r = uint32_t((uint64_t(idx) * M) / 48u);
            for (uint32_t c = 0; c < N; ++c) {
                int v = big_out(rng);
                if (v == 0) v = 127;
                a[size_t(r) * N + c] = uint8_t(v & 0xff);
            }
        }
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 6), "H8b adversarial rows encode");
        check(lr.rank() <= R, "H8b adversarial rows rank <= 4");
        check(lr.reconstruct() == a, "H8b adversarial rows bit-exact reconstruct");
        check(lr.gemm(x.data(), 16) == dense_oracle(a, x, M, N, 16), "H8b adversarial rows exact GEMM");
    }

    // Case 2: Both all 48 primary strided rows AND all 48 primary strided cols corrupted (34% of matrix)
    {
        auto a = base;
        std::mt19937 rng(9002);
        std::uniform_int_distribution<int> big_out(-128, 127);
        for (uint32_t idx = 0; idx < 48; ++idx) {
            const uint32_t r = uint32_t((uint64_t(idx) * M) / 48u);
            const uint32_t c = uint32_t((uint64_t(idx) * N) / 48u);
            for (uint32_t j = 0; j < N; ++j) a[size_t(r) * N + j] = uint8_t(big_out(rng) & 0xff);
            for (uint32_t i = 0; i < M; ++i) a[size_t(i) * N + c] = uint8_t(big_out(rng) & 0xff);
        }
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(), M, N, lr, 6), "H8b adversarial rows+cols encode");
        check(lr.rank() <= R, "H8b adversarial rows+cols rank <= 4");
        check(lr.reconstruct() == a, "H8b adversarial rows+cols bit-exact reconstruct");
        check(lr.gemm(x.data(), 16) == dense_oracle(a, x, M, N, 16), "H8b adversarial rows+cols exact GEMM");
    }
}

void test_byte_plane_zero_copy_constant_multi_k_h8c() {
    const uint32_t M = 64, N = 64;
    const std::vector<uint32_t> ks = {1u, 16u, 64u, 73u};

    // 1. Stride-2 Constant + Dense
    {
        auto rnd = make_random_bytes(size_t(M) * (N / 2), 9101);
        std::vector<uint8_t> a(size_t(M) * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N / 2; ++j) {
                a[size_t(i) * N + 2 * j] = 0x3f;
                a[size_t(i) * N + 2 * j + 1] = rnd[size_t(i) * (N / 2) + j];
            }
        }
        nse::BytePlaneMatrix bp;
        check(nse::BytePlaneMatrix::try_encode(a.data(), M, N, bp, 4, 16), "H8c S2 Const+Dense encode");
        check(bp.stride() == 2, "H8c S2 Const+Dense stride 2");
        check(bp.plane_codec(0) == nse::BytePlaneCodec::Constant, "H8c S2 plane 0 Constant");
        check(bp.plane_codec(1) == nse::BytePlaneCodec::Dense, "H8c S2 plane 1 Dense");
        for (uint32_t K : ks) {
            auto x = make_random_bytes(size_t(N) * K, 9110u + K);
            check(bp.gemm(x.data(), K) == dense_oracle(a, x, M, N, K), "H8c S2 Const+Dense exact GEMM");
        }
    }

    // 2. Stride-2 All-Constant (non-zero constants -> 0 heap scratch for K <= 64)
    {
        std::vector<uint8_t> a(size_t(M) * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N / 2; ++j) {
                a[size_t(i) * N + 2 * j] = 0x3f;     // +63
                a[size_t(i) * N + 2 * j + 1] = 0xd6; // -42
            }
        }
        nse::BytePlaneMatrix bp;
        check(nse::BytePlaneMatrix::try_encode(a.data(), M, N, bp, 4, 16), "H8c S2 All-Const encode");
        check(bp.stride() == 2, "H8c S2 All-Const stride 2");
        check(bp.plane_codec(0) == nse::BytePlaneCodec::Constant &&
              bp.plane_codec(1) == nse::BytePlaneCodec::Constant, "H8c S2 All-Const codecs");
        check(bp.scratch_bytes(16) == 0, "H8c All-Const K=16 zero heap scratch");
        check(bp.scratch_bytes(64) == 0, "H8c All-Const K=64 zero heap scratch");
        check(bp.scratch_bytes(73) == 73u * sizeof(int64_t), "H8c All-Const K=73 heap fallback scratch");
        for (uint32_t K : ks) {
            auto x = make_random_bytes(size_t(N) * K, 9120u + K);
            check(bp.gemm(x.data(), K) == dense_oracle(a, x, M, N, K), "H8c S2 All-Const exact GEMM");
        }
    }

    // 3. Stride-4 Constant + SparseCSR
    {
        auto sp = make_sparse_matrix(M, N / 4, 0.08, 9130);
        std::vector<uint8_t> a(size_t(M) * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N / 4; ++j) {
                a[size_t(i) * N + 4 * j + 0] = 0x00; // Constant(0)
                a[size_t(i) * N + 4 * j + 1] = 0x7f; // Constant(+127)
                a[size_t(i) * N + 4 * j + 2] = sp[size_t(i) * (N / 4) + j];
                a[size_t(i) * N + 4 * j + 3] = 0x80; // Constant(-128)
            }
        }
        nse::BytePlaneMatrix bp;
        check(nse::BytePlaneMatrix::try_encode(a.data(), M, N, bp, 4, 16), "H8c S4 Const+Sparse encode");
        check(bp.stride() == 4, "H8c S4 Const+Sparse stride 4");
        check(bp.plane_codec(0) == nse::BytePlaneCodec::Constant &&
              bp.plane_codec(1) == nse::BytePlaneCodec::Constant &&
              bp.plane_codec(2) == nse::BytePlaneCodec::SparseCSR &&
              bp.plane_codec(3) == nse::BytePlaneCodec::Constant, "H8c S4 Const+Sparse codecs");
        for (uint32_t K : ks) {
            auto x = make_random_bytes(size_t(N) * K, 9140u + K);
            check(bp.gemm(x.data(), K) == dense_oracle(a, x, M, N, K), "H8c S4 Const+Sparse exact GEMM");
        }
    }

    // 4. Stride-4 Constant + Dense
    {
        auto rnd = make_random_bytes(size_t(M) * (N / 4), 9150);
        std::vector<uint8_t> a(size_t(M) * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N / 4; ++j) {
                a[size_t(i) * N + 4 * j + 0] = 0x40;
                a[size_t(i) * N + 4 * j + 1] = 0x00;
                a[size_t(i) * N + 4 * j + 2] = 0xfb; // -5
                a[size_t(i) * N + 4 * j + 3] = rnd[size_t(i) * (N / 4) + j];
            }
        }
        nse::BytePlaneMatrix bp;
        check(nse::BytePlaneMatrix::try_encode(a.data(), M, N, bp, 4, 16), "H8c S4 Const+Dense encode");
        check(bp.stride() == 4, "H8c S4 Const+Dense stride 4");
        check(bp.plane_codec(3) == nse::BytePlaneCodec::Dense, "H8c S4 plane 3 Dense");
        for (uint32_t K : ks) {
            auto x = make_random_bytes(size_t(N) * K, 9160u + K);
            check(bp.gemm(x.data(), K) == dense_oracle(a, x, M, N, K), "H8c S4 Const+Dense exact GEMM");
        }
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
        test_resident_budget_and_runtime_batch_enforcement();
        test_byte_plane_bf16_and_int32_and_corruption();
        test_adversarial_grid_outliers_h8b();
        test_byte_plane_zero_copy_constant_multi_k_h8c();
        test_gpu_simulator_invariants();
        std::cout << "structured compute tests: all edge, skeleton, outlier, corruption, and 256 randomized property checks PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "structured compute test FAIL: " << e.what() << '\n';
        return 1;
    }
}
