#include "nse/exact_lowrank.h"
#include "nse/fused_structured_cta.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#define NSE_REQUIRE(cond)                                                          \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__         \
                      << ": " << #cond << "\n";                                    \
            std::abort();                                                          \
        }                                                                          \
    } while (0)

namespace {

using nse::ExactLowRankMatrix;
using nse::FusedCtaLaunchConfig;
using nse::FusedCtaStats;
using nse::FusedLowRankCtaStats;
using nse::StructuredBlobHeader;
using nse::StructuredKind;

// Independent naive dense int64 GEMM oracle: Y = A(M x N) * X(N x K)
std::vector<int64_t> naive_dense_gemm(
    const uint8_t* a,
    uint32_t rows,
    uint32_t cols,
    const uint8_t* x,
    uint32_t k_cols) {
    std::vector<int64_t> y(size_t(rows) * k_cols, 0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const int64_t aij = nse::struct_detail::to_i8(a[size_t(i) * cols + j]);
            for (uint32_t k = 0; k < k_cols; ++k) {
                y[size_t(i) * k_cols + k] +=
                    aij * int64_t(nse::struct_detail::to_i8(x[size_t(j) * k_cols + k]));
            }
        }
    }
    return y;
}

// Deterministic xorshift64 PRNG for reproducible tests
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
    }
    int8_t range_i8(int lo, int hi) {
        const uint64_t span = uint64_t(hi - lo + 1);
        return int8_t(lo + int(next() % span));
    }
};

std::vector<uint8_t> make_random_x(uint32_t cols, uint32_t k_cols, uint64_t seed, bool extremes = false) {
    Rng rng(seed);
    std::vector<uint8_t> x(size_t(cols) * k_cols);
    for (size_t i = 0; i < x.size(); ++i) {
        if (extremes && (i % 7 == 0)) {
            x[i] = nse::struct_detail::from_i8((i % 14 == 0) ? -128 : 127);
        } else {
            x[i] = nse::struct_detail::from_i8(rng.range_i8(-128, 127));
        }
    }
    return x;
}

std::vector<int8_t> to_signed_x(const std::vector<uint8_t>& x) {
    std::vector<int8_t> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = nse::struct_detail::to_i8(x[i]);
    }
    return out;
}

// Build a clean rank-r int8 matrix A = U_small * V_small^T (exact integer rank r)
// plus optional sparse outliers.
std::vector<uint8_t> make_lowrank_matrix(
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    uint64_t seed,
    uint32_t num_outliers) {
    Rng rng(seed);
    // Keep factor magnitudes bounded so sum_{t=0}^{r-1} u*v fits cleanly in [-120, 120]
    const int bound = (rank <= 2) ? 7 : ((rank <= 4) ? 5 : 3);
    std::vector<int8_t> u(size_t(rows) * rank);
    std::vector<int8_t> v(size_t(cols) * rank);
    for (auto& e : u) e = rng.range_i8(-bound, bound);
    for (auto& e : v) e = rng.range_i8(-bound, bound);
    // Guarantee full rank by placing a clean diagonal block in the top-left r x r
    for (uint32_t a = 0; a < rank && a < rows; ++a) {
        for (uint32_t b = 0; b < rank; ++b) {
            u[size_t(a) * rank + b] = (a == b) ? int8_t(2) : int8_t(0);
        }
    }
    for (uint32_t a = 0; a < rank && a < cols; ++a) {
        for (uint32_t b = 0; b < rank; ++b) {
            v[size_t(a) * rank + b] = (a == b) ? int8_t(2) : int8_t(0);
        }
    }

    std::vector<uint8_t> a(size_t(rows) * cols, 0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            int32_t acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += int32_t(u[size_t(i) * rank + t]) * int32_t(v[size_t(j) * rank + t]);
            }
            if (acc < -120) acc = -120;
            if (acc > 120) acc = 120;
            a[size_t(i) * cols + j] = nse::struct_detail::from_i8(acc);
        }
    }
    for (uint32_t o = 0; o < num_outliers; ++o) {
        const uint32_t r = rank + uint32_t(rng.next() % (rows - rank));
        const uint32_t c = rank + uint32_t(rng.next() % (cols - rank));
        const int8_t val = (o % 2 == 0) ? int8_t(-128) : int8_t(127);
        a[size_t(r) * cols + c] = nse::struct_detail::from_i8(val);
    }
    return a;
}

// Helper to build a valid flat POD ExactLowRank ABI blob directly for targeted
// testing of u_bytes in {1,2,4}, v_bytes in {1,2}, col_u16 in {false,true},
// denominator > 1, and error injection.
std::vector<uint8_t> build_raw_exact_lowrank_blob(
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    int64_t denominator,
    uint8_t u_bytes,
    uint8_t v_bytes,
    bool col_u16,
    const std::vector<int32_t>& u,
    const std::vector<int16_t>& v,
    const std::vector<uint32_t>& res_row_ptr,
    const std::vector<uint32_t>& res_col_idx,
    const std::vector<int16_t>& res_values) {
    std::vector<uint8_t> payload;
    if (u_bytes == 1) {
        for (int32_t e : u) payload.push_back(nse::struct_detail::from_i8(e));
    } else if (u_bytes == 2) {
        for (int32_t e : u) nse::abi_detail::put_i16(payload, int16_t(e));
    } else {
        for (int32_t e : u) nse::abi_detail::put_i32(payload, e);
    }

    if (v_bytes == 1) {
        for (int16_t e : v) payload.push_back(nse::struct_detail::from_i8(e));
    } else {
        for (int16_t e : v) nse::abi_detail::put_i16(payload, e);
    }

    if (!res_values.empty()) {
        for (uint32_t rp : res_row_ptr) nse::abi_detail::put_u32(payload, rp);
        if (col_u16) {
            for (uint32_t c : res_col_idx) nse::abi_detail::put_u16(payload, uint16_t(c));
        } else {
            for (uint32_t c : res_col_idx) nse::abi_detail::put_u32(payload, c);
        }
        for (int16_t rv : res_values) nse::abi_detail::put_i16(payload, rv);
    }

    uint8_t flags = 0;
    if (col_u16) flags |= nse::kFlagColIdxU16;
    if (u_bytes == 1) flags |= nse::kFlagUInt8;
    else if (u_bytes == 2) flags |= nse::kFlagUInt16;
    if (v_bytes == 1) flags |= nse::kFlagVInt8;

    StructuredBlobHeader h{};
    h.kind = uint8_t(StructuredKind::ExactLowRank);
    h.flags = flags;
    h.rows = rows;
    h.cols = cols;
    h.rank = rank;
    h.nnz = uint32_t(res_values.size());
    h.denominator = denominator;
    h.payload_bytes = payload.size();
    h.payload_crc32 = nse::crc32(payload.data(), payload.size());

    std::vector<uint8_t> blob = nse::abi_detail::encode_header(h);
    blob.insert(blob.end(), payload.begin(), payload.end());
    return blob;
}

void verify_blob_against_oracles(
    const std::vector<uint8_t>& blob,
    const std::vector<uint8_t>& dense_a,
    const ExactLowRankMatrix& lr,
    const std::vector<uint32_t>& k_values,
    uint64_t seed_base,
    bool extremes = false) {
    const uint32_t rows = lr.rows();
    const uint32_t cols = lr.cols();
    for (uint32_t k_cols : k_values) {
        const auto x = make_random_x(cols, k_cols, seed_base + k_cols * 131ull, extremes);
        const auto y_lr = lr.gemm(x.data(), k_cols);
        const auto y_dense = naive_dense_gemm(dense_a.data(), rows, cols, x.data(), k_cols);

        std::vector<int64_t> y_cta(size_t(rows) * k_cols, 0x5555555555555555ll);
        FusedLowRankCtaStats stats{};
        nse::fused_lowrank_gemm_cta_cpu(
            blob.data(), blob.size(), x.data(), k_cols, y_cta.data(), &stats);

        const uint32_t expected_gx = (k_cols + nse::kFusedLrTileK - 1) / nse::kFusedLrTileK;
        const uint32_t expected_gy = (rows + nse::kFusedLrTileM - 1) / nse::kFusedLrTileM;
        NSE_REQUIRE(stats.grid_x == expected_gx);
        NSE_REQUIRE(stats.grid_y == expected_gy);
        NSE_REQUIRE(stats.kernel_launches == 1);
        NSE_REQUIRE(stats.inter_kernel_syncs == 0);
        NSE_REQUIRE(stats.global_z_bytes == 0);
        NSE_REQUIRE(stats.smem_bytes_per_cta == 4096);
        NSE_REQUIRE(stats.m_tiles_per_cta == 1);
        NSE_REQUIRE(stats.z_projections_computed == uint64_t(expected_gx) * uint64_t(expected_gy));

        NSE_REQUIRE(y_cta.size() == y_lr.size());
        NSE_REQUIRE(y_cta.size() == y_dense.size());
        for (size_t idx = 0; idx < y_cta.size(); ++idx) {
            if (y_cta[idx] != y_lr[idx] || y_cta[idx] != y_dense[idx]) {
                std::cerr << "MISMATCH at idx=" << idx
                          << " rows=" << rows << " cols=" << cols << " k=" << k_cols
                          << " cta=" << y_cta[idx]
                          << " lr=" << y_lr[idx]
                          << " dense=" << y_dense[idx] << "\n";
                std::abort();
            }
        }
    }
}

void verify_persistent_blob_against_oracles(
    const std::vector<uint8_t>& blob,
    const std::vector<uint8_t>& dense_a,
    const ExactLowRankMatrix& lr,
    const std::vector<uint32_t>& k_values,
    const std::vector<uint32_t>& m_tiles_list,
    uint64_t seed_base,
    bool extremes = false) {
    const uint32_t rows = lr.rows();
    const uint32_t cols = lr.cols();
    const uint32_t total_m_tiles = (rows + nse::kFusedLrTileM - 1) / nse::kFusedLrTileM;

    for (uint32_t k_cols : k_values) {
        const auto x_u8 = make_random_x(cols, k_cols, seed_base + k_cols * 131ull, extremes);
        const auto x_i8 = to_signed_x(x_u8);
        const auto y_lr = lr.gemm(x_u8.data(), k_cols);
        const auto y_dense = naive_dense_gemm(dense_a.data(), rows, cols, x_u8.data(), k_cols);

        const uint32_t expected_gx = (k_cols + nse::kFusedLrTileK - 1) / nse::kFusedLrTileK;
        uint64_t prev_z_proj = UINT64_MAX;
        uint32_t prev_gy = UINT32_MAX;

        for (uint32_t mt : m_tiles_list) {
            std::vector<int64_t> y_pers(size_t(rows) * k_cols, 0x5555555555555555ll);
            FusedCtaStats stats{};
            FusedCtaLaunchConfig cfg{mt};
            nse::fused_exact_lowrank_gemm_cta_persistent(
                blob.data(), blob.size(), x_i8.data(), k_cols, y_pers.data(), cfg, &stats);

            const uint32_t expected_gy = (total_m_tiles + mt - 1) / mt;
            const uint64_t expected_z = uint64_t(expected_gx) * uint64_t(expected_gy);

            NSE_REQUIRE(stats.grid_x == expected_gx);
            NSE_REQUIRE(stats.grid_y == expected_gy);
            NSE_REQUIRE(stats.kernel_launches == 1);
            NSE_REQUIRE(stats.inter_kernel_syncs == 0);
            NSE_REQUIRE(stats.global_z_bytes == 0);
            NSE_REQUIRE(stats.smem_bytes_per_cta == 4096);
            NSE_REQUIRE(stats.m_tiles_per_cta == mt);
            NSE_REQUIRE(stats.z_projections_computed == expected_z);

            if (prev_z_proj != UINT64_MAX) {
                if (expected_gy < prev_gy) {
                    NSE_REQUIRE(stats.z_projections_computed < prev_z_proj);
                } else {
                    NSE_REQUIRE(stats.z_projections_computed == prev_z_proj);
                }
            }
            prev_z_proj = stats.z_projections_computed;
            prev_gy = expected_gy;

            NSE_REQUIRE(y_pers.size() == y_lr.size());
            NSE_REQUIRE(y_pers.size() == y_dense.size());
            for (size_t idx = 0; idx < y_pers.size(); ++idx) {
                NSE_REQUIRE(y_pers[idx] == y_lr[idx]);
                NSE_REQUIRE(y_pers[idx] == y_dense[idx]);
            }
        }
    }
}

void test_shapes_ranks_and_k_tiles() {
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {67, 71},
        {130, 97},
        {256, 256},
    };
    const std::vector<uint32_t> ranks = {1, 2, 4, 8};
    const std::vector<uint32_t> k_vals = {1, 7, 16, 33, 64, 100};

    uint64_t seed = 1001;
    for (const auto& [rows, cols] : shapes) {
        for (uint32_t r : ranks) {
            // 1) Pure low-rank (no sparse residual)
            {
                const auto a = make_lowrank_matrix(rows, cols, r, seed++, 0);
                ExactLowRankMatrix lr;
                const bool ok = ExactLowRankMatrix::try_encode(a.data(), rows, cols, lr, r);
                NSE_REQUIRE(ok);
                NSE_REQUIRE(lr.rank() <= r);
                NSE_REQUIRE(lr.nnz_residual() == 0);
                const auto blob = lr.serialize();
                verify_blob_against_oracles(blob, a, lr, k_vals, seed++);
            }
            // 2) Low-rank + sparse outliers (residual present)
            {
                const uint32_t outliers = std::max<uint32_t>(8, (rows * cols) / 500);
                const auto a = make_lowrank_matrix(rows, cols, r, seed++, outliers);
                ExactLowRankMatrix lr;
                if (ExactLowRankMatrix::try_encode(a.data(), rows, cols, lr, r)) {
                    NSE_REQUIRE(lr.nnz_residual() > 0);
                    const auto blob = lr.serialize();
                    verify_blob_against_oracles(blob, a, lr, k_vals, seed++, /*extremes=*/true);
                } else {
                    Rng rng(seed++);
                    const int bound = (r <= 2) ? 6 : ((r <= 4) ? 4 : 2);
                    std::vector<int32_t> u(size_t(rows) * r);
                    std::vector<int16_t> v(size_t(cols) * r);
                    for (auto& e : u) e = rng.range_i8(-bound, bound);
                    for (auto& e : v) e = rng.range_i8(-bound, bound);
                    std::vector<uint32_t> rp(size_t(rows) + 1, 0);
                    std::vector<uint32_t> ci;
                    std::vector<int16_t> rv;
                    std::vector<uint8_t> dense(size_t(rows) * cols);
                    for (uint32_t i = 0; i < rows; ++i) {
                        for (uint32_t j = 0; j < cols; ++j) {
                            int32_t acc = 0;
                            for (uint32_t t = 0; t < r; ++t) {
                                acc += u[size_t(i) * r + t] * int32_t(v[size_t(j) * r + t]);
                            }
                            if ((i * 17 + j * 31) % 211 == 0) {
                                const int16_t delta = (i % 2 == 0) ? int16_t(11) : int16_t(-13);
                                ci.push_back(j);
                                rv.push_back(delta);
                                acc += delta;
                            }
                            NSE_REQUIRE(acc >= -128 && acc <= 127);
                            dense[size_t(i) * cols + j] = nse::struct_detail::from_i8(acc);
                        }
                        rp[size_t(i) + 1] = uint32_t(ci.size());
                    }
                    NSE_REQUIRE(!rv.empty());
                    const auto blob = build_raw_exact_lowrank_blob(
                        rows, cols, r, 1, 1, 1, true, u, v, rp, ci, rv);
                    lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
                    verify_blob_against_oracles(blob, dense, lr, k_vals, seed++, /*extremes=*/true);
                }
            }
        }
    }
    std::cout << "[PASS] test_shapes_ranks_and_k_tiles (67x71, 130x97, 256x256; r=1,2,4,8; K=1..100)\n";
}

void test_rational_denominator_gt_1_and_widths() {
    const uint32_t rows = 73;
    const uint32_t cols = 69;
    const uint32_t rank = 2;
    const int64_t denom = 3;
    Rng rng(424242);

    std::vector<int32_t> u(size_t(rows) * rank);
    std::vector<int16_t> v(size_t(cols) * rank);
    for (uint32_t i = 0; i < rows; ++i) {
        u[size_t(i) * rank + 0] = 3 * rng.range_i8(-4, 4) + 1;
        u[size_t(i) * rank + 1] = 3 * rng.range_i8(-4, 4) - 1;
    }
    for (uint32_t j = 0; j < cols; ++j) {
        v[size_t(j) * rank + 0] = int16_t(3 * rng.range_i8(-4, 4) + 1);
        v[size_t(j) * rank + 1] = int16_t(3 * rng.range_i8(-4, 4) + 1);
    }

    std::vector<uint32_t> res_row_ptr(size_t(rows) + 1, 0);
    std::vector<uint32_t> res_col_idx;
    std::vector<int16_t> res_values;
    std::vector<uint8_t> dense_a(size_t(rows) * cols, 0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const int64_t prod =
                int64_t(u[size_t(i) * rank + 0]) * int64_t(v[size_t(j) * rank + 0]) +
                int64_t(u[size_t(i) * rank + 1]) * int64_t(v[size_t(j) * rank + 1]);
            NSE_REQUIRE((prod % denom) == 0);
            int64_t val = prod / denom;
            NSE_REQUIRE(val >= -120 && val <= 120);
            if ((i * 7 + j * 13) % 97 == 0) {
                const int16_t rval = (i % 2 == 0) ? int16_t(5) : int16_t(-7);
                res_col_idx.push_back(j);
                res_values.push_back(rval);
                val += rval;
            }
            dense_a[size_t(i) * cols + j] = nse::struct_detail::from_i8(int32_t(val));
        }
        res_row_ptr[size_t(i) + 1] = uint32_t(res_col_idx.size());
    }

    const std::vector<uint32_t> k_vals = {1, 7, 16, 33, 64, 100};

    for (uint8_t ub : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        for (uint8_t vb : {uint8_t(1), uint8_t(2)}) {
            for (bool cu16 : {false, true}) {
                const auto blob = build_raw_exact_lowrank_blob(
                    rows, cols, rank, denom, ub, vb, cu16,
                    u, v, res_row_ptr, res_col_idx, res_values);
                const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
                NSE_REQUIRE(lr.denominator() == denom);
                NSE_REQUIRE(lr.u_element_bytes() == ub);
                NSE_REQUIRE(lr.v_element_bytes() == vb);
                verify_blob_against_oracles(blob, dense_a, lr, k_vals, 9000 + ub * 10 + vb, /*extremes=*/true);
            }
        }
    }

    {
        const uint32_t r2 = 65;
        const uint32_t c2 = 66;
        const int64_t d3 = 100000;
        std::vector<int32_t> u_big(r2, 0);
        std::vector<int16_t> v_big(c2, 0);
        for (uint32_t i = 0; i < r2; ++i) {
            u_big[i] = (i % 2 == 0) ? 40000 : -40000;
        }
        for (uint32_t j = 0; j < c2; ++j) {
            v_big[j] = (j % 3 == 0) ? int16_t(-200) : int16_t(200);
        }
        std::vector<uint8_t> dense_big(size_t(r2) * c2);
        for (uint32_t i = 0; i < r2; ++i) {
            for (uint32_t j = 0; j < c2; ++j) {
                const int64_t prod = int64_t(u_big[i]) * int64_t(v_big[j]);
                NSE_REQUIRE(prod % d3 == 0);
                dense_big[size_t(i) * c2 + j] = nse::struct_detail::from_i8(int32_t(prod / d3));
            }
        }
        const auto blob = build_raw_exact_lowrank_blob(
            r2, c2, 1, d3, /*u_bytes=*/4, /*v_bytes=*/2, /*col_u16=*/false,
            u_big, v_big, {}, {}, {});
        const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
        NSE_REQUIRE(lr.denominator() == d3);
        NSE_REQUIRE(lr.u_element_bytes() == 4);
        NSE_REQUIRE(lr.v_element_bytes() == 2);
        verify_blob_against_oracles(blob, dense_big, lr, {1, 64, 100}, 77777, /*extremes=*/true);
    }

    {
        ExactLowRankMatrix lr_auto;
        const bool ok = ExactLowRankMatrix::try_encode(dense_a.data(), rows, cols, lr_auto, 4);
        NSE_REQUIRE(ok);
        const auto blob = lr_auto.serialize();
        verify_blob_against_oracles(blob, dense_a, lr_auto, {1, 16, 100}, 55555);
    }

    std::cout << "[PASS] test_rational_denominator_gt_1_and_widths (D=3 & D=100000, u_bytes=1/2/4, v_bytes=1/2, col_u16=T/F)\n";
}

void test_signed_extremes() {
    const uint32_t rows = 68;
    const uint32_t cols = 70;
    std::vector<int32_t> u(rows);
    std::vector<int16_t> v(cols);
    for (uint32_t i = 0; i < rows; ++i) u[i] = (i % 2 == 0) ? -127 : 127;
    for (uint32_t j = 0; j < cols; ++j) v[j] = (j % 3 == 0) ? -1 : 1;

    std::vector<uint32_t> res_row_ptr(size_t(rows) + 1, 0);
    std::vector<uint32_t> res_col_idx;
    std::vector<int16_t> res_values;
    std::vector<uint8_t> dense_a(size_t(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            int32_t val = u[i] * int32_t(v[j]);
            if (val == -127 && (i + j) % 5 == 0) {
                res_col_idx.push_back(j);
                res_values.push_back(-1);
                val -= 1; // exact -128
            }
            dense_a[size_t(i) * cols + j] = nse::struct_detail::from_i8(val);
        }
        res_row_ptr[size_t(i) + 1] = uint32_t(res_col_idx.size());
    }

    const auto blob = build_raw_exact_lowrank_blob(
        rows, cols, 1, 1, 1, 1, true, u, v, res_row_ptr, res_col_idx, res_values);
    const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
    verify_blob_against_oracles(blob, dense_a, lr, {1, 7, 64, 100}, 314159, /*extremes=*/true);
    std::cout << "[PASS] test_signed_extremes (-128 / 127 in A and X)\n";
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::overflow_error&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "EXPECTED EXCEPTION NOT THROWN: " << label << "\n";
        std::abort();
    }
}

void test_corruption_and_rejection() {
    const uint32_t rows = 16;
    const uint32_t cols = 16;
    const auto a = make_lowrank_matrix(rows, cols, 2, 777, 0);
    ExactLowRankMatrix lr;
    NSE_REQUIRE(ExactLowRankMatrix::try_encode(a.data(), rows, cols, lr, 2));
    const auto valid_blob = lr.serialize();
    const auto x = make_random_x(cols, 4, 888);
    const auto x_i8 = to_signed_x(x);
    std::vector<int64_t> y(size_t(rows) * 4, 0);

    // 1. Null pointers and zero K
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(nullptr, valid_blob.size(), x.data(), 4, y.data()); }, "null blob");
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(valid_blob.data(), valid_blob.size(), nullptr, 4, y.data()); }, "null x");
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(valid_blob.data(), valid_blob.size(), x.data(), 4, nullptr); }, "null y");
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(valid_blob.data(), valid_blob.size(), x.data(), 0, y.data()); }, "k_cols == 0");

    // 2. Truncated blob
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(valid_blob.data(), valid_blob.size() - 1, x.data(), 4, y.data()); }, "truncated payload");
    expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(valid_blob.data(), 32, x.data(), 4, y.data()); }, "truncated header");

    // 3. Corrupted magic / header CRC / payload CRC
    {
        auto bad = valid_blob;
        bad[0] ^= 0xff;
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad.data(), bad.size(), x.data(), 4, y.data()); }, "bad magic");
    }
    {
        auto bad = valid_blob;
        bad[44] ^= 0x01; // header_crc32 byte
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad.data(), bad.size(), x.data(), 4, y.data()); }, "bad header crc");
    }
    {
        auto bad = valid_blob;
        bad.back() ^= 0x01; // payload byte
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad.data(), bad.size(), x.data(), 4, y.data()); }, "bad payload crc");
    }

    // 4. Rank > kFusedLrMaxRank (rank == 9) with valid CRCs
    {
        const uint32_t bad_rank = 9;
        std::vector<int32_t> u9(size_t(rows) * bad_rank, 1);
        std::vector<int16_t> v9(size_t(cols) * bad_rank, 1);
        const auto bad_r_blob = build_raw_exact_lowrank_blob(
            rows, cols, bad_rank, 1, 1, 1, true, u9, v9, {}, {}, {});
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad_r_blob.data(), bad_r_blob.size(), x.data(), 4, y.data()); }, "rank > 8");
    }

    // 5. Rank == 0 with valid CRCs
    {
        const auto bad_r0 = build_raw_exact_lowrank_blob(
            rows, cols, 0, 1, 1, 1, true, {}, {}, {}, {}, {});
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad_r0.data(), bad_r0.size(), x.data(), 4, y.data()); }, "rank == 0");
    }

    // 6. Wrong kind (SparseCSR)
    {
        StructuredBlobHeader h{};
        h.kind = uint8_t(StructuredKind::SparseCSR);
        h.rows = rows;
        h.cols = cols;
        h.rank = 0;
        h.nnz = 0;
        h.denominator = 1;
        h.payload_bytes = 0;
        h.payload_crc32 = nse::crc32(nullptr, 0);
        const auto wrong_kind = nse::abi_detail::encode_header(h);
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(wrong_kind.data(), wrong_kind.size(), x.data(), 4, y.data()); }, "wrong kind");
    }

    // 7. Divisibility violation (D = 3 but U*V^T not divisible by 3)
    {
        std::vector<int32_t> u_bad(rows, 1);
        std::vector<int16_t> v_bad(cols, 1);
        const auto bad_div = build_raw_exact_lowrank_blob(
            rows, cols, 1, 3, 1, 1, true, u_bad, v_bad, {}, {}, {});
        std::vector<uint8_t> x_ones(size_t(cols) * 1, 1);
        std::vector<int64_t> y1(rows, 0);
        expect_throws([&]() { nse::fused_lowrank_gemm_cta_cpu(bad_div.data(), bad_div.size(), x_ones.data(), 1, y1.data()); }, "divisibility violation");
    }

    // 8. H9b persistent CTA: m_tiles_per_cta == 0 safely rejected across all entry points
    expect_throws([&]() {
        nse::fused_exact_lowrank_gemm_cta_persistent(
            valid_blob.data(), valid_blob.size(), x_i8.data(), 4, y.data(), FusedCtaLaunchConfig{0}, nullptr);
    }, "persistent m_tiles_per_cta == 0 (int8)");
    expect_throws([&]() {
        nse::fused_lowrank_gemm_cta_persistent_cpu(
            valid_blob.data(), valid_blob.size(), x.data(), 4, y.data(), FusedCtaLaunchConfig{0}, nullptr);
    }, "persistent m_tiles_per_cta == 0 (uint8)");
    expect_throws([&]() {
        const auto decoded = nse::decode_exact_lowrank_blob_for_cta(valid_blob.data(), valid_blob.size());
        nse::fused_lowrank_gemm_cta_persistent_view_cpu(
            decoded.view(), x.data(), 4, y.data(), FusedCtaLaunchConfig{0}, nullptr);
    }, "persistent m_tiles_per_cta == 0 (view)");
    expect_throws([&]() {
        nse::fused_exact_lowrank_gemm_cta_persistent(
            valid_blob.data(), valid_blob.size(), nullptr, 4, y.data(), FusedCtaLaunchConfig{2}, nullptr);
    }, "persistent null x");

    std::cout << "[PASS] test_corruption_and_rejection (all 17 negative cases rejected)\n";
}

// ============================================================================
// H9b Persistent-CTA Z-Reuse Tests
// ============================================================================

void test_persistent_cta_shapes_ranks_and_m_tiles() {
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {67, 71},
        {130, 97},
        {256, 256},
    };
    const std::vector<uint32_t> ranks = {1, 4, 8};
    const std::vector<uint32_t> k_vals = {1, 7, 16, 64, 100};
    const std::vector<uint32_t> m_tiles_list = {1, 2, 4, 8, 16};

    uint64_t seed = 202609;
    for (const auto& [rows, cols] : shapes) {
        for (uint32_t r : ranks) {
            Rng rng(seed++);
            const int bound = (r <= 1) ? 9 : ((r <= 4) ? 4 : 2);
            std::vector<int32_t> u(size_t(rows) * r);
            std::vector<int16_t> v(size_t(cols) * r);
            for (auto& e : u) e = rng.range_i8(-bound, bound);
            for (auto& e : v) e = rng.range_i8(-bound, bound);

            std::vector<uint32_t> rp(size_t(rows) + 1, 0);
            std::vector<uint32_t> ci;
            std::vector<int16_t> rv;
            std::vector<uint8_t> dense(size_t(rows) * cols);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    int32_t acc = 0;
                    for (uint32_t t = 0; t < r; ++t) {
                        acc += u[size_t(i) * r + t] * int32_t(v[size_t(j) * r + t]);
                    }
                    if ((i * 19 + j * 37) % 199 == 0) {
                        const int16_t delta = (i % 2 == 0) ? int16_t(13) : int16_t(-15);
                        ci.push_back(j);
                        rv.push_back(delta);
                        acc += delta;
                    }
                    NSE_REQUIRE(acc >= -128 && acc <= 127);
                    dense[size_t(i) * cols + j] = nse::struct_detail::from_i8(acc);
                }
                rp[size_t(i) + 1] = uint32_t(ci.size());
            }

            const auto blob = build_raw_exact_lowrank_blob(
                rows, cols, r, /*denominator=*/1, /*u_bytes=*/1, /*v_bytes=*/1,
                /*col_u16=*/true, u, v, rp, ci, rv);
            const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
            verify_persistent_blob_against_oracles(
                blob, dense, lr, k_vals, m_tiles_list, seed++, /*extremes=*/true);
        }
    }

    std::cout << "[PASS] test_persistent_cta_shapes_ranks_and_m_tiles (67x71, 130x97, 256x256; r=1,4,8; K=1,7,16,64,100; m_tiles=1,2,4,8,16)\n";
}

void test_persistent_cta_rational_d3_and_signed_extremes() {
    // D = 3 rational rank-2 + sparse residual + signed extremes (-128 / 127)
    const uint32_t rows = 130;
    const uint32_t cols = 97;
    const uint32_t rank = 2;
    const int64_t denom = 3;
    Rng rng(987654);

    std::vector<int32_t> u(size_t(rows) * rank);
    std::vector<int16_t> v(size_t(cols) * rank);
    for (uint32_t i = 0; i < rows; ++i) {
        u[size_t(i) * rank + 0] = 3 * rng.range_i8(-4, 4) + 1;
        u[size_t(i) * rank + 1] = 3 * rng.range_i8(-4, 4) - 1;
    }
    for (uint32_t j = 0; j < cols; ++j) {
        v[size_t(j) * rank + 0] = int16_t(3 * rng.range_i8(-4, 4) + 1);
        v[size_t(j) * rank + 1] = int16_t(3 * rng.range_i8(-4, 4) + 1);
    }

    std::vector<uint32_t> rp(size_t(rows) + 1, 0);
    std::vector<uint32_t> ci;
    std::vector<int16_t> rv;
    std::vector<uint8_t> dense(size_t(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const int64_t prod =
                int64_t(u[size_t(i) * rank + 0]) * int64_t(v[size_t(j) * rank + 0]) +
                int64_t(u[size_t(i) * rank + 1]) * int64_t(v[size_t(j) * rank + 1]);
            NSE_REQUIRE((prod % denom) == 0);
            int64_t val = prod / denom;
            if ((i * 11 + j * 23) % 113 == 0) {
                const int16_t delta = (i % 2 == 0) ? int16_t(127 - val) : int16_t(-128 - val);
                ci.push_back(j);
                rv.push_back(delta);
                val += delta;
            }
            NSE_REQUIRE(val >= -128 && val <= 127);
            dense[size_t(i) * cols + j] = nse::struct_detail::from_i8(int32_t(val));
        }
        rp[size_t(i) + 1] = uint32_t(ci.size());
    }

    const auto blob = build_raw_exact_lowrank_blob(
        rows, cols, rank, denom, /*u_bytes=*/2, /*v_bytes=*/2,
        /*col_u16=*/true, u, v, rp, ci, rv);
    const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
    verify_persistent_blob_against_oracles(
        blob, dense, lr, {1, 7, 16, 64, 100}, {1, 2, 4, 8, 16}, 515051, /*extremes=*/true);

    std::cout << "[PASS] test_persistent_cta_rational_d3_and_signed_extremes (D=3, -128/127, m_tiles=1..16)\n";
}

void test_persistent_cta_strict_z_projection_decrease() {
    // 1024 rows -> 16 M-tiles, so m_tiles_per_cta in {1, 2, 4, 8, 16} yields
    // strictly decreasing grid_y_eff in {16, 8, 4, 2, 1} and strictly decreasing
    // z_projections_computed = grid_x * grid_y_eff.
    const uint32_t rows = 1024;
    const uint32_t cols = 64;
    const uint32_t rank = 4;
    const uint32_t k_cols = 100; // grid_x = 2
    Rng rng(102464);

    std::vector<int32_t> u(size_t(rows) * rank);
    std::vector<int16_t> v(size_t(cols) * rank);
    for (auto& e : u) e = rng.range_i8(-3, 3);
    for (auto& e : v) e = rng.range_i8(-3, 3);
    std::vector<uint8_t> dense(size_t(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            int32_t acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += u[size_t(i) * rank + t] * int32_t(v[size_t(j) * rank + t]);
            }
            NSE_REQUIRE(acc >= -128 && acc <= 127);
            dense[size_t(i) * cols + j] = nse::struct_detail::from_i8(acc);
        }
    }

    const auto blob = build_raw_exact_lowrank_blob(
        rows, cols, rank, 1, 1, 1, true, u, v, {}, {}, {});
    const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());
    const auto x_u8 = make_random_x(cols, k_cols, 777123, /*extremes=*/true);
    const auto x_i8 = to_signed_x(x_u8);
    const auto y_lr = lr.gemm(x_u8.data(), k_cols);
    const auto y_dense = naive_dense_gemm(dense.data(), rows, cols, x_u8.data(), k_cols);

    const std::vector<uint32_t> m_tiles_seq = {1, 2, 4, 8, 16};
    uint64_t prev_z = UINT64_MAX;
    for (uint32_t mt : m_tiles_seq) {
        std::vector<int64_t> y_out(size_t(rows) * k_cols, 0);
        FusedCtaStats stats{};
        nse::fused_exact_lowrank_gemm_cta_persistent(
            blob.data(), blob.size(), x_i8.data(), k_cols, y_out.data(), FusedCtaLaunchConfig{mt}, &stats);
        NSE_REQUIRE(stats.grid_x == 2);
        NSE_REQUIRE(stats.grid_y == 16 / mt);
        NSE_REQUIRE(stats.m_tiles_per_cta == mt);
        NSE_REQUIRE(stats.z_projections_computed == uint64_t(2) * uint64_t(16 / mt));
        NSE_REQUIRE(stats.z_projections_computed < prev_z);
        NSE_REQUIRE(stats.global_z_bytes == 0);
        NSE_REQUIRE(stats.kernel_launches == 1);
        NSE_REQUIRE(stats.inter_kernel_syncs == 0);
        prev_z = stats.z_projections_computed;

        for (size_t idx = 0; idx < y_out.size(); ++idx) {
            NSE_REQUIRE(y_out[idx] == y_lr[idx]);
            NSE_REQUIRE(y_out[idx] == y_dense[idx]);
        }
    }

    std::cout << "[PASS] test_persistent_cta_strict_z_projection_decrease (1024x64 K=100: z_proj 32->16->8->4->2)\n";
}

void test_select_fused_lowrank_m_tiles_per_cta() {
    // Edge cases
    NSE_REQUIRE(nse::select_fused_lowrank_m_tiles_per_cta(0, 64, 16) == 1);
    NSE_REQUIRE(nse::select_fused_lowrank_m_tiles_per_cta(64, 0, 16) == 1);
    NSE_REQUIRE(nse::select_fused_lowrank_m_tiles_per_cta(64, 64, 0) == 1);

    // Key hardware profile points:
    // edge_orin_class (16 SMs) at 1024x1024, K=128 -> tiles_m=16, tiles_k=2 -> m_tiles_per_cta=8 (8x replication cut)
    NSE_REQUIRE(nse::select_fused_lowrank_m_tiles_per_cta(1024, 128, 16) == 8);
    // edge_orin_class (16 SMs) at 1024x1024, K=64 -> tiles_m=16, tiles_k=1 -> m_tiles_per_cta=4 (4x replication cut)
    NSE_REQUIRE(nse::select_fused_lowrank_m_tiles_per_cta(1024, 64, 16) == 4);

    // Exhaustive bounds check across representative shapes, K values, and SM counts
    const std::vector<uint32_t> row_vals = {1, 32, 64, 67, 130, 256, 512, 1024, 2048};
    const std::vector<uint32_t> k_vals = {1, 7, 16, 64, 100, 128, 256, 512};
    const std::vector<uint32_t> sm_vals = {1, 4, 16, 48, 108, 132};
    for (uint32_t rows : row_vals) {
        const uint32_t max_mt = (rows + nse::kFusedLrTileM - 1) / nse::kFusedLrTileM;
        for (uint32_t k : k_vals) {
            for (uint32_t sm : sm_vals) {
                const uint32_t mt = nse::select_fused_lowrank_m_tiles_per_cta(rows, k, sm);
                NSE_REQUIRE(mt >= 1);
                NSE_REQUIRE(mt <= max_mt);
            }
        }
    }

    std::cout << "[PASS] test_select_fused_lowrank_m_tiles_per_cta (bounds + Orin/A100/H100 configs verified)\n";
}

} // namespace

int main() {
    test_shapes_ranks_and_k_tiles();
    test_rational_denominator_gt_1_and_widths();
    test_signed_extremes();
    test_corruption_and_rejection();
    test_persistent_cta_shapes_ranks_and_m_tiles();
    test_persistent_cta_rational_d3_and_signed_extremes();
    test_persistent_cta_strict_z_projection_decrease();
    test_select_fused_lowrank_m_tiles_per_cta();
    std::cout << "ALL H8a/H9b FUSED STRUCTURED CTA TESTS PASSED!\n";
    return 0;
}
