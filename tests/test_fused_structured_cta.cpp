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

// ============================================================================
// H10b Fused 1-Kernel BytePlane CTA Simulator Tests
// ============================================================================

nse::BytePlaneMatrix build_all_dense_byteplane(
    const std::vector<uint8_t>& dense_a,
    uint32_t rows,
    uint32_t cols,
    uint8_t stride) {
    NSE_REQUIRE((cols % stride) == 0);
    const uint32_t pcols = cols / stride;
    std::vector<std::vector<uint8_t>> planes(stride, std::vector<uint8_t>(size_t(rows) * pcols));
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < pcols; ++j) {
            for (uint8_t s = 0; s < stride; ++s) {
                planes[s][size_t(r) * pcols + j] = dense_a[size_t(r) * cols + size_t(j) * stride + s];
            }
        }
    }
    nse::BytePlaneDescriptor d{};
    d.stride = stride;
    std::vector<uint8_t> payload;
    payload.push_back(d.stride);
    for (int i = 0; i < 4; ++i) {
        payload.push_back(i < stride ? uint8_t(nse::BytePlaneCodec::Dense) : uint8_t(0));
    }
    for (int i = 0; i < 4; ++i) payload.push_back(0);
    for (int i = 0; i < 7; ++i) payload.push_back(0);
    for (int i = 0; i < 4; ++i) {
        nse::abi_detail::put_u32(payload, i < stride ? uint32_t(planes[size_t(i)].size()) : 0u);
    }
    for (uint8_t s = 0; s < stride; ++s) {
        payload.insert(payload.end(), planes[s].begin(), planes[s].end());
    }
    StructuredBlobHeader h{};
    h.kind = uint8_t(StructuredKind::BytePlane);
    h.flags = 0;
    h.rows = rows;
    h.cols = cols;
    h.rank = stride;
    h.nnz = 0;
    h.denominator = 1;
    h.payload_bytes = payload.size();
    h.payload_crc32 = nse::crc32(payload.data(), payload.size());
    std::vector<uint8_t> blob = nse::abi_detail::encode_header(h);
    blob.insert(blob.end(), payload.begin(), payload.end());
    return nse::BytePlaneMatrix::deserialize(blob.data(), blob.size());
}

void verify_byteplane_cta_parity(
    const nse::BytePlaneMatrix& bp,
    const std::vector<uint8_t>& dense_a,
    const std::vector<int32_t>& k_vals,
    const std::vector<int32_t>& m_tiles_list,
    uint64_t seed_base,
    int32_t tile_m = 64,
    int32_t tile_k = 64,
    int32_t tile_n = 64) {
    const uint32_t rows = bp.rows();
    const uint32_t cols = bp.cols();
    for (int32_t k : k_vals) {
        const auto x_u8 = make_random_x(cols, uint32_t(k), seed_base + uint64_t(k) * 97ull, /*extremes=*/true);
        const auto x_i8 = to_signed_x(x_u8);
        const auto y_dense = naive_dense_gemm(dense_a.data(), rows, cols, x_u8.data(), uint32_t(k));
        const auto y_bp = bp.gemm(x_u8.data(), uint32_t(k));

        uint32_t prev_ctas = UINT32_MAX;
        uint64_t prev_read = UINT64_MAX;
        for (int32_t mt : m_tiles_list) {
            std::vector<int64_t> y_sim(size_t(rows) * size_t(k), 0x5a5a5a5a5a5a5a5all);
            nse::FusedBytePlaneCtaConfig cfg{};
            cfg.tile_m = tile_m;
            cfg.tile_k = tile_k;
            cfg.tile_n = tile_n;
            cfg.m_tiles_per_cta = mt;
            nse::FusedBytePlaneCtaStats stats{};
            nse::fused_byteplane_cta_gemm_cpu_sim(bp, x_i8.data(), k, y_sim.data(), cfg, &stats);

            NSE_REQUIRE(stats.zero_global_decompression_bytes);
            NSE_REQUIRE(stats.global_bytes_written == uint64_t(rows) * uint64_t(k) * sizeof(int64_t));
            NSE_REQUIRE(stats.skipped_constant_planes + stats.active_planes == bp.stride());
            NSE_REQUIRE(stats.smem_bytes_per_cta >= uint64_t(tile_n) * uint64_t(tile_k));
            NSE_REQUIRE(stats.cta_count <= prev_ctas);
            NSE_REQUIRE(stats.global_bytes_read <= prev_read);
            prev_ctas = stats.cta_count;
            prev_read = stats.global_bytes_read;

            NSE_REQUIRE(y_sim.size() == y_dense.size());
            NSE_REQUIRE(y_sim.size() == y_bp.size());
            for (size_t idx = 0; idx < y_sim.size(); ++idx) {
                if (y_sim[idx] != y_dense[idx] || y_sim[idx] != y_bp[idx]) {
                    std::cerr << "BYTEPLANE CTA MISMATCH at idx=" << idx
                              << " rows=" << rows << " cols=" << cols << " k=" << k
                              << " mt=" << mt << " sim=" << y_sim[idx]
                              << " dense=" << y_dense[idx] << " bp=" << y_bp[idx] << "\n";
                    std::abort();
                }
            }
        }
    }
}

void test_fused_byteplane_mixed_constant_dense_and_stats() {
    // BF16-like / INT16-like matrix: stride=2, plane 0 = Dense mantissa, plane 1 = Constant exponent (0x3f = 63)
    const uint32_t rows = 128;
    const uint32_t cols = 128;
    Rng rng(101010);
    std::vector<uint8_t> dense_a(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < cols / 2; ++j) {
            dense_a[size_t(r) * cols + size_t(j) * 2 + 0] = nse::struct_detail::from_i8(rng.range_i8(-128, 127));
            dense_a[size_t(r) * cols + size_t(j) * 2 + 1] = 0x3fu; // constant non-zero exponent byte
        }
    }
    nse::BytePlaneMatrix bp;
    NSE_REQUIRE(nse::BytePlaneMatrix::try_encode(dense_a.data(), rows, cols, bp, 4, 16));
    NSE_REQUIRE(bp.stride() == 2);
    NSE_REQUIRE(bp.plane_codec(0) == nse::BytePlaneCodec::Dense);
    NSE_REQUIRE(bp.plane_codec(1) == nse::BytePlaneCodec::Constant);

    verify_byteplane_cta_parity(bp, dense_a, {1, 7, 16, 64, 100}, {1, 2, 4}, 202610);

    // Explicitly verify stats: skipped_constant_planes > 0, zero global decompression writes,
    // and global_bytes_read strictly less than raw dense weight reads (M * N).
    const int32_t k = 16;
    const auto x_u8 = make_random_x(cols, uint32_t(k), 303030, true);
    const auto x_i8 = to_signed_x(x_u8);
    std::vector<int64_t> y(size_t(rows) * size_t(k), 0);
    nse::FusedBytePlaneCtaConfig cfg{64, 64, 64, 2};
    nse::FusedBytePlaneCtaStats stats{};
    nse::fused_byteplane_cta_gemm_cpu_sim(bp, x_i8.data(), k, y.data(), cfg, &stats);

    const uint64_t raw_dense_weight_bytes = uint64_t(rows) * uint64_t(cols);
    NSE_REQUIRE(stats.skipped_constant_planes == 1);
    NSE_REQUIRE(stats.active_planes == 1);
    NSE_REQUIRE(stats.zero_global_decompression_bytes);
    NSE_REQUIRE(stats.global_bytes_written == uint64_t(rows) * uint64_t(k) * sizeof(int64_t));
    NSE_REQUIRE(stats.global_bytes_read < raw_dense_weight_bytes);

    std::cout << "[PASS] test_fused_byteplane_mixed_constant_dense_and_stats (skipped_const=1, read="
              << stats.global_bytes_read << " < dense=" << raw_dense_weight_bytes << ")\n";
}

void test_fused_byteplane_all_constant_all_dense_sparse_and_lowrank() {
    // 1) All-constant matrix (non-zero constant planes)
    {
        const uint32_t rows = 73;
        const uint32_t cols = 114; // stride=2, pcols=57 (non-divisible by 64)
        std::vector<uint8_t> dense_a(size_t(rows) * cols, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < cols / 2; ++j) {
                dense_a[size_t(r) * cols + size_t(j) * 2 + 0] = nse::struct_detail::from_i8(-128);
                dense_a[size_t(r) * cols + size_t(j) * 2 + 1] = nse::struct_detail::from_i8(127);
            }
        }
        nse::BytePlaneMatrix bp;
        NSE_REQUIRE(nse::BytePlaneMatrix::try_encode(dense_a.data(), rows, cols, bp, 4, 19));
        verify_byteplane_cta_parity(bp, dense_a, {1, 19, 65}, {1, 2, 4}, 404040);

        const auto x_i8 = to_signed_x(make_random_x(cols, 19, 404041));
        std::vector<int64_t> y(size_t(rows) * 19, 0);
        nse::FusedBytePlaneCtaStats stats{};
        nse::fused_byteplane_cta_gemm_cpu_sim(bp, x_i8.data(), 19, y.data(), {64, 64, 64, 2}, &stats);
        NSE_REQUIRE(stats.skipped_constant_planes == bp.stride());
        NSE_REQUIRE(stats.active_planes == 0);
        NSE_REQUIRE(stats.global_bytes_read == uint64_t(cols) * 19u); // Only X read, 0 weight bytes!
    }

    // 2) All-dense BytePlaneMatrix (constructed via deserialize)
    {
        const uint32_t rows = 73;
        const uint32_t cols = 114;
        Rng rng(505050);
        std::vector<uint8_t> dense_a(size_t(rows) * cols);
        for (auto& b : dense_a) b = nse::struct_detail::from_i8(rng.range_i8(-128, 127));
        const nse::BytePlaneMatrix bp = build_all_dense_byteplane(dense_a, rows, cols, 2);
        verify_byteplane_cta_parity(bp, dense_a, {1, 19, 70}, {1, 2, 4}, 505051);
        // Also verify non-divisible custom tile sizes (tile_m=31, tile_k=13, tile_n=37)
        verify_byteplane_cta_parity(bp, dense_a, {19}, {1, 2, 4}, 505052, 31, 13, 37);
    }

    // 3) Mixed stride=4 with Constant + SparseCSR + ExactLowRank + Dense planes
    {
        const uint32_t rows = 73;
        const uint32_t cols = 116; // stride=4, pcols=29 (non-divisible by 64)
        const uint32_t pcols = cols / 4;
        Rng rng(606060);
        const auto lr_plane = make_lowrank_matrix(rows, pcols, 2, 606061, 0);
        std::vector<uint8_t> dense_a(size_t(rows) * cols, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < pcols; ++j) {
                // Plane 0: Dense
                dense_a[size_t(r) * cols + size_t(j) * 4 + 0] = nse::struct_detail::from_i8(rng.range_i8(-128, 127));
                // Plane 1: SparseCSR (~5% nnz)
                const bool nz = ((r * 13 + j * 29) % 19 == 0);
                dense_a[size_t(r) * cols + size_t(j) * 4 + 1] = nz ? nse::struct_detail::from_i8(rng.range_i8(-120, 120)) : 0u;
                // Plane 2: ExactLowRank (rank 2)
                dense_a[size_t(r) * cols + size_t(j) * 4 + 2] = lr_plane[size_t(r) * pcols + j];
                // Plane 3: Constant (0x41)
                dense_a[size_t(r) * cols + size_t(j) * 4 + 3] = 0x41u;
            }
        }
        nse::BytePlaneMatrix bp;
        NSE_REQUIRE(nse::BytePlaneMatrix::try_encode(dense_a.data(), rows, cols, bp, 4, 19));
        NSE_REQUIRE(bp.stride() == 4);
        NSE_REQUIRE(bp.plane_codec(0) == nse::BytePlaneCodec::Dense);
        NSE_REQUIRE(bp.plane_codec(1) == nse::BytePlaneCodec::SparseCSR);
        NSE_REQUIRE(bp.plane_codec(2) == nse::BytePlaneCodec::ExactLowRank);
        NSE_REQUIRE(bp.plane_codec(3) == nse::BytePlaneCodec::Constant);

        verify_byteplane_cta_parity(bp, dense_a, {1, 19, 64, 70}, {1, 2, 4}, 606062);
        // Non-divisible tile_n=37 to stress chunk boundary alignment across stride=4
        verify_byteplane_cta_parity(bp, dense_a, {19}, {1, 2, 4}, 606063, 31, 13, 37);
    }

    std::cout << "[PASS] test_fused_byteplane_all_constant_all_dense_sparse_and_lowrank (M=73, N=114/116, K=19, all 4 codecs)\n";
}

void test_select_fused_byteplane_m_tiles_per_cta_and_errors() {
    // Edge cases
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(0, 64, 16) == 1);
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(64, 0, 16) == 1);
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(64, 64, 0) == 1);
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(2048, 128, 16, 64, 64, 1) == 1);
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(4096, 128, 16, 64, 64, 4) == 4);

    // Key hardware profiles (SM-saturation-preserving X_tile reuse):
    // Orin (16 SMs): 1024x128 -> 32 tiles -> m_tiles=2 (16 CTAs = 1 full wave)
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(1024, 128, 16) == 2);
    // Orin (16 SMs): 2048x128 -> 64 tiles -> m_tiles=4 (16 CTAs = 1 full wave)
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(2048, 128, 16) == 4);
    // A100 (108 SMs): 1024x128 -> 32 tiles < 108 SMs -> m_tiles=1 (no SM starvation)
    NSE_REQUIRE(nse::select_fused_byteplane_m_tiles_per_cta(1024, 128, 108) == 1);

    // Exhaustive bounds check
    const std::vector<int32_t> m_vals = {1, 32, 64, 73, 256, 512, 1024, 2048};
    const std::vector<int32_t> k_vals = {1, 16, 19, 64, 128, 256};
    const std::vector<int32_t> sm_vals = {1, 16, 108, 132};
    for (int32_t m : m_vals) {
        const int32_t max_mt = std::min<int32_t>((m + 63) / 64, 8);
        for (int32_t k : k_vals) {
            for (int32_t sm : sm_vals) {
                const int32_t mt = nse::select_fused_byteplane_m_tiles_per_cta(m, k, sm);
                NSE_REQUIRE(mt >= 1 && mt <= max_mt);
            }
        }
    }

    // Negative / invalid input rejection
    nse::BytePlaneMatrix empty_bp;
    std::vector<int8_t> dummy_x(16, 1);
    std::vector<int64_t> dummy_y(16, 0);
    expect_throws([&]() {
        nse::fused_byteplane_cta_gemm_cpu_sim(empty_bp, dummy_x.data(), 4, dummy_y.data());
    }, "byteplane empty matrix");

    std::vector<uint8_t> small_a(16 * 16, 0x22);
    nse::BytePlaneMatrix valid_bp;
    NSE_REQUIRE(nse::BytePlaneMatrix::try_encode(small_a.data(), 16, 16, valid_bp));
    expect_throws([&]() {
        nse::fused_byteplane_cta_gemm_cpu_sim(valid_bp, nullptr, 4, dummy_y.data());
    }, "byteplane null x");
    expect_throws([&]() {
        nse::fused_byteplane_cta_gemm_cpu_sim(valid_bp, dummy_x.data(), 4, nullptr);
    }, "byteplane null y");
    expect_throws([&]() {
        nse::fused_byteplane_cta_gemm_cpu_sim(valid_bp, dummy_x.data(), 0, dummy_y.data());
    }, "byteplane k <= 0");
    expect_throws([&]() {
        nse::fused_byteplane_cta_gemm_cpu_sim(valid_bp, dummy_x.data(), 4, dummy_y.data(), {64, 64, 64, 0});
    }, "byteplane m_tiles_per_cta <= 0");

    std::cout << "[PASS] test_select_fused_byteplane_m_tiles_per_cta_and_errors\n";
}


// ============================================================================
// H11b Fused 1-Kernel SparseCSR + Fused QKV Shared-X CTA Simulator Tests
// ============================================================================

std::vector<uint8_t> make_sparse_matrix(
    uint32_t rows,
    uint32_t cols,
    uint64_t seed,
    uint32_t nonzero_mod,
    bool empty_row_heavy,
    bool signed_extremes) {
    Rng rng(seed);
    std::vector<uint8_t> dense(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        if (empty_row_heavy && (r % 3 != 0)) continue;
        for (uint32_t c = 0; c < cols; ++c) {
            if ((rng.next() % nonzero_mod) == 0) {
                int8_t v = 0;
                if (signed_extremes && ((r + c) % 2 == 0)) {
                    v = ((r * 7 + c) % 2 == 0) ? int8_t(-128) : int8_t(127);
                } else {
                    do {
                        v = rng.range_i8(-128, 127);
                    } while (v == 0);
                }
                dense[size_t(r) * cols + c] = nse::struct_detail::from_i8(v);
            }
        }
    }
    return dense;
}

void verify_sparse_csr_cta_case(
    const std::vector<uint8_t>& dense_a,
    uint32_t rows,
    uint32_t cols,
    const std::vector<int32_t>& k_vals,
    const std::vector<int32_t>& m_tiles_list,
    uint64_t seed_base,
    bool expect_empty_rows) {
    const nse::SparseCsrMatrix csr = nse::SparseCsrMatrix::encode(dense_a.data(), rows, cols);
    for (int32_t k : k_vals) {
        const auto x_u8 = make_random_x(cols, uint32_t(k), seed_base + uint64_t(k) * 101ull, /*extremes=*/true);
        const auto x_i8 = to_signed_x(x_u8);
        const auto y_dense = naive_dense_gemm(dense_a.data(), rows, cols, x_u8.data(), uint32_t(k));
        const auto y_csr = csr.gemm(x_u8.data(), uint32_t(k));

        uint32_t prev_ctas = UINT32_MAX;
        uint64_t prev_read = UINT64_MAX;
        for (int32_t mt : m_tiles_list) {
            std::vector<int64_t> y_sim(size_t(rows) * size_t(k), 0x5a5a5a5a5a5a5a5all);
            nse::FusedSparseCsrCtaConfig cfg{64, 64, mt};
            nse::FusedSparseCsrCtaStats stats{};
            nse::fused_sparse_csr_cta_gemm_cpu_sim(csr, x_i8.data(), k, y_sim.data(), cfg, &stats);

            const uint32_t expected_gx = (uint32_t(k) + 63u) / 64u;
            NSE_REQUIRE(stats.zero_global_decompression_bytes);
            NSE_REQUIRE(stats.global_bytes_written == uint64_t(rows) * uint64_t(k) * sizeof(int64_t));
            NSE_REQUIRE(stats.smem_bytes_per_cta == uint64_t(nse::kFusedCsrTileN) * 64u * sizeof(int8_t));
            NSE_REQUIRE(stats.nnz_processed == uint64_t(csr.nnz()) * expected_gx);
            if (expect_empty_rows) {
                NSE_REQUIRE(stats.empty_rows_skipped > 0);
            }
            NSE_REQUIRE(stats.cta_count <= prev_ctas);
            NSE_REQUIRE(stats.global_bytes_read <= prev_read);
            prev_ctas = stats.cta_count;
            prev_read = stats.global_bytes_read;

            NSE_REQUIRE(y_sim.size() == y_dense.size());
            NSE_REQUIRE(y_sim.size() == y_csr.size());
            for (size_t idx = 0; idx < y_sim.size(); ++idx) {
                if (y_sim[idx] != y_dense[idx] || y_sim[idx] != y_csr[idx]) {
                    std::cerr << "SPARSE CSR CTA MISMATCH at idx=" << idx
                              << " rows=" << rows << " cols=" << cols << " k=" << k
                              << " mt=" << mt << " sim=" << y_sim[idx]
                              << " dense=" << y_dense[idx] << " csr=" << y_csr[idx] << "\n";
                    std::abort();
                }
            }
        }
    }
}

void test_fused_sparse_csr_parity_and_stats() {
    // 1) 98%-sparse matrix (128x128) with empty rows
    {
        const auto dense = make_sparse_matrix(128, 128, 111101, 50, /*empty_row_heavy=*/true, /*signed_extremes=*/false);
        verify_sparse_csr_cta_case(dense, 128, 128, {1, 16, 64, 100}, {1, 2, 4}, 111201, /*expect_empty_rows=*/true);
    }

    // 2) Non-divisible shape (M=73, N=113, K=19) with empty-row heavy + signed extremes (-128, 127)
    {
        const auto dense = make_sparse_matrix(73, 113, 111102, 25, /*empty_row_heavy=*/true, /*signed_extremes=*/true);
        verify_sparse_csr_cta_case(dense, 73, 113, {1, 19, 65}, {1, 2, 4}, 111202, /*expect_empty_rows=*/true);
    }

    // 3) All-zero sparse matrix (100% empty rows skipped, 0 X reads!)
    {
        const uint32_t rows = 73;
        const uint32_t cols = 113;
        const int32_t k = 19;
        const std::vector<uint8_t> zeros(size_t(rows) * cols, 0);
        const nse::SparseCsrMatrix csr = nse::SparseCsrMatrix::encode(zeros.data(), rows, cols);
        const auto x_i8 = to_signed_x(make_random_x(cols, uint32_t(k), 111303, true));
        std::vector<int64_t> y_sim(size_t(rows) * size_t(k), 777);
        nse::FusedSparseCsrCtaStats stats{};
        nse::fused_sparse_csr_cta_gemm_cpu_sim(csr, x_i8.data(), k, y_sim.data(), {64, 64, 2}, &stats);
        NSE_REQUIRE(stats.empty_rows_skipped == rows);
        NSE_REQUIRE(stats.nnz_processed == 0);
        NSE_REQUIRE(stats.zero_global_decompression_bytes);
        NSE_REQUIRE(stats.global_bytes_written == uint64_t(rows) * uint64_t(k) * sizeof(int64_t));
        // Only row_ptr read, zero X bytes touched.
        NSE_REQUIRE(stats.global_bytes_read == uint64_t(rows + 1) * sizeof(uint32_t));
        for (int64_t v : y_sim) NSE_REQUIRE(v == 0);
    }

    // 4) Signed extreme values (-128 and 127) in both W and X on 256x128
    {
        const auto dense = make_sparse_matrix(256, 128, 111104, 40, /*empty_row_heavy=*/true, /*signed_extremes=*/true);
        verify_sparse_csr_cta_case(dense, 256, 128, {19, 64, 128}, {1, 2, 4}, 111204, /*expect_empty_rows=*/true);
    }

    std::cout << "[PASS] test_fused_sparse_csr_parity_and_stats (98%-sparse, empty-row heavy, M=73/N=113/K=19, -128/127, m_tiles=1/2/4)\n";
}

void test_fused_qkv_shared_x_parity_and_traffic() {
    const std::vector<std::tuple<uint32_t, uint32_t, int32_t>> cases = {
        {73, 113, 19},
        {128, 128, 64},
        {192, 130, 100},
    };
    const std::vector<int32_t> m_tiles_list = {1, 2, 4};

    uint64_t seed = 202611;
    for (const auto& [rows, cols, k] : cases) {
        const auto dense_q = make_sparse_matrix(rows, cols, seed++, 35, true, true);
        const auto dense_k = make_sparse_matrix(rows, cols, seed++, 40, true, false);
        const auto dense_v = make_sparse_matrix(rows, cols, seed++, 50, false, true);

        const auto wq = nse::SparseCsrMatrix::encode(dense_q.data(), rows, cols);
        const auto wk = nse::SparseCsrMatrix::encode(dense_k.data(), rows, cols);
        const auto wv = nse::SparseCsrMatrix::encode(dense_v.data(), rows, cols);

        const auto x_u8 = make_random_x(cols, uint32_t(k), seed++, /*extremes=*/true);
        const auto x_i8 = to_signed_x(x_u8);

        const auto ref_q = naive_dense_gemm(dense_q.data(), rows, cols, x_u8.data(), uint32_t(k));
        const auto ref_k = naive_dense_gemm(dense_k.data(), rows, cols, x_u8.data(), uint32_t(k));
        const auto ref_v = naive_dense_gemm(dense_v.data(), rows, cols, x_u8.data(), uint32_t(k));

        for (int32_t mt : m_tiles_list) {
            std::vector<int64_t> yq(size_t(rows) * size_t(k), -1);
            std::vector<int64_t> yk(size_t(rows) * size_t(k), -2);
            std::vector<int64_t> yv(size_t(rows) * size_t(k), -3);
            nse::FusedQkvCtaStats stats{};
            nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(
                wq, wk, wv, x_i8.data(), k, yq.data(), yk.data(), yv.data(),
                nse::FusedSparseCsrCtaConfig{64, 64, mt}, &stats);

            NSE_REQUIRE(stats.shared_x_global_bytes_read > 0);
            NSE_REQUIRE(stats.shared_x_global_bytes_read * 3u == stats.separate_x_global_bytes_read);
            NSE_REQUIRE(stats.x_traffic_reduction_ratio == 3.0);
            NSE_REQUIRE(stats.total_global_bytes_written == 3u * uint64_t(rows) * uint64_t(k) * sizeof(int64_t));
            NSE_REQUIRE(stats.total_global_bytes_read >= stats.shared_x_global_bytes_read);
            NSE_REQUIRE(stats.cta_count >= 1);

            for (size_t idx = 0; idx < yq.size(); ++idx) {
                NSE_REQUIRE(yq[idx] == ref_q[idx]);
                NSE_REQUIRE(yk[idx] == ref_k[idx]);
                NSE_REQUIRE(yv[idx] == ref_v[idx]);
            }
        }
    }

    std::cout << "[PASS] test_fused_qkv_shared_x_parity_and_traffic (bit-exact Q/K/V parity, exact 3.0x X traffic cut)\n";
}

void test_select_fused_sparse_csr_m_tiles_per_cta_and_errors() {
    // POD view helper sanity check
    const uint32_t rp[2] = {0, 0};
    const auto view = nse::make_sparse_csr_view(1, 1, 0, rp, nullptr, nullptr);
    NSE_REQUIRE(view.rows == 1 && view.cols == 1 && view.nnz == 0 && view.row_ptr == rp);

    // Selector edge cases
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(0, 64, 16) == 1);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(64, 0, 16) == 1);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(64, 64, 0) == 1);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(2048, 128, 16, 64, 64, 1) == 1);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(4096, 128, 16, 64, 64, 4) == 4);

    // Hardware profile spot checks
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(1024, 128, 16) == 2);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(2048, 128, 16) == 4);
    NSE_REQUIRE(nse::select_fused_sparse_csr_m_tiles_per_cta(1024, 128, 108) == 1);

    // Exhaustive bounds check
    const std::vector<int32_t> m_vals = {1, 32, 64, 73, 256, 512, 1024, 2048};
    const std::vector<int32_t> k_vals = {1, 16, 19, 64, 128, 256};
    const std::vector<int32_t> sm_vals = {1, 16, 108, 132};
    for (int32_t m : m_vals) {
        const int32_t max_mt = std::min<int32_t>((m + 63) / 64, 8);
        for (int32_t k : k_vals) {
            for (int32_t sm : sm_vals) {
                const int32_t mt = nse::select_fused_sparse_csr_m_tiles_per_cta(m, k, sm);
                NSE_REQUIRE(mt >= 1 && mt <= max_mt);
            }
        }
    }

    // Invalid input rejection for SparseCSR and Fused QKV simulators
    nse::SparseCsrMatrix empty_csr;
    std::vector<uint8_t> a16(16 * 16, 0);
    a16[0] = 1;
    const auto csr16 = nse::SparseCsrMatrix::encode(a16.data(), 16, 16);
    std::vector<uint8_t> a8(8 * 16, 0);
    a8[0] = 1;
    const auto csr8 = nse::SparseCsrMatrix::encode(a8.data(), 8, 16);

    std::vector<int8_t> x(16 * 4, 1);
    std::vector<int64_t> yq(16 * 4, 0), yk(16 * 4, 0), yv(16 * 4, 0);

    expect_throws([&]() {
        nse::fused_sparse_csr_cta_gemm_cpu_sim(empty_csr, x.data(), 4, yq.data());
    }, "sparse_csr empty matrix");
    expect_throws([&]() {
        nse::fused_sparse_csr_cta_gemm_cpu_sim(csr16, nullptr, 4, yq.data());
    }, "sparse_csr null x");
    expect_throws([&]() {
        nse::fused_sparse_csr_cta_gemm_cpu_sim(csr16, x.data(), 4, nullptr);
    }, "sparse_csr null y");
    expect_throws([&]() {
        nse::fused_sparse_csr_cta_gemm_cpu_sim(csr16, x.data(), 0, yq.data());
    }, "sparse_csr k <= 0");
    expect_throws([&]() {
        nse::fused_sparse_csr_cta_gemm_cpu_sim(csr16, x.data(), 4, yq.data(), {64, 64, 0});
    }, "sparse_csr m_tiles_per_cta <= 0");

    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(empty_csr, csr16, csr16, x.data(), 4, yq.data(), yk.data(), yv.data());
    }, "qkv empty matrix");
    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(csr16, csr8, csr16, x.data(), 4, yq.data(), yk.data(), yv.data());
    }, "qkv shape mismatch");
    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(csr16, csr16, csr16, nullptr, 4, yq.data(), yk.data(), yv.data());
    }, "qkv null x");
    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(csr16, csr16, csr16, x.data(), 4, yq.data(), nullptr, yv.data());
    }, "qkv null yk");
    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(csr16, csr16, csr16, x.data(), 0, yq.data(), yk.data(), yv.data());
    }, "qkv k <= 0");
    expect_throws([&]() {
        nse::fused_qkv_sparse_csr_cta_gemm_cpu_sim(csr16, csr16, csr16, x.data(), 4, yq.data(), yk.data(), yv.data(), {0, 64, 1});
    }, "qkv invalid tile_m");

    std::cout << "[PASS] test_select_fused_sparse_csr_m_tiles_per_cta_and_errors\n";
}

// ============================================================================
// H12b Epilogue-Fused int8_t Requantization & 2-Layer Compressed MLP CTA Tests
// ============================================================================

int8_t reference_epilogue_requant_i8(int64_t acc, uint32_t shift, bool apply_relu) {
    if (apply_relu && acc < 0) {
        acc = 0;
    }
    const int64_t shifted = (shift >= 63u) ? (acc < 0 ? int64_t(-1) : int64_t(0)) : (acc >> shift);
    if (shifted > 127) return int8_t(127);
    if (shifted < -128) return int8_t(-128);
    return static_cast<int8_t>(shifted);
}

void test_fused_epilogue_requant_i8_parity() {
    // 1) Direct unit checks of fused_epilogue_requant_i8
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(-500, {4, true}) == int8_t(0));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(-500, {4, false}) == int8_t(-32));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(-50000, {4, false}) == int8_t(-128));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(50000, {4, true}) == int8_t(127));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(127, {0, true}) == int8_t(127));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(-128, {0, false}) == int8_t(-128));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(-1, {63, false}) == int8_t(-1));
    NSE_REQUIRE(nse::fused_epilogue_requant_i8(1000, {63, true}) == int8_t(0));

    // 2) Bit-exact parity across shapes (including non-divisible M=73, N=97, K=19),
    //    apply_relu={true, false}, requant_shift={0, 4, 8}, m_tiles_per_cta={1, 2, 4}.
    const std::vector<std::tuple<uint32_t, uint32_t, int32_t, uint32_t>> shapes = {
        {73, 97, 19, 4},
        {128, 128, 64, 4},
        {130, 97, 65, 2},
    };

    uint64_t seed = 202612;
    for (const auto& [rows, cols, k, rank] : shapes) {
        Rng rng(seed++);
        const int bound = (rank <= 2) ? 6 : 4;
        std::vector<int32_t> u(size_t(rows) * rank);
        std::vector<int16_t> v(size_t(cols) * rank);
        for (auto& e : u) e = rng.range_i8(-bound, bound);
        for (auto& e : v) e = rng.range_i8(-bound, bound);

        std::vector<uint32_t> rp(size_t(rows) + 1, 0);
        std::vector<uint32_t> ci;
        std::vector<int16_t> rv;
        std::vector<uint8_t> dense_a(size_t(rows) * cols);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                int32_t acc = 0;
                for (uint32_t t = 0; t < rank; ++t) {
                    acc += u[size_t(i) * rank + t] * int32_t(v[size_t(j) * rank + t]);
                }
                if ((i * 13 + j * 29) % 197 == 0) {
                    const int16_t delta = (i % 2 == 0) ? int16_t(11) : int16_t(-13);
                    ci.push_back(j);
                    rv.push_back(delta);
                    acc += delta;
                }
                NSE_REQUIRE(acc >= -128 && acc <= 127);
                dense_a[size_t(i) * cols + j] = nse::struct_detail::from_i8(acc);
            }
            rp[size_t(i) + 1] = uint32_t(ci.size());
        }

        const auto blob = build_raw_exact_lowrank_blob(
            rows, cols, rank, /*denominator=*/1, /*u_bytes=*/1, /*v_bytes=*/1,
            /*col_u16=*/true, u, v, rp, ci, rv);
        const ExactLowRankMatrix lr = ExactLowRankMatrix::deserialize(blob.data(), blob.size());

        const auto x_u8 = make_random_x(cols, uint32_t(k), seed++, /*extremes=*/true);
        const auto x_i8 = to_signed_x(x_u8);
        const auto y_dense = naive_dense_gemm(dense_a.data(), rows, cols, x_u8.data(), uint32_t(k));

        const uint32_t total_m_tiles = (rows + nse::kFusedLrTileM - 1) / nse::kFusedLrTileM;
        const uint32_t expected_gx = (uint32_t(k) + nse::kFusedLrTileK - 1) / nse::kFusedLrTileK;

        for (bool apply_relu : {true, false}) {
            for (uint32_t shift : {0u, 4u, 8u}) {
                const nse::FusedMlpEpilogueConfig ep{shift, apply_relu};
                for (int32_t mt : {1, 2, 4}) {
                    std::vector<int8_t> y_i8(size_t(rows) * size_t(k), int8_t(0x5a));
                    FusedCtaStats stats{};
                    nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(
                        lr, x_i8.data(), k, y_i8.data(), ep, mt, &stats);

                    const uint32_t expected_gy =
                        (total_m_tiles + uint32_t(mt) - 1) / uint32_t(mt);
                    NSE_REQUIRE(stats.grid_x == expected_gx);
                    NSE_REQUIRE(stats.grid_y == expected_gy);
                    NSE_REQUIRE(stats.kernel_launches == 1);
                    NSE_REQUIRE(stats.inter_kernel_syncs == 0);
                    NSE_REQUIRE(stats.global_z_bytes == 0);
                    NSE_REQUIRE(stats.smem_bytes_per_cta == 4096);
                    NSE_REQUIRE(stats.m_tiles_per_cta == uint32_t(mt));
                    NSE_REQUIRE(stats.z_projections_computed ==
                                uint64_t(expected_gx) * uint64_t(expected_gy));

                    for (size_t idx = 0; idx < y_i8.size(); ++idx) {
                        const int8_t expected =
                            reference_epilogue_requant_i8(y_dense[idx], shift, apply_relu);
                        if (y_i8[idx] != expected) {
                            std::cerr << "EPILOGUE I8 MISMATCH at idx=" << idx
                                      << " rows=" << rows << " cols=" << cols << " k=" << k
                                      << " relu=" << apply_relu << " shift=" << shift
                                      << " mt=" << mt << " got=" << int(y_i8[idx])
                                      << " expected=" << int(expected) << "\n";
                            std::abort();
                        }
                    }
                }
            }
        }
    }

    // 3) Invalid input rejection
    ExactLowRankMatrix empty_lr;
    std::vector<int8_t> dummy_x(16, 1);
    std::vector<int8_t> dummy_y(16, 0);
    expect_throws([&]() {
        nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(empty_lr, dummy_x.data(), 4, dummy_y.data());
    }, "epilogue empty lr");

    const auto a16 = make_lowrank_matrix(16, 16, 2, 121212, 0);
    ExactLowRankMatrix valid_lr;
    NSE_REQUIRE(ExactLowRankMatrix::try_encode(a16.data(), 16, 16, valid_lr, 2));
    expect_throws([&]() {
        nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(valid_lr, nullptr, 4, dummy_y.data());
    }, "epilogue null x");
    expect_throws([&]() {
        nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(valid_lr, dummy_x.data(), 4, nullptr);
    }, "epilogue null y");
    expect_throws([&]() {
        nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(valid_lr, dummy_x.data(), 0, dummy_y.data());
    }, "epilogue k <= 0");
    expect_throws([&]() {
        nse::fused_exact_lowrank_epilogue_i8_cta_cpu_sim(valid_lr, dummy_x.data(), 4, dummy_y.data(), {}, 0);
    }, "epilogue m_tiles_per_cta <= 0");

    std::cout << "[PASS] test_fused_epilogue_requant_i8_parity (M=73/N=97/K=19 & 128x128; relu=T/F; shift=0/4/8; m_tiles=1/2/4)\n";
}

void test_fused_mlp_2layer_cta_parity_and_stats() {
    struct MlpCase {
        uint32_t m1;
        uint32_t n1;
        uint32_t m2;
        int32_t k;
        uint32_t rank;
    };
    const std::vector<MlpCase> cases = {
        {73, 97, 69, 19, 4},
        {128, 128, 128, 64, 4},
    };

    uint64_t seed = 302612;
    for (const auto& tc : cases) {
        // Build Layer 1: ExactLowRank W1 (m1 x n1) with sparse residual
        Rng rng(seed++);
        std::vector<int32_t> u(size_t(tc.m1) * tc.rank);
        std::vector<int16_t> v(size_t(tc.n1) * tc.rank);
        for (auto& e : u) e = rng.range_i8(-4, 4);
        for (auto& e : v) e = rng.range_i8(-4, 4);

        std::vector<uint32_t> rp(size_t(tc.m1) + 1, 0);
        std::vector<uint32_t> ci;
        std::vector<int16_t> rv;
        std::vector<uint8_t> dense_w1(size_t(tc.m1) * tc.n1);
        for (uint32_t i = 0; i < tc.m1; ++i) {
            for (uint32_t j = 0; j < tc.n1; ++j) {
                int32_t acc = 0;
                for (uint32_t t = 0; t < tc.rank; ++t) {
                    acc += u[size_t(i) * tc.rank + t] * int32_t(v[size_t(j) * tc.rank + t]);
                }
                if ((i * 17 + j * 23) % 193 == 0) {
                    const int16_t delta = (i % 2 == 0) ? int16_t(9) : int16_t(-11);
                    ci.push_back(j);
                    rv.push_back(delta);
                    acc += delta;
                }
                NSE_REQUIRE(acc >= -128 && acc <= 127);
                dense_w1[size_t(i) * tc.n1 + j] = nse::struct_detail::from_i8(acc);
            }
            rp[size_t(i) + 1] = uint32_t(ci.size());
        }
        const auto w1_blob = build_raw_exact_lowrank_blob(
            tc.m1, tc.n1, tc.rank, 1, 1, 1, true, u, v, rp, ci, rv);
        const ExactLowRankMatrix w1 = ExactLowRankMatrix::deserialize(w1_blob.data(), w1_blob.size());

        // Build Layer 2: SparseCSR W2 (m2 x m1)
        const auto dense_w2 = make_sparse_matrix(
            tc.m2, tc.m1, seed++, /*nonzero_mod=*/20, /*empty_row_heavy=*/true, /*signed_extremes=*/true);
        const nse::SparseCsrMatrix w2 = nse::SparseCsrMatrix::encode(dense_w2.data(), tc.m2, tc.m1);

        const auto x_u8 = make_random_x(tc.n1, uint32_t(tc.k), seed++, /*extremes=*/true);
        const auto x_i8 = to_signed_x(x_u8);
        const auto h_dense_i64 = naive_dense_gemm(dense_w1.data(), tc.m1, tc.n1, x_u8.data(), uint32_t(tc.k));

        for (bool apply_relu : {true, false}) {
            for (uint32_t shift : {0u, 4u, 8u}) {
                // Dense 2-layer MLP reference
                std::vector<uint8_t> h_ref_u8(h_dense_i64.size());
                for (size_t idx = 0; idx < h_dense_i64.size(); ++idx) {
                    const int8_t q = reference_epilogue_requant_i8(h_dense_i64[idx], shift, apply_relu);
                    h_ref_u8[idx] = nse::struct_detail::from_i8(q);
                }
                const auto y_ref = naive_dense_gemm(
                    dense_w2.data(), tc.m2, tc.m1, h_ref_u8.data(), uint32_t(tc.k));

                const nse::FusedMlpEpilogueConfig ep{shift, apply_relu};
                for (int32_t mt : {1, 2, 4}) {
                    std::vector<int64_t> y_sim(size_t(tc.m2) * size_t(tc.k), -999999);
                    nse::FusedMlpCtaStats stats{};
                    nse::fused_mlp_2layer_cta_cpu_sim(
                        w1, w2, x_i8.data(), tc.k, y_sim.data(), ep, mt, &stats);

                    const uint64_t expected_unfused_inter =
                        uint64_t(tc.m1) * uint64_t(tc.k) * sizeof(int64_t);
                    const uint64_t expected_fused_inter =
                        uint64_t(tc.m1) * uint64_t(tc.k) * sizeof(int8_t);
                    NSE_REQUIRE(stats.unfused_intermediate_bytes == expected_unfused_inter);
                    NSE_REQUIRE(stats.fused_intermediate_bytes == expected_fused_inter);
                    NSE_REQUIRE(stats.intermediate_traffic_reduction == 8.0);
                    NSE_REQUIRE(stats.zero_global_weight_decompression);
                    NSE_REQUIRE(stats.layer1_global_bytes_read > 0);
                    NSE_REQUIRE(stats.layer1_global_bytes_written == expected_fused_inter);
                    NSE_REQUIRE(stats.layer2_global_bytes_read > 0);
                    NSE_REQUIRE(stats.layer2_global_bytes_written ==
                                uint64_t(tc.m2) * uint64_t(tc.k) * sizeof(int64_t));

                    NSE_REQUIRE(y_sim.size() == y_ref.size());
                    for (size_t idx = 0; idx < y_sim.size(); ++idx) {
                        if (y_sim[idx] != y_ref[idx]) {
                            std::cerr << "2-LAYER MLP MISMATCH at idx=" << idx
                                      << " m1=" << tc.m1 << " n1=" << tc.n1 << " m2=" << tc.m2
                                      << " k=" << tc.k << " relu=" << apply_relu << " shift=" << shift
                                      << " mt=" << mt << " sim=" << y_sim[idx]
                                      << " ref=" << y_ref[idx] << "\n";
                            std::abort();
                        }
                    }
                }
            }
        }
    }

    // Invalid input rejection
    const auto a16 = make_lowrank_matrix(16, 16, 2, 404123, 0);
    ExactLowRankMatrix w1_ok;
    NSE_REQUIRE(ExactLowRankMatrix::try_encode(a16.data(), 16, 16, w1_ok, 2));
    std::vector<uint8_t> sp_ok_dense(16 * 16, 0);
    sp_ok_dense[0] = 1;
    const auto w2_ok = nse::SparseCsrMatrix::encode(sp_ok_dense.data(), 16, 16);
    std::vector<uint8_t> sp_bad_dense(16 * 8, 0);
    sp_bad_dense[0] = 1;
    const auto w2_mismatch = nse::SparseCsrMatrix::encode(sp_bad_dense.data(), 16, 8);
    ExactLowRankMatrix empty_w1;
    nse::SparseCsrMatrix empty_w2;
    std::vector<int8_t> x16(16 * 4, 1);
    std::vector<int64_t> y16(16 * 4, 0);

    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(empty_w1, w2_ok, x16.data(), 4, y16.data());
    }, "mlp empty w1");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, empty_w2, x16.data(), 4, y16.data());
    }, "mlp empty w2");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, w2_mismatch, x16.data(), 4, y16.data());
    }, "mlp shape mismatch");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, w2_ok, nullptr, 4, y16.data());
    }, "mlp null x");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, w2_ok, x16.data(), 4, nullptr);
    }, "mlp null y");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, w2_ok, x16.data(), 0, y16.data());
    }, "mlp k <= 0");
    expect_throws([&]() {
        nse::fused_mlp_2layer_cta_cpu_sim(w1_ok, w2_ok, x16.data(), 4, y16.data(), {}, 0);
    }, "mlp m_tiles_per_cta <= 0");

    std::cout << "[PASS] test_fused_mlp_2layer_cta_parity_and_stats (ExactLowRank W1 + SparseCSR W2, exact 8.0x intermediate cut, 0 weight decomp)\n";
}


// ============================================================================
// H13b Fused 1-Kernel Flash-Compressed KV Attention CTA Simulator Tests
// ============================================================================

void test_h13b_fused_compressed_kv_attention_cta_parity_and_stats() {
    struct KvCase {
        uint32_t seq_len;
        uint32_t d_head;
        uint32_t q_tokens;
        uint32_t rank;
        int64_t denom;
        uint32_t kv_tile_s;
        uint32_t shift_right;
    };
    const std::vector<KvCase> cases = {
        {137, 73, 19, 4, 1, 64, 8},
        {137, 73, 19, 2, 3, 37, 6},
        {256, 64, 16, 4, 1, 64, 8},
        {192, 64, 70, 4, 1, 64, 8}, // exercises multi-Q-tile CTA loop (q_tokens > 64)
    };

    uint64_t seed = 202613;
    for (const auto& tc : cases) {
        Rng rng(seed++);

        // Construct K (seq_len x d_head) as ExactLowRank (U_K * V_K^T / D + R_K)
        std::vector<int32_t> u_k(size_t(tc.seq_len) * tc.rank);
        std::vector<int16_t> v_k(size_t(tc.d_head) * tc.rank);
        if (tc.denom == 1) {
            const int bound = (tc.rank <= 2) ? 6 : 4;
            for (auto& e : u_k) e = rng.range_i8(-bound, bound);
            for (auto& e : v_k) e = rng.range_i8(-bound, bound);
        } else {
            // Ensure exact divisibility by denom = 3 with rank = 2
            for (uint32_t s = 0; s < tc.seq_len; ++s) {
                u_k[size_t(s) * tc.rank + 0] = 3 * rng.range_i8(-4, 4) + 1;
                u_k[size_t(s) * tc.rank + 1] = 3 * rng.range_i8(-4, 4) - 1;
            }
            for (uint32_t d = 0; d < tc.d_head; ++d) {
                v_k[size_t(d) * tc.rank + 0] = int16_t(3 * rng.range_i8(-4, 4) + 1);
                v_k[size_t(d) * tc.rank + 1] = int16_t(3 * rng.range_i8(-4, 4) + 1);
            }
        }

        std::vector<uint32_t> rk_row_ptr(size_t(tc.seq_len) + 1, 0);
        std::vector<uint32_t> rk_col_idx;
        std::vector<int16_t> rk_values;
        std::vector<uint8_t> dense_k(size_t(tc.seq_len) * tc.d_head, 0);
        for (uint32_t s = 0; s < tc.seq_len; ++s) {
            for (uint32_t d = 0; d < tc.d_head; ++d) {
                int64_t acc = 0;
                for (uint32_t t = 0; t < tc.rank; ++t) {
                    acc += int64_t(u_k[size_t(s) * tc.rank + t]) *
                           int64_t(v_k[size_t(d) * tc.rank + t]);
                }
                NSE_REQUIRE((acc % tc.denom) == 0);
                int64_t val = acc / tc.denom;
                // ~2% sparse residual outliers
                if ((s * 17 + d * 31) % 53 == 0) {
                    const int16_t delta = (s % 2 == 0) ? int16_t(9) : int16_t(-11);
                    rk_col_idx.push_back(d);
                    rk_values.push_back(delta);
                    val += delta;
                }
                NSE_REQUIRE(val >= -128 && val <= 127);
                dense_k[size_t(s) * tc.d_head + d] = nse::struct_detail::from_i8(int32_t(val));
            }
            rk_row_ptr[size_t(s) + 1] = uint32_t(rk_col_idx.size());
        }

        const nse::ExactLowRankDeviceView k_view = nse::make_exact_lowrank_view(
            tc.seq_len, tc.d_head, tc.rank, tc.denom,
            u_k.data(), v_k.data(),
            rk_values.empty() ? nullptr : rk_row_ptr.data(),
            rk_values.empty() ? nullptr : rk_col_idx.data(),
            rk_values.empty() ? nullptr : rk_values.data(),
            uint32_t(rk_values.size()));

        // Construct V^T (d_head x seq_len) as ~90%-sparse SparseCSR with empty rows & signed extremes
        const auto dense_vt = make_sparse_matrix(
            tc.d_head, tc.seq_len, seed++, /*nonzero_mod=*/12,
            /*empty_row_heavy=*/true, /*signed_extremes=*/true);
        std::vector<uint32_t> vt_row_ptr(size_t(tc.d_head) + 1, 0);
        std::vector<uint32_t> vt_col_idx;
        std::vector<int8_t> vt_values;
        for (uint32_t d = 0; d < tc.d_head; ++d) {
            for (uint32_t s = 0; s < tc.seq_len; ++s) {
                const int8_t val = nse::struct_detail::to_i8(dense_vt[size_t(d) * tc.seq_len + s]);
                if (val != 0) {
                    vt_col_idx.push_back(s);
                    vt_values.push_back(val);
                }
            }
            vt_row_ptr[size_t(d) + 1] = uint32_t(vt_col_idx.size());
        }
        const nse::SparseCsrDeviceView vt_view = nse::make_sparse_csr_view(
            tc.d_head, tc.seq_len, uint32_t(vt_values.size()),
            vt_row_ptr.data(),
            vt_values.empty() ? nullptr : vt_col_idx.data(),
            vt_values.empty() ? nullptr : vt_values.data());

        // Construct Q^T (d_head x q_tokens) with signed extremes
        const auto q_u8 = make_random_x(tc.d_head, tc.q_tokens, seed++, /*extremes=*/true);
        const auto q_i8 = to_signed_x(q_u8);

        // Dense 2-pass reference stage 1: S = K_dense * Q^T
        const auto s_dense_i64 = naive_dense_gemm(
            dense_k.data(), tc.seq_len, tc.d_head, q_u8.data(), tc.q_tokens);

        for (bool apply_relu : {true, false}) {
            // Dense 2-pass reference stage 2: P_i8 = requant(S), O = V_T_dense * P_i8
            std::vector<uint8_t> p_ref_u8(s_dense_i64.size());
            for (size_t idx = 0; idx < s_dense_i64.size(); ++idx) {
                const int8_t p_val =
                    reference_epilogue_requant_i8(s_dense_i64[idx], tc.shift_right, apply_relu);
                p_ref_u8[idx] = nse::struct_detail::from_i8(p_val);
            }
            const auto out_ref = naive_dense_gemm(
                dense_vt.data(), tc.d_head, tc.seq_len, p_ref_u8.data(), tc.q_tokens);

            nse::FusedCompressedKvAttentionConfig cfg{};
            cfg.seq_len = tc.seq_len;
            cfg.d_head = tc.d_head;
            cfg.q_tokens = tc.q_tokens;
            cfg.shift_right = tc.shift_right;
            cfg.apply_relu = apply_relu;
            cfg.kv_tile_s = tc.kv_tile_s;

            std::vector<int64_t> out_sim(size_t(tc.d_head) * tc.q_tokens, -777777);
            nse::FusedCompressedKvAttentionStats stats{};
            nse::fused_compressed_kv_attention_cta_cpu_sim(
                k_view, vt_view, q_i8.data(), cfg, out_sim.data(), &stats);

            const uint64_t expected_written =
                uint64_t(tc.d_head) * uint64_t(tc.q_tokens) * sizeof(int64_t);
            const uint64_t expected_avoided_score =
                uint64_t(tc.seq_len) * uint64_t(tc.q_tokens) * sizeof(int64_t);
            const uint64_t expected_naive_read =
                (uint64_t(tc.seq_len) * uint64_t(tc.d_head) * 2u +
                 uint64_t(tc.d_head) * uint64_t(tc.q_tokens)) * sizeof(int8_t) +
                expected_avoided_score;

            NSE_REQUIRE(stats.zero_global_kv_decompression == true);
            NSE_REQUIRE(stats.zero_global_score_matrix_writeback == true);
            NSE_REQUIRE(stats.global_bytes_written == expected_written);
            NSE_REQUIRE(stats.avoided_score_matrix_bytes == expected_avoided_score);
            NSE_REQUIRE(stats.naive_dense_kv_bytes_read == expected_naive_read);
            NSE_REQUIRE(stats.smem_bytes_used > 0 && stats.smem_bytes_used <= 49152);
            NSE_REQUIRE(stats.global_bytes_read < stats.naive_dense_kv_bytes_read);

            NSE_REQUIRE(out_sim.size() == out_ref.size());
            for (size_t idx = 0; idx < out_sim.size(); ++idx) {
                if (out_sim[idx] != out_ref[idx]) {
                    std::cerr << "H13b KV ATTENTION MISMATCH at idx=" << idx
                              << " seq_len=" << tc.seq_len << " d_head=" << tc.d_head
                              << " q_tokens=" << tc.q_tokens << " relu=" << apply_relu
                              << " sim=" << out_sim[idx] << " ref=" << out_ref[idx] << "\n";
                    std::abort();
                }
            }

            if (apply_relu && tc.denom == 1 && tc.kv_tile_s == 64 &&
                ((tc.seq_len == 137 && tc.d_head == 73 && tc.q_tokens == 19) ||
                 (tc.seq_len == 256 && tc.d_head == 64 && tc.q_tokens == 16))) {
                std::cout << "  [H13b CTA stats L=" << tc.seq_len
                          << ", d_head=" << tc.d_head
                          << ", q_tokens=" << tc.q_tokens
                          << "] global_bytes_read=" << stats.global_bytes_read
                          << ", naive_dense_kv_bytes_read=" << stats.naive_dense_kv_bytes_read
                          << ", global_bytes_written=" << stats.global_bytes_written
                          << ", avoided_score_matrix_bytes=" << stats.avoided_score_matrix_bytes
                          << ", smem_bytes_used=" << stats.smem_bytes_used
                          << ", zero_kv_decomp=" << stats.zero_global_kv_decompression
                          << ", zero_score_wb=" << stats.zero_global_score_matrix_writeback
                          << "\n";
            }
        }
    }

    // Negative / invalid input rejection
    std::vector<int32_t> u4(16 * 2, 1);
    std::vector<int16_t> v4(8 * 2, 1);
    const auto k_ok = nse::make_exact_lowrank_view(16, 8, 2, 1, u4.data(), v4.data());
    std::vector<uint32_t> rp_ok(9, 0);
    const auto vt_ok = nse::make_sparse_csr_view(8, 16, 0, rp_ok.data(), nullptr, nullptr);
    std::vector<int8_t> q_ok(8 * 4, 1);
    std::vector<int64_t> out_ok(8 * 4, 0);
    nse::FusedCompressedKvAttentionConfig cfg_ok{16, 8, 4, 8, true, 64};

    expect_throws([&]() {
        nse::FusedCompressedKvAttentionConfig bad = cfg_ok;
        bad.kv_tile_s = 0;
        nse::fused_compressed_kv_attention_cta_cpu_sim(k_ok, vt_ok, q_ok.data(), bad, out_ok.data());
    }, "h13b kv_tile_s == 0");
    expect_throws([&]() {
        nse::fused_compressed_kv_attention_cta_cpu_sim(k_ok, vt_ok, nullptr, cfg_ok, out_ok.data());
    }, "h13b null q");
    expect_throws([&]() {
        nse::fused_compressed_kv_attention_cta_cpu_sim(k_ok, vt_ok, q_ok.data(), cfg_ok, nullptr);
    }, "h13b null out");
    expect_throws([&]() {
        nse::FusedCompressedKvAttentionConfig bad = cfg_ok;
        bad.seq_len = 32; // mismatch with k_ok.rows == 16
        nse::fused_compressed_kv_attention_cta_cpu_sim(k_ok, vt_ok, q_ok.data(), bad, out_ok.data());
    }, "h13b seq_len mismatch");
    expect_throws([&]() {
        nse::FusedCompressedKvAttentionConfig bad = cfg_ok;
        bad.kv_tile_s = 20000; // exceeds 48 KiB SMEM budget
        nse::fused_compressed_kv_attention_cta_cpu_sim(k_ok, vt_ok, q_ok.data(), bad, out_ok.data());
    }, "h13b smem overflow > 48 KiB");

    std::cout << "[PASS] test_h13b_fused_compressed_kv_attention_cta_parity_and_stats (137x73x19, 256x64x16, 192x64x70; relu=T/F; D=1,3)\n";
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
    test_fused_byteplane_mixed_constant_dense_and_stats();
    test_fused_byteplane_all_constant_all_dense_sparse_and_lowrank();
    test_select_fused_byteplane_m_tiles_per_cta_and_errors();
    test_fused_sparse_csr_parity_and_stats();
    test_fused_qkv_shared_x_parity_and_traffic();
    test_select_fused_sparse_csr_m_tiles_per_cta_and_errors();
    test_fused_epilogue_requant_i8_parity();
    test_fused_mlp_2layer_cta_parity_and_stats();
    test_h13b_fused_compressed_kv_attention_cta_parity_and_stats();
    std::cout << "ALL H8a/H9b/H10b/H11b/H12b/H13b FUSED STRUCTURED CTA TESTS PASSED!\n";
    return 0;
}
