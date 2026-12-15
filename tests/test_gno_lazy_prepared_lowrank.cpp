#include "nse/gno_cvas.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)

namespace {

std::vector<int64_t> dense_gemm_ref(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                    const std::vector<uint8_t>& X, uint32_t K) {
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

std::vector<uint8_t> make_neural_like(uint32_t rows, uint32_t cols, nse::Model& out_model) {
    out_model = nse::Model{};
    out_model.w[1][7] = 1;
    out_model.w[3][0] = 1;
    out_model.w[5][4] = 1;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) {
        plain[i] = nse::coordinate_predict(out_model, i);
        if ((i % 97) == 0) plain[i] ^= 0x05u;
    }
    return plain;
}

std::vector<uint8_t> make_bf16_like(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 2) {
        out[i] = uint8_t((i >> 4) & 0x0Fu);
        if (i + 1 < out.size()) out[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
    }
    return out;
}

std::vector<uint8_t> make_fp32_like(uint32_t rows, uint32_t cols, uint32_t seed) {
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

std::vector<uint8_t> make_sparse_like(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) {
        if ((rng() % 50) == 0) out[i] = uint8_t(1u + (rng() % 127u));
    }
    return out;
}

std::vector<uint8_t> make_blocklz_like(uint32_t rows, uint32_t cols) {
    static constexpr const char kPattern[] =
        "struct GnoExtentDesc { uint64_t arena_offset; uint32_t compressed_bytes; };\n";
    const size_t plen = sizeof(kPattern) - 1u;
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = uint8_t(kPattern[i % plen]);
    }
    return out;
}

std::vector<uint8_t> make_random_like(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (auto& b : out) b = uint8_t(rng());
    return out;
}

std::vector<uint8_t> make_lowrank_like(uint32_t rows, uint32_t cols, int variant = 0) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const int u1 = int(r / 16) - 4;
        const int u2 = int(r % 4) - 2;
        for (uint32_t c = 0; c < cols; ++c) {
            const int v1 = (variant == 0) ? (int(c / 32) - 4) : (int((c + 17) / 32) - 3);
            const int v2 = (variant == 0) ? (int(c % 8) - 4) : (int((c * 3u) % 7u) - 3);
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            out[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    return out;
}

// Construct a distinct byte vector with the exact same IEEE CRC-32 as `base`.
std::vector<int8_t> make_crc32_collision_basis(const std::vector<int8_t>& base) {
    NSE_CHECK(base.size() >= 16u);
    std::vector<uint8_t> orig(base.size());
    std::memcpy(orig.data(), base.data(), base.size());
    const uint32_t target_crc = nse::crc32(orig.data(), uint32_t(orig.size()));

    std::vector<uint8_t> mod = orig;
    mod[12] ^= 0x5Au;
    const uint32_t c0 = nse::crc32(mod.data(), uint32_t(mod.size()));
    const uint32_t rhs = c0 ^ target_crc;

    std::array<uint32_t, 32> col_delta{};
    for (uint32_t b = 0; b < 32u; ++b) {
        std::vector<uint8_t> tmp = mod;
        tmp[b >> 3] ^= uint8_t(1u << (b & 7u));
        col_delta[b] = nse::crc32(tmp.data(), uint32_t(tmp.size())) ^ c0;
    }

    std::array<uint32_t, 32> rows{};
    std::array<uint8_t, 32> rvec{};
    for (uint32_t r = 0; r < 32u; ++r) {
        uint32_t mask = 0u;
        for (uint32_t c = 0; c < 32u; ++c) {
            if ((col_delta[c] >> r) & 1u) mask |= (1u << c);
        }
        rows[r] = mask;
        rvec[r] = uint8_t((rhs >> r) & 1u);
    }

    for (uint32_t col = 0; col < 32u; ++col) {
        uint32_t piv = col;
        while (piv < 32u && (((rows[piv] >> col) & 1u) == 0u)) ++piv;
        NSE_CHECK(piv < 32u);
        if (piv != col) {
            std::swap(rows[piv], rows[col]);
            std::swap(rvec[piv], rvec[col]);
        }
        for (uint32_t r = 0; r < 32u; ++r) {
            if (r != col && ((rows[r] >> col) & 1u)) {
                rows[r] ^= rows[col];
                rvec[r] ^= rvec[col];
            }
        }
    }

    for (uint32_t b = 0; b < 32u; ++b) {
        if (rvec[b]) mod[b >> 3] ^= uint8_t(1u << (b & 7u));
    }
    NSE_CHECK(mod != orig);
    NSE_CHECK(nse::crc32(mod.data(), uint32_t(mod.size())) == target_crc);
    std::vector<int8_t> out(mod.size());
    std::memcpy(out.data(), mod.data(), mod.size());
    return out;
}

void test_lazy_plane_materialization() {
    const uint32_t rows = 128, cols = 256, K = 8;
    std::vector<uint8_t> X(size_t(cols) * K);
    std::mt19937 rng(1337);
    for (auto& v : X) v = uint8_t(rng());

    nse::GnoCvasAdapter adapter(2 << 20);

    // 0. Fresh PreparedGemmInput must have ZERO planes materialized upfront
    {
        const auto fresh = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        NSE_CHECK(fresh.valid());
        NSE_CHECK(fresh.ready_mask == 0u);
        NSE_CHECK(!fresh.has_full_prefix());
        NSE_CHECK(!fresh.has_stride2_prefix());
        NSE_CHECK(!fresh.has_stride4_prefix());
        NSE_CHECK(fresh.materialized_plane_count() == 0u);
        NSE_CHECK(fresh.prefix_full.empty());
        NSE_CHECK(fresh.prefix_even.empty());
        NSE_CHECK(fresh.prefix_odd.empty());
        for (uint32_t l = 0; l < 4u; ++l) NSE_CHECK(fresh.prefix_mod4[l].empty());
    }

    // 1. Neural-only job builds ONLY full plane (stride-2 and stride-4 stay empty)
    nse::Model neural_model{};
    const auto neural_plain = make_neural_like(rows, cols, neural_model);
    const auto h_neural = adapter.admit_hybrid_object(
        0u, neural_plain, rows, cols, nse::kGnoRightsAll, {neural_model}, {nse::kCoordinateModel});
    {
        const auto cs = adapter.object_codec_summary(h_neural, 0u);
        NSE_CHECK(cs.neural_pages > 0u && cs.byte_plane_direct_pages == 0u && cs.byte_plane_direct4_pages == 0u);

        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        std::vector<int64_t> y;
        adapter.submit_gemm_job_prepared(0u, h_neural, prep, y);
        NSE_CHECK(y == dense_gemm_ref(neural_plain, rows, cols, X, K));
        NSE_CHECK(prep.has_full_prefix());
        NSE_CHECK(!prep.has_stride2_prefix());
        NSE_CHECK(!prep.has_stride4_prefix());
        NSE_CHECK(prep.materialized_plane_count() == 1u);
        NSE_CHECK(!prep.prefix_full.empty());
        NSE_CHECK(prep.prefix_even.empty());
        NSE_CHECK(prep.prefix_odd.empty());
        for (uint32_t l = 0; l < 4u; ++l) NSE_CHECK(prep.prefix_mod4[l].empty());
    }

    // 2. BytePlaneDirect-only job builds ONLY stride-2 (full and stride-4 stay empty)
    const auto bf16_plain = make_bf16_like(rows, cols, 2001);
    const auto h_bp2 = adapter.admit_hybrid_object(1u, bf16_plain, rows, cols, nse::kGnoRightsAll);
    {
        const auto cs = adapter.object_codec_summary(h_bp2, 1u);
        NSE_CHECK(cs.byte_plane_direct_pages > 0u && cs.neural_pages == 0u && cs.byte_plane_direct4_pages == 0u);

        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        std::vector<int64_t> y;
        adapter.submit_gemm_job_prepared(1u, h_bp2, prep, y);
        NSE_CHECK(y == dense_gemm_ref(bf16_plain, rows, cols, X, K));
        NSE_CHECK(!prep.has_full_prefix());
        NSE_CHECK(prep.has_stride2_prefix());
        NSE_CHECK(!prep.has_stride4_prefix());
        NSE_CHECK(prep.materialized_plane_count() == 2u);
        NSE_CHECK(prep.prefix_full.empty());
        NSE_CHECK(!prep.prefix_even.empty());
        NSE_CHECK(!prep.prefix_odd.empty());
        for (uint32_t l = 0; l < 4u; ++l) NSE_CHECK(prep.prefix_mod4[l].empty());
    }

    // 3. BytePlaneDirect4-only job builds ONLY stride-4 (full and stride-2 stay empty)
    const auto fp32_plain = make_fp32_like(rows, cols, 3001);
    const auto h_bp4 = adapter.admit_hybrid_object(2u, fp32_plain, rows, cols, nse::kGnoRightsAll);
    {
        const auto cs = adapter.object_codec_summary(h_bp4, 2u);
        NSE_CHECK(cs.byte_plane_direct4_pages > 0u && cs.neural_pages == 0u && cs.byte_plane_direct_pages == 0u);

        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        std::vector<int64_t> y;
        adapter.submit_gemm_job_prepared(2u, h_bp4, prep, y);
        NSE_CHECK(y == dense_gemm_ref(fp32_plain, rows, cols, X, K));
        NSE_CHECK(!prep.has_full_prefix());
        NSE_CHECK(!prep.has_stride2_prefix());
        NSE_CHECK(prep.has_stride4_prefix());
        NSE_CHECK(prep.materialized_plane_count() == 4u);
        NSE_CHECK(prep.prefix_full.empty());
        NSE_CHECK(prep.prefix_even.empty());
        NSE_CHECK(prep.prefix_odd.empty());
        for (uint32_t l = 0; l < 4u; ++l) NSE_CHECK(!prep.prefix_mod4[l].empty());
    }

    // 4. SparsePage-only job builds ZERO prefix planes
    const auto sparse_plain = make_sparse_like(rows, cols, 4001);
    const auto h_sp = adapter.admit_hybrid_object(3u, sparse_plain, rows, cols, nse::kGnoRightsAll);
    {
        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        std::vector<int64_t> y;
        adapter.submit_gemm_job_prepared(3u, h_sp, prep, y);
        NSE_CHECK(y == dense_gemm_ref(sparse_plain, rows, cols, X, K));
        NSE_CHECK(prep.ready_mask == 0u);
        NSE_CHECK(prep.materialized_plane_count() == 0u);
    }

    // 5. Mixed-codec reuse builds ONLY the planes actually touched (step-by-step)
    {
        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        std::vector<int64_t> y;

        // Touch Neural -> full only (1 plane)
        adapter.submit_gemm_job_prepared(0u, h_neural, prep, y);
        NSE_CHECK(prep.materialized_plane_count() == 1u);
        NSE_CHECK(prep.has_full_prefix() && !prep.has_stride2_prefix() && !prep.has_stride4_prefix());

        // Touch BytePlaneDirect -> full + stride-2 (3 planes; stride-4 still empty!)
        adapter.submit_gemm_job_prepared(1u, h_bp2, prep, y);
        NSE_CHECK(prep.materialized_plane_count() == 3u);
        NSE_CHECK(prep.has_full_prefix() && prep.has_stride2_prefix() && !prep.has_stride4_prefix());
        for (uint32_t l = 0; l < 4u; ++l) NSE_CHECK(prep.prefix_mod4[l].empty());

        // Touch BytePlaneDirect4 -> all 7 planes now materialized
        adapter.submit_gemm_job_prepared(2u, h_bp4, prep, y);
        NSE_CHECK(prep.materialized_plane_count() == 7u);
        NSE_CHECK(prep.has_full_prefix() && prep.has_stride2_prefix() && prep.has_stride4_prefix());
    }

    adapter.retire_object(h_neural, 0u);
    adapter.retire_object(h_bp2, 1u);
    adapter.retire_object(h_bp4, 2u);
    adapter.retire_object(h_sp, 3u);
}

void test_shared_basis_lowrank_vx_cache() {
    const uint32_t rows = 128, cols = 256; // 32,768 B = 8 pages
    const auto base_lr = make_lowrank_like(rows, cols, 0);
    const uint32_t num_pages = uint32_t(base_lr.size() / nse::kGnoPageSize);
    NSE_CHECK(num_pages == 8u);

    nse::GnoCvasAdapter adapter(4 << 20);
    adapter.set_enable_page_dedup(true);

    // Admit 8 objects across 4 ASIDs (2 objects per ASID) sharing the exact same LowRank basis V,
    // each with a unique 1-byte CoW delta so all 8 objects have distinct outputs.
    std::array<nse::GnoHandle, 8> handles{};
    std::array<uint32_t, 8> asids{};
    std::array<std::vector<uint8_t>, 8> plains{};
    for (uint32_t i = 0; i < 8u; ++i) {
        asids[i] = i % 4u;
        handles[i] = adapter.admit_hybrid_object(asids[i], base_lr, rows, cols, nse::kGnoRightsAll);
        const auto cs = adapter.object_codec_summary(handles[i], asids[i]);
        NSE_CHECK(cs.lowrank_pages == num_pages);

        plains[i] = base_lr;
        const uint32_t pidx = i % num_pages;
        std::vector<uint8_t> mod(base_lr.begin() + size_t(pidx) * nse::kGnoPageSize,
                                 base_lr.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
        mod[(i * 23u + 5u) % nse::kGnoPageSize] ^= uint8_t(0x13u + i);
        (void)adapter.update_page_cow(handles[i], asids[i], pidx, mod);
        std::copy(mod.begin(), mod.end(), plains[i].begin() + size_t(pidx) * nse::kGnoPageSize);
    }

    // Admit a 9th object on ASID 4 with a DIFFERENT LowRank basis V'
    const auto diff_lr = make_lowrank_like(rows, cols, 1);
    const auto h_diff = adapter.admit_hybrid_object(4u, diff_lr, rows, cols, nse::kGnoRightsAll);
    NSE_CHECK(adapter.object_codec_summary(h_diff, 4u).lowrank_pages == num_pages);

    std::mt19937 rng(5150);
    for (uint32_t K : {1u, 5u, 8u, 16u}) {
        std::vector<uint8_t> X(size_t(cols) * K);
        for (auto& v : X) v = uint8_t(rng());

        const uint64_t tel_hits_before = adapter.stats().lowrank_vx_hits;
        const uint64_t tel_misses_before = adapter.stats().lowrank_vx_misses;

        const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        for (uint32_t i = 0; i < 8u; ++i) {
            std::vector<int64_t> y_got;
            adapter.submit_gemm_job_prepared(asids[i], handles[i], prep, y_got);
            const auto y_ref = dense_gemm_ref(plains[i], rows, cols, X, K);
            NSE_CHECK(y_got == y_ref);
        }

        // V * X must be computed ONLY ONCE across all 8 objects (1 miss, 7 hits, 0 prefix planes!)
        NSE_CHECK(prep.lowrank_vx_misses == 1u);
        NSE_CHECK(prep.lowrank_vx_hits == 7u);
        NSE_CHECK(prep.lowrank_vx_cache_entries() == 1u);
        NSE_CHECK(prep.materialized_plane_count() == 0u);
        NSE_CHECK(adapter.stats().lowrank_vx_misses == tel_misses_before + 1u);
        NSE_CHECK(adapter.stats().lowrank_vx_hits == tel_hits_before + 7u);

        // Different-basis object MUST miss the cache (no false sharing) and produce bit-exact output
        std::vector<int64_t> y_diff;
        adapter.submit_gemm_job_prepared(4u, h_diff, prep, y_diff);
        NSE_CHECK(y_diff == dense_gemm_ref(diff_lr, rows, cols, X, K));
        NSE_CHECK(prep.lowrank_vx_misses == 2u);
        NSE_CHECK(prep.lowrank_vx_hits == 7u);
        NSE_CHECK(prep.lowrank_vx_cache_entries() == 2u);

        // Async overload sharing std::shared_ptr<const PreparedGemmInput> also hits cache
        auto shared_prep = std::make_shared<nse::PreparedGemmInput>(
            nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K));
        std::array<uint64_t, 4> jids{};
        for (uint32_t i = 0; i < 4u; ++i) {
            jids[i] = adapter.submit_gemm_job_prepared(handles[i], asids[i], 0u, shared_prep);
        }
        adapter.drain_scheduler();
        NSE_CHECK(shared_prep->lowrank_vx_misses == 1u);
        NSE_CHECK(shared_prep->lowrank_vx_hits == 3u);
        for (uint32_t i = 0; i < 4u; ++i) {
            const auto* rec = adapter.find_completed_job(jids[i]);
            NSE_CHECK(rec && rec->published && rec->output == dense_gemm_ref(plains[i], rows, cols, X, K));
        }

        // Direct CRC-32 collision safety test on LowRankBasisKey: same (rank, cols, denom, raw_denom, crc32(V)),
        // different V bytes MUST NOT collide and MUST compute distinct exact V * X!
        nse::gno_hybrid::GnoLowRankBasis b1 =
            nse::gno_hybrid::fit_exact_lowrank_basis(base_lr.data(), rows, cols, 4u);
        NSE_CHECK(b1.valid);
        nse::gno_hybrid::GnoLowRankBasis b2 = b1;
        b2.V = make_crc32_collision_basis(b1.V);

        const auto prep_col = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
        bool hit1 = true, hit2 = true, hit3 = false;
        auto e1 = prep_col.get_or_compute_lowrank_vx(b1, &hit1);
        auto e2 = prep_col.get_or_compute_lowrank_vx(b2, &hit2);
        auto e3 = prep_col.get_or_compute_lowrank_vx(b2, &hit3);
        NSE_CHECK(!hit1 && !hit2 && hit3);
        NSE_CHECK(e1 != e2 && e3 == e2);
        NSE_CHECK(prep_col.lowrank_vx_cache.size() == 1u); // Same hash bucket!
        NSE_CHECK(prep_col.lowrank_vx_cache_entries() == 2u);
        NSE_CHECK(e1->vx != e2->vx);
    }

    for (uint32_t i = 0; i < 8u; ++i) adapter.retire_object(handles[i], asids[i]);
    adapter.retire_object(h_diff, 4u);
    NSE_CHECK(adapter.arena_stats().used_bytes == 0u);
    NSE_CHECK(adapter.live_extent_count() == 0u);
}

void test_parity_all_codecs_mod4_and_k_tiles() {
    struct Shape {
        uint32_t rows;
        uint32_t cols;
    };
    const std::vector<Shape> shapes = {
        {80, 64}, // cols % 4 == 0
        {77, 65}, // cols % 4 == 1
        {78, 66}, // cols % 4 == 2
        {79, 67}, // cols % 4 == 3
    };
    const std::array<uint32_t, 4> ks = {1u, 5u, 8u, 16u};
    std::mt19937 rng(9876);

    auto verify = [&](const std::string& label, const std::vector<uint8_t>& plain,
                      uint32_t rows, uint32_t cols,
                      const std::vector<nse::Model>& models,
                      const std::vector<uint8_t>& types,
                      uint32_t expected_planes) {
        nse::GnoCvasAdapter adapter(1 << 20);
        const auto h = adapter.admit_hybrid_object(0u, plain, rows, cols, nse::kGnoRightsAll, models, types);
        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_dense = dense_gemm_ref(plain, rows, cols, X, K);

            const uint64_t j_std = adapter.submit_gemm_job(h, 0u, 0u, X, K);
            adapter.drain_scheduler();
            const auto* r_std = adapter.find_completed_job(j_std);
            NSE_CHECK(r_std && r_std->published && r_std->output == y_dense);

            const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, K);
            std::vector<int64_t> y_prep;
            adapter.submit_gemm_job_prepared(0u, h, prep, y_prep);
            if (y_prep != y_dense) {
                throw std::runtime_error("Parity mismatch on " + label + " K=" + std::to_string(K));
            }
            NSE_CHECK(prep.materialized_plane_count() == expected_planes);
        }
        adapter.retire_object(h, 0u);
    };

    for (const auto& sh : shapes) {
        nse::Model cm{};
        const auto neural_plain = make_neural_like(sh.rows, sh.cols, cm);
        verify("Neural", neural_plain, sh.rows, sh.cols, {cm}, {nse::kCoordinateModel}, 1u);
        verify("BytePlaneDirect", make_bf16_like(sh.rows, sh.cols, 100 + sh.cols), sh.rows, sh.cols, {}, {}, 2u);
        verify("BytePlaneDirect4", make_fp32_like(sh.rows, sh.cols, 200 + sh.cols), sh.rows, sh.cols, {}, {}, 4u);
        verify("SparsePage", make_sparse_like(sh.rows, sh.cols, 300 + sh.cols), sh.rows, sh.cols, {}, {}, 0u);
        verify("BlockLz", make_blocklz_like(sh.rows, sh.cols), sh.rows, sh.cols, {}, {}, 0u);
        verify("Raw", make_random_like(sh.rows, sh.cols, 400 + sh.cols), sh.rows, sh.cols, {}, {}, 0u);
    }

    // LowRank across K in {1, 5, 8, 16}
    verify("LowRank", make_lowrank_like(64, 256, 0), 64, 256, {}, {}, 0u);
}

} // namespace

int main() {
    try {
        test_lazy_plane_materialization();
        test_shared_basis_lowrank_vx_cache();
        test_parity_all_codecs_mod4_and_k_tiles();
        std::cout << "test_gno_lazy_prepared_lowrank: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_gno_lazy_prepared_lowrank FAIL: " << e.what() << '\n';
        return 1;
    }
}
