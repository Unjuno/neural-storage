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

std::vector<uint8_t> make_lowrank_like(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const int u1 = int(r / 16) - 4;
        const int u2 = int(r % 4) - 2;
        for (uint32_t c = 0; c < cols; ++c) {
            const int v1 = int(c / 32) - 4;
            const int v2 = int(c % 8) - 4;
            int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            out[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    return out;
}

// Construct a distinct 4096-byte page with the EXACT same IEEE CRC-32 as `base`
// by solving the 32x32 GF(2) linear map on bytes [0..3] after flipping byte [100].
std::vector<uint8_t> make_crc32_collision_page(const std::vector<uint8_t>& base) {
    NSE_CHECK(base.size() == nse::kGnoPageSize);
    const uint32_t target_crc = nse::crc32(base.data(), uint32_t(base.size()));

    std::vector<uint8_t> mod = base;
    mod[100] ^= 0x5Au; // Guarantee distinct bytes outside the 4-byte patch region
    const uint32_t c0 = nse::crc32(mod.data(), uint32_t(mod.size()));
    const uint32_t rhs = c0 ^ target_crc;

    // Build 32 basis vectors: effect of flipping bit b (0..31) in mod[0..3] on crc32(mod)
    std::array<uint32_t, 32> col_delta{};
    for (uint32_t b = 0; b < 32u; ++b) {
        std::vector<uint8_t> tmp = mod;
        tmp[b >> 3] ^= uint8_t(1u << (b & 7u));
        col_delta[b] = nse::crc32(tmp.data(), uint32_t(tmp.size())) ^ c0;
    }

    // Solve A * x = rhs over GF(2), where column j of A is col_delta[j]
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

    // Gaussian elimination over GF(2)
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
    NSE_CHECK(mod != base);
    NSE_CHECK(nse::crc32(mod.data(), uint32_t(mod.size())) == target_crc);
    return mod;
}

void test_multi_asid_dedup_cow_and_compaction() {
    const uint32_t rows = 256, cols = 512; // 131,072 B = 32 pages
    const auto base_plain = make_fp32_like(rows, cols, 9001);
    const uint32_t num_pages = uint32_t(base_plain.size() / nse::kGnoPageSize);
    NSE_CHECK(num_pages == 32u);

    // 1. Baseline (dedup disabled): 4 ASIDs allocate 4x physical arena bytes
    nse::GnoCvasAdapter no_dedup(1 << 20);
    NSE_CHECK(!no_dedup.page_dedup_enabled());
    std::array<nse::GnoHandle, 4> h_no{};
    for (uint32_t a = 0; a < 4u; ++a) {
        h_no[a] = no_dedup.admit_hybrid_object(a, base_plain, rows, cols, nse::kGnoRightsAll);
    }
    const uint64_t bytes_no_dedup = no_dedup.arena_stats().used_bytes;
    NSE_CHECK(bytes_no_dedup > 0u);
    NSE_CHECK(no_dedup.stats().dedup_hits == 0u);

    // 2. Dedup enabled: 4 ASIDs share base pages (~4.0x physical arena reduction!)
    nse::GnoCvasAdapter dedup(1 << 20);
    dedup.set_enable_page_dedup(true);
    NSE_CHECK(dedup.page_dedup_enabled());

    std::array<nse::GnoHandle, 4> h{};
    for (uint32_t a = 0; a < 4u; ++a) {
        h[a] = dedup.admit_hybrid_object(a, base_plain, rows, cols, nse::kGnoRightsAll);
    }
    const uint64_t bytes_with_dedup = dedup.arena_stats().used_bytes;
    NSE_CHECK(bytes_with_dedup * 4u == bytes_no_dedup);
    NSE_CHECK(dedup.stats().dedup_hits == 3u * num_pages);
    NSE_CHECK(dedup.stats().dedup_saved_bytes == bytes_no_dedup - bytes_with_dedup);
    NSE_CHECK(dedup.stats().shared_extents == num_pages);
    NSE_CHECK(dedup.live_extent_count() == num_pages);

    // 3. CoW mutation on ASID 1 (2 delta pages) must NOT affect ASIDs 0, 2, 3
    std::vector<uint8_t> asid1_plain = base_plain;
    std::vector<uint8_t> mod_p3(base_plain.begin() + 3 * nse::kGnoPageSize,
                                base_plain.begin() + 4 * nse::kGnoPageSize);
    mod_p3[17] ^= 0x3Cu;
    mod_p3[1025] ^= 0x71u;
    std::vector<uint8_t> mod_p11(base_plain.begin() + 11 * nse::kGnoPageSize,
                                 base_plain.begin() + 12 * nse::kGnoPageSize);
    mod_p11[512] ^= 0x55u;

    (void)dedup.update_page_cow(h[1], 1u, 3u, mod_p3);
    (void)dedup.update_page_cow(h[1], 1u, 11u, mod_p11);
    std::copy(mod_p3.begin(), mod_p3.end(), asid1_plain.begin() + 3 * nse::kGnoPageSize);
    std::copy(mod_p11.begin(), mod_p11.end(), asid1_plain.begin() + 11 * nse::kGnoPageSize);

    // Physical arena bytes still ~3.5x-4.0x smaller than 4x non-deduped!
    const uint64_t bytes_after_cow = dedup.arena_stats().used_bytes;
    const double ratio = double(bytes_no_dedup) / double(bytes_after_cow);
    NSE_CHECK(ratio >= 3.5 && ratio <= 4.0);
    NSE_CHECK(dedup.live_extent_count() == num_pages + 2u);

    // Verify 100% CoW isolation via read_range and GEMM across all 4 ASIDs
    std::vector<uint8_t> X(size_t(cols) * 4u);
    std::mt19937 rng(4242);
    for (auto& v : X) v = uint8_t(rng());
    const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, 4u);
    const auto y_base = dense_gemm_ref(base_plain, rows, cols, X, 4u);
    const auto y_asid1 = dense_gemm_ref(asid1_plain, rows, cols, X, 4u);

    for (uint32_t a = 0; a < 4u; ++a) {
        const auto got_bytes = dedup.read_range(h[a], a, 0u, base_plain.size());
        NSE_CHECK(got_bytes == (a == 1u ? asid1_plain : base_plain));
        std::vector<int64_t> y_got;
        dedup.submit_gemm_job_prepared(a, h[a], prep, y_got);
        NSE_CHECK(y_got == (a == 1u ? y_asid1 : y_base));
    }

    // 4. CoW deduplication: if ASID 2 writes the exact same mod_p3, it shares ASID 1's extent!
    const uint64_t hits_before = dedup.stats().dedup_hits;
    const uint64_t used_before = dedup.arena_stats().used_bytes;
    (void)dedup.update_page_cow(h[2], 2u, 3u, mod_p3);
    NSE_CHECK(dedup.stats().dedup_hits == hits_before + 1u);
    NSE_CHECK(dedup.arena_stats().used_bytes == used_before);
    NSE_CHECK(dedup.read_range(h[2], 2u, 3u * nse::kGnoPageSize, nse::kGnoPageSize) == mod_p3);

    // 5. Exported snapshot admission also deduplicates onto existing shared extents
    {
        auto snap = dedup.export_snapshot(h[0], 0u);
        snap.asid = 4u;
        const uint64_t used_pre_snap = dedup.arena_stats().used_bytes;
        const auto h4 = dedup.admit_exported_snapshot(snap);
        NSE_CHECK(dedup.arena_stats().used_bytes == used_pre_snap);
        NSE_CHECK(dedup.read_range(h4, 4u, 0u, base_plain.size()) == base_plain);
        dedup.retire_object(h4, 4u);
    }

    // 6. Retire ASID 0 & ASID 2, mutate ASID 3 to create arena holes, then run sliding compaction!
    dedup.retire_object(h[0], 0u);
    dedup.retire_object(h[2], 2u);
    // Add a temporary distinct object on ASID 5 and retire it to force arena fragmentation
    {
        const auto tmp_plain = make_random_like(64, 64, 777); // 1 raw page = 4096 B
        const auto h5 = dedup.admit_hybrid_object(5u, tmp_plain, 64, 64, nse::kGnoRightsAll);
        // Mutate ASID 3 page 0 so a new extent is allocated after h5
        std::vector<uint8_t> mod_p0(base_plain.begin(), base_plain.begin() + nse::kGnoPageSize);
        mod_p0[0] ^= 0xFFu;
        (void)dedup.update_page_cow(h[3], 3u, 0u, mod_p0);
        dedup.retire_object(h5, 5u);
        const auto cres = dedup.compact_arena();
        NSE_CHECK(cres.moved_bytes > 0u);
        NSE_CHECK(dedup.arena_stats().external_fragmentation_ratio() == 0.0);

        // Verify surviving ASIDs 1 and 3 after compaction
        NSE_CHECK(dedup.read_range(h[1], 1u, 0u, base_plain.size()) == asid1_plain);
        std::vector<uint8_t> asid3_plain = base_plain;
        std::copy(mod_p0.begin(), mod_p0.end(), asid3_plain.begin());
        NSE_CHECK(dedup.read_range(h[3], 3u, 0u, base_plain.size()) == asid3_plain);

        // Verify dedup index integrity AFTER compaction: re-admitting base_plain on ASID 0
        // must deduplicate all 15 still-shared base pages (only page 3/11/0 may differ)
        const uint64_t hits_post_compact = dedup.stats().dedup_hits;
        const auto h0_new = dedup.admit_hybrid_object(0u, base_plain, rows, cols, nse::kGnoRightsAll);
        NSE_CHECK(dedup.stats().dedup_hits == hits_post_compact + num_pages);
        NSE_CHECK(dedup.read_range(h0_new, 0u, 0u, base_plain.size()) == base_plain);
        dedup.retire_object(h0_new, 0u);
    }

    // 7. Retire all remaining ASIDs -> zero leaks, zero shared extents, empty dedup index
    dedup.retire_object(h[1], 1u);
    dedup.retire_object(h[3], 3u);
    NSE_CHECK(dedup.arena_stats().used_bytes == 0u);
    NSE_CHECK(dedup.live_extent_count() == 0u);
    NSE_CHECK(dedup.stats().shared_extents == 0u);
    NSE_CHECK(dedup.dedup_bucket_count() == 0u);
}

void test_hash_collision_safety() {
    const auto page_a = make_random_like(64, 64, 12345); // 4096 B
    const auto page_b = make_crc32_collision_page(page_a);

    nse::GnoCvasAdapter adapter(1 << 18);
    adapter.set_enable_page_dedup(true);

    const auto pm_a = pack_raw_only(page_a);
    const auto pm_b = pack_raw_only(page_b);

    const auto ha = adapter.admit_object(0u, pm_a, 64, 64, nse::kGnoRightsAll);
    const auto hb = adapter.admit_object(1u, pm_b, 64, 64, nse::kGnoRightsAll);

    // Same (codec=Raw, compressed_bytes=4096, raw_crc32, payload_crc32), different bytes -> MUST NOT dedup!
    NSE_CHECK(adapter.stats().dedup_hits == 0u);
    NSE_CHECK(adapter.stats().dedup_saved_bytes == 0u);
    NSE_CHECK(adapter.live_extent_count() == 2u);
    NSE_CHECK(adapter.arena_stats().used_bytes == 2u * nse::kGnoPageSize);
    NSE_CHECK(adapter.dedup_bucket_count() == 1u); // Both collided into the exact same bucket!
    NSE_CHECK(adapter.read_range(ha, 0u, 0u, nse::kGnoPageSize) == page_a);
    NSE_CHECK(adapter.read_range(hb, 1u, 0u, nse::kGnoPageSize) == page_b);

    // Admitting page_b again on ASID 2 must scan the 2-entry bucket, skip page_a, and share page_b!
    const auto hb2 = adapter.admit_object(2u, pm_b, 64, 64, nse::kGnoRightsAll);
    NSE_CHECK(adapter.stats().dedup_hits == 1u);
    NSE_CHECK(adapter.stats().dedup_saved_bytes == nse::kGnoPageSize);
    NSE_CHECK(adapter.live_extent_count() == 2u);
    NSE_CHECK(adapter.arena_stats().used_bytes == 2u * nse::kGnoPageSize);
    NSE_CHECK(adapter.read_range(hb2, 2u, 0u, nse::kGnoPageSize) == page_b);

    adapter.retire_object(ha, 0u);
    adapter.retire_object(hb, 1u);
    adapter.retire_object(hb2, 2u);
    NSE_CHECK(adapter.arena_stats().used_bytes == 0u);
    NSE_CHECK(adapter.live_extent_count() == 0u);
    NSE_CHECK(adapter.dedup_bucket_count() == 0u);
}

void test_prepared_gemm_input_parity_all_codecs_and_shapes() {
    struct Shape {
        uint32_t rows;
        uint32_t cols;
    };
    const std::vector<Shape> mod4_shapes = {
        {80, 64},  // cols % 4 == 0
        {77, 65},  // cols % 4 == 1
        {78, 66},  // cols % 4 == 2
        {79, 67},  // cols % 4 == 3
    };
    const std::array<uint32_t, 2> ks = {1u, 8u};
    std::mt19937 rng(8080);

    auto verify_workload = [&](const std::string& label, const std::vector<uint8_t>& plain,
                               uint32_t rows, uint32_t cols,
                               const std::vector<nse::Model>& models,
                               const std::vector<uint8_t>& types,
                               uint8_t expected_codec_if_nonzero) {
        nse::GnoCvasAdapter adapter(1 << 20);
        const auto h0 = adapter.admit_hybrid_object(0u, plain, rows, cols, nse::kGnoRightsAll, models, types);
        const auto h1 = adapter.admit_hybrid_object(1u, plain, rows, cols, nse::kGnoRightsAll, models, types);
        const auto csum = adapter.object_codec_summary(h0, 0u);
        if (expected_codec_if_nonzero == nse::kGnoCodecBytePlaneDirect) {
            NSE_CHECK(csum.byte_plane_direct_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecBytePlaneDirect4) {
            NSE_CHECK(csum.byte_plane_direct4_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecNeural) {
            NSE_CHECK(csum.neural_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecLowRankPage) {
            NSE_CHECK(csum.lowrank_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecSparsePage) {
            NSE_CHECK(csum.sparse_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecBlockLz) {
            NSE_CHECK(csum.block_lz_pages > 0u);
        } else if (expected_codec_if_nonzero == nse::kGnoCodecRaw) {
            NSE_CHECK(csum.raw_pages > 0u);
        }

        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_dense = dense_gemm_ref(plain, rows, cols, X, K);

            // Standard submit_gemm_job
            const uint64_t j_std = adapter.submit_gemm_job(h0, 0u, 0u, X, K);
            adapter.drain_scheduler();
            const auto* r_std = adapter.find_completed_job(j_std);
            NSE_CHECK(r_std && r_std->published && r_std->output == y_dense);

            // PreparedGemmInput (via const int8_t* API) reused across 2 ASIDs (sync + raw ptr + async)
            const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(
                reinterpret_cast<const int8_t*>(X.data()), cols, K);

            std::vector<int64_t> y_sync;
            adapter.submit_gemm_job_prepared(0u, h0, prep, y_sync);
            if (y_sync != y_dense || y_sync != r_std->output) {
                throw std::runtime_error("PreparedGemmInput sync mismatch on " + label);
            }

            std::vector<int64_t> y_ptr(size_t(rows) * K, -999);
            adapter.submit_gemm_job_prepared(1u, h1, prep, y_ptr.data());
            if (y_ptr != y_dense) {
                throw std::runtime_error("PreparedGemmInput ptr mismatch on " + label);
            }

            auto shared_prep = std::make_shared<nse::PreparedGemmInput>(prep);
            const uint64_t j_async0 = adapter.submit_gemm_job_prepared(h0, 0u, 1u, shared_prep);
            const uint64_t j_async1 = adapter.submit_gemm_job_prepared(h1, 1u, 2u, shared_prep);
            adapter.drain_scheduler();
            const auto* ra0 = adapter.find_completed_job(j_async0);
            const auto* ra1 = adapter.find_completed_job(j_async1);
            NSE_CHECK(ra0 && ra0->published && ra0->output == y_dense);
            NSE_CHECK(ra1 && ra1->published && ra1->output == y_dense);
        }
        adapter.retire_object(h0, 0u);
        adapter.retire_object(h1, 1u);
    };

    // Test all 4 cols % 4 shapes across BytePlaneDirect, BytePlaneDirect4, Neural, SparsePage, BlockLz, Raw
    for (const auto& sh : mod4_shapes) {
        verify_workload("BytePlaneDirect", make_bf16_like(sh.rows, sh.cols, 101 + sh.cols),
                        sh.rows, sh.cols, {}, {}, nse::kGnoCodecBytePlaneDirect);

        verify_workload("BytePlaneDirect4", make_fp32_like(sh.rows, sh.cols, 202 + sh.cols),
                        sh.rows, sh.cols, {}, {}, nse::kGnoCodecBytePlaneDirect4);

        // Neural coordinate model
        nse::Model cm{};
        cm.w[1][7] = 1;
        cm.w[3][0] = 1;
        std::vector<uint8_t> neural_plain(size_t(sh.rows) * sh.cols);
        for (size_t i = 0; i < neural_plain.size(); ++i) {
            neural_plain[i] = nse::coordinate_predict(cm, i);
            if ((i % 97) == 0) neural_plain[i] ^= 0x05u;
        }
        verify_workload("Neural", neural_plain, sh.rows, sh.cols,
                        {cm}, {nse::kCoordinateModel}, nse::kGnoCodecNeural);

        verify_workload("SparsePage", make_sparse_like(sh.rows, sh.cols, 303 + sh.cols),
                        sh.rows, sh.cols, {}, {}, nse::kGnoCodecSparsePage);

        verify_workload("BlockLz", make_blocklz_like(sh.rows, sh.cols),
                        sh.rows, sh.cols, {}, {}, nse::kGnoCodecBlockLz);

        verify_workload("Raw", make_random_like(sh.rows, sh.cols, 404 + sh.cols),
                        sh.rows, sh.cols, {}, {}, nse::kGnoCodecRaw);
    }

    // LowRank requires kGnoPageSize % cols == 0 (e.g., cols = 256)
    verify_workload("LowRank", make_lowrank_like(64, 256), 64, 256, {}, {}, nse::kGnoCodecLowRankPage);
}

} // namespace

int main() {
    try {
        test_multi_asid_dedup_cow_and_compaction();
        test_hash_collision_safety();
        test_prepared_gemm_input_parity_all_codecs_and_shapes();
        std::cout << "test_gno_dedup_input_reuse: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_gno_dedup_input_reuse FAIL: " << e.what() << '\n';
        return 1;
    }
}
