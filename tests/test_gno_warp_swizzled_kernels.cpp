#include "nse/gno_warp_sim.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)

namespace {

// Static ABI & POD assertions on all Track A structs
static_assert(std::is_trivially_copyable<nse::GnoBp4SwizzledSharedState>::value,
              "GnoBp4SwizzledSharedState POD");
static_assert(sizeof(nse::GnoBp4SwizzledSharedState) <= nse::kGnoMaxSharedBytes,
              "GnoBp4SwizzledSharedState <= 48KiB");
static_assert(std::is_trivially_copyable<nse::GnoBlockLzCoopSharedState>::value,
              "GnoBlockLzCoopSharedState POD");
static_assert(sizeof(nse::GnoBlockLzCoopSharedState) <= nse::kGnoMaxSharedBytes,
              "GnoBlockLzCoopSharedState <= 48KiB");
static_assert(std::is_standard_layout<nse::GnoDeviceLowRankObject>::value,
              "GnoDeviceLowRankObject layout");
static_assert(std::is_trivially_copyable<nse::GnoDeviceLowRankObject>::value,
              "GnoDeviceLowRankObject POD");
static_assert(alignof(nse::GnoDeviceLowRankObject) == 8u, "GnoDeviceLowRankObject align");
static_assert(std::is_standard_layout<nse::GnoDeviceLowRankBatchArgs>::value,
              "GnoDeviceLowRankBatchArgs layout");
static_assert(std::is_trivially_copyable<nse::GnoDeviceLowRankBatchArgs>::value,
              "GnoDeviceLowRankBatchArgs POD");
static_assert(alignof(nse::GnoDeviceLowRankBatchArgs) == 8u, "GnoDeviceLowRankBatchArgs align");
static_assert(std::is_trivially_copyable<nse::GnoLowRankBatchSharedState>::value,
              "GnoLowRankBatchSharedState POD");
static_assert(sizeof(nse::GnoLowRankBatchSharedState) <= nse::kGnoMaxSharedBytes,
              "GnoLowRankBatchSharedState <= 48KiB");

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(A[size_t(r) * cols + c]));
            for (uint32_t k = 0u; k < K; ++k) {
                Y[size_t(r) * K + k] += a * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

std::vector<uint8_t> make_fp32_stride4(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        plain[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        if (i + 1 < plain.size()) plain[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
        if (i + 2 < plain.size()) plain[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        if (i + 3 < plain.size()) plain[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;
    }
    return plain;
}

std::vector<uint8_t> make_os_int32_pt(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t pte_idx = uint32_t(i >> 2);
        plain[i + 0] = uint8_t((pte_idx & 0x3Fu) << 2);
        if (i + 1 < plain.size()) plain[i + 1] = uint8_t(((pte_idx >> 6) & 0x03u) * 0x11u);
        if (i + 2 < plain.size()) plain[i + 2] = ((rng() % 24) == 0) ? 0x03u : 0x01u;
        if (i + 3 < plain.size()) plain[i + 3] = ((rng() % 32) == 0) ? 0x83u : 0x80u;
    }
    return plain;
}

std::vector<uint8_t> make_bp4_all_modes(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t s = uint32_t(i & 3u);
        const uint32_t idx = uint32_t(i >> 2);
        if (s == 0u) {
            out[i] = ((idx % 47u) == 0u) ? uint8_t(0xA5u) : uint8_t(0x3Fu);
        } else if (s == 1u) {
            out[i] = uint8_t((idx / 64u) * 19u + 7u);
        } else if (s == 2u) {
            uint8_t v = uint8_t(((idx % 16u) * 11u) ^ 0x5Au);
            if ((idx % 97u) == 13u) v ^= 0x33u;
            out[i] = v;
        } else {
            out[i] = uint8_t(rng() & 0xFFu);
        }
    }
    return out;
}

std::vector<uint8_t> make_lz_compressible(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    const char* phrase = "GPU-Native-OS-Warp32-Fused-BlockLZ-Coop-Kernel-2026! ";
    const size_t plen = 53u;
    for (size_t i = 0; i < out.size(); ++i) {
        if ((i % 256u) < 36u) {
            out[i] = uint8_t('A');
        } else if ((i % 256u) < 72u) {
            out[i] = uint8_t("XYZ"[i % 3u]);
        } else {
            out[i] = uint8_t(phrase[i % plen]);
        }
    }
    return out;
}

// Construct M distinct objects that share the exact same rank-2 right basis V
// (differing in left factors U_m and optional sparse exact residuals R_m).
std::vector<uint8_t> make_shared_basis_object(uint32_t rows, uint32_t cols, uint32_t obj_idx,
                                              bool with_residuals) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const int u1 = int((r / 16u + obj_idx) % 7u) - 3;
        const int u2 = int((r + 3u * obj_idx) % 5u) - 2;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int v1 = int(c / 32u) - 4;
            const int v2 = int(c % 8u) - 4;
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    if (with_residuals) {
        std::mt19937 rng(4200u + obj_idx * 97u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const size_t pos = rng() % plain.size();
            plain[pos] ^= uint8_t(1u + (rng() % 5u));
        }
    }
    return plain;
}

// (a) Verify exact 0 bank conflicts + 100% bit-exact parity for swizzled BytePlaneDirect4
//     at K=1, 5, 8, 16 across cols=512 (nn_tensor_fp32_bytes, os_int32_page_table),
//     all-4-modes page, and edge shapes cols=256..259.
void test_swizzled_byteplane_direct4_zero_conflicts() {
    struct Case {
        std::string name;
        uint32_t rows;
        uint32_t cols;
        std::vector<uint8_t> plain;
    };
    std::vector<Case> cases;
    cases.push_back({"nn_tensor_fp32_512", 64u, 512u, make_fp32_stride4(64u, 512u, 5505u)});
    cases.push_back({"os_int32_pt_512", 64u, 512u, make_os_int32_pt(64u, 512u, 6606u)});
    cases.push_back({"all_modes_256", 32u, 256u, make_bp4_all_modes(32u, 256u, 7707u)});
    for (uint32_t rem = 0u; rem < 4u; ++rem) {
        const uint32_t cols = 256u + rem;
        cases.push_back({"edge_fp32_cols" + std::to_string(cols), 32u, cols,
                         make_fp32_stride4(32u, cols, 8800u + rem)});
    }

    const uint32_t ks[] = {1u, 5u, 8u, 16u};
    std::mt19937 rng(12345u);
    for (const auto& tc : cases) {
        std::vector<uint8_t> arena;
        std::vector<nse::GnoExtentDesc> extents;
        const uint32_t num_pages =
            uint32_t((tc.plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
        uint32_t bp4_pages = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const size_t off = size_t(p) * nse::kGnoPageSize;
            const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, tc.plain.size() - off));
            std::vector<uint8_t> comp;
            const bool ok_enc =
                nse::gno_hybrid::encode_byte_plane_direct4(tc.plain.data() + off, len, comp);
            while ((arena.size() & 15u) != 0u) arena.push_back(0u);
            nse::GnoExtentDesc ext{};
            ext.arena_offset = uint64_t(arena.size());
            ext.logical_bytes = len;
            ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
            if (ok_enc && !comp.empty()) {
                ext.compressed_bytes = uint32_t(comp.size());
                ext.codec_mode = nse::kGnoCodecBytePlaneDirect4;
                arena.insert(arena.end(), comp.begin(), comp.end());
                ++bp4_pages;
            } else {
                ext.compressed_bytes = len;
                ext.codec_mode = nse::kGnoCodecRaw;
                arena.insert(arena.end(), tc.plain.data() + off, tc.plain.data() + off + len);
            }
            extents.push_back(ext);
        }
        NSE_CHECK(bp4_pages >= 1u);

        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(tc.cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_oracle = dense_gemm_oracle(tc.plain, tc.rows, tc.cols, X, K);

            std::vector<int64_t> y_pr34(size_t(tc.rows) * K, 0);
            std::vector<int64_t> y_swz(size_t(tc.rows) * K, 0);

            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.rows = tc.rows;
            args.cols = tc.cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            nse::GnoWarpProfile p_pr34{};
            args.Y = y_pr34.data();
            NSE_CHECK(nse::simulate_fused_direct_gemm(args, lr, p_pr34));

            nse::GnoWarpProfile p_swz{};
            args.Y = y_swz.data();
            NSE_CHECK(nse::simulate_fused_direct_gemm_swizzled(args, lr, p_swz));

            NSE_CHECK(y_pr34 == y_oracle);
            NSE_CHECK(y_swz == y_oracle);
            NSE_CHECK(p_swz.smem_bank_conflicts == 0u);
            NSE_CHECK(p_swz.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(p_swz.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
            NSE_CHECK(p_swz.kernel_launches == 1u);
        }
    }
}

// (b) Verify BlockLz cooperative kernel: bit-exact parity, strict active-lane improvement,
//     exact 0 bank conflicts, <= 48 KiB smem, 0 B HBM writeback.
void test_blocklz_coop_parity_and_lane_efficiency() {
    const uint32_t ks[] = {1u, 5u, 8u, 16u};
    const uint32_t col_cases[] = {128u, 129u, 130u, 131u, 256u};
    std::mt19937 rng(54321u);

    for (uint32_t cols : col_cases) {
        const uint32_t rows = (cols == 256u) ? 48u : 40u;
        const auto plain = make_lz_compressible(rows, cols);

        std::vector<uint8_t> arena;
        std::vector<nse::GnoExtentDesc> extents;
        const uint32_t num_pages =
            uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const size_t off = size_t(p) * nse::kGnoPageSize;
            const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plain.size() - off));
            std::vector<uint8_t> comp;
            NSE_CHECK(nse::gno_hybrid::encode_block_lz(plain.data() + off, len, comp));
            while ((arena.size() & 15u) != 0u) arena.push_back(0u);
            nse::GnoExtentDesc ext{};
            ext.arena_offset = uint64_t(arena.size());
            ext.compressed_bytes = uint32_t(comp.size());
            ext.logical_bytes = len;
            ext.codec_mode = nse::kGnoCodecBlockLz;
            ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
            arena.insert(arena.end(), comp.begin(), comp.end());
            extents.push_back(ext);
        }

        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_oracle = dense_gemm_oracle(plain, rows, cols, X, K);

            std::vector<int64_t> y_pr34(size_t(rows) * K, 0);
            std::vector<int64_t> y_coop(size_t(rows) * K, 0);

            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.rows = rows;
            args.cols = cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            nse::GnoWarpProfile p_pr34{};
            args.Y = y_pr34.data();
            NSE_CHECK(nse::simulate_fused_direct_gemm(args, lr, p_pr34));

            nse::GnoWarpProfile p_coop{};
            args.Y = y_coop.data();
            NSE_CHECK(nse::simulate_fused_direct_gemm_swizzled(args, lr, p_coop));

            NSE_CHECK(y_pr34 == y_oracle);
            NSE_CHECK(y_coop == y_oracle);
            NSE_CHECK(p_coop.smem_bank_conflicts == 0u);
            NSE_CHECK(p_coop.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(p_coop.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
            NSE_CHECK(p_coop.active_lane_utilization_pct() > p_pr34.active_lane_utilization_pct());
            NSE_CHECK(p_coop.total_hbm_bytes() < p_pr34.total_hbm_bytes());
        }
    }
}

// (c) Verify multi-object shared-basis V*X batch kernel across M=1, 4, 8
//     (both pure low-rank and with sparse exact residuals), exact 0 bank conflicts,
//     strict HBM byte reduction vs independent per-object execution & dense baseline.
void test_shared_basis_lowrank_batch_all_m() {
    const uint32_t rows = 64u, cols = 256u; // 16384 B = 4 pages per object
    const uint32_t num_pages = (rows * cols) / nse::kGnoPageSize;
    const uint32_t ms[] = {1u, 4u, 8u};
    const uint32_t ks[] = {1u, 5u, 8u, 16u};

    // Fit shared basis on object 0 (exact rank-2 basis shared by all M objects)
    const auto obj0_pure = make_shared_basis_object(rows, cols, 0u, false);
    const auto basis = nse::gno_hybrid::fit_exact_lowrank_basis(obj0_pure.data(), rows, cols, 4u);
    NSE_CHECK(basis.valid && basis.rank >= 1u && basis.rank <= 4u);

    std::mt19937 rng(98765u);
    for (bool with_res : {false, true}) {
        for (uint32_t M : ms) {
            std::vector<std::vector<uint8_t>> plains(M);
            std::vector<std::vector<uint8_t>> arenas(M);
            std::vector<std::vector<nse::GnoExtentDesc>> ext_lists(M);
            for (uint32_t m = 0u; m < M; ++m) {
                plains[m] = make_shared_basis_object(rows, cols, m, with_res);
                for (uint32_t p = 0u; p < num_pages; ++p) {
                    const size_t off = size_t(p) * nse::kGnoPageSize;
                    std::vector<uint8_t> comp;
                    NSE_CHECK(nse::gno_hybrid::encode_lowrank_page(
                        basis, plains[m].data() + off, nse::kGnoPageSize, comp));
                    while ((arenas[m].size() & 15u) != 0u) arenas[m].push_back(0u);
                    nse::GnoExtentDesc ext{};
                    ext.arena_offset = uint64_t(arenas[m].size());
                    ext.compressed_bytes = uint32_t(comp.size());
                    ext.logical_bytes = nse::kGnoPageSize;
                    ext.codec_mode = nse::kGnoCodecLowRankPage;
                    ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
                    arenas[m].insert(arenas[m].end(), comp.begin(), comp.end());
                    ext_lists[m].push_back(ext);
                }
            }

            for (uint32_t K : ks) {
                std::vector<uint8_t> X(size_t(cols) * K);
                for (auto& v : X) v = uint8_t(rng());

                std::vector<std::vector<int64_t>> y_oracles(M);
                std::vector<std::vector<int64_t>> y_batch(M, std::vector<int64_t>(size_t(rows) * K, 0));
                std::vector<nse::GnoDeviceLowRankObject> objs(M);
                for (uint32_t m = 0u; m < M; ++m) {
                    y_oracles[m] = dense_gemm_oracle(plains[m], rows, cols, X, K);
                    objs[m].arena_base = arenas[m].data();
                    objs[m].extents = ext_lists[m].data();
                    objs[m].Y = y_batch[m].data();
                    objs[m].num_pages = num_pages;
                    objs[m].reserved = 0u;
                }

                nse::GnoDeviceLowRankBatchArgs batch{};
                batch.objects = objs.data();
                batch.X = X.data();
                batch.num_objects = M;
                batch.rows = rows;
                batch.cols = cols;
                batch.K = K;
                batch.page_size = nse::kGnoPageSize;
                batch.flags = 0u;

                nse::GnoDeviceLowRankDesc lr{};
                lr.V = basis.V.data();
                lr.proj_VX = nullptr;
                lr.denom = basis.denom;
                lr.rank = basis.rank;
                lr.cols = basis.cols;
                lr.valid = 1u;

                std::vector<std::vector<int64_t>> y_indep;
                std::vector<std::vector<int64_t>> y_dense;
                bool ok = false;
                const auto cmp = nse::compare_shared_basis_lowrank_batch(
                    batch, lr, basis, num_pages, y_indep, y_dense, ok);
                NSE_CHECK(ok);
                for (uint32_t m = 0u; m < M; ++m) {
                    NSE_CHECK(y_batch[m] == y_oracles[m]);
                    NSE_CHECK(y_indep[m] == y_oracles[m]);
                    NSE_CHECK(y_dense[m] == y_oracles[m]);
                }
                NSE_CHECK(cmp.fused_batch.smem_bank_conflicts == 0u);
                NSE_CHECK(cmp.fused_batch.decompressed_hbm_writeback_bytes == 0u);
                NSE_CHECK(cmp.fused_batch.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
                NSE_CHECK(cmp.fused_batch.kernel_launches == 1u);
                NSE_CHECK(cmp.fused_batch.total_hbm_bytes() < cmp.dense_baseline.total_hbm_bytes());
                if (M > 1u) {
                    NSE_CHECK(cmp.fused_batch.total_hbm_bytes() <
                              cmp.independent_lowrank.total_hbm_bytes());
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        test_swizzled_byteplane_direct4_zero_conflicts();
        test_blocklz_coop_parity_and_lane_efficiency();
        test_shared_basis_lowrank_batch_all_m();
        std::cout << "test_gno_warp_swizzled_kernels: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_gno_warp_swizzled_kernels FAIL: " << e.what() << '\n';
        return 1;
    }
}
