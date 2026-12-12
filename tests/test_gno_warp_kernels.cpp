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

// Static ABI & POD assertions on all device kernel descriptors and shared-memory workspaces
static_assert(std::is_standard_layout<nse::GnoDeviceGemmArgs>::value, "GnoDeviceGemmArgs layout");
static_assert(std::is_trivially_copyable<nse::GnoDeviceGemmArgs>::value, "GnoDeviceGemmArgs POD");
static_assert(alignof(nse::GnoDeviceGemmArgs) == 8u, "GnoDeviceGemmArgs align");
static_assert(std::is_standard_layout<nse::GnoDeviceLowRankDesc>::value, "GnoDeviceLowRankDesc layout");
static_assert(std::is_trivially_copyable<nse::GnoDeviceLowRankDesc>::value, "GnoDeviceLowRankDesc POD");
static_assert(sizeof(nse::GnoDeviceLowRankDesc) == 40u, "GnoDeviceLowRankDesc size");
static_assert(alignof(nse::GnoDeviceLowRankDesc) == 8u, "GnoDeviceLowRankDesc align");
static_assert(std::is_trivially_copyable<nse::GnoBp4SharedState>::value, "GnoBp4SharedState POD");
static_assert(sizeof(nse::GnoBp4SharedState) <= nse::kGnoMaxSharedBytes, "GnoBp4SharedState <= 48KiB");
static_assert(std::is_trivially_copyable<nse::GnoLowRankSharedState>::value, "GnoLowRankSharedState POD");
static_assert(sizeof(nse::GnoLowRankSharedState) <= nse::kGnoMaxSharedBytes, "GnoLowRankSharedState <= 48KiB");
static_assert(std::is_trivially_copyable<nse::GnoBlockLzSharedState>::value, "GnoBlockLzSharedState POD");
static_assert(sizeof(nse::GnoBlockLzSharedState) <= nse::kGnoMaxSharedBytes, "GnoBlockLzSharedState <= 48KiB");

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

std::vector<uint8_t> make_fp32_like(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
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

std::vector<uint8_t> make_bp4_all_modes_page(uint32_t len, uint32_t seed) {
    // Construct a page whose 4 stride-4 planes trigger Sparse, Rle, PeriodicRle, and Raw!
    std::vector<uint8_t> out(len, 0u);
    std::mt19937 rng(seed);
    for (uint32_t i = 0u; i < len; ++i) {
        const uint32_t s = i & 3u;
        const uint32_t idx = i >> 2;
        if (s == 0u) {
            // ModeSparse: mostly 0x3F with rare exceptions
            out[i] = ((idx % 47u) == 0u) ? uint8_t(0xA5u) : uint8_t(0x3Fu);
        } else if (s == 1u) {
            // RleRuns: long blocks of constant values
            out[i] = uint8_t((idx / 64u) * 19u + 7u);
        } else if (s == 2u) {
            // PeriodicRle: period-16 pattern + rare exceptions
            uint8_t v = uint8_t(((idx % 16u) * 11u) ^ 0x5Au);
            if ((idx % 97u) == 13u) v ^= 0x33u;
            out[i] = v;
        } else {
            // High-entropy RawPlane (stays raw)
            out[i] = uint8_t(rng() & 0xFFu);
        }
    }
    return out;
}

std::vector<uint8_t> make_lowrank_with_residuals(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const int u1 = int(r / 16) - 4, u2 = int(r % 4) - 2;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int v1 = int(c / 32) - 4, v2 = int(c % 8) - 4;
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    // Inject sparse exact residuals so Stage 3 residual fusion is exercised!
    std::mt19937 rng(seed);
    for (uint32_t i = 0u; i < 24u; ++i) {
        const size_t pos = rng() % plain.size();
        plain[pos] ^= uint8_t(1u + (rng() % 7u));
    }
    return plain;
}

std::vector<uint8_t> make_lz_compressible(uint32_t rows, uint32_t cols) {
    // Mix of literals, RLE (dist=1), overlapping matches (dist=3), and long matches (dist>=mlen)
    std::vector<uint8_t> out(size_t(rows) * cols, 0u);
    const char* phrase = "GPU-Native-OS-Warp32-Fused-BlockLZ-Kernel-Test-2026! ";
    const size_t plen = 53u;
    for (size_t i = 0; i < out.size(); ++i) {
        if ((i % 256u) < 40u) {
            out[i] = uint8_t('A'); // triggers dist=1 RLE match
        } else if ((i % 256u) < 80u) {
            out[i] = uint8_t("XYZ"[i % 3u]); // triggers overlapping dist=3 match
        } else {
            out[i] = uint8_t(phrase[i % plen]);
        }
    }
    return out;
}

void test_byteplane_direct4_edge_shapes_and_modes() {
    const uint32_t ks[] = {1u, 5u, 8u, 16u};
    // Test cols % 4 in {0, 1, 2, 3} with multi-page + partial tail page
    for (uint32_t rem = 0u; rem < 4u; ++rem) {
        const uint32_t cols = 128u + rem; // 128, 129, 130, 131
        const uint32_t rows = 40u;        // ~5120..5240 B => 2 pages (full 4 KiB + partial tail)
        const auto plain = (rem == 0u) ? make_bp4_all_modes_page(rows * cols, 100u + rem)
                                       : make_fp32_like(rows, cols, 200u + rem);

        std::vector<uint8_t> arena;
        std::vector<nse::GnoExtentDesc> extents;
        const uint32_t num_pages = uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
        uint32_t bp4_cnt = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const size_t off = size_t(p) * nse::kGnoPageSize;
            const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plain.size() - off));
            std::vector<uint8_t> comp;
            const bool ok = nse::gno_hybrid::encode_byte_plane_direct4(plain.data() + off, len, comp);
            NSE_CHECK(ok && !comp.empty());
            ++bp4_cnt;
            nse::GnoExtentDesc ext{};
            ext.arena_offset = uint64_t(arena.size());
            ext.compressed_bytes = uint32_t(comp.size());
            ext.logical_bytes = len;
            ext.codec_mode = nse::kGnoCodecBytePlaneDirect4;
            ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
            arena.insert(arena.end(), comp.begin(), comp.end());
            extents.push_back(ext);
        }
        NSE_CHECK(bp4_cnt == num_pages);

        std::mt19937 rng(300u + rem);
        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_oracle = dense_gemm_oracle(plain, rows, cols, X, K);
            std::vector<int64_t> y_fused(size_t(rows) * K, 0);

            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.Y = y_fused.data();
            args.rows = rows;
            args.cols = cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            std::vector<int64_t> y_base;
            bool ok = false;
            const auto cmp = nse::compare_fused_vs_baseline(args, lr, nullptr, y_base, ok);
            NSE_CHECK(ok);
            NSE_CHECK(y_fused == y_oracle);
            NSE_CHECK(y_base == y_oracle);
            NSE_CHECK(cmp.fused.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(cmp.baseline.decompressed_hbm_writeback_bytes == plain.size());
            NSE_CHECK(cmp.fused.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
            NSE_CHECK(cmp.fused.kernel_launches == 1u);
            NSE_CHECK(cmp.baseline.kernel_launches == 2u);
        }
    }
}

void test_lowrank_fused_and_precomputed_vx() {
    const uint32_t rows = 64u, cols = 256u; // 16384 B = 4 pages
    const auto plain = make_lowrank_with_residuals(rows, cols, 777u);
    const auto basis = nse::gno_hybrid::fit_exact_lowrank_basis(plain.data(), rows, cols, 4u);
    NSE_CHECK(basis.valid && basis.rank >= 1u && basis.rank <= 4u);

    std::vector<uint8_t> arena;
    std::vector<nse::GnoExtentDesc> extents;
    const uint32_t num_pages = uint32_t(plain.size() / nse::kGnoPageSize);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t off = size_t(p) * nse::kGnoPageSize;
        std::vector<uint8_t> comp;
        const bool ok = nse::gno_hybrid::encode_lowrank_page(basis, plain.data() + off, nse::kGnoPageSize, comp);
        NSE_CHECK(ok && !comp.empty());
        nse::GnoExtentDesc ext{};
        ext.arena_offset = uint64_t(arena.size());
        ext.compressed_bytes = uint32_t(comp.size());
        ext.logical_bytes = nse::kGnoPageSize;
        ext.codec_mode = nse::kGnoCodecLowRankPage;
        ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
        arena.insert(arena.end(), comp.begin(), comp.end());
        extents.push_back(ext);
    }

    const uint32_t ks[] = {1u, 5u, 8u, 16u};
    std::mt19937 rng(888u);
    for (uint32_t K : ks) {
        std::vector<uint8_t> X(size_t(cols) * K);
        for (auto& v : X) v = uint8_t(rng());
        const auto y_oracle = dense_gemm_oracle(plain, rows, cols, X, K);

        // Mode A: Single-kernel fused V*X in shared memory (proj_VX == nullptr)
        {
            std::vector<int64_t> y_fused(size_t(rows) * K, 0);
            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.Y = y_fused.data();
            args.rows = rows;
            args.cols = cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            lr.V = basis.V.data();
            lr.proj_VX = nullptr;
            lr.denom = basis.denom;
            lr.rank = basis.rank;
            lr.cols = basis.cols;
            lr.valid = 1u;

            std::vector<int64_t> y_base;
            bool ok = false;
            const auto cmp = nse::compare_fused_vs_baseline(args, lr, &basis, y_base, ok);
            NSE_CHECK(ok);
            NSE_CHECK(y_fused == y_oracle);
            NSE_CHECK(y_base == y_oracle);
            NSE_CHECK(cmp.fused.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(cmp.baseline.decompressed_hbm_writeback_bytes == plain.size());
            NSE_CHECK(cmp.fused.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
            NSE_CHECK(cmp.fused.total_hbm_bytes() < cmp.baseline.total_hbm_bytes());
        }

        // Mode B: Precomputed proj_VX != nullptr (shared-basis V*X cache path)
        {
            std::vector<int64_t> proj_vx(size_t(basis.rank) * K, 0);
            for (uint32_t t = 0u; t < basis.rank; ++t) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const int64_t vt = int64_t(basis.V[size_t(t) * cols + c]);
                    for (uint32_t k = 0u; k < K; ++k) {
                        proj_vx[size_t(t) * K + k] += vt * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
                    }
                }
            }
            std::vector<int64_t> y_fused(size_t(rows) * K, 0);
            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.Y = y_fused.data();
            args.rows = rows;
            args.cols = cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            lr.V = basis.V.data();
            lr.proj_VX = proj_vx.data();
            lr.denom = basis.denom;
            lr.rank = basis.rank;
            lr.cols = basis.cols;
            lr.valid = 1u;

            nse::GnoWarpProfile prof{};
            NSE_CHECK(nse::simulate_fused_direct_gemm(args, lr, prof));
            NSE_CHECK(y_fused == y_oracle);
            NSE_CHECK(prof.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(prof.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
        }
    }
}

void test_fused_blocklz_all_shapes() {
    const uint32_t ks[] = {1u, 5u, 8u, 16u};
    for (uint32_t rem = 0u; rem < 4u; ++rem) {
        const uint32_t cols = 128u + rem;
        const uint32_t rows = 40u;
        const auto plain = make_lz_compressible(rows, cols);

        std::vector<uint8_t> arena;
        std::vector<nse::GnoExtentDesc> extents;
        const uint32_t num_pages = uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const size_t off = size_t(p) * nse::kGnoPageSize;
            const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plain.size() - off));
            std::vector<uint8_t> comp;
            const bool ok = nse::gno_hybrid::encode_block_lz(plain.data() + off, len, comp);
            NSE_CHECK(ok && !comp.empty());
            nse::GnoExtentDesc ext{};
            ext.arena_offset = uint64_t(arena.size());
            ext.compressed_bytes = uint32_t(comp.size());
            ext.logical_bytes = len;
            ext.codec_mode = nse::kGnoCodecBlockLz;
            ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
            arena.insert(arena.end(), comp.begin(), comp.end());
            extents.push_back(ext);
        }

        std::mt19937 rng(999u + rem);
        for (uint32_t K : ks) {
            std::vector<uint8_t> X(size_t(cols) * K);
            for (auto& v : X) v = uint8_t(rng());
            const auto y_oracle = dense_gemm_oracle(plain, rows, cols, X, K);
            std::vector<int64_t> y_fused(size_t(rows) * K, 0);

            nse::GnoDeviceGemmArgs args{};
            args.arena_base = arena.data();
            args.extents = extents.data();
            args.X = X.data();
            args.Y = y_fused.data();
            args.rows = rows;
            args.cols = cols;
            args.K = K;
            args.num_pages = num_pages;
            args.page_size = nse::kGnoPageSize;

            nse::GnoDeviceLowRankDesc lr{};
            std::vector<int64_t> y_base;
            bool ok = false;
            const auto cmp = nse::compare_fused_vs_baseline(args, lr, nullptr, y_base, ok);
            NSE_CHECK(ok);
            NSE_CHECK(y_fused == y_oracle);
            NSE_CHECK(y_base == y_oracle);
            NSE_CHECK(cmp.fused.decompressed_hbm_writeback_bytes == 0u);
            NSE_CHECK(cmp.baseline.decompressed_hbm_writeback_bytes == plain.size());
            NSE_CHECK(cmp.fused.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
            NSE_CHECK(cmp.fused.total_hbm_bytes() < cmp.baseline.total_hbm_bytes());
        }
    }
}

void test_profiler_coalescing_and_bank_conflict_sanity() {
    // 1. Aligned 128-byte coalesced global load: 32 lanes reading 32 contiguous bytes -> 1 transaction
    alignas(128) uint8_t gbuf[4096]{};
    {
        nse::SimWarpCtx ctx;
        ctx.begin_wave();
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ctx.set_lane(lane);
            ctx.mark_active();
            (void)ctx.ld_global_u8(gbuf + lane);
        }
        ctx.end_wave();
        NSE_CHECK(ctx.profile().hbm_read_tx_128b == 1u);
        NSE_CHECK(ctx.profile().hbm_read_bytes_coalesced == 128u);
        NSE_CHECK(ctx.profile().active_lane_utilization_pct() == 100.0);
    }

    // 2. Stride-128 scattered global load: 32 lanes hitting 32 distinct 128B lines -> 32 transactions
    {
        nse::SimWarpCtx ctx;
        ctx.begin_wave();
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ctx.set_lane(lane);
            ctx.mark_active();
            (void)ctx.ld_global_u8(gbuf + lane * 128u);
        }
        ctx.end_wave();
        NSE_CHECK(ctx.profile().hbm_read_tx_128b == 32u);
        NSE_CHECK(ctx.profile().hbm_read_bytes_coalesced == 4096u);
    }

    // 3. Shared memory: contiguous 32-bit reads -> 0 conflicts; same-word broadcast -> 0 conflicts;
    //    stride-32 (same bank, 32 distinct words) -> 31-way bank conflict!
    alignas(128) int32_t sbuf[1024]{};
    {
        nse::SimWarpCtx ctx(sbuf);
        // Contiguous
        ctx.begin_wave();
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ctx.set_lane(lane);
            ctx.mark_active();
            (void)ctx.ld_smem_i32(sbuf, lane);
        }
        ctx.end_wave();
        NSE_CHECK(ctx.profile().smem_bank_conflicts == 0u);

        // Broadcast (all 32 lanes read sbuf[0])
        ctx.reset_profile();
        ctx.begin_wave();
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ctx.set_lane(lane);
            ctx.mark_active();
            (void)ctx.ld_smem_i32(sbuf, 0u);
        }
        ctx.end_wave();
        NSE_CHECK(ctx.profile().smem_bank_conflicts == 0u);

        // 32-way conflict (all 32 lanes hit bank 0 at distinct words 0, 32, 64, ...)
        ctx.reset_profile();
        ctx.begin_wave();
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            ctx.set_lane(lane);
            ctx.mark_active();
            (void)ctx.ld_smem_i32(sbuf, lane * 32u);
        }
        ctx.end_wave();
        NSE_CHECK(ctx.profile().smem_bank_conflicts == 31u);
    }
}

} // namespace

int main() {
    try {
        test_byteplane_direct4_edge_shapes_and_modes();
        test_lowrank_fused_and_precomputed_vx();
        test_fused_blocklz_all_shapes();
        test_profiler_coalescing_and_bank_conflict_sanity();
        std::cout << "test_gno_warp_kernels: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_gno_warp_kernels FAIL: " << e.what() << '\n';
        return 1;
    }
}
