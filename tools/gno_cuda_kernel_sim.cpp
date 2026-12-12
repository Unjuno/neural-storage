#include "nse/gno_warp_sim.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> read_file_bytes(const std::string& path, size_t max_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open benchmark input: " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() > max_bytes) buf.resize(max_bytes);
    if (buf.empty()) throw std::runtime_error("empty benchmark input: " + path);
    return buf;
}

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* arow = A.data() + size_t(r) * cols;
        int64_t* yrow = Y.data() + size_t(r) * K;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int64_t av = int64_t(nse::signed_byte(arow[c]));
            const uint8_t* xrow = X.data() + size_t(c) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                yrow[k] += av * int64_t(nse::signed_byte(xrow[k]));
            }
        }
    }
    return Y;
}

struct PackedDeviceWorkload {
    std::string name;
    std::string kernel_name;
    uint8_t target_codec = nse::kGnoCodecRaw;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    std::vector<uint8_t> plain;
    std::vector<uint8_t> arena;
    std::vector<nse::GnoExtentDesc> extents;
    nse::gno_hybrid::GnoLowRankBasis lr_basis{};
    uint32_t compressed_pages = 0u;
    uint32_t raw_fallback_pages = 0u;
};

PackedDeviceWorkload pack_workload(const std::string& name, const std::string& kernel_name,
                                   uint8_t target_codec, const std::vector<uint8_t>& plain,
                                   uint32_t rows, uint32_t cols) {
    PackedDeviceWorkload w;
    w.name = name;
    w.kernel_name = kernel_name;
    w.target_codec = target_codec;
    w.rows = rows;
    w.cols = cols;
    w.plain = plain;

    if (target_codec == nse::kGnoCodecLowRankPage) {
        w.lr_basis = nse::gno_hybrid::fit_exact_lowrank_basis(plain.data(), rows, cols, 4u);
    }

    const uint32_t num_pages = uint32_t((plain.size() + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
    w.extents.reserve(num_pages);
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t off = size_t(p) * nse::kGnoPageSize;
        const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plain.size() - off));
        const uint8_t* src = plain.data() + off;

        std::vector<uint8_t> comp;
        bool ok = false;
        if (target_codec == nse::kGnoCodecBytePlaneDirect4) {
            ok = nse::gno_hybrid::encode_byte_plane_direct4(src, len, comp);
        } else if (target_codec == nse::kGnoCodecLowRankPage && w.lr_basis.valid) {
            ok = nse::gno_hybrid::encode_lowrank_page(w.lr_basis, src, len, comp);
        } else if (target_codec == nse::kGnoCodecBlockLz) {
            ok = nse::gno_hybrid::encode_block_lz(src, len, comp);
        }

        // Align each extent in arena to 16 bytes for clean coalescing
        while ((w.arena.size() & 15u) != 0u) w.arena.push_back(0u);
        nse::GnoExtentDesc ext{};
        ext.arena_offset = uint64_t(w.arena.size());
        ext.logical_bytes = len;
        ext.crc32 = nse::crc32(src, len);
        ext.content_version = 1u;
        ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;

        if (ok && !comp.empty()) {
            ext.compressed_bytes = uint32_t(comp.size());
            ext.codec_mode = target_codec;
            w.arena.insert(w.arena.end(), comp.begin(), comp.end());
            ++w.compressed_pages;
        } else {
            ext.compressed_bytes = len;
            ext.codec_mode = nse::kGnoCodecRaw;
            w.arena.insert(w.arena.end(), src, src + len);
            ++w.raw_fallback_pages;
        }
        w.extents.push_back(ext);
    }
    return w;
}

std::vector<uint8_t> make_fp32_stride4(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(5505);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        plain[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        if (i + 1 < plain.size()) plain[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
        if (i + 2 < plain.size()) plain[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        if (i + 3 < plain.size()) plain[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;
    }
    return plain;
}

std::vector<uint8_t> make_os_int32_pt(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    std::mt19937 rng(6606);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t pte_idx = uint32_t(i >> 2);
        plain[i + 0] = uint8_t((pte_idx & 0x3Fu) << 2);
        if (i + 1 < plain.size()) plain[i + 1] = uint8_t(((pte_idx >> 6) & 0x03u) * 0x11u);
        if (i + 2 < plain.size()) plain[i + 2] = ((rng() % 24) == 0) ? 0x03u : 0x01u;
        if (i + 3 < plain.size()) plain[i + 3] = ((rng() % 32) == 0) ? 0x83u : 0x80u;
    }
    return plain;
}

std::vector<uint8_t> make_lowrank_rank2(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> plain(size_t(rows) * cols, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const int u1 = int(r / 32) - 4, u2 = int(r % 4) - 2;
        for (uint32_t c = 0u; c < cols; ++c) {
            const int v1 = int(c / 64) - 4, v2 = int(c % 8) - 4;
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    return plain;
}

std::vector<uint8_t> make_real_file(const std::string& path, uint32_t cols, uint32_t& rows_out) {
    auto bytes = read_file_bytes(path, 131072u);
    rows_out = uint32_t(bytes.size() / cols);
    bytes.resize(size_t(rows_out) * cols);
    return bytes;
}

struct SimResultRow {
    std::string workload;
    std::string kernel;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t K = 0u;
    uint32_t num_pages = 0u;
    uint32_t compressed_pages = 0u;
    uint64_t logical_bytes = 0u;
    uint64_t compressed_bytes = 0u;
    bool bit_exact_parity = false;
    nse::GnoWarpSimComparison cmp{};
};

SimResultRow run_case(const PackedDeviceWorkload& w, uint32_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> X(size_t(w.cols) * K);
    for (auto& v : X) v = uint8_t(rng());

    const auto y_oracle = dense_gemm_oracle(w.plain, w.rows, w.cols, X, K);
    std::vector<int64_t> y_fused(size_t(w.rows) * K, 0);

    nse::GnoDeviceGemmArgs args{};
    args.arena_base = w.arena.data();
    args.extents = w.extents.data();
    args.X = X.data();
    args.Y = y_fused.data();
    args.rows = w.rows;
    args.cols = w.cols;
    args.K = K;
    args.num_pages = uint32_t(w.extents.size());
    args.page_size = nse::kGnoPageSize;
    args.flags = 0u;

    nse::GnoDeviceLowRankDesc lr{};
    if (w.lr_basis.valid) {
        lr.V = w.lr_basis.V.data();
        lr.proj_VX = nullptr; // Single-kernel fused V*X in shared memory!
        lr.denom = w.lr_basis.denom;
        lr.rank = w.lr_basis.rank;
        lr.cols = w.lr_basis.cols;
        lr.valid = 1u;
    }

    std::vector<int64_t> y_base;
    bool ok = false;
    const auto cmp = nse::compare_fused_vs_baseline(
        args, lr, w.lr_basis.valid ? &w.lr_basis : nullptr, y_base, ok);
    if (!ok) {
        throw std::runtime_error("Warp kernel simulation failed on " + w.name);
    }
    if (y_fused != y_oracle) {
        throw std::runtime_error("Bit-exact parity FAILED (fused vs oracle) on " + w.name +
                                 " K=" + std::to_string(K));
    }
    if (y_base != y_oracle) {
        throw std::runtime_error("Bit-exact parity FAILED (baseline vs oracle) on " + w.name +
                                 " K=" + std::to_string(K));
    }
    if (cmp.fused.decompressed_hbm_writeback_bytes != 0u) {
        throw std::runtime_error("0 B decompressed HBM writeback invariant violated on " + w.name);
    }
    if (cmp.fused.smem_footprint_bytes > nse::kGnoMaxSharedBytes) {
        throw std::runtime_error("Shared memory exceeded 48 KiB on " + w.name);
    }

    uint64_t comp_bytes = w.lr_basis.byte_size();
    for (const auto& e : w.extents) comp_bytes += e.compressed_bytes;

    SimResultRow row;
    row.workload = w.name;
    row.kernel = w.kernel_name;
    row.rows = w.rows;
    row.cols = w.cols;
    row.K = K;
    row.num_pages = uint32_t(w.extents.size());
    row.compressed_pages = w.compressed_pages;
    row.logical_bytes = w.plain.size();
    row.compressed_bytes = comp_bytes;
    row.bit_exact_parity = true;
    row.cmp = cmp;
    return row;
}

void write_json(std::ostream& os, const std::vector<SimResultRow>& rows) {
    os << "{\n";
    os << "  \"methodology\": \"Deterministic Warp-32 functional simulation + 128B coalesced HBM transaction counter + 32-bank shared-memory conflict counter + analytical HBM roofline ratio (physical GPU wall-clock pending Issue #1)\",\n";
    os << "  \"warp_size\": 32,\n";
    os << "  \"hbm_cacheline_bytes\": 128,\n";
    os << "  \"smem_banks\": 32,\n";
    os << "  \"smem_limit_bytes\": " << nse::kGnoMaxSharedBytes << ",\n";
    os << "  \"results\": [\n";
    os << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        const auto& f = r.cmp.fused;
        const auto& b = r.cmp.baseline;
        const double cr = (r.compressed_bytes > 0u)
                              ? (double(r.logical_bytes) / double(r.compressed_bytes))
                              : 1.0;
        os << "    {\n"
           << "      \"workload\": \"" << r.workload << "\",\n"
           << "      \"kernel\": \"" << r.kernel << "\",\n"
           << "      \"rows\": " << r.rows << ",\n"
           << "      \"cols\": " << r.cols << ",\n"
           << "      \"K\": " << r.K << ",\n"
           << "      \"num_pages\": " << r.num_pages << ",\n"
           << "      \"compressed_pages\": " << r.compressed_pages << ",\n"
           << "      \"logical_bytes\": " << r.logical_bytes << ",\n"
           << "      \"compressed_bytes\": " << r.compressed_bytes << ",\n"
           << "      \"compression_ratio\": " << cr << ",\n"
           << "      \"bit_exact_parity\": " << (r.bit_exact_parity ? "true" : "false") << ",\n"
           << "      \"fused\": {\n"
           << "        \"kernel_launches\": " << f.kernel_launches << ",\n"
           << "        \"warp_waves\": " << f.warp_waves << ",\n"
           << "        \"active_lane_utilization_pct\": " << f.active_lane_utilization_pct() << ",\n"
           << "        \"hbm_read_tx_128b\": " << f.hbm_read_tx_128b << ",\n"
           << "        \"hbm_write_tx_128b\": " << f.hbm_write_tx_128b << ",\n"
           << "        \"total_hbm_bytes\": " << f.total_hbm_bytes() << ",\n"
           << "        \"decompressed_hbm_writeback_bytes\": " << f.decompressed_hbm_writeback_bytes << ",\n"
           << "        \"smem_footprint_bytes\": " << f.smem_footprint_bytes << ",\n"
           << "        \"smem_bank_conflicts\": " << f.smem_bank_conflicts << "\n"
           << "      },\n"
           << "      \"baseline_decompress_then_gemm\": {\n"
           << "        \"kernel_launches\": " << b.kernel_launches << ",\n"
           << "        \"warp_waves\": " << b.warp_waves << ",\n"
           << "        \"active_lane_utilization_pct\": " << b.active_lane_utilization_pct() << ",\n"
           << "        \"hbm_read_tx_128b\": " << b.hbm_read_tx_128b << ",\n"
           << "        \"hbm_write_tx_128b\": " << b.hbm_write_tx_128b << ",\n"
           << "        \"total_hbm_bytes\": " << b.total_hbm_bytes() << ",\n"
           << "        \"decompressed_hbm_writeback_bytes\": " << b.decompressed_hbm_writeback_bytes << ",\n"
           << "        \"smem_footprint_bytes\": " << b.smem_footprint_bytes << ",\n"
           << "        \"smem_bank_conflicts\": " << b.smem_bank_conflicts << "\n"
           << "      },\n"
           << "      \"analytical_hbm_speedup\": " << r.cmp.analytical_hbm_speedup << ",\n"
           << "      \"hbm_traffic_reduction_pct\": " << r.cmp.hbm_traffic_reduction_pct << "\n"
           << "    }" << ((i + 1u < rows.size()) ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}


struct SwizzledCompareRow {
    std::string workload;
    std::string category;
    std::string baseline_kernel;
    std::string optimized_kernel;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t K = 0u;
    uint32_t num_pages = 0u;
    uint32_t compressed_pages = 0u;
    uint64_t logical_bytes = 0u;
    uint64_t compressed_bytes = 0u;
    bool bit_exact_parity = false;
    nse::GnoWarpSimComparison before_cmp{};
    nse::GnoWarpSimComparison after_cmp{};
};

SwizzledCompareRow run_swizzled_case(const PackedDeviceWorkload& w,
                                     const std::string& category,
                                     const std::string& opt_kernel,
                                     uint32_t K,
                                     uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> X(size_t(w.cols) * K);
    for (auto& v : X) v = uint8_t(rng());

    const auto y_oracle = dense_gemm_oracle(w.plain, w.rows, w.cols, X, K);
    std::vector<int64_t> y_before(size_t(w.rows) * K, 0);
    std::vector<int64_t> y_after(size_t(w.rows) * K, 0);

    nse::GnoDeviceGemmArgs args{};
    args.arena_base = w.arena.data();
    args.extents = w.extents.data();
    args.X = X.data();
    args.rows = w.rows;
    args.cols = w.cols;
    args.K = K;
    args.num_pages = uint32_t(w.extents.size());
    args.page_size = nse::kGnoPageSize;
    args.flags = 0u;

    nse::GnoDeviceLowRankDesc lr{};
    if (w.lr_basis.valid) {
        lr.V = w.lr_basis.V.data();
        lr.proj_VX = nullptr;
        lr.denom = w.lr_basis.denom;
        lr.rank = w.lr_basis.rank;
        lr.cols = w.lr_basis.cols;
        lr.valid = 1u;
    }

    std::vector<int64_t> y_base;
    bool ok_before = false;
    args.Y = y_before.data();
    const auto before_cmp = nse::compare_fused_vs_baseline(
        args, lr, w.lr_basis.valid ? &w.lr_basis : nullptr, y_base, ok_before);
    if (!ok_before) {
        throw std::runtime_error("PR #34 baseline simulation failed on " + w.name);
    }

    nse::GnoWarpSimComparison after_cmp{};
    args.Y = y_after.data();
    const bool ok_after = nse::simulate_fused_direct_gemm_swizzled(args, lr, after_cmp.fused);
    if (!ok_after) {
        throw std::runtime_error("Track A swizzled simulation failed on " + w.name);
    }
    after_cmp.baseline = before_cmp.baseline;
    if (after_cmp.fused.total_hbm_bytes() > 0u) {
        after_cmp.analytical_hbm_speedup =
            double(after_cmp.baseline.total_hbm_bytes()) / double(after_cmp.fused.total_hbm_bytes());
        after_cmp.hbm_traffic_reduction_pct =
            100.0 * (1.0 - double(after_cmp.fused.total_hbm_bytes()) /
                               double(std::max<uint64_t>(1u, after_cmp.baseline.total_hbm_bytes())));
    }

    if (y_before != y_oracle || y_after != y_oracle || y_base != y_oracle) {
        throw std::runtime_error("Bit-exact parity FAILED on " + w.name + " K=" + std::to_string(K));
    }
    if (after_cmp.fused.decompressed_hbm_writeback_bytes != 0u) {
        throw std::runtime_error("0 B writeback invariant violated on " + w.name);
    }
    if (after_cmp.fused.smem_footprint_bytes > nse::kGnoMaxSharedBytes) {
        throw std::runtime_error("Shared memory exceeded 48 KiB on " + w.name);
    }

    uint64_t comp_bytes = w.lr_basis.byte_size();
    for (const auto& e : w.extents) comp_bytes += e.compressed_bytes;

    SwizzledCompareRow r;
    r.workload = w.name;
    r.category = category;
    r.baseline_kernel = w.kernel_name;
    r.optimized_kernel = opt_kernel;
    r.rows = w.rows;
    r.cols = w.cols;
    r.K = K;
    r.num_pages = uint32_t(w.extents.size());
    r.compressed_pages = w.compressed_pages;
    r.logical_bytes = w.plain.size();
    r.compressed_bytes = comp_bytes;
    r.bit_exact_parity = true;
    r.before_cmp = before_cmp;
    r.after_cmp = after_cmp;
    return r;
}

struct SharedBasisBatchResultRow {
    std::string workload;
    uint32_t M = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t rank = 0u;
    uint32_t K = 0u;
    uint64_t total_logical_bytes = 0u;
    uint64_t shared_v_bytes = 0u;
    uint64_t total_compressed_pages_bytes = 0u;
    bool bit_exact_parity = false;
    nse::GnoLowRankBatchComparison cmp{};
};

SharedBasisBatchResultRow run_shared_basis_batch_case(uint32_t M,
                                                      uint32_t rows,
                                                      uint32_t cols,
                                                      uint32_t K,
                                                      uint32_t seed) {
    // Build a shared low-rank right basis V (rank 2) on object 0, then construct M distinct
    // objects sharing V with distinct row factors U_m and sparse residuals R_m (~1.5% nnz).
    std::vector<std::vector<uint8_t>> plains(M, std::vector<uint8_t>(size_t(rows) * cols, 0u));
    std::mt19937 rng(seed);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t r = 0u; r < rows; ++r) {
            const int u1 = int((r + m * 7u) / 32u) - 4;
            const int u2 = int((r + m * 3u) % 4u) - 2;
            for (uint32_t c = 0u; c < cols; ++c) {
                const int v1 = int(c / 64u) - 4;
                const int v2 = int(c % 8u) - 4;
                int val = u1 * v1 + u2 * v2;
                if (((r * 131u + c * 17u + m * 29u) % 67u) == 0u) {
                    val += int((rng() % 9u)) - 4;
                }
                val = std::max(-128, std::min(127, val));
                plains[m][size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
            }
        }
    }

    const auto pure_basis_src = make_lowrank_rank2(rows, cols);
    const auto shared_basis = nse::gno_hybrid::fit_exact_lowrank_basis(
        pure_basis_src.data(), rows, cols, 4u);
    if (!shared_basis.valid) {
        throw std::runtime_error("Failed to fit shared low-rank basis");
    }

    const uint32_t num_pages = uint32_t((size_t(rows) * cols + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
    std::vector<std::vector<uint8_t>> arenas(M);
    std::vector<std::vector<nse::GnoExtentDesc>> extents_list(M);
    uint64_t total_pages_comp = 0u;

    for (uint32_t m = 0u; m < M; ++m) {
        extents_list[m].reserve(num_pages);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const size_t off = size_t(p) * nse::kGnoPageSize;
            const uint32_t len = uint32_t(std::min<size_t>(nse::kGnoPageSize, plains[m].size() - off));
            const uint8_t* src = plains[m].data() + off;
            std::vector<uint8_t> comp;
            const bool ok = nse::gno_hybrid::encode_lowrank_page(shared_basis, src, len, comp);

            while ((arenas[m].size() & 15u) != 0u) arenas[m].push_back(0u);
            nse::GnoExtentDesc ext{};
            ext.arena_offset = uint64_t(arenas[m].size());
            ext.logical_bytes = len;
            ext.crc32 = nse::crc32(src, len);
            ext.content_version = 1u;
            ext.flags = nse::kGnoExtentValid | nse::kGnoExtentDirectCompiled;
            if (ok && !comp.empty()) {
                ext.compressed_bytes = uint32_t(comp.size());
                ext.codec_mode = nse::kGnoCodecLowRankPage;
                arenas[m].insert(arenas[m].end(), comp.begin(), comp.end());
            } else {
                ext.compressed_bytes = len;
                ext.codec_mode = nse::kGnoCodecRaw;
                arenas[m].insert(arenas[m].end(), src, src + len);
            }
            total_pages_comp += ext.compressed_bytes;
            extents_list[m].push_back(ext);
        }
    }

    std::vector<uint8_t> X(size_t(cols) * K);
    for (auto& v : X) v = uint8_t(rng());

    std::vector<std::vector<int64_t>> y_batch(M, std::vector<int64_t>(size_t(rows) * K, 0));
    std::vector<nse::GnoDeviceLowRankObject> objs(M);
    for (uint32_t m = 0u; m < M; ++m) {
        objs[m].arena_base = arenas[m].data();
        objs[m].extents = extents_list[m].data();
        objs[m].Y = y_batch[m].data();
        objs[m].num_pages = num_pages;
    }

    nse::GnoDeviceLowRankBatchArgs batch{};
    batch.objects = objs.data();
    batch.num_objects = M;
    batch.X = X.data();
    batch.rows = rows;
    batch.cols = cols;
    batch.K = K;
    batch.page_size = nse::kGnoPageSize;

    nse::GnoDeviceLowRankDesc lr{};
    lr.V = shared_basis.V.data();
    lr.proj_VX = nullptr;
    lr.denom = shared_basis.denom;
    lr.rank = shared_basis.rank;
    lr.cols = shared_basis.cols;
    lr.valid = 1u;

    std::vector<std::vector<int64_t>> y_indep;
    std::vector<std::vector<int64_t>> y_dense;
    bool ok = false;
    const auto cmp = nse::compare_shared_basis_lowrank_batch(
        batch, lr, shared_basis, num_pages, y_indep, y_dense, ok);
    if (!ok) {
        throw std::runtime_error("Shared-basis batch simulation failed for M=" + std::to_string(M));
    }
    for (uint32_t m = 0u; m < M; ++m) {
        const auto oracle = dense_gemm_oracle(plains[m], rows, cols, X, K);
        if (y_batch[m] != oracle || y_indep[m] != oracle || y_dense[m] != oracle) {
            throw std::runtime_error("Bit-exact parity FAILED on shared-basis batch M=" +
                                     std::to_string(M) + " obj=" + std::to_string(m));
        }
    }
    if (cmp.fused_batch.decompressed_hbm_writeback_bytes != 0u) {
        throw std::runtime_error("0 B writeback invariant violated on shared-basis batch");
    }
    if (cmp.fused_batch.smem_footprint_bytes > nse::kGnoMaxSharedBytes) {
        throw std::runtime_error("Shared memory exceeded 48 KiB on shared-basis batch");
    }

    SharedBasisBatchResultRow out;
    out.workload = "shared_basis_lowrank_M" + std::to_string(M) + "_r" + std::to_string(shared_basis.rank);
    out.M = M;
    out.rows = rows;
    out.cols = cols;
    out.rank = shared_basis.rank;
    out.K = K;
    out.total_logical_bytes = uint64_t(M) * rows * cols;
    out.shared_v_bytes = shared_basis.byte_size();
    out.total_compressed_pages_bytes = total_pages_comp;
    out.bit_exact_parity = true;
    out.cmp = cmp;
    return out;
}

void write_profile_json(std::ostream& os, const nse::GnoWarpProfile& p, const char* indent) {
    os << indent << "{\n"
       << indent << "  \"kernel_launches\": " << p.kernel_launches << ",\n"
       << indent << "  \"warp_waves\": " << p.warp_waves << ",\n"
       << indent << "  \"active_lane_utilization_pct\": " << p.active_lane_utilization_pct() << ",\n"
       << indent << "  \"hbm_read_tx_128b\": " << p.hbm_read_tx_128b << ",\n"
       << indent << "  \"hbm_write_tx_128b\": " << p.hbm_write_tx_128b << ",\n"
       << indent << "  \"total_hbm_bytes\": " << p.total_hbm_bytes() << ",\n"
       << indent << "  \"decompressed_hbm_writeback_bytes\": " << p.decompressed_hbm_writeback_bytes << ",\n"
       << indent << "  \"smem_footprint_bytes\": " << p.smem_footprint_bytes << ",\n"
       << indent << "  \"smem_bank_conflicts\": " << p.smem_bank_conflicts << "\n"
       << indent << "}";
}

void write_swizzled_json(std::ostream& os,
                         const std::vector<SwizzledCompareRow>& cmp_rows,
                         const std::vector<SharedBasisBatchResultRow>& batch_rows) {
    os << "{\n";
    os << "  \"methodology\": \"Track A deterministic Warp-32 functional simulation comparing PR #34 baseline vs swizzled BytePlaneDirect4, cooperative BlockLz, and multi-object shared-basis LowRank batch kernels (128B coalesced HBM transactions, 32-bank shared-memory conflict counter, active-lane efficiency; physical GPU wall-clock validation pending Issue #1)\",\n";
    os << "  \"warp_size\": 32,\n";
    os << "  \"hbm_cacheline_bytes\": 128,\n";
    os << "  \"smem_banks\": 32,\n";
    os << "  \"smem_limit_bytes\": " << nse::kGnoMaxSharedBytes << ",\n";
    os << "  \"swizzled_and_coop_results\": [\n";
    os << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < cmp_rows.size(); ++i) {
        const auto& r = cmp_rows[i];
        const double cr = (r.compressed_bytes > 0u)
                              ? (double(r.logical_bytes) / double(r.compressed_bytes))
                              : 1.0;
        const double lane_before = r.before_cmp.fused.active_lane_utilization_pct();
        const double lane_after = r.after_cmp.fused.active_lane_utilization_pct();
        os << "    {\n"
           << "      \"workload\": \"" << r.workload << "\",\n"
           << "      \"category\": \"" << r.category << "\",\n"
           << "      \"baseline_kernel\": \"" << r.baseline_kernel << "\",\n"
           << "      \"optimized_kernel\": \"" << r.optimized_kernel << "\",\n"
           << "      \"rows\": " << r.rows << ",\n"
           << "      \"cols\": " << r.cols << ",\n"
           << "      \"K\": " << r.K << ",\n"
           << "      \"num_pages\": " << r.num_pages << ",\n"
           << "      \"compressed_pages\": " << r.compressed_pages << ",\n"
           << "      \"logical_bytes\": " << r.logical_bytes << ",\n"
           << "      \"compressed_bytes\": " << r.compressed_bytes << ",\n"
           << "      \"compression_ratio\": " << cr << ",\n"
           << "      \"bit_exact_parity\": " << (r.bit_exact_parity ? "true" : "false") << ",\n"
           << "      \"before_pr34\": ";
        write_profile_json(os, r.before_cmp.fused, "      ");
        os << ",\n"
           << "      \"after_track_a\": ";
        write_profile_json(os, r.after_cmp.fused, "      ");
        os << ",\n"
           << "      \"baseline_decompress_then_gemm\": ";
        write_profile_json(os, r.after_cmp.baseline, "      ");
        os << ",\n"
           << "      \"bank_conflicts_eliminated\": "
           << (r.before_cmp.fused.smem_bank_conflicts >= r.after_cmp.fused.smem_bank_conflicts
                   ? (r.before_cmp.fused.smem_bank_conflicts - r.after_cmp.fused.smem_bank_conflicts)
                   : 0u)
           << ",\n"
           << "      \"active_lane_gain_pct_points\": " << (lane_after - lane_before) << ",\n"
           << "      \"analytical_hbm_speedup_vs_decompress\": " << r.after_cmp.analytical_hbm_speedup << ",\n"
           << "      \"hbm_traffic_reduction_vs_decompress_pct\": " << r.after_cmp.hbm_traffic_reduction_pct << "\n"
           << "    }" << ((i + 1u < cmp_rows.size()) ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"shared_basis_lowrank_batch_results\": [\n";
    for (size_t i = 0; i < batch_rows.size(); ++i) {
        const auto& r = batch_rows[i];
        os << "    {\n"
           << "      \"workload\": \"" << r.workload << "\",\n"
           << "      \"M\": " << r.M << ",\n"
           << "      \"rows\": " << r.rows << ",\n"
           << "      \"cols\": " << r.cols << ",\n"
           << "      \"rank\": " << r.rank << ",\n"
           << "      \"K\": " << r.K << ",\n"
           << "      \"total_logical_bytes\": " << r.total_logical_bytes << ",\n"
           << "      \"shared_v_bytes\": " << r.shared_v_bytes << ",\n"
           << "      \"total_compressed_pages_bytes\": " << r.total_compressed_pages_bytes << ",\n"
           << "      \"bit_exact_parity\": " << (r.bit_exact_parity ? "true" : "false") << ",\n"
           << "      \"fused_shared_basis_batch\": ";
        write_profile_json(os, r.cmp.fused_batch, "      ");
        os << ",\n"
           << "      \"independent_per_object_lowrank\": ";
        write_profile_json(os, r.cmp.independent_lowrank, "      ");
        os << ",\n"
           << "      \"uncompressed_dense_baseline\": ";
        write_profile_json(os, r.cmp.dense_baseline, "      ");
        os << ",\n"
           << "      \"hbm_reduction_vs_independent_pct\": " << r.cmp.hbm_reduction_vs_independent_pct << ",\n"
           << "      \"hbm_reduction_vs_dense_pct\": " << r.cmp.hbm_reduction_vs_dense_pct << ",\n"
           << "      \"analytical_speedup_vs_independent\": " << r.cmp.speedup_vs_independent << ",\n"
           << "      \"analytical_speedup_vs_dense\": " << r.cmp.speedup_vs_dense << "\n"
           << "    }" << ((i + 1u < batch_rows.size()) ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool swizzled_bench = false;
        int arg_idx = 1;
        if (argc > 1 && std::string(argv[1]) == "--swizzled-bench") {
            swizzled_bench = true;
            arg_idx = 2;
        }
        const std::string repo_root = (argc > arg_idx) ? argv[arg_idx] : ".";
        const std::string out_path = (argc > arg_idx + 1) ? argv[arg_idx + 1] : "";

        if (swizzled_bench) {
            std::vector<SwizzledCompareRow> cmp_rows;
            uint32_t seed = 9001u;

            // 1. BytePlaneDirect4: PR #34 vs Swizzled Zero-Bank-Conflict
            auto w_fp32 = pack_workload("nn_tensor_fp32_bytes", "gno_warp_byteplane_direct4_gemm",
                                        nse::kGnoCodecBytePlaneDirect4,
                                        make_fp32_stride4(256u, 512u), 256u, 512u);
            auto w_pt = pack_workload("os_int32_page_table", "gno_warp_byteplane_direct4_gemm",
                                      nse::kGnoCodecBytePlaneDirect4,
                                      make_os_int32_pt(256u, 512u), 256u, 512u);
            for (uint32_t K : {1u, 8u, 16u}) {
                cmp_rows.push_back(run_swizzled_case(
                    w_fp32, "byteplane_direct4", "gno_warp_byteplane_direct4_swizzled_gemm", K, seed++));
            }
            for (uint32_t K : {1u, 8u, 16u}) {
                cmp_rows.push_back(run_swizzled_case(
                    w_pt, "byteplane_direct4", "gno_warp_byteplane_direct4_swizzled_gemm", K, seed++));
            }
            for (uint32_t rem = 0u; rem < 4u; ++rem) {
                const uint32_t cols = 256u + rem;
                const uint32_t rows = 32u;
                auto w_edge = pack_workload(
                    "edge_fp32_cols" + std::to_string(cols), "gno_warp_byteplane_direct4_gemm",
                    nse::kGnoCodecBytePlaneDirect4, make_fp32_stride4(rows, cols), rows, cols);
                for (uint32_t K : {1u, 8u}) {
                    cmp_rows.push_back(run_swizzled_case(
                        w_edge, "byteplane_direct4_edge", "gno_warp_byteplane_direct4_swizzled_gemm", K, seed++));
                }
            }

            // 2. BlockLz: PR #34 vs Warp-Cooperative
            {
                uint32_t rows = 0u;
                auto bytes = make_real_file(repo_root + "/src/storage.cpp", 256u, rows);
                auto w_src = pack_workload("real_src_storage", "gno_warp_fused_blocklz_gemm",
                                           nse::kGnoCodecBlockLz, bytes, rows, 256u);
                for (uint32_t K : {1u, 8u, 16u}) {
                    cmp_rows.push_back(run_swizzled_case(
                        w_src, "blocklz_coop", "gno_warp_fused_blocklz_coop_gemm", K, seed++));
                }
            }
            {
                uint32_t rows = 0u;
                auto bytes = make_real_file(repo_root + "/docs/gpu-native-os-contract.md", 256u, rows);
                auto w_doc = pack_workload("real_doc_contract", "gno_warp_fused_blocklz_gemm",
                                           nse::kGnoCodecBlockLz, bytes, rows, 256u);
                for (uint32_t K : {1u, 8u, 16u}) {
                    cmp_rows.push_back(run_swizzled_case(
                        w_doc, "blocklz_coop", "gno_warp_fused_blocklz_coop_gemm", K, seed++));
                }
            }

            // 3. Multi-Object Shared-Basis LowRank Batch (M=1, 4, 8; K=1, 8, 16)
            std::vector<SharedBasisBatchResultRow> batch_rows;
            for (uint32_t M : {1u, 4u, 8u}) {
                for (uint32_t K : {1u, 8u, 16u}) {
                    batch_rows.push_back(run_shared_basis_batch_case(M, 256u, 512u, K, seed++));
                }
            }

            if (!out_path.empty()) {
                std::ofstream out(out_path, std::ios::binary);
                if (!out) throw std::runtime_error("cannot write output JSON: " + out_path);
                write_swizzled_json(out, cmp_rows, batch_rows);
            } else {
                write_swizzled_json(std::cout, cmp_rows, batch_rows);
            }
            return 0;
        }

        std::vector<PackedDeviceWorkload> workloads;
        workloads.push_back(pack_workload("nn_tensor_fp32_bytes", "gno_warp_byteplane_direct4_gemm",
                                          nse::kGnoCodecBytePlaneDirect4,
                                          make_fp32_stride4(256u, 512u), 256u, 512u));
        workloads.push_back(pack_workload("os_int32_page_table", "gno_warp_byteplane_direct4_gemm",
                                          nse::kGnoCodecBytePlaneDirect4,
                                          make_os_int32_pt(256u, 512u), 256u, 512u));
        workloads.push_back(pack_workload("lowrank_rank2_int8", "gno_warp_lowrank_gemm",
                                          nse::kGnoCodecLowRankPage,
                                          make_lowrank_rank2(256u, 512u), 256u, 512u));
        {
            uint32_t rows = 0u;
            auto bytes = make_real_file(repo_root + "/src/storage.cpp", 256u, rows);
            workloads.push_back(pack_workload("real_src_storage", "gno_warp_fused_blocklz_gemm",
                                              nse::kGnoCodecBlockLz, bytes, rows, 256u));
        }
        {
            uint32_t rows = 0u;
            auto bytes = make_real_file(repo_root + "/docs/gpu-native-os-contract.md", 256u, rows);
            workloads.push_back(pack_workload("real_doc_contract", "gno_warp_fused_blocklz_gemm",
                                              nse::kGnoCodecBlockLz, bytes, rows, 256u));
        }

        // Edge shapes: cols % 4 in {0, 1, 2, 3}
        for (uint32_t rem = 0u; rem < 4u; ++rem) {
            const uint32_t cols = 256u + rem;
            const uint32_t rows = 32u;
            workloads.push_back(pack_workload(
                "edge_fp32_cols" + std::to_string(cols), "gno_warp_byteplane_direct4_gemm",
                nse::kGnoCodecBytePlaneDirect4, make_fp32_stride4(rows, cols), rows, cols));
        }

        std::vector<SimResultRow> results;
        uint32_t seed = 9001u;
        for (const auto& w : workloads) {
            const bool is_edge = (w.name.rfind("edge_", 0) == 0);
            const std::vector<uint32_t> ks = is_edge ? std::vector<uint32_t>{1u, 8u}
                                                     : std::vector<uint32_t>{1u, 8u, 16u};
            for (uint32_t K : ks) {
                results.push_back(run_case(w, K, seed++));
            }
        }

        if (!out_path.empty()) {
            std::ofstream out(out_path, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write output JSON: " + out_path);
            write_json(out, results);
        } else {
            write_json(std::cout, results);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gno_cuda_kernel_sim FAIL: " << e.what() << '\n';
        return 1;
    }
}
