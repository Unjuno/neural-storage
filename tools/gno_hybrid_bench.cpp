#include "nse/gno_delta_journal.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::vector<uint8_t> read_file_bytes(const std::string& path, size_t max_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open benchmark input: " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() > max_bytes) buf.resize(max_bytes);
    if (buf.empty()) throw std::runtime_error("empty benchmark input: " + path);
    return buf;
}

nse::PackedMatrix pack_baseline(const std::vector<uint8_t>& plain,
                                const std::vector<nse::Model>& models,
                                const std::vector<uint8_t>& types) {
    nse::PackedMatrix pm;
    pm.logical_bytes = plain.size();
    pm.models = models;
    pm.types = types;
    std::array<uint8_t, nse::kPageSize> best{}, cand{};
    bool used_any = false;
    for (uint64_t addr = 0; addr < plain.size(); addr += nse::kPageSize) {
        const uint32_t len = uint32_t(std::min<uint64_t>(nse::kPageSize, plain.size() - addr));
        const uint8_t* src = plain.data() + addr;
        nse::PageMeta best_meta{len, nse::kRaw, nse::crc32(src, len)};
        uint32_t best_sel = 0;
        for (size_t m = 0; m < models.size(); ++m) {
            nse::PageMeta cm = (types[m] == nse::kCoordinateModel)
                                   ? nse::encode_coordinate(models[m], addr, src, len, cand.data())
                                   : nse::encode_page(models[m], src, len, cand.data());
            if (cm.mode == nse::kNeural && cm.size < best_meta.size) {
                best_meta = cm;
                best_sel = uint32_t(m + 1u);
                std::copy_n(cand.data(), cm.size, best.data());
            }
        }
        used_any = used_any || (best_sel != 0);
        pm.pages.push_back({pm.payload.size(), best_meta.size, best_sel, best_meta.crc, 0});
        const uint8_t* out = best_sel ? best.data() : src;
        pm.payload.insert(pm.payload.end(), out, out + best_meta.size);
    }
    if (!used_any) {
        pm.models.clear();
        pm.types.clear();
    }
    return pm;
}

std::vector<int64_t> dense_gemm_ref(const std::vector<uint8_t>& plain, uint32_t rows, uint32_t cols,
                                    const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* row = plain.data() + size_t(r) * cols;
        int64_t* yrow = Y.data() + size_t(r) * K;
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(row[c]));
            const uint8_t* xrow = X.data() + size_t(c) * K;
            for (uint32_t k = 0; k < K; ++k) {
                yrow[k] += a * int64_t(nse::signed_byte(xrow[k]));
            }
        }
    }
    return Y;
}

struct WorkloadCase {
    std::string name;
    uint32_t rows = 0, cols = 0;
    uint32_t cow_updates = 0;
    uint32_t repeat_queries = 5;
    std::vector<uint8_t> plain;
    std::vector<nse::Model> models;
    std::vector<uint8_t> types;
};

WorkloadCase make_real_file_case(const std::string& name, const std::string& path, uint32_t cols) {
    auto bytes = read_file_bytes(path, 131072);
    const uint32_t rows = uint32_t(bytes.size() / cols);
    bytes.resize(size_t(rows) * cols);
    nse::CoordinateTrainer ct;
    const size_t tb = std::min<size_t>(bytes.size(), 4 * nse::kPageSize);
    for (size_t off = 0; off < tb; off += nse::kPageSize) {
        ct.add(off, bytes.data() + off, uint32_t(std::min<size_t>(nse::kPageSize, tb - off)));
    }
    nse::Model cm = ct.fit();
    nse::Model em{};
    nse::train_page(em, bytes.data(), uint32_t(std::min<size_t>(nse::kPageSize, bytes.size())));
    return {name, rows, cols, 4, 5, bytes, {cm, em}, {nse::kCoordinateModel, nse::kEntropyModel}};
}

WorkloadCase make_os_meta_case() {
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    m.w[1][7] = 1;
    m.w[3][0] = 1;
    m.w[5][4] = 1;
    std::vector<uint8_t> plain(rows * cols);
    std::mt19937 rng(1101);
    for (size_t i = 0; i < plain.size(); ++i) {
        plain[i] = nse::coordinate_predict(m, i);
        if ((rng() % 100) == 0) plain[i] ^= uint8_t(1u + (rng() % 7u));
    }
    return {"os_page_meta_cow", rows, cols, 16, 8, plain, {m}, {nse::kCoordinateModel}};
}

WorkloadCase make_pruned_int8_case() {
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(rows * cols, 0);
    std::mt19937 rng(2202);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 20) == 0) plain[i] = uint8_t(1u + (rng() % 255u));
    }
    nse::Model zm{};
    return {"nn_weights_int8_pruned", rows, cols, 4, 8, plain, {zm}, {nse::kCoordinateModel}};
}

WorkloadCase make_bf16_case() {
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(rows * cols, 0);
    std::mt19937 rng(3303);
    for (size_t i = 0; i < plain.size(); i += 2) {
        plain[i] = uint8_t((i >> 4) & 0x0Fu);
        plain[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    return {"nn_tensor_bf16_bytes", rows, cols, 4, 5, plain, {ct.fit()}, {nse::kCoordinateModel}};
}

WorkloadCase make_sparse_1pct_case() {
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(rows * cols, 0);
    std::mt19937 rng(4404);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 100) == 0) plain[i] = uint8_t(1u + (rng() % 127u));
    }
    nse::Model zm{};
    return {"sparse_1pct", rows, cols, 4, 8, plain, {zm}, {nse::kCoordinateModel}};
}

WorkloadCase make_lowrank_case() {
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const int u1 = int(r / 32) - 4, u2 = int(r % 4) - 2;
        for (uint32_t c = 0; c < cols; ++c) {
            const int v1 = int(c / 64) - 4, v2 = int(c % 8) - 4;
            int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    return {"lowrank_rank2_int8", rows, cols, 4, 5, plain, {ct.fit()}, {nse::kCoordinateModel}};
}

WorkloadCase make_structured_affine_case() {
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    m.w[0][8] = 1;
    m.w[1][7] = -1;
    m.w[2][6] = 1;
    m.w[4][0] = 1;
    std::vector<uint8_t> plain(rows * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"structured_coord_affine", rows, cols, 0, 8, plain, {m}, {nse::kCoordinateModel}};
}

WorkloadCase make_random_case() {
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(rows * cols);
    for (size_t i = 0; i < plain.size(); ++i) {
        uint64_t z = uint64_t(i) + UINT64_C(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        plain[i] = uint8_t((z ^ (z >> 31)) >> 56);
    }
    return {"random_incompressible", rows, cols, 4, 5, plain, {}, {}};
}

WorkloadCase make_frequent_update_case() {
    const uint32_t rows = 128, cols = 512;
    nse::Model m{};
    m.w[2][5] = 1;
    m.w[6][0] = 1;
    std::vector<uint8_t> plain(rows * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"frequent_update_trace", rows, cols, 32, 5, plain, {m}, {nse::kCoordinateModel}};
}

WorkloadCase make_fp32_stride4_case() {
    const uint32_t rows = 256, cols = 512; // 131,072 B = 32,768 FP32 elements
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    std::mt19937 rng(5505);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        // Little-endian IEEE-754 FP32 tensor (TF32/quantized-style mantissa + clustered exponent/sign)
        plain[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u; // low mantissa (sparse)
        plain[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);                        // mid mantissa (periodic)
        plain[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));                     // high mantissa + exp LSB (periodic)
        plain[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;                        // sign + exponent (modal)
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    return {"nn_tensor_fp32_bytes", rows, cols, 4, 5, plain, {ct.fit()}, {nse::kCoordinateModel}};
}

WorkloadCase make_os_int32_pt_case() {
    const uint32_t rows = 256, cols = 512; // 131,072 B = 32,768 32-bit OS PTEs
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    std::mt19937 rng(6606);
    for (size_t i = 0; i < plain.size(); i += 4) {
        const uint32_t pte_idx = uint32_t(i >> 2);
        // Little-endian 32-bit OS page-table / metadata entries
        plain[i + 0] = uint8_t((pte_idx & 0x3Fu) << 2);                            // low PFN / offset (periodic 64)
        plain[i + 1] = uint8_t(((pte_idx >> 6) & 0x03u) * 0x11u);                  // mid PFN region (RLE/periodic)
        plain[i + 2] = ((rng() % 24) == 0) ? 0x03u : 0x01u;                        // ASID / CoW shared flags (sparse)
        plain[i + 3] = ((rng() % 32) == 0) ? 0x83u : 0x80u;                        // Present + RO/RW protection (sparse)
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    return {"os_int32_page_table", rows, cols, 16, 5, plain, {ct.fit()}, {nse::kCoordinateModel}};
}

std::string dominant_codec(const nse::GnoCvasAdapter::CodecSummary& cs) {
    struct Entry { const char* name; uint32_t cnt; };
    const Entry arr[] = {
        {"Neural", cs.neural_pages},
        {"LowRank", cs.lowrank_pages},
        {"Sparse", cs.sparse_pages},
        {"BytePlaneDir4", cs.byte_plane_direct4_pages},
        {"BytePlaneDir", cs.byte_plane_direct_pages},
        {"BytePlaneLz", cs.byte_plane_lz_pages},
        {"BlockLz", cs.block_lz_pages},
        {"Raw", cs.raw_pages}
    };
    const Entry* best = &arr[0];
    for (const auto& e : arr) {
        if (e.cnt > best->cnt) best = &e;
    }
    return best->name;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string repo_root = argc > 1 ? argv[1] : ".";
        const std::string dump_dir = argc > 2 ? argv[2] : "";

        std::vector<WorkloadCase> cases;
        cases.push_back(make_real_file_case("real_src_storage", repo_root + "/src/storage.cpp", 256));
        cases.push_back(make_real_file_case("real_doc_contract", repo_root + "/docs/gpu-native-os-contract.md", 256));
        cases.push_back(make_os_meta_case());
        cases.push_back(make_pruned_int8_case());
        cases.push_back(make_bf16_case());
        cases.push_back(make_sparse_1pct_case());
        cases.push_back(make_lowrank_case());
        cases.push_back(make_structured_affine_case());
        cases.push_back(make_random_case());
        cases.push_back(make_frequent_update_case());
        cases.push_back(make_fp32_stride4_case());
        cases.push_back(make_os_int32_pt_case());

        for (const auto& cs : cases) {
            if (!dump_dir.empty()) {
                std::ofstream out(dump_dir + "/" + cs.name + ".bin", std::ios::binary);
                out.write(reinterpret_cast<const char*>(cs.plain.data()), std::streamsize(cs.plain.size()));
            }

            // 1. PR #9 Baseline CVAS (admit_object)
            nse::GnoCvasAdapter base_adapter(1 << 20);
            const auto pm = pack_baseline(cs.plain, cs.models, cs.types);
            (void)base_adapter.admit_object(0, pm, cs.rows, cs.cols, nse::kGnoRightsAll);
            const uint64_t base_arena_bytes = base_adapter.arena_stats().used_bytes;

            // 2. Hybrid CVAS (admit_hybrid_object)
            nse::GnoCvasAdapter hyb_adapter(1 << 20);
            const auto h = hyb_adapter.admit_hybrid_object(0, cs.plain, cs.rows, cs.cols,
                                                           nse::kGnoRightsAll, cs.models, cs.types);
            const auto csum = hyb_adapter.object_codec_summary(h, 0);
            const uint64_t hyb_total_bytes = csum.total_compressed_bytes();
            const uint32_t num_pages = uint32_t((cs.plain.size() + nse::kPageSize - 1u) / nse::kPageSize);

            // Measure Batched GEMM K=1 and K=8 (exact oracle checked)
            std::mt19937 rng(7777);
            auto measure_gemm = [&](uint32_t K, double& out_dense_ms, double& out_hyb_ms) {
                std::vector<uint8_t> X(size_t(cs.cols) * K);
                for (auto& v : X) v = uint8_t(rng());
                const auto y_ref = dense_gemm_ref(cs.plain, cs.rows, cs.cols, X, K);
                std::vector<double> h_ms, d_ms;
                for (uint32_t q = 0; q < cs.repeat_queries; ++q) {
                    auto t0 = Clock::now();
                    const uint64_t jid = hyb_adapter.submit_gemm_job(h, 0, 0, X, K);
                    hyb_adapter.drain_scheduler();
                    auto t1 = Clock::now();
                    const auto* rec = hyb_adapter.find_completed_job(jid);
                    if (!rec || !rec->published || rec->output != y_ref)
                        throw std::runtime_error("Hybrid GEMM oracle mismatch on " + cs.name);
                    h_ms.push_back(ms_since(t0, t1));

                    t0 = Clock::now();
                    volatile int64_t sink = dense_gemm_ref(cs.plain, cs.rows, cs.cols, X, K)[0];
                    t1 = Clock::now();
                    (void)sink;
                    d_ms.push_back(ms_since(t0, t1));
                }
                out_dense_ms = median_of(d_ms);
                out_hyb_ms = median_of(h_ms);
            };

            double dense_k1_ms = 0, hyb_k1_ms = 0;
            double dense_k8_ms = 0, hyb_k8_ms = 0;
            measure_gemm(1u, dense_k1_ms, hyb_k1_ms);
            const auto tel_k1 = hyb_adapter.telemetry();
            measure_gemm(8u, dense_k8_ms, hyb_k8_ms);

            const uint64_t tlb_total = tel_k1.tlb_hits + tel_k1.tlb_misses;
            const double tlb_hit_rate = tlb_total ? double(tel_k1.tlb_hits) / double(tlb_total) : 0.0;
            const uint32_t direct_tiles_per_q = uint32_t(tel_k1.direct_tiles_executed / cs.repeat_queries);

            // CoW updates + persistent delta journal + sliding compaction
            nse::gno_journal::GnoDeltaJournal journal;
            const size_t journal_ckpt_bytes = journal.append_checkpoint(hyb_adapter, h, 0, 1u);
            size_t journal_delta_bytes = 0;
            std::vector<uint8_t> cur_plain = cs.plain;
            for (uint32_t u = 0; u < cs.cow_updates; ++u) {
                const uint32_t pidx = (u * 3u) % num_pages;
                const uint32_t plen = uint32_t(std::min<size_t>(
                    nse::kPageSize, cur_plain.size() - size_t(pidx) * nse::kPageSize));
                std::vector<uint8_t> mod(cur_plain.begin() + size_t(pidx) * nse::kPageSize,
                                         cur_plain.begin() + size_t(pidx) * nse::kPageSize + plen);
                mod[u % plen] ^= 0x15u;
                (void)hyb_adapter.update_page_cow(h, 0, pidx, mod);
                journal_delta_bytes += journal.append_cow_delta(hyb_adapter, h, 0, 1u, pidx);
                std::copy(mod.begin(), mod.end(), cur_plain.begin() + size_t(pidx) * nse::kPageSize);
            }
            const size_t journal_compacted_bytes = journal.compact();
            (void)hyb_adapter.compact_arena();
            const double frag_after = hyb_adapter.arena_stats().external_fragmentation_ratio();

            // Verify post-CoW & post-compaction exactness
            std::vector<uint8_t> x_chk(cs.cols, 3u);
            const uint64_t jchk = hyb_adapter.submit_matvec_job(h, 0, 0, x_chk);
            hyb_adapter.drain_scheduler();
            const auto* rchk = hyb_adapter.find_completed_job(jchk);
            if (!rchk || !rchk->published || rchk->output != dense_gemm_ref(cur_plain, cs.rows, cs.cols, x_chk, 1u))
                throw std::runtime_error("Post-CoW hybrid oracle mismatch on " + cs.name);

            const auto tel = hyb_adapter.telemetry();
            const double cow_wa = tel.cow_logical_bytes_if_full_rewrite
                                      ? double(tel.cow_compressed_bytes_written) /
                                            double(tel.cow_logical_bytes_if_full_rewrite)
                                      : 0.0;

            // Hypothetical 16 MiB GPU Async I/O-Compute Overlap Simulation
            const uint64_t dense_ops = uint64_t(cs.rows) * uint64_t(cs.cols);
            const uint64_t est_direct_ops =
                (direct_tiles_per_q == num_pages)
                    ? (csum.lowrank_pages ? (uint64_t(cs.cols) * 2u + uint64_t(cs.rows) * 2u)
                                          : (uint64_t(cs.rows) * 16u + hyb_total_bytes / 3u))
                    : dense_ops;
            nse::GnoAsyncPipelineConfig cfg{};
            cfg.tlb_hit_rate = tlb_hit_rate;
            const double scale_16m = double(16ULL << 20) / double(cs.plain.size());
            const auto sim_16m = nse::simulate_gno_async_pipeline(
                16ULL << 20, uint64_t(std::max<double>(64.0, double(hyb_total_bytes) * scale_16m)),
                uint32_t(num_pages * scale_16m), uint32_t(direct_tiles_per_q * scale_16m),
                uint64_t(est_direct_ops * scale_16m), uint64_t(dense_ops * scale_16m), 1.0, cfg);

            std::cout << std::fixed << std::setprecision(4)
                      << "{\"name\":\"" << cs.name << "\""
                      << ",\"raw_bytes\":" << cs.plain.size()
                      << ",\"pr9_arena_bytes\":" << base_arena_bytes
                      << ",\"hybrid_arena_bytes\":" << csum.arena_payload_bytes
                      << ",\"shared_basis_bytes\":" << csum.shared_basis_bytes
                      << ",\"hybrid_total_bytes\":" << hyb_total_bytes
                      << ",\"dominant_codec\":\"" << dominant_codec(csum) << "\""
                      << ",\"direct_tiles_per_q\":" << direct_tiles_per_q
                      << ",\"num_pages\":" << num_pages
                      << ",\"cow_write_amp\":" << cow_wa
                      << ",\"frag_after_compact\":" << frag_after
                      << ",\"cpu_dense_k1_ms\":" << dense_k1_ms
                      << ",\"cpu_hyb_k1_ms\":" << hyb_k1_ms
                      << ",\"cpu_k1_speedup\":" << (dense_k1_ms / std::max(1e-6, hyb_k1_ms))
                      << ",\"cpu_dense_k8_ms\":" << dense_k8_ms
                      << ",\"cpu_hyb_k8_ms\":" << hyb_k8_ms
                      << ",\"cpu_k8_speedup\":" << (dense_k8_ms / std::max(1e-6, hyb_k8_ms))
                      << ",\"gpu_sim_16m_spd\":" << sim_16m.speedup_cvas_async_vs_raw_sync
                      << ",\"journal_ckpt_bytes\":" << journal_ckpt_bytes
                      << ",\"journal_delta_bytes\":" << journal_delta_bytes
                      << ",\"journal_compacted_bytes\":" << journal_compacted_bytes
                      << "}\n";

            hyb_adapter.retire_object(h, 0);
        }

        // ====================================================================
        // Multi-ASID Multi-Tenant Dedup + PreparedGemmInput Reuse Benchmarks
        // ====================================================================
        const std::vector<std::string> dedup_targets = {
            "nn_tensor_bf16_bytes",
            "nn_tensor_fp32_bytes",
            "os_int32_page_table",
        };
        for (const auto& cs : cases) {
            if (std::find(dedup_targets.begin(), dedup_targets.end(), cs.name) == dedup_targets.end()) {
                continue;
            }
            const uint32_t num_tenants = 4u;
            const uint32_t cow_pages_per_tenant = 2u;
            const uint32_t num_pages =
                uint32_t((cs.plain.size() + nse::kPageSize - 1u) / nse::kPageSize);

            nse::GnoCvasAdapter ad_no(4 << 20);
            ad_no.set_enable_page_dedup(false);
            nse::GnoCvasAdapter ad_yes(4 << 20);
            ad_yes.set_enable_page_dedup(true);

            std::vector<nse::GnoHandle> h_no(num_tenants), h_yes(num_tenants);
            for (uint32_t a = 0; a < num_tenants; ++a) {
                h_no[a] = ad_no.admit_hybrid_object(a, cs.plain, cs.rows, cs.cols,
                                                    nse::kGnoRightsAll, cs.models, cs.types);
                h_yes[a] = ad_yes.admit_hybrid_object(a, cs.plain, cs.rows, cs.cols,
                                                      nse::kGnoRightsAll, cs.models, cs.types);
            }
            const uint64_t base_no = ad_no.arena_stats().used_bytes;
            const uint64_t base_yes = ad_yes.arena_stats().used_bytes;

            // Apply 2 distinct CoW delta pages per tenant
            for (uint32_t a = 0; a < num_tenants; ++a) {
                for (uint32_t d = 0; d < cow_pages_per_tenant; ++d) {
                    const uint32_t pidx = (a * 5u + d * 7u) % num_pages;
                    const uint32_t plen = uint32_t(std::min<size_t>(
                        nse::kPageSize, cs.plain.size() - size_t(pidx) * nse::kPageSize));
                    std::vector<uint8_t> mod(
                        cs.plain.begin() + size_t(pidx) * nse::kPageSize,
                        cs.plain.begin() + size_t(pidx) * nse::kPageSize + plen);
                    mod[(a * 13u + d * 29u) % plen] ^= uint8_t(0x11u + a * 3u + d);
                    (void)ad_no.update_page_cow(h_no[a], a, pidx, mod);
                    (void)ad_yes.update_page_cow(h_yes[a], a, pidx, mod);
                    if (ad_yes.read_range(h_yes[a], a, uint64_t(pidx) * nse::kPageSize, plen) != mod) {
                        throw std::runtime_error("Multi-ASID dedup CoW verify failed on " + cs.name);
                    }
                }
            }
            const uint64_t cow_no = ad_no.arena_stats().used_bytes;
            const uint64_t cow_yes = ad_yes.arena_stats().used_bytes;
            const auto st = ad_yes.stats();

            std::cout << std::fixed << std::setprecision(4)
                      << "{\"kind\":\"multi_asid_dedup\""
                      << ",\"name\":\"" << cs.name << "\""
                      << ",\"tenants\":" << num_tenants
                      << ",\"cow_pages_per_tenant\":" << cow_pages_per_tenant
                      << ",\"total_raw_bytes\":" << (uint64_t(num_tenants) * cs.plain.size())
                      << ",\"arena_no_dedup_base_bytes\":" << base_no
                      << ",\"arena_dedup_base_bytes\":" << base_yes
                      << ",\"dedup_ratio_base\":" << (double(base_no) / std::max<double>(1.0, double(base_yes)))
                      << ",\"arena_no_dedup_cow_bytes\":" << cow_no
                      << ",\"arena_dedup_cow_bytes\":" << cow_yes
                      << ",\"dedup_ratio_after_cow\":" << (double(cow_no) / std::max<double>(1.0, double(cow_yes)))
                      << ",\"effective_vs_raw_ratio\":" << (double(uint64_t(num_tenants) * cs.plain.size()) / std::max<double>(1.0, double(cow_yes)))
                      << ",\"dedup_hits\":" << st.dedup_hits
                      << ",\"dedup_saved_bytes\":" << st.dedup_saved_bytes
                      << ",\"shared_extents\":" << st.shared_extents
                      << "}\n";

            for (uint32_t a = 0; a < num_tenants; ++a) {
                ad_no.retire_object(h_no[a], a);
                ad_yes.retire_object(h_yes[a], a);
            }
        }

        // Multi-head / multi-tenant batched GEMM: 8 projections sharing X
        const std::vector<std::string> prep_targets = {
            "nn_tensor_bf16_bytes",
            "nn_tensor_fp32_bytes",
            "os_int32_page_table",
            "os_page_meta_cow",
            "lowrank_rank2_int8",
        };
        std::vector<WorkloadCase> prep_cases;
        for (const auto& cs : cases) {
            if (std::find(prep_targets.begin(), prep_targets.end(), cs.name) != prep_targets.end()) {
                prep_cases.push_back(cs);
            }
        }
        // Wide multi-head FP32-like projection (64 x 2048 = 131,072 B) to measure high-cols amortization
        {
            const uint32_t wrows = 64, wcols = 2048;
            std::vector<uint8_t> wplain(size_t(wrows) * wcols, 0);
            std::mt19937 wrng(7707);
            for (size_t i = 0; i < wplain.size(); i += 4) {
                const uint32_t elem = uint32_t(i >> 2);
                wplain[i + 0] = ((wrng() % 32) == 0) ? uint8_t(1u + (wrng() % 15u)) : 0x00u;
                wplain[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
                wplain[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
                wplain[i + 3] = ((wrng() % 16) == 0) ? 0xBFu : 0x3Fu;
            }
            prep_cases.push_back({"wide_fp32_64x2048", wrows, wcols, 0, 5, std::move(wplain), {}, {}});
        }
        for (const auto& cs : prep_cases) {
            const uint32_t num_proj = 8u;
            const uint32_t num_pages =
                uint32_t((cs.plain.size() + nse::kPageSize - 1u) / nse::kPageSize);
            nse::GnoCvasAdapter ad(4 << 20);
            ad.set_enable_page_dedup(true);
            std::vector<nse::GnoHandle> handles(num_proj);
            for (uint32_t p = 0; p < num_proj; ++p) {
                handles[p] = ad.admit_hybrid_object(p, cs.plain, cs.rows, cs.cols,
                                                    nse::kGnoRightsAll, cs.models, cs.types);
                const uint32_t pidx = p % num_pages;
                const uint32_t plen = uint32_t(std::min<size_t>(
                    nse::kPageSize, cs.plain.size() - size_t(pidx) * nse::kPageSize));
                std::vector<uint8_t> mod(
                    cs.plain.begin() + size_t(pidx) * nse::kPageSize,
                    cs.plain.begin() + size_t(pidx) * nse::kPageSize + plen);
                mod[(p * 17u) % plen] ^= uint8_t(0x21u + p);
                (void)ad.update_page_cow(handles[p], p, pidx, mod);
            }

            std::mt19937 rng(9191);
            for (uint32_t K : {1u, 8u}) {
                std::vector<uint8_t> X(size_t(cs.cols) * K);
                for (auto& v : X) v = uint8_t(rng());

                // Warmup + parity check
                std::vector<std::vector<int64_t>> ref_outs(num_proj);
                for (uint32_t p = 0; p < num_proj; ++p) {
                    const uint64_t jid = ad.submit_gemm_job(handles[p], p, 0u, X, K);
                    ad.drain_scheduler();
                    const auto* rec = ad.find_completed_job(jid);
                    if (!rec || !rec->published) {
                        throw std::runtime_error("Unprepared GEMM failed on " + cs.name);
                    }
                    ref_outs[p] = rec->output;
                }
                uint32_t mat_planes = 0u;
                uint64_t lr_vx_hits = 0u;
                {
                    const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cs.cols, K);
                    std::vector<int64_t> y_out;
                    for (uint32_t p = 0; p < num_proj; ++p) {
                        ad.submit_gemm_job_prepared(p, handles[p], prep, y_out);
                        if (y_out != ref_outs[p]) {
                            throw std::runtime_error("PreparedGemmInput parity mismatch on " + cs.name);
                        }
                    }
                    mat_planes = prep.materialized_plane_count();
                    lr_vx_hits = prep.lowrank_vx_hits;
                }

                const uint32_t reps = 7u;
                std::vector<double> unprep_ms, prep_ms;
                std::vector<int64_t> y_out;
                for (uint32_t rep = 0; rep < reps; ++rep) {
                    auto t0 = Clock::now();
                    for (uint32_t p = 0; p < num_proj; ++p) {
                        (void)ad.submit_gemm_job(handles[p], p, 0u, X, K);
                        ad.drain_scheduler();
                    }
                    auto t1 = Clock::now();
                    unprep_ms.push_back(ms_since(t0, t1));

                    t0 = Clock::now();
                    const auto prep = nse::GnoCvasAdapter::prepare_gemm_input(X, cs.cols, K);
                    for (uint32_t p = 0; p < num_proj; ++p) {
                        ad.submit_gemm_job_prepared(p, handles[p], prep, y_out);
                    }
                    t1 = Clock::now();
                    prep_ms.push_back(ms_since(t0, t1));
                }

                const double u_med = median_of(unprep_ms);
                const double p_med = median_of(prep_ms);
                std::cout << std::fixed << std::setprecision(4)
                          << "{\"kind\":\"prepared_input_reuse\""
                          << ",\"name\":\"" << cs.name << "\""
                          << ",\"projections\":" << num_proj
                          << ",\"K\":" << K
                          << ",\"unprepared_8proj_ms\":" << u_med
                          << ",\"prepared_8proj_ms\":" << p_med
                          << ",\"reuse_speedup\":" << (u_med / std::max(1e-6, p_med))
                          << ",\"materialized_planes\":" << mat_planes
                          << ",\"lowrank_vx_hits\":" << lr_vx_hits
                          << "}\n";
            }

            for (uint32_t p = 0; p < num_proj; ++p) {
                ad.retire_object(handles[p], p);
            }
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gno_hybrid_bench FAIL: " << e.what() << '\n';
        return 1;
    }
}
