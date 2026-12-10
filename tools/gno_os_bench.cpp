#include "nse/gno_cvas.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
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

nse::PackedMatrix pack_with_models(const std::vector<uint8_t>& plain,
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

std::vector<int64_t> dense_ref(const std::vector<uint8_t>& plain, uint32_t rows, uint32_t cols,
                               const std::vector<uint8_t>& x) {
    std::vector<int64_t> y(rows, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t* row = plain.data() + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += int64_t(nse::signed_byte(row[c])) * int64_t(nse::signed_byte(x[c]));
        }
        y[r] = acc;
    }
    return y;
}

struct WorkloadCase {
    std::string name;
    uint32_t rows = 0, cols = 0;
    uint32_t cow_updates = 0;
    uint32_t repeat_queries = 5;
    std::vector<uint8_t> plain;
    nse::PackedMatrix packed;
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
    return {name, rows, cols, 4, 5, bytes,
            pack_with_models(bytes, {cm, em}, {nse::kCoordinateModel, nse::kEntropyModel})};
}

WorkloadCase make_os_meta_case() {
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    m.w[1][7] = 1; // page-band flag
    m.w[3][0] = 1; // permission bit
    m.w[5][4] = 1; // alignment stride bit
    std::vector<uint8_t> plain(rows * cols);
    std::mt19937 rng(1101);
    for (size_t i = 0; i < plain.size(); ++i) {
        plain[i] = nse::coordinate_predict(m, i);
        if ((rng() % 100) == 0) plain[i] ^= uint8_t(1u + (rng() % 7u));
    }
    return {"os_page_meta_cow", rows, cols, 16, 8, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

WorkloadCase make_pruned_int8_case() {
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(rows * cols, 0);
    std::mt19937 rng(2202);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 20) == 0) plain[i] = uint8_t(1u + (rng() % 255u));
    }
    nse::Model zm{};
    return {"nn_weights_int8_pruned", rows, cols, 4, 8, plain,
            pack_with_models(plain, {zm}, {nse::kCoordinateModel})};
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
    return {"nn_tensor_bf16_bytes", rows, cols, 4, 5, plain,
            pack_with_models(plain, {ct.fit()}, {nse::kCoordinateModel})};
}

WorkloadCase make_sparse_1pct_case() {
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(rows * cols, 0);
    std::mt19937 rng(4404);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 100) == 0) plain[i] = uint8_t(1u + (rng() % 127u));
    }
    nse::Model zm{};
    return {"sparse_1pct", rows, cols, 4, 8, plain,
            pack_with_models(plain, {zm}, {nse::kCoordinateModel})};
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
    return {"lowrank_rank2_int8", rows, cols, 4, 5, plain,
            pack_with_models(plain, {ct.fit()}, {nse::kCoordinateModel})};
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
    return {"structured_coord_affine", rows, cols, 0, 8, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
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
    return {"random_incompressible", rows, cols, 4, 5, plain, pack_with_models(plain, {}, {})};
}

WorkloadCase make_frequent_update_case() {
    const uint32_t rows = 128, cols = 512; // 64 KiB = 16 pages
    nse::Model m{};
    m.w[2][5] = 1;
    m.w[6][0] = 1;
    std::vector<uint8_t> plain(rows * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"frequent_update_trace", rows, cols, 32, 5, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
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

        for (const auto& cs : cases) {
            if (!dump_dir.empty()) {
                std::ofstream out(dump_dir + "/" + cs.name + ".bin", std::ios::binary);
                out.write(reinterpret_cast<const char*>(cs.plain.data()),
                          std::streamsize(cs.plain.size()));
            }

            // CSR & Row-Dictionary baselines
            uint64_t nnz = 0;
            for (uint8_t v : cs.plain) nnz += (v != 0);
            const uint64_t csr_bytes = nnz * 5 + uint64_t(cs.rows + 1) * 4;
            std::map<std::vector<uint8_t>, uint32_t> dict;
            std::vector<uint8_t> row_buf(cs.cols);
            for (uint32_t r = 0; r < cs.rows; ++r) {
                std::copy_n(cs.plain.data() + size_t(r) * cs.cols, cs.cols, row_buf.begin());
                dict.emplace(row_buf, uint32_t(dict.size()));
            }
            const uint64_t unique_rows = dict.size();

            // Admit into GNO CVAS Adapter
            nse::GnoCvasAdapter adapter(1 << 20);
            const auto h = adapter.admit_object(0, cs.packed, cs.rows, cs.cols, nse::kGnoRightsAll);
            const uint64_t arena_used = adapter.arena_stats().used_bytes;

            // Measure repeated scheduled matvec queries (TLB hit rate + exact oracle check)
            std::vector<uint8_t> x(cs.cols);
            std::mt19937 rng(7777);
            for (auto& v : x) v = uint8_t(rng());
            const auto y_ref = dense_ref(cs.plain, cs.rows, cs.cols, x);

            std::vector<double> gno_ms, dense_ms;
            for (uint32_t q = 0; q < cs.repeat_queries; ++q) {
                auto t0 = Clock::now();
                const uint64_t jid = adapter.submit_matvec_job(h, 0, 0, x);
                adapter.drain_scheduler();
                auto t1 = Clock::now();
                const auto* rec = adapter.find_completed_job(jid);
                if (!rec || !rec->published || rec->output != y_ref)
                    throw std::runtime_error("GNO matvec oracle mismatch on " + cs.name);
                gno_ms.push_back(ms_since(t0, t1));

                t0 = Clock::now();
                volatile int64_t sink = dense_ref(cs.plain, cs.rows, cs.cols, x)[0];
                t1 = Clock::now();
                (void)sink;
                dense_ms.push_back(ms_since(t0, t1));
            }

            const auto tel_after_compute = adapter.telemetry();
            const uint64_t tlb_total = tel_after_compute.tlb_hits + tel_after_compute.tlb_misses;
            const double tlb_hit_rate = tlb_total ? double(tel_after_compute.tlb_hits) / double(tlb_total) : 0.0;

            // Perform page-granular CoW updates (simulating hot OS/tensor mutations)
            const uint32_t num_pages = uint32_t((cs.plain.size() + nse::kPageSize - 1u) / nse::kPageSize);
            std::vector<uint8_t> cur_plain = cs.plain;
            for (uint32_t u = 0; u < cs.cow_updates; ++u) {
                const uint32_t pidx = (u * 3u) % num_pages;
                const uint32_t plen = uint32_t(std::min<size_t>(
                    nse::kPageSize, cur_plain.size() - size_t(pidx) * nse::kPageSize));
                std::vector<uint8_t> mod(cur_plain.begin() + size_t(pidx) * nse::kPageSize,
                                         cur_plain.begin() + size_t(pidx) * nse::kPageSize + plen);
                mod[u % plen] ^= 0x15u; // localized update
                (void)adapter.update_page_cow(h, 0, pidx, mod);
                std::copy(mod.begin(), mod.end(), cur_plain.begin() + size_t(pidx) * nse::kPageSize);
            }
            const auto frag_before = adapter.arena_stats().external_fragmentation_ratio();
            (void)adapter.compact_arena();
            const auto frag_after = adapter.arena_stats().external_fragmentation_ratio();

            // Verify post-CoW & post-compaction exactness
            const uint64_t jid_post = adapter.submit_matvec_job(h, 0, 0, x);
            adapter.drain_scheduler();
            const auto* rec_post = adapter.find_completed_job(jid_post);
            if (!rec_post || !rec_post->published ||
                rec_post->output != dense_ref(cur_plain, cs.rows, cs.cols, x)) {
                throw std::runtime_error("post-CoW/compaction oracle mismatch on " + cs.name);
            }

            const auto tel = adapter.telemetry();
            const double cow_write_amp = tel.cow_logical_bytes_if_full_rewrite
                                             ? double(tel.cow_compressed_bytes_written) /
                                                   double(tel.cow_logical_bytes_if_full_rewrite)
                                             : 0.0;

            // Hypothetical GPU Async I/O-Compute Overlap Simulation (native + 16 MiB scaled + sensitivity)
            const uint32_t direct_tiles_per_q = uint32_t(tel_after_compute.direct_tiles_executed / cs.repeat_queries);
            const uint64_t dense_ops = uint64_t(cs.rows) * uint64_t(cs.cols);
            const uint64_t est_direct_ops =
                (direct_tiles_per_q == num_pages)
                    ? (uint64_t(cs.rows) * 16u + arena_used / 3u)
                    : dense_ops;

            nse::GnoAsyncPipelineConfig base_cfg{};
            base_cfg.tlb_hit_rate = tlb_hit_rate;
            const auto sim_native = nse::simulate_gno_async_pipeline(
                cs.plain.size(), std::max<uint64_t>(64, arena_used), num_pages, direct_tiles_per_q,
                est_direct_ops, dense_ops, 1.0, base_cfg);

            // Scale to 16 MiB (128x of 128 KiB) to evaluate GPU beyond launch-latency floor
            const double scale_16m = double(16ULL << 20) / double(cs.plain.size());
            const auto sim_16m = nse::simulate_gno_async_pipeline(
                16ULL << 20, uint64_t(std::max<double>(64.0, double(arena_used) * scale_16m)),
                uint32_t(num_pages * scale_16m), uint32_t(direct_tiles_per_q * scale_16m),
                uint64_t(est_direct_ops * scale_16m), uint64_t(dense_ops * scale_16m), 1.0, base_cfg);

            nse::GnoAsyncPipelineConfig half_nvme = base_cfg;
            half_nvme.nvme_bw_B_ns *= 0.5;
            const auto sim_16m_half_nvme = nse::simulate_gno_async_pipeline(
                16ULL << 20, uint64_t(std::max<double>(64.0, double(arena_used) * scale_16m)),
                uint32_t(num_pages * scale_16m), uint32_t(direct_tiles_per_q * scale_16m),
                uint64_t(est_direct_ops * scale_16m), uint64_t(dense_ops * scale_16m), 1.0, half_nvme);

            nse::GnoAsyncPipelineConfig low_tlb = base_cfg;
            low_tlb.tlb_hit_rate = 0.50;
            const auto sim_16m_low_tlb = nse::simulate_gno_async_pipeline(
                16ULL << 20, uint64_t(std::max<double>(64.0, double(arena_used) * scale_16m)),
                uint32_t(num_pages * scale_16m), uint32_t(direct_tiles_per_q * scale_16m),
                uint64_t(est_direct_ops * scale_16m), uint64_t(dense_ops * scale_16m), 1.0, low_tlb);

            std::cout << std::fixed << std::setprecision(4)
                      << "{\"name\":\"" << cs.name << "\""
                      << ",\"rows\":" << cs.rows
                      << ",\"cols\":" << cs.cols
                      << ",\"raw_bytes\":" << cs.plain.size()
                      << ",\"arena_used_bytes\":" << arena_used
                      << ",\"csr_bytes\":" << csr_bytes
                      << ",\"unique_rows\":" << unique_rows
                      << ",\"num_pages\":" << num_pages
                      << ",\"direct_tiles_per_query\":" << direct_tiles_per_q
                      << ",\"tlb_hit_rate\":" << tlb_hit_rate
                      << ",\"cow_updates\":" << cs.cow_updates
                      << ",\"cow_compressed_bytes_written\":" << tel.cow_compressed_bytes_written
                      << ",\"cow_logical_if_full_rewrite\":" << tel.cow_logical_bytes_if_full_rewrite
                      << ",\"cow_write_amp\":" << cow_write_amp
                      << ",\"frag_before_compact\":" << frag_before
                      << ",\"frag_after_compact\":" << frag_after
                      << ",\"cpu_dense_ms\":" << median_of(dense_ms)
                      << ",\"cpu_gno_sched_ms\":" << median_of(gno_ms)
                      << ",\"gpu_sim_native_cvas_async_spd\":" << sim_native.speedup_cvas_async_vs_raw_sync
                      << ",\"gpu_sim_16m_cvas_async_spd\":" << sim_16m.speedup_cvas_async_vs_raw_sync
                      << ",\"gpu_sim_16m_async_overlap_gain\":" << sim_16m.speedup_async_vs_sync
                      << ",\"gpu_sim_16m_io_reduction\":" << sim_16m.io_reduction_ratio
                      << ",\"gpu_sim_16m_half_nvme_spd\":" << sim_16m_half_nvme.speedup_cvas_async_vs_raw_sync
                      << ",\"gpu_sim_16m_low_tlb_spd\":" << sim_16m_low_tlb.speedup_cvas_async_vs_raw_sync
                      << "}\n";

            adapter.retire_object(h, 0);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gno_os_bench FAIL: " << e.what() << '\n';
        return 1;
    }
}
