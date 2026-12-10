#include "nse/nonlinear_compute.h"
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
#include <sstream>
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
    nse::PackedMatrix packed;
    packed.logical_bytes = plain.size();
    packed.models = models;
    packed.types = types;
    std::array<uint8_t, nse::kPageSize> best_buf{}, cand_buf{};
    bool any_model = false;
    for (uint64_t addr = 0; addr < plain.size(); addr += nse::kPageSize) {
        const uint32_t len = uint32_t(std::min<uint64_t>(nse::kPageSize, plain.size() - addr));
        const uint8_t* src = plain.data() + addr;
        nse::PageMeta best_meta{len, nse::kRaw, nse::crc32(src, len)};
        uint32_t best_sel = 0;
        for (size_t m = 0; m < models.size(); ++m) {
            nse::PageMeta meta{};
            if (types[m] == nse::kCoordinateModel) {
                meta = nse::encode_coordinate(models[m], addr, src, len, cand_buf.data());
            } else {
                meta = nse::encode_page(models[m], src, len, cand_buf.data());
            }
            if (meta.mode == nse::kNeural && meta.size < best_meta.size) {
                best_meta = meta;
                best_sel = uint32_t(m + 1);
                std::copy_n(cand_buf.data(), meta.size, best_buf.data());
            }
        }
        any_model = any_model || (best_sel != 0);
        packed.pages.push_back({packed.payload.size(), best_meta.size, best_sel, best_meta.crc, 0});
        const uint8_t* out_ptr = best_sel ? best_buf.data() : src;
        packed.payload.insert(packed.payload.end(), out_ptr, out_ptr + best_meta.size);
    }
    if (!any_model) {
        packed.models.clear();
        packed.types.clear();
    }
    return packed;
}

struct CaseData {
    std::string name;
    uint32_t rows = 0, cols = 0;
    std::vector<uint8_t> plain;
    nse::PackedMatrix packed;
};

CaseData make_real_file_case(const std::string& name, const std::string& path, uint32_t cols) {
    auto bytes = read_file_bytes(path, 131072);
    const uint32_t rows = uint32_t(bytes.size() / cols);
    if (!rows) throw std::runtime_error("file too short for cols: " + path);
    bytes.resize(size_t(rows) * cols);

    // Train on leading 4 pages only (separate from remaining held-out pages).
    nse::CoordinateTrainer ct;
    const size_t train_bytes = std::min<size_t>(bytes.size(), 4 * nse::kPageSize);
    for (size_t off = 0; off < train_bytes; off += nse::kPageSize) {
        const uint32_t len = uint32_t(std::min<size_t>(nse::kPageSize, train_bytes - off));
        ct.add(off, bytes.data() + off, len);
    }
    nse::Model cm = ct.fit();
    nse::Model em{};
    nse::train_page(em, bytes.data(), uint32_t(std::min<size_t>(nse::kPageSize, bytes.size())));
    auto packed = pack_with_models(bytes, {cm, em}, {nse::kCoordinateModel, nse::kEntropyModel});
    return {name, rows, cols, std::move(bytes), std::move(packed)};
}

CaseData make_os_page_meta_case() {
    // 256 x 512 = 128 KiB simulated OS page-table/metadata descriptors:
    // structured 2D flags controlled by nonlinear 2-bit AND on upper bits + 1% dirty entries.
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    nse::Model m{};
    m.w[0][0] = -1;
    m.w[0][7] = 1;
    m.w[0][8] = 1; // sign bit: AND(bit 6, bit 7)
    m.w[2][9] = 1; // flag bit 5: bit 8
    m.w[5][0] = 1; // constant permission bit
    std::mt19937 rng(1001);
    for (size_t i = 0; i < plain.size(); ++i) {
        plain[i] = nse::coordinate_predict(m, i);
        if ((rng() % 100) == 0) plain[i] ^= uint8_t(1u + (rng() % 7));
    }
    return {"os_page_meta", rows, cols, plain, pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

CaseData make_nn_int8_pruned_case() {
    // 512 x 256 = 128 KiB pruned INT8 weights (95% zeros, 5% nonzero INT8 values).
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    std::mt19937 rng(2002);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 20) == 0) {
            plain[i] = uint8_t(1 + (rng() % 255));
        }
    }
    nse::Model zero_m{};
    return {"nn_weights_int8_pruned", rows, cols, plain,
            pack_with_models(plain, {zero_m}, {nse::kCoordinateModel})};
}

CaseData make_bf16_tensor_case() {
    // 256 x 512 = 128 KiB BF16-like tensor byte layout:
    // odd byte (high byte: sign+exp) mostly 0x3f (~1.0), even byte (mantissa) structured/noisy.
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    std::mt19937 rng(3003);
    for (size_t i = 0; i < plain.size(); i += 2) {
        plain[i] = uint8_t((i >> 4) & 0x0fu);
        plain[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3fu;
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    nse::Model cm = ct.fit();
    return {"nn_tensor_bf16_bytes", rows, cols, plain,
            pack_with_models(plain, {cm}, {nse::kCoordinateModel})};
}

CaseData make_nonlinear_2d_block_case() {
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    // 2D quadrant/block mask: AND(bit 7, bit 8) on sign & bit 6; bit 9 on bit 5
    m.w[0][0] = -1; m.w[0][8] = 1; m.w[0][9] = 1;
    m.w[1][0] = -1; m.w[1][8] = 1; m.w[1][9] = 1;
    m.w[2][10] = 1;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    // Add sparse 0.25% patches
    for (size_t i = 0; i < plain.size(); i += 401) plain[i] ^= 0x33u;
    return {"nonlinear_2d_block", rows, cols, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

CaseData make_nonlinear_majority_case() {
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    // 3-bit majority on bits 7, 8, 9 (heads 0 & 2 share it -> CSE merge!)
    m.w[0][8] = 1; m.w[0][9] = 1; m.w[0][10] = 1;
    m.w[2][8] = 1; m.w[2][9] = 1; m.w[2][10] = 1;
    // 3-bit OR on bits 8, 9, 10 (complement simplification!)
    m.w[3][0] = 2; m.w[3][9] = 1; m.w[3][10] = 1; m.w[3][11] = 1;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"nonlinear_majority_3bit", rows, cols, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

CaseData make_nonlinear_step_5bit_case() {
    const uint32_t rows = 512, cols = 256;
    nse::Model m{};
    for (uint32_t b = 1; b < 5; ++b) {
        m.w[b][0] = -2;
        m.w[b][8] = 1; m.w[b][9] = 2; m.w[b][10] = 4; m.w[b][11] = 8; m.w[b][12] = 16;
    }
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"nonlinear_step_5bit", rows, cols, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

CaseData make_sparse_1pct_case() {
    const uint32_t rows = 512, cols = 256;
    std::vector<uint8_t> plain(size_t(rows) * cols, 0);
    std::mt19937 rng(4004);
    for (size_t i = 0; i < plain.size(); ++i) {
        if ((rng() % 100) == 0) plain[i] = uint8_t(1 + (rng() % 127));
    }
    nse::Model zero_m{};
    return {"sparse_1pct", rows, cols, plain,
            pack_with_models(plain, {zero_m}, {nse::kCoordinateModel})};
}

CaseData make_lowrank_case() {
    // 256 x 512 = 128 KiB Rank-2 INT8 matrix (outer sum of 2 small integer vectors).
    const uint32_t rows = 256, cols = 512;
    std::vector<int8_t> u1(rows), u2(rows), v1(cols), v2(cols);
    std::mt19937 rng(5005);
    for (uint32_t r = 0; r < rows; ++r) {
        u1[r] = int8_t((r / 32) - 4);
        u2[r] = int8_t((r % 4) - 2);
    }
    for (uint32_t c = 0; c < cols; ++c) {
        v1[c] = int8_t((c / 64) - 4);
        v2[c] = int8_t((c % 8) - 4);
    }
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            int val = int(u1[r]) * int(v1[c]) + int(u2[r]) * int(v2[c]);
            val = std::max(-128, std::min(127, val));
            plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    nse::CoordinateTrainer ct;
    for (size_t off = 0; off < 4 * nse::kPageSize; off += nse::kPageSize) {
        ct.add(off, plain.data() + off, nse::kPageSize);
    }
    return {"lowrank_rank2_int8", rows, cols, plain,
            pack_with_models(plain, {ct.fit()}, {nse::kCoordinateModel})};
}

CaseData make_random_case() {
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) {
        uint64_t z = uint64_t(i) + UINT64_C(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        plain[i] = uint8_t((z ^ (z >> 31)) >> 56);
    }
    return {"random_incompressible", rows, cols, plain, pack_with_models(plain, {}, {})};
}

CaseData make_highfreq_bit0_case() {
    // Negative control / counter-hypothesis case: AND(bit 0, bit 1) repeats every 4 bytes.
    const uint32_t rows = 256, cols = 512;
    nse::Model m{};
    m.w[0][0] = -1; m.w[0][1] = 1; m.w[0][2] = 1;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(m, i);
    return {"highfreq_bit0_nonlinear", rows, cols, plain,
            pack_with_models(plain, {m}, {nse::kCoordinateModel})};
}

std::vector<int64_t> dense_ref(const std::vector<uint8_t>& plain, uint32_t rows, uint32_t cols,
                               const uint8_t* x, uint32_t batch) {
    std::vector<int64_t> y(size_t(batch) * rows, 0);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint8_t* xb = x + size_t(b) * cols;
        for (uint32_t r = 0; r < rows; ++r) {
            int64_t acc = 0;
            const uint8_t* rowp = plain.data() + size_t(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                acc += int64_t(nse::signed_byte(rowp[c])) * nse::signed_byte(xb[c]);
            }
            y[size_t(b) * rows + r] = acc;
        }
    }
    return y;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string repo_root = argc > 1 ? argv[1] : ".";
        const std::string dump_dir = argc > 2 ? argv[2] : "";

        std::vector<CaseData> cases;
        cases.push_back(make_real_file_case("real_src_storage", repo_root + "/src/storage.cpp", 256));
        cases.push_back(make_real_file_case("real_doc_direct", repo_root + "/docs/direct-compute.md", 256));
        cases.push_back(make_os_page_meta_case());
        cases.push_back(make_nn_int8_pruned_case());
        cases.push_back(make_bf16_tensor_case());
        cases.push_back(make_nonlinear_2d_block_case());
        cases.push_back(make_nonlinear_majority_case());
        cases.push_back(make_nonlinear_step_5bit_case());
        cases.push_back(make_sparse_1pct_case());
        cases.push_back(make_lowrank_case());
        cases.push_back(make_random_case());
        cases.push_back(make_highfreq_bit0_case());

        constexpr int kTrials = 5;
        constexpr uint32_t kBatch = 16;

        for (const auto& cs : cases) {
            if (!dump_dir.empty()) {
                std::ofstream out(dump_dir + "/" + cs.name + ".bin", std::ios::binary);
                out.write(reinterpret_cast<const char*>(cs.plain.data()),
                          std::streamsize(cs.plain.size()));
            }

            std::vector<uint8_t> X(size_t(kBatch) * cs.cols);
            std::mt19937 rng(9001);
            for (auto& v : X) v = uint8_t(rng());
            std::vector<uint8_t> x1(X.begin(), X.begin() + cs.cols);

            // Independent exact dense oracle
            const auto y1_ref = dense_ref(cs.plain, cs.rows, cs.cols, x1.data(), 1);
            const auto yB_ref = dense_ref(cs.plain, cs.rows, cs.cols, X.data(), kBatch);

            // CSR baseline stats
            uint64_t nnz = 0;
            for (uint8_t v : cs.plain) nnz += (v != 0);
            const uint64_t csr_bytes = nnz * 5 + uint64_t(cs.rows + 1) * 4;

            // Row-dictionary baseline stats
            std::map<std::vector<uint8_t>, uint32_t> dict;
            std::vector<uint8_t> row_buf(cs.cols);
            for (uint32_t r = 0; r < cs.rows; ++r) {
                std::copy_n(cs.plain.data() + size_t(r) * cs.cols, cs.cols, row_buf.begin());
                dict.emplace(row_buf, uint32_t(dict.size()));
            }
            const uint64_t unique_rows = dict.size();
            const uint64_t dict_work_b1 = unique_rows * cs.cols + cs.rows;

            // Legacy NSE v0.2 Linear Direct
            const auto legacy_prep = nse::PreparedMatvec::prepare(cs.packed, cs.rows, cs.cols);
            nse::DirectStats legacy_stats{};
            std::vector<double> legacy_ms;
            for (int t = 0; t < kTrials; ++t) {
                const auto t0 = Clock::now();
                const auto y = legacy_prep.matvec(x1, &legacy_stats);
                const auto t1 = Clock::now();
                if (y != y1_ref) throw std::runtime_error("legacy mismatch on " + cs.name);
                legacy_ms.push_back(ms_since(t0, t1));
            }
            const uint64_t legacy_work_b1 = nse::dispatch_detail::direct_work(legacy_stats);

            // New NSE Phase C.3/C.4 Nonlinear Direct (default: ungated)
            const auto nl_prep = nse::PreparedNonlinearMatvec::prepare(cs.packed, cs.rows, cs.cols);
            nse::DirectStats nl_stats1{}, nl_statsB{};
            std::vector<double> nl_ms1, nl_msB, dense_ms1, dense_msB;
            for (int t = 0; t < kTrials; ++t) {
                auto t0 = Clock::now();
                const auto y1 = nl_prep.matvec(x1, &nl_stats1);
                auto t1 = Clock::now();
                if (y1 != y1_ref) throw std::runtime_error("nonlinear B=1 mismatch on " + cs.name);
                nl_ms1.push_back(ms_since(t0, t1));

                t0 = Clock::now();
                const auto yB = nl_prep.matmul_col_major(X.data(), kBatch, &nl_statsB);
                t1 = Clock::now();
                if (yB != yB_ref) throw std::runtime_error("nonlinear B=16 mismatch on " + cs.name);
                nl_msB.push_back(ms_since(t0, t1));

                t0 = Clock::now();
                volatile int64_t sink1 = dense_ref(cs.plain, cs.rows, cs.cols, x1.data(), 1)[0];
                t1 = Clock::now();
                (void)sink1;
                dense_ms1.push_back(ms_since(t0, t1));

                t0 = Clock::now();
                volatile int64_t sinkB = dense_ref(cs.plain, cs.rows, cs.cols, X.data(), kBatch)[0];
                t1 = Clock::now();
                (void)sinkB;
                dense_msB.push_back(ms_since(t0, t1));
            }
            const uint64_t nl_work_b1 = nse::dispatch_detail::direct_work(nl_stats1);
            const uint64_t nl_work_b16 = nse::dispatch_detail::direct_work(nl_statsB);

            // Cost-gated nonlinear direct (max_page_intervals = 256)
            nse::AlgebraicCompileOptions gated_opts{};
            gated_opts.enforce_cost_gate = true;
            gated_opts.max_page_intervals = 256;
            const auto gated_prep =
                nse::PreparedNonlinearMatvec::prepare(cs.packed, cs.rows, cs.cols, gated_opts);
            const uint64_t gated_work_b1 =
                nse::dispatch_detail::direct_work(gated_prep.estimate_work());

            // Zero-Materialization Dispatch
            const auto zmd = nse::ZeroMaterializationDispatch::prepare(cs.packed, cs.rows, cs.cols);
            if (zmd.matvec(x1) != y1_ref) throw std::runtime_error("zmd mismatch on " + cs.name);

            // Hypothetical GPU analytical simulation (baseline + sensitivity)
            nse::NonlinearGpuSimConfig gpu_base{};
            const auto sim_b1 =
                nse::simulate_nonlinear_gpu(nl_prep.preparation(), nl_stats1, cs.rows, cs.cols, 1, gpu_base);
            const auto sim_b16 =
                nse::simulate_nonlinear_gpu(nl_prep.preparation(), nl_statsB, cs.rows, cs.cols, kBatch, gpu_base);

            nse::NonlinearGpuSimConfig gpu_low_bw = gpu_base;
            gpu_low_bw.hbm_bw_B_ns *= 0.5;
            const auto sim_b1_lowbw =
                nse::simulate_nonlinear_gpu(nl_prep.preparation(), nl_stats1, cs.rows, cs.cols, 1, gpu_low_bw);

            nse::NonlinearGpuSimConfig gpu_low_l2 = gpu_base;
            gpu_low_l2.l2_hit_rate = 0.2;
            const auto sim_b1_lowl2 =
                nse::simulate_nonlinear_gpu(nl_prep.preparation(), nl_stats1, cs.rows, cs.cols, 1, gpu_low_l2);

            std::cout << std::fixed << std::setprecision(4)
                      << "{\"name\":\"" << cs.name << "\""
                      << ",\"rows\":" << cs.rows
                      << ",\"cols\":" << cs.cols
                      << ",\"raw_bytes\":" << cs.plain.size()
                      << ",\"packed_bytes\":" << nl_prep.preparation().packed_bytes
                      << ",\"resident_bytes\":" << nl_prep.preparation().resident_bytes
                      << ",\"csr_bytes\":" << csr_bytes
                      << ",\"nnz\":" << nnz
                      << ",\"unique_rows\":" << unique_rows
                      << ",\"dict_work_b1\":" << dict_work_b1
                      << ",\"legacy_direct_pages\":" << legacy_prep.preparation().direct_pages
                      << ",\"legacy_work_b1\":" << legacy_work_b1
                      << ",\"nl_direct_pages\":" << nl_prep.preparation().direct_pages
                      << ",\"nl_affine_pages\":" << nl_prep.preparation().affine_pages
                      << ",\"nl_hybrid_pages\":" << nl_prep.preparation().hybrid_nonlinear_pages
                      << ",\"nl_fused_pages\":" << nl_prep.preparation().fused_interval_pages
                      << ",\"nl_fallback_pages\":" << nl_prep.preparation().fallback_pages
                      << ",\"nl_interval_runs\":" << nl_prep.preparation().total_interval_runs
                      << ",\"nl_work_b1\":" << nl_work_b1
                      << ",\"nl_work_b16\":" << nl_work_b16
                      << ",\"gated_work_b1\":" << gated_work_b1
                      << ",\"zmd_route\":\"" << nse::compute_route_name(zmd.route()) << "\""
                      << ",\"zmd_skipped_full_mat\":"
                      << (zmd.dispatch_stats().skipped_full_materialization ? "true" : "false")
                      << ",\"cpu_dense_b1_ms\":" << median_of(dense_ms1)
                      << ",\"cpu_legacy_b1_ms\":" << median_of(legacy_ms)
                      << ",\"cpu_nl_b1_ms\":" << median_of(nl_ms1)
                      << ",\"cpu_dense_b16_ms\":" << median_of(dense_msB)
                      << ",\"cpu_nl_b16_ms\":" << median_of(nl_msB)
                      << ",\"gpu_sim_b1_speedup_overlap\":" << sim_b1.speedup_overlap
                      << ",\"gpu_sim_b1_hbm_ratio\":" << (sim_b1.dense_hbm_bytes / std::max(1.0, sim_b1.direct_hbm_bytes))
                      << ",\"gpu_sim_b16_speedup_overlap\":" << sim_b16.speedup_overlap
                      << ",\"gpu_sim_b1_lowbw_speedup\":" << sim_b1_lowbw.speedup_overlap
                      << ",\"gpu_sim_b1_lowl2_speedup\":" << sim_b1_lowl2.speedup_overlap
                      << "}\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nonlinear_bench FAIL: " << e.what() << '\n';
        return 1;
    }
}
