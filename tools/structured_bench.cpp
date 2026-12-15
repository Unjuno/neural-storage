#include "nse/structured_compute.h"
#include "nse/archive.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

template <class F>
double timed_ms(F&& f) {
    const auto t0 = Clock::now();
    f();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<int64_t> dense_oracle(const std::vector<uint8_t>& a, const std::vector<uint8_t>& x,
                                  uint32_t rows, uint32_t cols, uint32_t k_cols) {
    std::vector<int64_t> y(size_t(rows) * k_cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* ar = a.data() + size_t(r) * cols;
        int64_t* yr = y.data() + size_t(r) * k_cols;
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t ai = (ar[c] < 128) ? int64_t(ar[c]) : int64_t(ar[c]) - 256;
            const uint8_t* xc = x.data() + size_t(c) * k_cols;
            for (uint32_t k = 0; k < k_cols; ++k) {
                const int64_t xi = (xc[k] < 128) ? int64_t(xc[k]) : int64_t(xc[k]) - 256;
                yr[k] += ai * xi;
            }
        }
    }
    return y;
}

std::vector<uint8_t> load_file_padded(const fs::path& p, uint32_t cols, uint32_t& out_rows) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    const uint64_t sz = fs::file_size(p);
    out_rows = uint32_t((sz + cols - 1) / cols);
    std::vector<uint8_t> buf(size_t(out_rows) * cols, 0);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(sz));
    return buf;
}

std::vector<uint8_t> make_sparse(uint32_t M, uint32_t N, double density, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> vd(-128, 127);
    std::vector<uint8_t> a(size_t(M) * N, 0);
    for (auto& b : a) {
        if (u01(rng) < density) {
            int v = vd(rng);
            if (v == 0) v = 1;
            b = uint8_t(v & 0xff);
        }
    }
    return a;
}

std::vector<uint8_t> make_lowrank(uint32_t M, uint32_t N, uint32_t R, int ub, int vb,
                                  double outlier_rate, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> ud(-ub, ub), vd(-vb, vb), od(-128, 127);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int> U(size_t(M) * R), V(size_t(N) * R);
    for (auto& u : U) u = ud(rng);
    for (auto& v : V) v = vd(rng);
    std::vector<uint8_t> a(size_t(M) * N);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            int acc = 0;
            for (uint32_t t = 0; t < R; ++t) acc += U[size_t(i) * R + t] * V[size_t(j) * R + t];
            acc = std::clamp(acc, -128, 127);
            if (outlier_rate > 0.0 && u01(rng) < outlier_rate) acc = od(rng);
            a[size_t(i) * N + j] = uint8_t(acc & 0xff);
        }
    }
    return a;
}

// Realistic dense full-rank quantized INT8 NN weights (Gaussian N(0, sigma=28), clamped [-127, 127])
std::vector<uint8_t> make_dense_gaussian_nn(uint32_t M, uint32_t N, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 28.0);
    std::vector<uint8_t> a(size_t(M) * N);
    for (auto& b : a) {
        int v = int(std::llround(nd(rng)));
        v = std::clamp(v, -127, 127);
        b = uint8_t(v & 0xff);
    }
    return a;
}

// OS page/capability metadata: 4 KiB pages with structured 64-byte slot headers + sparse dirty entries
std::vector<uint8_t> make_os_metadata(uint32_t M, uint32_t N, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(M) * N, 0);
    for (uint32_t r = 0; r < M; ++r) {
        // Every row has a 4-byte capability tag + 2 sparse dirty fields
        a[size_t(r) * N + 0] = uint8_t(r & 0x0f);
        a[size_t(r) * N + 1] = 0x01;
        a[size_t(r) * N + 2] = 0x0f;
        if ((r % 4) == 0) {
            uint32_t col = 4 + (rng() % (N - 4));
            a[size_t(r) * N + col] = uint8_t(1 + (rng() % 120));
        }
    }
    return a;
}

// BF16-like tensor bytes (2 bytes/element: low-entropy exponent byte + structured mantissa)
std::vector<uint8_t> make_bf16_lowrank_tensor(uint32_t M, uint32_t N, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(M) * N, 0);
    // Repeated low-rank exponent/sign structure across pairs of bytes
    auto base = make_lowrank(M, N / 2, 2, 2, 2, 0.01, seed);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N / 2; ++j) {
            a[size_t(i) * N + 2 * j] = 0x3f; // common BF16 exponent ~1.0
            a[size_t(i) * N + 2 * j + 1] = base[size_t(i) * (N / 2) + j];
        }
    }
    return a;
}

// INT32-like tensor / OS counter table (4 bytes/element: upper 2 bytes zero, byte 2 sparse, byte 3 low-rank)
std::vector<uint8_t> make_int32_structured_tensor(uint32_t M, uint32_t N, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(M) * N, 0);
    auto low = make_lowrank(M, N / 4, 2, 3, 3, 0.01, seed);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N / 4; ++j) {
            if ((rng() % 25) == 0) a[size_t(i) * N + 4 * j + 2] = uint8_t(1 + (rng() % 15));
            a[size_t(i) * N + 4 * j + 3] = low[size_t(i) * (N / 4) + j];
        }
    }
    return a;
}

struct Case {
    std::string split;
    std::string name;
    std::string category;
    uint32_t rows, cols;
    std::vector<uint8_t> data;
};

void eval_case(const Case& c, const fs::path& dump_dir) {
    if (!dump_dir.empty()) {
        fs::create_directories(dump_dir);
        std::ofstream f(dump_dir / (c.name + ".bin"), std::ios::binary);
        f.write(reinterpret_cast<const char*>(c.data.data()), std::streamsize(c.data.size()));
    }

    const uint64_t raw_bytes = c.data.size();
    auto sp = nse::SparseCsrMatrix::encode(c.data.data(), c.rows, c.cols);
    const uint64_t sp_bytes = sp.serialized_bytes();
    const uint32_t sp_nnz = sp.nnz();

    nse::ExactLowRankMatrix lr;
    const bool has_lr = nse::ExactLowRankMatrix::try_encode(c.data.data(), c.rows, c.cols, lr, 8);
    const uint64_t lr_bytes = has_lr ? lr.serialized_bytes() : 0;
    const uint32_t lr_rank = has_lr ? lr.rank() : 0;
    const uint32_t lr_res_nnz = has_lr ? lr.nnz_residual() : 0;
    const int64_t lr_denom = has_lr ? lr.denominator() : 0;

    nse::BytePlaneMatrix bp_mat;
    const bool has_bp = nse::BytePlaneMatrix::try_encode(c.data.data(), c.rows, c.cols, bp_mat, 8, 16);
    const uint64_t bp_bytes = has_bp ? bp_mat.serialized_bytes() : 0;
    const uint32_t bp_stride = has_bp ? bp_mat.stride() : 0;

    // Evaluate batch K = 1 and K = 16
    constexpr uint32_t kBatch = 16;
    std::mt19937 rng(20261210u);
    std::vector<uint8_t> x1(c.cols), x16(size_t(c.cols) * kBatch);
    for (auto& b : x1) b = uint8_t(rng() & 0xffu);
    for (auto& b : x16) b = uint8_t(rng() & 0xffu);

    const auto ref1 = dense_oracle(c.data, x1, c.rows, c.cols, 1);
    const auto ref16 = dense_oracle(c.data, x16, c.rows, c.cols, kBatch);

    double prep_ms = 0.0;
    auto sd16 = [&] {
        std::unique_ptr<nse::StructuredDispatch> ptr;
        prep_ms = timed_ms([&] {
            ptr = std::make_unique<nse::StructuredDispatch>(
                nse::StructuredDispatch::prepare_raw(c.data, c.rows, c.cols, {UINT64_MAX, kBatch, 8, true, true, true}));
        });
        return std::move(*ptr);
    }();

    // Measure hot GEMM K=16 (median of 5 runs) vs Dense baseline
    auto sd_dense = nse::StructuredDispatch::prepare_raw(c.data, c.rows, c.cols, {UINT64_MAX, kBatch, 8, false, false, false});
    std::vector<double> t_auto16, t_dense16, t_auto1, t_dense1;
    nse::StructuredGemmStats st16{};
    for (int rep = 0; rep < 5; ++rep) {
        std::vector<int64_t> y1, y16, yd1, yd16;
        t_auto1.push_back(timed_ms([&] { y1 = sd16.gemm(x1.data(), 1); }));
        t_dense1.push_back(timed_ms([&] { yd1 = sd_dense.gemm(x1.data(), 1); }));
        t_auto16.push_back(timed_ms([&] { y16 = sd16.gemm(x16.data(), kBatch, &st16); }));
        t_dense16.push_back(timed_ms([&] { yd16 = sd_dense.gemm(x16.data(), kBatch); }));
        if (y1 != ref1 || yd1 != ref1 || y16 != ref16 || yd16 != ref16) {
            throw std::runtime_error("ORACLE MISMATCH on " + c.name);
        }
    }
    auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };

    // Hypothetical GPU simulation (1000 GB/s baseline + 250 GB/s & 3000 GB/s sensitivity)
    nse::GpuGemmSimConfig cfg_1000; cfg_1000.bandwidth_B_ns = 1000.0;
    auto gpu16 = nse::simulate_structured_gemm(c.rows, c.cols, kBatch, sp_nnz, sp_bytes, lr_rank, lr_res_nnz, lr_bytes, cfg_1000);

    std::cout << std::setprecision(6)
              << "{\"split\":\"" << c.split << "\""
              << ",\"name\":\"" << c.name << "\""
              << ",\"category\":\"" << c.category << "\""
              << ",\"rows\":" << c.rows
              << ",\"cols\":" << c.cols
              << ",\"raw_bytes\":" << raw_bytes
              << ",\"sparse_bytes\":" << sp_bytes
              << ",\"sparse_nnz\":" << sp_nnz
              << ",\"lowrank_ok\":" << (has_lr ? "true" : "false")
              << ",\"lowrank_bytes\":" << lr_bytes
              << ",\"lowrank_rank\":" << lr_rank
              << ",\"lowrank_res_nnz\":" << lr_res_nnz
              << ",\"lowrank_denom\":" << lr_denom
              << ",\"byte_plane_ok\":" << (has_bp ? "true" : "false")
              << ",\"byte_plane_bytes\":" << bp_bytes
              << ",\"byte_plane_stride\":" << bp_stride
              << ",\"selected_route\":\"" << nse::structured_route_name(sd16.route()) << "\""
              << ",\"selected_stored_bytes\":" << sd16.stored_bytes()
              << ",\"selected_working_bytes\":" << sd16.working_bytes()
              << ",\"dense_macs_k16\":" << st16.dense_macs
              << ",\"effective_macs_k16\":" << (sd16.route() == nse::StructuredRoute::Dense ? st16.dense_macs : st16.effective_macs())
              << ",\"cpu_prepare_ms\":" << prep_ms
              << ",\"cpu_auto_k1_ms\":" << med(t_auto1)
              << ",\"cpu_dense_k1_ms\":" << med(t_dense1)
              << ",\"cpu_auto_k16_ms\":" << med(t_auto16)
              << ",\"cpu_dense_k16_ms\":" << med(t_dense16)
              << ",\"hyp_gpu_dense_k16_ns\":" << gpu16.dense.overlap_ns
              << ",\"hyp_gpu_sparse_k16_ns\":" << gpu16.sparse.overlap_ns
              << ",\"hyp_gpu_lowrank_k16_ns\":" << gpu16.lowrank.overlap_ns
              << ",\"verified\":true}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: nse_structured_bench SOURCE_ROOT [DUMP_DIR]\n";
            return 1;
        }
        const fs::path root = argv[1];
        const fs::path dump_dir = (argc >= 3) ? fs::path(argv[2]) : fs::path();

        std::vector<Case> cases;

        // --- TRAIN / DEV SPLIT ---
        {
            uint32_t r = 0;
            auto b = load_file_padded(root / "src/archive.cpp", 256, r);
            cases.push_back({"train", "src_archive_cpp", "source_code", r, 256, std::move(b)});
        }
        cases.push_back({"train", "os_metadata_train", "os_metadata", 256, 256, make_os_metadata(256, 256, 1001)});
        cases.push_back({"train", "nn_pruned_95_train", "sparse_nn_weights", 256, 256, make_sparse(256, 256, 0.05, 1002)});
        cases.push_back({"train", "nn_lowrank_r4_train", "lowrank_nn_weights", 256, 256, make_lowrank(256, 256, 4, 3, 3, 0.0, 1003)});
        cases.push_back({"train", "nn_lora_r4_out2_train", "lowrank_outlier_nn", 256, 256, make_lowrank(256, 256, 4, 3, 3, 0.02, 1004)});
        cases.push_back({"train", "nn_dense_gauss_train", "dense_nn_negative", 256, 256, make_dense_gaussian_nn(256, 256, 1005)});
        {
            std::mt19937 rng(1006);
            std::vector<uint8_t> rnd(256 * 256);
            for (auto& b : rnd) b = uint8_t(rng() & 0xffu);
            cases.push_back({"train", "random_64k_train", "random_negative", 256, 256, std::move(rnd)});
        }

        // --- HELD-OUT TEST SPLIT (distinct files & distinct seeds) ---
        {
            uint32_t r = 0;
            auto b = load_file_padded(root / "docs/direct-compute.md", 256, r);
            cases.push_back({"test", "docs_direct_compute_md", "documentation", r, 256, std::move(b)});
        }
        cases.push_back({"test", "os_metadata_test", "os_metadata", 256, 256, make_os_metadata(256, 256, 9001)});
        cases.push_back({"test", "nn_pruned_90_test", "sparse_nn_weights", 256, 256, make_sparse(256, 256, 0.10, 9002)});
        cases.push_back({"test", "nn_pruned_98_test", "sparse_nn_weights", 256, 256, make_sparse(256, 256, 0.02, 9003)});
        cases.push_back({"test", "nn_lowrank_r2_test", "lowrank_nn_weights", 256, 256, make_lowrank(256, 256, 2, 4, 4, 0.0, 9004)});
        cases.push_back({"test", "nn_lowrank_r6_test", "lowrank_nn_weights", 256, 256, make_lowrank(256, 256, 6, 2, 2, 0.0, 9005)});
        cases.push_back({"test", "nn_lora_r4_out3_test", "lowrank_outlier_nn", 256, 256, make_lowrank(256, 256, 4, 3, 3, 0.03, 9006)});
        cases.push_back({"test", "bf16_structured_test", "bf16_tensor", 256, 256, make_bf16_lowrank_tensor(256, 256, 9007)});
        cases.push_back({"test", "int32_structured_test", "int32_tensor", 256, 256, make_int32_structured_tensor(256, 256, 9010)});
        cases.push_back({"test", "nn_dense_gauss_test", "dense_nn_negative", 256, 256, make_dense_gaussian_nn(256, 256, 9008)});
        {
            std::mt19937 rng(9009);
            std::vector<uint8_t> rnd(256 * 256);
            for (auto& b : rnd) b = uint8_t(rng() & 0xffu);
            cases.push_back({"test", "random_64k_test", "random_negative", 256, 256, std::move(rnd)});
        }

        for (const auto& c : cases) eval_case(c, dump_dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "structured_bench FAIL: " << e.what() << '\n';
        return 1;
    }
}
