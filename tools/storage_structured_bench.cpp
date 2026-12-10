#include "nse/storage.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

const char* route_name(nse::StructuredRoute r) {
    switch (r) {
        case nse::StructuredRoute::Direct: return "Direct";
        case nse::StructuredRoute::Dictionary: return "Dictionary";
        case nse::StructuredRoute::SparseCSR: return "SparseCSR";
        case nse::StructuredRoute::ExactLowRank: return "ExactLowRank";
        case nse::StructuredRoute::BytePlane: return "BytePlane";
        case nse::StructuredRoute::Dense: return "Dense";
    }
    return "Unknown";
}

struct Dataset {
    std::string name;
    uint32_t rows, cols;
    std::vector<uint8_t> bytes;
};

Dataset make_bf16_dense_mantissa(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            d[size_t(r) * cols + 2 * e] = uint8_t(1 + (rng() % 250));
            d[size_t(r) * cols + 2 * e + 1] = 0x3Fu;
        }
    }
    return {"bf16_dense_mantissa_heldout", rows, cols, std::move(d)};
}

Dataset make_bf16(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            const bool nz = (rng() % 25) == 0;
            d[size_t(r) * cols + 2 * e] = nz ? uint8_t(1 + (rng() % 63)) : 0;
            d[size_t(r) * cols + 2 * e + 1] = (rng() % 50 == 0) ? 0x40u : 0x3Fu;
        }
    }
    return {"bf16_structured_heldout", rows, cols, std::move(d)};
}

Dataset make_int32(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 4; ++e) {
            const int32_t v = (rng() % 20 == 0) ? int32_t(rng() % 4096) - 2048 : 0;
            const uint32_t u = uint32_t(v);
            d[size_t(r) * cols + 4 * e + 0] = uint8_t(u & 0xFFu);
            d[size_t(r) * cols + 4 * e + 1] = uint8_t((u >> 8) & 0xFFu);
            d[size_t(r) * cols + 4 * e + 2] = uint8_t((u >> 16) & 0xFFu);
            d[size_t(r) * cols + 4 * e + 3] = uint8_t((u >> 24) & 0xFFu);
        }
    }
    return {"int32_structured_heldout", rows, cols, std::move(d)};
}

Dataset make_lora_r4(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint32_t rank = 4;
    std::vector<int8_t> u(rows * rank), v(rank * cols);
    for (auto& e : u) e = int8_t(int(rng() % 5) - 2);
    for (auto& e : v) e = int8_t(int(rng() % 5) - 2);
    std::vector<uint8_t> d(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            int acc = 0;
            for (uint32_t k = 0; k < rank; ++k) acc += int(u[r * rank + k]) * int(v[k * cols + c]);
            d[size_t(r) * cols + c] = uint8_t(int8_t(acc));
        }
    }
    // 0.3% outliers
    const uint32_t outliers = uint32_t(size_t(rows) * cols * 3 / 1000);
    for (uint32_t i = 0; i < outliers; ++i) d[rng() % (rows * cols)] ^= uint8_t(1 + (rng() % 90));
    return {"nn_lora_r4_out3_heldout", rows, cols, std::move(d)};
}

Dataset make_pruned_98(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    const uint32_t nnz = uint32_t(size_t(rows) * cols * 2 / 100);
    for (uint32_t i = 0; i < nnz; ++i) d[rng() % (rows * cols)] = uint8_t(1 + (rng() % 120));
    return {"nn_pruned_98_heldout", rows, cols, std::move(d)};
}

Dataset make_random(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols);
    for (auto& b : d) b = uint8_t(rng() & 0xFFu);
    return {"random_incompressible_neg", rows, cols, std::move(d)};
}

std::vector<int64_t> run_job(const std::shared_ptr<nse::ComputeJob>& job) {
    job->step();
    job->step();
    job->step();
    if (job->status() != nse::JobStatus::Completed) {
        throw std::runtime_error("benchmark job failed: " + job->error());
    }
    return job->result();
}

struct BenchRow {
    std::string name;
    std::string route;
    uint32_t rows, cols, k_cols;
    uint64_t cache_bytes;
    double auto_cold_ms;
    double auto_hot_ms;
    double dense_cold_ms;
    double dense_hot_ms;
    double hot_speedup;
    int64_t breakeven_calls;
    uint32_t hit_count;
    uint32_t total_hot_calls;
};

BenchRow bench_dataset(const Dataset& ds, uint32_t k_cols, uint32_t hot_iters) {
    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    // Pre-generate fresh X matrices (excluded from timing)
    std::mt19937 rng(9999);
    std::vector<std::vector<uint8_t>> xs(hot_iters + 1, std::vector<uint8_t>(size_t(ds.cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    // 1. Auto 6-route StorageService::submit_gemm
    nse::StorageService store_auto(opt);
    auto cap_auto = store_auto.create_bytes(ds.bytes, ds.rows, ds.cols, 1);

    auto t0 = Clock::now();
    auto j_cold = store_auto.submit_gemm(cap_auto, 1, xs[0], k_cols);
    auto y_auto0 = run_job(j_cold);
    const double auto_cold_ms = ms_since(t0);
    const auto chosen_route = j_cold->structured_route();
    const uint64_t cache_bytes = store_auto.prepared_cache_charge();

    uint32_t hits = 0;
    t0 = Clock::now();
    for (uint32_t i = 0; i < hot_iters; ++i) {
        auto j = store_auto.submit_gemm(cap_auto, 1, xs[i + 1], k_cols);
        (void)run_job(j);
        if (j->reused_preparation()) ++hits;
    }
    const double auto_hot_ms = ms_since(t0) / double(hot_iters);

    // 2. Dense-only baseline via StorageService::submit_gemm (all structured routes disabled)
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;
    nse::StorageService store_dense(opt);
    auto cap_dense = store_dense.create_bytes(ds.bytes, ds.rows, ds.cols, 1);

    t0 = Clock::now();
    auto jd_cold = store_dense.submit_gemm(cap_dense, 1, xs[0], k_cols, dense_opt);
    auto y_dense0 = run_job(jd_cold);
    const double dense_cold_ms = ms_since(t0);

    if (y_auto0 != y_dense0) {
        throw std::runtime_error("parity mismatch between auto and dense in " + ds.name);
    }

    t0 = Clock::now();
    for (uint32_t i = 0; i < hot_iters; ++i) {
        auto j = store_dense.submit_gemm(cap_dense, 1, xs[i + 1], k_cols, dense_opt);
        (void)run_job(j);
    }
    const double dense_hot_ms = ms_since(t0) / double(hot_iters);

    const double hot_speedup = (auto_hot_ms > 0.0) ? (dense_hot_ms / auto_hot_ms) : 0.0;
    int64_t breakeven = -1;
    const double per_call_gain = dense_hot_ms - auto_hot_ms;
    const double cold_overhead = auto_cold_ms - dense_cold_ms;
    if (per_call_gain > 0.0) {
        breakeven = (cold_overhead <= 0.0) ? 1 : int64_t(std::ceil(cold_overhead / per_call_gain));
    }

    return {ds.name, route_name(chosen_route), ds.rows, ds.cols, k_cols, cache_bytes,
            auto_cold_ms, auto_hot_ms, dense_cold_ms, dense_hot_ms, hot_speedup,
            breakeven, hits, hot_iters};
}
} // namespace

int main(int argc, char** argv) {
    bool json = false;
    uint32_t k_cols = 16;
    uint32_t hot_iters = 100;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") json = true;
        else if (arg == "--k" && i + 1 < argc) k_cols = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--iters" && i + 1 < argc) hot_iters = uint32_t(std::stoul(argv[++i]));
    }

    // Held-out evaluation seeds (distinct from unit tests)
    const std::vector<Dataset> datasets = {
        make_bf16_dense_mantissa(256, 256, 7000),
        make_bf16(256, 256, 7001),
        make_int32(256, 256, 7002),
        make_lora_r4(256, 256, 7003),
        make_pruned_98(256, 256, 7004),
        make_random(256, 256, 7005),
    };

    std::vector<BenchRow> rows;
    rows.reserve(datasets.size());
    for (const auto& ds : datasets) rows.push_back(bench_dataset(ds, k_cols, hot_iters));

    if (json) {
        std::cout << "{\n  \"measurement_type\": \"CPU_MEASURED_SERVICE_END_TO_END\",\n"
                  << "  \"batch_cols\": " << k_cols << ",\n"
                  << "  \"hot_iters\": " << hot_iters << ",\n"
                  << "  \"results\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            std::cout << std::fixed << std::setprecision(4)
                      << "    {\"dataset\": \"" << r.name << "\", \"route\": \"" << r.route
                      << "\", \"rows\": " << r.rows << ", \"cols\": " << r.cols
                      << ", \"cache_bytes\": " << r.cache_bytes
                      << ", \"auto_cold_ms\": " << r.auto_cold_ms
                      << ", \"auto_hot_ms\": " << r.auto_hot_ms
                      << ", \"dense_cold_ms\": " << r.dense_cold_ms
                      << ", \"dense_hot_ms\": " << r.dense_hot_ms
                      << ", \"hot_speedup\": " << r.hot_speedup
                      << ", \"breakeven_calls\": " << r.breakeven_calls
                      << ", \"cache_hits\": " << r.hit_count
                      << ", \"hot_calls\": " << r.total_hot_calls << "}"
                      << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        std::cout << "  ]\n}\n";
    } else {
        std::cout << "CPU MEASURED StorageService::submit_gemm Amortization (K=" << k_cols
                  << ", hot_iters=" << hot_iters << ")\n";
        std::cout << std::left << std::setw(28) << "Dataset"
                  << std::setw(14) << "Route"
                  << std::right << std::setw(10) << "CacheB"
                  << std::setw(11) << "Cold(ms)"
                  << std::setw(11) << "Hot(ms)"
                  << std::setw(11) << "DnsHot(ms)"
                  << std::setw(10) << "HotSpd"
                  << std::setw(11) << "BreakEven"
                  << std::setw(9) << "Hits" << "\n";
        for (const auto& r : rows) {
            std::cout << std::left << std::setw(28) << r.name
                      << std::setw(14) << r.route
                      << std::right << std::setw(10) << r.cache_bytes
                      << std::fixed << std::setprecision(3)
                      << std::setw(11) << r.auto_cold_ms
                      << std::setprecision(4)
                      << std::setw(11) << r.auto_hot_ms
                      << std::setw(11) << r.dense_hot_ms
                      << std::setprecision(2)
                      << std::setw(9) << r.hot_speedup << "x"
                      << std::setw(11) << r.breakeven_calls
                      << std::setw(6) << r.hit_count << "/" << r.total_hot_calls << "\n";
        }
    }
    return 0;
}
