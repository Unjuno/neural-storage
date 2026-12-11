#include "nse/storage.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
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

    std::mt19937 rng(9999);
    std::vector<std::vector<uint8_t>> xs(hot_iters + 1, std::vector<uint8_t>(size_t(ds.cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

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

struct InterleavedLruResult {
    uint32_t layers;
    uint32_t steps;
    uint32_t total_calls;
    uint32_t lru_hits;
    uint32_t single_slot_hits;
    uint64_t lru_cache_bytes;
    uint64_t single_slot_budget_bytes;
    size_t lru_cache_entries;
    double lru_total_ms;
    double single_slot_total_ms;
    double dense_total_ms;
    double speedup_vs_single_slot;
    double speedup_vs_dense;
};

InterleavedLruResult bench_interleaved_lru(const std::vector<Dataset>& layers,
                                           uint32_t k_cols, uint32_t steps,
                                           uint64_t single_slot_budget) {
    const uint32_t n_layers = uint32_t(layers.size());
    const uint32_t total_calls = n_layers * steps;
    std::mt19937 rng(8888);
    std::vector<std::vector<uint8_t>> xs(steps, std::vector<uint8_t>(size_t(layers[0].cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    // 1. Multi-entry LRU (16 MiB budget -> all 4 layers resident)
    nse::StorageOptions lru_opt;
    lru_opt.arena_bytes = 16ull << 20;
    lru_opt.max_logical_bytes = 16ull << 20;
    lru_opt.max_prepared_cache_bytes = 16ull << 20;
    nse::StorageService store_lru(lru_opt);
    std::vector<nse::StorageCapability> caps_lru;
    for (const auto& ds : layers) caps_lru.push_back(store_lru.create_bytes(ds.bytes, ds.rows, ds.cols, 1));

    uint32_t lru_hits = 0;
    auto t0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto j = store_lru.submit_gemm(caps_lru[l], 1, xs[s], k_cols);
            (void)run_job(j);
            if (j->reused_preparation()) ++lru_hits;
        }
    }
    const double lru_total_ms = ms_since(t0);
    const uint64_t lru_cache_bytes = store_lru.prepared_cache_charge();
    const size_t lru_cache_entries = store_lru.prepared_cache_entries();

    // 2. Single-entry-sized budget (simulates pre-H6 1-entry cache thrashing across interleaved layers)
    nse::StorageOptions single_opt = lru_opt;
    single_opt.max_prepared_cache_bytes = single_slot_budget;
    nse::StorageService store_single(single_opt);
    std::vector<nse::StorageCapability> caps_single;
    for (const auto& ds : layers) caps_single.push_back(store_single.create_bytes(ds.bytes, ds.rows, ds.cols, 1));

    uint32_t single_hits = 0;
    t0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto j = store_single.submit_gemm(caps_single[l], 1, xs[s], k_cols);
            (void)run_job(j);
            if (j->reused_preparation()) ++single_hits;
        }
    }
    const double single_total_ms = ms_since(t0);

    // 3. Dense-only baseline (multi-entry LRU enabled so Dense isn't penalized by cache thrash)
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;

    nse::StorageService store_dense(lru_opt);
    std::vector<nse::StorageCapability> caps_dense;
    for (const auto& ds : layers) caps_dense.push_back(store_dense.create_bytes(ds.bytes, ds.rows, ds.cols, 1));

    t0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto j = store_dense.submit_gemm(caps_dense[l], 1, xs[s], k_cols, dense_opt);
            (void)run_job(j);
        }
    }
    const double dense_total_ms = ms_since(t0);

    return {
        n_layers, steps, total_calls, lru_hits, single_hits,
        lru_cache_bytes, single_slot_budget, lru_cache_entries,
        lru_total_ms, single_total_ms, dense_total_ms,
        lru_total_ms > 0.0 ? single_total_ms / lru_total_ms : 0.0,
        lru_total_ms > 0.0 ? dense_total_ms / lru_total_ms : 0.0
    };
}

struct MutationLruResult {
    uint32_t layers;
    uint32_t steps;
    uint32_t mutate_every;
    uint32_t total_calls;
    uint32_t mutations;
    uint32_t incremental_hits;
    uint32_t incremental_cold_prepares;
    uint64_t incremental_patches;
    double incremental_reprepare_ms;
    double incremental_total_ms;
    uint32_t selective_hits;
    uint32_t selective_cold_prepares;
    double selective_reprepare_ms;
    double selective_total_ms;
    uint32_t flush_hits;
    uint32_t flush_cold_prepares;
    double flush_reprepare_ms;
    double flush_total_ms;
    double dense_total_ms;
    double speedup_vs_flush;
    double speedup_vs_dense;
    double h8a_speedup_vs_h7b;
    double h8a_speedup_vs_flush;
    double h8a_speedup_vs_dense;
};

MutationLruResult bench_mutation_lru(const std::vector<Dataset>& layers,
                                     uint32_t k_cols, uint32_t steps,
                                     uint32_t mutate_every) {
    const uint32_t n_layers = uint32_t(layers.size());
    const uint32_t total_calls = n_layers * steps;
    std::mt19937 rng(7777);
    std::vector<std::vector<uint8_t>> xs(steps, std::vector<uint8_t>(size_t(layers[0].cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    auto run_mode = [&](bool selective, bool incremental, bool dense_only,
                        uint32_t& hits_out, uint32_t& cold_out,
                        uint64_t& patches_out,
                        double& reprepare_ms_out, double& total_ms_out,
                        uint32_t& mut_count_out,
                        std::vector<int64_t>* last_out) {
        nse::StorageOptions opt;
        opt.arena_bytes = 16ull << 20;
        opt.max_logical_bytes = 16ull << 20;
        opt.max_prepared_cache_bytes = 16ull << 20;
        opt.selective_cache_invalidation = selective;
        opt.incremental_plan_patching = incremental;

        nse::StructuredDispatchOptions dopt;
        if (dense_only) {
            dopt.allow_lowrank = false;
            dopt.allow_sparse = false;
            dopt.allow_byte_plane = false;
            dopt.allow_direct = false;
            dopt.allow_dictionary = false;
        }

        nse::StorageService store(opt);
        std::vector<nse::StorageCapability> caps;
        for (const auto& ds : layers) caps.push_back(store.create_bytes(ds.bytes, ds.rows, ds.cols, 1));

        hits_out = 0;
        cold_out = 0;
        patches_out = 0;
        mut_count_out = 0;
        reprepare_ms_out = 0.0;

        auto t_start = Clock::now();
        for (uint32_t s = 0; s < steps; ++s) {
            if (s > 0 && (s % mutate_every) == 0) {
                const uint32_t target = (s / mutate_every - 1) % n_layers;
                std::vector<uint8_t> patch(16, uint8_t(1 + (s & 0x3Fu)));
                caps[target] = store.write(caps[target], 1, uint64_t(s * 16) % layers[target].bytes.size(), patch);
                ++mut_count_out;
            }
            for (uint32_t l = 0; l < n_layers; ++l) {
                auto jt0 = Clock::now();
                auto j = store.submit_gemm(caps[l], 1, xs[s], k_cols, dopt);
                auto y = run_job(j);
                const double j_ms = ms_since(jt0);
                if (j->reused_preparation()) {
                    ++hits_out;
                } else {
                    ++cold_out;
                    if (s > 0) reprepare_ms_out += j_ms;
                }
                if (last_out && s + 1 == steps && l + 1 == n_layers) *last_out = std::move(y);
            }
        }
        total_ms_out = ms_since(t_start);
        patches_out = store.incremental_plan_patches();
    };

    MutationLruResult res{};
    res.layers = n_layers;
    res.steps = steps;
    res.mutate_every = mutate_every;
    res.total_calls = total_calls;

    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0, dhits = 0, dcold = 0;
    uint64_t p1 = 0, p2 = 0, p3 = 0;
    double dreprep = 0.0;
    std::vector<int64_t> y_inc, y_dense;
    run_mode(true, true, false, res.incremental_hits, res.incremental_cold_prepares,
             res.incremental_patches, res.incremental_reprepare_ms, res.incremental_total_ms, m0, &y_inc);
    run_mode(true, false, false, res.selective_hits, res.selective_cold_prepares,
             p1, res.selective_reprepare_ms, res.selective_total_ms, m1, nullptr);
    run_mode(false, false, false, res.flush_hits, res.flush_cold_prepares,
             p2, res.flush_reprepare_ms, res.flush_total_ms, m2, nullptr);
    run_mode(true, false, true, dhits, dcold, p3, dreprep, res.dense_total_ms, m3, &y_dense);
    if (y_inc != y_dense) {
        throw std::runtime_error("H8a incremental delta parity mismatch vs Dense oracle");
    }
    res.mutations = m0;
    res.speedup_vs_flush = res.selective_total_ms > 0.0 ? (res.flush_total_ms / res.selective_total_ms) : 0.0;
    res.speedup_vs_dense = res.selective_total_ms > 0.0 ? (res.dense_total_ms / res.selective_total_ms) : 0.0;
    res.h8a_speedup_vs_h7b = res.incremental_total_ms > 0.0 ? (res.selective_total_ms / res.incremental_total_ms) : 0.0;
    res.h8a_speedup_vs_flush = res.incremental_total_ms > 0.0 ? (res.flush_total_ms / res.incremental_total_ms) : 0.0;
    res.h8a_speedup_vs_dense = res.incremental_total_ms > 0.0 ? (res.dense_total_ms / res.incremental_total_ms) : 0.0;
    return res;
}

struct WarmRestartResult {
    uint32_t layers;
    uint32_t steps;
    uint32_t total_calls;
    uint64_t sidecar_bytes;
    size_t sidecar_loaded;
    uint32_t cold_hits;
    uint32_t cold_prepares;
    double cold_startup_ms;
    double cold_total_ms;
    uint32_t warm_hits;
    uint32_t warm_prepares;
    double sidecar_load_ms;
    double warm_startup_ms;
    double warm_total_ms;
    double startup_speedup;
    double total_speedup;
};

WarmRestartResult bench_warm_restart(const std::vector<Dataset>& layers,
                                     uint32_t k_cols, uint32_t steps) {
    const uint32_t n_layers = uint32_t(layers.size());
    const uint32_t total_calls = n_layers * steps;
    std::mt19937 rng(6666);
    std::vector<std::vector<uint8_t>> xs(steps, std::vector<uint8_t>(size_t(layers[0].cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nse_h8b_bench_tmp";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const auto journal_path = tmp_dir / "store.journal";
    const auto sidecar_path = tmp_dir / "plans.sidecar";

    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    std::vector<uint64_t> handles;
    {
        nse::StorageService store(opt, journal_path);
        for (const auto& ds : layers) {
            auto cap = store.create_bytes(ds.bytes, ds.rows, ds.cols, 1);
            handles.push_back(cap.handle);
            (void)run_job(store.submit_gemm(cap, 1, xs[0], k_cols));
        }
        (void)store.save_plan_cache(sidecar_path);
    }

    WarmRestartResult res{};
    res.layers = n_layers;
    res.steps = steps;
    res.total_calls = total_calls;
    res.sidecar_bytes = std::filesystem::file_size(sidecar_path);

    std::vector<int64_t> y_cold_last, y_warm_last;

    // 1. Cold restart (reopen journal, no sidecar)
    {
        nse::StorageService store(opt, journal_path);
        std::vector<nse::StorageCapability> caps;
        for (uint64_t h : handles) caps.push_back(store.capability(h, 1));

        auto t0 = Clock::now();
        for (uint32_t s = 0; s < steps; ++s) {
            for (uint32_t l = 0; l < n_layers; ++l) {
                auto j = store.submit_gemm(caps[l], 1, xs[s], k_cols);
                auto y = run_job(j);
                if (j->reused_preparation()) ++res.cold_hits;
                else ++res.cold_prepares;
                if (s + 1 == steps && l + 1 == n_layers) y_cold_last = std::move(y);
            }
            if (s == 0) res.cold_startup_ms = ms_since(t0);
        }
        res.cold_total_ms = ms_since(t0);
    }

    // 2. Warm sidecar restart (reopen journal + load_plan_cache)
    {
        nse::StorageService store(opt, journal_path);
        std::vector<nse::StorageCapability> caps;
        for (uint64_t h : handles) caps.push_back(store.capability(h, 1));

        auto t0 = Clock::now();
        const auto lstats = store.load_plan_cache(sidecar_path);
        res.sidecar_load_ms = ms_since(t0);
        res.sidecar_loaded = lstats.loaded;
        if (!lstats.header_valid || lstats.loaded != n_layers) {
            throw std::runtime_error("H8b sidecar warm restart failed to load all plans");
        }
        for (uint32_t s = 0; s < steps; ++s) {
            for (uint32_t l = 0; l < n_layers; ++l) {
                auto j = store.submit_gemm(caps[l], 1, xs[s], k_cols);
                auto y = run_job(j);
                if (j->reused_preparation()) ++res.warm_hits;
                else ++res.warm_prepares;
                if (s + 1 == steps && l + 1 == n_layers) y_warm_last = std::move(y);
            }
            if (s == 0) res.warm_startup_ms = ms_since(t0);
        }
        res.warm_total_ms = ms_since(t0);
    }

    if (y_cold_last != y_warm_last) {
        throw std::runtime_error("H8b warm restart parity mismatch vs cold restart");
    }

    std::filesystem::remove_all(tmp_dir);
    res.startup_speedup = res.warm_startup_ms > 0.0 ? (res.cold_startup_ms / res.warm_startup_ms) : 0.0;
    res.total_speedup = res.warm_total_ms > 0.0 ? (res.cold_total_ms / res.warm_total_ms) : 0.0;
    return res;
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

    // 4-layer interleaved inference benchmark (distinct structured layers: BytePlane, ExactLowRank, SparseCSR, SparseCSR)
    const std::vector<Dataset> interleaved_layers = {
        datasets[0], // bf16_dense_mantissa_heldout
        datasets[1], // bf16_structured_heldout
        datasets[2], // int32_structured_heldout
        datasets[4], // nn_pruned_98_heldout
    };
    const uint64_t max_single_charge = std::max({rows[0].cache_bytes, rows[1].cache_bytes,
                                                 rows[2].cache_bytes, rows[4].cache_bytes});
    const auto lru_res = bench_interleaved_lru(interleaved_layers, k_cols, hot_iters, max_single_charge + 1024);
    // 4-layer Transformer + periodic weight/KV mutation benchmark (1 layer mutated every 20 steps)
    const std::vector<Dataset> mut_layers = {
        datasets[0], // bf16_dense_mantissa_heldout (BytePlane)
        datasets[1], // bf16_structured_heldout (ExactLowRank)
        datasets[3], // nn_lora_r4_out3_heldout (ExactLowRank)
        datasets[4], // nn_pruned_98_heldout (SparseCSR)
    };
    const auto mut_res = bench_mutation_lru(mut_layers, k_cols, hot_iters, 20);
    const auto warm_res = bench_warm_restart(mut_layers, k_cols, hot_iters);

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
        std::cout << "  ],\n"
                  << "  \"interleaved_lru\": {\n"
                  << "    \"layers\": " << lru_res.layers << ",\n"
                  << "    \"steps\": " << lru_res.steps << ",\n"
                  << "    \"total_calls\": " << lru_res.total_calls << ",\n"
                  << "    \"lru_hits\": " << lru_res.lru_hits << ",\n"
                  << "    \"single_slot_hits\": " << lru_res.single_slot_hits << ",\n"
                  << "    \"lru_cache_bytes\": " << lru_res.lru_cache_bytes << ",\n"
                  << "    \"single_slot_budget_bytes\": " << lru_res.single_slot_budget_bytes << ",\n"
                  << "    \"lru_cache_entries\": " << lru_res.lru_cache_entries << ",\n"
                  << std::fixed << std::setprecision(4)
                  << "    \"lru_total_ms\": " << lru_res.lru_total_ms << ",\n"
                  << "    \"single_slot_total_ms\": " << lru_res.single_slot_total_ms << ",\n"
                  << "    \"dense_total_ms\": " << lru_res.dense_total_ms << ",\n"
                  << "    \"speedup_vs_single_slot\": " << lru_res.speedup_vs_single_slot << ",\n"
                  << "    \"speedup_vs_dense\": " << lru_res.speedup_vs_dense << "\n"
                  << "  },\n"
                  << "  \"mutation_lru\": {\n"
                  << "    \"layers\": " << mut_res.layers << ",\n"
                  << "    \"steps\": " << mut_res.steps << ",\n"
                  << "    \"mutate_every\": " << mut_res.mutate_every << ",\n"
                  << "    \"total_calls\": " << mut_res.total_calls << ",\n"
                  << "    \"mutations\": " << mut_res.mutations << ",\n"
                  << "    \"incremental_hits\": " << mut_res.incremental_hits << ",\n"
                  << "    \"incremental_cold_prepares\": " << mut_res.incremental_cold_prepares << ",\n"
                  << "    \"incremental_patches\": " << mut_res.incremental_patches << ",\n"
                  << std::fixed << std::setprecision(4)
                  << "    \"incremental_reprepare_ms\": " << mut_res.incremental_reprepare_ms << ",\n"
                  << "    \"incremental_total_ms\": " << mut_res.incremental_total_ms << ",\n"
                  << "    \"selective_hits\": " << mut_res.selective_hits << ",\n"
                  << "    \"selective_cold_prepares\": " << mut_res.selective_cold_prepares << ",\n"
                  << "    \"selective_reprepare_ms\": " << mut_res.selective_reprepare_ms << ",\n"
                  << "    \"selective_total_ms\": " << mut_res.selective_total_ms << ",\n"
                  << "    \"flush_hits\": " << mut_res.flush_hits << ",\n"
                  << "    \"flush_cold_prepares\": " << mut_res.flush_cold_prepares << ",\n"
                  << "    \"flush_reprepare_ms\": " << mut_res.flush_reprepare_ms << ",\n"
                  << "    \"flush_total_ms\": " << mut_res.flush_total_ms << ",\n"
                  << "    \"dense_total_ms\": " << mut_res.dense_total_ms << ",\n"
                  << "    \"speedup_vs_flush\": " << mut_res.speedup_vs_flush << ",\n"
                  << "    \"speedup_vs_dense\": " << mut_res.speedup_vs_dense << ",\n"
                  << "    \"h8a_speedup_vs_h7b\": " << mut_res.h8a_speedup_vs_h7b << ",\n"
                  << "    \"h8a_speedup_vs_flush\": " << mut_res.h8a_speedup_vs_flush << ",\n"
                  << "    \"h8a_speedup_vs_dense\": " << mut_res.h8a_speedup_vs_dense << "\n"
                  << "  },\n"
                  << "  \"warm_restart_sidecar\": {\n"
                  << "    \"layers\": " << warm_res.layers << ",\n"
                  << "    \"steps\": " << warm_res.steps << ",\n"
                  << "    \"total_calls\": " << warm_res.total_calls << ",\n"
                  << "    \"sidecar_bytes\": " << warm_res.sidecar_bytes << ",\n"
                  << "    \"sidecar_loaded\": " << warm_res.sidecar_loaded << ",\n"
                  << "    \"cold_hits\": " << warm_res.cold_hits << ",\n"
                  << "    \"cold_prepares\": " << warm_res.cold_prepares << ",\n"
                  << std::fixed << std::setprecision(4)
                  << "    \"cold_startup_ms\": " << warm_res.cold_startup_ms << ",\n"
                  << "    \"cold_total_ms\": " << warm_res.cold_total_ms << ",\n"
                  << "    \"warm_hits\": " << warm_res.warm_hits << ",\n"
                  << "    \"warm_prepares\": " << warm_res.warm_prepares << ",\n"
                  << "    \"sidecar_load_ms\": " << warm_res.sidecar_load_ms << ",\n"
                  << "    \"warm_startup_ms\": " << warm_res.warm_startup_ms << ",\n"
                  << "    \"warm_total_ms\": " << warm_res.warm_total_ms << ",\n"
                  << "    \"startup_speedup\": " << warm_res.startup_speedup << ",\n"
                  << "    \"total_speedup\": " << warm_res.total_speedup << "\n"
                  << "  }\n}\n";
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
        std::cout << "\nCPU MEASURED 4-Layer Interleaved Inference ("
                  << lru_res.layers << " layers x " << lru_res.steps << " steps = "
                  << lru_res.total_calls << " calls, K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(3)
                  << "  Multi-entry LRU (" << lru_res.lru_cache_entries << " entries, "
                  << lru_res.lru_cache_bytes << " B): " << lru_res.lru_total_ms
                  << " ms (hits " << lru_res.lru_hits << "/" << (lru_res.total_calls - lru_res.layers) << ")\n"
                  << "  Single-slot budget (" << lru_res.single_slot_budget_bytes << " B): "
                  << lru_res.single_slot_total_ms << " ms (hits " << lru_res.single_slot_hits
                  << "/" << (lru_res.total_calls - lru_res.layers) << ")\n"
                  << "  Dense-only baseline (4 cached Dense plans): " << lru_res.dense_total_ms << " ms\n"
                  << std::setprecision(2)
                  << "  LRU speedup vs single-slot thrashing: " << lru_res.speedup_vs_single_slot << "x\n"
                  << "  LRU speedup vs Dense baseline (incl. cold): " << lru_res.speedup_vs_dense << "x\n";
        std::cout << "\nCPU MEASURED 4-Layer Transformer + Periodic Mutation (" << mut_res.layers
                  << " layers x " << mut_res.steps << " steps = " << mut_res.total_calls
                  << " calls, mutate 1 layer every " << mut_res.mutate_every << " steps, "
                  << mut_res.mutations << " mutations, K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(3)
                  << "  Full-cache flush on mutation (baseline):   " << mut_res.flush_total_ms
                  << " ms (hits " << mut_res.flush_hits << "/" << mut_res.total_calls
                  << ", cold " << mut_res.flush_cold_prepares
                  << ", re-prepare " << mut_res.flush_reprepare_ms << " ms)\n"
                  << "  Selective per-handle invalidation (H7b):   " << mut_res.selective_total_ms
                  << " ms (hits " << mut_res.selective_hits << "/" << mut_res.total_calls
                  << ", cold " << mut_res.selective_cold_prepares
                  << ", re-prepare " << mut_res.selective_reprepare_ms << " ms)\n"
                  << "  Incremental delta-residual patch (H8a):    " << mut_res.incremental_total_ms
                  << " ms (hits " << mut_res.incremental_hits << "/" << mut_res.total_calls
                  << ", cold " << mut_res.incremental_cold_prepares
                  << ", patches " << mut_res.incremental_patches
                  << ", re-prepare " << mut_res.incremental_reprepare_ms << " ms)\n"
                  << "  Dense-only baseline (4 cached Dense):      " << mut_res.dense_total_ms << " ms\n"
                  << std::setprecision(2)
                  << "  H8a speedup vs H7b selective invalidation: " << mut_res.h8a_speedup_vs_h7b << "x\n"
                  << "  H8a speedup vs full-flush (H7a):           " << mut_res.h8a_speedup_vs_flush << "x\n"
                  << "  H8a speedup vs Dense baseline:             " << mut_res.h8a_speedup_vs_dense << "x\n";
        std::cout << "\nCPU MEASURED 4-Layer Warm Sidecar Restart (H8b, " << warm_res.layers
                  << " layers x " << warm_res.steps << " steps = " << warm_res.total_calls
                  << " calls, K=" << k_cols << ", sidecar=" << warm_res.sidecar_bytes << " B)\n"
                  << std::fixed << std::setprecision(3)
                  << "  Cold restart (journal only):   startup " << warm_res.cold_startup_ms
                  << " ms, total " << warm_res.cold_total_ms
                  << " ms (hits " << warm_res.cold_hits << "/" << warm_res.total_calls
                  << ", cold " << warm_res.cold_prepares << ")\n"
                  << "  Warm restart (plan sidecar):   load " << warm_res.sidecar_load_ms
                  << " ms, startup " << warm_res.warm_startup_ms
                  << " ms, total " << warm_res.warm_total_ms
                  << " ms (hits " << warm_res.warm_hits << "/" << warm_res.total_calls
                  << ", cold " << warm_res.warm_prepares << ")\n"
                  << std::setprecision(2)
                  << "  H8b startup speedup:           " << warm_res.startup_speedup << "x\n"
                  << "  H8b total wall-time speedup:   " << warm_res.total_speedup << "x\n";
    }
    return 0;
}
