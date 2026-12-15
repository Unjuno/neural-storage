#include <cstdio>
#include "nse/storage.h"
#include "nse/compressed_kv_cache.h"
#include <algorithm>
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

struct MutablePatchRow {
    std::string dataset;
    std::string route;
    uint32_t mutations;
    uint32_t mutated_entries_per_write;
    uint64_t incremental_patches;
    uint32_t post_write_hits;
    double patched_post_write_gemm_ms;
    double cold_reprepare_gemm_ms;
    double dense_post_write_gemm_ms;
    double post_write_speedup_vs_cold;
    double post_write_speedup_vs_dense;
};

MutablePatchRow bench_mutable_sparse_update(const Dataset& ds, uint32_t k_cols,
                                            uint32_t mutations, uint32_t entries_per_write) {
    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    std::mt19937 rng(7777);
    std::vector<std::vector<uint8_t>> xs(mutations + 1, std::vector<uint8_t>(size_t(ds.cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    // Pre-generate deterministic sparse mutation sequence (0.5% entries per write)
    std::vector<std::vector<uint8_t>> versions;
    versions.reserve(mutations + 1);
    versions.push_back(ds.bytes);
    for (uint32_t m = 0; m < mutations; ++m) {
        auto next = versions.back();
        for (uint32_t e = 0; e < entries_per_write; ++e) {
            const size_t idx = rng() % next.size();
            const int8_t cur = static_cast<int8_t>(next[idx]);
            const int delta = (rng() % 2 == 0) ? 1 : -1;
            const int clamped = std::max(-128, std::min(127, int(cur) + delta));
            next[idx] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
        }
        versions.push_back(std::move(next));
    }

    // 1. H9a incremental sparse-delta patch path
    nse::StorageService store_patch(opt);
    auto cap_patch = store_patch.create_bytes(versions[0], ds.rows, ds.cols, 1);
    auto j0 = store_patch.submit_gemm(cap_patch, 1, xs[0], k_cols);
    (void)run_job(j0);
    const std::string chosen_route = route_name(j0->structured_route());

    uint32_t post_write_hits = 0;
    double patched_gemm_ms = 0.0;
    std::vector<std::vector<int64_t>> patch_outputs;
    patch_outputs.reserve(mutations);
    for (uint32_t m = 0; m < mutations; ++m) {
        cap_patch = store_patch.write(cap_patch, 1, 0, versions[m + 1]);
        auto t0 = Clock::now();
        auto jm = store_patch.submit_gemm(cap_patch, 1, xs[m + 1], k_cols);
        auto ym = run_job(jm);
        patched_gemm_ms += ms_since(t0);
        if (jm->reused_preparation()) ++post_write_hits;
        patch_outputs.push_back(std::move(ym));
    }
    const uint64_t patches = store_patch.incremental_plan_patches();

    // 2. Pre-H9a cold re-prepare baseline (cache disabled on write -> full re-prepare per mutation)
    nse::StorageOptions no_cache_opt = opt;
    no_cache_opt.max_prepared_cache_bytes = 0;
    nse::StorageService store_cold(no_cache_opt);
    auto cap_cold = store_cold.create_bytes(versions[0], ds.rows, ds.cols, 1);
    double cold_gemm_ms = 0.0;
    for (uint32_t m = 0; m < mutations; ++m) {
        cap_cold = store_cold.write(cap_cold, 1, 0, versions[m + 1]);
        auto t0 = Clock::now();
        auto jm = store_cold.submit_gemm(cap_cold, 1, xs[m + 1], k_cols);
        auto ym = run_job(jm);
        cold_gemm_ms += ms_since(t0);
        if (ym != patch_outputs[m]) {
            throw std::runtime_error("H9a parity mismatch vs cold re-prepare on " + ds.name);
        }
    }

    // 3. Dense-only baseline on the exact same mutation sequence
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;
    nse::StorageService store_dense(opt);
    auto cap_dense = store_dense.create_bytes(versions[0], ds.rows, ds.cols, 1);
    double dense_gemm_ms = 0.0;
    for (uint32_t m = 0; m < mutations; ++m) {
        cap_dense = store_dense.write(cap_dense, 1, 0, versions[m + 1]);
        auto t0 = Clock::now();
        auto jm = store_dense.submit_gemm(cap_dense, 1, xs[m + 1], k_cols, dense_opt);
        auto ym = run_job(jm);
        dense_gemm_ms += ms_since(t0);
        if (ym != patch_outputs[m]) {
            throw std::runtime_error("H9a parity mismatch vs dense on " + ds.name);
        }
    }

    const double avg_patch = patched_gemm_ms / double(mutations);
    const double avg_cold = cold_gemm_ms / double(mutations);
    const double avg_dense = dense_gemm_ms / double(mutations);
    return {
        ds.name, chosen_route, mutations, entries_per_write, patches, post_write_hits,
        avg_patch, avg_cold, avg_dense,
        avg_patch > 0.0 ? avg_cold / avg_patch : 0.0,
        avg_patch > 0.0 ? avg_dense / avg_patch : 0.0
    };
}

struct MutableLowRankRow {
    std::string dataset;
    std::string mode;
    uint32_t steps;
    uint32_t mutated_entries_per_step;
    uint64_t patches;
    uint64_t collinear_merges;
    uint32_t post_write_hits;
    double patched_post_write_gemm_ms;
    double cold_reprepare_gemm_ms;
    double dense_post_write_gemm_ms;
    double post_write_speedup_vs_cold;
    double post_write_speedup_vs_dense;
};

Dataset make_lora_r4_mutable(uint32_t rows, uint32_t cols, uint32_t seed) {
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
    // 0.3% bounded outliers in [-60, 60] so dense rank-1 updates remain strictly within int8 [-128, 127].
    const uint32_t outliers = uint32_t(size_t(rows) * cols * 3 / 1000);
    for (uint32_t i = 0; i < outliers; ++i) {
        const size_t idx = rng() % (rows * cols);
        const int val = int(rng() % 121) - 60;
        d[idx] = uint8_t(int8_t(val));
    }
    return {"nn_lora_r4_mutable", rows, cols, std::move(d)};
}

MutableLowRankRow bench_mutable_lowrank_explicit(const Dataset& ds, uint32_t k_cols, uint32_t steps) {
    const size_t nbytes = ds.bytes.size();
    std::mt19937 rng(83001u);

    // Fixed u across steps 1..steps so steps 2..steps exercise H10a collinear factor merging;
    // all entries of u and v are non-zero so 100% of matrix entries mutate per step.
    std::vector<int32_t> delta_u(ds.rows);
    for (uint32_t r = 0; r < ds.rows; ++r) {
        delta_u[r] = (rng() % 2 == 0) ? 1 : -1;
    }
    std::vector<std::vector<int32_t>> delta_vs(steps, std::vector<int32_t>(ds.cols));
    std::vector<std::vector<uint8_t>> expected_versions(steps + 1);
    expected_versions[0] = ds.bytes;
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t c = 0; c < ds.cols; ++c) {
            const int mag = 1 + int(rng() % 2);
            delta_vs[s][c] = (rng() % 2 == 0) ? mag : -mag;
        }
        auto next = expected_versions[s];
        for (uint32_t r = 0; r < ds.rows; ++r) {
            for (uint32_t c = 0; c < ds.cols; ++c) {
                const int val = int(static_cast<int8_t>(next[size_t(r) * ds.cols + c])) +
                                int(delta_u[r] * delta_vs[s][c]);
                next[size_t(r) * ds.cols + c] = uint8_t(int8_t(val));
            }
        }
        expected_versions[s + 1] = std::move(next);
    }

    std::vector<std::vector<uint8_t>> xs(steps + 1, std::vector<uint8_t>(size_t(ds.cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    // 1. H10a explicit write_lowrank_delta path
    nse::StorageService store_lr(opt);
    auto cap_lr = store_lr.create_bytes(expected_versions[0], ds.rows, ds.cols, 1);
    (void)run_job(store_lr.submit_gemm(cap_lr, 1, xs[0], k_cols));

    uint32_t post_write_hits = 0;
    double patched_gemm_ms = 0.0;
    std::vector<std::vector<int64_t>> patch_outputs;
    patch_outputs.reserve(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        cap_lr = store_lr.write_lowrank_delta(cap_lr, 1, 1, delta_u.data(), delta_vs[s].data());
        auto t0 = Clock::now();
        auto js = store_lr.submit_gemm(cap_lr, 1, xs[s + 1], k_cols);
        auto ys = run_job(js);
        patched_gemm_ms += ms_since(t0);
        if (js->reused_preparation()) ++post_write_hits;
        patch_outputs.push_back(std::move(ys));
    }
    const auto st = store_lr.structured_stats();

    // 2. Cold re-prepare baseline
    nse::StorageOptions no_cache_opt = opt;
    no_cache_opt.max_prepared_cache_bytes = 0;
    nse::StorageService store_cold(no_cache_opt);
    auto cap_cold = store_cold.create_bytes(expected_versions[0], ds.rows, ds.cols, 1);
    double cold_gemm_ms = 0.0;
    for (uint32_t s = 0; s < steps; ++s) {
        cap_cold = store_cold.write(cap_cold, 1, 0, expected_versions[s + 1]);
        auto t0 = Clock::now();
        auto js = store_cold.submit_gemm(cap_cold, 1, xs[s + 1], k_cols);
        auto ys = run_job(js);
        cold_gemm_ms += ms_since(t0);
        if (ys != patch_outputs[s]) {
            throw std::runtime_error("H10a explicit lowrank parity mismatch vs cold");
        }
    }

    // 3. Dense-only baseline
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;
    nse::StorageService store_dense(opt);
    auto cap_dense = store_dense.create_bytes(expected_versions[0], ds.rows, ds.cols, 1);
    double dense_gemm_ms = 0.0;
    for (uint32_t s = 0; s < steps; ++s) {
        cap_dense = store_dense.write(cap_dense, 1, 0, expected_versions[s + 1]);
        auto t0 = Clock::now();
        auto js = store_dense.submit_gemm(cap_dense, 1, xs[s + 1], k_cols, dense_opt);
        auto ys = run_job(js);
        dense_gemm_ms += ms_since(t0);
        if (ys != patch_outputs[s]) {
            throw std::runtime_error("H10a explicit lowrank parity mismatch vs dense");
        }
    }

    const double avg_patch = patched_gemm_ms / double(steps);
    const double avg_cold = cold_gemm_ms / double(steps);
    const double avg_dense = dense_gemm_ms / double(steps);
    return {
        ds.name, "write_lowrank_delta", steps, uint32_t(nbytes),
        st.lowrank_factor_patches, st.lowrank_collinear_merges, post_write_hits,
        avg_patch, avg_cold, avg_dense,
        avg_patch > 0.0 ? avg_cold / avg_patch : 0.0,
        avg_patch > 0.0 ? avg_dense / avg_patch : 0.0
    };
}

MutableLowRankRow bench_mutable_lowrank_auto_write(const Dataset& ds, uint32_t k_cols, uint32_t steps) {
    const size_t nbytes = ds.bytes.size();
    std::mt19937 rng(85001u);

    std::vector<std::vector<uint8_t>> versions(steps + 1);
    versions[0] = ds.bytes;
    for (uint32_t s = 0; s < steps; ++s) {
        std::vector<int32_t> du(ds.rows), dv(ds.cols);
        for (uint32_t r = 0; r < ds.rows; ++r) du[r] = (rng() % 2 == 0) ? 1 : -1;
        for (uint32_t c = 0; c < ds.cols; ++c) {
            const int mag = 1 + int(rng() % 2);
            dv[c] = (rng() % 2 == 0) ? mag : -mag;
        }
        auto next = versions[s];
        for (uint32_t r = 0; r < ds.rows; ++r) {
            for (uint32_t c = 0; c < ds.cols; ++c) {
                const int val = int(static_cast<int8_t>(next[size_t(r) * ds.cols + c])) +
                                int(du[r] * dv[c]);
                next[size_t(r) * ds.cols + c] = uint8_t(int8_t(val));
            }
        }
        // Add 32 sparse outlier tweaks on top of the 100%-dense rank-1 update.
        for (uint32_t o = 0; o < 32; ++o) {
            const size_t idx = rng() % nbytes;
            int val = int(static_cast<int8_t>(next[idx])) + ((o % 2 == 0) ? 5 : -5);
            if (val > 120) val = 120;
            if (val < -120) val = -120;
            next[idx] = uint8_t(int8_t(val));
        }
        versions[s + 1] = std::move(next);
    }

    std::vector<std::vector<uint8_t>> xs(steps + 1, std::vector<uint8_t>(size_t(ds.cols) * k_cols));
    for (auto& x : xs) for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    // 1. Plain write() with H10a automatic dense low-rank delta detection
    nse::StorageService store_auto(opt);
    auto cap_auto = store_auto.create_bytes(versions[0], ds.rows, ds.cols, 1);
    (void)run_job(store_auto.submit_gemm(cap_auto, 1, xs[0], k_cols));

    uint32_t post_write_hits = 0;
    double patched_gemm_ms = 0.0;
    std::vector<std::vector<int64_t>> patch_outputs;
    patch_outputs.reserve(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        cap_auto = store_auto.write(cap_auto, 1, 0, versions[s + 1]);
        auto t0 = Clock::now();
        auto js = store_auto.submit_gemm(cap_auto, 1, xs[s + 1], k_cols);
        auto ys = run_job(js);
        patched_gemm_ms += ms_since(t0);
        if (js->reused_preparation()) ++post_write_hits;
        patch_outputs.push_back(std::move(ys));
    }
    const auto st = store_auto.structured_stats();

    // 2. Cold re-prepare baseline
    nse::StorageOptions no_cache_opt = opt;
    no_cache_opt.max_prepared_cache_bytes = 0;
    nse::StorageService store_cold(no_cache_opt);
    auto cap_cold = store_cold.create_bytes(versions[0], ds.rows, ds.cols, 1);
    double cold_gemm_ms = 0.0;
    for (uint32_t s = 0; s < steps; ++s) {
        cap_cold = store_cold.write(cap_cold, 1, 0, versions[s + 1]);
        auto t0 = Clock::now();
        auto js = store_cold.submit_gemm(cap_cold, 1, xs[s + 1], k_cols);
        auto ys = run_job(js);
        cold_gemm_ms += ms_since(t0);
        if (ys != patch_outputs[s]) {
            throw std::runtime_error("H10a auto-write lowrank parity mismatch vs cold");
        }
    }

    // 3. Dense-only baseline
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;
    nse::StorageService store_dense(opt);
    auto cap_dense = store_dense.create_bytes(versions[0], ds.rows, ds.cols, 1);
    double dense_gemm_ms = 0.0;
    for (uint32_t s = 0; s < steps; ++s) {
        cap_dense = store_dense.write(cap_dense, 1, 0, versions[s + 1]);
        auto t0 = Clock::now();
        auto js = store_dense.submit_gemm(cap_dense, 1, xs[s + 1], k_cols, dense_opt);
        auto ys = run_job(js);
        dense_gemm_ms += ms_since(t0);
        if (ys != patch_outputs[s]) {
            throw std::runtime_error("H10a auto-write lowrank parity mismatch vs dense");
        }
    }

    const double avg_patch = patched_gemm_ms / double(steps);
    const double avg_cold = cold_gemm_ms / double(steps);
    const double avg_dense = dense_gemm_ms / double(steps);
    return {
        ds.name, "plain_write_auto_lowrank", steps, uint32_t(nbytes),
        st.auto_dense_lowrank_patches, st.lowrank_collinear_merges, post_write_hits,
        avg_patch, avg_cold, avg_dense,
        avg_patch > 0.0 ? avg_cold / avg_patch : 0.0,
        avg_patch > 0.0 ? avg_dense / avg_patch : 0.0
    };
}


struct SidecarRestartResult {
    uint32_t layers;
    size_t saved_plans;
    size_t loaded_plans;
    uint32_t first_call_hits;
    double sidecar_restart_ms;
    double cold_restart_ms;
    double speedup_vs_cold_restart;
};

SidecarRestartResult bench_sidecar_restart(const std::vector<Dataset>& layers, uint32_t k_cols) {
    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    std::mt19937 rng(91001u);
    std::vector<uint8_t> x(size_t(layers[0].cols) * k_cols);
    for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    const std::string sidecar_path = "/tmp/nse_h11_bench_sidecar.nses";

    // 1. Warm service & save sidecar
    nse::StorageService store_warm(opt);
    std::vector<nse::StorageCapability> warm_caps;
    std::vector<std::vector<int64_t>> ref_outputs;
    for (const auto& ds : layers) {
        auto cap = store_warm.create_bytes(ds.bytes, ds.rows, ds.cols, 1);
        warm_caps.push_back(cap);
        ref_outputs.push_back(run_job(store_warm.submit_gemm(cap, 1, x, k_cols)));
    }
    const size_t saved = store_warm.save_plan_cache(sidecar_path);

    // 2. Restarted service WITH sidecar
    nse::StorageService store_restarted(opt);
    std::vector<nse::StorageCapability> restart_caps;
    for (const auto& ds : layers) {
        restart_caps.push_back(store_restarted.create_bytes(ds.bytes, ds.rows, ds.cols, 1));
    }
    auto t0 = Clock::now();
    const size_t loaded = store_restarted.load_plan_cache(sidecar_path);
    uint32_t hits = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto job = store_restarted.submit_gemm(restart_caps[i], 1, x, k_cols);
        auto y = run_job(job);
        if (job->reused_preparation()) ++hits;
        if (y != ref_outputs[i]) {
            throw std::runtime_error("H11a sidecar restart parity mismatch");
        }
    }
    const double sidecar_ms = ms_since(t0);
    std::remove(sidecar_path.c_str());

    // 3. Restarted service WITHOUT sidecar (cold restart)
    nse::StorageService store_cold(opt);
    std::vector<nse::StorageCapability> cold_caps;
    for (const auto& ds : layers) {
        cold_caps.push_back(store_cold.create_bytes(ds.bytes, ds.rows, ds.cols, 1));
    }
    auto t1 = Clock::now();
    for (size_t i = 0; i < layers.size(); ++i) {
        auto y = run_job(store_cold.submit_gemm(cold_caps[i], 1, x, k_cols));
        if (y != ref_outputs[i]) {
            throw std::runtime_error("H11a cold restart parity mismatch");
        }
    }
    const double cold_ms = ms_since(t1);

    return {
        uint32_t(layers.size()), saved, loaded, hits,
        sidecar_ms, cold_ms, sidecar_ms > 0.0 ? cold_ms / sidecar_ms : 0.0
    };
}

struct QkvMultiGemmResult {
    uint32_t projections;
    uint32_t iters;
    uint32_t hot_cache_hits;
    double multi_gemm_hot_ms;
    double separate_submit_hot_ms;
    double dense_hot_ms;
    double speedup_vs_separate;
    double speedup_vs_dense;
};

QkvMultiGemmResult bench_qkv_multi_gemm(const std::vector<Dataset>& projs, uint32_t k_cols, uint32_t iters) {
    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    std::mt19937 rng(92001u);
    std::vector<uint8_t> x(size_t(projs[0].cols) * k_cols);
    for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    nse::StorageService store(opt);
    std::vector<nse::StorageCapability> caps;
    for (const auto& ds : projs) {
        caps.push_back(store.create_bytes(ds.bytes, ds.rows, ds.cols, 1));
    }
    // Warm all 3 projections
    auto warm_res = store.execute_multi_gemm(caps, 1, x, k_cols);

    // 1. Hot execute_multi_gemm
    uint32_t last_hits = 0;
    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        auto res = store.execute_multi_gemm(caps, 1, x, k_cols);
        last_hits = res.cache_hits;
        if (i == 0 && res.outputs != warm_res.outputs) {
            throw std::runtime_error("H11a multi_gemm hot parity mismatch");
        }
    }
    const double multi_ms = ms_since(t0) / double(iters);

    // 2. Hot 3x separate submit_gemm
    auto t1 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        for (size_t p = 0; p < caps.size(); ++p) {
            auto y = run_job(store.submit_gemm(caps[p], 1, x, k_cols));
            if (i == 0 && y != warm_res.outputs[p]) {
                throw std::runtime_error("H11a multi_gemm vs separate parity mismatch");
            }
        }
    }
    const double sep_ms = ms_since(t1) / double(iters);

    // 3. Hot 3x Dense baseline
    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;
    nse::StorageService store_dense(opt);
    std::vector<nse::StorageCapability> dense_caps;
    for (const auto& ds : projs) {
        dense_caps.push_back(store_dense.create_bytes(ds.bytes, ds.rows, ds.cols, 1));
    }
    for (size_t p = 0; p < dense_caps.size(); ++p) {
        (void)run_job(store_dense.submit_gemm(dense_caps[p], 1, x, k_cols, dense_opt));
    }
    auto t2 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        for (size_t p = 0; p < dense_caps.size(); ++p) {
            auto y = run_job(store_dense.submit_gemm(dense_caps[p], 1, x, k_cols, dense_opt));
            if (i == 0 && y != warm_res.outputs[p]) {
                throw std::runtime_error("H11a multi_gemm vs dense parity mismatch");
            }
        }
    }
    const double dense_ms = ms_since(t2) / double(iters);

    return {
        uint32_t(projs.size()), iters, last_hits,
        multi_ms, sep_ms, dense_ms,
        multi_ms > 0.0 ? sep_ms / multi_ms : 0.0,
        multi_ms > 0.0 ? dense_ms / multi_ms : 0.0
    };
}


struct FusedMlpBenchResult {
    std::string route_w1;
    std::string route_w2;
    uint32_t iters;
    uint32_t hot_cache_hits;
    double fused_mlp_hot_ms;
    double dense_mlp_hot_ms;
    double speedup_vs_dense;
};

FusedMlpBenchResult bench_fused_mlp_2layer(const Dataset& w1, const Dataset& w2, uint32_t k_cols, uint32_t iters) {
    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    std::mt19937 rng(93001u);
    std::vector<uint8_t> x(size_t(w1.cols) * k_cols);
    for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    nse::StorageService store(opt);
    auto cap_w1 = store.create_bytes(w1.bytes, w1.rows, w1.cols, 1);
    auto cap_w2 = store.create_bytes(w2.bytes, w2.rows, w2.cols, 1);
    auto warm = store.execute_fused_mlp(cap_w1, cap_w2, 1, x, k_cols, 4, true);

    uint32_t last_hits = 0;
    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        auto res = store.execute_fused_mlp(cap_w1, cap_w2, 1, x, k_cols, 4, true);
        last_hits = res.cache_hits;
        if (i == 0 && res.output != warm.output) {
            throw std::runtime_error("H12a fused_mlp hot parity mismatch");
        }
    }
    const double fused_ms = ms_since(t0) / double(iters);

    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;

    nse::StorageService store_dense(opt);
    auto dcap_w1 = store_dense.create_bytes(w1.bytes, w1.rows, w1.cols, 1);
    auto dcap_w2 = store_dense.create_bytes(w2.bytes, w2.rows, w2.cols, 1);
    auto dwarm = store_dense.execute_fused_mlp(dcap_w1, dcap_w2, 1, x, k_cols, 4, true, dense_opt);
    if (dwarm.output != warm.output) {
        throw std::runtime_error("H12a fused_mlp vs dense parity mismatch");
    }
    auto t1 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        auto res = store_dense.execute_fused_mlp(dcap_w1, dcap_w2, 1, x, k_cols, 4, true, dense_opt);
        if (i == 0 && res.output != warm.output) {
            throw std::runtime_error("H12a fused_mlp dense iter parity mismatch");
        }
    }
    const double dense_ms = ms_since(t1) / double(iters);

    return {
        route_name(warm.route_w1), route_name(warm.route_w2), iters, last_hits,
        fused_ms, dense_ms, fused_ms > 0.0 ? dense_ms / fused_ms : 0.0
    };
}

struct SharedVxBenchResult {
    uint32_t projections;
    uint32_t iters;
    uint32_t shared_vx_hits;
    double multi_gemm_hot_ms;
    double dense_hot_ms;
    double speedup_vs_dense;
};

SharedVxBenchResult bench_shared_vx_multi_gemm(uint32_t rows, uint32_t cols, uint32_t k_cols, uint32_t iters) {
    // 3 ExactLowRank handles sharing the exact same rank-4 right basis V (distinct U, distinct sparse residuals)
    std::mt19937 rng(94001u);
    const uint32_t rank = 4;
    std::vector<int32_t> shared_v(size_t(rank) * cols, 0);
    for (auto& e : shared_v) e = int32_t(int(rng() % 5) - 2);
    // Strong orthogonal pivots on first `rank` columns so all 3 skeletons lock onto the exact same V basis
    for (uint32_t r = 0; r < rank; ++r) {
        for (uint32_t c = 0; c < rank; ++c) {
            shared_v[size_t(r) * cols + c] = (r == c) ? int32_t(5 + r) : 0;
        }
    }

    std::vector<std::vector<uint8_t>> mats(3, std::vector<uint8_t>(size_t(rows) * cols));
    for (size_t p = 0; p < 3; ++p) {
        std::vector<int32_t> u(size_t(rows) * rank, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < rank; ++c) {
                if (r < rank) {
                    u[size_t(r) * rank + c] = (r == c) ? 10 : 0;
                } else {
                    u[size_t(r) * rank + c] = int32_t(int(rng() % 5) - 2);
                }
            }
        }
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                int32_t acc = 0;
                for (uint32_t k = 0; k < rank; ++k) acc += u[size_t(r) * rank + k] * shared_v[size_t(k) * cols + c];
                acc = std::clamp<int32_t>(acc, -128, 127);
                mats[p][size_t(r) * cols + c] = uint8_t(int8_t(acc));
            }
        }
        // Distinct sparse residuals on rows >= rank so each handle is unique while preserving shared V
        for (uint32_t t = 0; t < 24; ++t) {
            const uint32_t r = rank + ((t * 7 + uint32_t(p) * 13) % (rows - rank));
            const uint32_t c = (t * 11 + uint32_t(p) * 17) % cols;
            const int32_t cur = int32_t(int8_t(mats[p][size_t(r) * cols + c]));
            const int32_t delta = (t % 2 == 0) ? 9 : -9;
            mats[p][size_t(r) * cols + c] = uint8_t(int8_t(std::clamp<int32_t>(cur + delta, -128, 127)));
        }
    }

    std::vector<uint8_t> x(size_t(cols) * k_cols);
    for (auto& b : x) b = uint8_t(rng() & 0xFFu);

    nse::StorageOptions opt;
    opt.arena_bytes = 16ull << 20;
    opt.max_logical_bytes = 16ull << 20;
    opt.max_prepared_cache_bytes = 16ull << 20;

    nse::StorageService store(opt);
    std::vector<nse::StorageCapability> caps;
    // Start 3 handles from the same ExactLowRank base, warm plans, then apply distinct sparse residuals
    // to handles 1 and 2 via H9a incremental patching (preserves shared V basis while making all 3 handles distinct).
    for (size_t p = 0; p < 3; ++p) caps.push_back(store.create_bytes(mats[0], rows, cols, 1));
    (void)store.execute_multi_gemm(caps, 1, x, k_cols);
    for (size_t p = 1; p < 3; ++p) {
        std::vector<uint8_t> patched = mats[0];
        for (uint32_t t = 0; t < 24; ++t) {
            const uint32_t r = rank + ((t * 7 + uint32_t(p) * 13) % (rows - rank));
            const uint32_t c = (t * 11 + uint32_t(p) * 17) % cols;
            const int32_t cur = int32_t(int8_t(patched[size_t(r) * cols + c]));
            const int32_t delta = (t % 2 == 0) ? 9 : -9;
            patched[size_t(r) * cols + c] = uint8_t(int8_t(std::clamp<int32_t>(cur + delta, -128, 127)));
        }
        mats[p] = patched;
        caps[p] = store.write(caps[p], 1, 0, mats[p]);
    }
    auto warm = store.execute_multi_gemm(caps, 1, x, k_cols);
    if (warm.shared_vx_hits != 2u) {
        throw std::runtime_error("H12a shared_vx benchmark expected 2/2 shared_vx_hits, got " +
                                 std::to_string(warm.shared_vx_hits));
    }

    uint32_t vx_hits = 0;
    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        auto res = store.execute_multi_gemm(caps, 1, x, k_cols);
        vx_hits = res.shared_vx_hits;
        if (i == 0 && res.outputs != warm.outputs) {
            throw std::runtime_error("H12a shared_vx hot parity mismatch");
        }
    }
    const double multi_ms = ms_since(t0) / double(iters);

    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;

    nse::StorageService store_dense(opt);
    std::vector<nse::StorageCapability> dcaps;
    for (size_t p = 0; p < 3; ++p) dcaps.push_back(store_dense.create_bytes(mats[p], rows, cols, 1));
    auto dwarm = store_dense.execute_multi_gemm(dcaps, 1, x, k_cols, dense_opt);
    if (dwarm.outputs != warm.outputs) {
        throw std::runtime_error("H12a shared_vx vs dense parity mismatch");
    }
    auto t1 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        (void)store_dense.execute_multi_gemm(dcaps, 1, x, k_cols, dense_opt);
    }
    const double dense_ms = ms_since(t1) / double(iters);

    return {3, iters, vx_hits, multi_ms, dense_ms, multi_ms > 0.0 ? dense_ms / multi_ms : 0.0};
}

} // namespace


struct KvCacheBenchResult {
    uint32_t max_seq_len = 0;
    uint32_t prefill_seq = 0;
    uint32_t streamed_tokens = 0;
    uint32_t d_head = 0;
    uint32_t q_tokens = 0;
    uint32_t iters = 0;
    std::string route_k;
    std::string route_v;
    uint32_t stream_patches_k = 0;
    uint32_t stream_patches_v = 0;
    uint32_t stream_hot_hits = 0;
    double compressed_attend_hot_ms = 0.0;
    double dense_attend_hot_ms = 0.0;
    double speedup_vs_dense = 0.0;
};

KvCacheBenchResult bench_compressed_kv_attention(uint32_t max_seq_len, uint32_t prefill_seq,
                                                 uint32_t stream_tokens, uint32_t d_head,
                                                 uint32_t q_tokens, uint32_t iters) {
    std::mt19937 rng(95001u);
    const uint32_t rank = 2;
    std::vector<int32_t> u_k(size_t(prefill_seq) * rank);
    std::vector<int32_t> v_k(size_t(rank) * d_head);
    for (auto& e : u_k) e = int32_t(int(rng() % 5) - 2);
    for (auto& e : v_k) e = int32_t(int(rng() % 5) - 2);
    for (uint32_t r = 0; r < rank; ++r) {
        u_k[size_t(r) * rank + r] = 8;
        v_k[size_t(r) * d_head + r] = 6 + int32_t(r);
    }
    std::vector<uint8_t> k_prefill(size_t(prefill_seq) * d_head, 0);
    for (uint32_t s = 0; s < prefill_seq; ++s) {
        for (uint32_t d = 0; d < d_head; ++d) {
            int32_t acc = 0;
            for (uint32_t r = 0; r < rank; ++r) acc += u_k[size_t(s) * rank + r] * v_k[size_t(r) * d_head + d];
            k_prefill[size_t(s) * d_head + d] = uint8_t(int8_t(std::clamp<int32_t>(acc, -128, 127)));
        }
    }
    std::vector<uint8_t> v_prefill(size_t(prefill_seq) * d_head, 0);
    for (uint32_t s = 0; s < prefill_seq; ++s) {
        for (uint32_t d = 0; d < d_head; ++d) {
            if ((rng() % 100u) < 4u) {
                int32_t val = int32_t(int(rng() % 17) - 8);
                if (val == 0) val = 3;
                v_prefill[size_t(s) * d_head + d] = uint8_t(int8_t(val));
            }
        }
    }
    std::vector<uint8_t> q_t(size_t(d_head) * q_tokens, 0);
    for (auto& b : q_t) b = uint8_t(int8_t(int(rng() % 9) - 4));

    nse::StorageOptions sopt;
    sopt.arena_bytes = 16ull << 20;
    sopt.max_logical_bytes = 16ull << 20;
    sopt.max_prepared_cache_bytes = 16ull << 20;

    nse::StorageService store(sopt);
    nse::KvCacheConfig cfg;
    cfg.max_seq_len = max_seq_len;
    cfg.d_head = d_head;
    cfg.caller_asid = 1;
    nse::CompressedKvCache kv(store, cfg);
    kv.prefill(k_prefill, v_prefill, prefill_seq);

    nse::KvAttentionConfig acfg;
    acfg.causal = false;
    acfg.apply_relu = true;
    acfg.shift_right = 6;
    acfg.top_k = 16;

    (void)kv.attend(q_t, q_tokens, acfg);

    std::vector<uint8_t> all_k = k_prefill;
    std::vector<uint8_t> all_v = v_prefill;
    uint32_t patches_k = 0, patches_v = 0, stream_hits = 0;
    for (uint32_t step = 0; step < stream_tokens; ++step) {
        std::vector<uint8_t> nk(d_head, 0), nv(d_head, 0);
        for (uint32_t d = 0; d < d_head; ++d) {
            int32_t acc = int32_t(int(rng() % 3) - 1) * v_k[d] + int32_t(int(rng() % 3) - 1) * v_k[d_head + d];
            nk[d] = uint8_t(int8_t(std::clamp<int32_t>(acc, -128, 127)));
            if ((rng() % 100u) < 4u) nv[d] = uint8_t(int8_t(int(rng() % 9) - 4));
        }
        auto ast = kv.append_tokens(nk, nv, 1);
        patches_k += ast.incremental_patches_k;
        patches_v += ast.incremental_patches_v;
        all_k.insert(all_k.end(), nk.begin(), nk.end());
        all_v.insert(all_v.end(), nv.begin(), nv.end());
        auto ares = kv.attend(q_t, q_tokens, acfg);
        if (ares.k_cache_hit) ++stream_hits;
        if (ares.v_cache_hit) ++stream_hits;
    }

    auto ref = nse::dense_kv_attention_reference(all_k, all_v, prefill_seq + stream_tokens, d_head, q_t, q_tokens, acfg);
    auto post = kv.attend(q_t, q_tokens, acfg);
    if (post.scores_i64 != ref.scores_i64 || post.context_i64 != ref.context_i64) {
        throw std::runtime_error("H13a compressed KV attention parity mismatch");
    }

    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        auto r = kv.attend(q_t, q_tokens, acfg);
        if (i == 0 && r.context_i64 != ref.context_i64) {
            throw std::runtime_error("H13a hot KV attention parity mismatch");
        }
    }
    const double comp_ms = ms_since(t0) / double(iters);

    nse::StorageService store_dense(sopt);
    nse::KvCacheConfig dcfg = cfg;
    dcfg.dispatch_opts.allow_lowrank = false;
    dcfg.dispatch_opts.allow_sparse = false;
    dcfg.dispatch_opts.allow_byte_plane = false;
    dcfg.dispatch_opts.allow_direct = false;
    dcfg.dispatch_opts.allow_dictionary = false;
    nse::CompressedKvCache kv_dense(store_dense, dcfg);
    kv_dense.prefill(all_k, all_v, prefill_seq + stream_tokens);
    auto dwarm = kv_dense.attend(q_t, q_tokens, acfg);
    if (dwarm.context_i64 != ref.context_i64) {
        throw std::runtime_error("H13a dense KV baseline parity mismatch");
    }
    auto t1 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        (void)kv_dense.attend(q_t, q_tokens, acfg);
    }
    const double dense_ms = ms_since(t1) / double(iters);

    KvCacheBenchResult out;
    out.max_seq_len = max_seq_len;
    out.prefill_seq = prefill_seq;
    out.streamed_tokens = stream_tokens;
    out.d_head = d_head;
    out.q_tokens = q_tokens;
    out.iters = iters;
    out.route_k = nse::structured_route_name(post.route_k);
    out.route_v = nse::structured_route_name(post.route_v);
    out.stream_patches_k = patches_k;
    out.stream_patches_v = patches_v;
    out.stream_hot_hits = stream_hits;
    out.compressed_attend_hot_ms = comp_ms;
    out.dense_attend_hot_ms = dense_ms;
    out.speedup_vs_dense = (comp_ms > 0.0) ? (dense_ms / comp_ms) : 0.0;
    return out;
}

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

    // H9a incremental sparse-delta plan patching benchmark (4 periodic 0.5% sparse writes = 328 entries/write)
    const std::vector<MutablePatchRow> mutable_rows = {
        bench_mutable_sparse_update(datasets[3], k_cols, 4, 328), // nn_lora_r4_out3_heldout (ExactLowRank)
        bench_mutable_sparse_update(datasets[4], k_cols, 4, 328), // nn_pruned_98_heldout (SparseCSR)
    };

    // H10a online low-rank update benchmark (4 x 100%-mutated rank-1 LoRA steps)
    const Dataset lora_mutable = make_lora_r4_mutable(256, 256, 7099);
    const std::vector<MutableLowRankRow> lowrank_mutable_rows = {
        bench_mutable_lowrank_explicit(lora_mutable, k_cols, 4),
        bench_mutable_lowrank_auto_write(lora_mutable, k_cols, 4),
    };

    // H11a persistent sidecar restart & QKV shared-input execute_multi_gemm benchmarks
    const auto sidecar_res = bench_sidecar_restart(interleaved_layers, k_cols);
    const std::vector<Dataset> qkv_projs = {datasets[3], datasets[4], datasets[0]}; // ExactLowRank, SparseCSR, BytePlane
    const auto qkv_res = bench_qkv_multi_gemm(qkv_projs, k_cols, hot_iters);

    // H12a 2-layer fused MLP & shared-basis V*X multi-GEMM benchmarks
    const auto mlp_res = bench_fused_mlp_2layer(datasets[3], datasets[4], k_cols, hot_iters);
    const auto svx_res = bench_shared_vx_multi_gemm(256, 256, k_cols, hot_iters);
    const auto kv_res = bench_compressed_kv_attention(256, 128, 8, 64, k_cols, hot_iters);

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
                  << "  \"mutable_sparse_updates\": [\n";
        for (size_t i = 0; i < mutable_rows.size(); ++i) {
            const auto& m = mutable_rows[i];
            std::cout << std::fixed << std::setprecision(4)
                      << "    {\"dataset\": \"" << m.dataset << "\", \"route\": \"" << m.route
                      << "\", \"mutations\": " << m.mutations
                      << ", \"mutated_entries_per_write\": " << m.mutated_entries_per_write
                      << ", \"incremental_patches\": " << m.incremental_patches
                      << ", \"post_write_hits\": " << m.post_write_hits
                      << ", \"patched_post_write_gemm_ms\": " << m.patched_post_write_gemm_ms
                      << ", \"cold_reprepare_gemm_ms\": " << m.cold_reprepare_gemm_ms
                      << ", \"dense_post_write_gemm_ms\": " << m.dense_post_write_gemm_ms
                      << ", \"post_write_speedup_vs_cold\": " << m.post_write_speedup_vs_cold
                      << ", \"post_write_speedup_vs_dense\": " << m.post_write_speedup_vs_dense << "}"
                      << (i + 1 < mutable_rows.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n  \"mutable_lowrank_updates\": [\n";
        for (size_t i = 0; i < lowrank_mutable_rows.size(); ++i) {
            const auto& m = lowrank_mutable_rows[i];
            std::cout << std::fixed << std::setprecision(4)
                      << "    {\"dataset\": \"" << m.dataset << "\", \"mode\": \"" << m.mode
                      << "\", \"steps\": " << m.steps
                      << ", \"mutated_entries_per_step\": " << m.mutated_entries_per_step
                      << ", \"patches\": " << m.patches
                      << ", \"collinear_merges\": " << m.collinear_merges
                      << ", \"post_write_hits\": " << m.post_write_hits
                      << ", \"patched_post_write_gemm_ms\": " << m.patched_post_write_gemm_ms
                      << ", \"cold_reprepare_gemm_ms\": " << m.cold_reprepare_gemm_ms
                      << ", \"dense_post_write_gemm_ms\": " << m.dense_post_write_gemm_ms
                      << ", \"post_write_speedup_vs_cold\": " << m.post_write_speedup_vs_cold
                      << ", \"post_write_speedup_vs_dense\": " << m.post_write_speedup_vs_dense << "}"
                      << (i + 1 < lowrank_mutable_rows.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n  \"sidecar_restart\": {\n"
                  << "    \"layers\": " << sidecar_res.layers << ",\n"
                  << "    \"saved_plans\": " << sidecar_res.saved_plans << ",\n"
                  << "    \"loaded_plans\": " << sidecar_res.loaded_plans << ",\n"
                  << "    \"first_call_hits\": " << sidecar_res.first_call_hits << ",\n"
                  << std::fixed << std::setprecision(4)
                  << "    \"sidecar_restart_ms\": " << sidecar_res.sidecar_restart_ms << ",\n"
                  << "    \"cold_restart_ms\": " << sidecar_res.cold_restart_ms << ",\n"
                  << "    \"speedup_vs_cold_restart\": " << sidecar_res.speedup_vs_cold_restart << "\n"
                  << "  },\n  \"qkv_multi_gemm\": {\n"
                  << "    \"projections\": " << qkv_res.projections << ",\n"
                  << "    \"iters\": " << qkv_res.iters << ",\n"
                  << "    \"hot_cache_hits\": " << qkv_res.hot_cache_hits << ",\n"
                  << "    \"multi_gemm_hot_ms\": " << qkv_res.multi_gemm_hot_ms << ",\n"
                  << "    \"separate_submit_hot_ms\": " << qkv_res.separate_submit_hot_ms << ",\n"
                  << "    \"dense_hot_ms\": " << qkv_res.dense_hot_ms << ",\n"
                  << "    \"speedup_vs_separate\": " << qkv_res.speedup_vs_separate << ",\n"
                  << "    \"speedup_vs_dense\": " << qkv_res.speedup_vs_dense << "\n"
                  << "  },\n  \"fused_mlp_2layer\": {\n"
                  << "    \"route_w1\": \"" << mlp_res.route_w1 << "\",\n"
                  << "    \"route_w2\": \"" << mlp_res.route_w2 << "\",\n"
                  << "    \"iters\": " << mlp_res.iters << ",\n"
                  << "    \"hot_cache_hits\": " << mlp_res.hot_cache_hits << ",\n"
                  << "    \"fused_mlp_hot_ms\": " << mlp_res.fused_mlp_hot_ms << ",\n"
                  << "    \"dense_mlp_hot_ms\": " << mlp_res.dense_mlp_hot_ms << ",\n"
                  << "    \"speedup_vs_dense\": " << mlp_res.speedup_vs_dense << "\n"
                  << "  },\n  \"shared_vx_multi_gemm\": {\n"
                  << "    \"projections\": " << svx_res.projections << ",\n"
                  << "    \"iters\": " << svx_res.iters << ",\n"
                  << "    \"shared_vx_hits\": " << svx_res.shared_vx_hits << ",\n"
                  << "    \"multi_gemm_hot_ms\": " << svx_res.multi_gemm_hot_ms << ",\n"
                  << "    \"dense_hot_ms\": " << svx_res.dense_hot_ms << ",\n"
                  << "    \"speedup_vs_dense\": " << svx_res.speedup_vs_dense << "\n"
                  << "  },\n  \"compressed_kv_attention\": {\n"
                  << "    \"max_seq_len\": " << kv_res.max_seq_len << ",\n"
                  << "    \"prefill_seq\": " << kv_res.prefill_seq << ",\n"
                  << "    \"streamed_tokens\": " << kv_res.streamed_tokens << ",\n"
                  << "    \"d_head\": " << kv_res.d_head << ",\n"
                  << "    \"q_tokens\": " << kv_res.q_tokens << ",\n"
                  << "    \"iters\": " << kv_res.iters << ",\n"
                  << "    \"route_k\": \"" << kv_res.route_k << "\",\n"
                  << "    \"route_v\": \"" << kv_res.route_v << "\",\n"
                  << "    \"stream_patches_k\": " << kv_res.stream_patches_k << ",\n"
                  << "    \"stream_patches_v\": " << kv_res.stream_patches_v << ",\n"
                  << "    \"stream_hot_hits\": " << kv_res.stream_hot_hits << ",\n"
                  << std::fixed << std::setprecision(4)
                  << "    \"compressed_attend_hot_ms\": " << kv_res.compressed_attend_hot_ms << ",\n"
                  << "    \"dense_attend_hot_ms\": " << kv_res.dense_attend_hot_ms << ",\n"
                  << "    \"speedup_vs_dense\": " << kv_res.speedup_vs_dense << "\n"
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

        std::cout << "\nCPU MEASURED H9a Incremental Sparse-Delta Plan Patching (4 x 0.5% sparse writes, K="
                  << k_cols << ")\n";
        for (const auto& m : mutable_rows) {
            std::cout << std::fixed << std::setprecision(4)
                      << "  " << m.dataset << " (" << m.route << "): patches=" << m.incremental_patches
                      << "/" << m.mutations << ", hits=" << m.post_write_hits << "/" << m.mutations
                      << ", patched_gemm=" << m.patched_post_write_gemm_ms << " ms"
                      << " vs cold_reprepare=" << m.cold_reprepare_gemm_ms << " ms"
                      << " (" << std::setprecision(1) << m.post_write_speedup_vs_cold << "x)"
                      << ", vs dense=" << std::setprecision(4) << m.dense_post_write_gemm_ms << " ms"
                      << " (" << std::setprecision(1) << m.post_write_speedup_vs_dense << "x)\n";
        }

        std::cout << "\nCPU MEASURED H10a Online Low-Rank Updates (4 x 100%-mutated rank-1 LoRA steps, K="
                  << k_cols << ")\n";
        for (const auto& m : lowrank_mutable_rows) {
            std::cout << std::fixed << std::setprecision(4)
                      << "  " << m.dataset << " [" << m.mode << "]: patches=" << m.patches
                      << "/" << m.steps << ", collinear_merges=" << m.collinear_merges
                      << ", hits=" << m.post_write_hits << "/" << m.steps
                      << ", patched_gemm=" << m.patched_post_write_gemm_ms << " ms"
                      << " vs cold_reprepare=" << m.cold_reprepare_gemm_ms << " ms"
                      << " (" << std::setprecision(1) << m.post_write_speedup_vs_cold << "x)"
                      << ", vs dense=" << std::setprecision(4) << m.dense_post_write_gemm_ms << " ms"
                      << " (" << std::setprecision(1) << m.post_write_speedup_vs_dense << "x)\n";
        }

        std::cout << "\nCPU MEASURED H11a Persistent Binary Sidecar Restart (" << sidecar_res.layers
                  << " layers, K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(4)
                  << "  saved=" << sidecar_res.saved_plans << ", loaded=" << sidecar_res.loaded_plans
                  << ", first_call_hits=" << sidecar_res.first_call_hits << "/" << sidecar_res.layers
                  << ", sidecar_restart=" << sidecar_res.sidecar_restart_ms << " ms"
                  << " vs cold_restart=" << sidecar_res.cold_restart_ms << " ms ("
                  << std::setprecision(1) << sidecar_res.speedup_vs_cold_restart << "x)\n";

        std::cout << "\nCPU MEASURED H11a Shared-Input QKV execute_multi_gemm (" << qkv_res.projections
                  << " projections, iters=" << qkv_res.iters << ", K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(4)
                  << "  hot_hits=" << qkv_res.hot_cache_hits << "/" << qkv_res.projections
                  << ", multi_gemm=" << qkv_res.multi_gemm_hot_ms << " ms"
                  << " vs 3x_separate=" << qkv_res.separate_submit_hot_ms << " ms ("
                  << std::setprecision(2) << qkv_res.speedup_vs_separate << "x)"
                  << ", vs 3x_dense=" << std::setprecision(4) << qkv_res.dense_hot_ms << " ms ("
                  << std::setprecision(2) << qkv_res.speedup_vs_dense << "x)\n";

        std::cout << "\nCPU MEASURED H12a Zero-Decompression 2-Layer Fused MLP ("
                  << mlp_res.route_w1 << " -> " << mlp_res.route_w2 << ", iters=" << mlp_res.iters
                  << ", K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(4)
                  << "  hot_hits=" << mlp_res.hot_cache_hits << "/2"
                  << ", fused_mlp=" << mlp_res.fused_mlp_hot_ms << " ms"
                  << " vs dense_mlp=" << mlp_res.dense_mlp_hot_ms << " ms ("
                  << std::setprecision(2) << mlp_res.speedup_vs_dense << "x)\n";

        std::cout << "\nCPU MEASURED H12a Shared-Basis V*X Multi-GEMM (" << svx_res.projections
                  << " ExactLowRank projections, iters=" << svx_res.iters << ", K=" << k_cols << ")\n"
                  << std::fixed << std::setprecision(4)
                  << "  shared_vx_hits=" << svx_res.shared_vx_hits << "/" << (svx_res.projections - 1)
                  << ", multi_gemm=" << svx_res.multi_gemm_hot_ms << " ms"
                  << " vs 3x_dense=" << svx_res.dense_hot_ms << " ms ("
                  << std::setprecision(2) << svx_res.speedup_vs_dense << "x)\n";

        std::cout << "\nCPU MEASURED H13a Streaming Compressed KV-Cache Direct Attention ("
                  << kv_res.route_k << " K + " << kv_res.route_v << " V^T, seq="
                  << (kv_res.prefill_seq + kv_res.streamed_tokens) << "/" << kv_res.max_seq_len
                  << ", d=" << kv_res.d_head << ", Q=" << kv_res.q_tokens << ", iters=" << kv_res.iters << ")\n"
                  << std::fixed << std::setprecision(4)
                  << "  stream_patches=" << kv_res.stream_patches_k << "K/" << kv_res.stream_patches_v
                  << "V, stream_hits=" << kv_res.stream_hot_hits << "/" << (kv_res.streamed_tokens * 2)
                  << ", compressed_attend=" << kv_res.compressed_attend_hot_ms << " ms"
                  << " vs dense_attend=" << kv_res.dense_attend_hot_ms << " ms ("
                  << std::setprecision(2) << kv_res.speedup_vs_dense << "x)\n";
    }
    return 0;
}
