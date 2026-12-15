#include "nse/gno_cvas.h"
#include "nse/gno_delta_journal.h"
#include "nse/storage.h"
#include "nse/structured_compute.h"
#include "nse/unified_envelope.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(A[size_t(r) * cols + c]));
            for (uint32_t k = 0; k < K; ++k) {
                Y[size_t(r) * K + k] += a * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

nse::PackedMatrix pack_raw_only(const std::vector<uint8_t>& plain) {
    nse::PackedMatrix pm;
    pm.logical_bytes = plain.size();
    for (uint64_t off = 0; off < plain.size(); off += nse::kGnoPageSize) {
        const uint32_t len = uint32_t(std::min<uint64_t>(nse::kGnoPageSize, plain.size() - off));
        const uint32_t c = nse::crc32(plain.data() + off, len);
        pm.pages.push_back({pm.payload.size(), len, 0u, c, 0u});
        pm.payload.insert(pm.payload.end(), plain.data() + off, plain.data() + off + len);
    }
    return pm;
}

std::vector<uint8_t> make_random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n);
    for (auto& b : out) b = uint8_t(rng() & 0xFFu);
    return out;
}

std::vector<uint8_t> make_fp32_weight_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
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

std::vector<uint8_t> make_bf16_weight_tensor(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 2) {
        out[i] = uint8_t((i >> 4) & 0x0Fu);
        if (i + 1 < out.size()) out[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
    }
    return out;
}

std::vector<uint8_t> make_os_page_table_32bit(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); i += 4) {
        const uint32_t pte_idx = uint32_t(i >> 2);
        out[i + 0] = uint8_t((pte_idx & 0x3Fu) << 2);
        if (i + 1 < out.size()) out[i + 1] = uint8_t(((pte_idx >> 6) & 0x03u) * 0x11u);
        if (i + 2 < out.size()) out[i + 2] = ((rng() % 24) == 0) ? 0x03u : 0x01u;
        if (i + 3 < out.size()) out[i + 3] = ((rng() % 32) == 0) ? 0x83u : 0x80u;
    }
    return out;
}

std::vector<uint8_t> make_blocklz_metadata(uint32_t rows, uint32_t cols) {
    static constexpr const char kPattern[] =
        "struct GnoUnifiedCvasPte { uint64_t extent_id; uint32_t asid; uint32_t flags; };\n";
    const size_t plen = sizeof(kPattern) - 1u;
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = uint8_t(kPattern[i % plen]);
    }
    return out;
}

std::vector<uint8_t> make_bf16_dense_mantissa(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            d[size_t(r) * cols + 2 * e] = uint8_t(1 + (rng() % 250));
            d[size_t(r) * cols + 2 * e + 1] = 0x3Fu;
        }
    }
    return d;
}

std::vector<uint8_t> make_lora_r4_outliers(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint32_t rank = 4;
    std::vector<int8_t> u(size_t(rows) * rank), v(size_t(rank) * cols);
    for (auto& e : u) e = int8_t(int(rng() % 5) - 2);
    for (auto& e : v) e = int8_t(int(rng() % 5) - 2);
    std::vector<uint8_t> d(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            int acc = 0;
            for (uint32_t t = 0; t < rank; ++t) {
                acc += int(u[size_t(r) * rank + t]) * int(v[size_t(t) * cols + c]);
            }
            d[size_t(r) * cols + c] = uint8_t(int8_t(std::clamp(acc, -128, 127)));
        }
    }
    const uint32_t outliers = uint32_t(size_t(rows) * cols * 3 / 1000);
    for (uint32_t i = 0; i < outliers; ++i) {
        d[rng() % d.size()] ^= uint8_t(1 + (rng() % 90));
    }
    return d;
}

std::vector<uint8_t> make_pruned_98(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    const uint32_t nnz = uint32_t(size_t(rows) * cols * 2 / 100);
    for (uint32_t i = 0; i < nnz; ++i) {
        d[rng() % d.size()] = uint8_t(1 + (rng() % 120));
    }
    return d;
}

std::vector<uint8_t> make_bf16_structured(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> d(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < cols / 2; ++e) {
            const bool nz = (rng() % 25) == 0;
            d[size_t(r) * cols + 2 * e] = nz ? uint8_t(1 + (rng() % 63)) : 0;
            d[size_t(r) * cols + 2 * e + 1] = (rng() % 50 == 0) ? 0x40u : 0x3Fu;
        }
    }
    return d;
}

std::vector<int64_t> run_job(const std::shared_ptr<nse::ComputeJob>& job) {
    job->step();
    job->step();
    job->step();
    if (job->status() != nse::JobStatus::Completed) {
        throw std::runtime_error("ComputeJob failed: " + job->error());
    }
    return job->result();
}

struct MemoryRow {
    std::string workload;
    uint64_t raw_4tenant_bytes = 0;
    uint64_t no_dedup_base_bytes = 0;
    uint64_t dedup_base_bytes = 0;
    uint64_t no_dedup_cow_bytes = 0;
    uint64_t dedup_cow_bytes = 0;
    uint64_t dedup_hits = 0;
    uint64_t dedup_saved_bytes = 0;
    double base_dedup_ratio = 0.0;
    double post_cow_dedup_ratio = 0.0;
    double effective_vs_raw = 0.0;
};

struct JournalWaMetrics {
    uint32_t tenants = 4;
    uint32_t deltas_per_tenant = 4;
    uint32_t total_deltas = 16;
    uint64_t full_snapshot_total_bytes = 0;
    uint64_t delta_journal_ckpt_bytes = 0;
    uint64_t delta_journal_deltas_bytes = 0;
    uint64_t delta_journal_total_bytes = 0;
    uint64_t compacted_journal_bytes = 0;
    double wa_reduction_vs_full_snapshots = 0.0;
    double compaction_shrink_ratio = 0.0;
    bool recovery_parity_ok = false;
};

struct MutationModeResult {
    std::string mode;
    uint32_t total_calls = 0;
    uint32_t cache_hits = 0;
    uint32_t cold_prepares = 0;
    uint64_t incremental_patches = 0;
    double total_ms = 0.0;
    double mutation_reprepare_ms = 0.0;
};

struct RestartMetrics {
    uint32_t layers = 4;
    uint32_t steps = 0;
    uint32_t total_calls = 0;
    uint64_t sidecar_bytes = 0;
    double load_sidecar_ms = 0.0;
    double cold_step0_ms = 0.0;
    double warm_step0_ms = 0.0;
    double cold_total_ms = 0.0;
    double warm_total_ms = 0.0;
    uint32_t warm_hot_hits = 0;
    double step0_speedup = 0.0;
    double total_speedup = 0.0;
    bool parity_ok = false;
};

struct CodecSpeedupRow {
    std::string codec;
    std::string layer;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_cols = 0;
    double direct_ms = 0.0;
    double dense_ms = 0.0;
    double speedup = 0.0;
    bool parity_ok = false;
};

MemoryRow bench_cvas_memory(const std::string& name, const std::vector<uint8_t>& base_plain,
                            uint32_t rows, uint32_t cols) {
    constexpr uint32_t kTenants = 4;
    const uint32_t num_pages = uint32_t(base_plain.size() / nse::kGnoPageSize);
    MemoryRow row;
    row.workload = name;
    row.raw_4tenant_bytes = uint64_t(kTenants) * base_plain.size();

    // Baseline without dedup
    {
        nse::GnoCvasAdapter a_no(8ULL << 20);
        std::array<nse::GnoHandle, kTenants> h{};
        for (uint32_t t = 0; t < kTenants; ++t) {
            h[t] = a_no.admit_hybrid_object(t, base_plain, rows, cols, nse::kGnoRightsAll);
        }
        row.no_dedup_base_bytes = a_no.arena_stats().used_bytes;
        for (uint32_t t = 0; t < kTenants; ++t) {
            for (uint32_t d = 0; d < 2u; ++d) {
                const uint32_t pidx = (t * 5u + d * 7u) % num_pages;
                std::vector<uint8_t> pg(base_plain.begin() + size_t(pidx) * nse::kGnoPageSize,
                                        base_plain.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
                pg[16u + t * 4u + d] ^= uint8_t(0x2Du + t * 7u + d * 5u);
                (void)a_no.update_page_cow(h[t], t, pidx, pg);
            }
        }
        row.no_dedup_cow_bytes = a_no.arena_stats().used_bytes;
    }

    // With cross-ASID dedup enabled
    {
        nse::GnoCvasAdapter a_dd(8ULL << 20);
        a_dd.set_enable_page_dedup(true);
        std::array<nse::GnoHandle, kTenants> h{};
        for (uint32_t t = 0; t < kTenants; ++t) {
            h[t] = a_dd.admit_hybrid_object(t, base_plain, rows, cols, nse::kGnoRightsAll);
        }
        row.dedup_base_bytes = a_dd.arena_stats().used_bytes;
        row.dedup_hits = a_dd.stats().dedup_hits;
        row.dedup_saved_bytes = a_dd.stats().dedup_saved_bytes;
        for (uint32_t t = 0; t < kTenants; ++t) {
            for (uint32_t d = 0; d < 2u; ++d) {
                const uint32_t pidx = (t * 5u + d * 7u) % num_pages;
                std::vector<uint8_t> pg(base_plain.begin() + size_t(pidx) * nse::kGnoPageSize,
                                        base_plain.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
                pg[16u + t * 4u + d] ^= uint8_t(0x2Du + t * 7u + d * 5u);
                (void)a_dd.update_page_cow(h[t], t, pidx, pg);
            }
        }
        row.dedup_cow_bytes = a_dd.arena_stats().used_bytes;
    }

    row.base_dedup_ratio = double(row.no_dedup_base_bytes) / double(row.dedup_base_bytes);
    row.post_cow_dedup_ratio = double(row.no_dedup_cow_bytes) / double(row.dedup_cow_bytes);
    row.effective_vs_raw = double(row.raw_4tenant_bytes) / double(row.dedup_cow_bytes);
    return row;
}

JournalWaMetrics bench_posix_journal_wa(const std::filesystem::path& tmp_dir,
                                        const std::vector<uint8_t>& fp32_base,
                                        uint32_t rows, uint32_t cols) {
    JournalWaMetrics m;
    constexpr uint32_t kTenants = 4;
    constexpr uint32_t kDeltasPerTenant = 4;
    const uint32_t num_pages = uint32_t(fp32_base.size() / nse::kGnoPageSize);
    const std::string jpath = (tmp_dir / "bench_wa.gnoj").string();
    const std::string full_snap_jpath = (tmp_dir / "bench_full_snap.gnoj").string();

    nse::GnoCvasAdapter cvas(8ULL << 20);
    cvas.set_enable_page_dedup(true);
    std::array<nse::GnoHandle, kTenants> h{};
    std::array<std::vector<uint8_t>, kTenants> cur;
    for (uint32_t t = 0; t < kTenants; ++t) {
        h[t] = cvas.admit_hybrid_object(t, fp32_base, rows, cols, nse::kGnoRightsAll);
        cur[t] = fp32_base;
    }

    nse::gno_journal::FileDeltaJournal fj_delta;
    fj_delta.open_or_create(jpath);
    nse::gno_journal::FileDeltaJournal fj_full;
    fj_full.open_or_create(full_snap_jpath);

    for (uint32_t t = 0; t < kTenants; ++t) {
        m.delta_journal_ckpt_bytes += fj_delta.append_checkpoint(cvas, h[t], t, 200u + t);
        (void)fj_full.append_checkpoint(cvas, h[t], t, 200u + t);
    }

    for (uint32_t step = 0; step < kDeltasPerTenant; ++step) {
        for (uint32_t t = 0; t < kTenants; ++t) {
            const uint32_t pidx = (t * 3u + step * 5u) % num_pages;
            std::vector<uint8_t> pg(cur[t].begin() + size_t(pidx) * nse::kGnoPageSize,
                                    cur[t].begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
            pg[48u + step * 4u + t] ^= uint8_t(0x37u + step * 9u + t * 5u);
            (void)cvas.update_page_cow(h[t], t, pidx, pg);
            std::copy(pg.begin(), pg.end(), cur[t].begin() + size_t(pidx) * nse::kGnoPageSize);

            m.delta_journal_deltas_bytes += fj_delta.append_cow_delta(cvas, h[t], t, 200u + t, pidx);
            (void)fj_full.append_checkpoint(cvas, h[t], t, 200u + t);
        }
    }

    m.delta_journal_total_bytes = fj_delta.size_bytes();
    m.full_snapshot_total_bytes = fj_full.size_bytes();
    m.compacted_journal_bytes = fj_delta.compact(cvas);
    fj_delta.close();
    fj_full.close();

    // Verify recovery parity on compacted journal
    nse::gno_journal::FileDeltaJournal fj_rec;
    fj_rec.open_or_create(jpath);
    nse::GnoCvasAdapter rec_cvas(8ULL << 20);
    rec_cvas.set_enable_page_dedup(true);
    const auto st = fj_rec.recover(rec_cvas);
    fj_rec.close();
    bool ok = (st.checkpoints_replayed == kTenants && !st.repaired_torn_tail);
    for (uint32_t t = 0; t < kTenants && ok; ++t) {
        const auto rh = st.restored_handles.at(200u + t);
        if (rec_cvas.read_range(rh, t, 0, cur[t].size()) != cur[t]) ok = false;
    }
    m.recovery_parity_ok = ok;
    m.wa_reduction_vs_full_snapshots =
        double(m.full_snapshot_total_bytes) / double(m.delta_journal_total_bytes);
    m.compaction_shrink_ratio =
        double(m.delta_journal_total_bytes) / double(m.compacted_journal_bytes);
    return m;
}

MutationModeResult bench_mutation_mode(const std::string& mode_name,
                                       const std::array<std::vector<uint8_t>, 4>& base_layers,
                                       uint32_t rows, uint32_t cols, uint32_t k_cols,
                                       uint32_t steps, uint32_t mut_every,
                                       bool selective, bool incremental, bool force_dense) {
    MutationModeResult res;
    res.mode = mode_name;
    res.total_calls = 4u * steps;

    nse::StorageOptions opt;
    opt.arena_bytes = 32ULL << 20;
    opt.max_logical_bytes = 32ULL << 20;
    opt.max_prepared_cache_bytes = 32ULL << 20;
    opt.selective_cache_invalidation = selective;
    opt.incremental_plan_patching = incremental;
    opt.incremental_patch_max_fraction = 0.02;

    nse::StructuredDispatchOptions dopt;
    if (force_dense) {
        dopt.allow_lowrank = false;
        dopt.allow_sparse = false;
        dopt.allow_byte_plane = false;
        dopt.allow_direct = false;
        dopt.allow_dictionary = false;
    }

    std::vector<std::vector<uint8_t>> xs(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        xs[s] = make_random_bytes(size_t(cols) * k_cols, 8500u + s);
    }

    nse::StorageService store(opt);
    std::array<nse::StorageCapability, 4> caps{};
    for (size_t i = 0; i < 4; ++i) {
        caps[i] = store.create_bytes(base_layers[i], rows, cols, 1);
    }

    const auto t_start = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        bool just_mutated = false;
        if (s > 0 && (s % mut_every) == 0) {
            const size_t target = (s / mut_every - 1u) % 4u;
            std::vector<uint8_t> patch(16, uint8_t(0x21u + (s & 0x3Fu)));
            caps[target] = store.patch_region(caps[target], 1, 128 + s * 2u, patch.data(), patch.size());
            just_mutated = true;
        }
        for (size_t i = 0; i < 4; ++i) {
            const auto t_call = Clock::now();
            auto job = store.submit_gemm(caps[i], 1, xs[s], k_cols, dopt);
            (void)run_job(job);
            const double call_ms = ms_since(t_call);
            if (job->reused_preparation()) {
                ++res.cache_hits;
            } else {
                ++res.cold_prepares;
                if (just_mutated) res.mutation_reprepare_ms += call_ms;
            }
        }
    }
    res.total_ms = ms_since(t_start);
    res.incremental_patches = store.incremental_plan_patches();
    return res;
}

RestartMetrics bench_sidecar_restart(const std::filesystem::path& tmp_dir,
                                     const std::array<std::vector<uint8_t>, 4>& base_layers,
                                     uint32_t rows, uint32_t cols, uint32_t k_cols,
                                     uint32_t steps) {
    RestartMetrics rm;
    rm.layers = 4;
    rm.steps = steps;
    rm.total_calls = 4u * steps;

    const auto jpath = tmp_dir / "restart_4layer.journal";
    const auto spath = tmp_dir / "restart_4layer.sidecar";

    nse::StorageOptions opt;
    opt.arena_bytes = 32ULL << 20;
    opt.max_logical_bytes = 32ULL << 20;
    opt.max_prepared_cache_bytes = 32ULL << 20;
    opt.selective_cache_invalidation = true;
    opt.incremental_plan_patching = true;

    std::vector<std::vector<uint8_t>> xs(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        xs[s] = make_random_bytes(size_t(cols) * k_cols, 9100u + s);
    }

    std::array<uint64_t, 4> handles{};
    {
        nse::StorageService store(opt, jpath);
        for (size_t i = 0; i < 4; ++i) {
            auto cap = store.create_bytes(base_layers[i], rows, cols, 1);
            handles[i] = cap.handle;
            auto j = store.submit_gemm(cap, 1, xs[0], k_cols);
            (void)run_job(j);
        }
        (void)store.save_plan_cache(spath);
    }
    rm.sidecar_bytes = uint64_t(std::filesystem::file_size(spath));

    // Cold journal restart
    std::array<std::vector<int64_t>, 4> cold_step0_out;
    {
        nse::StorageService cold_store(opt, jpath);
        const auto t_total = Clock::now();
        for (uint32_t s = 0; s < steps; ++s) {
            const auto t_step = Clock::now();
            for (size_t i = 0; i < 4; ++i) {
                auto cap = cold_store.capability(handles[i], 1);
                auto j = cold_store.submit_gemm(cap, 1, xs[s], k_cols);
                auto y = run_job(j);
                if (s == 0) cold_step0_out[i] = std::move(y);
            }
            if (s == 0) rm.cold_step0_ms = ms_since(t_step);
        }
        rm.cold_total_ms = ms_since(t_total);
    }

    // Warm sidecar restart
    bool parity = true;
    {
        nse::StorageService warm_store(opt, jpath);
        const auto t_total = Clock::now();
        const auto t_load = Clock::now();
        const auto st = warm_store.load_plan_cache(spath);
        rm.load_sidecar_ms = ms_since(t_load);
        if (!st.header_valid || st.loaded != 4u) parity = false;

        for (uint32_t s = 0; s < steps; ++s) {
            for (size_t i = 0; i < 4; ++i) {
                auto cap = warm_store.capability(handles[i], 1);
                auto j = warm_store.submit_gemm(cap, 1, xs[s], k_cols);
                auto y = run_job(j);
                if (j->reused_preparation()) ++rm.warm_hot_hits;
                if (s == 0 && y != cold_step0_out[i]) parity = false;
            }
            if (s == 0) rm.warm_step0_ms = ms_since(t_total);
        }
        rm.warm_total_ms = ms_since(t_total);
    }

    rm.parity_ok = parity;
    rm.step0_speedup = (rm.warm_step0_ms > 0.0) ? (rm.cold_step0_ms / rm.warm_step0_ms) : 0.0;
    rm.total_speedup = (rm.warm_total_ms > 0.0) ? (rm.cold_total_ms / rm.warm_total_ms) : 0.0;
    return rm;
}

CodecSpeedupRow bench_cvas_codec(const std::string& codec_name, const std::vector<uint8_t>& plain,
                                 uint32_t rows, uint32_t cols, uint32_t k_cols, uint32_t iters) {
    CodecSpeedupRow row;
    row.codec = codec_name;
    row.layer = "CVAS";
    row.rows = rows;
    row.cols = cols;
    row.k_cols = k_cols;

    const auto X = make_random_bytes(size_t(cols) * k_cols, 9501);
    const auto prep_x = nse::GnoCvasAdapter::prepare_gemm_input(X, cols, k_cols);

    nse::GnoCvasAdapter cvas_direct(4ULL << 20);
    const auto h_dir = cvas_direct.admit_hybrid_object(0, plain, rows, cols, nse::kGnoRightsAll);

    nse::GnoCvasAdapter cvas_raw(4ULL << 20);
    const auto pm_raw = pack_raw_only(plain);
    const auto h_raw = cvas_raw.admit_object(0, pm_raw, rows, cols, nse::kGnoRightsAll);

    std::vector<int64_t> y_dir, y_raw;
    // Warmup + parity check
    cvas_direct.submit_gemm_job_prepared(0, h_dir, prep_x, y_dir);
    cvas_raw.submit_gemm_job_prepared(0, h_raw, prep_x, y_raw);
    row.parity_ok = (y_dir == y_raw && y_dir == dense_gemm_oracle(plain, rows, cols, X, k_cols));

    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        cvas_direct.submit_gemm_job_prepared(0, h_dir, prep_x, y_dir);
    }
    row.direct_ms = ms_since(t0) / double(iters);

    t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        cvas_raw.submit_gemm_job_prepared(0, h_raw, prep_x, y_raw);
    }
    row.dense_ms = ms_since(t0) / double(iters);
    row.speedup = (row.direct_ms > 0.0) ? (row.dense_ms / row.direct_ms) : 0.0;
    return row;
}

CodecSpeedupRow bench_storage_codec(const std::string& codec_name, const std::vector<uint8_t>& plain,
                                    uint32_t rows, uint32_t cols, uint32_t k_cols, uint32_t iters) {
    CodecSpeedupRow row;
    row.codec = codec_name;
    row.layer = "StorageService";
    row.rows = rows;
    row.cols = cols;
    row.k_cols = k_cols;

    nse::StorageOptions opt;
    opt.arena_bytes = 16ULL << 20;
    opt.max_logical_bytes = 16ULL << 20;
    opt.max_prepared_cache_bytes = 16ULL << 20;

    nse::StructuredDispatchOptions dense_opt;
    dense_opt.allow_lowrank = false;
    dense_opt.allow_sparse = false;
    dense_opt.allow_byte_plane = false;
    dense_opt.allow_direct = false;
    dense_opt.allow_dictionary = false;

    const auto X = make_random_bytes(size_t(cols) * k_cols, 9601);

    nse::StorageService store_auto(opt);
    auto cap_auto = store_auto.create_bytes(plain, rows, cols, 1);
    auto y_auto = run_job(store_auto.submit_gemm(cap_auto, 1, X, k_cols));

    nse::StorageService store_dense(opt);
    auto cap_dense = store_dense.create_bytes(plain, rows, cols, 1);
    auto y_dense = run_job(store_dense.submit_gemm(cap_dense, 1, X, k_cols, dense_opt));

    row.parity_ok = (y_auto == y_dense);

    auto t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        (void)run_job(store_auto.submit_gemm(cap_auto, 1, X, k_cols));
    }
    row.direct_ms = ms_since(t0) / double(iters);

    t0 = Clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        (void)run_job(store_dense.submit_gemm(cap_dense, 1, X, k_cols, dense_opt));
    }
    row.dense_ms = ms_since(t0) / double(iters);
    row.speedup = (row.direct_ms > 0.0) ? (row.dense_ms / row.direct_ms) : 0.0;
    return row;
}


struct EnvelopeMetrics {
    uint64_t commit_epochs = 2;
    uint64_t cvas_deltas = 16;
    uint64_t svc_mutations = 4;
    double commit_epoch_ms = 0.0;
    double warm_recover_ms = 0.0;
    double compact_all_ms = 0.0;
    double compacted_warm_recover_ms = 0.0;
    uint64_t cvas_bytes_before = 0;
    uint64_t cvas_bytes_after = 0;
    uint64_t svc_bytes_before = 0;
    uint64_t svc_bytes_after = 0;
    uint64_t sidecar_bytes = 0;
    uint64_t manifest_bytes = 0;
    uint64_t total_bytes_before = 0;
    uint64_t total_bytes_after = 0;
    double compaction_shrink_ratio = 0.0;
    uint64_t cvas_dedup_hits_restored = 0;
    uint32_t warm_hot_hits = 0;
    uint32_t warm_total_calls = 0;
    bool sidecar_degraded = false;
    bool parity_ok = false;
};

struct LazyLowRankReuseMetrics {
    uint32_t tenants = 4;
    uint32_t rows = 256;
    uint32_t cols = 256;
    uint32_t k_cols = 16;
    uint32_t iters = 20;
    uint32_t ready_mask_after_prepare = 0;
    uint32_t ready_mask_after_lowrank = 0;
    uint64_t lowrank_vx_hits = 0;
    uint64_t lowrank_vx_misses = 0;
    double prepare_ms = 0.0;
    double shared_prep_ms = 0.0;
    double unshared_prep_ms = 0.0;
    double speedup = 0.0;
    bool parity_ok = false;
};

EnvelopeMetrics bench_unified_envelope(const std::filesystem::path& tmp_dir,
                                       const std::vector<uint8_t>& fp32_base,
                                       uint32_t cvas_rows, uint32_t cvas_cols,
                                       const std::array<std::vector<uint8_t>, 4>& layers,
                                       uint32_t layer_dim, uint32_t layer_k,
                                       uint32_t restart_steps) {
    EnvelopeMetrics m{};
    m.warm_total_calls = restart_steps * 4u;
    const auto env_dir = tmp_dir / "unified_envelope_bundle";
    std::error_code ec;
    std::filesystem::remove_all(env_dir, ec);

    nse::StorageOptions opts{};
    opts.arena_bytes = 16ull * 1024 * 1024;
    opts.max_logical_bytes = 16ull * 1024 * 1024;
    opts.max_objects = 64;
    opts.max_grants = 16;
    opts.max_prepared_cache_bytes = 16ull * 1024 * 1024;
    opts.selective_cache_invalidation = true;
    opts.incremental_plan_patching = true;
    opts.incremental_patch_max_fraction = 0.05;

    const auto cvas_X = make_random_bytes(size_t(cvas_cols) * 8u, 9101);
    const auto svc_X = make_random_bytes(size_t(layer_dim) * layer_k, 9102);

    std::array<uint64_t, 4> svc_handles{};
    std::array<std::vector<int64_t>, 4> expected_cvas_y;
    std::array<std::vector<int64_t>, 4> expected_svc_y;

    {
        nse::UnifiedStorageEnvelope env;
        env.open_or_create(env_dir);
        nse::GnoCvasAdapter cvas(8ull << 20);
        cvas.set_enable_page_dedup(true);
        nse::StorageService svc(opts, env.service_journal_path());

        std::array<nse::GnoHandle, 4> ch{};
        for (uint32_t t = 0; t < 4; ++t) {
            ch[t] = cvas.admit_hybrid_object(t + 1u, fp32_base, cvas_rows, cvas_cols, nse::kGnoRightsAll);
            env.append_cvas_checkpoint(cvas, ch[t], t + 1u, t + 1u);
        }
        std::array<nse::StorageCapability, 4> caps{};
        for (uint32_t i = 0; i < 4; ++i) {
            caps[i] = svc.create(pack_raw_only(layers[i]), layer_dim, layer_dim, 1u);
            svc_handles[i] = caps[i].handle;
            (void)run_job(svc.submit_gemm(caps[i], 1u, svc_X, layer_k));
        }

        const auto tc1 = Clock::now();
        const auto c1 = env.commit_epoch(cvas, svc);
        const double commit1_ms = ms_since(tc1);

        // 16 CoW deltas on CVAS + 4 incremental mutations on StorageService
        const uint32_t num_pages = uint32_t((uint64_t(cvas_rows) * cvas_cols + nse::kGnoPageSize - 1u) /
                                            nse::kGnoPageSize);
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t pidx = (t + d) % num_pages;
                auto delta_pg = make_fp32_weight_tensor(nse::kGnoPageSize / cvas_cols, cvas_cols,
                                                        9200u + d * 10u + t);
                cvas.update_page_cow(ch[t], t + 1u, pidx, delta_pg);
                env.append_cvas_cow_delta(cvas, ch[t], t + 1u, t + 1u, pidx);
            }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            std::array<uint8_t, 4> patch = {
                uint8_t(7 + i), uint8_t(19 + i), uint8_t(31 + i), uint8_t(43 + i)};
            caps[i] = svc.patch_region(caps[i], 1u, uint64_t(i) * 4u, patch.data(), patch.size());
        }

        const auto tc2 = Clock::now();
        const auto c2 = env.commit_epoch(cvas, svc);
        const double commit2_ms = ms_since(tc2);
        m.commit_epoch_ms = 0.5 * (commit1_ms + commit2_ms);
        m.manifest_bytes = c2.manifest_bytes;
        (void)c1;

        auto prep = cvas.prepare_gemm_input(cvas_X, cvas_cols, 8u);
        for (uint32_t t = 0; t < 4; ++t) {
            cvas.submit_gemm_job_prepared(t + 1u, ch[t], prep, expected_cvas_y[t]);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            expected_svc_y[i] = run_job(svc.submit_gemm(caps[i], 1u, svc_X, layer_k));
        }
    }

    // Measure uncompacted warm recovery
    {
        nse::UnifiedStorageEnvelope env_r;
        env_r.open_or_create(env_dir);
        nse::GnoCvasAdapter cvas_r(8ull << 20);
        cvas_r.set_enable_page_dedup(true);
        nse::StorageService svc_r(opts);

        const auto tr0 = Clock::now();
        const auto rec = env_r.recover_all(cvas_r, svc_r);
        m.warm_recover_ms = ms_since(tr0);
        m.sidecar_degraded = rec.sidecar_degraded;
        m.cvas_dedup_hits_restored = cvas_r.telemetry().dedup_hits;

        // Compact all atomically
        const auto tcmp = Clock::now();
        const auto cstats = env_r.compact_all(cvas_r, svc_r);
        m.compact_all_ms = ms_since(tcmp);
        m.cvas_bytes_before = cstats.cvas_bytes_before;
        m.cvas_bytes_after = cstats.cvas_bytes_after;
        m.svc_bytes_before = cstats.svc_bytes_before;
        m.svc_bytes_after = cstats.svc_bytes_after;
        m.sidecar_bytes = cstats.sidecar_bytes;
        m.total_bytes_before = cstats.total_bytes_before;
        m.total_bytes_after = cstats.total_bytes_after;
        m.compaction_shrink_ratio =
            (cstats.total_bytes_after > 0u)
                ? (double(cstats.total_bytes_before) / double(cstats.total_bytes_after))
                : 0.0;
    }

    // Measure compacted warm recovery + verify 100% hot hits & bit-exact parity
    {
        nse::UnifiedStorageEnvelope env_c;
        env_c.open_or_create(env_dir);
        nse::GnoCvasAdapter cvas_c(8ull << 20);
        cvas_c.set_enable_page_dedup(true);
        nse::StorageService svc_c(opts);

        const auto tr1 = Clock::now();
        const auto rec = env_c.recover_all(cvas_c, svc_c);
        m.compacted_warm_recover_ms = ms_since(tr1);
        m.sidecar_degraded = m.sidecar_degraded || rec.sidecar_degraded;

        bool ok = !rec.sidecar_degraded && (rec.recovered_epoch == 3u) &&
                  (rec.cvas_stats.restored_handles.size() == 4u);
        auto prep = cvas_c.prepare_gemm_input(cvas_X, cvas_cols, 8u);
        for (uint32_t t = 0; t < 4; ++t) {
            std::vector<int64_t> y;
            cvas_c.submit_gemm_job_prepared(t + 1u, rec.cvas_stats.restored_handles.at(t + 1u), prep, y);
            if (y != expected_cvas_y[t]) ok = false;
        }
        uint32_t hits = 0;
        for (uint32_t s = 0; s < restart_steps; ++s) {
            for (uint32_t i = 0; i < 4; ++i) {
                auto job = svc_c.submit_gemm(svc_c.capability(svc_handles[i], 1u), 1u, svc_X, layer_k);
                const auto y = run_job(job);
                if (job->reused_preparation()) ++hits;
                if (s == 0u && y != expected_svc_y[i]) ok = false;
            }
        }
        m.warm_hot_hits = hits;
        m.parity_ok = ok && (hits == m.warm_total_calls);
    }

    return m;
}

std::vector<uint8_t> make_shared_basis_lowrank(uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> out(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const int u1 = int(r / 16) - 4;
        const int u2 = int(r % 4) - 2;
        for (uint32_t c = 0; c < cols; ++c) {
            const int v1 = int(c / 32) - 4;
            const int v2 = int(c % 8) - 4;
            const int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            out[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    return out;
}

LazyLowRankReuseMetrics bench_lazy_prepared_lowrank(uint32_t rows, uint32_t cols,
                                                    uint32_t k_cols, uint32_t iters) {
    LazyLowRankReuseMetrics m{};
    m.tenants = 4;
    m.rows = rows;
    m.cols = cols;
    m.k_cols = k_cols;
    m.iters = iters;

    const auto lr_base = make_shared_basis_lowrank(rows, cols);
    const auto X = make_random_bytes(size_t(cols) * k_cols, 9302);
    const auto oracle = dense_gemm_oracle(lr_base, rows, cols, X, k_cols);

    nse::GnoCvasAdapter cvas(8ull << 20);
    cvas.set_enable_page_dedup(true);
    std::array<nse::GnoHandle, 8> handles{};
    std::array<uint32_t, 8> asids{};
    for (uint32_t i = 0; i < 8; ++i) {
        asids[i] = (i % 4u) + 1u;
        handles[i] = cvas.admit_hybrid_object(asids[i], lr_base, rows, cols, nse::kGnoRightsAll);
    }

    // Measure prepare_gemm_input (should perform 0 upfront prefix-sum work)
    const auto tp0 = Clock::now();
    auto prep = cvas.prepare_gemm_input(X, cols, k_cols);
    m.prepare_ms = ms_since(tp0);
    m.ready_mask_after_prepare = prep.ready_mask;

    bool ok = (prep.ready_mask == 0u);
    std::vector<int64_t> y;

    // Shared PreparedGemmInput across 8 objects (4 tenants x 2 objects; 1 miss + 7 V*X hits!)
    const auto ts0 = Clock::now();
    for (uint32_t it = 0; it < iters; ++it) {
        auto iter_prep = cvas.prepare_gemm_input(X, cols, k_cols);
        for (uint32_t i = 0; i < 8; ++i) {
            cvas.submit_gemm_job_prepared(asids[i], handles[i], iter_prep, y);
            if (it == 0u && y != oracle) ok = false;
        }
        if (it == 0u) {
            m.ready_mask_after_lowrank = iter_prep.ready_mask;
            m.lowrank_vx_hits = iter_prep.lowrank_vx_hits;
            m.lowrank_vx_misses = iter_prep.lowrank_vx_misses;
        }
    }
    m.shared_prep_ms = ms_since(ts0) / double(iters);

    // Unshared PreparedGemmInput per object (recomputes V*X 8x)
    const auto tu0 = Clock::now();
    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t i = 0; i < 8; ++i) {
            auto single_prep = cvas.prepare_gemm_input(X, cols, k_cols);
            cvas.submit_gemm_job_prepared(asids[i], handles[i], single_prep, y);
        }
    }
    m.unshared_prep_ms = ms_since(tu0) / double(iters);
    m.speedup = (m.shared_prep_ms > 0.0) ? (m.unshared_prep_ms / m.shared_prep_ms) : 0.0;
    m.parity_ok = ok && (m.lowrank_vx_hits == 7u) && (m.lowrank_vx_misses == 1u) &&
                  (m.ready_mask_after_lowrank == 0u);
    return m;
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: nse_unified_gpu_os_bench [--smoke] [--json OUTPUT.json]\n";
            return 0;
        }
    }

    const uint32_t layer_dim = smoke ? 128u : 256u;
    const uint32_t layer_k = smoke ? 8u : 16u;
    const uint32_t mut_steps = smoke ? 20u : 100u;
    const uint32_t mut_every = smoke ? 5u : 20u;
    const uint32_t restart_steps = smoke ? 20u : 100u;
    const uint32_t codec_iters = smoke ? 10u : 50u;

    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("nse_unified_bench_" + std::to_string(long(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir);
    TempDirGuard dir_guard{tmp_dir};

    // 1. Physical Memory Reduction (4-Tenant CVAS Dedup + CoW)
    const uint32_t cvas_rows = 256, cvas_cols = 512;
    const auto fp32_base = make_fp32_weight_tensor(cvas_rows, cvas_cols, 7101);
    const auto bf16_base = make_bf16_weight_tensor(cvas_rows, cvas_cols, 7102);
    const auto pte32_base = make_os_page_table_32bit(cvas_rows, cvas_cols, 7103);
    const auto blz_base = make_blocklz_metadata(128, cvas_cols);

    std::vector<MemoryRow> mem_rows;
    mem_rows.push_back(bench_cvas_memory("fp32_weight_tensor", fp32_base, cvas_rows, cvas_cols));
    mem_rows.push_back(bench_cvas_memory("bf16_weight_tensor", bf16_base, cvas_rows, cvas_cols));
    mem_rows.push_back(bench_cvas_memory("os_page_table_32bit", pte32_base, cvas_rows, cvas_cols));

    // 2. Persistent Write Amplification (POSIX FileDeltaJournal)
    const auto wa = bench_posix_journal_wa(tmp_dir, fp32_base, cvas_rows, cvas_cols);

    // 3. Mutation-Time Compute Efficiency (4-Layer Transformer)
    const std::array<std::vector<uint8_t>, 4> layers = {
        make_bf16_dense_mantissa(layer_dim, layer_dim, 7301),
        make_lora_r4_outliers(layer_dim, layer_dim, 7302),
        make_pruned_98(layer_dim, layer_dim, 7303),
        make_bf16_structured(layer_dim, layer_dim, 7304)
    };
    std::vector<MutationModeResult> mut_rows;
    mut_rows.push_back(bench_mutation_mode("h7a_full_flush", layers, layer_dim, layer_dim, layer_k,
                                           mut_steps, mut_every, false, false, false));
    mut_rows.push_back(bench_mutation_mode("h7b_selective_lru", layers, layer_dim, layer_dim, layer_k,
                                           mut_steps, mut_every, true, false, false));
    mut_rows.push_back(bench_mutation_mode("h8a_incremental_patch", layers, layer_dim, layer_dim, layer_k,
                                           mut_steps, mut_every, true, true, false));
    mut_rows.push_back(bench_mutation_mode("dense_forced", layers, layer_dim, layer_dim, layer_k,
                                           mut_steps, mut_every, true, false, true));

    // 4. Restart Efficiency (Cold Journal vs. H8b Warm Plan Sidecar)
    const auto restart = bench_sidecar_restart(tmp_dir, layers, layer_dim, layer_dim, layer_k, restart_steps);

    // 5. Direct Compute Speedup across all 5 codecs
    std::vector<CodecSpeedupRow> codec_rows;
    codec_rows.push_back(bench_cvas_codec("BytePlaneDirect4", fp32_base, cvas_rows, cvas_cols, 8u, codec_iters));
    codec_rows.push_back(bench_cvas_codec("BytePlaneDirect", bf16_base, cvas_rows, cvas_cols, 8u, codec_iters));
    codec_rows.push_back(bench_cvas_codec("Fused BlockLz", blz_base, 128u, cvas_cols, 8u, codec_iters));
    codec_rows.push_back(bench_storage_codec("ExactLowRank", layers[1], layer_dim, layer_dim, layer_k, codec_iters));
    codec_rows.push_back(bench_storage_codec("SparseCSR", layers[2], layer_dim, layer_dim, layer_k, codec_iters));

    // 6. Unified Crash-Consistent Storage Envelope (Commit, Warm Recovery, Atomic Compaction)
    const auto envelope = bench_unified_envelope(tmp_dir, fp32_base, cvas_rows, cvas_cols,
                                                 layers, layer_dim, layer_k, restart_steps);

    // 7. Folded PR #26: Lazy PreparedGemmInput + Shared-Basis ExactLowRank V*X Cache
    const auto lazy_lr = bench_lazy_prepared_lowrank(layer_dim, layer_dim, layer_k, codec_iters);

    // Verify all parity flags
    if (!wa.recovery_parity_ok || !restart.parity_ok || !envelope.parity_ok || !lazy_lr.parity_ok) {
        std::cerr << "Unified benchmark parity check FAILED!\n";
        return 1;
    }
    for (const auto& cr : codec_rows) {
        if (!cr.parity_ok) {
            std::cerr << "Codec parity check FAILED for " << cr.codec << "!\n";
            return 1;
        }
    }

    // Print concise stdout summary tables
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Unified GPU-Native OS Neural Storage Lifecycle Benchmark ("
              << (smoke ? "smoke" : "full") << ") ===\n\n";

    std::cout << "[1] 4-Tenant CVAS Physical Memory Reduction (2 CoW delta pages/tenant):\n";
    for (const auto& r : mem_rows) {
        std::cout << "  " << std::left << std::setw(22) << r.workload << std::right
                  << " raw4x=" << std::setw(7) << r.raw_4tenant_bytes
                  << " no_dedup_cow=" << std::setw(6) << r.no_dedup_cow_bytes
                  << " dedup_cow=" << std::setw(6) << r.dedup_cow_bytes
                  << " post_cow_dedup=" << r.post_cow_dedup_ratio << "x"
                  << " eff_vs_raw=" << r.effective_vs_raw << "x\n";
    }

    std::cout << "\n[2] POSIX FileDeltaJournal Write Amplification (4 tenants x 4 CoW deltas):\n";
    std::cout << "  full_snapshots=" << wa.full_snapshot_total_bytes
              << " B  delta_journal=" << wa.delta_journal_total_bytes
              << " B  compacted=" << wa.compacted_journal_bytes
              << " B  wa_reduction=" << wa.wa_reduction_vs_full_snapshots
              << "x  compact_shrink=" << wa.compaction_shrink_ratio << "x\n";

    std::cout << "\n[3] 4-Layer Mutation-Time Compute (" << layer_dim << "x" << layer_dim
              << ", K=" << layer_k << ", " << mut_steps << " steps, mut/" << mut_every << "):\n";
    for (const auto& r : mut_rows) {
        std::cout << "  " << std::left << std::setw(22) << r.mode << std::right
                  << " hits=" << std::setw(3) << r.cache_hits << "/" << r.total_calls
                  << " cold=" << std::setw(2) << r.cold_prepares
                  << " patches=" << r.incremental_patches
                  << " total_ms=" << std::setw(7) << r.total_ms
                  << " reprepare_ms=" << std::setw(6) << r.mutation_reprepare_ms << "\n";
    }

    std::cout << "\n[4] 4-Layer Restart Efficiency (Cold Journal vs H8b Warm Sidecar):\n";
    std::cout << "  sidecar=" << restart.sidecar_bytes
              << " B  load_ms=" << restart.load_sidecar_ms
              << "  step0: " << restart.cold_step0_ms << " ms -> " << restart.warm_step0_ms
              << " ms (" << restart.step0_speedup << "x)"
              << "  total: " << restart.cold_total_ms << " ms -> " << restart.warm_total_ms
              << " ms (" << restart.total_speedup << "x)"
              << "  warm_hits=" << restart.warm_hot_hits << "/" << restart.total_calls << "\n";

    std::cout << "\n[5] Direct Compute Speedup (Host CPU, Exact int64 Parity):\n";
    for (const auto& r : codec_rows) {
        std::cout << "  " << std::left << std::setw(18) << r.codec
                  << std::setw(16) << r.layer << std::right
                  << " " << r.rows << "x" << r.cols << " K=" << std::setw(2) << r.k_cols
                  << " direct=" << std::setw(6) << std::setprecision(4) << r.direct_ms
                  << " ms  dense=" << std::setw(6) << r.dense_ms
                  << " ms  speedup=" << std::setprecision(2) << r.speedup << "x\n";
    }

    std::cout << "\n[6] UnifiedStorageEnvelope (Single Atomic Manifest + Cross-Store Compaction):\n";
    std::cout << "  commit=" << std::setprecision(3) << envelope.commit_epoch_ms
              << " ms  warm_recover=" << envelope.warm_recover_ms
              << " ms  compact=" << envelope.compact_all_ms
              << " ms  compacted_recover=" << envelope.compacted_warm_recover_ms << " ms\n"
              << "  envelope_bytes: " << envelope.total_bytes_before << " B -> "
              << envelope.total_bytes_after << " B (" << std::setprecision(2)
              << envelope.compaction_shrink_ratio << "x shrink; cvas "
              << envelope.cvas_bytes_before << "->" << envelope.cvas_bytes_after
              << " B, svc " << envelope.svc_bytes_before << "->" << envelope.svc_bytes_after
              << " B, sidecar=" << envelope.sidecar_bytes << " B, manifest="
              << envelope.manifest_bytes << " B)\n"
              << "  restored_cvas_dedup_hits=" << envelope.cvas_dedup_hits_restored
              << "  warm_hits=" << envelope.warm_hot_hits << "/" << envelope.warm_total_calls << "\n";

    std::cout << "\n[7] Lazy PreparedGemmInput + Shared-Basis ExactLowRank V*X Cache (4 Tenants):\n";
    std::cout << "  prepare_ms=" << std::setprecision(4) << lazy_lr.prepare_ms
              << " ms  ready_mask(prep/lowrank)=" << lazy_lr.ready_mask_after_prepare
              << "/" << lazy_lr.ready_mask_after_lowrank
              << "  vx_hits/misses=" << lazy_lr.lowrank_vx_hits << "/" << lazy_lr.lowrank_vx_misses
              << "  shared=" << lazy_lr.shared_prep_ms
              << " ms vs unshared=" << lazy_lr.unshared_prep_ms
              << " ms (" << std::setprecision(2) << lazy_lr.speedup << "x)\n";

    // Optional JSON output
    if (!json_path.empty()) {
        std::ofstream jf(json_path, std::ios::trunc);
        if (!jf) {
            std::cerr << "Failed to open JSON output path: " << json_path << "\n";
            return 1;
        }
        jf << std::fixed;
        jf << "{\n";
        jf << "  \"date\": \"2026-12-12\",\n";
        jf << "  \"mode\": \"" << (smoke ? "smoke" : "full") << "\",\n";
        jf << "  \"measurement_boundary\": \"Host CPU wall-clock timings and deterministic byte/hit/WA counters; no physical GPU execution claimed\",\n";

        jf << "  \"memory_reduction\": [\n";
        for (size_t i = 0; i < mem_rows.size(); ++i) {
            const auto& r = mem_rows[i];
            jf << "    {\"workload\": \"" << r.workload << "\""
               << ", \"raw_4tenant_bytes\": " << r.raw_4tenant_bytes
               << ", \"no_dedup_base_bytes\": " << r.no_dedup_base_bytes
               << ", \"dedup_base_bytes\": " << r.dedup_base_bytes
               << ", \"no_dedup_cow_bytes\": " << r.no_dedup_cow_bytes
               << ", \"dedup_cow_bytes\": " << r.dedup_cow_bytes
               << ", \"dedup_hits\": " << r.dedup_hits
               << ", \"dedup_saved_bytes\": " << r.dedup_saved_bytes
               << ", \"base_dedup_ratio\": " << std::setprecision(4) << r.base_dedup_ratio
               << ", \"post_cow_dedup_ratio\": " << r.post_cow_dedup_ratio
               << ", \"effective_vs_raw\": " << r.effective_vs_raw << "}"
               << (i + 1 < mem_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";

        jf << "  \"persistent_write_amplification\": {\n"
           << "    \"tenants\": " << wa.tenants << ",\n"
           << "    \"deltas_per_tenant\": " << wa.deltas_per_tenant << ",\n"
           << "    \"total_deltas\": " << wa.total_deltas << ",\n"
           << "    \"full_snapshot_total_bytes\": " << wa.full_snapshot_total_bytes << ",\n"
           << "    \"delta_journal_ckpt_bytes\": " << wa.delta_journal_ckpt_bytes << ",\n"
           << "    \"delta_journal_deltas_bytes\": " << wa.delta_journal_deltas_bytes << ",\n"
           << "    \"delta_journal_total_bytes\": " << wa.delta_journal_total_bytes << ",\n"
           << "    \"compacted_journal_bytes\": " << wa.compacted_journal_bytes << ",\n"
           << "    \"wa_reduction_vs_full_snapshots\": " << std::setprecision(4) << wa.wa_reduction_vs_full_snapshots << ",\n"
           << "    \"compaction_shrink_ratio\": " << wa.compaction_shrink_ratio << ",\n"
           << "    \"recovery_parity_ok\": " << (wa.recovery_parity_ok ? "true" : "false") << "\n"
           << "  },\n";

        jf << "  \"mutation_compute_efficiency\": {\n"
           << "    \"layer_dim\": " << layer_dim << ",\n"
           << "    \"k_cols\": " << layer_k << ",\n"
           << "    \"steps\": " << mut_steps << ",\n"
           << "    \"mutate_every\": " << mut_every << ",\n"
           << "    \"modes\": [\n";
        for (size_t i = 0; i < mut_rows.size(); ++i) {
            const auto& r = mut_rows[i];
            jf << "      {\"mode\": \"" << r.mode << "\""
               << ", \"total_calls\": " << r.total_calls
               << ", \"cache_hits\": " << r.cache_hits
               << ", \"cold_prepares\": " << r.cold_prepares
               << ", \"incremental_patches\": " << r.incremental_patches
               << ", \"total_ms\": " << std::setprecision(4) << r.total_ms
               << ", \"mutation_reprepare_ms\": " << r.mutation_reprepare_ms << "}"
               << (i + 1 < mut_rows.size() ? "," : "") << "\n";
        }
        jf << "    ]\n  },\n";

        jf << "  \"restart_efficiency\": {\n"
           << "    \"layers\": " << restart.layers << ",\n"
           << "    \"steps\": " << restart.steps << ",\n"
           << "    \"total_calls\": " << restart.total_calls << ",\n"
           << "    \"sidecar_bytes\": " << restart.sidecar_bytes << ",\n"
           << "    \"load_sidecar_ms\": " << std::setprecision(4) << restart.load_sidecar_ms << ",\n"
           << "    \"cold_step0_ms\": " << restart.cold_step0_ms << ",\n"
           << "    \"warm_step0_ms\": " << restart.warm_step0_ms << ",\n"
           << "    \"cold_total_ms\": " << restart.cold_total_ms << ",\n"
           << "    \"warm_total_ms\": " << restart.warm_total_ms << ",\n"
           << "    \"warm_hot_hits\": " << restart.warm_hot_hits << ",\n"
           << "    \"step0_speedup\": " << restart.step0_speedup << ",\n"
           << "    \"total_speedup\": " << restart.total_speedup << ",\n"
           << "    \"parity_ok\": " << (restart.parity_ok ? "true" : "false") << "\n"
           << "  },\n";

        jf << "  \"direct_compute_speedup\": [\n";
        for (size_t i = 0; i < codec_rows.size(); ++i) {
            const auto& r = codec_rows[i];
            jf << "    {\"codec\": \"" << r.codec << "\""
               << ", \"layer\": \"" << r.layer << "\""
               << ", \"rows\": " << r.rows
               << ", \"cols\": " << r.cols
               << ", \"k_cols\": " << r.k_cols
               << ", \"direct_ms\": " << std::setprecision(4) << r.direct_ms
               << ", \"dense_ms\": " << r.dense_ms
               << ", \"speedup\": " << r.speedup
               << ", \"parity_ok\": " << (r.parity_ok ? "true" : "false") << "}"
               << (i + 1 < codec_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";

        jf << "  \"unified_storage_envelope\": {\n"
           << "    \"commit_epochs\": " << envelope.commit_epochs << ",\n"
           << "    \"cvas_deltas\": " << envelope.cvas_deltas << ",\n"
           << "    \"svc_mutations\": " << envelope.svc_mutations << ",\n"
           << "    \"commit_epoch_ms\": " << std::setprecision(4) << envelope.commit_epoch_ms << ",\n"
           << "    \"warm_recover_ms\": " << envelope.warm_recover_ms << ",\n"
           << "    \"compact_all_ms\": " << envelope.compact_all_ms << ",\n"
           << "    \"compacted_warm_recover_ms\": " << envelope.compacted_warm_recover_ms << ",\n"
           << "    \"cvas_bytes_before\": " << envelope.cvas_bytes_before << ",\n"
           << "    \"cvas_bytes_after\": " << envelope.cvas_bytes_after << ",\n"
           << "    \"svc_bytes_before\": " << envelope.svc_bytes_before << ",\n"
           << "    \"svc_bytes_after\": " << envelope.svc_bytes_after << ",\n"
           << "    \"sidecar_bytes\": " << envelope.sidecar_bytes << ",\n"
           << "    \"manifest_bytes\": " << envelope.manifest_bytes << ",\n"
           << "    \"total_bytes_before\": " << envelope.total_bytes_before << ",\n"
           << "    \"total_bytes_after\": " << envelope.total_bytes_after << ",\n"
           << "    \"compaction_shrink_ratio\": " << envelope.compaction_shrink_ratio << ",\n"
           << "    \"cvas_dedup_hits_restored\": " << envelope.cvas_dedup_hits_restored << ",\n"
           << "    \"warm_hot_hits\": " << envelope.warm_hot_hits << ",\n"
           << "    \"warm_total_calls\": " << envelope.warm_total_calls << ",\n"
           << "    \"sidecar_degraded\": " << (envelope.sidecar_degraded ? "true" : "false") << ",\n"
           << "    \"parity_ok\": " << (envelope.parity_ok ? "true" : "false") << "\n"
           << "  },\n";

        jf << "  \"lazy_prepared_lowrank_reuse\": {\n"
           << "    \"tenants\": " << lazy_lr.tenants << ",\n"
           << "    \"rows\": " << lazy_lr.rows << ",\n"
           << "    \"cols\": " << lazy_lr.cols << ",\n"
           << "    \"k_cols\": " << lazy_lr.k_cols << ",\n"
           << "    \"ready_mask_after_prepare\": " << lazy_lr.ready_mask_after_prepare << ",\n"
           << "    \"ready_mask_after_lowrank\": " << lazy_lr.ready_mask_after_lowrank << ",\n"
           << "    \"lowrank_vx_hits\": " << lazy_lr.lowrank_vx_hits << ",\n"
           << "    \"lowrank_vx_misses\": " << lazy_lr.lowrank_vx_misses << ",\n"
           << "    \"prepare_ms\": " << std::setprecision(4) << lazy_lr.prepare_ms << ",\n"
           << "    \"shared_prep_ms\": " << lazy_lr.shared_prep_ms << ",\n"
           << "    \"unshared_prep_ms\": " << lazy_lr.unshared_prep_ms << ",\n"
           << "    \"speedup\": " << lazy_lr.speedup << ",\n"
           << "    \"parity_ok\": " << (lazy_lr.parity_ok ? "true" : "false") << "\n"
           << "  }\n";
        jf << "}\n";
    }

    return 0;
}
