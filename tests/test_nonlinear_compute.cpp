#include "compute_fixture.h"
#include "nse/nonlinear_compute.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using compute_test::check;
using compute_test::Fixture;

template <class F>
void rejects(F&& fn, const char* message) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, message);
}

std::vector<int64_t> dense_matmul_oracle(const std::vector<uint8_t>& plain, uint32_t rows,
                                         uint32_t cols, const uint8_t* x_data, uint32_t batch) {
    std::vector<int64_t> y(size_t(batch) * rows, 0);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint8_t* xb = x_data + size_t(b) * cols;
        for (uint32_t r = 0; r < rows; ++r) {
            int64_t acc = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                const uint8_t av = plain[size_t(r) * cols + c];
                const int64_t sa = av < 128 ? int64_t(av) : int64_t(av) - 256;
                const int64_t sx = xb[c] < 128 ? int64_t(xb[c]) : int64_t(xb[c]) - 256;
                acc += sa * sx;
            }
            y[size_t(b) * rows + r] = acc;
        }
    }
    return y;
}

uint64_t verify_algebraic_oracle(const nse::Model& m, uint64_t address, bool must_compile,
                                 nse::AlgebraicCompileOptions opts = {}) {
    nse::AlgebraicProgram prog{};
    const bool ok = nse::compile_algebraic_program(m, address, prog, opts);
    check(!must_compile || ok, "expected exact algebraic program compilation");
    if (!ok) {
        check(prog.components.empty() && prog.fused_runs.empty() && prog.affine.mask == 0 &&
                  prog.affine.constant == 0,
              "failed algebraic compile must leave zeroed program");
        return 0;
    }
    for (uint32_t t = 0; t < nse::kPageSize; ++t) {
        const uint8_t pred = nse::coordinate_predict(m, address + t);
        const int expected = pred < 128 ? int(pred) : int(pred) - 256;
        const int actual = nse::eval_algebraic_program(prog, t);
        check(actual == expected, "algebraic program differs from coordinate_predict oracle");
    }
    return nse::kPageSize;
}

nse::Model make_2bit_and_model() {
    nse::Model m{};
    // Head 0 (sign): AND of bits 6 and 7 (64-byte / 128-byte blocks)
    m.w[0][0] = -1;
    m.w[0][7] = 1;
    m.w[0][8] = 1;
    // Head 1 (64): bit 8
    m.w[1][9] = 1;
    return m;
}

nse::Model make_3bit_majority_model() {
    nse::Model m{};
    // Head 0 (sign): majority of bits 7, 8, 9
    m.w[0][8] = 1;
    m.w[0][9] = 1;
    m.w[0][10] = 1;
    // Head 2 (32): same majority (tests common subexpression merging!)
    m.w[2][8] = 1;
    m.w[2][9] = 1;
    m.w[2][10] = 1;
    // Head 3 (16): bit 10
    m.w[3][11] = 1;
    return m;
}

nse::Model make_step_threshold_model() {
    // 5-bit nonlinear threshold on bits 7..11: triggers fused piecewise-constant intervals
    nse::Model m{};
    for (uint32_t b = 1; b < 5; ++b) {
        m.w[b][0] = -2;
        m.w[b][8] = 1;
        m.w[b][9] = 2;
        m.w[b][10] = 4;
        m.w[b][11] = 8;
        m.w[b][12] = 16;
    }
    return m;
}

Fixture build_fixture(uint32_t rows, uint32_t cols, const std::vector<nse::Model>& models,
                      unsigned patches, std::mt19937& rng) {
    Fixture f;
    f.rows = rows;
    f.cols = cols;
    f.plain.resize(size_t(rows) * cols);
    f.x.resize(cols);
    for (auto& v : f.x) v = uint8_t(rng());
    f.packed.logical_bytes = f.plain.size();
    f.packed.models = models;
    f.packed.types.assign(models.size(), nse::kCoordinateModel);
    std::array<uint8_t, nse::kPageSize> coded{};
    for (uint64_t at = 0; at < f.plain.size(); at += nse::kPageSize) {
        const uint32_t page = uint32_t(at / nse::kPageSize);
        const uint32_t mid = page % uint32_t(models.size());
        const uint32_t n = uint32_t(std::min<uint64_t>(nse::kPageSize, f.plain.size() - at));
        auto* data = f.plain.data() + at;
        for (uint32_t i = 0; i < n; ++i) data[i] = nse::coordinate_predict(models[mid], at + i);
        if (patches == 1) {
            data[0] ^= 0xffu;
            if (n > 1) data[n - 1] ^= 0x80u;
        } else if (patches == 2) {
            for (uint32_t i = 0; i < std::min<uint32_t>(300, (n + 1) / 2); ++i) data[2 * i] ^= 0x55u;
        }
        const auto meta = nse::encode_coordinate(models[mid], at, data, n, coded.data());
        const uint32_t sel = meta.mode == nse::kNeural ? mid + 1 : 0;
        f.packed.pages.push_back({f.packed.payload.size(), meta.size, sel, meta.crc, 0});
        const uint8_t* bytes = sel ? coded.data() : data;
        f.packed.payload.insert(f.packed.payload.end(), bytes, bytes + meta.size);
    }
    return f;
}

void nonlinear_compiler_tests() {
    uint64_t evals = 0;

    // 1. 2-bit AND (rejected by legacy compile_bit_program, compiled exactly here)
    nse::Model m_and = make_2bit_and_model();
    nse::BitProgram legacy{};
    check(!nse::compile_bit_program(m_and, 0, legacy), "legacy 1-bit compiler must reject 2-bit AND");
    evals += verify_algebraic_oracle(m_and, 0, true);

    // 2. 3-bit Majority with common nonlinear subexpression merging
    nse::Model m_maj = make_3bit_majority_model();
    check(!nse::compile_bit_program(m_maj, 0, legacy), "legacy compiler must reject 3-bit majority");
    nse::AlgebraicProgram maj_prog{};
    nse::AlgebraicCompileOptions no_fuse{};
    no_fuse.allow_fused_intervals = false;
    check(nse::compile_algebraic_program(m_maj, 0, maj_prog, no_fuse), "majority compiles in hybrid mode");
    check(maj_prog.components.size() == 1 && maj_prog.components[0].weight == (-128 + 32),
          "identical nonlinear heads merge into one weighted component");
    evals += verify_algebraic_oracle(m_maj, 0, true, no_fuse);
    evals += verify_algebraic_oracle(m_maj, 0, true);

    // 3. Complement simplification (2-bit OR has 1 OFF run vs multiple or same; test 3-bit OR)
    nse::Model m_or{};
    m_or.w[1][0] = 2;
    m_or.w[1][9] = 1;
    m_or.w[1][10] = 1;
    m_or.w[1][11] = 1; // OR of bits 8,9,10: 7/8 ones, 1/8 zero -> complement has 1 run
    evals += verify_algebraic_oracle(m_or, 0, true, no_fuse);
    evals += verify_algebraic_oracle(m_or, 0, true);

    // 4. Step threshold (5-bit nonlinear -> fused piecewise-constant intervals)
    nse::Model m_step = make_step_threshold_model();
    nse::AlgebraicProgram step_prog{};
    check(nse::compile_algebraic_program(m_step, 0, step_prog), "5-bit step threshold compiles");
    check(step_prog.mode == nse::AlgebraicProgramMode::FusedIntervals ||
              step_prog.mode == nse::AlgebraicProgramMode::HybridAffineInterval,
          "5-bit step threshold uses nonlinear interval mode");
    check(step_prog.page_interval_cost <= 8, "5-bit step threshold has tiny interval cost");
    evals += verify_algebraic_oracle(m_step, 0, true);

    // 5. Algebraic cancellation: two heads with opposite weights on same nonlinear pattern
    nse::Model m_cancel{};
    // Head 0 (-128) = AND(bit 8, bit 9); Heads 1..7 (+127) = AND(bit 8, bit 9) => weight = -1
    for (uint32_t b = 0; b < 8; ++b) {
        m_cancel.w[b][0] = -1;
        m_cancel.w[b][9] = 1;
        m_cancel.w[b][10] = 1;
    }
    evals += verify_algebraic_oracle(m_cancel, 0, true, no_fuse);
    evals += verify_algebraic_oracle(m_cancel, 0, true);

    // 6. Cost-aware gate rejects high-frequency bit-0 nonlinear page when enabled
    nse::Model m_highfreq{};
    m_highfreq.w[0][0] = -1;
    m_highfreq.w[0][1] = 1;
    m_highfreq.w[0][2] = 1; // AND(bit 0, bit 1): period 4, 1024 runs per 4096 B
    nse::AlgebraicCompileOptions strict_gate{};
    strict_gate.enforce_cost_gate = true;
    strict_gate.max_page_intervals = 256;
    nse::AlgebraicProgram gated{};
    check(!nse::compile_algebraic_program(m_highfreq, 0, gated, strict_gate),
          "cost gate must reject high-frequency nonlinear head");
    evals += verify_algebraic_oracle(m_highfreq, 0, true);

    // 7. Unaligned page address rejected
    check(!nse::compile_algebraic_program(m_and, 1, gated), "unaligned address must be rejected");

    // 8. 200 seeded nonlinear + dominant-weight dense models checked exhaustively over all 4096 offsets
    std::mt19937 rng(20261210);
    uint32_t accepted = 0, rejected = 0;
    for (uint32_t t = 0; t < 200; ++t) {
        nse::Model m{};
        if (t < 100) {
            // 2..6-bit nonlinear heads with noise weights dominated by top terms
            for (auto& head : m.w) {
                const uint32_t k_cnt = 1 + (rng() % 5);
                head[0] = int16_t(int(rng() % 2001) - 1000);
                for (uint32_t j = 0; j < k_cnt; ++j) {
                    const uint32_t bit = 1 + (rng() % 12);
                    head[bit] = int16_t(int(rng() % 4001) - 2000);
                }
                // High-address terms
                for (uint32_t j = 13; j < 25; ++j) {
                    if ((rng() % 4) == 0) head[j] = int16_t(int(rng() % 501) - 250);
                }
            }
        } else if (t < 150) {
            // Dense heads with 3 dominant bits + tiny noise on remaining 9 bits
            for (auto& head : m.w) {
                for (auto& w : head) w = int16_t(int(rng() % 11) - 5);
                head[1 + (rng() % 12)] = (rng() & 1) ? 4000 : -4000;
                head[1 + (rng() % 12)] = (rng() & 1) ? 4000 : -4000;
                head[1 + (rng() % 12)] = (rng() & 1) ? 4000 : -4000;
            }
        } else {
            // Fully random 12-bit dense heads (may exceed max_head_support=8)
            for (auto& head : m.w) {
                for (auto& w : head) w = int16_t(int(rng() % 65536) - 32768);
            }
        }
        const uint64_t addr =
            t == 0 ? (UINT64_MAX - 4095) : (((uint64_t(rng()) << 32) | rng()) & ~uint64_t(4095));
        const uint64_t n = verify_algebraic_oracle(m, addr, t < 100);
        evals += n;
        if (n) ++accepted;
        else ++rejected;
    }
    check(accepted >= 100 && rejected > 0, "seeded nonlinear compiler coverage");
    std::cout << "nonlinear compiler: " << evals << " exhaustive 4096-offset checks, "
              << accepted << " accepted, " << rejected << " rejected PASS\n";
}

void nonlinear_matvec_and_gemm_tests() {
    std::mt19937 rng(424242);
    const std::vector<nse::Model> models = {
        make_2bit_and_model(), make_3bit_majority_model(), make_step_threshold_model()
    };

    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {1, 1}, {2, 1}, {4097, 1}, {31, 257}, {17, 4095}, {17, 4096}, {17, 4097}, {3, 8193}
    };
    for (const auto& s : shapes) {
        auto f = build_fixture(s.first, s.second, models, 1, rng);
        const auto prepared = nse::PreparedNonlinearMatvec::prepare(f.packed, f.rows, f.cols);
        uint64_t neural_pages = 0;
        for (const auto& pg : f.packed.pages) neural_pages += (pg.selector != 0);
        check(prepared.preparation().direct_pages == neural_pages,
              "all nonlinear coordinate pages compiled directly");
        if (neural_pages > 0) {
            check(prepared.preparation().hybrid_nonlinear_pages +
                          prepared.preparation().fused_interval_pages > 0,
                  "nonlinear modes actually exercised");
        }

        // Verify analytical estimate_work() matches actual matvec() counters 100%!
        const auto est = prepared.estimate_work();
        nse::DirectStats actual{};
        const auto y = prepared.matvec(f.x, &actual);
        check(y == compute_test::dense_oracle(f), "nonlinear matvec matches dense oracle");
        check(est.prefix_elements == actual.prefix_elements &&
                  est.interval_sums == actual.interval_sums &&
                  est.coefficient_macs == actual.coefficient_macs &&
                  est.correction_macs == actual.correction_macs &&
                  est.fallback_macs == actual.fallback_macs &&
                  est.decoded_bytes == actual.decoded_bytes &&
                  est.partials == actual.partials &&
                  est.collect_reads == actual.collect_reads &&
                  est.dense_macs == actual.dense_macs,
              "analytical estimate_work must match actual DirectStats identically");

        // Verify batched GEMM (B = 4, 16)
        for (uint32_t batch : {4u, 16u}) {
            std::vector<uint8_t> X(size_t(batch) * f.cols);
            for (auto& v : X) v = uint8_t(rng());
            nse::DirectStats gstats{};
            const auto Y = prepared.matmul_col_major(X.data(), batch, &gstats);
            const auto Y_ref = dense_matmul_oracle(f.plain, f.rows, f.cols, X.data(), batch);
            check(Y == Y_ref, "nonlinear batched GEMM matches dense oracle");
            check(gstats.dense_macs == uint64_t(f.rows) * f.cols * batch, "batch dense_macs count");
        }
    }

    // Mixed codecs (including raw + entropy + coordinate) with batched GEMM
    auto mixed = compute_test::mixed();
    const auto prep_mixed = nse::PreparedNonlinearMatvec::prepare(mixed.packed, mixed.rows, mixed.cols);
    check(prep_mixed.matvec(mixed.x) == compute_test::dense_oracle(mixed),
          "nonlinear runtime preserves mixed codec fallback parity");
    std::vector<uint8_t> X_mix(size_t(8) * mixed.cols);
    for (auto& v : X_mix) v = uint8_t(rng());
    nse::DirectStats mix_stats{};
    const auto Y_mix = prep_mixed.matmul_col_major(X_mix.data(), 8, &mix_stats);
    check(Y_mix == dense_matmul_oracle(mixed.plain, mixed.rows, mixed.cols, X_mix.data(), 8),
          "mixed codec batched GEMM parity");
    // Fallback pages decoded once across the entire batch of 8!
    check(mix_stats.decoded_bytes == 8719, "fallback pages decoded once per batch");

    // INT64 overflow safety beyond INT32_MAX
    nse::Model neg_const{};
    neg_const.w[0][0] = 1; // predicts -128 everywhere
    auto big = build_fixture(1, 131073, {neg_const}, 0, rng);
    big.x.assign(big.cols, 128); // -128 * -128 = +16384 per element -> > 2.14e9
    const auto prep_big = nse::PreparedNonlinearMatvec::prepare(big.packed, big.rows, big.cols);
    const auto y_big = prep_big.matvec(big.x);
    check(y_big == compute_test::dense_oracle(big) && y_big[0] > INT32_MAX,
          "INT64 accumulation exceeds INT32_MAX safely");

    // Corruption rejection
    for (size_t p = 0; p < mixed.packed.pages.size(); ++p) {
        auto bad = mixed.packed;
        bad.pages[p].crc ^= 1;
        rejects([&] { nse::PreparedNonlinearMatvec::prepare(bad, mixed.rows, mixed.cols); },
                "corrupted page CRC rejected");
    }

    std::cout << "nonlinear matvec & batched GEMM: 8 boundary shapes, mixed codecs, INT64, CRC PASS\n";
}

void zero_materialization_dispatch_tests() {
    std::mt19937 rng(77777);

    nse::Model zero_m{};
    auto sparse = build_fixture(512, 256, {zero_m}, 0, rng);
    const auto zd = nse::ZeroMaterializationDispatch::prepare(sparse.packed, sparse.rows, sparse.cols);
    check(zd.route() == nse::ComputeRoute::Direct, "zero/sparse selects Direct");
    check(zd.dispatch_stats().skipped_full_materialization,
          "zero/sparse provably skips full plaintext materialization");
    check(zd.dispatch_stats().peak_prepare_extra_bytes == 0, "zero extra materialization bytes");
    check(zd.matvec(sparse.x) == compute_test::dense_oracle(sparse), "zero-mat dispatch exact parity");

    auto nl = build_fixture(256, 256, {make_2bit_and_model()}, 1, rng);
    const auto nd = nse::ZeroMaterializationDispatch::prepare(nl.packed, nl.rows, nl.cols);
    check(nd.matvec(nl.x) == compute_test::dense_oracle(nl), "nonlinear dispatch exact parity");

    uint64_t min_budget = UINT64_MAX;
    for (const auto& e : nd.estimates()) {
        min_budget = std::min(min_budget, e.working_bytes);
    }
    const auto nd_tight =
        nse::ZeroMaterializationDispatch::prepare(nl.packed, nl.rows, nl.cols, {min_budget});
    check(nd_tight.working_bytes() <= min_budget, "tight budget honors cap");
    check(nd_tight.matvec(nl.x) == compute_test::dense_oracle(nl), "tight budget nonlinear exact parity");
    rejects([&] {
        nse::ZeroMaterializationDispatch::prepare(nl.packed, nl.rows, nl.cols, {min_budget - 1});
    }, "impossible budget rejected");

    const auto prep_nl = nse::PreparedNonlinearMatvec::prepare(nl.packed, nl.rows, nl.cols);
    const auto w_nl = prep_nl.estimate_work();
    nse::NonlinearGpuSimConfig cfg{};
    const auto sim1 = nse::simulate_nonlinear_gpu(prep_nl.preparation(), w_nl, nl.rows, nl.cols, 1, cfg);
    check(sim1.occupancy_direct > 0.0 && sim1.occupancy_direct <= 1.0, "valid GPU occupancy");
    check(sim1.direct_hbm_bytes < sim1.dense_hbm_bytes, "nonlinear direct reduces simulated HBM traffic");
    check(sim1.speedup_overlap > 0.0 && sim1.speedup_additive > 0.0, "positive simulated speedup");

    std::cout << "zero-materialization dispatch & GPU sim: early-exit proof, budgets, parity PASS\n";
}

} // namespace

int main() {
    try {
        nonlinear_compiler_tests();
        nonlinear_matvec_and_gemm_tests();
        zero_materialization_dispatch_tests();
        std::cout << "nonlinear compute PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nonlinear compute FAIL: " << e.what() << '\n';
        return 1;
    }
}
