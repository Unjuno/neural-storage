#pragma once
#include "bit_program.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace nse {

// Exact half-open periodic interval [begin, end) inside [0, period) with signed value.
// Fixed 8-byte in-memory record (not a wire format).
struct IntervalRun {
    uint16_t begin = 0;
    uint16_t end = 0;
    int16_t value = 0;
    uint16_t reserved = 0;
};
static_assert(sizeof(IntervalRun) == 8, "IntervalRun ABI");

// One merged periodic binary indicator component with a signed weight.
// Within each period T (a power of two in [2, 4096]), the indicator is 1 on
// the disjoint sorted half-open intervals in `runs`, and 0 elsewhere.
struct NonlinearComponent {
    uint16_t period = 1;
    uint16_t support_mask = 0;
    int16_t weight = 0;
    std::vector<std::pair<uint16_t, uint16_t>> runs;

    bool operator==(const NonlinearComponent& o) const {
        return period == o.period && support_mask == o.support_mask &&
               weight == o.weight && runs == o.runs;
    }
    bool operator<(const NonlinearComponent& o) const {
        return std::tie(period, support_mask, weight, runs) <
               std::tie(o.period, o.support_mask, o.weight, o.runs);
    }
};

enum class AlgebraicProgramMode : uint8_t {
    AffineOnly = 0,
    HybridAffineInterval = 1,
    FusedIntervals = 2
};

struct AlgebraicCompileOptions {
    // Maximum essential-bit support size per nonlinear threshold head (<= 12).
    // 8 permits exact truth-table proof over up to 2^8 = 256 assignments per head.
    uint32_t max_head_support = 8;
    // Allow fusing all heads into a single nonzero piecewise-constant interval list
    // when strictly fewer interval sums per 4096-byte page are required.
    bool allow_fused_intervals = true;
    // Cost-aware compilation gate: reject programs whose per-page (4096 B)
    // interval-sum count exceeds max_page_intervals when enforce_cost_gate is true.
    bool enforce_cost_gate = false;
    uint32_t max_page_intervals = 2048;
};

// Exact algebraic-interval representation of all 8 coordinate predictor heads
// over a 4096-byte aligned page. Guarantees exact equality with
// signed_byte(coordinate_predict(model, page_address + t)) for every t in [0, 4096).
struct AlgebraicProgram {
    AlgebraicProgramMode mode = AlgebraicProgramMode::AffineOnly;
    BitProgram affine{};
    uint16_t period = 1;
    uint16_t support_mask = 0;
    uint32_t page_interval_cost = 0;
    std::vector<NonlinearComponent> components;
    std::vector<IntervalRun> fused_runs;

    bool operator==(const AlgebraicProgram& o) const {
        if (mode != o.mode || period != o.period || support_mask != o.support_mask) return false;
        if (affine.constant != o.affine.constant || affine.mask != o.affine.mask) return false;
        for (uint32_t k = 0; k < kPageBits; ++k) {
            if (affine.coefficient[k] != o.affine.coefficient[k]) return false;
        }
        if (components != o.components) return false;
        if (fused_runs.size() != o.fused_runs.size()) return false;
        for (size_t i = 0; i < fused_runs.size(); ++i) {
            if (fused_runs[i].begin != o.fused_runs[i].begin ||
                fused_runs[i].end != o.fused_runs[i].end ||
                fused_runs[i].value != o.fused_runs[i].value) return false;
        }
        return true;
    }

    bool operator<(const AlgebraicProgram& o) const {
        if (mode != o.mode) return mode < o.mode;
        if (period != o.period) return period < o.period;
        if (support_mask != o.support_mask) return support_mask < o.support_mask;
        if (affine.constant != o.affine.constant) return affine.constant < o.affine.constant;
        if (affine.mask != o.affine.mask) return affine.mask < o.affine.mask;
        for (uint32_t k = 0; k < kPageBits; ++k) {
            if (affine.coefficient[k] != o.affine.coefficient[k]) {
                return affine.coefficient[k] < o.affine.coefficient[k];
            }
        }
        if (components != o.components) return components < o.components;
        if (fused_runs.size() != o.fused_runs.size()) return fused_runs.size() < o.fused_runs.size();
        for (size_t i = 0; i < fused_runs.size(); ++i) {
            auto a = std::tie(fused_runs[i].begin, fused_runs[i].end, fused_runs[i].value);
            auto b = std::tie(o.fused_runs[i].begin, o.fused_runs[i].end, o.fused_runs[i].value);
            if (a != b) return a < b;
        }
        return false;
    }
};

namespace nonlinear_detail {

struct ReducedHead {
    uint32_t support_count = 0;
    uint8_t bits[kPageBits]{};
    // Truth table indexed by bit-order `bits[0..support_count-1]`.
    std::vector<uint8_t> table;
};

// Theorem 1 (Exact Essential-Bit Support Reduction):
// Sort nonzero low-address weights by |w| descending. If the first s weights
// determine the strict-positive threshold (> 0) for all 2^s assignments even
// against worst-case tail radius R_tail(s) = sum_{j>=s} |w_j|, then all
// remaining bits provably cannot affect h_b(t) on any offset t in [0, 4096).
// Dummy variables in the retained set are then eliminated exactly.
inline bool reduce_head_support(const PageHead& h, uint32_t max_support, ReducedHead& out) {
    out = ReducedHead{};
    if (max_support > kPageBits) max_support = kPageBits;

    struct Term {
        int32_t weight;
        int32_t abs_weight;
        uint8_t bit;
    };
    Term terms[kPageBits]{};
    for (uint32_t j = 0; j < h.count; ++j) {
        const int32_t w = h.weight[j];
        terms[j] = {w, w < 0 ? -w : w, h.bit[j]};
    }
    std::sort(terms, terms + h.count, [](const Term& a, const Term& b) {
        if (a.abs_weight != b.abs_weight) return a.abs_weight > b.abs_weight;
        return a.bit < b.bit;
    });

    int32_t suffix_radius[kPageBits + 1]{};
    for (uint32_t j = h.count; j > 0; --j) {
        suffix_radius[j - 1] = suffix_radius[j] + terms[j - 1].abs_weight;
    }

    const uint32_t limit = std::min<uint32_t>(h.count, max_support);
    bool proven = false;
    uint32_t chosen_s = 0;
    std::vector<uint8_t> tt;

    for (uint32_t s = 0; s <= limit; ++s) {
        const int32_t tail = suffix_radius[s];
        const uint32_t states = 1u << s;
        tt.resize(states);
        bool all_decided = true;
        for (uint32_t mask = 0; mask < states; ++mask) {
            int32_t score = h.bias;
            for (uint32_t j = 0; j < s; ++j) {
                score += ((mask >> j) & 1u) ? terms[j].weight : -terms[j].weight;
            }
            if (score - tail > 0) {
                tt[mask] = 1;
            } else if (score + tail <= 0) {
                tt[mask] = 0;
            } else {
                all_decided = false;
                break;
            }
        }
        if (all_decided) {
            proven = true;
            chosen_s = s;
            break;
        }
    }
    if (!proven) return false;

    uint8_t cur_bits[kPageBits]{};
    for (uint32_t j = 0; j < chosen_s; ++j) cur_bits[j] = terms[j].bit;
    uint32_t cur_s = chosen_s;

    // Exact dummy-variable elimination: remove any bit whose flip never changes tt.
    for (uint32_t j = 0; j < cur_s;) {
        const uint32_t bit_mask = 1u << j;
        const uint32_t states = 1u << cur_s;
        bool dummy = true;
        for (uint32_t m = 0; m < states; ++m) {
            if ((m & bit_mask) == 0 && tt[m] != tt[m | bit_mask]) {
                dummy = false;
                break;
            }
        }
        if (dummy) {
            const uint32_t next_states = states >> 1;
            std::vector<uint8_t> next_tt(next_states);
            for (uint32_t m = 0; m < next_states; ++m) {
                const uint32_t low = m & (bit_mask - 1u);
                const uint32_t high = (m & ~(bit_mask - 1u)) << 1;
                next_tt[m] = tt[high | low];
            }
            tt = std::move(next_tt);
            for (uint32_t k = j + 1; k < cur_s; ++k) cur_bits[k - 1] = cur_bits[k];
            --cur_s;
        } else {
            ++j;
        }
    }

    // Reorder retained support bits in ascending bit-index order for canonical representation.
    uint32_t order[kPageBits]{};
    for (uint32_t j = 0; j < cur_s; ++j) order[j] = j;
    std::sort(order, order + cur_s, [&](uint32_t a, uint32_t b) {
        return cur_bits[a] < cur_bits[b];
    });
    const uint32_t states = 1u << cur_s;
    out.support_count = cur_s;
    for (uint32_t j = 0; j < cur_s; ++j) out.bits[j] = cur_bits[order[j]];
    out.table.resize(states);
    for (uint32_t new_m = 0; new_m < states; ++new_m) {
        uint32_t old_m = 0;
        for (uint32_t j = 0; j < cur_s; ++j) {
            if ((new_m >> j) & 1u) old_m |= (1u << order[j]);
        }
        out.table[new_m] = tt[old_m];
    }
    return true;
}

inline uint8_t eval_reduced_head(const ReducedHead& rh, uint32_t offset) {
    uint32_t idx = 0;
    for (uint32_t j = 0; j < rh.support_count; ++j) {
        if ((offset >> rh.bits[j]) & 1u) idx |= (1u << j);
    }
    return rh.table[idx];
}

inline uint16_t period_from_mask(uint16_t mask) {
    for (uint32_t j = kPageBits; j > 0; --j) {
        if (mask & (1u << (j - 1))) return uint16_t(1u << j);
    }
    return 1;
}

inline uint32_t min_granularity_from_mask(uint16_t mask) {
    if (!mask) return kPageSize;
    for (uint32_t j = 0; j < kPageBits; ++j) {
        if (mask & (1u << j)) return 1u << j;
    }
    return 1;
}

inline uint32_t estimate_hybrid_page_intervals(const BitProgram& affine,
                                               const std::vector<NonlinearComponent>& comps) {
    uint32_t cost = affine.constant ? 1u : 0u;
    for (uint32_t k = 0; k < kPageBits; ++k) {
        if (affine.coefficient[k]) {
            cost += uint32_t(kPageSize >> (k + 1));
        }
    }
    for (const auto& c : comps) {
        cost += uint32_t(c.runs.size()) * uint32_t(kPageSize / c.period);
    }
    return cost;
}

} // namespace nonlinear_detail

// Exact evaluation of a compiled AlgebraicProgram at page_offset in [0, 4096).
inline int eval_algebraic_program(const AlgebraicProgram& prog, uint32_t page_offset) {
    if (prog.mode == AlgebraicProgramMode::FusedIntervals) {
        const uint32_t t = page_offset & uint32_t(prog.period - 1u);
        // Binary search on sorted disjoint intervals.
        size_t lo = 0, hi = prog.fused_runs.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            const auto& r = prog.fused_runs[mid];
            if (t < r.begin) {
                hi = mid;
            } else if (t >= r.end) {
                lo = mid + 1;
            } else {
                return r.value;
            }
        }
        return 0;
    }
    int value = eval_bit_program(prog.affine, page_offset);
    for (const auto& c : prog.components) {
        const uint32_t t = page_offset & uint32_t(c.period - 1u);
        size_t lo = 0, hi = c.runs.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (t < c.runs[mid].first) {
                hi = mid;
            } else if (t >= c.runs[mid].second) {
                lo = mid + 1;
            } else {
                value += c.weight;
                break;
            }
        }
    }
    return value;
}

// Compile an arbitrary coordinate model on a 4096-byte aligned page into an exact
// AlgebraicProgram. Preserves 100% equivalence with coordinate_predict(model, page_address + t)
// for all t in [0, 4096). On failure, resets `out` and returns false.
inline bool compile_algebraic_program(const Model& model, uint64_t page_address,
                                      AlgebraicProgram& out,
                                      AlgebraicCompileOptions options = {}) {
    out = AlgebraicProgram{};
    if (page_address % kPageSize) return false;

    AlgebraicProgram candidate{};
    uint16_t all_support = 0;

    for (uint32_t b = 0; b < kBits; ++b) {
        const PageHead h = make_page_head(model, b, page_address);
        const int weight = b ? int(1u << (7 - b)) : -128;

        nonlinear_detail::ReducedHead rh;
        if (!nonlinear_detail::reduce_head_support(h, options.max_head_support, rh)) {
            return false;
        }

        if (rh.support_count == 0) {
            if (rh.table[0]) {
                candidate.affine.constant = int16_t(int(candidate.affine.constant) + weight);
            }
            continue;
        }
        if (rh.support_count == 1) {
            const int low = rh.table[0];
            const int high = rh.table[1];
            const uint32_t k = rh.bits[0];
            candidate.affine.constant = int16_t(int(candidate.affine.constant) + weight * low);
            candidate.affine.coefficient[k] =
                int16_t(int(candidate.affine.coefficient[k]) + weight * (high - low));
            continue;
        }

        // Nonlinear head (support_count >= 2): build exact periodic ON and OFF interval lists.
        uint16_t mask = 0;
        for (uint32_t j = 0; j < rh.support_count; ++j) mask |= uint16_t(1u << rh.bits[j]);
        const uint16_t T = nonlinear_detail::period_from_mask(mask);
        const uint32_t step = uint32_t(1u << rh.bits[0]);

        std::vector<std::pair<uint16_t, uint16_t>> runs_pos, runs_neg;
        bool in_pos = false, in_neg = false;
        uint16_t pos_start = 0, neg_start = 0;
        for (uint32_t t = 0; t < T; t += step) {
            const uint8_t v = nonlinear_detail::eval_reduced_head(rh, t);
            if (v) {
                if (!in_pos) { pos_start = uint16_t(t); in_pos = true; }
                if (in_neg) { runs_neg.emplace_back(neg_start, uint16_t(t)); in_neg = false; }
            } else {
                if (!in_neg) { neg_start = uint16_t(t); in_neg = true; }
                if (in_pos) { runs_pos.emplace_back(pos_start, uint16_t(t)); in_pos = false; }
            }
        }
        if (in_pos) runs_pos.emplace_back(pos_start, T);
        if (in_neg) runs_neg.emplace_back(neg_start, T);

        // Complement algebraic simplification: use fewer runs by folding W_b into constant.
        int16_t comp_weight = int16_t(weight);
        std::vector<std::pair<uint16_t, uint16_t>> chosen_runs;
        if (runs_neg.size() < runs_pos.size()) {
            candidate.affine.constant = int16_t(int(candidate.affine.constant) + weight);
            comp_weight = int16_t(-weight);
            chosen_runs = std::move(runs_neg);
        } else {
            chosen_runs = std::move(runs_pos);
        }

        // Common Nonlinear Subexpression Elimination: merge identical periodic interval patterns.
        bool merged = false;
        for (auto it = candidate.components.begin(); it != candidate.components.end(); ++it) {
            if (it->period == T && it->runs == chosen_runs) {
                it->weight = int16_t(int(it->weight) + int(comp_weight));
                if (it->weight == 0) {
                    candidate.components.erase(it);
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            NonlinearComponent comp;
            comp.period = T;
            comp.support_mask = mask;
            comp.weight = comp_weight;
            comp.runs = std::move(chosen_runs);
            candidate.components.push_back(std::move(comp));
        }
    }

    // Finalize affine mask and overall support mask.
    candidate.affine.mask = 0;
    for (uint32_t k = 0; k < kPageBits; ++k) {
        if (candidate.affine.coefficient[k]) {
            candidate.affine.mask |= uint16_t(1u << k);
        }
    }
    all_support = candidate.affine.mask;
    for (const auto& c : candidate.components) all_support |= c.support_mask;

    // Canonicalize component order for deterministic deduplication across pages.
    std::sort(candidate.components.begin(), candidate.components.end());

    candidate.support_mask = all_support;
    candidate.period = nonlinear_detail::period_from_mask(all_support);
    candidate.mode = candidate.components.empty()
                         ? AlgebraicProgramMode::AffineOnly
                         : AlgebraicProgramMode::HybridAffineInterval;

    const uint32_t hybrid_cost =
        nonlinear_detail::estimate_hybrid_page_intervals(candidate.affine, candidate.components);
    candidate.page_interval_cost = hybrid_cost;

    // Optionally test FusedIntervals (single nonzero piecewise-constant run list over period T).
    // Select only if strictly fewer interval sums per 4096-byte page than Hybrid/Affine.
    if (options.allow_fused_intervals && all_support != 0) {
        const uint16_t T = candidate.period;
        const uint32_t step = nonlinear_detail::min_granularity_from_mask(all_support);
        std::vector<IntervalRun> fused;
        bool open = false;
        IntervalRun cur{};
        for (uint32_t t = 0; t < T; t += step) {
            const int v = eval_algebraic_program(candidate, t);
            if (v == 0) {
                if (open) {
                    cur.end = uint16_t(t);
                    fused.push_back(cur);
                    open = false;
                }
            } else {
                if (open && cur.value == v) {
                    continue;
                }
                if (open) {
                    cur.end = uint16_t(t);
                    fused.push_back(cur);
                }
                cur = {uint16_t(t), uint16_t(t + step), int16_t(v), 0};
                open = true;
            }
        }
        if (open) {
            cur.end = T;
            fused.push_back(cur);
        }
        const uint32_t fused_cost = uint32_t(fused.size()) * uint32_t(kPageSize / T);
        if (fused_cost < hybrid_cost) {
            candidate.mode = AlgebraicProgramMode::FusedIntervals;
            candidate.affine = BitProgram{};
            candidate.components.clear();
            candidate.fused_runs = std::move(fused);
            candidate.page_interval_cost = fused_cost;
        }
    }

    if (options.enforce_cost_gate && candidate.page_interval_cost > options.max_page_intervals) {
        return false;
    }

    out = std::move(candidate);
    return true;
}

} // namespace nse
