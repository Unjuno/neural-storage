#pragma once
#include "dispatch.h"
#include "nonlinear_program.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace nse {

struct NonlinearPreparationStats {
    uint64_t verified_bytes = 0, verified_pages = 0;
    uint64_t affine_pages = 0, hybrid_nonlinear_pages = 0, fused_interval_pages = 0;
    uint64_t direct_pages = 0, fallback_pages = 0;
    uint64_t programs = 0, queries = 0, corrections = 0, total_interval_runs = 0;
    uint64_t query_index_bytes = 0, query_runs = 0;
    uint64_t packed_bytes = 0, resident_bytes = 0, workspace_bytes = 0;
    uint64_t working_set_bytes = 0, dense_working_set_bytes = 0;
};

// Exact direct compute over admitted coordinate neural storage supporting
// arbitrary nonlinear threshold heads (compiled via AlgebraicProgram),
// single-vector matvec (B=1) and batched GEMM (Y = A * X, B >= 1), and
// zero-dummy-execution analytical work estimation.
//
// Integrity contract: identical to PreparedMatvec (all pages CRC-verified at
// admission into a private owned immutable snapshot; hot calls trust the
// immutable snapshot and always build fresh input-vector prefix summaries).
class PreparedNonlinearMatvec {
    static constexpr uint32_t kFallback = UINT32_MAX;
    struct Correction { uint16_t offset; int16_t delta; };
    struct PagePlan { uint64_t correction_begin; uint32_t correction_count, program; };
    struct QueryRun { uint64_t end; uint32_t query, reserved; };
    struct Query {
        uint32_t program, phase, begin, end;
        bool operator<(const Query& q) const {
            return std::tie(program, phase, begin, end) < std::tie(q.program, q.phase, q.begin, q.end);
        }
    };
    static_assert(sizeof(Correction) == 4, "Correction ABI");
    static_assert(sizeof(PagePlan) == 16, "PagePlan ABI");
    static_assert(sizeof(QueryRun) == 16, "QueryRun ABI");
    static_assert(sizeof(Query) == 16, "Query ABI");

    PackedMatrix snapshot_;
    uint32_t rows_ = 0, cols_ = 0;
    bool needs_prefix_ = false, needs_collection_ = true;
    std::vector<AlgebraicProgram> programs_;
    std::vector<PagePlan> pages_;
    std::vector<Query> queries_;
    std::vector<uint32_t> segment_queries_;
    std::vector<QueryRun> query_runs_;
    std::vector<Correction> corrections_;
    NonlinearPreparationStats preparation_;

    PreparedNonlinearMatvec() = default;

    template <class T>
    static uint64_t array_bytes(const std::vector<T>& v) {
        if (v.size() > UINT64_MAX / sizeof(T)) {
            throw std::overflow_error("nonlinear direct array byte overflow");
        }
        return uint64_t(v.size()) * sizeof(T);
    }

    static uint64_t int64_bytes(uint64_t count) {
        if (count > SIZE_MAX / sizeof(int64_t)) {
            throw std::overflow_error("nonlinear direct workspace exceeds addressable size");
        }
        return count * sizeof(int64_t);
    }

    static uint64_t program_storage_bytes(const AlgebraicProgram& p) {
        uint64_t bytes = sizeof(BitProgram) + 16; // mode, period, support_mask, overhead
        bytes = checked_byte_add(bytes, uint64_t(p.fused_runs.size()) * sizeof(IntervalRun));
        for (const auto& c : p.components) {
            bytes = checked_byte_add(bytes, 16 + uint64_t(c.runs.size()) * 4);
        }
        return bytes;
    }

    static bool decode_trusted(const TileAccess& a, uint8_t* tile) {
        if (a.meta.mode == kRaw) {
            for (uint32_t i = 0; i < a.length; ++i) tile[i] = a.payload[i];
            return true;
        }
        if (a.type == kEntropyModel) {
            return decode_page_body(*a.model, a.payload, a.meta, tile, a.length);
        }
        PageHead heads[kBits];
        for (uint32_t b = 0; b < kBits; ++b) heads[b] = make_page_head(*a.model, b, a.address);
        for (uint32_t i = 0; i < a.length; ++i) tile[i] = predict_page(heads, i);
        return apply_coordinate_residual(a.payload, a.meta, tile, a.length);
    }

    // Count exact interval sums and coefficient MACs for one query without running on input.
    void count_query_work(const Query& q, uint64_t& interval_sums, uint64_t& coefficient_macs) const {
        const AlgebraicProgram& p = programs_[q.program];
        const uint64_t first = uint64_t(q.phase) + q.begin;
        const uint64_t last = uint64_t(q.phase) + q.end;

        if (p.mode == AlgebraicProgramMode::FusedIntervals) {
            const uint64_t T = p.period;
            const uint64_t k_start = first / T;
            const uint64_t k_end = (last - 1) / T;
            for (const auto& run : p.fused_runs) {
                bool touched = false;
                for (uint64_t k = k_start; k <= k_end; ++k) {
                    const uint64_t base = k * T;
                    const uint64_t lo = std::max(first, base + run.begin);
                    const uint64_t hi = std::min(last, base + run.end);
                    if (lo < hi) {
                        ++interval_sums;
                        touched = true;
                    }
                }
                if (touched) ++coefficient_macs;
            }
            return;
        }

        if (p.affine.constant) {
            ++interval_sums;
            ++coefficient_macs;
        }
        for (uint32_t bit = 0; bit < kPageBits; ++bit) {
            if (!p.affine.coefficient[bit]) continue;
            const uint64_t half = uint64_t(1) << bit;
            const uint64_t period = 2 * half;
            for (uint64_t at = (first / period) * period + half; at < last; at += period) {
                const uint64_t lo = std::max(first, at);
                const uint64_t hi = std::min(last, at + half);
                if (lo < hi) ++interval_sums;
            }
            ++coefficient_macs;
        }
        for (const auto& comp : p.components) {
            const uint64_t T = comp.period;
            const uint64_t k_start = first / T;
            const uint64_t k_end = (last - 1) / T;
            for (const auto& run : comp.runs) {
                for (uint64_t k = k_start; k <= k_end; ++k) {
                    const uint64_t base = k * T;
                    const uint64_t lo = std::max(first, base + run.first);
                    const uint64_t hi = std::min(last, base + run.second);
                    if (lo < hi) ++interval_sums;
                }
            }
            ++coefficient_macs;
        }
    }

    int64_t evaluate_query(const Query& q, const int64_t* prefix, DirectStats& work) const {
        const AlgebraicProgram& p = programs_[q.program];
        const uint64_t first = uint64_t(q.phase) + q.begin;
        const uint64_t last = uint64_t(q.phase) + q.end;
        int64_t value = 0;

        if (p.mode == AlgebraicProgramMode::FusedIntervals) {
            const uint64_t T = p.period;
            const uint64_t k_start = first / T;
            const uint64_t k_end = (last - 1) / T;
            for (const auto& run : p.fused_runs) {
                int64_t sum = 0;
                bool touched = false;
                for (uint64_t k = k_start; k <= k_end; ++k) {
                    const uint64_t base = k * T;
                    const uint64_t lo = std::max(first, base + run.begin);
                    const uint64_t hi = std::min(last, base + run.end);
                    if (lo < hi) {
                        sum += prefix[size_t(hi - q.phase)] - prefix[size_t(lo - q.phase)];
                        ++work.interval_sums;
                        touched = true;
                    }
                }
                if (touched) {
                    value += int64_t(run.value) * sum;
                    ++work.coefficient_macs;
                }
            }
            return value;
        }

        if (p.affine.constant) {
            value = int64_t(p.affine.constant) * (prefix[q.end] - prefix[q.begin]);
            ++work.interval_sums;
            ++work.coefficient_macs;
        }
        for (uint32_t bit = 0; bit < kPageBits; ++bit) {
            if (!p.affine.coefficient[bit]) continue;
            const uint64_t half = uint64_t(1) << bit;
            const uint64_t period = 2 * half;
            int64_t sum = 0;
            for (uint64_t at = (first / period) * period + half; at < last; at += period) {
                const uint64_t lo = std::max(first, at);
                const uint64_t hi = std::min(last, at + half);
                if (lo < hi) {
                    sum += prefix[size_t(hi - q.phase)] - prefix[size_t(lo - q.phase)];
                    ++work.interval_sums;
                }
            }
            value += int64_t(p.affine.coefficient[bit]) * sum;
            ++work.coefficient_macs;
        }
        for (const auto& comp : p.components) {
            const uint64_t T = comp.period;
            const uint64_t k_start = first / T;
            const uint64_t k_end = (last - 1) / T;
            int64_t sum = 0;
            for (const auto& run : comp.runs) {
                for (uint64_t k = k_start; k <= k_end; ++k) {
                    const uint64_t base = k * T;
                    const uint64_t lo = std::max(first, base + run.first);
                    const uint64_t hi = std::min(last, base + run.second);
                    if (lo < hi) {
                        sum += prefix[size_t(hi - q.phase)] - prefix[size_t(lo - q.phase)];
                        ++work.interval_sums;
                    }
                }
            }
            value += int64_t(comp.weight) * sum;
            ++work.coefficient_macs;
        }
        return value;
    }

public:
    PreparedNonlinearMatvec(const PreparedNonlinearMatvec&) = delete;
    PreparedNonlinearMatvec& operator=(const PreparedNonlinearMatvec&) = delete;
    PreparedNonlinearMatvec(PreparedNonlinearMatvec&& other) noexcept { *this = std::move(other); }
    PreparedNonlinearMatvec& operator=(PreparedNonlinearMatvec&& other) noexcept {
        if (this != &other) {
            snapshot_ = std::move(other.snapshot_);
            rows_ = other.rows_;
            cols_ = other.cols_;
            needs_prefix_ = other.needs_prefix_;
            needs_collection_ = other.needs_collection_;
            programs_ = std::move(other.programs_);
            pages_ = std::move(other.pages_);
            queries_ = std::move(other.queries_);
            segment_queries_ = std::move(other.segment_queries_);
            query_runs_ = std::move(other.query_runs_);
            corrections_ = std::move(other.corrections_);
            preparation_ = other.preparation_;
            other.rows_ = 0;
            other.cols_ = 0;
        }
        return *this;
    }

    static PreparedNonlinearMatvec prepare(const PackedMatrix& source, uint32_t rows, uint32_t cols,
                                           AlgebraicCompileOptions options = {}) {
        (void)plan_upload(source, rows, cols);
        PreparedNonlinearMatvec out;
        out.snapshot_ = source;
        out.rows_ = rows;
        out.cols_ = cols;
        const auto allocation = plan_upload(out.snapshot_, rows, cols);
        const auto v = out.snapshot_.view();
        const auto shared = plan_page_shared(allocation, rows);
        (void)int64_bytes(uint64_t(cols) + 1);
        out.pages_.reserve(size_t(v.page_count));

        std::map<AlgebraicProgram, uint32_t> program_ids;
        std::map<Query, uint32_t> query_ids;
        uint8_t tile[kPageSize];

        for (uint64_t page = 0; page < v.page_count; ++page) {
            TileAccess a{};
            if (!access_tile(v, page, a) || !decode_tile_fast_cpu(a, tile)) {
                throw std::invalid_argument("nonlinear admission: page structure or CRC rejected");
            }
            out.preparation_.verified_bytes += a.length;
            ++out.preparation_.verified_pages;

            PagePlan plan{uint64_t(out.corrections_.size()), 0, kFallback};
            AlgebraicProgram program{};
            if (a.meta.mode == kNeural && a.type == kCoordinateModel &&
                compile_algebraic_program(*a.model, a.address, program, options)) {
                auto found = program_ids.find(program);
                if (found == program_ids.end()) {
                    if (out.programs_.size() >= kFallback) {
                        throw std::overflow_error("too many nonlinear direct programs");
                    }
                    const uint32_t id = uint32_t(out.programs_.size());
                    out.programs_.push_back(program);
                    found = program_ids.emplace(std::move(program), id).first;
                }
                plan.program = found->second;
                ++out.preparation_.direct_pages;
                const auto& compiled = out.programs_[plan.program];
                if (compiled.mode == AlgebraicProgramMode::AffineOnly) {
                    ++out.preparation_.affine_pages;
                } else if (compiled.mode == AlgebraicProgramMode::HybridAffineInterval) {
                    ++out.preparation_.hybrid_nonlinear_pages;
                } else {
                    ++out.preparation_.fused_interval_pages;
                }
                for (uint32_t i = 0; i < a.length; ++i) {
                    const int delta = signed_byte(tile[i]) - eval_algebraic_program(compiled, i);
                    if (delta) {
                        out.corrections_.push_back({uint16_t(i), int16_t(delta)});
                        ++plan.correction_count;
                    }
                }
            } else {
                ++out.preparation_.fallback_pages;
            }

            const uint64_t end = a.address + a.length;
            for (uint64_t row = a.address / cols; row <= (end - 1) / cols; ++row) {
                const uint64_t start = row * cols;
                const uint64_t lo = std::max(start, a.address);
                const uint64_t hi = std::min(start + cols, end);
                uint32_t id = kFallback;
                if (plan.program != kFallback) {
                    const auto& p = out.programs_[plan.program];
                    const Query query{plan.program, uint32_t(start % p.period),
                                      uint32_t(lo - start), uint32_t(hi - start)};
                    auto found = query_ids.find(query);
                    if (found == query_ids.end()) {
                        if (out.queries_.size() >= kFallback) {
                            throw std::overflow_error("too many nonlinear direct queries");
                        }
                        const uint32_t next = uint32_t(out.queries_.size());
                        out.queries_.push_back(query);
                        found = query_ids.emplace(query, next).first;
                    }
                    id = found->second;
                    const bool nonzero = (p.mode == AlgebraicProgramMode::FusedIntervals)
                                             ? !p.fused_runs.empty()
                                             : (p.affine.constant != 0 || p.affine.mask != 0 ||
                                                !p.components.empty());
                    out.needs_prefix_ = out.needs_prefix_ || nonzero;
                }
                out.segment_queries_.push_back(id);
            }
            out.pages_.push_back(plan);
        }

        out.needs_collection_ = out.segment_queries_.size() != rows;
        size_t runs = 0;
        for (size_t i = 0; i < out.segment_queries_.size(); ++i) {
            if (!i || out.segment_queries_[i] != out.segment_queries_[i - 1]) ++runs;
        }
        if (runs <= (SIZE_MAX / sizeof(QueryRun)) &&
            uint64_t(runs) * sizeof(QueryRun) < array_bytes(out.segment_queries_)) {
            out.query_runs_.reserve(runs);
            for (size_t i = 0; i < out.segment_queries_.size(); ++i) {
                const auto q = out.segment_queries_[i];
                if (out.query_runs_.empty() || out.query_runs_.back().query != q) {
                    out.query_runs_.push_back({uint64_t(i) + 1, q, 0});
                } else {
                    out.query_runs_.back().end = uint64_t(i) + 1;
                }
            }
            std::vector<uint32_t>().swap(out.segment_queries_);
        }

        auto& info = out.preparation_;
        info.programs = out.programs_.size();
        info.queries = out.queries_.size();
        info.corrections = out.corrections_.size();
        info.query_index_bytes =
            checked_byte_add(array_bytes(out.segment_queries_), array_bytes(out.query_runs_));
        info.query_runs = out.query_runs_.size();
        info.packed_bytes = allocation.packed_bytes;
        info.dense_working_set_bytes = allocation.dense_bytes;

        uint64_t prog_bytes = 0;
        for (const auto& p : out.programs_) {
            prog_bytes = checked_byte_add(prog_bytes, program_storage_bytes(p));
            info.total_interval_runs += p.fused_runs.size();
            for (const auto& c : p.components) info.total_interval_runs += c.runs.size();
        }
        info.resident_bytes = allocation.packed_bytes;
        for (uint64_t bytes : {prog_bytes, array_bytes(out.pages_), array_bytes(out.queries_),
                               info.query_index_bytes, array_bytes(out.corrections_)}) {
            info.resident_bytes = checked_byte_add(info.resident_bytes, bytes);
        }
        info.workspace_bytes = checked_byte_add(
            int64_bytes(out.queries_.size()), out.needs_collection_ ? shared.partial_bytes : 0);
        if (out.needs_prefix_) {
            info.workspace_bytes = checked_byte_add(info.workspace_bytes, int64_bytes(uint64_t(cols) + 1));
        }
        info.working_set_bytes = checked_byte_add(
            checked_byte_add(info.resident_bytes, info.workspace_bytes),
            checked_byte_add(allocation.vector_bytes, allocation.output_bytes));
        return out;
    }

    const NonlinearPreparationStats& preparation() const noexcept { return preparation_; }
    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }

    // Analytical O(|queries| + |pages|) exact work estimator: produces the exact
    // same DirectStats as matvec() without allocating prefix/output or running a dummy call.
    DirectStats estimate_work() const {
        if (!rows_ || !cols_ || pages_.empty()) {
            throw std::invalid_argument("invalid prepared nonlinear matvec object");
        }
        DirectStats work{};
        work.dense_macs = snapshot_.logical_bytes;
        if (needs_prefix_) work.prefix_elements = cols_;
        for (const auto& q : queries_) {
            count_query_work(q, work.interval_sums, work.coefficient_macs);
        }
        const auto v = snapshot_.view();
        for (uint64_t page = 0; page < v.page_count; ++page) {
            TileAccess a{};
            if (!access_tile(v, page, a)) throw std::logic_error("prepared descriptor invariant broken");
            const auto& plan = pages_[size_t(page)];
            const uint64_t end = a.address + a.length;
            const uint64_t first_row = a.address / cols_;
            const uint64_t last_row = (end - 1) / cols_;
            work.partials += (last_row - first_row + 1);
            if (plan.program == kFallback) {
                work.decoded_bytes += a.length;
                work.fallback_macs += a.length;
            } else {
                work.correction_macs += plan.correction_count;
            }
        }
        if (needs_collection_) work.collect_reads = work.partials;
        return work;
    }

    std::vector<int64_t> matvec(const std::vector<uint8_t>& x, DirectStats* stats = nullptr) const {
        if (!rows_ || !cols_ || pages_.empty() || x.size() != cols_) {
            throw std::invalid_argument("invalid prepared nonlinear matvec input");
        }
        return matmul_col_major(x.data(), 1, stats);
    }

    // Batched exact GEMM: Y = A * X, where X is column-major [batch][cols]
    // (contiguous vector b at x_data + b * cols) and Y is returned in column-major
    // [batch][rows] (output vector b at y.data() + b * rows).
    // Shares all decoded fallback pages, program queries, and correction schedules across batch.
    std::vector<int64_t> matmul_col_major(const uint8_t* x_data, uint32_t batch,
                                          DirectStats* stats = nullptr) const {
        if (!rows_ || !cols_ || pages_.empty() || !batch || !x_data) {
            throw std::invalid_argument("invalid prepared nonlinear matmul input");
        }
        if (uint64_t(batch) > SIZE_MAX / rows_ || uint64_t(batch) > SIZE_MAX / (uint64_t(cols_) + 1)) {
            throw std::overflow_error("batch size exceeds addressable memory");
        }

        DirectStats work{};
        work.dense_macs = dispatch_detail::multiply(snapshot_.logical_bytes, batch);

        const size_t stride_prefix = size_t(uint64_t(cols_) + 1);
        std::vector<int64_t> prefix;
        if (needs_prefix_) {
            prefix.resize(size_t(batch) * stride_prefix, 0);
            for (uint32_t b = 0; b < batch; ++b) {
                const uint8_t* xb = x_data + size_t(b) * cols_;
                int64_t* pb = prefix.data() + size_t(b) * stride_prefix;
                for (uint32_t i = 0; i < cols_; ++i) {
                    pb[size_t(i) + 1] = pb[i] + signed_byte(xb[i]);
                }
            }
            work.prefix_elements = uint64_t(cols_) * batch;
        }

        const size_t q_count = queries_.size();
        std::vector<int64_t> query_values(size_t(batch) * q_count, 0);
        for (uint32_t b = 0; b < batch; ++b) {
            const int64_t* pb = needs_prefix_ ? (prefix.data() + size_t(b) * stride_prefix) : nullptr;
            int64_t* qb = query_values.data() + size_t(b) * q_count;
            for (size_t i = 0; i < q_count; ++i) {
                qb[i] = evaluate_query(queries_[i], pb, work);
            }
        }

        const auto v = snapshot_.view();
        const size_t p_slots = needs_collection_ ? size_t(partial_slots(rows_, v.page_count)) : 0;
        std::vector<int64_t> partials(size_t(batch) * p_slots, 0);
        std::vector<int64_t> y(size_t(batch) * rows_, 0);
        uint8_t tile[kPageSize];
        size_t segment = 0, run = 0;

        for (uint64_t page = 0; page < v.page_count; ++page) {
            TileAccess a{};
            if (!access_tile(v, page, a)) {
                throw std::logic_error("prepared nonlinear descriptor invariant broken");
            }
            const auto& plan = pages_[size_t(page)];
            if (plan.program == kFallback) {
                if (!decode_trusted(a, tile)) {
                    throw std::logic_error("prepared nonlinear decode invariant broken");
                }
                // Decoded once for the entire batch!
                work.decoded_bytes += a.length;
            }
            uint64_t correction_base = plan.correction_begin;
            const uint64_t correction_end = correction_base + plan.correction_count;
            const uint64_t end = a.address + a.length;

            for (uint64_t row = a.address / cols_; row <= (end - 1) / cols_; ++row, ++segment) {
                const uint64_t start = row * cols_;
                const uint64_t lo = std::max(start, a.address);
                const uint64_t hi = std::min(start + cols_, end);
                const uint32_t tile_lo = uint32_t(lo - a.address);
                const uint32_t tile_hi = uint32_t(hi - a.address);
                const uint32_t col_lo = uint32_t(lo - start);
                const uint32_t col_hi = uint32_t(hi - start);

                uint32_t qid = kFallback;
                if (plan.program != kFallback) {
                    if (!query_runs_.empty()) {
                        while (run < query_runs_.size() && query_runs_[run].end <= segment) ++run;
                        if (run >= query_runs_.size()) {
                            throw std::logic_error("prepared nonlinear query run invariant broken");
                        }
                        qid = query_runs_[run].query;
                    } else {
                        qid = segment_queries_[segment];
                    }
                    // Advance correction cursor to this row segment.
                    while (correction_base < correction_end &&
                           corrections_[size_t(correction_base)].offset < tile_lo) {
                        ++correction_base;
                    }
                }

                uint64_t seg_corr_end = correction_base;
                if (plan.program != kFallback) {
                    while (seg_corr_end < correction_end &&
                           corrections_[size_t(seg_corr_end)].offset < tile_hi) {
                        ++seg_corr_end;
                    }
                }

                for (uint32_t b = 0; b < batch; ++b) {
                    const uint8_t* xb = x_data + size_t(b) * cols_;
                    int64_t sum = 0;
                    if (plan.program == kFallback) {
                        for (uint32_t c = col_lo, off = tile_lo; c < col_hi; ++c, ++off) {
                            sum += int64_t(signed_byte(tile[off])) * signed_byte(xb[c]);
                        }
                        work.fallback_macs += (col_hi - col_lo);
                    } else {
                        sum = query_values[size_t(b) * q_count + qid];
                        for (uint64_t ci = correction_base; ci < seg_corr_end; ++ci) {
                            const auto& corr = corrections_[size_t(ci)];
                            const uint32_t col = col_lo + (corr.offset - tile_lo);
                            sum += int64_t(corr.delta) * signed_byte(xb[col]);
                            ++work.correction_macs;
                        }
                    }
                    if (needs_collection_) {
                        partials[size_t(b) * p_slots + size_t(row + page)] = sum;
                    } else {
                        y[size_t(b) * rows_ + size_t(row)] = sum;
                    }
                    ++work.partials;
                }
                correction_base = seg_corr_end;
            }
        }

        if (needs_collection_) {
            for (uint32_t b = 0; b < batch; ++b) {
                const int64_t* pb = partials.data() + size_t(b) * p_slots;
                int64_t* yb = y.data() + size_t(b) * rows_;
                for (uint64_t row = 0; row < rows_; ++row) {
                    const uint64_t first_p = (row * cols_) / kPageSize;
                    const uint64_t last_p = ((row + 1) * cols_ - 1) / kPageSize;
                    int64_t acc = 0;
                    for (uint64_t p = first_p; p <= last_p; ++p) {
                        acc += pb[size_t(row + p)];
                        ++work.collect_reads;
                    }
                    yb[size_t(row)] = acc;
                }
            }
        }

        if (stats) *stats = work;
        return y;
    }
};

// Zero-Full-Materialization Dispatch (Phase C.6):
// Selects the exact minimum-work fitting route among {NonlinearDirect, Dictionary, Dense}
// with provable early-exit that skips allocating or decoding full plaintext `dense`
// and row-dictionary `std::map` whenever NonlinearDirect strictly beats the theoretical
// lower bound (cols + rows) of any Dictionary or Dense route within budget.
struct ZeroMatDispatchStats {
    bool skipped_full_materialization = false;
    uint64_t peak_prepare_extra_bytes = 0;
    uint64_t direct_work_units = 0;
    uint64_t dict_lower_bound_units = 0;
};

class ZeroMaterializationDispatch {
    ComputeRoute route_ = ComputeRoute::Dense;
    uint32_t rows_ = 0, cols_ = 0, unique_rows_ = 0;
    uint64_t working_bytes_ = 0;
    ZeroMatDispatchStats dispatch_stats_{};
    std::vector<RouteEstimate> estimates_;
    std::unique_ptr<PreparedNonlinearMatvec> direct_;
    std::vector<uint8_t> values_;
    std::vector<uint32_t> row_ids_;

    ZeroMaterializationDispatch() = default;

public:
    ZeroMaterializationDispatch(const ZeroMaterializationDispatch&) = delete;
    ZeroMaterializationDispatch& operator=(const ZeroMaterializationDispatch&) = delete;
    ZeroMaterializationDispatch(ZeroMaterializationDispatch&&) noexcept = default;
    ZeroMaterializationDispatch& operator=(ZeroMaterializationDispatch&&) noexcept = default;

    static ZeroMaterializationDispatch prepare(const PackedMatrix& source, uint32_t rows,
                                               uint32_t cols, DispatchOptions options = {},
                                               AlgebraicCompileOptions compile_opts = {}) {
        using dispatch_detail::add;
        using dispatch_detail::multiply;

        (void)plan_upload(source, rows, cols);
        const auto allocation = plan_upload(source, rows, cols);
        auto direct = std::make_unique<PreparedNonlinearMatvec>(
            PreparedNonlinearMatvec::prepare(source, rows, cols, compile_opts));

        // Analytical O(|queries| + |pages|) work estimate: zero dummy execution!
        const DirectStats work = direct->estimate_work();
        const uint64_t direct_units = dispatch_detail::direct_work(work);
        const uint64_t records = multiply(3, sizeof(RouteEstimate));
        const uint64_t direct_bytes = add(direct->preparation().working_set_bytes, records);
        const uint64_t dense_bytes = add(allocation.dense_bytes, records);
        const uint64_t dense_units = add(allocation.logical_bytes, rows);

        // Theorem 5: Every nonempty matrix has >= 1 unique row, so any exact
        // Dictionary route requires at least (cols + rows) work units, and Dense
        // requires (rows*cols + rows) >= (cols + rows). If Direct fits the budget
        // and strictly beats (cols + rows), neither Dictionary nor Dense can win.
        const uint64_t dict_lb_units = add(cols, rows);
        const bool direct_fits = direct_bytes <= options.max_working_bytes;

        ZeroMaterializationDispatch out;
        out.rows_ = rows;
        out.cols_ = cols;
        out.dispatch_stats_.direct_work_units = direct_units;
        out.dispatch_stats_.dict_lower_bound_units = dict_lb_units;

        if (direct_fits && direct_units < dict_lb_units) {
            out.dispatch_stats_.skipped_full_materialization = true;
            out.dispatch_stats_.peak_prepare_extra_bytes = 0;
            out.route_ = ComputeRoute::Direct;
            out.working_bytes_ = direct_bytes;
            out.estimates_ = {
                {ComputeRoute::Direct, direct_bytes, direct_units, true},
                {ComputeRoute::Dictionary, UINT64_MAX, dict_lb_units, false},
                {ComputeRoute::Dense, dense_bytes, dense_units, dense_bytes <= options.max_working_bytes}
            };
            out.direct_ = std::move(direct);
            return out;
        }

        // Fallback to exact 3-route evaluation when Dictionary or Dense could beat Direct
        // (or when Direct does not fit the budget).
        const PackedMatrix owned = source;
        std::vector<uint8_t> dense(size_t(allocation.logical_bytes));
        const auto view = owned.view();
        for (uint64_t page = 0; page < view.page_count; ++page) {
            TileAccess access{};
            if (!access_tile(view, page, access) ||
                !decode_tile_fast_cpu(access, dense.data() + access.address)) {
                throw std::invalid_argument("zero-mat dispatch: page structure or CRC rejected");
            }
        }
        std::map<std::vector<uint8_t>, uint32_t> dictionary;
        std::vector<uint32_t> row_ids(rows);
        std::vector<uint8_t> row(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            std::copy_n(dense.data() + size_t(r) * cols, cols, row.begin());
            auto found = dictionary.find(row);
            if (found == dictionary.end()) {
                if (dictionary.size() >= UINT32_MAX) {
                    throw std::overflow_error("too many dictionary rows");
                }
                found = dictionary.emplace(row, uint32_t(dictionary.size())).first;
            }
            row_ids[r] = found->second;
        }
        const uint64_t unique = dictionary.size();
        const uint64_t dict_values = multiply(unique, cols);
        uint64_t dict_bytes = records;
        for (uint64_t bytes : {dict_values, multiply(rows, sizeof(uint32_t)),
                               multiply(unique, sizeof(int64_t)), uint64_t(cols),
                               multiply(rows, sizeof(int64_t))}) {
            dict_bytes = add(dict_bytes, bytes);
        }
        out.dispatch_stats_.skipped_full_materialization = false;
        out.dispatch_stats_.peak_prepare_extra_bytes =
            add(allocation.logical_bytes, add(dict_values, multiply(rows, sizeof(uint32_t))));

        out.estimates_ = {
            {ComputeRoute::Direct, direct_bytes, direct_units, direct_fits},
            {ComputeRoute::Dictionary, dict_bytes, add(dict_values, rows),
             dict_bytes <= options.max_working_bytes},
            {ComputeRoute::Dense, dense_bytes, dense_units, dense_bytes <= options.max_working_bytes}
        };
        const RouteEstimate* best = nullptr;
        for (const auto& cand : out.estimates_) {
            if (cand.fits && (!best || std::tie(cand.work_units, cand.working_bytes, cand.route) <
                                           std::tie(best->work_units, best->working_bytes, best->route))) {
                best = &cand;
            }
        }
        if (!best) throw std::length_error("no execution route fits working-set budget");
        out.route_ = best->route;
        out.working_bytes_ = best->working_bytes;
        if (out.route_ == ComputeRoute::Direct) {
            out.direct_ = std::move(direct);
        } else if (out.route_ == ComputeRoute::Dense) {
            out.values_ = std::move(dense);
        } else {
            out.unique_rows_ = uint32_t(unique);
            out.row_ids_ = std::move(row_ids);
            out.values_.resize(size_t(dict_values));
            for (const auto& entry : dictionary) {
                std::copy(entry.first.begin(), entry.first.end(),
                          out.values_.begin() + size_t(entry.second) * cols);
            }
        }
        return out;
    }

    ComputeRoute route() const noexcept { return route_; }
    uint64_t working_bytes() const noexcept { return working_bytes_; }
    const ZeroMatDispatchStats& dispatch_stats() const noexcept { return dispatch_stats_; }
    const std::vector<RouteEstimate>& estimates() const noexcept { return estimates_; }

    std::vector<int64_t> matvec(const std::vector<uint8_t>& x) const {
        if (!rows_ || !cols_ || x.size() != cols_) {
            throw std::invalid_argument("invalid zero-mat dispatch input");
        }
        if (route_ == ComputeRoute::Direct) return direct_->matvec(x);
        std::vector<int64_t> output(rows_, 0);
        if (route_ == ComputeRoute::Dense) {
            for (uint32_t r = 0; r < rows_; ++r) {
                for (uint32_t c = 0; c < cols_; ++c) {
                    output[r] += int64_t(signed_byte(values_[size_t(r) * cols_ + c])) * signed_byte(x[c]);
                }
            }
        } else {
            std::vector<int64_t> vals(unique_rows_, 0);
            for (uint32_t r = 0; r < unique_rows_; ++r) {
                for (uint32_t c = 0; c < cols_; ++c) {
                    vals[r] += int64_t(signed_byte(values_[size_t(r) * cols_ + c])) * signed_byte(x[c]);
                }
            }
            for (uint32_t r = 0; r < rows_; ++r) output[r] = vals[row_ids_[r]];
        }
        return output;
    }
};

// Explicit hypothetical GPU analytical performance model (NOT measured GPU time).
// Models HBM bandwidth, L2 cache reuse, SM occupancy, warp execution efficiency,
// shared memory / register pressure, kernel launch & barrier sync latency,
// async overlap, and Tensor Core INT8 throughput vs nonlinear direct compute.
struct NonlinearGpuSimConfig {
    uint32_t sm_count = 108;
    uint32_t max_ctas_per_sm = 4;
    double hbm_bw_B_ns = 1555.0;          // e.g. HBM2e-class hypothetical bandwidth (B/ns = GB/s)
    double l2_hit_rate = 0.65;            // fraction of reused prefix/query reads served by L2
    double l2_bw_B_ns = 4000.0;           // hypothetical L2 aggregate bandwidth (B/ns)
    double scalar_alu_ops_ns = 1200.0;    // hypothetical aggregate INT64/prefix ops/ns
    double tensor_core_macs_ns = 300000.0;// hypothetical aggregate INT8 Tensor Core MACs/ns (B>=16)
    double warp_efficiency_direct = 0.78; // divergence factor for variable-length interval runs
    double warp_efficiency_dense = 0.96;  // regular dense tile efficiency
    double launch_ns = 3500.0;            // per-kernel launch overhead (ns)
    double sync_ns = 800.0;               // inter-phase grid barrier / sync overhead (ns)
    uint32_t shmem_bytes_per_cta = 16384; // shared memory footprint per CTA
    uint32_t max_shmem_per_sm = 163840;   // SM shared memory capacity
    uint32_t regs_per_thread = 48;        // register footprint per thread
    uint32_t max_regs_per_sm = 65536;     // SM register file capacity
};

struct NonlinearGpuSimResult {
    double occupancy_direct = 0.0;
    double dense_hbm_bytes = 0.0;
    double direct_hbm_bytes = 0.0;
    double dense_overlap_ns = 0.0;
    double dense_additive_ns = 0.0;
    double direct_overlap_ns = 0.0;
    double direct_additive_ns = 0.0;
    double speedup_overlap = 0.0;
    double speedup_additive = 0.0;
};

inline NonlinearGpuSimResult simulate_nonlinear_gpu(const NonlinearPreparationStats& prep,
                                                    const DirectStats& work,
                                                    uint32_t rows, uint32_t cols, uint32_t batch,
                                                    const NonlinearGpuSimConfig& cfg) {
    NonlinearGpuSimResult r{};
    const uint32_t threads_per_cta = 128;
    const uint32_t ctas_by_shmem =
        cfg.shmem_bytes_per_cta ? (cfg.max_shmem_per_sm / cfg.shmem_bytes_per_cta) : cfg.max_ctas_per_sm;
    const uint32_t ctas_by_regs =
        (cfg.regs_per_thread * threads_per_cta)
            ? (cfg.max_regs_per_sm / (cfg.regs_per_thread * threads_per_cta))
            : cfg.max_ctas_per_sm;
    const uint32_t active_ctas = std::max<uint32_t>(
        1u, std::min({cfg.max_ctas_per_sm, ctas_by_shmem, ctas_by_regs}));
    r.occupancy_direct = double(active_ctas) / double(cfg.max_ctas_per_sm);

    // Dense baseline traffic: read A once + X (batch*cols) + write Y (batch*rows*8).
    const double a_bytes = double(rows) * double(cols);
    const double x_bytes = double(batch) * double(cols);
    const double y_bytes = double(batch) * double(rows) * 8.0;
    r.dense_hbm_bytes = a_bytes + x_bytes + y_bytes;

    // Effective dense compute rate: use Tensor Core proxy only when batch >= 16.
    const double dense_macs = double(work.dense_macs);
    const double dense_rate = (batch >= 16 ? cfg.tensor_core_macs_ns : cfg.scalar_alu_ops_ns) *
                              cfg.warp_efficiency_dense;
    const double dense_comp_ns = dense_macs / dense_rate;
    const double dense_mem_ns = r.dense_hbm_bytes / cfg.hbm_bw_B_ns;
    r.dense_overlap_ns = cfg.launch_ns + std::max(dense_comp_ns, dense_mem_ns);
    r.dense_additive_ns = cfg.launch_ns + dense_comp_ns + dense_mem_ns;

    // Direct nonlinear traffic:
    // - Read resident compressed plan + fallback pages once (amortized across batch)
    // - Prefix + query reads benefit from L2 cache hit rate
    const double direct_cold_bytes = double(prep.resident_bytes) + x_bytes + y_bytes;
    const double reused_bytes =
        double(work.interval_sums) * 16.0 + double(work.collect_reads) * 8.0;
    const double hbm_miss_bytes = reused_bytes * (1.0 - cfg.l2_hit_rate);
    const double l2_hit_bytes = reused_bytes * cfg.l2_hit_rate;
    r.direct_hbm_bytes = direct_cold_bytes + hbm_miss_bytes;

    const double direct_mem_ns =
        r.direct_hbm_bytes / cfg.hbm_bw_B_ns + l2_hit_bytes / cfg.l2_bw_B_ns;

    const double direct_ops = double(work.prefix_elements) + 2.0 * double(work.interval_sums) +
                              double(work.coefficient_macs) + double(work.correction_macs) +
                              double(work.fallback_macs) + double(work.decoded_bytes) * 2.0 +
                              double(work.collect_reads);
    const double direct_rate =
        cfg.scalar_alu_ops_ns * cfg.warp_efficiency_direct * std::max(0.25, r.occupancy_direct);
    const double direct_comp_ns = direct_ops / direct_rate;

    // 2 kernel phases (prefix+query+page, plus optional collect if needed).
    const double phases = work.collect_reads > 0 ? 2.0 : 1.0;
    const double overhead = phases * cfg.launch_ns + (phases - 1.0) * cfg.sync_ns;
    r.direct_overlap_ns = overhead + std::max(direct_comp_ns, direct_mem_ns);
    r.direct_additive_ns = overhead + direct_comp_ns + direct_mem_ns;

    r.speedup_overlap = r.dense_overlap_ns / std::max(1.0, r.direct_overlap_ns);
    r.speedup_additive = r.dense_additive_ns / std::max(1.0, r.direct_additive_ns);
    return r;
}

} // namespace nse
