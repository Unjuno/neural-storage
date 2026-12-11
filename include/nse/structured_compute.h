#pragma once
#include "byte_plane.h"

namespace nse {

struct StructuredDispatchOptions {
    uint64_t max_working_bytes = UINT64_MAX;
    uint32_t batch_cols = 1;
    uint32_t max_rank = 8;
    bool allow_lowrank = true;
    bool allow_sparse = true;
    bool allow_byte_plane = true;
    bool allow_direct = true;
    bool allow_dictionary = true;
};

struct StructuredRouteEstimate {
    StructuredRoute route;
    uint64_t working_bytes;
    uint64_t stored_bytes;
    uint64_t work_units;
    bool fits;
};

class StructuredDispatch {
    StructuredRoute route_ = StructuredRoute::Dense;
    uint32_t rows_ = 0, cols_ = 0, unique_rows_ = 0;
    uint64_t working_bytes_ = 0;
    uint64_t stored_bytes_ = 0;
    uint64_t max_working_bytes_ = UINT64_MAX;
    uint64_t records_bytes_ = 0;
    std::vector<StructuredRouteEstimate> estimates_;

    std::unique_ptr<PreparedMatvec> direct_;
    std::unique_ptr<SparseCsrMatrix> sparse_;
    std::unique_ptr<ExactLowRankMatrix> lowrank_;
    std::unique_ptr<BytePlaneMatrix> byteplane_;
    std::vector<uint8_t> values_;
    std::vector<uint32_t> row_ids_;

    StructuredDispatch() = default;

    static uint64_t io_bytes_for(uint32_t rows, uint32_t cols, uint64_t k_cols) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        const uint64_t x_bytes = checked_mul64(cols, k_cols);
        const uint64_t y_bytes = checked_mul64(checked_mul64(rows, k_cols), sizeof(int64_t));
        return checked_add64(x_bytes, y_bytes);
    }

    static StructuredDispatch prepare_from_dense_and_optional_direct(
        std::vector<uint8_t> dense,
        std::unique_ptr<PreparedMatvec> direct_opt,
        uint32_t rows, uint32_t cols,
        StructuredDispatchOptions opt) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;

        if (!rows || !cols || !opt.batch_cols) {
            throw std::invalid_argument("StructuredDispatch::prepare invalid dimensions or batch_cols");
        }
        const uint64_t logical = checked_mul64(rows, cols);
        if (dense.size() != logical) {
            throw std::invalid_argument("StructuredDispatch::prepare dense size mismatch");
        }
        const uint64_t K = opt.batch_cols;
        const uint64_t io_bytes = io_bytes_for(rows, cols, K);
        const uint64_t records = checked_mul64(6, sizeof(StructuredRouteEstimate));

        StructuredDispatch out;
        out.rows_ = rows;
        out.cols_ = cols;
        out.max_working_bytes_ = opt.max_working_bytes;
        out.records_bytes_ = records;

        // Candidate 1: Direct (if PackedMatrix was provided and allowed)
        if (direct_opt && opt.allow_direct) {
            DirectStats dstats{};
            const std::vector<uint8_t> zero(cols, 0);
            (void)direct_opt->matvec(zero, &dstats);
            // Direct runs matvec column-by-column: charge X gather (cols), Y scatter (rows),
            // and per-column residual index decode (correction_macs) in addition to direct_work.
            const uint64_t per_col_work = checked_add64(
                checked_add64(dispatch_detail::direct_work(dstats), dstats.correction_macs),
                checked_add64(cols, rows));
            const uint64_t total_work = checked_mul64(per_col_work, K);
            const uint64_t resident = direct_opt->preparation().resident_bytes;
            const uint64_t col_scratch = checked_add64(cols, checked_mul64(rows, sizeof(int64_t)));
            const uint64_t ws = checked_add64(
                checked_add64(checked_add64(resident, direct_opt->preparation().workspace_bytes), col_scratch),
                checked_add64(io_bytes, records));
            out.estimates_.push_back({StructuredRoute::Direct, ws, direct_opt->preparation().packed_bytes, total_work, false});
        }

        // Candidate 2: Exact Row Dictionary
        std::map<std::vector<uint8_t>, uint32_t> dict;
        std::vector<uint32_t> row_ids;
        uint64_t unique = 0;
        uint64_t dict_vals = 0;
        if (opt.allow_dictionary) {
            row_ids.resize(rows);
            std::vector<uint8_t> row_buf(cols);
            for (uint32_t r = 0; r < rows; ++r) {
                std::copy_n(dense.data() + size_t(r) * cols, cols, row_buf.begin());
                auto it = dict.find(row_buf);
                if (it == dict.end()) {
                    it = dict.emplace(row_buf, uint32_t(dict.size())).first;
                }
                row_ids[r] = it->second;
            }
            unique = dict.size();
            dict_vals = checked_mul64(unique, cols);
            const uint64_t dict_stored = checked_add64(dict_vals, checked_mul64(rows, sizeof(uint32_t)));
            const uint64_t dict_ws = checked_add64(
                checked_add64(dict_stored, checked_mul64(checked_mul64(unique, K), sizeof(int64_t))),
                checked_add64(io_bytes, records));
            const uint64_t dict_work = checked_add64(checked_mul64(dict_vals, K), checked_mul64(rows, K));
            out.estimates_.push_back({StructuredRoute::Dictionary, dict_ws, dict_stored, dict_work, false});
        }

        // Candidate 3: Exact Sparse CSR (uses actual resident_bytes() for working set)
        std::unique_ptr<SparseCsrMatrix> sparse;
        if (opt.allow_sparse) {
            sparse = std::make_unique<SparseCsrMatrix>(SparseCsrMatrix::encode(dense.data(), rows, cols));
            const uint64_t sp_stored = sparse->serialized_bytes();
            const uint64_t sp_resident = sparse->resident_bytes();
            const uint64_t sp_ws = checked_add64(checked_add64(sp_resident, io_bytes), records);
            const uint64_t sp_work = checked_add64(
                checked_mul64(sparse->nnz(), checked_add64(K, 1)),
                checked_mul64(rows, K));
            out.estimates_.push_back({StructuredRoute::SparseCSR, sp_ws, sp_stored, sp_work, false});
        }

        // Candidate 4: Exact Integer Low-Rank + Sparse Residual (uses actual resident_bytes() + scratch)
        std::unique_ptr<ExactLowRankMatrix> lowrank;
        if (opt.allow_lowrank && rows >= 2 && cols >= 2) {
            ExactLowRankMatrix lr;
            if (ExactLowRankMatrix::try_encode(dense.data(), rows, cols, lr, opt.max_rank)) {
                lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                const uint64_t lr_stored = lowrank->serialized_bytes();
                const uint64_t lr_resident = lowrank->resident_bytes();
                uint64_t lr_scratch = checked_mul64(checked_mul64(lowrank->rank(), K), sizeof(int64_t));
                if (K > 1 && lowrank->denominator() != 1) {
                    lr_scratch = checked_add64(lr_scratch, checked_mul64(K, sizeof(int64_t)));
                }
                const uint64_t lr_ws = checked_add64(checked_add64(lr_resident, lr_scratch), checked_add64(io_bytes, records));
                const uint64_t proj_recon = checked_mul64(checked_mul64(checked_add64(rows, cols), lowrank->rank()), K);
                const uint64_t res_work = checked_mul64(lowrank->nnz_residual(), checked_add64(K, 1));
                const uint64_t lr_work = checked_add64(
                    checked_add64(proj_recon, res_work),
                    checked_mul64(rows, K));
                out.estimates_.push_back({StructuredRoute::ExactLowRank, lr_ws, lr_stored, lr_work, false});
            }
        }

        // Candidate 5: Exact Byte-Plane De-Interleaved (BF16/FP16/INT16/FP32/INT32 tensors)
        std::unique_ptr<BytePlaneMatrix> byteplane;
        if (opt.allow_byte_plane && rows >= 2 && cols >= 4 && ((cols % 2) == 0)) {
            uint64_t work_bound = UINT64_MAX;
            for (const auto& est : out.estimates_) {
                if (est.working_bytes <= opt.max_working_bytes && est.work_units < work_bound) {
                    work_bound = est.work_units;
                }
            }
            BytePlaneMatrix bp;
            if (BytePlaneMatrix::try_encode(dense.data(), rows, cols, bp, opt.max_rank, K, work_bound)) {
                byteplane = std::make_unique<BytePlaneMatrix>(std::move(bp));
                const uint64_t bp_stored = byteplane->serialized_bytes();
                const uint64_t bp_resident = byteplane->resident_bytes();
                const uint64_t bp_scratch = byteplane->scratch_bytes(uint32_t(K));
                const uint64_t bp_ws = checked_add64(checked_add64(bp_resident, bp_scratch), checked_add64(io_bytes, records));
                const uint64_t bp_work = byteplane->work_units(K);
                out.estimates_.push_back({StructuredRoute::BytePlane, bp_ws, bp_stored, bp_work, false});
            }
        }

        // Candidate 6: Exact Dense Fallback
        const uint64_t dense_ws = checked_add64(checked_add64(logical, io_bytes), records);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, K), checked_mul64(rows, K));
        out.estimates_.push_back({StructuredRoute::Dense, dense_ws, logical, dense_work, false});

        // Select Pareto-optimal route within budget: minimize (work_units, working_bytes, route)
        const StructuredRouteEstimate* best = nullptr;
        for (auto& est : out.estimates_) {
            est.fits = (est.working_bytes <= opt.max_working_bytes);
            if (est.fits && (!best ||
                std::tie(est.work_units, est.working_bytes, est.route) <
                std::tie(best->work_units, best->working_bytes, best->route))) {
                best = &est;
            }
        }
        if (!best) throw std::length_error("StructuredDispatch: no route fits max_working_bytes");

        out.route_ = best->route;
        out.working_bytes_ = best->working_bytes;
        out.stored_bytes_ = best->stored_bytes;

        switch (out.route_) {
            case StructuredRoute::Direct:
                out.direct_ = std::move(direct_opt);
                break;
            case StructuredRoute::SparseCSR:
                out.sparse_ = std::move(sparse);
                break;
            case StructuredRoute::ExactLowRank:
                out.lowrank_ = std::move(lowrank);
                break;
            case StructuredRoute::BytePlane:
                out.byteplane_ = std::move(byteplane);
                break;
            case StructuredRoute::Dense:
                out.values_ = std::move(dense);
                break;
            case StructuredRoute::Dictionary:
                out.unique_rows_ = uint32_t(unique);
                out.row_ids_ = std::move(row_ids);
                out.values_.resize(size_t(dict_vals));
                for (const auto& entry : dict) {
                    std::copy(entry.first.begin(), entry.first.end(), out.values_.begin() + size_t(entry.second) * cols);
                }
                break;
        }
        return out;
    }

public:
    StructuredDispatch(const StructuredDispatch&) = delete;
    StructuredDispatch& operator=(const StructuredDispatch&) = delete;
    StructuredDispatch(StructuredDispatch&&) noexcept = default;
    StructuredDispatch& operator=(StructuredDispatch&&) noexcept = default;

    static StructuredDispatch prepare_raw(const std::vector<uint8_t>& data,
                                          uint32_t rows, uint32_t cols,
                                          StructuredDispatchOptions opt = {}) {
        return prepare_from_dense_and_optional_direct(data, nullptr, rows, cols, opt);
    }

    static StructuredDispatch prepare(const PackedMatrix& source,
                                      uint32_t rows, uint32_t cols,
                                      StructuredDispatchOptions opt = {}) {
        (void)plan_upload(source, rows, cols);
        const PackedMatrix owned = source;
        const auto alloc = plan_upload(owned, rows, cols);
        auto direct = std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(owned, rows, cols));
        std::vector<uint8_t> dense(size_t(alloc.logical_bytes));
        const auto view = owned.view();
        for (uint64_t page = 0; page < view.page_count; ++page) {
            TileAccess access{};
            if (!access_tile(view, page, access) || !decode_tile_fast_cpu(access, dense.data() + access.address)) {
                throw std::invalid_argument("StructuredDispatch: page structure or CRC rejected");
            }
        }
        return prepare_from_dense_and_optional_direct(std::move(dense), std::move(direct), rows, cols, opt);
    }

    StructuredRoute route() const noexcept { return route_; }
    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint64_t working_bytes() const noexcept { return working_bytes_; }
    uint64_t stored_bytes() const noexcept { return stored_bytes_; }
    uint64_t max_working_bytes() const noexcept { return max_working_bytes_; }
    const std::vector<StructuredRouteEstimate>& estimates() const noexcept { return estimates_; }

    bool can_patch_plan() const noexcept {
        return route_ == StructuredRoute::ExactLowRank ||
               route_ == StructuredRoute::SparseCSR ||
               route_ == StructuredRoute::BytePlane ||
               route_ == StructuredRoute::Dense;
    }

    bool can_serialize_plan() const noexcept {
        return can_patch_plan();
    }

    // Deep-copy a patchable/serializable plan (used for CoW when an in-flight
    // job holds a shared_ptr to the old plan).
    StructuredDispatch clone() const {
        if (!can_patch_plan()) {
            throw std::logic_error("StructuredDispatch::clone unsupported route");
        }
        StructuredDispatch out;
        out.route_ = route_;
        out.rows_ = rows_;
        out.cols_ = cols_;
        out.unique_rows_ = unique_rows_;
        out.working_bytes_ = working_bytes_;
        out.stored_bytes_ = stored_bytes_;
        out.max_working_bytes_ = max_working_bytes_;
        out.records_bytes_ = records_bytes_;
        out.estimates_ = estimates_;
        if (sparse_) out.sparse_ = std::make_unique<SparseCsrMatrix>(*sparse_);
        if (lowrank_) out.lowrank_ = std::make_unique<ExactLowRankMatrix>(*lowrank_);
        if (byteplane_) out.byteplane_ = std::make_unique<BytePlaneMatrix>(byteplane_->clone());
        out.values_ = values_;
        out.row_ids_ = row_ids_;
        return out;
    }

    // Incrementally patch this hot plan in-place within Pareto work and
    // max_working_bytes_ bounds. Returns false without modifying *this if
    // patching is unsupported or exceeds the Pareto/memory bound.
    bool try_patch_entries(const std::vector<PatchEntry>& diffs, uint32_t batch_cols_hint) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        if (!rows_ || !cols_ || !batch_cols_hint || !can_patch_plan()) return false;
        const uint64_t K = batch_cols_hint;
        const uint64_t logical = checked_mul64(rows_, cols_);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, K), checked_mul64(rows_, K));
        const uint64_t io = io_bytes_for(rows_, cols_, K);
        const uint64_t base = checked_add64(io, records_bytes_);

        if (route_ == StructuredRoute::Dense) {
            for (const auto& d : diffs) {
                if (d.row >= rows_ || d.col >= cols_) return false;
            }
            for (const auto& d : diffs) {
                values_[size_t(d.row) * cols_ + d.col] = d.new_val;
            }
            working_bytes_ = runtime_working_bytes(batch_cols_hint);
            stored_bytes_ = values_.size();
            return working_bytes_ <= max_working_bytes_;
        }

        if (route_ == StructuredRoute::SparseCSR) {
            const uint64_t row_term = checked_mul64(rows_, K);
            if (dense_work <= row_term + 1) return false;
            uint64_t max_nnz = std::min<uint64_t>((dense_work - row_term - 1) / (K + 1), logical / 2);
            if (max_working_bytes_ != UINT64_MAX) {
                const uint64_t fixed = checked_add64(base, checked_mul64(uint64_t(rows_) + 1, sizeof(uint32_t)));
                if (fixed > max_working_bytes_) return false;
                const uint64_t budget_nnz = (max_working_bytes_ - fixed) / (sizeof(uint32_t) + sizeof(int8_t));
                max_nnz = std::min(max_nnz, budget_nnz);
            }
            if (!sparse_->try_patch_entries(diffs, size_t(max_nnz))) return false;
            working_bytes_ = runtime_working_bytes(batch_cols_hint);
            stored_bytes_ = sparse_->serialized_bytes();
            return true;
        }

        if (route_ == StructuredRoute::ExactLowRank) {
            const uint64_t proj_recon = checked_mul64(checked_mul64(checked_add64(rows_, cols_), lowrank_->rank()), K);
            const uint64_t row_term = checked_mul64(rows_, K);
            const uint64_t fixed_work = checked_add64(proj_recon, row_term);
            if (dense_work <= fixed_work + 1) return false;
            uint64_t max_res = std::min<uint64_t>((dense_work - fixed_work - 1) / (K + 1), logical / 4);
            if (max_working_bytes_ != UINT64_MAX) {
                uint64_t scratch = checked_mul64(checked_mul64(lowrank_->rank(), K), sizeof(int64_t));
                if (K > 1 && lowrank_->denominator() != 1) {
                    scratch = checked_add64(scratch, checked_mul64(K, sizeof(int64_t)));
                }
                const uint64_t uv_bytes = checked_add64(
                    checked_mul64(checked_mul64(rows_, lowrank_->rank()), sizeof(int32_t)),
                    checked_mul64(checked_mul64(cols_, lowrank_->rank()), sizeof(int16_t)));
                const uint64_t fixed_no_res = checked_add64(checked_add64(uv_bytes, scratch), base);
                if (fixed_no_res > max_working_bytes_) return false;
                const uint64_t rp_bytes = checked_mul64(uint64_t(rows_) + 1, sizeof(uint32_t));
                if (fixed_no_res + rp_bytes > max_working_bytes_) {
                    max_res = 0;
                } else {
                    const uint64_t budget_res = (max_working_bytes_ - fixed_no_res - rp_bytes) /
                                                (sizeof(uint32_t) + sizeof(int16_t));
                    max_res = std::min(max_res, budget_res);
                }
            }
            if (!lowrank_->try_patch_entries(diffs, size_t(max_res))) return false;
            working_bytes_ = runtime_working_bytes(batch_cols_hint);
            stored_bytes_ = lowrank_->serialized_bytes();
            return true;
        }

        if (route_ == StructuredRoute::BytePlane) {
            if (dense_work <= 1) return false;
            const uint64_t max_work = dense_work - 1;
            if (max_working_bytes_ != UINT64_MAX) {
                BytePlaneMatrix cand = byteplane_->clone();
                if (!cand.try_patch_entries(diffs, K, max_work)) return false;
                const uint64_t new_ws = checked_add64(checked_add64(cand.resident_bytes(), cand.scratch_bytes(batch_cols_hint)), base);
                if (new_ws > max_working_bytes_) return false;
                *byteplane_ = std::move(cand);
                working_bytes_ = new_ws;
                stored_bytes_ = byteplane_->serialized_bytes();
                return true;
            }
            if (!byteplane_->try_patch_entries(diffs, K, max_work)) return false;
            working_bytes_ = runtime_working_bytes(batch_cols_hint);
            stored_bytes_ = byteplane_->serialized_bytes();
            return true;
        }

        return false;
    }

    std::vector<uint8_t> serialize_plan() const {
        if (!can_serialize_plan()) {
            throw std::logic_error("StructuredDispatch::serialize_plan unsupported route");
        }
        switch (route_) {
            case StructuredRoute::SparseCSR: return sparse_->serialize();
            case StructuredRoute::ExactLowRank: return lowrank_->serialize();
            case StructuredRoute::BytePlane: return byteplane_->serialize();
            case StructuredRoute::Dense: return values_;
            default: break;
        }
        throw std::logic_error("StructuredDispatch::serialize_plan invalid route");
    }

    static StructuredDispatch deserialize_plan(StructuredRoute route, uint32_t rows, uint32_t cols,
                                               const StructuredDispatchOptions& opt,
                                               const uint8_t* blob, size_t blob_size) {
        using struct_detail::checked_mul64;
        if (!rows || !cols || !opt.batch_cols) {
            throw std::invalid_argument("StructuredDispatch::deserialize_plan invalid shape or batch_cols");
        }
        const uint64_t logical = checked_mul64(rows, cols);
        StructuredDispatch out;
        out.route_ = route;
        out.rows_ = rows;
        out.cols_ = cols;
        out.max_working_bytes_ = opt.max_working_bytes;
        out.records_bytes_ = checked_mul64(6, sizeof(StructuredRouteEstimate));

        switch (route) {
            case StructuredRoute::SparseCSR: {
                auto sp = SparseCsrMatrix::deserialize(blob, blob_size);
                if (sp.rows() != rows || sp.cols() != cols) {
                    throw std::invalid_argument("StructuredDispatch::deserialize_plan SparseCSR shape mismatch");
                }
                out.stored_bytes_ = sp.serialized_bytes();
                out.sparse_ = std::make_unique<SparseCsrMatrix>(std::move(sp));
                break;
            }
            case StructuredRoute::ExactLowRank: {
                auto lr = ExactLowRankMatrix::deserialize(blob, blob_size);
                if (lr.rows() != rows || lr.cols() != cols) {
                    throw std::invalid_argument("StructuredDispatch::deserialize_plan ExactLowRank shape mismatch");
                }
                out.stored_bytes_ = lr.serialized_bytes();
                out.lowrank_ = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                break;
            }
            case StructuredRoute::BytePlane: {
                auto bp = BytePlaneMatrix::deserialize(blob, blob_size);
                if (bp.rows() != rows || bp.cols() != cols) {
                    throw std::invalid_argument("StructuredDispatch::deserialize_plan BytePlane shape mismatch");
                }
                out.stored_bytes_ = bp.serialized_bytes();
                out.byteplane_ = std::make_unique<BytePlaneMatrix>(std::move(bp));
                break;
            }
            case StructuredRoute::Dense: {
                if (blob_size != logical) {
                    throw std::invalid_argument("StructuredDispatch::deserialize_plan Dense size mismatch");
                }
                out.values_.assign(blob, blob + blob_size);
                out.stored_bytes_ = logical;
                break;
            }
            default:
                throw std::invalid_argument("StructuredDispatch::deserialize_plan unsupported route");
        }

        out.working_bytes_ = out.runtime_working_bytes(opt.batch_cols);
        if (out.working_bytes_ > opt.max_working_bytes) {
            throw std::length_error("StructuredDispatch::deserialize_plan exceeds max_working_bytes");
        }
        return out;
    }

    uint64_t runtime_working_bytes(uint32_t k_cols) const {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("StructuredDispatch::runtime_working_bytes invalid");
        const uint64_t io = io_bytes_for(rows_, cols_, k_cols);
        const uint64_t base = checked_add64(io, records_bytes_);
        switch (route_) {
            case StructuredRoute::Direct: {
                const uint64_t col_scratch = checked_add64(cols_, checked_mul64(rows_, sizeof(int64_t)));
                return checked_add64(
                    checked_add64(checked_add64(direct_->preparation().resident_bytes, direct_->preparation().workspace_bytes), col_scratch),
                    base);
            }
            case StructuredRoute::Dictionary: {
                const uint64_t res = checked_add64(values_.size(), checked_mul64(row_ids_.size(), sizeof(uint32_t)));
                const uint64_t scratch = checked_mul64(checked_mul64(unique_rows_, k_cols), sizeof(int64_t));
                return checked_add64(checked_add64(res, scratch), base);
            }
            case StructuredRoute::SparseCSR:
                return checked_add64(sparse_->resident_bytes(), base);
            case StructuredRoute::ExactLowRank: {
                uint64_t scratch = checked_mul64(checked_mul64(lowrank_->rank(), k_cols), sizeof(int64_t));
                if (k_cols > 1 && lowrank_->denominator() != 1) {
                    scratch = checked_add64(scratch, checked_mul64(k_cols, sizeof(int64_t)));
                }
                return checked_add64(checked_add64(lowrank_->resident_bytes(), scratch), base);
            }
            case StructuredRoute::BytePlane:
                return checked_add64(checked_add64(byteplane_->resident_bytes(), byteplane_->scratch_bytes(k_cols)), base);
            case StructuredRoute::Dense:
                return checked_add64(values_.size(), base);
        }
        return base;
    }

    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !k_cols) throw std::invalid_argument("StructuredDispatch::gemm invalid state");
        if (runtime_working_bytes(k_cols) > max_working_bytes_) {
            throw std::length_error("StructuredDispatch::gemm working set exceeds max_working_bytes");
        }
        if (route_ == StructuredRoute::SparseCSR) return sparse_->gemm(x, k_cols, stats);
        if (route_ == StructuredRoute::ExactLowRank) return lowrank_->gemm(x, k_cols, stats);
        if (route_ == StructuredRoute::BytePlane) return byteplane_->gemm(x, k_cols, stats);

        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) {
            *stats = StructuredGemmStats{};
            stats->dense_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
        }

        if (route_ == StructuredRoute::Direct) {
            std::vector<uint8_t> col_x(cols_);
            for (uint32_t k = 0; k < k_cols; ++k) {
                for (uint32_t j = 0; j < cols_; ++j) col_x[j] = x[size_t(j) * k_cols + k];
                DirectStats ds{};
                const auto col_y = direct_->matvec(col_x, &ds);
                for (uint32_t r = 0; r < rows_; ++r) y[size_t(r) * k_cols + k] = col_y[r];
                if (stats) stats->direct_work_units += dispatch_detail::direct_work(ds);
            }
            return y;
        }

        if (route_ == StructuredRoute::Dictionary) {
            std::vector<int64_t> uniq_y(size_t(unique_rows_) * k_cols, 0);
            for (uint32_t u = 0; u < unique_rows_; ++u) {
                const uint8_t* row = values_.data() + size_t(u) * cols_;
                int64_t* dst = uniq_y.data() + size_t(u) * k_cols;
                for (uint32_t c = 0; c < cols_; ++c) {
                    const int64_t a = struct_detail::to_i8(row[c]);
                    const uint8_t* xc = x + size_t(c) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) dst[k] += a * int64_t(struct_detail::to_i8(xc[k]));
                }
            }
            for (uint32_t r = 0; r < rows_; ++r) {
                const int64_t* src = uniq_y.data() + size_t(row_ids_[r]) * k_cols;
                int64_t* dst = y.data() + size_t(r) * k_cols;
                for (uint32_t k = 0; k < k_cols; ++k) dst[k] = src[k];
            }
            if (stats) stats->dict_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(unique_rows_, cols_), k_cols);
            return y;
        }

        // Dense fallback
        for (uint32_t r = 0; r < rows_; ++r) {
            const uint8_t* row = values_.data() + size_t(r) * cols_;
            int64_t* dst = y.data() + size_t(r) * k_cols;
            for (uint32_t c = 0; c < cols_; ++c) {
                const int64_t a = struct_detail::to_i8(row[c]);
                const uint8_t* xc = x + size_t(c) * k_cols;
                for (uint32_t k = 0; k < k_cols; ++k) dst[k] += a * int64_t(struct_detail::to_i8(xc[k]));
            }
        }
        return y;
    }

    std::vector<int64_t> matvec(const std::vector<uint8_t>& x, StructuredGemmStats* stats = nullptr) const {
        if (x.size() != cols_) throw std::invalid_argument("StructuredDispatch::matvec input length mismatch");
        return gemm(x.data(), 1, stats);
    }
};

// ============================================================================
// 4. Hypothetical GPU GEMM & Tensor-Core Analytical Simulator (Section 9)
//    EXPLICITLY HYPOTHETICAL — NOT physical GPU measurement.
// ============================================================================
struct GpuGemmSimConfig {
    uint32_t sm_slots = 128;
    double bandwidth_B_ns = 1000.0;    // HBM bandwidth (e.g. 1000 GB/s = 1000 B/ns)
    double scalar_mac_ns = 64.0;       // Scalar INT8 MACs/ns per SM
    double tc_mac_ns = 512.0;          // Tensor-Core INT8 MACs/ns per SM (active when K >= 8)
    double csr_gather_penalty = 2.5;   // Irregular gather/warp-divergence penalty for CSR
    double launch_ns = 3000.0;         // Per-kernel launch overhead (ns)
    double l2_x_reuse = 0.25;          // Fraction of X traffic hitting HBM (0.25 = 75% L2 hit)
};

struct GpuRouteSim {
    StructuredRoute route;
    uint64_t hbm_traffic_bytes = 0;
    double compute_ns = 0.0;
    double memory_ns = 0.0;
    double launch_total_ns = 0.0;
    double overlap_ns = 0.0;
    double additive_ns = 0.0;
};

struct StructuredGpuSimResult {
    bool is_hypothetical = true;
    uint32_t rows = 0, cols = 0, batch_cols = 0;
    GpuRouteSim dense;
    GpuRouteSim sparse;
    GpuRouteSim lowrank;
};

inline StructuredGpuSimResult simulate_structured_gemm(
    uint32_t rows, uint32_t cols, uint32_t batch_cols,
    uint32_t sparse_nnz, uint64_t sparse_bytes,
    uint32_t lr_rank, uint32_t lr_res_nnz, uint64_t lr_bytes,
    const GpuGemmSimConfig& cfg = {}) {
    if (!rows || !cols || !batch_cols || !cfg.sm_slots || cfg.bandwidth_B_ns <= 0.0 ||
        cfg.scalar_mac_ns <= 0.0 || cfg.tc_mac_ns <= 0.0) {
        throw std::invalid_argument("simulate_structured_gemm invalid parameters");
    }
    const double eff_mac_rate = (batch_cols >= 8 ? cfg.tc_mac_ns : cfg.scalar_mac_ns) * cfg.sm_slots;
    const double scalar_total_rate = cfg.scalar_mac_ns * cfg.sm_slots;
    const uint64_t x_bytes = uint64_t(cols) * batch_cols;
    const uint64_t y_bytes = uint64_t(rows) * batch_cols * sizeof(int64_t);
    const double x_hbm = double(x_bytes) * (1.0 + cfg.l2_x_reuse * std::max<double>(0.0, double(rows) / 64.0 - 1.0));

    StructuredGpuSimResult res{};
    res.is_hypothetical = true;
    res.rows = rows; res.cols = cols; res.batch_cols = batch_cols;

    // 1. Dense GEMM (1 kernel, Tensor-Core eligible when K >= 8)
    res.dense.route = StructuredRoute::Dense;
    res.dense.hbm_traffic_bytes = uint64_t(rows) * cols + uint64_t(x_hbm) + y_bytes;
    res.dense.compute_ns = (double(rows) * cols * batch_cols) / eff_mac_rate;
    res.dense.memory_ns = double(res.dense.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
    res.dense.launch_total_ns = cfg.launch_ns;
    res.dense.overlap_ns = res.dense.launch_total_ns + std::max(res.dense.compute_ns, res.dense.memory_ns);
    res.dense.additive_ns = res.dense.launch_total_ns + res.dense.compute_ns + res.dense.memory_ns;

    // 2. Sparse CSR SpMM (1 kernel, scalar/irregular gather penalty)
    res.sparse.route = StructuredRoute::SparseCSR;
    res.sparse.hbm_traffic_bytes = sparse_bytes + uint64_t(x_hbm) + y_bytes;
    res.sparse.compute_ns = (double(sparse_nnz) * batch_cols * cfg.csr_gather_penalty) / scalar_total_rate;
    res.sparse.memory_ns = double(res.sparse.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
    res.sparse.launch_total_ns = cfg.launch_ns;
    res.sparse.overlap_ns = res.sparse.launch_total_ns + std::max(res.sparse.compute_ns, res.sparse.memory_ns);
    res.sparse.additive_ns = res.sparse.launch_total_ns + res.sparse.compute_ns + res.sparse.memory_ns;

    // 3. Exact Low-Rank + Sparse Residual (2 kernels if nnz_res==0, else 3 kernels;
    //    V^T*X and U*Z are contiguous dense GEMMs eligible for Tensor Cores!)
    res.lowrank.route = StructuredRoute::ExactLowRank;
    if (lr_rank > 0) {
        const uint64_t z_bytes = uint64_t(lr_rank) * batch_cols * sizeof(int64_t);
        const int kernels = (lr_res_nnz > 0) ? 3 : 2;
        // Traffic: read V + X, write Z; read U + Z, write Y; (+ read R + X + Y, write Y if residual)
        res.lowrank.hbm_traffic_bytes = lr_bytes + x_bytes + 2 * z_bytes + y_bytes +
            (lr_res_nnz > 0 ? (x_bytes + 2 * y_bytes) : 0);
        const double lr_dense_macs = double(uint64_t(rows) + cols) * lr_rank * batch_cols;
        const double lr_dense_ns = lr_dense_macs / eff_mac_rate;
        const double lr_res_ns = (double(lr_res_nnz) * batch_cols * cfg.csr_gather_penalty) / scalar_total_rate;
        res.lowrank.compute_ns = lr_dense_ns + lr_res_ns;
        res.lowrank.memory_ns = double(res.lowrank.hbm_traffic_bytes) / cfg.bandwidth_B_ns;
        res.lowrank.launch_total_ns = kernels * cfg.launch_ns;
        res.lowrank.overlap_ns = res.lowrank.launch_total_ns + std::max(res.lowrank.compute_ns, res.lowrank.memory_ns);
        res.lowrank.additive_ns = res.lowrank.launch_total_ns + res.lowrank.compute_ns + res.lowrank.memory_ns;
    }
    return res;
}

} // namespace nse
