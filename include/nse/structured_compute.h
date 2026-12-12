#pragma once
#include "byte_plane.h"
#include "storage_image.h"

namespace nse {

inline uint64_t structured_content_hash64(const uint8_t* data, size_t nbytes) noexcept {
    uint64_t h = UINT64_C(14695981039346656037);
    if (data) {
        for (size_t i = 0; i < nbytes; ++i) {
            h ^= uint64_t(data[i]);
            h *= UINT64_C(1099511628211);
        }
    }
    h ^= uint64_t(nbytes);
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h *= UINT64_C(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    return h;
}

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
    std::unique_ptr<PackedMatrix> direct_source_;
    std::unique_ptr<SparseCsrMatrix> sparse_;
    std::unique_ptr<ExactLowRankMatrix> lowrank_;
    std::unique_ptr<BytePlaneMatrix> byteplane_;
    std::vector<uint8_t> values_;
    std::vector<uint32_t> row_ids_;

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
        std::unique_ptr<PackedMatrix> direct_source_opt,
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
            BytePlaneMatrix bp;
            if (BytePlaneMatrix::try_encode(dense.data(), rows, cols, bp, opt.max_rank, K)) {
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
                out.direct_source_ = std::move(direct_source_opt);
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
    StructuredDispatch() = default;
    StructuredDispatch(const StructuredDispatch&) = delete;
    StructuredDispatch& operator=(const StructuredDispatch&) = delete;
    StructuredDispatch(StructuredDispatch&&) noexcept = default;
    StructuredDispatch& operator=(StructuredDispatch&&) noexcept = default;

    static StructuredDispatch prepare_raw(const std::vector<uint8_t>& data,
                                          uint32_t rows, uint32_t cols,
                                          StructuredDispatchOptions opt = {}) {
        return prepare_from_dense_and_optional_direct(data, nullptr, nullptr, rows, cols, opt);
    }

    static StructuredDispatch prepare(const PackedMatrix& source,
                                      uint32_t rows, uint32_t cols,
                                      StructuredDispatchOptions opt = {}) {
        (void)plan_upload(source, rows, cols);
        auto owned = std::make_unique<PackedMatrix>(source);
        const auto alloc = plan_upload(*owned, rows, cols);
        auto direct = std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(*owned, rows, cols));
        std::vector<uint8_t> dense(size_t(alloc.logical_bytes));
        const auto view = owned->view();
        for (uint64_t page = 0; page < view.page_count; ++page) {
            TileAccess access{};
            if (!access_tile(view, page, access) || !decode_tile_fast_cpu(access, dense.data() + access.address)) {
                throw std::invalid_argument("StructuredDispatch: page structure or CRC rejected");
            }
        }
        return prepare_from_dense_and_optional_direct(std::move(dense), std::move(direct), std::move(owned), rows, cols, opt);
    }

    // Incrementally patch an existing ExactLowRank dispatch plan via algebraic factor append &
    // collinear merging in O((M + N) * delta_r), preserving CoW immutability of *this.
    bool try_patch_plan_lowrank_factors(int32_t delta_r,
                                        const int32_t* delta_u,
                                        const int32_t* delta_v,
                                        const StructuredDispatchOptions& opts,
                                        StructuredDispatch* out,
                                        ExactLowRankLowRankPatchResult* stats = nullptr,
                                        const ExactLowRankLowRankPatchConfig& cfg = {}) const {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;

        if (stats) *stats = ExactLowRankLowRankPatchResult{};
        if (!out || !rows_ || !cols_ || !opts.batch_cols) return false;
        if (route_ != StructuredRoute::ExactLowRank || !lowrank_ || !opts.allow_lowrank) return false;

        ExactLowRankMatrix patched;
        ExactLowRankLowRankPatchResult lr_stats{};
        if (!patch_exact_lowrank_factors(*lowrank_, delta_r, delta_u, delta_v, cfg, &patched, &lr_stats)) {
            return false;
        }

        const uint64_t logical = checked_mul64(rows_, cols_);
        const uint64_t K = opts.batch_cols;
        const uint64_t io_bytes = io_bytes_for(rows_, cols_, K);
        const uint64_t records = checked_mul64(6, sizeof(StructuredRouteEstimate));
        const uint64_t dense_ws = checked_add64(checked_add64(logical, io_bytes), records);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, K), checked_mul64(rows_, K));

        const uint64_t lr_stored = patched.serialized_bytes();
        const uint64_t lr_resident = patched.resident_bytes();
        uint64_t lr_scratch = checked_mul64(checked_mul64(patched.rank(), K), sizeof(int64_t));
        if (K > 1 && patched.denominator() != 1) {
            lr_scratch = checked_add64(lr_scratch, checked_mul64(K, sizeof(int64_t)));
        }
        const uint64_t lr_ws = checked_add64(checked_add64(lr_resident, lr_scratch), checked_add64(io_bytes, records));
        const uint64_t proj_recon = checked_mul64(checked_mul64(checked_add64(rows_, cols_), patched.rank()), K);
        const uint64_t res_work = checked_mul64(patched.nnz_residual(), checked_add64(K, 1));
        const uint64_t lr_work = checked_add64(checked_add64(proj_recon, res_work), checked_mul64(rows_, K));
        if (lr_work >= dense_work || lr_ws > opts.max_working_bytes) return false;

        StructuredDispatch next;
        next.rows_ = rows_;
        next.cols_ = cols_;
        next.max_working_bytes_ = opts.max_working_bytes;
        next.records_bytes_ = records;
        next.route_ = StructuredRoute::ExactLowRank;
        next.working_bytes_ = lr_ws;
        next.stored_bytes_ = lr_stored;
        next.estimates_.push_back({StructuredRoute::ExactLowRank, lr_ws, lr_stored, lr_work, true});
        next.estimates_.push_back({StructuredRoute::Dense, dense_ws, logical, dense_work, dense_ws <= opts.max_working_bytes});
        next.lowrank_ = std::make_unique<ExactLowRankMatrix>(std::move(patched));
        *out = std::move(next);
        if (stats) *stats = lr_stats;
        return true;
    }

    // Incrementally patch an existing SparseCSR or ExactLowRank dispatch plan from old_raw -> new_raw
    // without running full candidate re-preparation. When sparse-delta exceeds max(64, nbytes/16)
    // on an ExactLowRank plan, automatically attempts H10a exact low-rank + sparse-outlier delta
    // detection before falling back to invalidation.
    bool try_patch_sparse_delta(const uint8_t* old_raw, const uint8_t* new_raw, size_t nbytes,
                                const StructuredDispatchOptions& opts,
                                StructuredDispatch* out,
                                bool* out_used_auto_lowrank = nullptr,
                                ExactLowRankLowRankPatchResult* out_lr_stats = nullptr) const {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;

        if (out_used_auto_lowrank) *out_used_auto_lowrank = false;
        if (out_lr_stats) *out_lr_stats = ExactLowRankLowRankPatchResult{};
        if (!out || !old_raw || !new_raw || !rows_ || !cols_ || !opts.batch_cols) return false;
        if (route_ != StructuredRoute::SparseCSR && route_ != StructuredRoute::ExactLowRank) return false;
        if (route_ == StructuredRoute::SparseCSR && (!sparse_ || !opts.allow_sparse)) return false;
        if (route_ == StructuredRoute::ExactLowRank && (!lowrank_ || !opts.allow_lowrank)) return false;

        const uint64_t logical = checked_mul64(rows_, cols_);
        if (nbytes != logical) return false;

        const uint64_t K = opts.batch_cols;
        const uint64_t io_bytes = io_bytes_for(rows_, cols_, K);
        const uint64_t records = checked_mul64(6, sizeof(StructuredRouteEstimate));
        const uint64_t dense_ws = checked_add64(checked_add64(logical, io_bytes), records);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, K), checked_mul64(rows_, K));

        auto finalize_lowrank = [&](ExactLowRankMatrix&& patched) -> bool {
            const uint64_t lr_stored = patched.serialized_bytes();
            const uint64_t lr_resident = patched.resident_bytes();
            uint64_t lr_scratch = checked_mul64(checked_mul64(patched.rank(), K), sizeof(int64_t));
            if (K > 1 && patched.denominator() != 1) {
                lr_scratch = checked_add64(lr_scratch, checked_mul64(K, sizeof(int64_t)));
            }
            const uint64_t lr_ws = checked_add64(checked_add64(lr_resident, lr_scratch), checked_add64(io_bytes, records));
            const uint64_t proj_recon = checked_mul64(checked_mul64(checked_add64(rows_, cols_), patched.rank()), K);
            const uint64_t res_work = checked_mul64(patched.nnz_residual(), checked_add64(K, 1));
            const uint64_t lr_work = checked_add64(checked_add64(proj_recon, res_work), checked_mul64(rows_, K));
            if (lr_work >= dense_work || lr_ws > opts.max_working_bytes) return false;

            StructuredDispatch next;
            next.rows_ = rows_;
            next.cols_ = cols_;
            next.max_working_bytes_ = opts.max_working_bytes;
            next.records_bytes_ = records;
            next.route_ = StructuredRoute::ExactLowRank;
            next.working_bytes_ = lr_ws;
            next.stored_bytes_ = lr_stored;
            next.estimates_.push_back({StructuredRoute::ExactLowRank, lr_ws, lr_stored, lr_work, true});
            next.estimates_.push_back({StructuredRoute::Dense, dense_ws, logical, dense_work, dense_ws <= opts.max_working_bytes});
            next.lowrank_ = std::make_unique<ExactLowRankMatrix>(std::move(patched));
            *out = std::move(next);
            return true;
        };

        const size_t max_deltas = std::max<size_t>(64, nbytes / 16);
        std::vector<SparseDeltaEntry> deltas;
        deltas.reserve(std::min<size_t>(max_deltas, 256));
        bool exceeded_sparse_delta = false;
        for (uint32_t r = 0; r < rows_ && !exceeded_sparse_delta; ++r) {
            const size_t row_off = size_t(r) * cols_;
            const uint8_t* old_row = old_raw + row_off;
            const uint8_t* new_row = new_raw + row_off;
            for (uint32_t c = 0; c < cols_; ++c) {
                if (old_row[c] != new_row[c]) {
                    if (deltas.size() >= max_deltas) {
                        exceeded_sparse_delta = true;
                        break;
                    }
                    const int16_t d = int16_t(struct_detail::to_i8(new_row[c])) -
                                      int16_t(struct_detail::to_i8(old_row[c]));
                    deltas.push_back(SparseDeltaEntry{r, c, d});
                }
            }
        }

        if (exceeded_sparse_delta) {
            if (route_ != StructuredRoute::ExactLowRank) return false;
            ExactLowRankLowRankPatchConfig cfg{};
            cfg.max_rank = std::max<int32_t>(cfg.max_rank, int32_t(opts.max_rank));
            ExactLowRankMatrix patched;
            ExactLowRankLowRankPatchResult lr_stats{};
            if (!try_patch_exact_lowrank_dense_delta(
                    *lowrank_,
                    reinterpret_cast<const int8_t*>(old_raw),
                    reinterpret_cast<const int8_t*>(new_raw),
                    cfg, &patched, &lr_stats)) {
                return false;
            }
            if (!finalize_lowrank(std::move(patched))) return false;
            if (out_used_auto_lowrank) *out_used_auto_lowrank = true;
            if (out_lr_stats) *out_lr_stats = lr_stats;
            return true;
        }

        if (route_ == StructuredRoute::SparseCSR) {
            const size_t max_nnz = nbytes / 4;
            SparseCsrMatrix patched;
            if (!sparse_->try_apply_sparse_delta(deltas, max_nnz, &patched)) return false;
            const uint64_t sp_stored = patched.serialized_bytes();
            const uint64_t sp_resident = patched.resident_bytes();
            const uint64_t sp_ws = checked_add64(checked_add64(sp_resident, io_bytes), records);
            const uint64_t sp_work = checked_add64(
                checked_mul64(patched.nnz(), checked_add64(K, 1)),
                checked_mul64(rows_, K));
            if (sp_work >= dense_work || sp_ws > opts.max_working_bytes) return false;

            StructuredDispatch next;
            next.rows_ = rows_;
            next.cols_ = cols_;
            next.max_working_bytes_ = opts.max_working_bytes;
            next.records_bytes_ = records;
            next.route_ = StructuredRoute::SparseCSR;
            next.working_bytes_ = sp_ws;
            next.stored_bytes_ = sp_stored;
            next.estimates_.push_back({StructuredRoute::SparseCSR, sp_ws, sp_stored, sp_work, true});
            next.estimates_.push_back({StructuredRoute::Dense, dense_ws, logical, dense_work, dense_ws <= opts.max_working_bytes});
            next.sparse_ = std::make_unique<SparseCsrMatrix>(std::move(patched));
            *out = std::move(next);
            return true;
        }

        // ExactLowRank sparse-delta path
        const size_t max_res_nnz = nbytes / 6;
        ExactLowRankMatrix patched;
        if (!lowrank_->try_apply_sparse_delta(deltas, max_res_nnz, &patched)) return false;
        return finalize_lowrank(std::move(patched));
    }

    bool try_patch_sparse_delta(const std::vector<uint8_t>& old_raw,
                                const std::vector<uint8_t>& new_raw,
                                const StructuredDispatchOptions& opts,
                                StructuredDispatch* out,
                                bool* out_used_auto_lowrank = nullptr,
                                ExactLowRankLowRankPatchResult* out_lr_stats = nullptr) const {
        if (old_raw.size() != new_raw.size()) return false;
        return try_patch_sparse_delta(old_raw.data(), new_raw.data(), old_raw.size(), opts, out,
                                      out_used_auto_lowrank, out_lr_stats);
    }

    bool try_patch_sparse_delta(const std::vector<int8_t>& old_raw,
                                const std::vector<int8_t>& new_raw,
                                const StructuredDispatchOptions& opts,
                                StructuredDispatch* out,
                                bool* out_used_auto_lowrank = nullptr,
                                ExactLowRankLowRankPatchResult* out_lr_stats = nullptr) const {
        if (old_raw.size() != new_raw.size()) return false;
        return try_patch_sparse_delta(reinterpret_cast<const uint8_t*>(old_raw.data()),
                                      reinterpret_cast<const uint8_t*>(new_raw.data()),
                                      old_raw.size(), opts, out,
                                      out_used_auto_lowrank, out_lr_stats);
    }

    const ExactLowRankMatrix* lowrank_matrix() const noexcept { return lowrank_.get(); }

    uint64_t lowrank_v_basis_hash64() const noexcept {
        if (route_ != StructuredRoute::ExactLowRank || !lowrank_) return 0;
        return lowrank_->v_basis_hash64();
    }

    bool shares_lowrank_v_basis(const StructuredDispatch& other) const noexcept {
        if (route_ != StructuredRoute::ExactLowRank || other.route_ != StructuredRoute::ExactLowRank) return false;
        if (!lowrank_ || !other.lowrank_) return false;
        return lowrank_->v_basis_equals(*other.lowrank_);
    }

    void compute_lowrank_vx(const int8_t* x_nk, uint32_t k_cols, std::vector<int64_t>* z_rk) const {
        if (route_ != StructuredRoute::ExactLowRank || !lowrank_) {
            throw std::logic_error("StructuredDispatch::compute_lowrank_vx requires ExactLowRank route");
        }
        lowrank_->compute_vx_projection(x_nk, k_cols, z_rk);
    }

    void gemm_i8_i64_with_precomputed_z(const int8_t* x_nk, uint32_t k_cols,
                                        const int64_t* z_rk, int64_t* y_mk,
                                        StructuredGemmStats* stats = nullptr) const {
        if (route_ != StructuredRoute::ExactLowRank || !lowrank_) {
            throw std::logic_error("StructuredDispatch::gemm_i8_i64_with_precomputed_z requires ExactLowRank route");
        }
        if (!rows_ || !cols_ || !k_cols) {
            throw std::invalid_argument("StructuredDispatch::gemm_i8_i64_with_precomputed_z invalid state");
        }
        if (runtime_working_bytes(k_cols) > max_working_bytes_) {
            throw std::length_error("StructuredDispatch::gemm_i8_i64_with_precomputed_z working set exceeds max_working_bytes");
        }
        lowrank_->gemm_i8_i64_with_precomputed_z(x_nk, k_cols, z_rk, y_mk, stats);
    }

    bool is_plan_drifted(uint32_t max_rank_threshold = 8, double max_residual_ratio = 0.08) const noexcept {
        if (route_ != StructuredRoute::ExactLowRank || !lowrank_) return false;
        if (lowrank_->rank() > max_rank_threshold) return true;
        const double total_elems = double(rows_) * double(cols_);
        return double(lowrank_->nnz_residual()) > total_elems * max_residual_ratio;
    }

    StructuredRoute route() const noexcept { return route_; }
    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint64_t working_bytes() const noexcept { return working_bytes_; }
    uint64_t stored_bytes() const noexcept { return stored_bytes_; }
    uint64_t max_working_bytes() const noexcept { return max_working_bytes_; }
    const std::vector<StructuredRouteEstimate>& estimates() const noexcept { return estimates_; }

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

    uint64_t work_estimate() const noexcept {
        for (const auto& est : estimates_) {
            if (est.route == route_) return est.work_units;
        }
        return 0;
    }

    // Lossless binary plan serialization with NSEP header + active-route payload + IEEE 802.3 CRC-32.
    std::vector<uint8_t> serialize_plan() const {
        using struct_detail::checked_mul64;
        if (!rows_ || !cols_) {
            throw std::invalid_argument("StructuredDispatch::serialize_plan empty plan");
        }
        std::vector<uint8_t> payload;
        switch (route_) {
            case StructuredRoute::SparseCSR:
                if (!sparse_) throw std::logic_error("StructuredDispatch::serialize_plan missing sparse payload");
                payload = sparse_->serialize();
                break;
            case StructuredRoute::ExactLowRank:
                if (!lowrank_) throw std::logic_error("StructuredDispatch::serialize_plan missing lowrank payload");
                payload = lowrank_->serialize();
                break;
            case StructuredRoute::BytePlane:
                if (!byteplane_) throw std::logic_error("StructuredDispatch::serialize_plan missing byteplane payload");
                payload = byteplane_->serialize();
                break;
            case StructuredRoute::Dictionary: {
                if (!unique_rows_ || unique_rows_ > rows_ || row_ids_.size() != rows_ ||
                    values_.size() != checked_mul64(unique_rows_, cols_)) {
                    throw std::logic_error("StructuredDispatch::serialize_plan invalid dictionary state");
                }
                payload.reserve(4 + size_t(rows_) * 4 + values_.size());
                abi_detail::put_u32(payload, unique_rows_);
                for (uint32_t id : row_ids_) abi_detail::put_u32(payload, id);
                payload.insert(payload.end(), values_.begin(), values_.end());
                break;
            }
            case StructuredRoute::Direct:
                if (!direct_ || !direct_source_) {
                    throw std::logic_error("StructuredDispatch::serialize_plan missing direct source");
                }
                payload = encode_packed_image(*direct_source_, rows_, cols_);
                break;
            case StructuredRoute::Dense:
                if (values_.size() != checked_mul64(rows_, cols_)) {
                    throw std::logic_error("StructuredDispatch::serialize_plan invalid dense payload");
                }
                payload = values_;
                break;
        }

        constexpr uint32_t kPlanMagicVersion = 1;
        std::vector<uint8_t> out;
        out.reserve(68 + payload.size() + 4);
        out.push_back(uint8_t('N'));
        out.push_back(uint8_t('S'));
        out.push_back(uint8_t('E'));
        out.push_back(uint8_t('P'));
        abi_detail::put_u32(out, kPlanMagicVersion);
        abi_detail::put_u32(out, rows_);
        abi_detail::put_u32(out, cols_);
        abi_detail::put_u32(out, static_cast<uint32_t>(route_));
        abi_detail::put_u64(out, working_bytes_);
        abi_detail::put_u64(out, stored_bytes_);
        abi_detail::put_u64(out, max_working_bytes_);
        abi_detail::put_u64(out, records_bytes_);
        abi_detail::put_u64(out, work_estimate());
        abi_detail::put_u64(out, uint64_t(payload.size()));
        out.insert(out.end(), payload.begin(), payload.end());
        const uint32_t checksum = crc32(out.data(), out.size());
        abi_detail::put_u32(out, checksum);
        return out;
    }

    // Strict, exception-safe binary plan deserializer: validates magic, version, CRC-32,
    // bounds, and route-specific invariants before assigning *out.
    static bool deserialize_plan(const uint8_t* blob, size_t len, StructuredDispatch* out) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        constexpr size_t kHeaderBytes = 68;
        constexpr size_t kTrailerBytes = 4;
        if (!blob || !out || len < kHeaderBytes + kTrailerBytes) return false;
        if (blob[0] != 'N' || blob[1] != 'S' || blob[2] != 'E' || blob[3] != 'P') return false;
        if (abi_detail::get_u32(blob + 4) != 1u) return false;

        const uint32_t stored_crc = abi_detail::get_u32(blob + len - kTrailerBytes);
        const uint32_t actual_crc = crc32(blob, len - kTrailerBytes);
        if (stored_crc != actual_crc) return false;

        const uint32_t rows = abi_detail::get_u32(blob + 8);
        const uint32_t cols = abi_detail::get_u32(blob + 12);
        const uint32_t route_raw = abi_detail::get_u32(blob + 16);
        const uint64_t plan_bytes = abi_detail::get_u64(blob + 20);
        const uint64_t stored_bytes = abi_detail::get_u64(blob + 28);
        const uint64_t max_wb = abi_detail::get_u64(blob + 36);
        const uint64_t rec_bytes = abi_detail::get_u64(blob + 44);
        const uint64_t work_est = abi_detail::get_u64(blob + 52);
        const uint64_t payload_len = abi_detail::get_u64(blob + 60);

        if (!rows || !cols || route_raw > static_cast<uint32_t>(StructuredRoute::Dense)) return false;
        if (payload_len != uint64_t(len - kHeaderBytes - kTrailerBytes)) return false;

        const uint8_t* payload = blob + kHeaderBytes;
        const auto route = static_cast<StructuredRoute>(route_raw);

        try {
            const uint64_t logical = checked_mul64(rows, cols);
            StructuredDispatch next;
            next.route_ = route;
            next.rows_ = rows;
            next.cols_ = cols;
            next.working_bytes_ = plan_bytes;
            next.stored_bytes_ = stored_bytes;
            next.max_working_bytes_ = max_wb;
            next.records_bytes_ = rec_bytes;
            next.estimates_.push_back({route, plan_bytes, stored_bytes, work_est, plan_bytes <= max_wb});

            switch (route) {
                case StructuredRoute::SparseCSR: {
                    auto sp = SparseCsrMatrix::deserialize(payload, size_t(payload_len));
                    if (sp.rows() != rows || sp.cols() != cols) return false;
                    next.sparse_ = std::make_unique<SparseCsrMatrix>(std::move(sp));
                    break;
                }
                case StructuredRoute::ExactLowRank: {
                    auto lr = ExactLowRankMatrix::deserialize(payload, size_t(payload_len));
                    if (lr.rows() != rows || lr.cols() != cols || !lr.rank() || lr.denominator() == 0) {
                        return false;
                    }
                    next.lowrank_ = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                    break;
                }
                case StructuredRoute::BytePlane: {
                    auto bp = BytePlaneMatrix::deserialize(payload, size_t(payload_len));
                    if (bp.rows() != rows || bp.cols() != cols) return false;
                    next.byteplane_ = std::make_unique<BytePlaneMatrix>(std::move(bp));
                    break;
                }
                case StructuredRoute::Dictionary: {
                    if (payload_len < 4) return false;
                    const uint32_t uniq = abi_detail::get_u32(payload);
                    if (!uniq || uniq > rows) return false;
                    const uint64_t ids_bytes = checked_mul64(rows, sizeof(uint32_t));
                    const uint64_t vals_bytes = checked_mul64(uniq, cols);
                    const uint64_t expected_len = checked_add64(4, checked_add64(ids_bytes, vals_bytes));
                    if (payload_len != expected_len) return false;
                    next.unique_rows_ = uniq;
                    next.row_ids_.resize(rows);
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t id = abi_detail::get_u32(payload + 4 + size_t(r) * 4);
                        if (id >= uniq) return false;
                        next.row_ids_[r] = id;
                    }
                    const uint8_t* vals_ptr = payload + 4 + size_t(ids_bytes);
                    next.values_.assign(vals_ptr, vals_ptr + size_t(vals_bytes));
                    break;
                }
                case StructuredRoute::Direct: {
                    std::vector<uint8_t> img_bytes(payload, payload + size_t(payload_len));
                    auto img = decode_packed_image(img_bytes, logical);
                    if (img.rows != rows || img.cols != cols) return false;
                    next.direct_ = std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(img.packed, rows, cols));
                    next.direct_source_ = std::make_unique<PackedMatrix>(std::move(img.packed));
                    break;
                }
                case StructuredRoute::Dense: {
                    if (payload_len != logical) return false;
                    next.values_.assign(payload, payload + size_t(payload_len));
                    break;
                }
            }
            *out = std::move(next);
            return true;
        } catch (...) {
            return false;
        }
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
