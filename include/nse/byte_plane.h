#pragma once
#include "exact_lowrank.h"

namespace nse {

class BytePlaneMatrix {
public:
    struct Plane {
        BytePlaneCodec codec = BytePlaneCodec::Dense;
        int8_t const_val = 0;
        std::unique_ptr<SparseCsrMatrix> sparse;
        std::unique_ptr<ExactLowRankMatrix> lowrank;
        std::vector<uint8_t> dense;
    };

private:
    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    uint8_t stride_ = 0;
    std::vector<Plane> planes_;

    static uint64_t plane_work_units(const Plane& pl, uint32_t rows, uint32_t pcols, uint64_t k_cols) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        switch (pl.codec) {
            case BytePlaneCodec::Constant:
                return (pl.const_val == 0) ? 0 : checked_add64(checked_mul64(pcols, k_cols), checked_mul64(rows, k_cols));
            case BytePlaneCodec::SparseCSR:
                return checked_add64(checked_mul64(pl.sparse->nnz(), checked_add64(k_cols, 1)), checked_mul64(rows, k_cols));
            case BytePlaneCodec::ExactLowRank: {
                const uint64_t pr = checked_mul64(checked_mul64(checked_add64(rows, pcols), pl.lowrank->rank()), k_cols);
                const uint64_t rw = checked_mul64(pl.lowrank->nnz_residual(), checked_add64(k_cols, 1));
                return checked_add64(checked_add64(pr, rw), checked_mul64(rows, k_cols));
            }
            case BytePlaneCodec::Dense:
                return checked_mul64(checked_mul64(rows, pcols), k_cols);
        }
        return checked_mul64(checked_mul64(rows, pcols), k_cols);
    }

    static uint64_t plane_serialized_bytes(const Plane& pl) {
        switch (pl.codec) {
            case BytePlaneCodec::Constant: return 0;
            case BytePlaneCodec::SparseCSR: return pl.sparse->serialized_bytes();
            case BytePlaneCodec::ExactLowRank: return pl.lowrank->serialized_bytes();
            case BytePlaneCodec::Dense: return pl.dense.size();
        }
        return 0;
    }

    static uint64_t plane_resident_bytes(const Plane& pl) {
        switch (pl.codec) {
            case BytePlaneCodec::Constant: return 0;
            case BytePlaneCodec::SparseCSR: return pl.sparse->resident_bytes();
            case BytePlaneCodec::ExactLowRank: return pl.lowrank->resident_bytes();
            case BytePlaneCodec::Dense: return pl.dense.size();
        }
        return 0;
    }

public:
    BytePlaneMatrix() = default;
    BytePlaneMatrix(const BytePlaneMatrix&) = delete;
    BytePlaneMatrix& operator=(const BytePlaneMatrix&) = delete;
    BytePlaneMatrix(BytePlaneMatrix&&) noexcept = default;
    BytePlaneMatrix& operator=(BytePlaneMatrix&&) noexcept = default;

    static bool try_encode(const uint8_t* data, uint32_t rows, uint32_t cols,
                           BytePlaneMatrix& out, uint32_t max_rank = 8, uint64_t k_hint = 1,
                           uint64_t work_bound = UINT64_MAX) {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        if (!rows || !cols || rows < 2) return false;
        const uint64_t logical = checked_mul64(rows, cols);
        const uint64_t dense_work = checked_add64(checked_mul64(logical, k_hint), checked_mul64(rows, k_hint));

        const uint64_t deinterleave_work = checked_mul64(cols, k_hint);
        if (work_bound != UINT64_MAX && deinterleave_work > work_bound) return false;

        bool found = false;
        uint64_t best_work = std::min(dense_work, work_bound);
        uint64_t best_stored = logical;
        BytePlaneMatrix best;

        for (uint8_t stride : {uint8_t(2), uint8_t(4)}) {
            if ((cols % stride) != 0) continue;
            const uint32_t pcols = cols / stride;
            if (pcols < 2) continue;
            const uint64_t plane_elems = checked_mul64(rows, pcols);

            std::vector<std::vector<uint8_t>> raw_planes(stride, std::vector<uint8_t>(size_t(plane_elems)));
            std::vector<bool> is_const(stride, true);
            std::vector<uint32_t> nnz_count(stride, 0);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* src_row = data + size_t(r) * cols;
                for (uint32_t j = 0; j < pcols; ++j) {
                    for (uint8_t s = 0; s < stride; ++s) {
                        const uint8_t b = src_row[size_t(j) * stride + s];
                        raw_planes[s][size_t(r) * pcols + j] = b;
                        if (b != raw_planes[s][0]) is_const[s] = false;
                        if (b != 0) ++nnz_count[s];
                    }
                }
            }

            // Quick structured-plane check to keep cold prepare fast on dense INT8 / random data:
            // At least one plane must be constant or sparse (<40% nnz) for S=4; for S=2 we also
            // allow low-rank detection if at least one plane is constant/sparse or has low distinct count.
            bool any_fast_struct = false;
            for (uint8_t s = 0; s < stride; ++s) {
                if (is_const[s] || uint64_t(nnz_count[s]) * 5 < plane_elems * 2) {
                    any_fast_struct = true;
                }
            }
            if (!any_fast_struct && stride == 4) continue;

            BytePlaneMatrix cand;
            cand.rows_ = rows;
            cand.cols_ = cols;
            cand.stride_ = stride;
            cand.planes_.resize(stride);

            bool any_non_dense = false;
            uint64_t acc_work = deinterleave_work;
            for (uint8_t s = 0; s < stride; ++s) {
                Plane pl;
                if (is_const[s]) {
                    pl.codec = BytePlaneCodec::Constant;
                    pl.const_val = struct_detail::to_i8(raw_planes[s][0]);
                    any_non_dense = true;
                } else {
                    // Start with Dense baseline for this plane
                    pl.codec = BytePlaneCodec::Dense;
                    pl.dense = raw_planes[s];
                    uint64_t pl_best_work = plane_work_units(pl, rows, pcols, k_hint);
                    uint64_t pl_best_bytes = pl.dense.size();

                    // Candidate A: SparseCSR
                    if (uint64_t(nnz_count[s]) * 2 < plane_elems) {
                        auto sp = std::make_unique<SparseCsrMatrix>(SparseCsrMatrix::encode(raw_planes[s].data(), rows, pcols));
                        Plane sp_pl;
                        sp_pl.codec = BytePlaneCodec::SparseCSR;
                        sp_pl.sparse = std::move(sp);
                        const uint64_t w = plane_work_units(sp_pl, rows, pcols, k_hint);
                        const uint64_t b = plane_serialized_bytes(sp_pl);
                        if (std::tie(w, b) < std::tie(pl_best_work, pl_best_bytes)) {
                            pl = std::move(sp_pl);
                            pl_best_work = w;
                            pl_best_bytes = b;
                            any_non_dense = true;
                        }
                    }

                    // Candidate B: ExactLowRank (skip if current best plane work already beats rank-1 lower bound)
                    const uint64_t lr_work_lb = checked_add64(
                        checked_mul64(checked_add64(rows, pcols), k_hint),
                        checked_mul64(rows, k_hint));
                    if (max_rank > 0 && (any_fast_struct || stride == 2) && pl_best_work > lr_work_lb &&
                        checked_add64(acc_work, lr_work_lb) <= best_work) {
                        ExactLowRankMatrix lr;
                        if (ExactLowRankMatrix::try_encode(raw_planes[s].data(), rows, pcols, lr, max_rank)) {
                            Plane lr_pl;
                            lr_pl.codec = BytePlaneCodec::ExactLowRank;
                            lr_pl.lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                            const uint64_t w = plane_work_units(lr_pl, rows, pcols, k_hint);
                            const uint64_t b = plane_serialized_bytes(lr_pl);
                            if (std::tie(w, b) < std::tie(pl_best_work, pl_best_bytes)) {
                                pl = std::move(lr_pl);
                                pl_best_work = w;
                                pl_best_bytes = b;
                                any_non_dense = true;
                            }
                        }
                    }
                }
                acc_work = checked_add64(acc_work, plane_work_units(pl, rows, pcols, k_hint));
                cand.planes_[s] = std::move(pl);
                if (acc_work > best_work) break;
            }
            if (acc_work > best_work) continue;

            if (!any_non_dense) continue;
            const uint64_t cand_work = cand.work_units(k_hint);
            const uint64_t cand_stored = cand.serialized_bytes();
            // Require strictly better work OR strictly smaller storage (while not worse in work)
            if ((cand_work < best_work) || (cand_work == best_work && cand_stored < best_stored)) {
                found = true;
                best_work = cand_work;
                best_stored = cand_stored;
                best = std::move(cand);
            }
        }

        if (!found) return false;
        out = std::move(best);
        return true;
    }

    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint8_t stride() const noexcept { return stride_; }
    BytePlaneCodec plane_codec(uint8_t s) const {
        if (s >= planes_.size()) throw std::out_of_range("BytePlaneMatrix::plane_codec out of range");
        return planes_[s].codec;
    }

    uint64_t work_units(uint64_t k_cols) const {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        if (!stride_) return 0;
        const uint32_t pcols = cols_ / stride_;
        uint64_t total = checked_mul64(cols_, k_cols); // de-interleave X gather overhead
        for (const auto& pl : planes_) {
            total = checked_add64(total, plane_work_units(pl, rows_, pcols, k_cols));
        }
        return total;
    }

    uint64_t payload_bytes() const {
        uint64_t total = sizeof(BytePlaneDescriptor);
        for (const auto& pl : planes_) {
            total = struct_detail::checked_add64(total, plane_serialized_bytes(pl));
        }
        return total;
    }

    uint64_t serialized_bytes() const {
        return struct_detail::checked_add64(kStructuredHeaderBytes, payload_bytes());
    }

    uint64_t resident_bytes() const {
        uint64_t total = struct_detail::checked_mul64(planes_.size(), sizeof(Plane));
        for (const auto& pl : planes_) {
            total = struct_detail::checked_add64(total, plane_resident_bytes(pl));
        }
        return total;
    }

    uint64_t scratch_bytes(uint32_t k_cols) const {
        using struct_detail::checked_add64;
        using struct_detail::checked_mul64;
        if (!stride_) return 0;
        const uint32_t pcols = cols_ / stride_;
        const uint64_t x_plane = checked_mul64(pcols, k_cols);
        uint64_t max_sub = 0;
        for (const auto& pl : planes_) {
            if (pl.codec == BytePlaneCodec::Constant && pl.const_val != 0) {
                max_sub = std::max(max_sub, checked_mul64(k_cols, sizeof(int64_t)));
            } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                uint64_t z_b = checked_mul64(checked_mul64(pl.lowrank->rank(), k_cols), sizeof(int64_t));
                if (k_cols > 1 && pl.lowrank->denominator() != 1) {
                    z_b = checked_add64(z_b, checked_mul64(k_cols, sizeof(int64_t)));
                }
                max_sub = std::max(max_sub, z_b);
            }
        }
        return checked_add64(x_plane, max_sub);
    }

    BytePlaneDescriptor descriptor() const noexcept {
        BytePlaneDescriptor d{};
        d.stride = stride_;
        for (size_t s = 0; s < planes_.size() && s < 4; ++s) {
            d.plane_codec[s] = uint8_t(planes_[s].codec);
            d.const_val[s] = (planes_[s].codec == BytePlaneCodec::Constant) ? planes_[s].const_val : int8_t(0);
            d.plane_bytes[s] = uint32_t(plane_serialized_bytes(planes_[s]));
        }
        return d;
    }

    BytePlaneMatrix clone() const {
        BytePlaneMatrix out;
        out.rows_ = rows_;
        out.cols_ = cols_;
        out.stride_ = stride_;
        out.planes_.resize(planes_.size());
        for (size_t s = 0; s < planes_.size(); ++s) {
            const auto& src_pl = planes_[s];
            Plane dst_pl;
            dst_pl.codec = src_pl.codec;
            dst_pl.const_val = src_pl.const_val;
            if (src_pl.sparse) dst_pl.sparse = std::make_unique<SparseCsrMatrix>(*src_pl.sparse);
            if (src_pl.lowrank) dst_pl.lowrank = std::make_unique<ExactLowRankMatrix>(*src_pl.lowrank);
            dst_pl.dense = src_pl.dense;
            out.planes_[s] = std::move(dst_pl);
        }
        return out;
    }

    // Incrementally patch BytePlane entries in-place within max_work_units.
    // Constant planes receiving localized mutations promote cleanly to SparseCSR
    // (if const_val == 0) or rank-1 ExactLowRank + sparse residual. Atomic: if
    // any plane fails or new work_units(k_hint) > max_work_units, *this is unchanged.
    bool try_patch_entries(const std::vector<PatchEntry>& diffs, uint64_t k_hint, uint64_t max_work_units) {
        if (!rows_ || !cols_ || !stride_ || planes_.size() != stride_) return false;
        if (diffs.empty()) return work_units(k_hint) <= max_work_units;

        const uint32_t pcols = cols_ / stride_;
        const uint64_t plane_elems = struct_detail::checked_mul64(rows_, pcols);
        std::vector<std::vector<PatchEntry>> plane_diffs(stride_);
        for (const auto& d : diffs) {
            if (d.row >= rows_ || d.col >= cols_) return false;
            const uint8_t s = uint8_t(d.col % stride_);
            plane_diffs[s].push_back({d.row, d.col / stride_, d.old_val, d.new_val});
        }

        // Stage non-Dense plane updates so *this stays untouched on failure.
        std::vector<bool> has_staged(stride_, false);
        std::vector<Plane> staged(stride_);
        uint64_t new_work = struct_detail::checked_mul64(cols_, k_hint);

        for (uint8_t s = 0; s < stride_; ++s) {
            const auto& pl = planes_[s];
            const auto& pds = plane_diffs[s];
            if (pds.empty() || pl.codec == BytePlaneCodec::Dense) {
                new_work = struct_detail::checked_add64(new_work, plane_work_units(pl, rows_, pcols, k_hint));
                continue;
            }
            if (pl.codec == BytePlaneCodec::Constant) {
                bool any_change = false;
                for (const auto& d : pds) {
                    if (struct_detail::to_i8(d.new_val) != pl.const_val) { any_change = true; break; }
                }
                if (!any_change) {
                    new_work = struct_detail::checked_add64(new_work, plane_work_units(pl, rows_, pcols, k_hint));
                    continue;
                }
                Plane promoted;
                if (pl.const_val == 0) {
                    auto sp = std::make_unique<SparseCsrMatrix>(SparseCsrMatrix::make_empty(rows_, pcols));
                    if (!sp->try_patch_entries(pds, size_t(plane_elems / 2))) return false;
                    promoted.codec = BytePlaneCodec::SparseCSR;
                    promoted.sparse = std::move(sp);
                } else {
                    // Build diffs relative to const_val for exact rank-1 + sparse residual
                    std::vector<PatchEntry> cdiffs;
                    cdiffs.reserve(pds.size());
                    const uint8_t cb = struct_detail::from_i8(pl.const_val);
                    for (const auto& d : pds) {
                        cdiffs.push_back({d.row, d.col, cb, d.new_val});
                    }
                    ExactLowRankMatrix lr;
                    if (!ExactLowRankMatrix::make_constant_plus_sparse(rows_, pcols, pl.const_val, cdiffs,
                                                                       size_t(plane_elems / 4), lr)) {
                        return false;
                    }
                    promoted.codec = BytePlaneCodec::ExactLowRank;
                    promoted.lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                }
                new_work = struct_detail::checked_add64(new_work, plane_work_units(promoted, rows_, pcols, k_hint));
                staged[s] = std::move(promoted);
                has_staged[s] = true;
            } else if (pl.codec == BytePlaneCodec::SparseCSR) {
                auto sp = std::make_unique<SparseCsrMatrix>(*pl.sparse);
                if (!sp->try_patch_entries(pds, size_t(plane_elems / 2))) return false;
                Plane cand;
                cand.codec = BytePlaneCodec::SparseCSR;
                cand.sparse = std::move(sp);
                new_work = struct_detail::checked_add64(new_work, plane_work_units(cand, rows_, pcols, k_hint));
                staged[s] = std::move(cand);
                has_staged[s] = true;
            } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                auto lr = std::make_unique<ExactLowRankMatrix>(*pl.lowrank);
                if (!lr->try_patch_entries(pds, size_t(plane_elems / 4))) return false;
                Plane cand;
                cand.codec = BytePlaneCodec::ExactLowRank;
                cand.lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
                new_work = struct_detail::checked_add64(new_work, plane_work_units(cand, rows_, pcols, k_hint));
                staged[s] = std::move(cand);
                has_staged[s] = true;
            }
        }

        if (new_work > max_work_units) return false;

        // Commit all staged planes and apply Dense plane byte updates.
        for (uint8_t s = 0; s < stride_; ++s) {
            if (has_staged[s]) {
                planes_[s] = std::move(staged[s]);
            } else if (planes_[s].codec == BytePlaneCodec::Dense && !plane_diffs[s].empty()) {
                for (const auto& d : plane_diffs[s]) {
                    planes_[s].dense[size_t(d.row) * pcols + d.col] = d.new_val;
                }
            }
        }
        return true;
    }

    std::vector<uint8_t> reconstruct() const {
        if (!rows_ || !cols_ || !stride_ || planes_.size() != stride_) {
            throw std::invalid_argument("BytePlaneMatrix::reconstruct empty");
        }
        const uint32_t pcols = cols_ / stride_;
        std::vector<uint8_t> out(size_t(struct_detail::checked_mul64(rows_, cols_)), 0);
        for (uint8_t s = 0; s < stride_; ++s) {
            const auto& pl = planes_[s];
            if (pl.codec == BytePlaneCodec::Constant) {
                const uint8_t b = struct_detail::from_i8(pl.const_val);
                for (uint32_t r = 0; r < rows_; ++r) {
                    uint8_t* dst = out.data() + size_t(r) * cols_;
                    for (uint32_t j = 0; j < pcols; ++j) dst[size_t(j) * stride_ + s] = b;
                }
            } else {
                std::vector<uint8_t> plane_bytes;
                const uint8_t* src = nullptr;
                if (pl.codec == BytePlaneCodec::SparseCSR) {
                    plane_bytes = pl.sparse->reconstruct();
                    src = plane_bytes.data();
                } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                    plane_bytes = pl.lowrank->reconstruct();
                    src = plane_bytes.data();
                } else {
                    src = pl.dense.data();
                }
                for (uint32_t r = 0; r < rows_; ++r) {
                    const uint8_t* src_row = src + size_t(r) * pcols;
                    uint8_t* dst = out.data() + size_t(r) * cols_;
                    for (uint32_t j = 0; j < pcols; ++j) dst[size_t(j) * stride_ + s] = src_row[j];
                }
            }
        }
        return out;
    }

    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !stride_ || !k_cols || planes_.size() != stride_) {
            throw std::invalid_argument("BytePlaneMatrix::gemm invalid shape");
        }
        const uint32_t pcols = cols_ / stride_;
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) *stats = StructuredGemmStats{};

        std::vector<uint8_t> x_plane(size_t(struct_detail::checked_mul64(pcols, k_cols)));
        for (uint8_t s = 0; s < stride_; ++s) {
            const auto& pl = planes_[s];
            if (pl.codec == BytePlaneCodec::Constant && pl.const_val == 0) {
                if (stats) stats->dense_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, pcols), k_cols);
                continue;
            }
            // De-interleave X^(s)(pcols x k_cols)
            if (k_cols == 1) {
                for (uint32_t j = 0; j < pcols; ++j) x_plane[j] = x[size_t(j) * stride_ + s];
            } else {
                for (uint32_t j = 0; j < pcols; ++j) {
                    std::copy_n(x + (size_t(j) * stride_ + s) * k_cols, k_cols, x_plane.data() + size_t(j) * k_cols);
                }
            }

            if (pl.codec == BytePlaneCodec::Constant) {
                const int64_t c = pl.const_val;
                if (k_cols == 1) {
                    int64_t sum = 0;
                    for (uint32_t j = 0; j < pcols; ++j) sum += int64_t(struct_detail::to_i8(x_plane[j]));
                    const int64_t contrib = c * sum;
                    for (uint32_t r = 0; r < rows_; ++r) y[r] += contrib;
                } else {
                    std::vector<int64_t> col_sum(k_cols, 0);
                    for (uint32_t j = 0; j < pcols; ++j) {
                        const uint8_t* xj = x_plane.data() + size_t(j) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) col_sum[k] += int64_t(struct_detail::to_i8(xj[k]));
                    }
                    for (uint32_t k = 0; k < k_cols; ++k) col_sum[k] *= c;
                    for (uint32_t r = 0; r < rows_; ++r) {
                        int64_t* yr = y.data() + size_t(r) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) yr[k] += col_sum[k];
                    }
                }
                if (stats) {
                    stats->dense_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, pcols), k_cols);
                    stats->factor_proj_macs += struct_detail::checked_mul64(pcols, k_cols);
                }
            } else if (pl.codec == BytePlaneCodec::SparseCSR) {
                pl.sparse->gemm_accumulate(x_plane.data(), k_cols, y.data(), stats);
            } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                pl.lowrank->gemm_accumulate(x_plane.data(), k_cols, y.data(), stats);
            } else {
                for (uint32_t r = 0; r < rows_; ++r) {
                    const uint8_t* prow = pl.dense.data() + size_t(r) * pcols;
                    int64_t* yr = y.data() + size_t(r) * k_cols;
                    for (uint32_t j = 0; j < pcols; ++j) {
                        const int64_t a = struct_detail::to_i8(prow[j]);
                        const uint8_t* xj = x_plane.data() + size_t(j) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) yr[k] += a * int64_t(struct_detail::to_i8(xj[k]));
                    }
                }
                if (stats) {
                    const uint64_t dm = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, pcols), k_cols);
                    stats->dense_macs += dm;
                    stats->dict_macs += dm;
                }
            }
        }
        return y;
    }

    std::vector<uint8_t> serialize() const {
        if (!rows_ || !cols_ || !stride_ || planes_.size() != stride_) {
            throw std::invalid_argument("BytePlaneMatrix::serialize empty");
        }
        std::vector<std::vector<uint8_t>> plane_blobs(stride_);
        BytePlaneDescriptor d{};
        d.stride = stride_;
        uint64_t total_payload = sizeof(BytePlaneDescriptor);
        for (uint8_t s = 0; s < stride_; ++s) {
            const auto& pl = planes_[s];
            d.plane_codec[s] = uint8_t(pl.codec);
            if (pl.codec == BytePlaneCodec::Constant) {
                d.const_val[s] = pl.const_val;
                d.plane_bytes[s] = 0;
            } else if (pl.codec == BytePlaneCodec::SparseCSR) {
                plane_blobs[s] = pl.sparse->serialize();
                if (plane_blobs[s].size() > UINT32_MAX) throw std::overflow_error("BytePlane plane blob exceeds uint32_t");
                d.plane_bytes[s] = uint32_t(plane_blobs[s].size());
            } else if (pl.codec == BytePlaneCodec::ExactLowRank) {
                plane_blobs[s] = pl.lowrank->serialize();
                if (plane_blobs[s].size() > UINT32_MAX) throw std::overflow_error("BytePlane plane blob exceeds uint32_t");
                d.plane_bytes[s] = uint32_t(plane_blobs[s].size());
            } else {
                plane_blobs[s] = pl.dense;
                if (plane_blobs[s].size() > UINT32_MAX) throw std::overflow_error("BytePlane plane blob exceeds uint32_t");
                d.plane_bytes[s] = uint32_t(plane_blobs[s].size());
            }
            total_payload = struct_detail::checked_add64(total_payload, d.plane_bytes[s]);
        }

        std::vector<uint8_t> payload;
        payload.reserve(size_t(total_payload));
        payload.push_back(d.stride);
        for (int i = 0; i < 4; ++i) payload.push_back(d.plane_codec[i]);
        for (int i = 0; i < 4; ++i) payload.push_back(struct_detail::from_i8(d.const_val[i]));
        for (int i = 0; i < 7; ++i) payload.push_back(0);
        for (int i = 0; i < 4; ++i) abi_detail::put_u32(payload, d.plane_bytes[i]);
        for (uint8_t s = 0; s < stride_; ++s) {
            payload.insert(payload.end(), plane_blobs[s].begin(), plane_blobs[s].end());
        }

        StructuredBlobHeader h{};
        h.kind = uint8_t(StructuredKind::BytePlane);
        h.flags = 0;
        h.rows = rows_;
        h.cols = cols_;
        h.rank = stride_;
        h.nnz = 0;
        h.denominator = 1;
        h.payload_bytes = payload.size();
        h.payload_crc32 = crc32(payload.data(), payload.size());

        std::vector<uint8_t> blob = abi_detail::encode_header(h);
        blob.insert(blob.end(), payload.begin(), payload.end());
        return blob;
    }

    static BytePlaneMatrix deserialize(const uint8_t* data, size_t size) {
        const StructuredBlobHeader h = abi_detail::decode_and_verify_header(data, size);
        if (h.kind != uint8_t(StructuredKind::BytePlane)) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize kind mismatch");
        }
        if (h.flags != 0 || h.denominator != 1 || h.nnz != 0) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize invalid header metadata");
        }
        if (h.rank != 2 && h.rank != 4) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize unsupported stride");
        }
        if ((h.cols % h.rank) != 0) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize cols not divisible by stride");
        }
        if (h.payload_bytes < sizeof(BytePlaneDescriptor)) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize payload shorter than descriptor");
        }

        const uint8_t* p = data + kStructuredHeaderBytes;
        BytePlaneDescriptor d{};
        d.stride = p[0];
        for (int i = 0; i < 4; ++i) d.plane_codec[i] = p[1 + i];
        for (int i = 0; i < 4; ++i) d.const_val[i] = struct_detail::to_i8(p[5 + i]);
        for (int i = 0; i < 7; ++i) {
            if (p[9 + i] != 0) throw std::invalid_argument("BytePlaneMatrix::deserialize non-zero reserved bytes");
        }
        for (int i = 0; i < 4; ++i) d.plane_bytes[i] = abi_detail::get_u32(p + 16 + 4 * i);

        if (d.stride != h.rank) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize descriptor stride mismatch");
        }
        for (uint8_t s = d.stride; s < 4; ++s) {
            if (d.plane_codec[s] != 0 || d.const_val[s] != 0 || d.plane_bytes[s] != 0) {
                throw std::invalid_argument("BytePlaneMatrix::deserialize non-zero unused plane slot");
            }
        }
        uint64_t expected = sizeof(BytePlaneDescriptor);
        for (uint8_t s = 0; s < d.stride; ++s) {
            expected = struct_detail::checked_add64(expected, d.plane_bytes[s]);
        }
        if (expected != h.payload_bytes) {
            throw std::invalid_argument("BytePlaneMatrix::deserialize plane lengths mismatch payload");
        }

        const uint32_t pcols = h.cols / d.stride;
        const uint64_t plane_elems = struct_detail::checked_mul64(h.rows, pcols);
        BytePlaneMatrix out;
        out.rows_ = h.rows;
        out.cols_ = h.cols;
        out.stride_ = d.stride;
        out.planes_.resize(d.stride);

        const uint8_t* cur = p + sizeof(BytePlaneDescriptor);
        for (uint8_t s = 0; s < d.stride; ++s) {
            const uint32_t len = d.plane_bytes[s];
            Plane pl;
            if (d.plane_codec[s] == uint8_t(BytePlaneCodec::Constant)) {
                if (len != 0) throw std::invalid_argument("BytePlaneMatrix::deserialize constant plane has non-zero bytes");
                pl.codec = BytePlaneCodec::Constant;
                pl.const_val = d.const_val[s];
            } else if (d.plane_codec[s] == uint8_t(BytePlaneCodec::SparseCSR)) {
                if (d.const_val[s] != 0) throw std::invalid_argument("BytePlaneMatrix::deserialize non-zero const_val");
                auto sp = SparseCsrMatrix::deserialize(cur, len);
                if (sp.rows() != h.rows || sp.cols() != pcols) {
                    throw std::invalid_argument("BytePlaneMatrix::deserialize sparse plane shape mismatch");
                }
                pl.codec = BytePlaneCodec::SparseCSR;
                pl.sparse = std::make_unique<SparseCsrMatrix>(std::move(sp));
            } else if (d.plane_codec[s] == uint8_t(BytePlaneCodec::ExactLowRank)) {
                if (d.const_val[s] != 0) throw std::invalid_argument("BytePlaneMatrix::deserialize non-zero const_val");
                auto lr = ExactLowRankMatrix::deserialize(cur, len);
                if (lr.rows() != h.rows || lr.cols() != pcols) {
                    throw std::invalid_argument("BytePlaneMatrix::deserialize lowrank plane shape mismatch");
                }
                pl.codec = BytePlaneCodec::ExactLowRank;
                pl.lowrank = std::make_unique<ExactLowRankMatrix>(std::move(lr));
            } else if (d.plane_codec[s] == uint8_t(BytePlaneCodec::Dense)) {
                if (d.const_val[s] != 0) throw std::invalid_argument("BytePlaneMatrix::deserialize non-zero const_val");
                if (len != plane_elems) {
                    throw std::invalid_argument("BytePlaneMatrix::deserialize dense plane length mismatch");
                }
                pl.codec = BytePlaneCodec::Dense;
                pl.dense.assign(cur, cur + len);
            } else {
                throw std::invalid_argument("BytePlaneMatrix::deserialize unknown plane codec");
            }
            out.planes_[s] = std::move(pl);
            cur += len;
        }
        return out;
    }
};

// ============================================================================
// 3. Unified 6-Route Batch-Aware Structured Dispatch
//    Routes: Direct (Coordinate), Dictionary, SparseCSR, ExactLowRank, BytePlane, Dense
// ============================================================================
enum class StructuredRoute { Direct, Dictionary, SparseCSR, ExactLowRank, BytePlane, Dense };

inline const char* structured_route_name(StructuredRoute r) noexcept {
    switch (r) {
        case StructuredRoute::Direct: return "direct";
        case StructuredRoute::Dictionary: return "dictionary";
        case StructuredRoute::SparseCSR: return "sparse_csr";
        case StructuredRoute::ExactLowRank: return "exact_lowrank";
        case StructuredRoute::BytePlane: return "byte_plane";
        case StructuredRoute::Dense: return "dense";
    }
    return "invalid";
}


} // namespace nse
