#pragma once
#include "sparse_csr.h"

namespace nse {

struct ExactLowRankLowRankPatchConfig {
    int32_t max_rank = 16;
    double max_residual_ratio = 0.25;
    bool enable_collinear_merge = true;
    int32_t max_auto_delta_rank = 4;
};

struct ExactLowRankLowRankPatchResult {
    bool patched = false;
    int32_t merged_cols = 0;
    int32_t appended_cols = 0;
    int32_t dropped_zero_cols = 0;
    int32_t new_rank = 0;
    std::size_t residual_delta_nnz = 0;
};

class ExactLowRankMatrix;

namespace lowrank_patch_detail {
inline bool patch_factors_scaled(
    const ExactLowRankMatrix& base,
    int64_t target_denom,
    int32_t delta_r,
    const int32_t* scaled_delta_u,
    const int32_t* delta_v,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats);
} // namespace lowrank_patch_detail

inline bool patch_exact_lowrank_factors(
    const ExactLowRankMatrix& base,
    int32_t delta_r,
    const int32_t* delta_u,
    const int32_t* delta_v,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats = nullptr);

inline bool try_patch_exact_lowrank_dense_delta(
    const ExactLowRankMatrix& base,
    const int8_t* old_w,
    const int8_t* new_w,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats = nullptr);

class ExactLowRankMatrix {
    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    uint32_t rank_ = 0;
    int64_t denominator_ = 1;
    uint8_t u_bytes_ = 4; // 1, 2, or 4
    uint8_t v_bytes_ = 2; // 1 or 2
    bool col_u16_ = true;

    std::vector<int32_t> u_; // rows_ * rank_ (row-major)
    std::vector<int16_t> v_; // cols_ * rank_ (row-major: V_{j, t} at j*rank_ + t)
    std::vector<uint32_t> res_row_ptr_;
    std::vector<uint32_t> res_col_idx_;
    std::vector<int16_t> res_values_;

    void update_element_widths() {
        int32_t u_max = 0;
        for (int32_t x : u_) {
            int64_t a = x < 0 ? -int64_t(x) : int64_t(x);
            if (a > u_max) u_max = int32_t(std::min<int64_t>(a, INT32_MAX));
        }
        u_bytes_ = (u_max <= 127) ? 1 : ((u_max <= 32767) ? 2 : 4);

        int32_t v_max = 0;
        for (int16_t x : v_) {
            int32_t a = x < 0 ? -int32_t(x) : int32_t(x);
            if (a > v_max) v_max = a;
        }
        v_bytes_ = (v_max <= 127) ? 1 : 2;
        col_u16_ = (cols_ <= 65536u);
    }

    // Small dense linear solver (Gaussian elimination with partial pivoting) for r <= 8.
    static bool solve_small(std::vector<double>& G, std::vector<double>& b, uint32_t dim, std::vector<double>& x) {
        x.assign(dim, 0.0);
        for (uint32_t p = 0; p < dim; ++p) {
            uint32_t piv = p;
            double best_v = std::abs(G[size_t(p) * dim + p]);
            for (uint32_t i = p + 1; i < dim; ++i) {
                double av = std::abs(G[size_t(i) * dim + p]);
                if (av > best_v) { best_v = av; piv = i; }
            }
            if (best_v < 1e-12) return false;
            if (piv != p) {
                for (uint32_t j = p; j < dim; ++j) std::swap(G[size_t(p) * dim + j], G[size_t(piv) * dim + j]);
                std::swap(b[p], b[piv]);
            }
            const double diag = G[size_t(p) * dim + p];
            for (uint32_t i = p + 1; i < dim; ++i) {
                const double f = G[size_t(i) * dim + p] / diag;
                for (uint32_t j = p; j < dim; ++j) G[size_t(i) * dim + j] -= f * G[size_t(p) * dim + j];
                b[i] -= f * b[p];
            }
        }
        for (int i = int(dim) - 1; i >= 0; --i) {
            double s = b[size_t(i)];
            for (uint32_t j = uint32_t(i) + 1; j < dim; ++j) s -= G[size_t(i) * dim + j] * x[j];
            x[size_t(i)] = s / G[size_t(i) * dim + size_t(i)];
        }
        return true;
    }

    // Exact __int128 Bareiss adjugate / CUR skeleton builder from a clean r-cross:
    //   clean_W: r x r (row-major) pivot intersection
    //   clean_C: rows x r (row-major) pivot columns
    //   clean_R: r x cols (row-major) pivot rows
    // Verifies Theorem 2 overflow safety and Theorem 1 exact divisibility, and builds exact
    // sparse residual R against true_data in a single fast int64 pass.
    static bool build_skeleton_from_clean_cross(const int8_t* clean_W, const int8_t* clean_C,
                                                const int8_t* clean_R, const uint8_t* true_data,
                                                uint32_t rows, uint32_t cols, uint32_t r,
                                                ExactLowRankMatrix& out) {
        if (r == 0 || r > 8u) return false;

        std::vector<std::vector<i128>> W(r, std::vector<i128>(r, 0));
        for (uint32_t a = 0; a < r; ++a) {
            for (uint32_t b = 0; b < r; ++b) {
                W[a][b] = i128(clean_W[size_t(a) * r + b]);
            }
        }
        i128 detW = 0;
        if (!struct_detail::bareiss_det(W, detW) || detW == 0) return false;

        std::vector<std::vector<i128>> adj(r, std::vector<i128>(r, 0));
        if (r == 1) {
            adj[0][0] = 1;
        } else {
            std::vector<std::vector<i128>> minor(r - 1, std::vector<i128>(r - 1, 0));
            for (uint32_t a = 0; a < r; ++a) {
                for (uint32_t b = 0; b < r; ++b) {
                    uint32_t mr = 0;
                    for (uint32_t i = 0; i < r; ++i) {
                        if (i == b) continue;
                        uint32_t mc = 0;
                        for (uint32_t j = 0; j < r; ++j) {
                            if (j == a) continue;
                            minor[mr][mc++] = W[i][j];
                        }
                        ++mr;
                    }
                    i128 md = 0;
                    if (!struct_detail::bareiss_det(minor, md)) return false;
                    adj[a][b] = ((a + b) & 1u) ? -md : md;
                }
            }
        }

        if (detW < 0) {
            detW = -detW;
            for (auto& row_adj : adj) for (auto& x : row_adj) x = -x;
        }

        std::vector<i128> u_tilde(size_t(rows) * r, 0);
        i128 g = detW;
        for (uint32_t i = 0; i < rows; ++i) {
            const int8_t* ci = clean_C + size_t(i) * r;
            for (uint32_t t = 0; t < r; ++t) {
                i128 acc = 0;
                for (uint32_t b = 0; b < r; ++b) {
                    acc += i128(ci[b]) * adj[b][t];
                }
                u_tilde[size_t(i) * r + t] = acc;
                if (acc != 0) g = struct_detail::gcd128(g, acc);
            }
        }
        if (g <= 0) return false;

        const i128 denom128 = detW / g;
        if (denom128 <= 0 || denom128 > (i128(1) << 30)) return false;
        const int64_t denom = int64_t(denom128);

        std::vector<int32_t> U(size_t(rows) * r);
        uint64_t u_max = 0;
        for (size_t idx = 0; idx < U.size(); ++idx) {
            const i128 val = u_tilde[idx] / g;
            if (val < -i128(INT32_MAX) || val > i128(INT32_MAX)) return false;
            U[idx] = int32_t(val);
            const uint64_t av = uint64_t(val < 0 ? -val : val);
            if (av > u_max) u_max = av;
        }

        std::vector<int16_t> V(size_t(cols) * r);
        uint64_t v_max = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t t = 0; t < r; ++t) {
                const int16_t vv = int16_t(clean_R[size_t(t) * cols + j]);
                V[size_t(j) * r + t] = vv;
                const uint64_t av = uint64_t(vv < 0 ? -vv : vv);
                if (av > v_max) v_max = av;
            }
        }

        // Theorem 2: Verify strict int64 overflow safety
        if (!struct_detail::check_lowrank_overflow_safe(r, cols, u_max, v_max)) return false;

        // Theorem 1: Verify exact divisibility by D for ALL (i, j) and build exact residual against true_data.
        // Since r <= 8, |U| <= INT32_MAX, and |V| <= 128, |sum_t U[i,t]*V[j,t]| <= 8*2^31*128 < 2^41 << INT64_MAX.
        std::vector<uint32_t> r_ptr(size_t(rows) + 1, 0);
        std::vector<uint32_t> r_col;
        std::vector<int16_t> r_val;
        const uint64_t max_allowed_res = (uint64_t(rows) * cols) / 2;
        if (denom == 1) {
            for (uint32_t i = 0; i < rows; ++i) {
                const int32_t* ui = U.data() + size_t(i) * r;
                const uint8_t* ai = true_data + size_t(i) * cols;
                for (uint32_t j = 0; j < cols; ++j) {
                    const int16_t* vj = V.data() + size_t(j) * r;
                    int64_t prod = 0;
                    for (uint32_t t = 0; t < r; ++t) prod += int64_t(ui[t]) * int64_t(vj[t]);
                    const int64_t diff = int64_t(struct_detail::to_i8(ai[j])) - prod;
                    if (diff != 0) {
                        if (diff < -32767 || diff > 32767) return false;
                        if (r_col.size() >= max_allowed_res) return false;
                        r_col.push_back(j);
                        r_val.push_back(int16_t(diff));
                    }
                }
                r_ptr[size_t(i) + 1] = uint32_t(r_col.size());
            }
        } else {
            for (uint32_t i = 0; i < rows; ++i) {
                const int32_t* ui = U.data() + size_t(i) * r;
                const uint8_t* ai = true_data + size_t(i) * cols;
                for (uint32_t j = 0; j < cols; ++j) {
                    const int16_t* vj = V.data() + size_t(j) * r;
                    int64_t prod = 0;
                    for (uint32_t t = 0; t < r; ++t) prod += int64_t(ui[t]) * int64_t(vj[t]);
                    if ((prod % denom) != 0) return false;
                    const int64_t pred = prod / denom;
                    const int64_t diff = int64_t(struct_detail::to_i8(ai[j])) - pred;
                    if (diff != 0) {
                        if (diff < -32767 || diff > 32767) return false;
                        if (r_col.size() >= max_allowed_res) return false;
                        r_col.push_back(j);
                        r_val.push_back(int16_t(diff));
                    }
                }
                r_ptr[size_t(i) + 1] = uint32_t(r_col.size());
            }
        }

        out.rows_ = rows;
        out.cols_ = cols;
        out.rank_ = r;
        out.denominator_ = denom;
        out.u_ = std::move(U);
        out.v_ = std::move(V);
        if (!r_val.empty()) {
            out.res_row_ptr_ = std::move(r_ptr);
            out.res_col_idx_ = std::move(r_col);
            out.res_values_ = std::move(r_val);
        } else {
            out.res_row_ptr_.clear();
            out.res_col_idx_.clear();
            out.res_values_.clear();
        }
        out.update_element_widths();
        return true;
    }

    // Method A: Exact Integer Pivot Skeleton (CUR) via Bareiss __int128 adjugate.
    // Fits exact integer skeleton on `basis_data`, then computes exact lossless residual
    // against `true_data` (allowing clean-subspace fitting even when `true_data` has outliers).
    static bool try_exact_skeleton(const uint8_t* basis_data, const uint8_t* true_data,
                                   uint32_t rows, uint32_t cols,
                                   uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0) return false;

        std::vector<double> work(size_t(rows) * cols);
        for (size_t i = 0; i < work.size(); ++i) work[i] = double(struct_detail::to_i8(basis_data[i]));

        std::vector<uint32_t> P, Q;
        P.reserve(r_cap);
        Q.reserve(r_cap);

        for (uint32_t step = 0; step < r_cap; ++step) {
            double best = 0.0;
            uint32_t best_r = 0, best_c = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                const double* wr = work.data() + size_t(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    const double av = std::abs(wr[c]);
                    if (av > best) { best = av; best_r = r; best_c = c; }
                }
            }
            if (best < 0.5) break;
            P.push_back(best_r);
            Q.push_back(best_c);

            const double piv = work[size_t(best_r) * cols + best_c];
            std::vector<double> col_vec(rows);
            for (uint32_t r = 0; r < rows; ++r) col_vec[r] = work[size_t(r) * cols + best_c] / piv;
            std::vector<double> row_vec(cols);
            for (uint32_t c = 0; c < cols; ++c) row_vec[c] = work[size_t(best_r) * cols + c];
            for (uint32_t r = 0; r < rows; ++r) {
                const double factor = col_vec[r];
                if (factor == 0.0) continue;
                double* wr = work.data() + size_t(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) wr[c] -= factor * row_vec[c];
            }
        }

        const uint32_t r = uint32_t(P.size());
        if (r == 0) return false;

        if (basis_data == true_data && r == r_cap) {
            const size_t max_res = work.size() / 2;
            size_t nz_rem = 0;
            for (size_t i = 0; i < work.size(); ++i) {
                if (std::abs(work[i]) >= 0.5) {
                    if (++nz_rem >= max_res) return false;
                }
            }
        }

        std::vector<int8_t> clean_W(size_t(r) * r);
        for (uint32_t a = 0; a < r; ++a) {
            for (uint32_t b = 0; b < r; ++b) {
                clean_W[size_t(a) * r + b] = struct_detail::to_i8(basis_data[size_t(P[a]) * cols + Q[b]]);
            }
        }
        std::vector<int8_t> clean_C(size_t(rows) * r);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t b = 0; b < r; ++b) {
                clean_C[size_t(i) * r + b] = struct_detail::to_i8(basis_data[size_t(i) * cols + Q[b]]);
            }
        }
        std::vector<int8_t> clean_R(size_t(r) * cols);
        for (uint32_t t = 0; t < r; ++t) {
            for (uint32_t j = 0; j < cols; ++j) {
                clean_R[size_t(t) * cols + j] = struct_detail::to_i8(basis_data[size_t(P[t]) * cols + j]);
            }
        }
        return build_skeleton_from_clean_cross(clean_W.data(), clean_C.data(), clean_R.data(),
                                               true_data, rows, cols, r, out);
    }

    // Deterministic subspace projection of M (m x n) onto rank r via block orthogonal iteration,
    // returning U (m x r), V (n x r), and out_L = U * V^T (m x n).
    static void project_rank_r_factors(const std::vector<double>& M, uint32_t m, uint32_t n, uint32_t r,
                                       std::vector<double>& out_U, std::vector<double>& out_V,
                                       std::vector<double>& out_L,
                                       bool warm_start = false, int power_iters = 5) {
        auto orthonormalize = [&](std::vector<double>& B, uint32_t n_rows) {
            for (uint32_t t = 0; t < r; ++t) {
                for (uint32_t prev = 0; prev < t; ++prev) {
                    double dot = 0.0;
                    for (uint32_t i = 0; i < n_rows; ++i) dot += B[size_t(i) * r + t] * B[size_t(i) * r + prev];
                    for (uint32_t i = 0; i < n_rows; ++i) B[size_t(i) * r + t] -= dot * B[size_t(i) * r + prev];
                }
                double nrm = 0.0;
                for (uint32_t i = 0; i < n_rows; ++i) nrm += B[size_t(i) * r + t] * B[size_t(i) * r + t];
                nrm = std::sqrt(nrm);
                if (nrm > 1e-12) {
                    for (uint32_t i = 0; i < n_rows; ++i) B[size_t(i) * r + t] /= nrm;
                }
            }
        };
        if (!warm_start || out_V.size() != size_t(n) * r) {
            out_V.assign(size_t(n) * r, 0.0);
            for (uint32_t t = 0; t < r; ++t) {
                for (uint32_t j = 0; j < n; ++j) {
                    out_V[size_t(j) * r + t] = std::cos(3.14159265358979323846 * (double(j) + 0.5) * double(t + 1) / double(n));
                }
            }
            orthonormalize(out_V, n);
        }

        out_U.assign(size_t(m) * r, 0.0);
        for (int iter = 0; iter < power_iters; ++iter) {
            std::fill(out_U.begin(), out_U.end(), 0.0);
            for (uint32_t i = 0; i < m; ++i) {
                const double* mi = M.data() + size_t(i) * n;
                double* yi = out_U.data() + size_t(i) * r;
                for (uint32_t j = 0; j < n; ++j) {
                    const double mij = mi[j];
                    if (mij == 0.0) continue;
                    const double* qj = out_V.data() + size_t(j) * r;
                    for (uint32_t t = 0; t < r; ++t) yi[t] += mij * qj[t];
                }
            }
            orthonormalize(out_U, m);
            std::fill(out_V.begin(), out_V.end(), 0.0);
            for (uint32_t i = 0; i < m; ++i) {
                const double* mi = M.data() + size_t(i) * n;
                const double* yi = out_U.data() + size_t(i) * r;
                for (uint32_t j = 0; j < n; ++j) {
                    const double mij = mi[j];
                    if (mij == 0.0) continue;
                    double* qj = out_V.data() + size_t(j) * r;
                    for (uint32_t t = 0; t < r; ++t) qj[t] += mij * yi[t];
                }
            }
            orthonormalize(out_V, n);
        }
        // Final out_U = M * out_V, then out_L = out_U * out_V^T
        std::fill(out_U.begin(), out_U.end(), 0.0);
        for (uint32_t i = 0; i < m; ++i) {
            const double* mi = M.data() + size_t(i) * n;
            double* yi = out_U.data() + size_t(i) * r;
            for (uint32_t j = 0; j < n; ++j) {
                const double mij = mi[j];
                if (mij == 0.0) continue;
                const double* qj = out_V.data() + size_t(j) * r;
                for (uint32_t t = 0; t < r; ++t) yi[t] += mij * qj[t];
            }
        }
        out_L.assign(size_t(m) * n, 0.0);
        for (uint32_t i = 0; i < m; ++i) {
            const double* yi = out_U.data() + size_t(i) * r;
            double* li = out_L.data() + size_t(i) * n;
            for (uint32_t j = 0; j < n; ++j) {
                const double* qj = out_V.data() + size_t(j) * r;
                double acc = 0.0;
                for (uint32_t t = 0; t < r; ++t) acc += yi[t] * qj[t];
                li[j] = acc;
            }
        }
    }

    // Method B (H7a): Deterministic Subsampled RPCA + Sparse-Pivot Exact Integer Skeleton.
    // For large matrices (rows > 64 || cols > 64), runs RPCA + masked ALS on a deterministic
    // strided submatrix A_sub (ms x ns, ms,ns <= 48), extends U_f and V_f via robust 2-pass
    // inlier least-squares against the sampled cross, extracts clean pivots from A_sub, and
    // builds the exact __int128 Bareiss skeleton directly from the clean r-cross without ever
    // allocating or materializing an M x N floating-point L_proj.
    static bool try_rpca_skeleton_subsampled_grid(const uint8_t* data, uint32_t rows, uint32_t cols,
                                                  uint32_t r_cap, uint32_t offset_r, uint32_t offset_c,
                                                  ExactLowRankMatrix& out) {
        const size_t mn = size_t(rows) * cols;
        const uint32_t ms = std::min<uint32_t>(rows, 48u);
        const uint32_t ns = std::min<uint32_t>(cols, 48u);

        std::vector<uint32_t> S_r(ms), S_c(ns);
        for (uint32_t a = 0; a < ms; ++a) S_r[a] = uint32_t(((uint64_t(a) * rows) / ms + offset_r) % rows);
        for (uint32_t b = 0; b < ns; ++b) S_c[b] = uint32_t(((uint64_t(b) * cols) / ns + offset_c) % cols);

        const size_t sub_mn = size_t(ms) * ns;
        std::vector<double> A_sub(sub_mn);
        for (uint32_t a = 0; a < ms; ++a) {
            const uint8_t* row_ptr = data + size_t(S_r[a]) * cols;
            double* dst = A_sub.data() + size_t(a) * ns;
            for (uint32_t b = 0; b < ns; ++b) {
                dst[b] = double(struct_detail::to_i8(row_ptr[S_c[b]]));
            }
        }

        bool have_best = false;
        uint64_t best_bytes = UINT64_MAX;
        ExactLowRankMatrix best_cand;

        std::vector<double> L_cur_sub(sub_mn), L_proj_sub(sub_mn);
        std::vector<double> U_sub, V_sub;
        std::vector<double> sample(sub_mn);

        static constexpr uint32_t kRanks[] = {1, 2, 3, 4, 6, 8};
        for (uint32_t r : kRanks) {
            if (r > r_cap || r > ms || r > ns) break;

            // (a) Deterministic RPCA alternating projection on A_sub (ms x ns)
            L_cur_sub = A_sub;
            double prev_p75 = 1e9;
            for (int iter = 0; iter < 7; ++iter) {
                project_rank_r_factors(L_cur_sub, ms, ns, r, U_sub, V_sub, L_proj_sub, iter > 0, (iter == 0) ? 5 : 2);
                for (size_t k = 0; k < sub_mn; ++k) sample[k] = std::abs(A_sub[k] - L_proj_sub[k]);
                std::nth_element(sample.begin(), sample.begin() + (sub_mn * 3) / 4, sample.end());
                const double p75 = sample[(sub_mn * 3) / 4];
                const bool stalled = (iter > 0 && p75 > 0.45 && p75 >= prev_p75 * 0.92);
                prev_p75 = p75;
                if ((iter == 0 && p75 > 20.0) || stalled) break;
                if (p75 < 0.05) break;
                const double thresh = std::max(0.55, 3.0 * p75);
                for (size_t k = 0; k < sub_mn; ++k) {
                    L_cur_sub[k] = (std::abs(A_sub[k] - L_proj_sub[k]) > thresh) ? L_proj_sub[k] : A_sub[k];
                }
            }
            if (prev_p75 > 0.45) continue;

            // 3-pass masked least-squares refinement ONLY on A_sub (ms x ns)
            std::vector<double> G(size_t(r) * r), rhs(r), sol(r);
            for (int m_pass = 0; m_pass < 3; ++m_pass) {
                const double inlier_th = (m_pass == 0) ? 0.55 : 0.35;
                for (uint32_t a = 0; a < ms; ++a) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    const double* a_row = A_sub.data() + size_t(a) * ns;
                    const double* l_row = L_proj_sub.data() + size_t(a) * ns;
                    for (uint32_t b = 0; b < ns; ++b) {
                        if (std::abs(a_row[b] - l_row[b]) > inlier_th) continue;
                        const double aij = a_row[b];
                        const double* vb = V_sub.data() + size_t(b) * r;
                        for (uint32_t p = 0; p < r; ++p) {
                            rhs[p] += vb[p] * aij;
                            for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += vb[p] * vb[q];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t p = 0; p < r; ++p) U_sub[size_t(a) * r + p] = sol[p];
                    }
                }
                for (uint32_t b = 0; b < ns; ++b) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t a = 0; a < ms; ++a) {
                        const double aij = A_sub[size_t(a) * ns + b];
                        if (std::abs(aij - L_proj_sub[size_t(a) * ns + b]) > inlier_th) continue;
                        const double* ua = U_sub.data() + size_t(a) * r;
                        for (uint32_t p = 0; p < r; ++p) {
                            rhs[p] += ua[p] * aij;
                            for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += ua[p] * ua[q];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t p = 0; p < r; ++p) V_sub[size_t(b) * r + p] = sol[p];
                    }
                }
                for (uint32_t a = 0; a < ms; ++a) {
                    const double* ua = U_sub.data() + size_t(a) * r;
                    double* l_row = L_proj_sub.data() + size_t(a) * ns;
                    for (uint32_t b = 0; b < ns; ++b) {
                        const double* vb = V_sub.data() + size_t(b) * r;
                        double acc = 0.0;
                        for (uint32_t t = 0; t < r; ++t) acc += ua[t] * vb[t];
                        l_row[b] = acc;
                    }
                }
            }

            // (b) Extend U_f (rows x r) against sampled columns S_c using V_sub,
            //     and V_f (cols x r) against sampled rows S_r using U_sub.
            //     Each row/col uses 1 initial unweighted LS solve + adaptive inlier-refit
            //     pass(es) to prevent sparse outliers in the sampled cross from corrupting it.
            std::vector<double> G_base(size_t(r) * r, 0.0);
            for (uint32_t b = 0; b < ns; ++b) {
                const double* vb = V_sub.data() + size_t(b) * r;
                for (uint32_t p = 0; p < r; ++p) {
                    for (uint32_t q = 0; q < r; ++q) G_base[size_t(p) * r + q] += vb[p] * vb[q];
                }
            }

            std::vector<double> U_f(size_t(rows) * r, 0.0);
            std::vector<double> vals_c(ns), errs_c(ns), errs_c_tmp(ns);
            for (uint32_t i = 0; i < rows; ++i) {
                const uint8_t* row_ptr = data + size_t(i) * cols;
                std::fill(rhs.begin(), rhs.end(), 0.0);
                for (uint32_t b = 0; b < ns; ++b) {
                    const double y = double(struct_detail::to_i8(row_ptr[S_c[b]]));
                    vals_c[b] = y;
                    const double* vb = V_sub.data() + size_t(b) * r;
                    for (uint32_t p = 0; p < r; ++p) rhs[p] += vb[p] * y;
                }
                G = G_base;
                if (!solve_small(G, rhs, r, sol)) continue;

                // Check residuals; if any entry > 0.55, perform adaptive inlier refit + polish
                double max_err = 0.0;
                for (uint32_t b = 0; b < ns; ++b) {
                    const double* vb = V_sub.data() + size_t(b) * r;
                    double pred = 0.0;
                    for (uint32_t t = 0; t < r; ++t) pred += sol[t] * vb[t];
                    const double e = std::abs(vals_c[b] - pred);
                    errs_c[b] = e;
                    if (e > max_err) max_err = e;
                }
                if (max_err > 0.55) {
                    errs_c_tmp = errs_c;
                    std::nth_element(errs_c_tmp.begin(), errs_c_tmp.begin() + (ns * 3) / 4, errs_c_tmp.end());
                    const double row_p75 = errs_c_tmp[(ns * 3) / 4];
                    const double th1 = std::max(0.55, 2.5 * row_p75);
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t b = 0; b < ns; ++b) {
                        if (errs_c[b] > th1) continue;
                        const double y = vals_c[b];
                        const double* vb = V_sub.data() + size_t(b) * r;
                        for (uint32_t p = 0; p < r; ++p) {
                            rhs[p] += vb[p] * y;
                            for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += vb[p] * vb[q];
                        }
                    }
                    std::vector<double> sol2;
                    if (solve_small(G, rhs, r, sol2)) {
                        sol = std::move(sol2);
                        {
                            std::fill(G.begin(), G.end(), 0.0);
                            std::fill(rhs.begin(), rhs.end(), 0.0);
                            for (uint32_t b = 0; b < ns; ++b) {
                                const double* vb = V_sub.data() + size_t(b) * r;
                                double pred = 0.0;
                                for (uint32_t t = 0; t < r; ++t) pred += sol[t] * vb[t];
                                if (std::abs(vals_c[b] - pred) > 0.55) continue;
                                const double y = vals_c[b];
                                for (uint32_t p = 0; p < r; ++p) {
                                    rhs[p] += vb[p] * y;
                                    for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += vb[p] * vb[q];
                                }
                            }
                            if (solve_small(G, rhs, r, sol2)) sol = std::move(sol2);
                        }
                    }
                    uint32_t inliers = 0;
                    for (uint32_t b = 0; b < ns; ++b) {
                        const double* vb = V_sub.data() + size_t(b) * r;
                        double pred = 0.0;
                        for (uint32_t t = 0; t < r; ++t) pred += sol[t] * vb[t];
                        if (std::abs(vals_c[b] - pred) <= 0.55) ++inliers;
                    }
                    if (inliers < std::max<uint32_t>(r, ns / 4u)) continue;
                }
                for (uint32_t t = 0; t < r; ++t) U_f[size_t(i) * r + t] = sol[t];
            }

            std::fill(G_base.begin(), G_base.end(), 0.0);
            for (uint32_t a = 0; a < ms; ++a) {
                const double* ua = U_sub.data() + size_t(a) * r;
                for (uint32_t p = 0; p < r; ++p) {
                    for (uint32_t q = 0; q < r; ++q) G_base[size_t(p) * r + q] += ua[p] * ua[q];
                }
            }

            std::vector<double> V_f(size_t(cols) * r, 0.0);
            std::vector<double> vals_r(ms), errs_r(ms), errs_r_tmp(ms);
            for (uint32_t j = 0; j < cols; ++j) {
                std::fill(rhs.begin(), rhs.end(), 0.0);
                for (uint32_t a = 0; a < ms; ++a) {
                    const double y = double(struct_detail::to_i8(data[size_t(S_r[a]) * cols + j]));
                    vals_r[a] = y;
                    const double* ua = U_sub.data() + size_t(a) * r;
                    for (uint32_t p = 0; p < r; ++p) rhs[p] += ua[p] * y;
                }
                G = G_base;
                if (!solve_small(G, rhs, r, sol)) continue;

                double max_err = 0.0;
                for (uint32_t a = 0; a < ms; ++a) {
                    const double* ua = U_sub.data() + size_t(a) * r;
                    double pred = 0.0;
                    for (uint32_t t = 0; t < r; ++t) pred += sol[t] * ua[t];
                    const double e = std::abs(vals_r[a] - pred);
                    errs_r[a] = e;
                    if (e > max_err) max_err = e;
                }
                if (max_err > 0.55) {
                    errs_r_tmp = errs_r;
                    std::nth_element(errs_r_tmp.begin(), errs_r_tmp.begin() + (ms * 3) / 4, errs_r_tmp.end());
                    const double col_p75 = errs_r_tmp[(ms * 3) / 4];
                    const double th1 = std::max(0.55, 2.5 * col_p75);
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t a = 0; a < ms; ++a) {
                        if (errs_r[a] > th1) continue;
                        const double y = vals_r[a];
                        const double* ua = U_sub.data() + size_t(a) * r;
                        for (uint32_t p = 0; p < r; ++p) {
                            rhs[p] += ua[p] * y;
                            for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += ua[p] * ua[q];
                        }
                    }
                    std::vector<double> sol2;
                    if (solve_small(G, rhs, r, sol2)) {
                        sol = std::move(sol2);
                        {
                            std::fill(G.begin(), G.end(), 0.0);
                            std::fill(rhs.begin(), rhs.end(), 0.0);
                            for (uint32_t a = 0; a < ms; ++a) {
                                const double* ua = U_sub.data() + size_t(a) * r;
                                double pred = 0.0;
                                for (uint32_t t = 0; t < r; ++t) pred += sol[t] * ua[t];
                                if (std::abs(vals_r[a] - pred) > 0.55) continue;
                                const double y = vals_r[a];
                                for (uint32_t p = 0; p < r; ++p) {
                                    rhs[p] += ua[p] * y;
                                    for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += ua[p] * ua[q];
                                }
                            }
                            if (solve_small(G, rhs, r, sol2)) sol = std::move(sol2);
                        }
                    }
                    uint32_t inliers = 0;
                    for (uint32_t a = 0; a < ms; ++a) {
                        const double* ua = U_sub.data() + size_t(a) * r;
                        double pred = 0.0;
                        for (uint32_t t = 0; t < r; ++t) pred += sol[t] * ua[t];
                        if (std::abs(vals_r[a] - pred) <= 0.55) ++inliers;
                    }
                    if (inliers < std::max<uint32_t>(r, ms / 4u)) continue;
                }
                for (uint32_t t = 0; t < r; ++t) V_f[size_t(j) * r + t] = sol[t];
            }

            // (c) Find r clean pivot rows P and r clean pivot columns Q from rounded L_sub (ms x ns)
            std::vector<double> work_sub(sub_mn);
            for (uint32_t a = 0; a < ms; ++a) {
                const double* ua = U_f.data() + size_t(S_r[a]) * r;
                double* w_row = work_sub.data() + size_t(a) * ns;
                for (uint32_t b = 0; b < ns; ++b) {
                    const double* vb = V_f.data() + size_t(S_c[b]) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ua[t] * vb[t];
                    w_row[b] = double(std::clamp<long long>(std::llround(acc), -128, 127));
                }
            }

            std::vector<uint32_t> P, Q;
            P.reserve(r);
            Q.reserve(r);
            std::vector<double> col_vec(ms), row_vec(ns);
            for (uint32_t step = 0; step < r; ++step) {
                double best = 0.0;
                uint32_t best_a = 0, best_b = 0;
                for (uint32_t a = 0; a < ms; ++a) {
                    const double* wr = work_sub.data() + size_t(a) * ns;
                    for (uint32_t b = 0; b < ns; ++b) {
                        const double av = std::abs(wr[b]);
                        if (av > best) { best = av; best_a = a; best_b = b; }
                    }
                }
                if (best < 0.5) break;
                P.push_back(S_r[best_a]);
                Q.push_back(S_c[best_b]);

                const double piv = work_sub[size_t(best_a) * ns + best_b];
                for (uint32_t a = 0; a < ms; ++a) col_vec[a] = work_sub[size_t(a) * ns + best_b] / piv;
                for (uint32_t b = 0; b < ns; ++b) row_vec[b] = work_sub[size_t(best_a) * ns + b];
                for (uint32_t a = 0; a < ms; ++a) {
                    const double factor = col_vec[a];
                    if (factor == 0.0) continue;
                    double* wr = work_sub.data() + size_t(a) * ns;
                    for (uint32_t b = 0; b < ns; ++b) wr[b] -= factor * row_vec[b];
                }
            }

            const uint32_t r_eff = uint32_t(P.size());
            if (r_eff == 0) continue;
            if (have_best && r_eff < r) break;

            // (d) Build clean r_eff-cross directly from U_f and V_f (no M x N L_proj!)
            std::vector<int8_t> clean_W(size_t(r_eff) * r_eff);
            for (uint32_t a = 0; a < r_eff; ++a) {
                const double* ua = U_f.data() + size_t(P[a]) * r;
                for (uint32_t b = 0; b < r_eff; ++b) {
                    const double* vb = V_f.data() + size_t(Q[b]) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ua[t] * vb[t];
                    clean_W[size_t(a) * r_eff + b] = int8_t(std::clamp<long long>(std::llround(acc), -128, 127));
                }
            }
            std::vector<int8_t> clean_C(size_t(rows) * r_eff);
            for (uint32_t i = 0; i < rows; ++i) {
                const double* ui = U_f.data() + size_t(i) * r;
                int8_t* ci = clean_C.data() + size_t(i) * r_eff;
                for (uint32_t b = 0; b < r_eff; ++b) {
                    const double* vb = V_f.data() + size_t(Q[b]) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ui[t] * vb[t];
                    ci[b] = int8_t(std::clamp<long long>(std::llround(acc), -128, 127));
                }
            }
            std::vector<int8_t> clean_R(size_t(r_eff) * cols);
            for (uint32_t t_row = 0; t_row < r_eff; ++t_row) {
                const double* up = U_f.data() + size_t(P[t_row]) * r;
                int8_t* rt = clean_R.data() + size_t(t_row) * cols;
                for (uint32_t j = 0; j < cols; ++j) {
                    const double* vj = V_f.data() + size_t(j) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += up[t] * vj[t];
                    rt[j] = int8_t(std::clamp<long long>(std::llround(acc), -128, 127));
                }
            }

            // (e) Exact __int128 Bareiss skeleton + Theorem 2 + Theorem 1 + exact residual R
            ExactLowRankMatrix cand;
            if (build_skeleton_from_clean_cross(clean_W.data(), clean_C.data(), clean_R.data(),
                                                data, rows, cols, r_eff, cand)) {
                const uint64_t sz = cand.serialized_bytes();
                const uint64_t res_nnz = cand.nnz_residual();
                if (!have_best || sz < best_bytes) {
                    have_best = true;
                    best_bytes = sz;
                    best_cand = std::move(cand);
                }
                // (f) Early-exit if subspace cleanly recovered (<=3% outliers)
                if (res_nnz * 100 <= uint64_t(mn) * 3) break;
            }
        }

        if (!have_best) return false;
        out = std::move(best_cand);
        return true;
    }

    // Fast O(ms * ns) 1-iteration rank-r_probe residual check on a shifted subsampled grid.
    // Rejects truly random/incompressible matrices in <0.05 ms while admitting adversarial-outlier
    // low-rank matrices whose primary grid was corrupted.
    static bool probe_subsampled_grid_lowrank(const uint8_t* data, uint32_t rows, uint32_t cols,
                                              uint32_t r_cap, uint32_t offset_r, uint32_t offset_c) {
        const uint32_t ms = std::min<uint32_t>(rows, 48u);
        const uint32_t ns = std::min<uint32_t>(cols, 48u);
        const uint32_t r_probe = std::min<uint32_t>({r_cap, 8u, ms, ns});
        if (r_probe == 0) return false;

        const size_t sub_mn = size_t(ms) * ns;
        std::vector<double> A_sub(sub_mn);
        for (uint32_t a = 0; a < ms; ++a) {
            const uint32_t r_idx = uint32_t(((uint64_t(a) * rows) / ms + offset_r) % rows);
            const uint8_t* row_ptr = data + size_t(r_idx) * cols;
            double* dst = A_sub.data() + size_t(a) * ns;
            for (uint32_t b = 0; b < ns; ++b) {
                const uint32_t c_idx = uint32_t(((uint64_t(b) * cols) / ns + offset_c) % cols);
                dst[b] = double(struct_detail::to_i8(row_ptr[c_idx]));
            }
        }

        std::vector<double> U_sub, V_sub, L_proj_sub;
        project_rank_r_factors(A_sub, ms, ns, r_probe, U_sub, V_sub, L_proj_sub, false, 2);
        std::vector<double> sample(sub_mn);
        for (size_t k = 0; k < sub_mn; ++k) sample[k] = std::abs(A_sub[k] - L_proj_sub[k]);
        std::nth_element(sample.begin(), sample.begin() + (sub_mn * 3) / 4, sample.end());
        return sample[(sub_mn * 3) / 4] <= 20.0;
    }

    // H8b: Multi-offset adversarial-outlier-resilient subsampled RPCA.
    // Tries primary grid (0, 0) first; only if it fails or leaves >10% residual, runs the
    // fast O(ms * ns) probe on the half-stride shifted grid before invoking full RPCA on it.
    static bool try_rpca_skeleton_subsampled(const uint8_t* data, uint32_t rows, uint32_t cols,
                                             uint32_t r_cap, ExactLowRankMatrix& out) {
        ExactLowRankMatrix primary_cand;
        const bool primary_ok = try_rpca_skeleton_subsampled_grid(data, rows, cols, r_cap, 0u, 0u, primary_cand);
        const uint64_t mn = uint64_t(rows) * cols;
        if (primary_ok && primary_cand.nnz_residual() * 10 <= mn) {
            out = std::move(primary_cand);
            return true;
        }

        const uint32_t ms = std::min<uint32_t>(rows, 48u);
        const uint32_t ns = std::min<uint32_t>(cols, 48u);
        const uint32_t off_r = (rows > ms) ? std::max<uint32_t>(1u, rows / (2u * ms)) : 0u;
        const uint32_t off_c = (cols > ns) ? std::max<uint32_t>(1u, cols / (2u * ns)) : 0u;

        if ((off_r > 0u || off_c > 0u) &&
            probe_subsampled_grid_lowrank(data, rows, cols, r_cap, off_r, off_c)) {
            ExactLowRankMatrix shifted_cand;
            if (try_rpca_skeleton_subsampled_grid(data, rows, cols, r_cap, off_r, off_c, shifted_cand)) {
                if (!primary_ok || shifted_cand.serialized_bytes() < primary_cand.serialized_bytes()) {
                    out = std::move(shifted_cand);
                    return true;
                }
            }
        }

        if (primary_ok) {
            out = std::move(primary_cand);
            return true;
        }
        return false;
    }

    // Method B: Deterministic RPCA Alternating-Projection + Exact Integer Skeleton.
    // Separates low-rank integer component L from sparse outliers S via deterministic
    // subspace iteration + robust hard-thresholding, rounds L to clean INT8, and applies
    // Exact Integer Skeleton so all clean entries have ZERO residual and only true outliers
    // remain in the exact sparse residual R = A - (1/D) U V^T.
    static bool try_rpca_skeleton(const uint8_t* data, uint32_t rows, uint32_t cols,
                                  uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0 || rows < 4 || cols < 4) return false;

        const size_t mn = size_t(rows) * cols;
        size_t nnz = 0;
        for (size_t i = 0; i < mn; ++i) if (data[i] != 0) ++nnz;
        // >90% zeros makes 75th-percentile residual degenerately 0; SparseCSR dominates.
        if (nnz * 10 < mn) return false;

        // H7a: Subsampled RPCA + Sparse-Pivot Exact Integer Skeleton for larger matrices.
        if (rows > 64u || cols > 64u) {
            return try_rpca_skeleton_subsampled(data, rows, cols, r_cap, out);
        }

        // Exact full-matrix path preserved untouched for small matrices (rows <= 64 && cols <= 64).
        std::vector<double> A(mn);
        for (size_t i = 0; i < mn; ++i) A[i] = double(struct_detail::to_i8(data[i]));

        bool have_best = false;
        uint64_t best_bytes = UINT64_MAX;
        ExactLowRankMatrix best_cand;

        std::vector<double> L_cur(mn), L_proj(mn);
        std::vector<double> U_f, V_f;
        std::vector<uint8_t> clean_bytes(mn);

        // Test candidate ranks: 1, 2, 3, 4, 6, 8 (up to r_cap)
        static constexpr uint32_t kRanks[] = {1, 2, 3, 4, 6, 8};
        for (uint32_t r : kRanks) {
            if (r > r_cap) break;
            L_cur = A;
            double prev_p75 = 1e9;
            for (int iter = 0; iter < 5; ++iter) {
                project_rank_r_factors(L_cur, rows, cols, r, U_f, V_f, L_proj);
                // Sample residuals to estimate robust 75th percentile error
                std::vector<double> sample;
                const size_t stride = std::max<size_t>(1, mn / 512);
                sample.reserve(512);
                for (size_t i = 0; i < mn; i += stride) sample.push_back(std::abs(A[i] - L_proj[i]));
                std::nth_element(sample.begin(), sample.begin() + (sample.size() * 3) / 4, sample.end());
                const double p75 = sample[(sample.size() * 3) / 4];
                prev_p75 = p75;
                if (iter == 0 && p75 > 20.0) break; // Clearly not low-rank at rank r
                const double thresh = std::max(0.55, 3.0 * p75);
                for (size_t i = 0; i < mn; ++i) {
                    L_cur[i] = (std::abs(A[i] - L_proj[i]) > thresh) ? L_proj[i] : A[i];
                }
                if (p75 < 0.05) break;
            }
            if (prev_p75 > 0.45) continue;

            // 3-pass masked least-squares refinement on inliers eliminates residual outlier leakage
            // so round(L_proj) hits exact integer rank-r.
            std::vector<double> G(size_t(r) * r), rhs(r), sol(r);
            for (int m_pass = 0; m_pass < 3; ++m_pass) {
                const double inlier_th = (m_pass == 0) ? 0.55 : 0.35;
                // Update U_f row-by-row on inliers
                for (uint32_t i = 0; i < rows; ++i) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t j = 0; j < cols; ++j) {
                        if (std::abs(A[size_t(i) * cols + j] - L_proj[size_t(i) * cols + j]) > inlier_th) continue;
                        const double aij = A[size_t(i) * cols + j];
                        const double* vj = V_f.data() + size_t(j) * r;
                        for (uint32_t a = 0; a < r; ++a) {
                            rhs[a] += vj[a] * aij;
                            for (uint32_t b = 0; b < r; ++b) G[size_t(a) * r + b] += vj[a] * vj[b];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t a = 0; a < r; ++a) U_f[size_t(i) * r + a] = sol[a];
                    }
                }
                // Update V_f col-by-col on inliers
                for (uint32_t j = 0; j < cols; ++j) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (std::abs(A[size_t(i) * cols + j] - L_proj[size_t(i) * cols + j]) > inlier_th) continue;
                        const double aij = A[size_t(i) * cols + j];
                        const double* ui = U_f.data() + size_t(i) * r;
                        for (uint32_t a = 0; a < r; ++a) {
                            rhs[a] += ui[a] * aij;
                            for (uint32_t b = 0; b < r; ++b) G[size_t(a) * r + b] += ui[a] * ui[b];
                        }
                    }
                    if (solve_small(G, rhs, r, sol)) {
                        for (uint32_t a = 0; a < r; ++a) V_f[size_t(j) * r + a] = sol[a];
                    }
                }
                // Recompute L_proj = U_f * V_f^T
                for (uint32_t i = 0; i < rows; ++i) {
                    const double* ui = U_f.data() + size_t(i) * r;
                    double* li = L_proj.data() + size_t(i) * cols;
                    for (uint32_t j = 0; j < cols; ++j) {
                        const double* vj = V_f.data() + size_t(j) * r;
                        double acc = 0.0;
                        for (uint32_t t = 0; t < r; ++t) acc += ui[t] * vj[t];
                        li[j] = acc;
                    }
                }
            }

            for (size_t i = 0; i < mn; ++i) {
                long long q = std::llround(L_proj[i]);
                q = std::clamp<long long>(q, -128, 127);
                clean_bytes[i] = uint8_t(q & 0xff);
            }
            ExactLowRankMatrix cand;
            if (try_exact_skeleton(clean_bytes.data(), data, rows, cols, r, cand)) {
                const uint64_t sz = cand.serialized_bytes();
                const uint64_t res_nnz = cand.nnz_residual();
                if (!have_best || sz < best_bytes) {
                    have_best = true;
                    best_bytes = sz;
                    best_cand = std::move(cand);
                }
                // Subspace cleanly recovered (<=3% outliers): higher ranks only add factor cost.
                if (res_nnz * 100 <= uint64_t(mn) * 3) break;
            }
        }

        if (!have_best) return false;
        out = std::move(best_cand);
        return true;
    }

    friend bool lowrank_patch_detail::patch_factors_scaled(
        const ExactLowRankMatrix&, int64_t, int32_t, const int32_t*, const int32_t*,
        const ExactLowRankLowRankPatchConfig&, ExactLowRankMatrix*, ExactLowRankLowRankPatchResult*);
    friend bool patch_exact_lowrank_factors(
        const ExactLowRankMatrix&, int32_t, const int32_t*, const int32_t*,
        const ExactLowRankLowRankPatchConfig&, ExactLowRankMatrix*, ExactLowRankLowRankPatchResult*);
    friend bool try_patch_exact_lowrank_dense_delta(
        const ExactLowRankMatrix&, const int8_t*, const int8_t*,
        const ExactLowRankLowRankPatchConfig&, ExactLowRankMatrix*, ExactLowRankLowRankPatchResult*);

public:
    ExactLowRankMatrix() = default;

    // Attempts both Exact Integer Skeleton (Method A) and Greedy Integer ALS (Method B),
    // returning true with the strictly smaller lossless representation if at least one succeeds.
    static bool try_encode(const uint8_t* data, uint32_t rows, uint32_t cols,
                           ExactLowRankMatrix& out, uint32_t max_rank = 8) {
        if (!rows || !cols || !max_rank) return false;
        (void)struct_detail::checked_mul64(rows, cols);
        ExactLowRankMatrix skel, als;
        const bool ok_a = try_exact_skeleton(data, data, rows, cols, max_rank, skel);
        if (ok_a && skel.nnz_residual() == 0) {
            out = std::move(skel);
            return true;
        }
        const bool ok_b = try_rpca_skeleton(data, rows, cols, max_rank, als);
        if (ok_a && ok_b) {
            out = (skel.serialized_bytes() <= als.serialized_bytes()) ? std::move(skel) : std::move(als);
            return true;
        }
        if (ok_a) { out = std::move(skel); return true; }
        if (ok_b) { out = std::move(als); return true; }
        return false;
    }

    // Incrementally merge sorted (row, col) signed deltas into the sparse residual R' = R + delta
    // in O(nnz(R) + |deltas|) while keeping (U, V, D) completely frozen.
    // Drops entries summing to 0, verifies int16_t residual bounds, rejects nnz_residual > max_residual_nnz,
    // and never mutates *this or *out on failure.
    bool try_apply_sparse_delta(const std::vector<SparseDeltaEntry>& deltas,
                                size_t max_residual_nnz,
                                ExactLowRankMatrix* out) const {
        if (!out || !rows_ || !cols_ || !rank_) return false;
        for (size_t i = 0; i < deltas.size(); ++i) {
            if (deltas[i].row >= rows_ || deltas[i].col >= cols_) return false;
            if (i > 0) {
                if (deltas[i].row < deltas[i - 1].row ||
                    (deltas[i].row == deltas[i - 1].row && deltas[i].col <= deltas[i - 1].col)) {
                    return false;
                }
            }
        }
        const bool has_old_res = !res_values_.empty();
        std::vector<uint32_t> new_ptr(size_t(rows_) + 1, 0);
        const size_t est_nnz = std::min(max_residual_nnz, res_values_.size() + deltas.size());
        std::vector<uint32_t> new_col;
        std::vector<int16_t> new_val;
        new_col.reserve(est_nnz);
        new_val.reserve(est_nnz);

        size_t di = 0;
        const size_t dn = deltas.size();
        for (uint32_t r = 0; r < rows_; ++r) {
            uint32_t p = has_old_res ? res_row_ptr_[r] : 0u;
            const uint32_t p_end = has_old_res ? res_row_ptr_[size_t(r) + 1] : 0u;
            while (p < p_end || (di < dn && deltas[di].row == r)) {
                uint32_t col = 0;
                int32_t sum = 0;
                const bool has_old = (p < p_end);
                const bool has_d = (di < dn && deltas[di].row == r);
                if (has_old && (!has_d || res_col_idx_[p] < deltas[di].col)) {
                    col = res_col_idx_[p];
                    sum = int32_t(res_values_[p]);
                    ++p;
                } else if (has_d && (!has_old || deltas[di].col < res_col_idx_[p])) {
                    col = deltas[di].col;
                    sum = int32_t(deltas[di].delta);
                    ++di;
                } else {
                    col = res_col_idx_[p];
                    sum = int32_t(res_values_[p]) + int32_t(deltas[di].delta);
                    ++p;
                    ++di;
                }
                if (sum < -32767 || sum > 32767) return false;
                if (sum != 0) {
                    if (new_val.size() >= max_residual_nnz || new_val.size() >= UINT32_MAX) {
                        return false;
                    }
                    new_col.push_back(col);
                    new_val.push_back(int16_t(sum));
                }
            }
            new_ptr[size_t(r) + 1] = uint32_t(new_val.size());
        }

        ExactLowRankMatrix next;
        next.rows_ = rows_;
        next.cols_ = cols_;
        next.rank_ = rank_;
        next.denominator_ = denominator_;
        next.u_bytes_ = u_bytes_;
        next.v_bytes_ = v_bytes_;
        next.col_u16_ = col_u16_;
        next.u_ = u_;
        next.v_ = v_;
        if (!new_val.empty()) {
            next.res_row_ptr_ = std::move(new_ptr);
            next.res_col_idx_ = std::move(new_col);
            next.res_values_ = std::move(new_val);
        }
        *out = std::move(next);
        return true;
    }

    uint32_t rows() const noexcept { return rows_; }
    uint32_t cols() const noexcept { return cols_; }
    uint32_t rank() const noexcept { return rank_; }
    int64_t denominator() const noexcept { return denominator_; }
    uint32_t nnz_residual() const noexcept { return uint32_t(res_values_.size()); }
    uint8_t u_element_bytes() const noexcept { return u_bytes_; }
    uint8_t v_element_bytes() const noexcept { return v_bytes_; }

    uint64_t payload_bytes() const {
        const uint64_t u_sz = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, rank_), u_bytes_);
        const uint64_t v_sz = struct_detail::checked_mul64(struct_detail::checked_mul64(cols_, rank_), v_bytes_);
        uint64_t total = struct_detail::checked_add64(u_sz, v_sz);
        if (!res_values_.empty()) {
            const uint64_t rp = struct_detail::checked_mul64(uint64_t(rows_) + 1, 4);
            const uint64_t ci = struct_detail::checked_mul64(res_values_.size(), col_u16_ ? 2 : 4);
            const uint64_t rv = struct_detail::checked_mul64(res_values_.size(), 2);
            total = struct_detail::checked_add64(total, struct_detail::checked_add64(rp, struct_detail::checked_add64(ci, rv)));
        }
        return total;
    }

    uint64_t serialized_bytes() const {
        return struct_detail::checked_add64(kStructuredHeaderBytes, payload_bytes());
    }

    uint64_t resident_bytes() const {
        const uint64_t ub = struct_detail::checked_mul64(u_.size(), sizeof(int32_t));
        const uint64_t vb = struct_detail::checked_mul64(v_.size(), sizeof(int16_t));
        const uint64_t rp = struct_detail::checked_mul64(res_row_ptr_.size(), sizeof(uint32_t));
        const uint64_t ci = struct_detail::checked_mul64(res_col_idx_.size(), sizeof(uint32_t));
        const uint64_t rv = struct_detail::checked_mul64(res_values_.size(), sizeof(int16_t));
        return struct_detail::checked_add64(
            struct_detail::checked_add64(ub, vb),
            struct_detail::checked_add64(struct_detail::checked_add64(rp, ci), rv));
    }

    LowRankDescriptor descriptor() const noexcept {
        const uint64_t u_sz = uint64_t(rows_) * rank_ * u_bytes_;
        const uint64_t v_sz = uint64_t(cols_) * rank_ * v_bytes_;
        const uint64_t base = kStructuredHeaderBytes;
        if (res_values_.empty()) {
            return LowRankDescriptor{base, base + u_sz, 0, 0, 0, rank_, 0};
        }
        const uint64_t rp_off = base + u_sz + v_sz;
        const uint64_t rp_sz = (uint64_t(rows_) + 1) * 4;
        const uint64_t ci_off = rp_off + rp_sz;
        const uint64_t ci_sz = uint64_t(res_values_.size()) * (col_u16_ ? 2 : 4);
        return LowRankDescriptor{base, base + u_sz, rp_off, ci_off, ci_off + ci_sz, rank_, uint32_t(res_values_.size())};
    }

    std::vector<uint8_t> reconstruct() const {
        if (!rows_ || !cols_ || !rank_) throw std::invalid_argument("ExactLowRankMatrix: empty");
        const uint64_t total = struct_detail::checked_mul64(rows_, cols_);
        std::vector<uint8_t> out(size_t(total), 0);
        for (uint32_t i = 0; i < rows_; ++i) {
            const int32_t* ui = u_.data() + size_t(i) * rank_;
            uint8_t* dst = out.data() + size_t(i) * cols_;
            for (uint32_t j = 0; j < cols_; ++j) {
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                i128 prod = 0;
                for (uint32_t t = 0; t < rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                const int32_t pred = int32_t(prod / denominator_);
                dst[j] = struct_detail::from_i8(pred);
            }
            if (!res_values_.empty()) {
                for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                    const uint32_t j = res_col_idx_[p];
                    const int32_t cur = struct_detail::to_i8(dst[j]);
                    // Wait: dst[j] was already truncated mod 256, so recompute exact!
                    // Actually pred might be outside [-128,127] if pred + res is in [-128,127]!
                    // Let's compute exact pred + res cleanly:
                    const int16_t* vj = v_.data() + size_t(j) * rank_;
                    i128 prod = 0;
                    for (uint32_t t = 0; t < rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                    const int32_t exact = int32_t(prod / denominator_) + int32_t(res_values_[p]);
                    (void)cur;
                    dst[j] = struct_detail::from_i8(exact);
                }
            }
        }
        return out;
    }

    // Accumulate exact direct factored GEMM into y (M x K): Y += (U * (V^T * X)) / D + R * X.
    void gemm_accumulate(const uint8_t* x, uint32_t k_cols, int64_t* y, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !rank_ || !k_cols) {
            throw std::invalid_argument("ExactLowRankMatrix::gemm invalid shape");
        }
        // Stage 1: Latent projection Z(r x K) = V^T(r x N) * X(N x K)
        std::vector<int64_t> z(size_t(rank_) * k_cols, 0);
        if (k_cols == 1) {
            for (uint32_t j = 0; j < cols_; ++j) {
                const int64_t xj = struct_detail::to_i8(x[j]);
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    z[t] += int64_t(vj[t]) * xj;
                }
            }
            // Stage 2: Accumulate (U * Z) / D into Y
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t acc = 0;
                for (uint32_t t = 0; t < rank_; ++t) acc += int64_t(ui[t]) * z[t];
                y[i] += (denominator_ == 1) ? acc : (acc / denominator_);
            }
            // Stage 3: Exact sparse residual R * X
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t acc = y[i];
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        acc += int64_t(res_values_[p]) * int64_t(struct_detail::to_i8(x[res_col_idx_[p]]));
                    }
                    y[i] = acc;
                }
            }
        } else {
            for (uint32_t j = 0; j < cols_; ++j) {
                const uint8_t* xj = x + size_t(j) * k_cols;
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    const int64_t vjt = vj[t];
                    if (vjt == 0) continue;
                    int64_t* zt = z.data() + size_t(t) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) {
                        zt[k] += vjt * int64_t(struct_detail::to_i8(xj[k]));
                    }
                }
            }
            std::vector<int64_t> row_acc(k_cols, 0);
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t* yi = y + size_t(i) * k_cols;
                if (denominator_ == 1) {
                    for (uint32_t t = 0; t < rank_; ++t) {
                        const int64_t uit = ui[t];
                        if (uit == 0) continue;
                        const int64_t* zt = z.data() + size_t(t) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) yi[k] += uit * zt[k];
                    }
                } else {
                    std::fill(row_acc.begin(), row_acc.end(), int64_t(0));
                    for (uint32_t t = 0; t < rank_; ++t) {
                        const int64_t uit = ui[t];
                        if (uit == 0) continue;
                        const int64_t* zt = z.data() + size_t(t) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) row_acc[k] += uit * zt[k];
                    }
                    for (uint32_t k = 0; k < k_cols; ++k) yi[k] += row_acc[k] / denominator_;
                }
            }
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t* yi = y + size_t(i) * k_cols;
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        const int64_t rv = res_values_[p];
                        const uint8_t* xj = x + size_t(res_col_idx_[p]) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) {
                            yi[k] += rv * int64_t(struct_detail::to_i8(xj[k]));
                        }
                    }
                }
            }
        }

        if (stats) {
            stats->dense_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
            stats->factor_proj_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(cols_, rank_), k_cols);
            stats->factor_recon_macs += struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, rank_), k_cols);
            stats->sparse_macs += struct_detail::checked_mul64(res_values_.size(), k_cols);
        }
    }

    // Exact Direct Factored GEMM: Y = (U * (V^T * X)) / D + R * X
    std::vector<int64_t> gemm(const uint8_t* x, uint32_t k_cols, StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !rank_ || !k_cols) {
            throw std::invalid_argument("ExactLowRankMatrix::gemm invalid shape");
        }
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::vector<int64_t> y(size_t(out_elems), 0);
        if (stats) *stats = StructuredGemmStats{};
        gemm_accumulate(x, k_cols, y.data(), stats);
        return y;
    }

    // Deterministic FNV-1a 64-bit hash over (cols_, rank_, v_) exact integer entries.
    uint64_t v_basis_hash64() const noexcept {
        uint64_t h = UINT64_C(14695981039346656037);
        auto mix_u8 = [&](uint8_t b) noexcept {
            h ^= uint64_t(b);
            h *= UINT64_C(1099511628211);
        };
        auto mix_u32 = [&](uint32_t x) noexcept {
            mix_u8(uint8_t(x & 0xffu));
            mix_u8(uint8_t((x >> 8) & 0xffu));
            mix_u8(uint8_t((x >> 16) & 0xffu));
            mix_u8(uint8_t((x >> 24) & 0xffu));
        };
        mix_u32(cols_);
        mix_u32(rank_);
        for (int16_t val : v_) {
            const uint16_t u = static_cast<uint16_t>(val);
            mix_u8(uint8_t(u & 0xffu));
            mix_u8(uint8_t((u >> 8) & 0xffu));
        }
        return h;
    }

    bool v_basis_equals(const ExactLowRankMatrix& other) const noexcept {
        if (cols_ != other.cols_ || rank_ != other.rank_ || v_.size() != other.v_.size()) {
            return false;
        }
        for (size_t i = 0; i < v_.size(); ++i) {
            if (v_[i] != other.v_[i]) return false;
        }
        return true;
    }

    // Compute Z(r x K) = V^T(r x N) * X(N x K) matching gemm_accumulate indexing/sign convention.
    void compute_vx_projection(const int8_t* x_nk, uint32_t k_cols, std::vector<int64_t>* z_rk) const {
        if (!rows_ || !cols_ || !rank_ || !k_cols || !x_nk || !z_rk) {
            throw std::invalid_argument("ExactLowRankMatrix::compute_vx_projection invalid arguments");
        }
        const uint64_t z_elems = struct_detail::checked_mul64(rank_, k_cols);
        z_rk->assign(size_t(z_elems), int64_t(0));
        if (k_cols == 1) {
            for (uint32_t j = 0; j < cols_; ++j) {
                const int64_t xj = int64_t(x_nk[j]);
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    (*z_rk)[t] += int64_t(vj[t]) * xj;
                }
            }
        } else {
            for (uint32_t j = 0; j < cols_; ++j) {
                const int8_t* xj = x_nk + size_t(j) * k_cols;
                const int16_t* vj = v_.data() + size_t(j) * rank_;
                for (uint32_t t = 0; t < rank_; ++t) {
                    const int64_t vjt = vj[t];
                    if (vjt == 0) continue;
                    int64_t* zt = z_rk->data() + size_t(t) * k_cols;
                    for (uint32_t k = 0; k < k_cols; ++k) {
                        zt[k] += vjt * int64_t(xj[k]);
                    }
                }
            }
        }
    }

    // Compute exact Y = (U * Z) / D + R * X reusing precomputed z_rk (bit-exact with gemm).
    void gemm_i8_i64_with_precomputed_z(const int8_t* x_nk, uint32_t k_cols,
                                        const int64_t* z_rk, int64_t* y_mk,
                                        StructuredGemmStats* stats = nullptr) const {
        if (!rows_ || !cols_ || !rank_ || !k_cols || !x_nk || !z_rk || !y_mk) {
            throw std::invalid_argument("ExactLowRankMatrix::gemm_i8_i64_with_precomputed_z invalid arguments");
        }
        const uint64_t out_elems = struct_detail::checked_mul64(rows_, k_cols);
        std::fill_n(y_mk, size_t(out_elems), int64_t(0));
        if (k_cols == 1) {
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t acc = 0;
                for (uint32_t t = 0; t < rank_; ++t) acc += int64_t(ui[t]) * z_rk[t];
                y_mk[i] = (denominator_ == 1) ? acc : (acc / denominator_);
            }
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t acc = y_mk[i];
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        acc += int64_t(res_values_[p]) * int64_t(x_nk[res_col_idx_[p]]);
                    }
                    y_mk[i] = acc;
                }
            }
        } else {
            std::vector<int64_t> row_acc(k_cols, 0);
            for (uint32_t i = 0; i < rows_; ++i) {
                const int32_t* ui = u_.data() + size_t(i) * rank_;
                int64_t* yi = y_mk + size_t(i) * k_cols;
                if (denominator_ == 1) {
                    for (uint32_t t = 0; t < rank_; ++t) {
                        const int64_t uit = ui[t];
                        if (uit == 0) continue;
                        const int64_t* zt = z_rk + size_t(t) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) yi[k] += uit * zt[k];
                    }
                } else {
                    std::fill(row_acc.begin(), row_acc.end(), int64_t(0));
                    for (uint32_t t = 0; t < rank_; ++t) {
                        const int64_t uit = ui[t];
                        if (uit == 0) continue;
                        const int64_t* zt = z_rk + size_t(t) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) row_acc[k] += uit * zt[k];
                    }
                    for (uint32_t k = 0; k < k_cols; ++k) yi[k] = row_acc[k] / denominator_;
                }
            }
            if (!res_values_.empty()) {
                for (uint32_t i = 0; i < rows_; ++i) {
                    int64_t* yi = y_mk + size_t(i) * k_cols;
                    for (uint32_t p = res_row_ptr_[i]; p < res_row_ptr_[size_t(i) + 1]; ++p) {
                        const int64_t rv = res_values_[p];
                        const int8_t* xj = x_nk + size_t(res_col_idx_[p]) * k_cols;
                        for (uint32_t k = 0; k < k_cols; ++k) {
                            yi[k] += rv * int64_t(xj[k]);
                        }
                    }
                }
            }
        }
        if (stats) {
            *stats = StructuredGemmStats{};
            stats->dense_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, cols_), k_cols);
            stats->factor_proj_macs = 0;
            stats->factor_recon_macs = struct_detail::checked_mul64(struct_detail::checked_mul64(rows_, rank_), k_cols);
            stats->sparse_macs = struct_detail::checked_mul64(res_values_.size(), k_cols);
        }
    }

    std::vector<uint8_t> serialize() const {
        if (!rows_ || !cols_ || !rank_) throw std::invalid_argument("ExactLowRankMatrix::serialize empty");
        std::vector<uint8_t> payload;
        payload.reserve(size_t(payload_bytes()));

        if (u_bytes_ == 1) {
            for (int32_t v : u_) payload.push_back(struct_detail::from_i8(v));
        } else if (u_bytes_ == 2) {
            for (int32_t v : u_) abi_detail::put_i16(payload, int16_t(v));
        } else {
            for (int32_t v : u_) abi_detail::put_i32(payload, v);
        }

        if (v_bytes_ == 1) {
            for (int16_t v : v_) payload.push_back(struct_detail::from_i8(v));
        } else {
            for (int16_t v : v_) abi_detail::put_i16(payload, v);
        }

        if (!res_values_.empty()) {
            for (uint32_t rp : res_row_ptr_) abi_detail::put_u32(payload, rp);
            if (col_u16_) {
                for (uint32_t c : res_col_idx_) abi_detail::put_u16(payload, uint16_t(c));
            } else {
                for (uint32_t c : res_col_idx_) abi_detail::put_u32(payload, c);
            }
            for (int16_t rv : res_values_) abi_detail::put_i16(payload, rv);
        }

        uint8_t flags = 0;
        if (col_u16_) flags |= kFlagColIdxU16;
        if (u_bytes_ == 1) flags |= kFlagUInt8;
        else if (u_bytes_ == 2) flags |= kFlagUInt16;
        if (v_bytes_ == 1) flags |= kFlagVInt8;

        StructuredBlobHeader h{};
        h.kind = uint8_t(StructuredKind::ExactLowRank);
        h.flags = flags;
        h.rows = rows_;
        h.cols = cols_;
        h.rank = rank_;
        h.nnz = uint32_t(res_values_.size());
        h.denominator = denominator_;
        h.payload_bytes = payload.size();
        h.payload_crc32 = crc32(payload.data(), payload.size());

        std::vector<uint8_t> blob = abi_detail::encode_header(h);
        blob.insert(blob.end(), payload.begin(), payload.end());
        return blob;
    }

    static ExactLowRankMatrix deserialize(const uint8_t* data, size_t size) {
        const StructuredBlobHeader h = abi_detail::decode_and_verify_header(data, size);
        if (h.kind != uint8_t(StructuredKind::ExactLowRank)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize kind mismatch");
        }
        if (h.rank == 0 || h.rank > 64) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid rank");
        }
        if (h.denominator <= 0 || h.denominator > (1ll << 30)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid denominator");
        }
        const bool u16_col = (h.flags & kFlagColIdxU16) != 0;
        const bool u_i8 = (h.flags & kFlagUInt8) != 0;
        const bool u_i16 = (h.flags & kFlagUInt16) != 0;
        if (u_i8 && u_i16) throw std::invalid_argument("ExactLowRankMatrix::deserialize conflicting U width flags");
        if (u16_col && h.cols > 65536u) throw std::invalid_argument("ExactLowRankMatrix::deserialize u16 flag with cols > 65536");
        const uint8_t u_b = u_i8 ? 1 : (u_i16 ? 2 : 4);
        const uint8_t v_b = (h.flags & kFlagVInt8) ? 1 : 2;

        const uint64_t logical = struct_detail::checked_mul64(h.rows, h.cols);
        if (h.nnz > logical) throw std::invalid_argument("ExactLowRankMatrix::deserialize nnz exceeds matrix size");

        const uint64_t u_elems = struct_detail::checked_mul64(h.rows, h.rank);
        const uint64_t v_elems = struct_detail::checked_mul64(h.cols, h.rank);
        uint64_t expected_payload = struct_detail::checked_add64(
            struct_detail::checked_mul64(u_elems, u_b),
            struct_detail::checked_mul64(v_elems, v_b));
        if (h.nnz > 0) {
            const uint64_t rp = struct_detail::checked_mul64(uint64_t(h.rows) + 1, 4);
            const uint64_t ci = struct_detail::checked_mul64(h.nnz, u16_col ? 2 : 4);
            const uint64_t rv = struct_detail::checked_mul64(h.nnz, 2);
            expected_payload = struct_detail::checked_add64(expected_payload,
                struct_detail::checked_add64(rp, struct_detail::checked_add64(ci, rv)));
        }
        if (h.payload_bytes != expected_payload) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize payload size mismatch");
        }

        ExactLowRankMatrix out;
        out.rows_ = h.rows;
        out.cols_ = h.cols;
        out.rank_ = h.rank;
        out.denominator_ = h.denominator;
        out.u_bytes_ = u_b;
        out.v_bytes_ = v_b;
        out.col_u16_ = u16_col;
        out.u_.resize(size_t(u_elems));
        out.v_.resize(size_t(v_elems));

        const uint8_t* p = data + kStructuredHeaderBytes;
        uint64_t u_max = 0;
        for (size_t i = 0; i < out.u_.size(); ++i) {
            int32_t val = 0;
            if (u_b == 1) { val = struct_detail::to_i8(*p); ++p; }
            else if (u_b == 2) { val = abi_detail::get_i16(p); p += 2; }
            else { val = abi_detail::get_i32(p); p += 4; }
            out.u_[i] = val;
            u_max = std::max<uint64_t>(u_max, uint64_t(val < 0 ? -int64_t(val) : int64_t(val)));
        }
        uint64_t v_max = 0;
        for (size_t i = 0; i < out.v_.size(); ++i) {
            int16_t val = 0;
            if (v_b == 1) { val = struct_detail::to_i8(*p); ++p; }
            else { val = abi_detail::get_i16(p); p += 2; }
            out.v_[i] = val;
            v_max = std::max<uint64_t>(v_max, uint64_t(val < 0 ? -int32_t(val) : int32_t(val)));
        }
        if (!struct_detail::check_lowrank_overflow_safe(out.rank_, out.cols_, u_max, v_max)) {
            throw std::invalid_argument("ExactLowRankMatrix::deserialize exceeds int64 overflow bound");
        }
        if (h.nnz > 0) {
            out.res_row_ptr_.resize(size_t(h.rows) + 1);
            out.res_col_idx_.resize(h.nnz);
            out.res_values_.resize(h.nnz);
            for (size_t i = 0; i < out.res_row_ptr_.size(); ++i, p += 4) {
                out.res_row_ptr_[i] = abi_detail::get_u32(p);
            }
            if (out.res_row_ptr_[0] != 0 || out.res_row_ptr_[h.rows] != h.nnz) {
                throw std::invalid_argument("ExactLowRankMatrix::deserialize invalid res_row_ptr endpoints");
            }
            for (uint32_t r = 0; r < h.rows; ++r) {
                if (out.res_row_ptr_[r] > out.res_row_ptr_[size_t(r) + 1]) {
                    throw std::invalid_argument("ExactLowRankMatrix::deserialize non-monotonic res_row_ptr");
                }
            }
            if (u16_col) {
                for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                    out.res_col_idx_[i] = abi_detail::get_u16(p);
                    if (out.res_col_idx_[i] >= h.cols) throw std::invalid_argument("ExactLowRankMatrix::deserialize col out of bounds");
                }
            } else {
                for (uint32_t i = 0; i < h.nnz; ++i, p += 4) {
                    out.res_col_idx_[i] = abi_detail::get_u32(p);
                    if (out.res_col_idx_[i] >= h.cols) throw std::invalid_argument("ExactLowRankMatrix::deserialize col out of bounds");
                }
            }
            for (uint32_t i = 0; i < h.nnz; ++i, p += 2) {
                out.res_values_[i] = abi_detail::get_i16(p);
            }
            for (uint32_t r = 0; r < h.rows; ++r) {
                const uint32_t begin = out.res_row_ptr_[r], end = out.res_row_ptr_[size_t(r) + 1];
                for (uint32_t i = begin + 1; i < end; ++i) {
                    if (out.res_col_idx_[i] <= out.res_col_idx_[i - 1]) {
                        throw std::invalid_argument("ExactLowRankMatrix::deserialize unsorted or duplicate residual col");
                    }
                }
            }
        }
        // Verify Theorem 1 divisibility if denominator > 1
        if (out.denominator_ > 1) {
            for (uint32_t i = 0; i < out.rows_; ++i) {
                const int32_t* ui = out.u_.data() + size_t(i) * out.rank_;
                for (uint32_t j = 0; j < out.cols_; ++j) {
                    const int16_t* vj = out.v_.data() + size_t(j) * out.rank_;
                    i128 prod = 0;
                    for (uint32_t t = 0; t < out.rank_; ++t) prod += i128(ui[t]) * i128(vj[t]);
                    if ((prod % out.denominator_) != 0) {
                        throw std::invalid_argument("ExactLowRankMatrix::deserialize divisibility invariant violated");
                    }
                }
            }
        }
        return out;
    }
};

// ============================================================================
// 2.5 Exact Byte-Plane De-Interleaved Matrix (BF16 / FP16 / INT16 / FP32 / INT32)
//     Decomposes A(M x S*Np) into S planes P^(s)(M x Np) where P^(s)_{i,j} = A_{i, S*j+s}.
//     Each plane independently selects {Constant, SparseCSR, ExactLowRank, Dense}.
//     Exact direct GEMM: (A*X)_{i,k} = sum_{s=0}^{S-1} (P^(s) * X^(s))_{i,k}.
// ============================================================================


namespace lowrank_patch_detail {

inline bool is_all_zero_i32(const std::vector<int32_t>& v) noexcept {
    for (int32_t x : v) if (x != 0) return false;
    return true;
}

inline bool is_all_zero_i16(const std::vector<int16_t>& v) noexcept {
    for (int16_t x : v) if (x != 0) return false;
    return true;
}

inline int match_sign_i32(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
    if (a.size() != b.size()) return 0;
    bool pos = true;
    bool neg = true;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) pos = false;
        if (int64_t(a[i]) != -int64_t(b[i])) neg = false;
        if (!pos && !neg) return 0;
    }
    if (pos) return 1;
    if (neg) return -1;
    return 0;
}

inline int match_sign_i16_i32(const std::vector<int16_t>& a, const std::vector<int32_t>& b) noexcept {
    if (a.size() != b.size()) return 0;
    bool pos = true;
    bool neg = true;
    for (size_t i = 0; i < a.size(); ++i) {
        const int32_t ai = int32_t(a[i]);
        if (ai != b[i]) pos = false;
        if (int64_t(ai) != -int64_t(b[i])) neg = false;
        if (!pos && !neg) return 0;
    }
    if (pos) return 1;
    if (neg) return -1;
    return 0;
}

// Core algebraic factor append & collinear merge with target_denom already baked into scaled_delta_u.
// Requires target_denom to be a positive multiple of base.denominator_ (<= 2^30).
inline bool patch_factors_scaled(
    const ExactLowRankMatrix& base,
    int64_t target_denom,
    int32_t delta_r,
    const int32_t* scaled_delta_u,
    const int32_t* delta_v,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats) {
    if (stats) *stats = ExactLowRankLowRankPatchResult{};
    if (!out || !base.rows_ || !base.cols_ || !base.rank_) return false;
    if (delta_r < 0 || cfg.max_rank <= 0) return false;
    if (target_denom <= 0 || target_denom > (int64_t(1) << 30)) return false;
    if ((target_denom % base.denominator_) != 0) return false;

    const int32_t effective_max_rank = std::min<int32_t>(cfg.max_rank, 64);
    const uint32_t M = base.rows_;
    const uint32_t N = base.cols_;
    const int64_t base_scale = target_denom / base.denominator_;

    if (delta_r == 0) {
        if (base_scale == 1) {
            *out = base;
            if (stats) {
                stats->patched = true;
                stats->new_rank = int32_t(base.rank_);
            }
            return true;
        }
    }
    if (delta_r > 0 && (!scaled_delta_u || !delta_v)) return false;

    std::vector<std::vector<int32_t>> u_cols(base.rank_, std::vector<int32_t>(M, 0));
    std::vector<std::vector<int16_t>> v_cols(base.rank_, std::vector<int16_t>(N, 0));
    for (uint32_t i = 0; i < M; ++i) {
        const int32_t* src = base.u_.data() + size_t(i) * base.rank_;
        for (uint32_t t = 0; t < base.rank_; ++t) {
            const int64_t val = int64_t(src[t]) * base_scale;
            if (val < -int64_t(INT32_MAX) || val > int64_t(INT32_MAX)) return false;
            u_cols[t][i] = int32_t(val);
        }
    }
    for (uint32_t j = 0; j < N; ++j) {
        const int16_t* src = base.v_.data() + size_t(j) * base.rank_;
        for (uint32_t t = 0; t < base.rank_; ++t) {
            v_cols[t][j] = src[t];
        }
    }

    int32_t merged_cols = 0;
    int32_t appended_cols = 0;
    int32_t dropped_zero_cols = 0;

    std::vector<int32_t> uk(M);
    std::vector<int32_t> vk(N);
    for (int32_t k = 0; k < delta_r; ++k) {
        bool u_zero = true;
        for (uint32_t i = 0; i < M; ++i) {
            const int32_t val = scaled_delta_u[size_t(i) * size_t(delta_r) + size_t(k)];
            uk[i] = val;
            if (val != 0) u_zero = false;
        }
        bool v_zero = true;
        bool v_fits_i16 = true;
        for (uint32_t j = 0; j < N; ++j) {
            const int32_t val = delta_v[size_t(j) * size_t(delta_r) + size_t(k)];
            vk[j] = val;
            if (val != 0) v_zero = false;
            if (val < -32767 || val > 32767) v_fits_i16 = false;
        }
        if (u_zero || v_zero) continue;

        bool merged = false;
        if (cfg.enable_collinear_merge) {
            for (size_t t = 0; t < u_cols.size(); ++t) {
                const int u_sign = match_sign_i32(u_cols[t], uk);
                if (u_sign != 0) {
                    bool fits = true;
                    for (uint32_t j = 0; j < N; ++j) {
                        const int64_t sum = int64_t(v_cols[t][j]) + int64_t(u_sign) * int64_t(vk[j]);
                        if (sum < -32767 || sum > 32767) { fits = false; break; }
                    }
                    if (fits) {
                        for (uint32_t j = 0; j < N; ++j) {
                            v_cols[t][j] = int16_t(int64_t(v_cols[t][j]) + int64_t(u_sign) * int64_t(vk[j]));
                        }
                        ++merged_cols;
                        if (is_all_zero_i16(v_cols[t])) {
                            u_cols.erase(u_cols.begin() + ptrdiff_t(t));
                            v_cols.erase(v_cols.begin() + ptrdiff_t(t));
                            ++dropped_zero_cols;
                        }
                        merged = true;
                        break;
                    }
                }
                if (v_fits_i16) {
                    const int v_sign = match_sign_i16_i32(v_cols[t], vk);
                    if (v_sign != 0) {
                        bool fits = true;
                        for (uint32_t i = 0; i < M; ++i) {
                            const int64_t sum = int64_t(u_cols[t][i]) + int64_t(v_sign) * int64_t(uk[i]);
                            if (sum < -int64_t(INT32_MAX) || sum > int64_t(INT32_MAX)) { fits = false; break; }
                        }
                        if (fits) {
                            for (uint32_t i = 0; i < M; ++i) {
                                u_cols[t][i] = int32_t(int64_t(u_cols[t][i]) + int64_t(v_sign) * int64_t(uk[i]));
                            }
                            ++merged_cols;
                            if (is_all_zero_i32(u_cols[t])) {
                                u_cols.erase(u_cols.begin() + ptrdiff_t(t));
                                v_cols.erase(v_cols.begin() + ptrdiff_t(t));
                                ++dropped_zero_cols;
                            }
                            merged = true;
                            break;
                        }
                    }
                }
            }
        }

        if (!merged) {
            if (!v_fits_i16) return false;
            if (int32_t(u_cols.size()) >= effective_max_rank) return false;
            std::vector<int16_t> vk16(N);
            for (uint32_t j = 0; j < N; ++j) vk16[j] = int16_t(vk[j]);
            u_cols.push_back(uk);
            v_cols.push_back(std::move(vk16));
            ++appended_cols;
        }
    }

    if (u_cols.empty()) {
        u_cols.emplace_back(M, int32_t(0));
        v_cols.emplace_back(N, int16_t(0));
    }

    const uint32_t new_rank = uint32_t(u_cols.size());
    if (int32_t(new_rank) > effective_max_rank) return false;

    uint64_t u_max = 0;
    for (uint32_t t = 0; t < new_rank; ++t) {
        for (uint32_t i = 0; i < M; ++i) {
            const int64_t v = u_cols[t][i];
            const uint64_t av = uint64_t(v < 0 ? -v : v);
            if (av > u_max) u_max = av;
        }
    }
    uint64_t v_max = 0;
    for (uint32_t t = 0; t < new_rank; ++t) {
        for (uint32_t j = 0; j < N; ++j) {
            const int32_t v = v_cols[t][j];
            const uint64_t av = uint64_t(v < 0 ? -v : v);
            if (av > v_max) v_max = av;
        }
    }
    if (!struct_detail::check_lowrank_overflow_safe(new_rank, N, u_max, v_max)) return false;

    ExactLowRankMatrix next;
    next.rows_ = M;
    next.cols_ = N;
    next.rank_ = new_rank;
    next.denominator_ = target_denom;
    next.u_.resize(size_t(M) * new_rank);
    next.v_.resize(size_t(N) * new_rank);
    for (uint32_t i = 0; i < M; ++i) {
        int32_t* dst = next.u_.data() + size_t(i) * new_rank;
        for (uint32_t t = 0; t < new_rank; ++t) dst[t] = u_cols[t][i];
    }
    for (uint32_t j = 0; j < N; ++j) {
        int16_t* dst = next.v_.data() + size_t(j) * new_rank;
        for (uint32_t t = 0; t < new_rank; ++t) dst[t] = v_cols[t][j];
    }
    next.res_row_ptr_ = base.res_row_ptr_;
    next.res_col_idx_ = base.res_col_idx_;
    next.res_values_ = base.res_values_;
    next.update_element_widths();

    *out = std::move(next);
    if (stats) {
        stats->patched = true;
        stats->merged_cols = merged_cols;
        stats->appended_cols = appended_cols;
        stats->dropped_zero_cols = dropped_zero_cols;
        stats->new_rank = int32_t(new_rank);
        stats->residual_delta_nnz = 0;
    }
    return true;
}

inline int32_t integer_mode(std::vector<int32_t>& vals, size_t& out_count) {
    out_count = 0;
    if (vals.empty()) return 0;
    std::sort(vals.begin(), vals.end());
    int32_t best_val = vals[0];
    size_t best_cnt = 1;
    size_t cur_cnt = 1;
    for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] == vals[i - 1]) {
            ++cur_cnt;
        } else {
            if (cur_cnt > best_cnt) { best_cnt = cur_cnt; best_val = vals[i - 1]; }
            cur_cnt = 1;
        }
    }
    if (cur_cnt > best_cnt) { best_cnt = cur_cnt; best_val = vals.back(); }
    out_count = best_cnt;
    return best_val;
}

inline bool peel_rank1_consensus(
    const std::vector<int32_t>& E,
    uint32_t M, uint32_t N,
    std::vector<int32_t>& out_u,
    std::vector<int32_t>& out_v,
    int64_t& out_net_reduction) {
    out_net_reduction = 0;
    std::vector<std::pair<uint32_t, uint32_t>> pivots;
    pivots.reserve(8);

    const uint32_t gr = std::min<uint32_t>(M, 8u);
    const uint32_t gc = std::min<uint32_t>(N, 8u);
    for (uint32_t a = 0; a < gr && pivots.size() < 8; ++a) {
        const uint32_t r = uint32_t((uint64_t(a) * M) / gr);
        for (uint32_t b = 0; b < gc && pivots.size() < 8; ++b) {
            const uint32_t c = uint32_t(((uint64_t(b + a) % gc) * N) / gc);
            if (E[size_t(r) * N + c] != 0) {
                pivots.emplace_back(r, c);
                break;
            }
        }
    }
    if (pivots.empty()) {
        for (uint32_t r = 0; r < M && pivots.empty(); ++r) {
            const int32_t* row = E.data() + size_t(r) * N;
            for (uint32_t c = 0; c < N; ++c) {
                if (row[c] != 0) {
                    pivots.emplace_back(r, c);
                    break;
                }
            }
        }
    }
    if (pivots.empty()) return false;

    const uint32_t sample_r_cnt = std::min<uint32_t>(M, 24u);
    const uint32_t sample_c_cnt = std::min<uint32_t>(N, 24u);
    std::vector<uint32_t> s_rows(sample_r_cnt), s_cols(sample_c_cnt);
    for (uint32_t i = 0; i < sample_r_cnt; ++i) s_rows[i] = uint32_t((uint64_t(i) * M) / sample_r_cnt);
    for (uint32_t j = 0; j < sample_c_cnt; ++j) s_cols[j] = uint32_t((uint64_t(j) * N) / sample_c_cnt);

    std::vector<int32_t> cand_u(M), cand_v(N);
    std::vector<int32_t> q_vals;
    q_vals.reserve(24);
    std::vector<uint32_t> active_r, active_c;
    active_r.reserve(24);
    active_c.reserve(24);

    bool found = false;
    for (const auto& pq : pivots) {
        const uint32_t p = pq.first;
        const uint32_t q = pq.second;
        const int64_t piv = E[size_t(p) * N + q];
        const int64_t abs_piv = piv < 0 ? -piv : piv;

        std::vector<int64_t> divisors;
        for (int64_t d = 1; d * d <= abs_piv && d <= 512; ++d) {
            if ((abs_piv % d) == 0) {
                divisors.push_back(d);
                if (d * d != abs_piv) divisors.push_back(abs_piv / d);
            }
        }
        if (divisors.empty()) divisors.push_back(1);

        int64_t best_b = 1;
        size_t best_div_score = 0;
        for (int64_t b : divisors) {
            const int64_t a = piv / b;
            size_t score = 0;
            for (uint32_t r : s_rows) {
                if ((E[size_t(r) * N + q] % b) == 0) ++score;
            }
            for (uint32_t c : s_cols) {
                if ((E[size_t(p) * N + c] % a) == 0) ++score;
            }
            if (score > best_div_score || (score == best_div_score && std::abs(a) > std::abs(piv / best_b))) {
                best_div_score = score;
                best_b = b;
            }
        }

        // Initial u from column q
        std::vector<uint32_t> nz_rows;
        nz_rows.reserve(M);
        for (uint32_t i = 0; i < M; ++i) {
            const int64_t val = E[size_t(i) * N + q];
            if ((val % best_b) == 0) {
                const int64_t uval = val / best_b;
                if (uval >= -int64_t(INT32_MAX) && uval <= int64_t(INT32_MAX)) {
                    cand_u[i] = int32_t(uval);
                    if (cand_u[i] != 0) nz_rows.push_back(i);
                } else {
                    cand_u[i] = 0;
                }
            } else {
                cand_u[i] = 0;
            }
        }
        if (nz_rows.empty()) continue;

        active_r.clear();
        const size_t nr_use = std::min<size_t>(nz_rows.size(), 24);
        for (size_t k = 0; k < nr_use; ++k) {
            active_r.push_back(nz_rows[(k * nz_rows.size()) / nr_use]);
        }

        // Refine v[j] by exact integer mode across active_r
        bool v_ok = true;
        std::vector<uint32_t> nz_cols;
        nz_cols.reserve(N);
        for (uint32_t j = 0; j < N; ++j) {
            q_vals.clear();
            for (uint32_t i : active_r) {
                const int32_t ui = cand_u[i];
                const int32_t eij = E[size_t(i) * N + j];
                if ((eij % ui) == 0) q_vals.push_back(eij / ui);
            }
            size_t cnt = 0;
            const int32_t mode = integer_mode(q_vals, cnt);
            const size_t min_cnt = (active_r.size() >= 2) ? 2 : 1;
            if (cnt >= min_cnt) {
                if (mode < -32767 || mode > 32767) { v_ok = false; break; }
                cand_v[j] = mode;
                if (mode != 0) nz_cols.push_back(j);
            } else {
                cand_v[j] = 0;
            }
        }
        if (!v_ok || nz_cols.empty()) continue;

        active_c.clear();
        const size_t nc_use = std::min<size_t>(nz_cols.size(), 24);
        for (size_t k = 0; k < nc_use; ++k) {
            active_c.push_back(nz_cols[(k * nz_cols.size()) / nc_use]);
        }

        // Refine u[i] by exact integer mode across active_c
        for (uint32_t i = 0; i < M; ++i) {
            q_vals.clear();
            const int32_t* erow = E.data() + size_t(i) * N;
            for (uint32_t j : active_c) {
                const int32_t vj = cand_v[j];
                const int32_t eij = erow[j];
                if ((eij % vj) == 0) q_vals.push_back(eij / vj);
            }
            size_t cnt = 0;
            const int32_t mode = integer_mode(q_vals, cnt);
            const size_t min_cnt = (active_c.size() >= 2) ? 2 : 1;
            cand_u[i] = (cnt >= min_cnt) ? mode : 0;
        }

        // Measure exact net nnz reduction on E
        int64_t net_red = 0;
        for (uint32_t i = 0; i < M; ++i) {
            const int64_t ui = cand_u[i];
            if (ui == 0) continue;
            const int32_t* erow = E.data() + size_t(i) * N;
            for (uint32_t j = 0; j < N; ++j) {
                const int64_t vj = cand_v[j];
                if (vj == 0) continue;
                const int64_t old_e = erow[j];
                const int64_t new_e = old_e - ui * vj;
                if (old_e != 0 && new_e == 0) ++net_red;
                else if (old_e == 0 && new_e != 0) --net_red;
            }
        }

        if (net_red > out_net_reduction) {
            out_net_reduction = net_red;
            out_u = cand_u;
            out_v = cand_v;
            found = true;
        }
    }
    return found;
}

inline bool verify_exact_reconstruct(const ExactLowRankMatrix& lr, const int8_t* new_w, size_t mn) {
    const auto rec = lr.reconstruct();
    if (rec.size() != mn) return false;
    for (size_t idx = 0; idx < mn; ++idx) {
        if (struct_detail::to_i8(rec[idx]) != new_w[idx]) return false;
    }
    return true;
}

inline bool try_skeleton_delta_i32(
    const ExactLowRankMatrix& base,
    const std::vector<int32_t>& delta_w,
    const int8_t* new_w,
    uint32_t r_cap,
    size_t max_res_nnz,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats) {
    const uint32_t M = base.rows();
    const uint32_t N = base.cols();
    const size_t mn = size_t(M) * N;
    if (r_cap == 0 || r_cap > 8u) return false;

    std::vector<double> work(mn);
    for (size_t idx = 0; idx < mn; ++idx) work[idx] = double(delta_w[idx]);

    std::vector<uint32_t> P, Q;
    P.reserve(r_cap);
    Q.reserve(r_cap);
    std::vector<double> col_vec(M), row_vec(N);
    for (uint32_t step = 0; step < r_cap; ++step) {
        double best = 0.0;
        uint32_t best_r = 0, best_c = 0;
        for (uint32_t r = 0; r < M; ++r) {
            const double* wr = work.data() + size_t(r) * N;
            for (uint32_t c = 0; c < N; ++c) {
                const double av = std::abs(wr[c]);
                if (av > best) { best = av; best_r = r; best_c = c; }
            }
        }
        if (best < 0.5) break;
        P.push_back(best_r);
        Q.push_back(best_c);
        const double piv = work[size_t(best_r) * N + best_c];
        for (uint32_t r = 0; r < M; ++r) col_vec[r] = work[size_t(r) * N + best_c] / piv;
        for (uint32_t c = 0; c < N; ++c) row_vec[c] = work[size_t(best_r) * N + c];
        for (uint32_t r = 0; r < M; ++r) {
            const double factor = col_vec[r];
            if (factor == 0.0) continue;
            double* wr = work.data() + size_t(r) * N;
            for (uint32_t c = 0; c < N; ++c) wr[c] -= factor * row_vec[c];
        }
    }

    const uint32_t r = uint32_t(P.size());
    if (r == 0) return false;

    size_t nz_rem = 0;
    for (size_t idx = 0; idx < mn; ++idx) {
        if (std::abs(work[idx]) >= 0.5) {
            if (++nz_rem > max_res_nnz) return false;
        }
    }

    std::vector<std::vector<i128>> W(r, std::vector<i128>(r, 0));
    for (uint32_t a = 0; a < r; ++a) {
        for (uint32_t b = 0; b < r; ++b) {
            W[a][b] = i128(delta_w[size_t(P[a]) * N + Q[b]]);
        }
    }
    i128 detW = 0;
    if (!struct_detail::bareiss_det(W, detW) || detW == 0) return false;

    std::vector<std::vector<i128>> adj(r, std::vector<i128>(r, 0));
    if (r == 1) {
        adj[0][0] = 1;
    } else {
        std::vector<std::vector<i128>> minor(r - 1, std::vector<i128>(r - 1, 0));
        for (uint32_t a = 0; a < r; ++a) {
            for (uint32_t b = 0; b < r; ++b) {
                uint32_t mr = 0;
                for (uint32_t i = 0; i < r; ++i) {
                    if (i == b) continue;
                    uint32_t mc = 0;
                    for (uint32_t j = 0; j < r; ++j) {
                        if (j == a) continue;
                        minor[mr][mc++] = W[i][j];
                    }
                    ++mr;
                }
                i128 md = 0;
                if (!struct_detail::bareiss_det(minor, md)) return false;
                adj[a][b] = ((a + b) & 1u) ? -md : md;
            }
        }
    }
    if (detW < 0) {
        detW = -detW;
        for (auto& row_adj : adj) for (auto& x : row_adj) x = -x;
    }

    std::vector<i128> u_tilde(size_t(M) * r, 0);
    i128 g = detW;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t t = 0; t < r; ++t) {
            i128 acc = 0;
            for (uint32_t b = 0; b < r; ++b) {
                acc += i128(delta_w[size_t(i) * N + Q[b]]) * adj[b][t];
            }
            u_tilde[size_t(i) * r + t] = acc;
            if (acc != 0) g = struct_detail::gcd128(g, acc);
        }
    }
    if (g <= 0) return false;

    const i128 denom128 = detW / g;
    if (denom128 <= 0 || denom128 > (i128(1) << 30)) return false;
    const int64_t denom_d = int64_t(denom128);

    std::vector<int32_t> U_d(size_t(M) * r);
    for (size_t idx = 0; idx < U_d.size(); ++idx) {
        const i128 val = u_tilde[idx] / g;
        if (val < -i128(INT32_MAX) || val > i128(INT32_MAX)) return false;
        U_d[idx] = int32_t(val);
    }

    std::vector<int32_t> V_d(size_t(N) * r);
    for (uint32_t j = 0; j < N; ++j) {
        for (uint32_t t = 0; t < r; ++t) {
            const int32_t vv = delta_w[size_t(P[t]) * N + j];
            if (vv < -32767 || vv > 32767) return false;
            V_d[size_t(j) * r + t] = vv;
        }
    }

    // Verify exact divisibility and extract exact sparse residual delta_R
    std::vector<SparseDeltaEntry> res_deltas;
    for (uint32_t i = 0; i < M; ++i) {
        const int32_t* ui = U_d.data() + size_t(i) * r;
        for (uint32_t j = 0; j < N; ++j) {
            const int32_t* vj = V_d.data() + size_t(j) * r;
            i128 prod = 0;
            for (uint32_t t = 0; t < r; ++t) prod += i128(ui[t]) * i128(vj[t]);
            if ((prod % denom_d) != 0) return false;
            const i128 diff = i128(delta_w[size_t(i) * N + j]) - (prod / denom_d);
            if (diff != 0) {
                if (diff < -32767 || diff > 32767) return false;
                if (res_deltas.size() >= max_res_nnz) return false;
                res_deltas.push_back(SparseDeltaEntry{i, j, int16_t(diff)});
            }
        }
    }

    const int64_t base_d = base.denominator();
    const int64_t g_d = struct_detail::gcd64(base_d, denom_d);
    const i128 lcm128 = (i128(base_d) / i128(g_d)) * i128(denom_d);
    if (lcm128 <= 0 || lcm128 > (i128(1) << 30)) return false;
    const int64_t target_denom = int64_t(lcm128);
    const int64_t delta_scale = target_denom / denom_d;

    std::vector<int32_t> U_scaled(U_d.size());
    for (size_t idx = 0; idx < U_d.size(); ++idx) {
        const int64_t val = int64_t(U_d[idx]) * delta_scale;
        if (val < -int64_t(INT32_MAX) || val > int64_t(INT32_MAX)) return false;
        U_scaled[idx] = int32_t(val);
    }

    ExactLowRankMatrix lr_after_factors;
    ExactLowRankLowRankPatchResult f_stats{};
    if (!patch_factors_scaled(base, target_denom, int32_t(r), U_scaled.data(), V_d.data(), cfg, &lr_after_factors, &f_stats)) {
        return false;
    }

    ExactLowRankMatrix final_lr;
    if (!res_deltas.empty()) {
        if (!lr_after_factors.try_apply_sparse_delta(res_deltas, max_res_nnz, &final_lr)) return false;
    } else {
        final_lr = std::move(lr_after_factors);
    }

    if (!verify_exact_reconstruct(final_lr, new_w, mn)) return false;

    *out = std::move(final_lr);
    if (stats) {
        *stats = f_stats;
        stats->patched = true;
        stats->new_rank = int32_t(out->rank());
        stats->residual_delta_nnz = res_deltas.size();
    }
    return true;
}

} // namespace lowrank_patch_detail

inline bool patch_exact_lowrank_factors(
    const ExactLowRankMatrix& base,
    int32_t delta_r,
    const int32_t* delta_u,
    const int32_t* delta_v,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats) {
    if (stats) *stats = ExactLowRankLowRankPatchResult{};
    if (!out || !base.rows_ || !base.cols_ || !base.rank_) return false;
    if (delta_r < 0 || cfg.max_rank <= 0) return false;
    if (delta_r == 0) {
        *out = base;
        if (stats) {
            stats->patched = true;
            stats->new_rank = int32_t(base.rank_);
        }
        return true;
    }
    if (!delta_u || !delta_v) return false;

    const uint32_t M = base.rows_;
    const int64_t denom = base.denominator_;
    if (denom == 1) {
        return lowrank_patch_detail::patch_factors_scaled(
            base, 1, delta_r, delta_u, delta_v, cfg, out, stats);
    }

    std::vector<int32_t> scaled_u(size_t(M) * size_t(delta_r));
    for (size_t idx = 0; idx < scaled_u.size(); ++idx) {
        const int64_t val = int64_t(delta_u[idx]) * denom;
        if (val < -int64_t(INT32_MAX) || val > int64_t(INT32_MAX)) return false;
        scaled_u[idx] = int32_t(val);
    }
    return lowrank_patch_detail::patch_factors_scaled(
        base, denom, delta_r, scaled_u.data(), delta_v, cfg, out, stats);
}

inline bool try_patch_exact_lowrank_dense_delta(
    const ExactLowRankMatrix& base,
    const int8_t* old_w,
    const int8_t* new_w,
    const ExactLowRankLowRankPatchConfig& cfg,
    ExactLowRankMatrix* out,
    ExactLowRankLowRankPatchResult* stats) {
    if (stats) *stats = ExactLowRankLowRankPatchResult{};
    if (!out || !old_w || !new_w || !base.rows_ || !base.cols_ || !base.rank_) return false;
    if (cfg.max_rank <= 0 || cfg.max_auto_delta_rank <= 0 || cfg.max_residual_ratio < 0.0) return false;

    const uint32_t M = base.rows_;
    const uint32_t N = base.cols_;
    const size_t mn = size_t(M) * N;

    std::vector<int32_t> delta_w(mn);
    size_t delta_nnz = 0;
    for (size_t idx = 0; idx < mn; ++idx) {
        const int32_t d = int32_t(new_w[idx]) - int32_t(old_w[idx]);
        delta_w[idx] = d;
        if (d != 0) ++delta_nnz;
    }

    if (delta_nnz == 0) {
        if (!lowrank_patch_detail::verify_exact_reconstruct(base, new_w, mn)) return false;
        *out = base;
        if (stats) {
            stats->patched = true;
            stats->new_rank = int32_t(base.rank_);
            stats->residual_delta_nnz = 0;
        }
        return true;
    }

    const double clamped_ratio = std::min(cfg.max_residual_ratio, 0.5);
    const size_t max_res_nnz = size_t(clamped_ratio * double(mn));
    const int32_t effective_max_rank = std::min<int32_t>(cfg.max_rank, 64);
    const int32_t max_peel_rank = std::min<int32_t>(cfg.max_auto_delta_rank, effective_max_rank);

    bool have_best = false;
    ExactLowRankMatrix best_lr;
    ExactLowRankLowRankPatchResult best_stats{};

    // Stage 1: Fast deterministic exact integer rank-1 consensus peeling (handles rank-1..r + sparse outliers)
    {
        std::vector<int32_t> E = delta_w;
        size_t cur_nnz = delta_nnz;
        std::vector<std::vector<int32_t>> peeled_u;
        std::vector<std::vector<int32_t>> peeled_v;

        for (int32_t step = 0; step < max_peel_rank && cur_nnz > 0; ++step) {
            std::vector<int32_t> uk, vk;
            int64_t net_red = 0;
            if (!lowrank_patch_detail::peel_rank1_consensus(E, M, N, uk, vk, net_red) || net_red <= 0) {
                break;
            }
            for (uint32_t i = 0; i < M; ++i) {
                const int64_t ui = uk[i];
                if (ui == 0) continue;
                int32_t* erow = E.data() + size_t(i) * N;
                for (uint32_t j = 0; j < N; ++j) {
                    const int64_t vj = vk[j];
                    if (vj == 0) continue;
                    const int64_t old_e = erow[j];
                    const int64_t new_e = old_e - ui * vj;
                    if (old_e != 0 && new_e == 0) --cur_nnz;
                    else if (old_e == 0 && new_e != 0) ++cur_nnz;
                    erow[j] = int32_t(new_e);
                }
            }
            peeled_u.push_back(std::move(uk));
            peeled_v.push_back(std::move(vk));

            if (cur_nnz <= max_res_nnz && (!have_best || cur_nnz < best_stats.residual_delta_nnz)) {
                const int32_t r_peeled = int32_t(peeled_u.size());
                std::vector<int32_t> du(size_t(M) * size_t(r_peeled));
                std::vector<int32_t> dv(size_t(N) * size_t(r_peeled));
                for (uint32_t i = 0; i < M; ++i) {
                    for (int32_t k = 0; k < r_peeled; ++k) {
                        du[size_t(i) * size_t(r_peeled) + size_t(k)] = peeled_u[size_t(k)][i];
                    }
                }
                for (uint32_t j = 0; j < N; ++j) {
                    for (int32_t k = 0; k < r_peeled; ++k) {
                        dv[size_t(j) * size_t(r_peeled) + size_t(k)] = peeled_v[size_t(k)][j];
                    }
                }

                ExactLowRankMatrix lr_after_factors;
                ExactLowRankLowRankPatchResult f_stats{};
                if (patch_exact_lowrank_factors(base, r_peeled, du.data(), dv.data(), cfg, &lr_after_factors, &f_stats)) {
                    std::vector<SparseDeltaEntry> res_deltas;
                    res_deltas.reserve(cur_nnz);
                    bool res_ok = true;
                    for (uint32_t i = 0; i < M && res_ok; ++i) {
                        const int32_t* erow = E.data() + size_t(i) * N;
                        for (uint32_t j = 0; j < N; ++j) {
                            const int32_t ev = erow[j];
                            if (ev != 0) {
                                if (ev < -32767 || ev > 32767) { res_ok = false; break; }
                                res_deltas.push_back(SparseDeltaEntry{i, j, int16_t(ev)});
                            }
                        }
                    }
                    if (res_ok) {
                        ExactLowRankMatrix final_lr;
                        bool merge_ok = true;
                        if (!res_deltas.empty()) {
                            merge_ok = lr_after_factors.try_apply_sparse_delta(res_deltas, max_res_nnz, &final_lr);
                        } else {
                            final_lr = std::move(lr_after_factors);
                        }
                        if (merge_ok && lowrank_patch_detail::verify_exact_reconstruct(final_lr, new_w, mn)) {
                            have_best = true;
                            best_lr = std::move(final_lr);
                            best_stats = f_stats;
                            best_stats.patched = true;
                            best_stats.new_rank = int32_t(best_lr.rank());
                            best_stats.residual_delta_nnz = res_deltas.size();
                            if (res_deltas.empty()) break;
                        }
                    }
                }
            }
        }
    }

    // Stage 2: Multi-rank exact integer skeleton fallback for general rank-2..r LoRA deltas
    if ((!have_best || best_stats.residual_delta_nnz > 0) && max_peel_rank >= 2) {
        const uint32_t r_cap = std::min<uint32_t>({uint32_t(max_peel_rank), 8u, M, N});
        ExactLowRankMatrix skel_lr;
        ExactLowRankLowRankPatchResult skel_stats{};
        const size_t skel_budget = have_best ? best_stats.residual_delta_nnz : max_res_nnz;
        if (lowrank_patch_detail::try_skeleton_delta_i32(base, delta_w, new_w, r_cap, skel_budget, cfg, &skel_lr, &skel_stats)) {
            if (!have_best || skel_stats.residual_delta_nnz < best_stats.residual_delta_nnz) {
                have_best = true;
                best_lr = std::move(skel_lr);
                best_stats = skel_stats;
            }
        }
    }

    if (!have_best) return false;
    *out = std::move(best_lr);
    if (stats) *stats = best_stats;
    return true;
}

} // namespace nse
