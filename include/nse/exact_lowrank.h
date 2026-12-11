#pragma once
#include "sparse_csr.h"

namespace nse {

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

    static uint64_t splitmix64(uint64_t& state) noexcept {
        uint64_t z = (state += UINT64_C(0x9E3779B97F4A7C15));
        z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
        return z ^ (z >> 31);
    }

    static bool solve_small_linear(std::vector<double>& G, std::vector<double>& b,
                                   uint32_t dim, std::vector<double>& x) {
        x.assign(dim, 0.0);
        for (uint32_t p = 0; p < dim; ++p) {
            uint32_t piv = p;
            double best_v = std::abs(G[size_t(p) * dim + p]);
            for (uint32_t i = p + 1; i < dim; ++i) {
                const double av = std::abs(G[size_t(i) * dim + p]);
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

    // Build ExactLowRankMatrix from clean pivot columns C_col (rows x r), clean pivot rows
    // R_row (r x cols), and pivot indices (P, Q), verifying Theorem 1 (exact divisibility)
    // and Theorem 2 (int64 overflow safety) and storing the exact lossless sparse residual
    // against true_data.
    static bool build_from_cur(const int8_t* C_col, const int8_t* R_row,
                               const uint8_t* true_data,
                               uint32_t rows, uint32_t cols, uint32_t r,
                               const std::vector<uint32_t>& P,
                               ExactLowRankMatrix& out) {
        if (r == 0 || P.size() != r) return false;

        std::vector<std::vector<i128>> W(r, std::vector<i128>(r, 0));
        for (uint32_t a = 0; a < r; ++a) {
            for (uint32_t b = 0; b < r; ++b) {
                W[a][b] = i128(C_col[size_t(P[a]) * r + b]);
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
            const int8_t* ci = C_col + size_t(i) * r;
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
                const int16_t vv = R_row[size_t(t) * cols + j];
                V[size_t(j) * r + t] = vv;
                const uint64_t av = uint64_t(vv < 0 ? -vv : vv);
                if (av > v_max) v_max = av;
            }
        }

        // Theorem 2: Verify strict int64 overflow safety.
        // Because r * u_max * v_max * 128 * cols < INT64_MAX, every dot product
        // sum_t U[i,t]*V[j,t] fits strictly inside int64_t without overflow.
        if (!struct_detail::check_lowrank_overflow_safe(r, cols, u_max, v_max)) return false;

        // Theorem 1: Verify exact divisibility by D for ALL (i, j) and build exact residual against true_data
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

    // Method A: Fast Deterministic-Seed Adaptive Cross Approximation (ACA) + Exact Integer Skeleton (CUR).
    // Discovers pivots in O(r^2 * (rows + cols)) without materializing an O(rows * cols) double workspace,
    // then builds exact integer factors via Bareiss __int128 adjugate and exact lossless sparse residual.
    static bool try_exact_skeleton(const uint8_t* basis_data, const uint8_t* true_data,
                                   uint32_t rows, uint32_t cols,
                                   uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0) return false;

        std::vector<uint32_t> P, Q;
        P.reserve(r_cap);
        Q.reserve(r_cap);
        std::vector<uint8_t> used_r(rows, 0), used_c(cols, 0);
        std::vector<std::vector<double>> u_aca, v_aca;
        u_aca.reserve(r_cap);
        v_aca.reserve(r_cap);

        std::vector<double> row_res(cols), col_res(rows);
        uint64_t rng = UINT64_C(0xD1B54A32D192ED03) ^ (uint64_t(rows) << 32) ^ uint64_t(cols);
        int64_t next_row = -1;

        auto eval_row = [&](uint32_t r_idx, double& max_abs, uint32_t& best_c) {
            const uint8_t* src = basis_data + size_t(r_idx) * cols;
            const size_t k_cur = u_aca.size();
            max_abs = 0.0;
            best_c = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                double val = double(struct_detail::to_i8(src[c]));
                for (size_t k = 0; k < k_cur; ++k) val -= u_aca[k][r_idx] * v_aca[k][c];
                row_res[c] = val;
                if (!used_c[c]) {
                    const double av = std::abs(val);
                    if (av > max_abs) { max_abs = av; best_c = c; }
                }
            }
        };

        for (uint32_t step = 0; step < r_cap; ++step) {
            double best = 0.0;
            uint32_t best_r = 0, best_c = 0;
            bool found = false;

            // Try the pivot-column-guided row first
            if (next_row >= 0 && !used_r[uint32_t(next_row)]) {
                double m = 0.0;
                uint32_t c_idx = 0;
                eval_row(uint32_t(next_row), m, c_idx);
                if (m >= 0.5) {
                    best = m;
                    best_r = uint32_t(next_row);
                    best_c = c_idx;
                    found = true;
                }
            }

            // Deterministic probe rows if guided row is exhausted or first step
            if (!found) {
                const uint32_t probes = std::min<uint32_t>(rows, 16u);
                for (uint32_t pr = 0; pr < probes; ++pr) {
                    const uint32_t cand_r = (pr == 0 && step == 0) ? 0u : uint32_t(splitmix64(rng) % rows);
                    if (used_r[cand_r]) continue;
                    double m = 0.0;
                    uint32_t c_idx = 0;
                    eval_row(cand_r, m, c_idx);
                    if (m > best) {
                        best = m;
                        best_r = cand_r;
                        best_c = c_idx;
                        if (step > 0 && best >= 0.5) break;
                    }
                }
                if (best >= 0.5) {
                    // Re-evaluate best_r into row_res
                    double m_chk = 0.0;
                    uint32_t c_chk = 0;
                    eval_row(best_r, m_chk, c_chk);
                    best = m_chk;
                    best_c = c_chk;
                    found = true;
                } else {
                    // Linear fallback for ultra-sparse matrices where random probes hit zero rows
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (used_r[r]) continue;
                        double m = 0.0;
                        uint32_t c_idx = 0;
                        eval_row(r, m, c_idx);
                        if (m >= 0.5) {
                            best = m;
                            best_r = r;
                            best_c = c_idx;
                            found = true;
                            break;
                        }
                    }
                }
            }

            if (!found || best < 0.5) break;

            const double piv = row_res[best_c];
            const size_t k_cur = u_aca.size();
            double next_best = 0.0;
            next_row = -1;
            for (uint32_t r = 0; r < rows; ++r) {
                double val = double(struct_detail::to_i8(basis_data[size_t(r) * cols + best_c]));
                for (size_t k = 0; k < k_cur; ++k) val -= u_aca[k][r] * v_aca[k][best_c];
                col_res[r] = val / piv;
                if (r != best_r && !used_r[r]) {
                    const double av = std::abs(val);
                    if (av > next_best) { next_best = av; next_row = int64_t(r); }
                }
            }

            P.push_back(best_r);
            Q.push_back(best_c);
            used_r[best_r] = 1;
            used_c[best_c] = 1;
            u_aca.push_back(col_res);
            v_aca.push_back(row_res);
        }

        const uint32_t r = uint32_t(P.size());
        if (r == 0) return false;

        std::vector<int8_t> C_col(size_t(rows) * r);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t b = 0; b < r; ++b) {
                C_col[size_t(i) * r + b] = struct_detail::to_i8(basis_data[size_t(i) * cols + Q[b]]);
            }
        }
        std::vector<int8_t> R_row(size_t(r) * cols);
        for (uint32_t a = 0; a < r; ++a) {
            const uint8_t* src = basis_data + size_t(P[a]) * cols;
            for (uint32_t j = 0; j < cols; ++j) {
                R_row[size_t(a) * cols + j] = struct_detail::to_i8(src[j]);
            }
        }
        return build_from_cur(C_col.data(), R_row.data(), true_data, rows, cols, r, P, out);
    }

    // Method B: Fast Deterministic-Seed Subsampled Sketch RPCA + Cross-Approximation.
    // Runs robust low-rank discovery on a compact deterministic s_r x s_c submatrix (s <= 48),
    // rejects incompressible matrices in <0.2 ms, then extends the recovered rank-r factors
    // to full U(m x r) and V(n x r) in O((m + n) * s * r^2) via robust inlier-masked LS,
    // and constructs the exact lossless integer factorization + sparse residual via build_from_cur.
    static bool try_rpca_skeleton(const uint8_t* data, uint32_t rows, uint32_t cols,
                                  uint32_t max_rank, ExactLowRankMatrix& out) {
        const uint32_t r_cap = std::min<uint32_t>({max_rank, 8u, rows, cols});
        if (r_cap == 0 || rows < 4 || cols < 4) return false;

        const size_t mn = size_t(rows) * cols;
        size_t nnz = 0;
        std::vector<uint8_t> row_nz(rows, 0), col_nz(cols, 0);
        for (uint32_t i = 0; i < rows; ++i) {
            const uint8_t* row = data + size_t(i) * cols;
            for (uint32_t j = 0; j < cols; ++j) {
                if (row[j] != 0) {
                    ++nnz;
                    row_nz[i] = 1;
                    col_nz[j] = 1;
                }
            }
        }
        // >90% zeros makes 75th-percentile residual degenerately 0; SparseCSR dominates.
        if (nnz * 10 < mn) return false;

        // Deterministic-seed compact row/column sketch (s_r x s_c, max 48 x 48)
        const uint32_t s_r = std::min<uint32_t>(rows, 64u);
        const uint32_t s_c = std::min<uint32_t>(cols, 64u);
        uint64_t rng = UINT64_C(0x9E3779B97F4A7C15) ^ (uint64_t(rows) << 32) ^ uint64_t(cols);

        auto pick_indices = [&](uint32_t total, uint32_t target, const std::vector<uint8_t>& active) {
            std::vector<uint32_t> nz_idx, z_idx;
            nz_idx.reserve(total);
            for (uint32_t i = 0; i < total; ++i) {
                if (active[i]) nz_idx.push_back(i);
                else z_idx.push_back(i);
            }
            for (size_t i = nz_idx.size(); i > 1; --i) {
                std::swap(nz_idx[i - 1], nz_idx[splitmix64(rng) % i]);
            }
            for (size_t i = z_idx.size(); i > 1; --i) {
                std::swap(z_idx[i - 1], z_idx[splitmix64(rng) % i]);
            }
            std::vector<uint32_t> res;
            res.reserve(target);
            for (uint32_t idx : nz_idx) {
                if (res.size() >= target) break;
                res.push_back(idx);
            }
            for (uint32_t idx : z_idx) {
                if (res.size() >= target) break;
                res.push_back(idx);
            }
            std::sort(res.begin(), res.end());
            return res;
        };

        const std::vector<uint32_t> I = pick_indices(rows, s_r, row_nz);
        const std::vector<uint32_t> J = pick_indices(cols, s_c, col_nz);

        const size_t sub_mn = size_t(s_r) * s_c;
        std::vector<double> A_sub(sub_mn);
        for (uint32_t a = 0; a < s_r; ++a) {
            const uint8_t* src = data + size_t(I[a]) * cols;
            double* dst = A_sub.data() + size_t(a) * s_c;
            for (uint32_t b = 0; b < s_c; ++b) dst[b] = double(struct_detail::to_i8(src[J[b]]));
        }

        auto orthonormalize = [](std::vector<double>& B, uint32_t n_rows, uint32_t r) {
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

        // Block orthogonal iteration on compact s_r x s_c submatrix
        auto project_sub = [&](const std::vector<double>& M, uint32_t r, int iters,
                               std::vector<double>& out_L,
                               std::vector<double>& out_U,
                               std::vector<double>& out_V) {
            out_V.assign(size_t(s_c) * r, 0.0);
            for (uint32_t t = 0; t < r; ++t) {
                for (uint32_t j = 0; j < s_c; ++j) {
                    out_V[size_t(j) * r + t] = std::cos(3.14159265358979323846 * (double(j) + 0.5) * double(t + 1) / double(s_c));
                }
            }
            orthonormalize(out_V, s_c, r);

            out_U.assign(size_t(s_r) * r, 0.0);
            for (int iter = 0; iter < iters; ++iter) {
                std::fill(out_U.begin(), out_U.end(), 0.0);
                for (uint32_t i = 0; i < s_r; ++i) {
                    const double* mi = M.data() + size_t(i) * s_c;
                    double* ui = out_U.data() + size_t(i) * r;
                    for (uint32_t j = 0; j < s_c; ++j) {
                        const double mij = mi[j];
                        if (mij == 0.0) continue;
                        const double* vj = out_V.data() + size_t(j) * r;
                        for (uint32_t t = 0; t < r; ++t) ui[t] += mij * vj[t];
                    }
                }
                orthonormalize(out_U, s_r, r);

                std::fill(out_V.begin(), out_V.end(), 0.0);
                for (uint32_t i = 0; i < s_r; ++i) {
                    const double* mi = M.data() + size_t(i) * s_c;
                    const double* ui = out_U.data() + size_t(i) * r;
                    for (uint32_t j = 0; j < s_c; ++j) {
                        const double mij = mi[j];
                        if (mij == 0.0) continue;
                        double* vj = out_V.data() + size_t(j) * r;
                        for (uint32_t t = 0; t < r; ++t) vj[t] += mij * ui[t];
                    }
                }
                orthonormalize(out_V, s_c, r);
            }
            // Final U = M * V, then out_L = U * V^T
            std::fill(out_U.begin(), out_U.end(), 0.0);
            for (uint32_t i = 0; i < s_r; ++i) {
                const double* mi = M.data() + size_t(i) * s_c;
                double* ui = out_U.data() + size_t(i) * r;
                for (uint32_t j = 0; j < s_c; ++j) {
                    const double mij = mi[j];
                    if (mij == 0.0) continue;
                    const double* vj = out_V.data() + size_t(j) * r;
                    for (uint32_t t = 0; t < r; ++t) ui[t] += mij * vj[t];
                }
            }
            out_L.assign(sub_mn, 0.0);
            for (uint32_t i = 0; i < s_r; ++i) {
                const double* ui = out_U.data() + size_t(i) * r;
                double* li = out_L.data() + size_t(i) * s_c;
                for (uint32_t j = 0; j < s_c; ++j) {
                    const double* vj = out_V.data() + size_t(j) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ui[t] * vj[t];
                    li[j] = acc;
                }
            }
        };

        auto sub_p75 = [&](const std::vector<double>& L_proj) {
            std::vector<double> err(sub_mn);
            for (size_t i = 0; i < sub_mn; ++i) err[i] = std::abs(A_sub[i] - L_proj[i]);
            const size_t k75 = (err.size() * 3) / 4;
            std::nth_element(err.begin(), err.begin() + k75, err.end());
            return err[k75];
        };

        // Winsorized initial sketch prevents sparse high-amplitude spikes from hijacking iter-0 SVD
        std::vector<double> abs_sub(sub_mn);
        for (size_t i = 0; i < sub_mn; ++i) abs_sub[i] = std::abs(A_sub[i]);
        const size_t k75_abs = (abs_sub.size() * 3) / 4;
        std::nth_element(abs_sub.begin(), abs_sub.begin() + k75_abs, abs_sub.end());
        const double clip_cap = std::max(8.0, 4.0 * abs_sub[k75_abs]);
        std::vector<double> A_sub_init(sub_mn);
        for (size_t i = 0; i < sub_mn; ++i) {
            A_sub_init[i] = std::clamp(A_sub[i], -clip_cap, clip_cap);
        }

        std::vector<double> L_cur(sub_mn), L_proj(sub_mn), U_sub, V_sub;

        // Fast O(s_r * s_c * r_cap) pre-screen: reject random / high-rank matrices immediately
        project_sub(A_sub_init, r_cap, 5, L_proj, U_sub, V_sub);
        if (sub_p75(L_proj) > 20.0) return false;

        // Lookup maps for I and J to reuse denoised submatrix rows/cols directly
        std::vector<int32_t> row_to_sub(rows, -1), col_to_sub(cols, -1);
        for (uint32_t a = 0; a < s_r; ++a) row_to_sub[I[a]] = int32_t(a);
        for (uint32_t b = 0; b < s_c; ++b) col_to_sub[J[b]] = int32_t(b);

        bool have_best = false;
        uint64_t best_bytes = UINT64_MAX;
        ExactLowRankMatrix best_cand;

        std::vector<double> G, rhs, sol, errs;
        for (uint32_t r = 1; r <= r_cap; ++r) {
            L_cur = A_sub_init;
            double prev_p75 = 1e9;
            for (int iter = 0; iter < 8; ++iter) {
                project_sub(L_cur, r, 5, L_proj, U_sub, V_sub);
                const double p75 = sub_p75(L_proj);
                prev_p75 = p75;
                if (iter == 0 && p75 > 20.0) break;
                const double thresh = std::max(0.55, 3.0 * p75);
                for (size_t i = 0; i < sub_mn; ++i) {
                    L_cur[i] = (std::abs(A_sub[i] - L_proj[i]) > thresh) ? L_proj[i] : A_sub[i];
                }
                if (p75 < 0.05) break;
            }
            if (prev_p75 > 0.45) continue;

            // 2-pass L1-IRLS refinement on compact s_r x s_c submatrix eliminates outlier leverage
            G.resize(size_t(r) * r);
            rhs.resize(r);
            sol.resize(r);
            std::vector<double> weights;
            auto fit_robust_vec = [&](const double* basis, uint32_t n_obs,
                                      const std::vector<double>& obs,
                                      double* dst) {
                weights.assign(n_obs, 1.0);
                errs.resize(n_obs);
                bool have_sol = false;
                for (int irls = 0; irls < 4; ++irls) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(rhs.begin(), rhs.end(), 0.0);
                    for (uint32_t k = 0; k < n_obs; ++k) {
                        const double wk = weights[k];
                        const double yk = obs[k];
                        const double* bk = basis + size_t(k) * r;
                        for (uint32_t p = 0; p < r; ++p) {
                            const double wbp = wk * bk[p];
                            rhs[p] += wbp * yk;
                            for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += wbp * bk[q];
                        }
                    }
                    for (uint32_t p = 0; p < r; ++p) G[size_t(p) * r + p] += 1e-11;
                    std::vector<double> next_sol;
                    if (!solve_small_linear(G, rhs, r, next_sol)) break;
                    sol = std::move(next_sol);
                    have_sol = true;

                    double max_inlier_err = 0.0;
                    uint32_t exact_cnt = 0;
                    for (uint32_t k = 0; k < n_obs; ++k) {
                        const double* bk = basis + size_t(k) * r;
                        double pred = 0.0;
                        for (uint32_t p = 0; p < r; ++p) pred += bk[p] * sol[p];
                        const double e = std::abs(obs[k] - pred);
                        errs[k] = e;
                        weights[k] = 1.0 / std::max(1e-3, e);
                        if (e <= 0.25) {
                            ++exact_cnt;
                            if (e > max_inlier_err) max_inlier_err = e;
                        }
                    }
                    if (exact_cnt >= (n_obs * 3) / 4 && max_inlier_err < 1e-3) break;
                }
                if (!have_sol) return;
                std::fill(G.begin(), G.end(), 0.0);
                std::fill(rhs.begin(), rhs.end(), 0.0);
                uint32_t inliers = 0;
                for (uint32_t k = 0; k < n_obs; ++k) {
                    if (errs[k] > 0.35) continue;
                    ++inliers;
                    const double yk = obs[k];
                    const double* bk = basis + size_t(k) * r;
                    for (uint32_t p = 0; p < r; ++p) {
                        rhs[p] += bk[p] * yk;
                        for (uint32_t q = 0; q < r; ++q) G[size_t(p) * r + q] += bk[p] * bk[q];
                    }
                }
                if (inliers >= r) {
                    std::vector<double> next_sol;
                    if (solve_small_linear(G, rhs, r, next_sol)) sol = std::move(next_sol);
                }
                for (uint32_t p = 0; p < r; ++p) dst[p] = sol[p];
            };

            std::vector<double> sub_row(s_c), sub_col(s_r);
            for (int m_pass = 0; m_pass < 2; ++m_pass) {
                for (uint32_t a = 0; a < s_r; ++a) {
                    const double* row_a = A_sub.data() + size_t(a) * s_c;
                    std::copy_n(row_a, s_c, sub_row.data());
                    fit_robust_vec(V_sub.data(), s_c, sub_row, U_sub.data() + size_t(a) * r);
                }
                for (uint32_t b = 0; b < s_c; ++b) {
                    for (uint32_t a = 0; a < s_r; ++a) sub_col[a] = A_sub[size_t(a) * s_c + b];
                    fit_robust_vec(U_sub.data(), s_r, sub_col, V_sub.data() + size_t(b) * r);
                }
            }
            for (uint32_t a = 0; a < s_r; ++a) {
                const double* ua = U_sub.data() + size_t(a) * r;
                double* la = L_proj.data() + size_t(a) * s_c;
                for (uint32_t b = 0; b < s_c; ++b) {
                    const double* vb = V_sub.data() + size_t(b) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ua[t] * vb[t];
                    la[b] = acc;
                }
            }

            // Pick r well-conditioned pivots on the tiny rounded s_r x s_c clean submatrix
            std::vector<double> work(sub_mn);
            for (size_t i = 0; i < sub_mn; ++i) {
                const long long q = std::clamp<long long>(std::llround(L_proj[i]), -128, 127);
                work[i] = double(q);
            }
            std::vector<uint32_t> p_loc, q_loc;
            p_loc.reserve(r);
            q_loc.reserve(r);
            for (uint32_t step = 0; step < r; ++step) {
                double best_v = 0.0;
                uint32_t br = 0, bc = 0;
                for (uint32_t a = 0; a < s_r; ++a) {
                    const double* wa = work.data() + size_t(a) * s_c;
                    for (uint32_t b = 0; b < s_c; ++b) {
                        const double av = std::abs(wa[b]);
                        if (av > best_v) { best_v = av; br = a; bc = b; }
                    }
                }
                if (best_v < 0.5) break;
                p_loc.push_back(br);
                q_loc.push_back(bc);
                const double piv = work[size_t(br) * s_c + bc];
                std::vector<double> cv(s_r), rv(s_c);
                for (uint32_t a = 0; a < s_r; ++a) cv[a] = work[size_t(a) * s_c + bc] / piv;
                for (uint32_t b = 0; b < s_c; ++b) rv[b] = work[size_t(br) * s_c + b];
                for (uint32_t a = 0; a < s_r; ++a) {
                    const double f = cv[a];
                    if (f == 0.0) continue;
                    double* wa = work.data() + size_t(a) * s_c;
                    for (uint32_t b = 0; b < s_c; ++b) wa[b] -= f * rv[b];
                }
            }
            const uint32_t r_eff = uint32_t(p_loc.size());
            if (r_eff != r) continue;

            std::vector<uint32_t> P(r), Q(r);
            for (uint32_t t = 0; t < r; ++t) {
                P[t] = I[p_loc[t]];
                Q[t] = J[q_loc[t]];
            }

            // Extend denoised U_sub / V_sub to full U_full (rows x r) and V_full (cols x r)
            // in O((rows * s_c + cols * s_r) * r^2) via 3-pass robust inlier-masked LS.
            std::vector<double> U_full(size_t(rows) * r, 0.0);
            std::vector<double> V_full(size_t(cols) * r, 0.0);

            std::vector<double> obs_row(s_c);
            for (uint32_t i = 0; i < rows; ++i) {
                if (row_to_sub[i] >= 0) {
                    std::copy_n(U_sub.data() + size_t(row_to_sub[i]) * r, r, U_full.data() + size_t(i) * r);
                } else {
                    const uint8_t* src = data + size_t(i) * cols;
                    for (uint32_t b = 0; b < s_c; ++b) obs_row[b] = double(struct_detail::to_i8(src[J[b]]));
                    fit_robust_vec(V_sub.data(), s_c, obs_row, U_full.data() + size_t(i) * r);
                }
            }

            std::vector<double> obs_col(s_r);
            for (uint32_t j = 0; j < cols; ++j) {
                if (col_to_sub[j] >= 0) {
                    std::copy_n(V_sub.data() + size_t(col_to_sub[j]) * r, r, V_full.data() + size_t(j) * r);
                } else {
                    for (uint32_t a = 0; a < s_r; ++a) obs_col[a] = double(struct_detail::to_i8(data[size_t(I[a]) * cols + j]));
                    fit_robust_vec(U_sub.data(), s_r, obs_col, V_full.data() + size_t(j) * r);
                }
            }

            // Form clean rounded pivot columns C_col (rows x r) and pivot rows R_row (r x cols)
            std::vector<int8_t> C_col(size_t(rows) * r);
            for (uint32_t i = 0; i < rows; ++i) {
                const double* ui = U_full.data() + size_t(i) * r;
                for (uint32_t b = 0; b < r; ++b) {
                    const double* vq = V_full.data() + size_t(Q[b]) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += ui[t] * vq[t];
                    const long long qv = std::clamp<long long>(std::llround(acc), -128, 127);
                    C_col[size_t(i) * r + b] = int8_t(qv);
                }
            }
            std::vector<int8_t> R_row(size_t(r) * cols);
            for (uint32_t a = 0; a < r; ++a) {
                const double* up = U_full.data() + size_t(P[a]) * r;
                for (uint32_t j = 0; j < cols; ++j) {
                    const double* vj = V_full.data() + size_t(j) * r;
                    double acc = 0.0;
                    for (uint32_t t = 0; t < r; ++t) acc += up[t] * vj[t];
                    const long long qv = std::clamp<long long>(std::llround(acc), -128, 127);
                    R_row[size_t(a) * cols + j] = int8_t(qv);
                }
            }

            ExactLowRankMatrix cand;
            if (build_from_cur(C_col.data(), R_row.data(), data, rows, cols, r, P, cand)) {
                const uint64_t sz = cand.serialized_bytes();
                const uint64_t res_nnz = cand.nnz_residual();
                if (!have_best || sz < best_bytes) {
                    have_best = true;
                    best_bytes = sz;
                    best_cand = std::move(cand);
                }
                // Subspace cleanly recovered (<=5% outliers): higher ranks only add factor cost.
                if (res_nnz * 100 <= uint64_t(mn) * 5) break;
            }
        }

        if (!have_best) return false;
        out = std::move(best_cand);
        return true;
    }

public:
    ExactLowRankMatrix() = default;

    // Attempts both Fast ACA Exact Skeleton (Method A) and Subsampled Sketch RPCA (Method B),
    // returning true with the strictly smaller lossless representation if at least one succeeds.
    static bool try_encode(const uint8_t* data, uint32_t rows, uint32_t cols,
                           ExactLowRankMatrix& out, uint32_t max_rank = 8) {
        if (!rows || !cols || !max_rank) return false;
        (void)struct_detail::checked_mul64(rows, cols);
        ExactLowRankMatrix skel, als;
        const bool ok_a = try_exact_skeleton(data, data, rows, cols, max_rank, skel);
        if (ok_a && skel.nnz_residual() == 0 && skel.rank() <= 2) {
            out = std::move(skel);
            return true;
        }
        const uint32_t rpca_max = (ok_a && skel.nnz_residual() == 0) ? (skel.rank() - 1) : max_rank;
        const bool ok_b = try_rpca_skeleton(data, rows, cols, rpca_max, als);
        if (ok_a && ok_b) {
            const uint64_t work_a = uint64_t(rows + cols) * skel.rank() + skel.nnz_residual();
            const uint64_t work_b = uint64_t(rows + cols) * als.rank() + als.nnz_residual();
            const uint64_t bytes_a = skel.serialized_bytes();
            const uint64_t bytes_b = als.serialized_bytes();
            out = (std::tie(work_a, bytes_a) <= std::tie(work_b, bytes_b))
                      ? std::move(skel) : std::move(als);
            return true;
        }
        if (ok_a) { out = std::move(skel); return true; }
        if (ok_b) { out = std::move(als); return true; }
        return false;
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

    // Incrementally patch the exact sparse residual R in-place while preserving
    // exact integer factors (U, V, D): R[r, c] += to_i8(new_val) - to_i8(old_val).
    // Returns false without mutating *this if the patched residual would exceed
    // max_residual_nnz (or int16 residual range), allowing callers to fall back
    // cleanly to cold re-prepare.
    bool try_patch_entries(const std::vector<PatchEntry>& diffs, size_t max_residual_nnz) {
        if (!rows_ || !cols_ || !rank_) return false;
        const uint64_t hard_cap = std::min<uint64_t>(max_residual_nnz, (uint64_t(rows_) * cols_) / 2);
        if (diffs.empty()) return res_values_.size() <= hard_cap;

        struct Delta {
            uint32_t row;
            uint32_t col;
            int32_t diff;
        };
        std::vector<Delta> sorted;
        sorted.reserve(diffs.size());
        for (const auto& d : diffs) {
            if (d.row >= rows_ || d.col >= cols_) return false;
            const int32_t delta = int32_t(struct_detail::to_i8(d.new_val)) - int32_t(struct_detail::to_i8(d.old_val));
            if (delta != 0) sorted.push_back({d.row, d.col, delta});
        }
        if (sorted.empty()) return res_values_.size() <= hard_cap;

        std::sort(sorted.begin(), sorted.end(), [](const Delta& a, const Delta& b) {
            return std::tie(a.row, a.col) < std::tie(b.row, b.col);
        });
        std::vector<Delta> merged;
        merged.reserve(sorted.size());
        for (const auto& d : sorted) {
            if (!merged.empty() && merged.back().row == d.row && merged.back().col == d.col) {
                merged.back().diff += d.diff;
            } else {
                merged.push_back(d);
            }
        }
        merged.erase(std::remove_if(merged.begin(), merged.end(),
                                    [](const Delta& d) { return d.diff == 0; }),
                     merged.end());
        if (merged.empty()) return res_values_.size() <= hard_cap;

        const bool has_res = !res_values_.empty();
        struct PatchedRow {
            uint32_t row = 0;
            std::vector<uint32_t> cols;
            std::vector<int16_t> vals;
        };
        std::vector<PatchedRow> touched;
        int64_t nnz_delta = 0;
        bool structural_change = !has_res;

        size_t idx = 0;
        while (idx < merged.size()) {
            const uint32_t r = merged[idx].row;
            size_t end_idx = idx;
            while (end_idx < merged.size() && merged[end_idx].row == r) ++end_idx;

            const uint32_t r_begin = has_res ? res_row_ptr_[r] : 0u;
            const uint32_t r_end = has_res ? res_row_ptr_[size_t(r) + 1] : 0u;
            const uint32_t old_len = r_end - r_begin;

            PatchedRow pr;
            pr.row = r;
            pr.cols.reserve(old_len + (end_idx - idx));
            pr.vals.reserve(old_len + (end_idx - idx));

            uint32_t p = r_begin;
            size_t d = idx;
            while (p < r_end && d < end_idx) {
                const uint32_t c_old = res_col_idx_[p];
                const uint32_t c_new = merged[d].col;
                if (c_old < c_new) {
                    pr.cols.push_back(c_old);
                    pr.vals.push_back(res_values_[p]);
                    ++p;
                } else if (c_new < c_old) {
                    const int32_t nv = merged[d].diff;
                    if (nv < -32767 || nv > 32767) return false;
                    if (nv != 0) {
                        pr.cols.push_back(c_new);
                        pr.vals.push_back(int16_t(nv));
                        structural_change = true;
                    }
                    ++d;
                } else {
                    const int32_t nv = int32_t(res_values_[p]) + merged[d].diff;
                    if (nv < -32767 || nv > 32767) return false;
                    if (nv != 0) {
                        pr.cols.push_back(c_old);
                        pr.vals.push_back(int16_t(nv));
                    } else {
                        structural_change = true;
                    }
                    ++p;
                    ++d;
                }
            }
            while (p < r_end) {
                pr.cols.push_back(res_col_idx_[p]);
                pr.vals.push_back(res_values_[p]);
                ++p;
            }
            while (d < end_idx) {
                const int32_t nv = merged[d].diff;
                if (nv < -32767 || nv > 32767) return false;
                if (nv != 0) {
                    pr.cols.push_back(merged[d].col);
                    pr.vals.push_back(int16_t(nv));
                    structural_change = true;
                }
                ++d;
            }

            if (pr.cols.size() != old_len) structural_change = true;
            nnz_delta += int64_t(pr.cols.size()) - int64_t(old_len);
            touched.push_back(std::move(pr));
            idx = end_idx;
        }

        const int64_t new_nnz_signed = int64_t(res_values_.size()) + nnz_delta;
        if (new_nnz_signed < 0 || uint64_t(new_nnz_signed) > hard_cap || uint64_t(new_nnz_signed) > UINT32_MAX) {
            return false;
        }

        if (new_nnz_signed == 0) {
            res_row_ptr_.clear();
            res_col_idx_.clear();
            res_values_.clear();
            return true;
        }

        if (!structural_change && has_res) {
            for (const auto& pr : touched) {
                const uint32_t r_begin = res_row_ptr_[pr.row];
                std::copy(pr.vals.begin(), pr.vals.end(), res_values_.begin() + r_begin);
            }
            return true;
        }

        const size_t new_nnz = size_t(new_nnz_signed);
        std::vector<uint32_t> new_rp(size_t(rows_) + 1, 0);
        std::vector<uint32_t> new_ci;
        std::vector<int16_t> new_rv;
        new_ci.reserve(new_nnz);
        new_rv.reserve(new_nnz);

        uint32_t cur_row = 0;
        for (const auto& pr : touched) {
            if (cur_row < pr.row) {
                if (has_res) {
                    const uint32_t seg_begin = res_row_ptr_[cur_row];
                    const uint32_t seg_end = res_row_ptr_[pr.row];
                    const int64_t shift = int64_t(new_ci.size()) - int64_t(seg_begin);
                    for (uint32_t r = cur_row; r < pr.row; ++r) {
                        new_rp[size_t(r) + 1] = uint32_t(int64_t(res_row_ptr_[size_t(r) + 1]) + shift);
                    }
                    new_ci.insert(new_ci.end(), res_col_idx_.begin() + seg_begin, res_col_idx_.begin() + seg_end);
                    new_rv.insert(new_rv.end(), res_values_.begin() + seg_begin, res_values_.begin() + seg_end);
                } else {
                    const uint32_t cur_nnz = uint32_t(new_ci.size());
                    for (uint32_t r = cur_row; r < pr.row; ++r) new_rp[size_t(r) + 1] = cur_nnz;
                }
            }
            new_ci.insert(new_ci.end(), pr.cols.begin(), pr.cols.end());
            new_rv.insert(new_rv.end(), pr.vals.begin(), pr.vals.end());
            new_rp[size_t(pr.row) + 1] = uint32_t(new_ci.size());
            cur_row = pr.row + 1;
        }
        if (cur_row < rows_) {
            if (has_res) {
                const uint32_t seg_begin = res_row_ptr_[cur_row];
                const uint32_t seg_end = res_row_ptr_[rows_];
                const int64_t shift = int64_t(new_ci.size()) - int64_t(seg_begin);
                for (uint32_t r = cur_row; r < rows_; ++r) {
                    new_rp[size_t(r) + 1] = uint32_t(int64_t(res_row_ptr_[size_t(r) + 1]) + shift);
                }
                new_ci.insert(new_ci.end(), res_col_idx_.begin() + seg_begin, res_col_idx_.begin() + seg_end);
                new_rv.insert(new_rv.end(), res_values_.begin() + seg_begin, res_values_.begin() + seg_end);
            } else {
                const uint32_t cur_nnz = uint32_t(new_ci.size());
                for (uint32_t r = cur_row; r < rows_; ++r) new_rp[size_t(r) + 1] = cur_nnz;
            }
        }

        res_row_ptr_ = std::move(new_rp);
        res_col_idx_ = std::move(new_ci);
        res_values_ = std::move(new_rv);
        return true;
    }

    // Build an exact rank-1 constant matrix plus sparse residual (used when a
    // Constant byte-plane receives a small localized mutation).
    static bool make_constant_plus_sparse(uint32_t rows, uint32_t cols, int8_t const_val,
                                          const std::vector<PatchEntry>& diffs,
                                          size_t max_residual_nnz, ExactLowRankMatrix& out) {
        if (!rows || !cols) return false;
        const uint64_t av = uint64_t(const_val < 0 ? -int32_t(const_val) : int32_t(const_val));
        if (!struct_detail::check_lowrank_overflow_safe(1, cols, 1, std::max<uint64_t>(1, av))) {
            return false;
        }
        ExactLowRankMatrix cand;
        cand.rows_ = rows;
        cand.cols_ = cols;
        cand.rank_ = 1;
        cand.denominator_ = 1;
        cand.u_.assign(rows, 1);
        cand.v_.assign(cols, int16_t(const_val));
        cand.update_element_widths();
        if (!cand.try_patch_entries(diffs, max_residual_nnz)) return false;
        out = std::move(cand);
        return true;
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
        // Overflow-free in int64_t because check_lowrank_overflow_safe passed above.
        if (out.denominator_ > 1) {
            const int64_t denom = out.denominator_;
            for (uint32_t i = 0; i < out.rows_; ++i) {
                const int32_t* ui = out.u_.data() + size_t(i) * out.rank_;
                for (uint32_t j = 0; j < out.cols_; ++j) {
                    const int16_t* vj = out.v_.data() + size_t(j) * out.rank_;
                    int64_t prod = 0;
                    for (uint32_t t = 0; t < out.rank_; ++t) prod += int64_t(ui[t]) * int64_t(vj[t]);
                    if ((prod % denom) != 0) {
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

} // namespace nse
