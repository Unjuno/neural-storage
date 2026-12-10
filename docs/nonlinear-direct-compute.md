# Exact Nonlinear Algebraic-Interval Direct Compute and Zero-Materialization Dispatch (Phase C.3 / C.4 / C.6)

## 1. Problem Statement and Bottleneck Analysis

In `Unjuno/neural-storage` (`main` at `4183d82`), `compile_bit_program` (`include/nse/bit_program.h`) classifies each coordinate threshold head $h_b(t)$ only if it is constant or depends on **at most one** low address bit $k \in \{0,\dots,11\}$. Any page containing even a single multi-bit nonlinear threshold head (e.g., 2-bit AND/OR, 3-bit Majority, 2D block/quadrant masks, or $K$-bit step thresholds $t \ge \tau$) fails compilation and falls back to full 4 KiB page decoding plus dense INT8 MACs.

Furthermore:
1. `PreparedMatvec` supports only single-vector matvec ($B=1$), so batched GEMM ($Y = AX$, $B > 1$) cannot amortize fallback page decodes or shared query schedules across columns of $X$.
2. `PreparedDispatch::prepare` unconditionally decodes the entire matrix into a contiguous plaintext `dense` vector and constructs a `std::map` row dictionary, even when the direct route provably beats every possible dictionary or dense route within budget. It also executes a dummy zero-vector `matvec` solely to count work units.

## 2. Scope, Compatibility, and Evidence Boundary

- **100% backward compatibility:** Existing `BitProgram` (`sizeof == 28`), `compile_bit_program`, `PreparedMatvec`, `PreparedDispatch`, wire formats v1–v5, and all 24 existing CTest targets remain unchanged.
- **CPU functional reference & analytical GPU model:** All numeric results are exact signed INT8 (scale 1, zero-point 0) with INT64 accumulation, verified against an independent dense oracle. CPU timings are measured on the host CPU; GPU speedups and HBM ratios are **explicitly hypothetical analytical simulations** (`simulate_nonlinear_gpu`), not measured CUDA kernel timings.

Implementation sources:
- [Exact nonlinear algebraic-interval compiler](../include/nse/nonlinear_program.h)
- [Nonlinear direct matvec/GEMM, analytical estimator, zero-materialization dispatch, and GPU analytical model](../include/nse/nonlinear_compute.h)
- [Exhaustive oracle and boundary test suite](../tests/test_nonlinear_compute.cpp)
- [12-dataset benchmark tool](../tools/nonlinear_bench.cpp) and [external compressor evaluation harness](../tools/phase_c_eval.py)
- [Reproducible measurement data](nonlinear-direct-results.json)

## 3. Mathematical Formulation and Proofs

### Variable Table

Storage quantities use `B` (8-bit octet); counts, indices, and integer values are dimensionless (`1`); simulated latencies use nanoseconds (`ns`).

| Symbol | Meaning | Unit | Domain / Assumptions | Type |
|---|---|---|---|---|
| $m, n$ | Matrix rows and columns | 1 | Positive `uint32_t`, $mn \le \text{SIZE\_MAX}$ | Scalar integer |
| $B$ | Batch size (columns of $X$) | 1 | Positive `uint32_t` | Scalar integer |
| $t$ | Page-local byte offset | 1 | $t \in \{0,\dots,4095\}$ | Scalar integer |
| $b$ | Output bit head index | 1 | $b \in \{0,\dots,7\}$, weight $W_b = -128$ if $b=0$ else $2^{7-b}$ | Scalar integer |
| $B_b$ | Page-folded head bias | 1 | `int32_t`, $|B_b| \le 13 \cdot 32768$ | Scalar integer |
| $w_{b,k+1}$ | Low-address weight for bit $k$ | 1 | `int16_t`, $k \in \{0,\dots,11\}$ | Scalar integer |
| $S_b^*$ | Minimal essential support of head $b$ | — | $S_b^* \subseteq \{0,\dots,11\}$, $|S_b^*| \le K_{\max}$ | Bit set |
| $R_{\text{tail}}(s)$ | Tail weight radius after top-$s$ weights | 1 | $\sum_{j=s}^{c-1} |w_{b,k_j+1}| \in [0, 393216]$ | Scalar integer |
| $T$ | Program period | 1 | Power of two in $[1, 4096]$ | Scalar integer |
| $\phi$ | Row-start phase modulo $T$ | 1 | $(rn) \bmod T \in [0, T)$ | Scalar integer |
| $S_{b,i}$ | Prefix sum of input column $b$ | 1 | $\sum_{j=0}^{i-1} X_{b,j}$, `int64_t` | Vector entry |
| $W_{\text{direct}}$ | Direct route deterministic work proxy | 1 | `uint64_t` via `dispatch_detail::direct_work` | Scalar integer |

### Theorem 1 (Exact Essential-Bit Support Reduction)

Sort the nonzero low-address weights of `PageHead` $h_b$ in descending order of $|w_{b,k_j+1}|$. If there exists $s \le K_{\max}$ such that for every assignment $z \in \{-1, +1\}^s$ of the top-$s$ bits,
$$\sigma(z) - R_{\text{tail}}(s) > 0 \quad \lor \quad \sigma(z) + R_{\text{tail}}(s) \le 0,$$
where $\sigma(z) = B_b + \sum_{j=0}^{s-1} w_{b,k_j+1} z_j$, then the remaining bits $\{k_s,\dots,k_{c-1}\}$ cannot change $h_b(t) = \mathbf{1}[B_b + \sum_{k=0}^{11} w_{b,k+1}(2\operatorname{bit}_k(t)-1) > 0]$ for any $t \in [0, 4096)$. Subsequent elimination of any bit $j$ with $tt[m] = tt[m \oplus 2^j]$ for all $m$ yields the exact minimal essential support $S_b^*$.

*Proof:* For any assignment of the tail bits, their signed contribution lies in $[-R_{\text{tail}}(s), +R_{\text{tail}}(s)]$. Thus the full score lies in $[\sigma(z)-R_{\text{tail}}(s), \sigma(z)+R_{\text{tail}}(s)]$, which never crosses the strict-positive threshold $> 0$ when either inequality holds. Dummy-bit elimination preserves the truth table identically on all $2^s$ states, hence on all $4096$ page offsets. $\square$

### Theorem 2 (Exact Hybrid Algebraic-Interval Decomposition & Fusion)

Partition the 8 heads by $|S_b^*|$:
- $|S_b^*| \le 1$ heads fold into the affine `BitProgram` $f_{\text{aff}}(t) = a + \sum_{k=0}^{11} c_k \operatorname{bit}_k(t)$.
- $|S_b^*| \ge 2$ nonlinear heads are converted over their minimal period $T_b = 2^{\max(S_b^*)+1}$ (at block granularity $2^{\min(S_b^*)}$) into disjoint maximal ON runs $\mathcal{R}_b^+$ and OFF runs $\mathcal{R}_b^-$.
  - **Complement simplification:** If $|\mathcal{R}_b^-| < |\mathcal{R}_b^+|$, rewrite $W_b h_b(t) = W_b - W_b (1 - h_b(t))$, folding $W_b$ into $a$ and retaining the shorter run list with weight $-W_b$.
  - **Common nonlinear subexpression merging:** Identical `(period, runs)` components add their weights $W_{\text{merged}} = \sum W_b$, dropping the component completely if $W_{\text{merged}} = 0$.
- **Fused piecewise-constant reduction:** If evaluating all heads jointly into nonzero constant runs $\{(s_m, e_m, v_m)\}$ over $T_{\text{all}}$ yields strictly fewer interval sums per 4096 B page than the hybrid decomposition, the compiler emits `AlgebraicProgramMode::FusedIntervals`.

### Theorem 3 (INT64 Overflow Freedom)

Because $\sum_{b=0}^7 |W_b| = 255$, each head contributes at most $|W_b|$ to $a$ and $|W_b|$ to either affine or nonlinear weights. Thus $|a| \le 255$ and the sum of absolute component/affine weights is $\le 255$. Over a row intersection of length $L$, disjoint intervals bound each prefix sum by $128 L$, giving worst-case uncancelled base magnitude $\le 510 \cdot 128 L = 65{,}280 L$, plus residual corrections $\le 255 \cdot 128 L = 32{,}640 L$. Across any `uint32_t` column count $n < 2^{32}$, total intermediate accumulation is strictly below $97{,}920 \cdot 2^{32} < 2^{49} \ll 2^{63}-1$. $\square$

### Theorem 4 (Zero-Full-Materialization Early-Exit Dispatch)

Every nonempty matrix has at least $1$ unique row, so any exact `Dictionary` route requires $W_{\text{dict}} \ge n + m$ work units, and `Dense` requires $W_{\text{dense}} = mn + m \ge n + m$. Therefore, if `PreparedNonlinearMatvec` (whose `estimate_work()` is exact without dummy execution) satisfies $B_{\text{direct}} \le B_{\max}$ and $W_{\text{direct}} < n + m$, neither `Dictionary` nor `Dense` can win under the `(work_units, working_bytes, route)` tie-break order. `ZeroMaterializationDispatch` provably skips allocating or decoding full plaintext `dense` and constructing the row-dictionary `std::map` (`peak_prepare_extra_bytes = 0`). $\square$

## 4. Empirical Evaluation (12 Diverse Datasets)

Executed on Linux x86_64 (GCC 12.2.0, `-O3` Release, 5 trials median) via `python3 tools/phase_c_eval.py ./build-rel/nse_nonlinear_bench . docs/nonlinear-direct-results.json`. Every single output across all 12 datasets ($B=1$ and $B=16$) matched the independent dense oracle with **0 mismatches**.

> **Comparator note:** `Zstd` (`zstd -3`) and `LZ4` (`lz4 -1`) are whole-stream compressors without 4 KiB random-access indexing or per-page CRCs. `Dfl4K` (`zlib` level 3) uses independent 4 KiB pages with NSE-equivalent 64 B header + 24 B/page directory.

| Dataset | Raw (B) | NSE (B) | Dfl4K (B) | Zstd (B) | LZ4 (B) | Legacy Work | NL Work | Dict Work | CPU Dense/NL ($B=1$) | CPU Dense/NL ($B=16$) | GPU Sim HBM Ratio | GPU Sim Spd ($B=1$) | ZMD Route |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `real_src_storage` | 25,344 | 25,512 | 9,691 | 7,501 | 11,171 | 50,787 | 50,787 | 25,443 | 0.74x | 0.75x | 0.99x | 0.98x | `dense` |
| `real_doc_direct` | 30,720 | 30,912 | 15,258 | 12,503 | 17,943 | 61,560 | 61,560 | 30,840 | 0.75x | 0.77x | 0.99x | 0.98x | `dense` |
| `os_page_meta` | 131,072 | **5,167** | 9,207 | 5,040 | 12,642 | 262,400 | **2,101** | 131,328 | **21.39x** | **47.80x** | **9.79x** | 1.03x | `direct` |
| `nn_weights_int8_pruned` | 131,072 | **21,040** | 22,613 | 17,054 | 27,578 | 7,125 | **7,125** | 131,584 | **6.70x** | **15.62x** | **2.58x** | 1.02x | `direct` |
| `nn_tensor_bf16_bytes` | 131,072 | 79,260 | 19,571 | 9,513 | 35,083 | 63,020 | 63,020 | 131,328 | 1.42x | 2.07x | 0.40x | 0.97x | `direct` |
| `nonlinear_2d_block` | 131,072 | **2,182** | 4,942 | 1,275 | 5,322 | 262,400 | **1,105** | 131,328 | **47.76x** | **81.21x** | **17.36x** | 1.03x | `direct` |
| `nonlinear_majority_3bit` | 131,072 | **1,169** | 3,136 | 709 | 619 | 262,400 | **792** | 1,792 | **53.93x** | **106.37x** | **24.47x** | 1.03x | `direct` |
| `nonlinear_step_5bit` | 131,072 | **1,169** | 2,208 | 140 | 559 | 262,656 | **800** | 1,280 | **42.63x** | **44.18x** | **16.03x** | 1.03x | `direct` |
| `sparse_1pct` | 131,072 | **5,326** | 7,446 | 4,175 | 7,666 | 1,887 | **1,887** | 119,808 | **14.21x** | **32.07x** | **8.59x** | 1.03x | `direct` |
| `lowrank_rank2_int8` | 131,072 | 131,477 | 8,320 | 2,212 | 2,977 | 243,732 | 243,733 | **16,640** | 0.76x | 0.82x | 0.71x | 0.93x | `dictionary` |
| `random_incompressible` | 131,072 | 131,840 | 131,904 | 131,085 | 131,091 | 262,400 | 262,400 | 131,328 | 0.77x | 0.79x | 0.99x | 0.92x | `dense` |
| `highfreq_bit0_nonlinear` | 131,072 | 1,169 | 2,304 | 25 | 546 | 262,400 | 1,025 | **768** | 48.76x | 99.86x | 26.44x | 1.03x | `dictionary` |

### Key Analytical Findings and GPU Crossover Threshold

1. **Nonlinear direct compute eliminates fallback completely** on `os_page_meta`, `nonlinear_2d_block`, `nonlinear_majority_3bit`, and `nonlinear_step_5bit`, reducing algorithmic work by **124.9x–331.3x** over legacy 1-bit `PreparedMatvec` and achieving **21.4x–53.9x** ($B=1$) and **44.2x–106.4x** ($B=16$) measured CPU speedup over dense matmul.
2. **GPU launch-latency crossover ($N^*$):** On 128 KiB matrices, although simulated HBM traffic drops by **9.8x–24.5x**, dense HBM transfer time is only $131\text{ KB} / 1555\text{ GB/s} \approx 84\text{ ns} \ll 3500\text{ ns}$ (`launch_ns`), so total simulated GPU latency is launch-bound (~1.03x). Direct compute becomes strongly GPU-speedup-positive once $N / \text{BW}_{\text{HBM}} \gg t_{\text{launch}}$ (i.e., matrices $\ge 16\text{ MiB}$, where dense HBM transfer exceeds $10\text{ }\mu\text{s}$).
3. **Honest negative/Pareto trade-off (`nn_tensor_bf16_bytes`):** Direct work drops 2.08x vs dense (CPU 1.42x–2.07x faster), but per-element residual `Correction` arrays expand `resident_bytes` to 326,548 B ($2.49\times$ raw), degrading simulated GPU HBM ratio to 0.40x. This confirms that residual-heavy pages should fall back to dense/block-compressed codecs on bandwidth-bound GPUs.

## 5. H / T / D / C / U Protocol

- **H (Falsifiable Hypothesis):**
  1. `compile_algebraic_program` compiles 0..8-bit nonlinear threshold heads with 0 mismatches across all 4096 page offsets compared against `coordinate_predict`.
  2. `PreparedNonlinearMatvec` produces bit-exact INT64 outputs for both single-vector ($B=1$) and batched GEMM ($B \in \{4, 16\}$) across all boundary shapes, mixed codecs, and INT32-overflowing sums, while `estimate_work()` matches executed `DirectStats` identically.
  3. On multi-bit nonlinear structured matrices (`os_page_meta`, `nonlinear_2d_block`, `nonlinear_majority_3bit`, `nonlinear_step_5bit`), algorithmic work decreases by $> 100\times$ relative to legacy `PreparedMatvec` and CPU runtime improves by $> 10\times$ relative to dense reference.
- **T (Minimal Verification):**
  - `nse_nonlinear_tests` (487,424 exhaustive 4096-offset checks across 200 seeded models + canonical AND/OR/Majority/5-bit step/cancellation/cost-gate cases; 8 boundary shapes × $B \in \{1,4,16\}$; mixed codecs; INT64 overflow; CRC corruption rejection; zero-materialization early-exit and tight-budget checks).
  - `nse_nonlinear_bench` + `tools/phase_c_eval.py` across all 12 datasets with external `zstd`, `lz4`, and 4 KiB DEFLATE baselines.
  - Full CI matrix: Release (`-O3`) and Debug + ASan/UBSan (`-DNSE_SANITIZE=ON`).
- **D (Decision Criteria):**
  - `PASS` iff all 26 CTest targets pass cleanly in both Release and Debug ASan/UBSan with 0 oracle mismatches, 0 sanitizer errors, and exact `estimate_work()` parity.
  - `FAIL` on any single mismatch, overflow, memory error, or backward-compatibility regression.
  - `UNCERTAIN` for physical GPU execution timings and CUDA kernel warp divergence (not executed on physical GPU hardware).
- **C (Competing Hypotheses / Failure Modes):**
  - Real source code, prose, low-rank dense products, and high-entropy random data are not captured by coordinate threshold models and must route to conventional compressors (`Zstd`/`LZ4`/block-LZ) or `Dictionary`/`Dense` (verified by `ZeroMaterializationDispatch` routing `real_src_storage`, `real_doc_direct`, `random_incompressible` to `dense` and `lowrank_rank2_int8`, `highfreq_bit0_nonlinear` to `dictionary`).
  - High-frequency low-bit nonlinear heads (e.g., `AND(bit 0, bit 1)`) generate 1,024 intervals/page and must be guarded by `enforce_cost_gate` when row reuse is low.
  - Residual-heavy pages (`nn_tensor_bf16_bytes`) inflate `resident_bytes` due to 4-byte `Correction` records, hurting HBM traffic even when CPU MACs drop.
- **U (Uncertainties & Limitations):**
  - CPU wall-clock timings are single-host 5-trial medians on a 2-vCPU Linux VM without hardware performance counters or cache-flush isolation.
  - GPU performance figures are analytical model projections sensitive to `launch_ns`, `hbm_bw_B_ns`, `l2_hit_rate`, and `warp_efficiency_direct`; no CUDA kernel for `AlgebraicProgram` has been compiled or benchmarked on physical GPU hardware yet.
