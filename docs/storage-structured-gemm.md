# StorageService Batched Structured GEMM & Version-Pinned Plan Reuse (Phase C.2 / D.3 / D.5)

## 1. Motivation & Bottleneck Identified

Prior to this change, `StorageService` only exposed single-vector `submit()` backed by the 3-route `PreparedDispatch` (`Direct`, `Dictionary`, `Dense`). Meanwhile, the 6-route `StructuredDispatch` (`SparseCSR`, `ExactLowRank`, `BytePlane`, `Direct`, `Dictionary`, `Dense`) existed as a standalone compute component whose cold preparation cost (~22–217 ms on $256 \times 256$ matrices) was not amortized by `StorageService` across repeated calls on immutable object versions.

During end-to-end integration, initial benchmarking also uncovered a **cost-model misranking bug** in `StructuredDispatch::prepare(PackedMatrix)` for batched GEMM ($K > 1$):
- `Direct::gemm` executes `PreparedMatvec::matvec` column-by-column in a scalar loop over $k \in [0, K)$, paying per-column $X$-gather ($C$), $Y$-scatter ($R$), and per-column residual index decoding (`correction_macs`) with no reuse across $K$.
- `SparseCSR::gemm` and `ExactLowRank::gemm` read each nonzero's `(col_idx, val)` **once** and reuse it across all $K$ columns in a contiguous inner loop: work scales as $\text{nnz} \cdot (K + 1) + R \cdot K$ rather than $2 \cdot \text{nnz} \cdot K + R \cdot K$.
- Before fixing this model, `Direct` was mis-selected ahead of `SparseCSR` and `BytePlane` on coordinate-encoded 98%-sparse and structured BF16/INT32 objects inside `StorageService` (0.029–0.040 ms hot vs 0.008–0.014 ms).

## 2. Mathematical Model & Cost-Proxy Refinement

For matrix $A \in \{-128,\dots,127\}^{R \times C}$ and batch input $X \in \{-128,\dots,127\}^{C \times K}$ (with $R, C, K \in \mathbb{Z}_{\ge 1}$):

| Route | Work Proxy $W(R, C, K)$ (ops) | Amortization Across $K$ |
|---|---|---|
| `Direct` | $K \cdot \bigl(W_{\text{direct}}(\text{dstats}) + N_{\text{corr}} + C + R\bigr)$ | None (column-by-column `matvec`) |
| `SparseCSR` | $\text{nnz} \cdot (K + 1) + R \cdot K$ | Index read amortized across $K$ |
| `ExactLowRank` | $(R + C) \cdot r \cdot K + \text{nnz}_{\text{res}} \cdot (K + 1) + R \cdot K$ | Contiguous factor GEMMs + $K$-amortized residual |
| `BytePlane` | $C \cdot K + \sum_{s=0}^{S-1} W_{\text{plane}, s}(R, C/S, K)$ | Per-plane $K$-amortized `Constant`/`SparseCSR`/`ExactLowRank`/`Dense` |
| `Dictionary` | $U \cdot C \cdot K + R \cdot K$ | Unique-row GEMM + scatter |
| `Dense` | $R \cdot C \cdot K + R \cdot K$ | Contiguous baseline |

### Service-Level Amortization Break-Even
Let $T_{\text{cold}}^{\text{auto}}$ and $T_{\text{hot}}^{\text{auto}}$ be the end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times (ms) for cold admission and cached reuse, and $T_{\text{cold}}^{\text{dense}}, T_{\text{hot}}^{\text{dense}}$ the corresponding Dense-forced baseline times. When $T_{\text{hot}}^{\text{dense}} > T_{\text{hot}}^{\text{auto}}$:
$$N_{\text{calls}}^* = \left\lceil \frac{\max\bigl(0,\; T_{\text{cold}}^{\text{auto}} - T_{\text{cold}}^{\text{dense}}\bigr)}{T_{\text{hot}}^{\text{dense}} - T_{\text{hot}}^{\text{auto}}} \right\rceil$$

## 3. Architecture & Lifecycle Invariants (`include/nse/storage.h`, `src/storage.cpp`)

1. **`StorageService::submit_gemm(cap, caller_asid, input, k_cols, options)`**:
   - Validates `k_cols >= 1`, `options.batch_cols >= 1`, `input.size() == cols * k_cols` (overflow-checked), and `Compute` capability right.
   - Normalizes `options.batch_cols = std::max(options.batch_cols, k_cols)` so route selection and `working_bytes()` accurately price the runtime batch size.
2. **Bounded Multi-Entry LRU Plan Cache (upgraded from single-entry in H6b)**:
   - `Control` maintains an intrusive `std::list<CacheEntry>` (MRU at front, LRU at back) holding both `PreparedDispatch` and `StructuredDispatch` plans across multiple immutable objects/options, strictly bounded by `sum(entry.charge) <= StorageOptions::max_prepared_cache_bytes`.
   - `prepared_cache_charge()` returns the total bytes across all resident entries, and `prepared_cache_entries()` returns the resident count.
   - Cache lookup prunes expired `std::weak_ptr<const Version>` entries and promotes hits to MRU in $O(1)$ via `std::list::splice`.
   - Admission evicts LRU tail entries until `plan_cache_bytes + charge <= max_prepared_cache_bytes` (or skips admission if a single entry exceeds `max_prepared_cache_bytes`).
   - Cache reuse requires: (a) live authorization (`authorize(..., Compute, true)`), (b) identical immutable `Version` pointer, (c) identical `StructuredDispatchOptions`, and (d) `runtime_working_bytes(k_cols) <= max_working_bytes`.
   - Every committed mutation (`create`, `write`, `optimize`, `grant`, `revoke`, `erase`) clears all entries; queued old-version CoW jobs complete on their pinned version without polluting the cache; failed tight-budget jobs never evict existing valid cache entries.
3. **3-Phase `ComputeJob` & `StorageScheduler` Integration**:
   - `Queued -> Prepared -> Computed -> Completed` re-checks capability authorization before every phase; mid-flight `revoke()` suppresses both `result()` and `gemm_stats()`.
   - `StorageScheduler` schedules legacy `submit()` and structured `submit_gemm()` jobs seamlessly across priorities `0..3`.

## 4. Falsifiable Research Record — H5 (Service Integration & Cost-Proxy Fix)

- **H5 (Hypothesis)**: Integrating 6-route `StructuredDispatch` + version-pinned plan caching into `StorageService::submit_gemm` (with $K$-amortized cost modeling) achieves (a) 0 bit-exact mismatches across all 6 routes and lifecycle states, (b) $\ge 1.5\times$ hot end-to-end speedup on realistic full-rank-mantissa BF16 and $\ge 10\times$ on structured BF16/INT32/LoRA/pruned matrices at $K=16$, (c) 100% cache hit rate on immutable versions, and (d) 0 budget/authorization/CoW violations.
- **T5 (Minimal Verification)**:
  - Unit & lifecycle suite: `nse_storage_structured_tests` + all 25 existing CTest suites in Release (`26/26 PASS`) and Debug+ASan/UBSan (`5/5` storage/structured/dispatch/journal suites PASS, 0 warnings under `-Wall -Wextra -Wpedantic`).
  - End-to-end CPU benchmark: `./build-rel/nse_storage_structured_bench --k 16 --iters 100 --json` on 6 held-out $256 \times 256$ datasets (distinct RNG seeds `7000..7005`).
- **D5 (Decision)**: **PASS** (all correctness, lifecycle, sanitizer, and hot-speedup criteria met; H5 baseline recorded in the H6 comparison table below).

## 5. Falsifiable Research Record — H6 (Fast Cold-Prepare Pruning + Multi-Entry LRU Cache)

### 5.1 Bottlenecks Targeted (from U5)
1. **Cold-prepare latency (140–217 ms on $256 \times 256$)** inflated break-even $N^*$ to 575–857 calls:
   - `ExactLowRankMatrix::try_rpca_skeleton` ran full rank $1 \dots 8$ masked-ALS even on $>90\%$ sparse matrices (where 75th-percentile residual is degenerately 0 and `SparseCSR` strictly dominates), and kept scanning higher ranks even after finding a low-rank decomposition with $\le 3\%$ outliers.
   - `ExactLowRankMatrix::try_encode` still invoked `try_rpca_skeleton` even when `try_exact_skeleton` already found an exact 0-residual factorization.
   - `BytePlaneMatrix::try_encode` invoked `ExactLowRankMatrix::try_encode` on every byte plane even when the plane's current best work (e.g., `Constant` or `SparseCSR`) was already $\le$ the mathematical lower bound for any rank $\ge 1$ factorization:
     $$W_{\text{LR,min}}(R, C_p, K) = (R + C_p) \cdot 1 \cdot K + R \cdot K$$
2. **Single-entry cache thrashing**: In multi-layer inference (`submit_gemm` interleaved across $L > 1$ distinct immutable objects), a 1-entry cache suffered 0% hit rate and re-ran cold preparation on every single call.

### 5.2 Hypotheses & Decisions (H6a / H6b)
- **H6a (Fast Cold-Prepare Structural Pruning)**:
  - *Hypothesis*: Adding the exact branch-and-bound plane lower bound (`BytePlaneMatrix`), exact-0-residual shortcut, $>90\%$ sparsity RPCA guard, and $\le 3\%$ residual early-exit (`ExactLowRankMatrix`) reduces cold prepare time by $\ge 5\times$ on `nn_pruned_98_heldout`, `int32_structured_heldout`, and `bf16_structured_heldout` with zero change in selected route, cache bytes, or bit-exact `int64_t` output.
  - *Decision (D6a)*: **PASS on sparse workloads (30.4×–46.1× speedup; $N^*$ reduced from 596–857 to 9 calls); PARTIAL on dense low-rank workloads (1.80×–2.52× speedup; $N^*$ reduced from 575–710 to 268–328 calls)**, with **0** route/size/parity regressions across all 6 held-out datasets and all 26 CTest suites.
- **H6b (Bounded Multi-Entry LRU Plan Cache)**:
  - *Hypothesis*: Replacing the single-entry slot in `StorageService` with an $O(1)$-touch bounded LRU cache (`sum(charge) <= max_prepared_cache_bytes`) achieves 396/396 (100%) hot hits and $\ge 50\times$ total wall-time speedup over a single-slot-sized budget on a 4-layer × 100-step (400-call) interleaved $256 \times 256$ workload at $K=16$, with strict budget enforcement and exact CoW/revocation/eviction semantics.
  - *Decision (D6b)*: **PASS** (**396/396** hot hits vs 0/396; **85.35×** total wall-time speedup vs single-slot thrashing; **118.78 ms** vs **10,137.73 ms**; 4 resident entries = 219,067 B $\le$ budget; exact 2-entry LRU eviction verified in `nse_storage_structured_tests` under Release and Debug+ASan/UBSan).

### 5.3 Measured CPU Results: Before (H5) vs After (H6) (`docs/storage-structured-eval.json`, Release, $K=16$, 100 hot calls)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times. They are **not** physical GPU measurements.

| Held-Out Dataset ($256 \times 256$) | Route (Unchanged) | Cache (B) | H5 Cold (ms) | H6 Cold (ms) | Cold Speedup | H6 Hot (ms) | Hot Spd vs Dense | H5 $N^*$ | H6 $N^*$ | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense_mantissa_heldout` | `BytePlane` | 72,144 | 22.334 | 23.437 | 0.95× | 0.1393 | **1.78×** | 161 | 188 | 100/100 |
| `bf16_structured_heldout` | `ExactLowRank` | 51,904 | 181.475 | 72.127 | **2.52×** | 0.0137 | **19.64×** | 710 | **268** | 100/100 |
| `int32_structured_heldout` | `SparseCSR` | 50,412 | 144.917 | 4.763 | **30.42×** | 0.0136 | **18.74×** | 596 | **9** | 100/100 |
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 46,086 | 139.955 | 77.713 | **1.80×** | 0.0219 | **11.62×** | 575 | **328** | 100/100 |
| `nn_pruned_98_heldout` | `SparseCSR` | 44,607 | 217.146 | 4.713 | **46.08×** | 0.0084 | **30.34×** | 857 | **9** | 100/100 |
| `random_incompressible_neg` | `Dense` | 102,640 | 21.297 | 21.950 | 0.97× | 0.2554 | 1.00× | N/A | N/A | 100/100 |

### 5.4 Measured 4-Layer Interleaved Inference (4 distinct $256 \times 256$ layers × 100 steps = 400 calls, $K=16$)

Layers: `bf16_dense_mantissa_heldout` (`BytePlane`), `bf16_structured_heldout` (`ExactLowRank`), `int32_structured_heldout` (`SparseCSR`), `nn_pruned_98_heldout` (`SparseCSR`).

| Configuration | Cache Entries | Cache Charge (B) | Hot Hits (/396) | Total Wall Time (ms) | Speedup vs Single-Slot |
|---|---:|---:|---:|---:|---:|
| **Multi-entry LRU (16 MiB budget)** | **4** | 219,067 | **396 / 396** | **118.78** | **85.35×** |
| Single-slot budget (73,168 B, thrashing) | $\le 1$ | $\le 73,168$ | 0 / 396 | 10,137.73 | 1.00× |
| Dense-only baseline (4 cached Dense plans) | 4 | — | — | 119.77 | — |

At 100 steps, multi-entry LRU already breaks even with Dense-only (**118.78 ms** vs **119.77 ms**, **1.01×** including all 4 cold prepares) because each hot 4-layer step takes only ~0.175 ms vs ~1.020 ms for Dense (**5.8×** faster per hot step).

### 5.5 Counter-Hypotheses & Remaining Uncertainties (C6 / U6)
- **C6 (Where H6 Does Not Improve)**:
  - **Dense low-rank cold prepare** (`bf16_structured_heldout` at 72.1 ms, `nn_lora_r4_out3_heldout` at 77.7 ms) still runs full-matrix deterministic RPCA/masked-ALS over ranks $1 \dots r$ because both matrices have $>50\%$ nonzeros (so the $>90\%$ sparsity guard does not fire).
  - **Working-set larger than `max_prepared_cache_bytes`**: If $L$ active layers exceed the configured cache budget, LRU will still thrash on sequential scans.
  - **Frequent writes**: Any committed `write()` clears the plan cache to preserve strict version/authorization atomicity; per-object selective invalidation (only evicting entries matching the mutated handle/ASID) is a clean future refinement.
- **U6 (Uncertainties & Next Bottlenecks)**:
  - Subsampled / randomized row-column sketching for RPCA skeleton discovery could cut dense low-rank cold prepare from ~75 ms down to <10 ms.
  - Selective per-handle cache invalidation on `write()` / `erase()` would allow mutating one object without evicting cached plans for unrelated immutable objects.
  - Physical GPU execution and GPU-Native OS shared-memory ring integration remain unverified without hardware.

## 6. Falsifiable Research Record — H7 (Subsampled RPCA + Per-Handle Selective Invalidation + GPU Roofline Sensitivity)

### 6.1 Bottlenecks Targeted (from U6)
1. **Dense low-rank cold prepare (~72–78 ms)** remained the dominant amortization barrier ($N^* = 268\text{–}328$) because `try_rpca_skeleton` ran full $M \times N$ orthogonal iteration and 3-pass masked ALS across ranks $1\dots 8$ and allocated an $M \times N$ floating-point `L_proj` matrix.
2. **Whole-cache invalidation on `commit()`** cleared cached plans of all unrelated immutable objects whenever any single mutable object was written, created, granted, revoked, or erased.
3. **Unquantified GPU crossover & sensitivity**: Needed an explicit multi-profile analytical GPU roofline model sweeping kernel launch latency, sparse bandwidth efficiency, and batch size $K$ to establish where compressed direct GEMM beats Dense INT8 Tensor Cores and where Dense Tensor Cores dominate.

### 6.2 Hypotheses & Decisions (H7a / H7b / H7c)
- **H7a (Deterministic Subsampled RPCA + Sparse-Pivot Exact Integer Skeleton — `include/nse/exact_lowrank.h`)**:
  - *Method*: For `rows > 64 || cols > 64`, deterministically extract a strided $m_s \times n_s$ ($48 \times 48$) submatrix, run warm-started RPCA + 3-pass masked ALS strictly on $A_{\text{sub}}$, extend $U_f$ ($M \times r$) and $V_f$ ($N \times r$) against the sampled rows/columns with adaptive inlier refit, build the exact `__int128` Bareiss integer skeleton directly from the $r$ clean pivot rows and $r$ clean pivot columns (never allocating full $M \times N$ `L_proj`), and verify Theorem 1/2 in native overflow-safe `int64_t` arithmetic. Small matrices ($\le 64 \times 64$) retain the exact full-matrix path.
  - *Decision (D7a)*: **PASS** — `nn_lora_r4_out3_heldout` cold prepare dropped from `77.71 ms` (H6) / `139.96 ms` (H5) to **`7.52 ms`** (**10.33×** vs H6, **18.61×** vs H5; $N^*$: `575 -> 328 -> 26`), `bf16_structured_heldout` dropped to **`15.49 ms`** (`8.12 ms` unthrottled; $N^*$: `710 -> 268 -> 22`, **12.2×** vs H6), `bf16_dense_mantissa_heldout` dropped from `23.44 ms` to **`6.93 ms`** ($N^*$: `188 -> 33`), and `random_incompressible_neg` fallback dropped from `21.95 ms` to **`4.67 ms`** (**4.70×** faster), with **0** route/size/parity regressions across all 26 CTest suites.
- **H7b (Per-Handle Selective LRU Cache Invalidation — `src/storage.cpp`)**:
  - *Method*: Tag each `CacheEntry` with `uint64_t handle`. `create()` passes `invalidate_handle = 0` (preserving all existing cached plans); `write()`, `optimize()`, `grant()`, `revoke()`, and `erase()` invalidate **only** entries matching `cap.handle` via `Control::invalidate_handle_cache(handle)`.
  - *Decision (D7b)*: **PASS** — verified by `test_selective_handle_invalidation()` in `nse_storage_structured_tests` (Release & Debug+ASan/UBSan): mutating, granting, revoking, or erasing mutable handle `M` evicts only `M` while immutable handles `A` and `B` retain 100% cache hits (`reused_preparation() == true`) with exact dense-oracle parity.
- **H7c (Multi-Profile Hypothetical GPU Roofline & Sensitivity Sweep — `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*: Analytical GPU roofline model (**explicitly labeled `HYPOTHETICAL_GPU_SIMULATION`**, not physical GPU measurements) sweeping 324 cells across `edge_orin_class`, `datacenter_a100_class`, and `datacenter_h100_class`, `launch_us` $\times\{0.5, 1.0, 2.0\}$, `sparse_bw_eff` $\in\{0.25, 0.50, 0.75\}$, and $K \in \{1, 16, 64, 128\}$ on $256^2$–$1024^2$ matrices.
  - *Decision (D7c)*: **PASS (honest crossover characterization)** — reveals that on $\le 1024 \times 1024$ matrices (which fit in L2 on A100/H100), 2-kernel routes (`ExactLowRank`, `Dictionary`) are launch-bound (`0/324` wins vs Dense Tensor Cores) unless fused into 1 kernel or scaled to larger matrices; `Direct` scalar CUDA decode wins only `18/324` (`5.6%`, Orin $K=1$ bandwidth-bound); `SparseCSR` wins `255/324` (`78.7%`, up to `1.40×` on Orin $K=1$ and `1.26×` on A100 $K=64$); single-kernel `BytePlane` (keeping dense mantissa on Tensor Cores) maintains `324/324` (`1.01×–1.35×`).

### 6.3 Measured CPU Progression: H5 → H6 → H7 (`docs/storage-structured-eval.json`, Release, $K=16$, 100 hot calls)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times. They are **not** physical GPU measurements.

| Held-Out Dataset ($256 \times 256$) | Route | H5 Cold (ms) | H6 Cold (ms) | H7 Cold (ms) | H5→H7 Cold Speedup | H5 $N^*$ | H6 $N^*$ | H7 $N^*$ | H7 Hot Spd vs Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense_mantissa_heldout` | `BytePlane` | 22.334 | 23.437 | **6.927** | **3.22×** | 161 | 188 | **33** | 1.86× |
| `bf16_structured_heldout` | `ExactLowRank` | 181.475 | 72.127 | **15.494** | **11.71×** | 710 | 268 | **22** | 15.47× |
| `int32_structured_heldout` | `SparseCSR` | 144.917 | 4.763 | **4.639** | **31.24×** | 596 | 9 | **9** | 18.86× |
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 139.955 | 77.713 | **7.520** | **18.61×** | 575 | 328 | **26** | 12.06× |
| `nn_pruned_98_heldout` | `SparseCSR` | 217.146 | 4.713 | **4.423** | **49.10×** | 857 | 9 | **8** | 32.62× |
| `random_incompressible_neg` | `Dense` | 21.297 | 21.950 | **4.675** | **4.56×** | N/A | N/A | N/A | 1.00× |

- **4-Layer Interleaved Inference (4 layers × 100 steps = 400 calls, $K=16$, including all 4 cold prepares)**:
  - Multi-entry LRU dropped from **118.78 ms** (H6, `1.01×` vs Dense) to **`47.26 ms`** (H7, **`2.45×` faster than Dense-only `115.86 ms`**, **`48.24×` faster than single-slot thrashing `2,279.99 ms`**, **396/396** hot hits, 219,067 B cache footprint).

### 6.4 Remaining Counter-Hypotheses & Uncertainties (C7 / U7)
- **C7**: Subsampled $48 \times 48$ RPCA assumes sparse outliers are distributed broadly enough that the strided $48 \times 48$ submatrix retains full rank $r$ and clean inlier majority; adversarially concentrating outliers exclusively on the strided rows/columns can cause subsampled RPCA to miss the low-rank subspace and safely fall back to `SparseCSR`/`Dense` (preserving exactness, losing compression).
- **U7**: The H7c GPU roofline model confirms that achieving physical GPU speedups for `ExactLowRank` on $\le 1024^2$ matrices requires **1-kernel fused CUDA execution** (keeping $Z = V^T X$ in shared memory/registers) rather than 2 separate kernel launches; physical GPU validation remains tracked under Issue #1.

## 7. Falsifiable Research Record — H8 (1-Kernel Fused Shared-Memory ExactLowRank CTA + Adversarial-Outlier RPCA + Zero-Copy BytePlane GEMM)

### 7.1 Bottlenecks Targeted (from C7 / U7)
1. **2-kernel GPU launch bottleneck (`U7`)**: H7c proved that a 2-kernel `ExactLowRank` path ($Z = V^T X$ to global memory $\rightarrow$ grid sync $\rightarrow$ $Y = \frac{1}{D} U Z + R X$) achieves **0/324 (0.0%)** wins against Dense INT8 Tensor Cores on $\le 1024 \times 1024$ matrices because two launches and global $Z$ round-trips dominate execution time.
2. **Adversarial strided-grid outlier blindness (`C7`)**: H7a sampled a single strided $48 \times 48$ submatrix at offset `(0, 0)`. Adversarially placing corruptions on every primary strided row or column broke primary subspace recovery, forcing a lossless fallback to `Dense` and sacrificing compression.
3. **BytePlane hot-GEMM scratch allocation & scalar widening overhead**: `BytePlaneMatrix::gemm` unconditionally allocated `x_plane` and `col_sum` heap vectors on every call (even for `Constant` planes) and accumulated `Dense` planes in scalar `int64_t` loops rather than overflow-safe `int32_t` tiled accumulators.

### 7.2 Hypotheses & Decisions (H8a / H8b / H8c)
- **H8a (1-Kernel Fused Shared-Memory `ExactLowRank` CTA + Experimental CUDA Kernel + Updated Roofline — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Architecture & Invariants*: Grid `(ceil(K / 64), ceil(M / 64))`, 256 threads/CTA (`TILE_M = 64`, `TILE_K = 64`, $r \le 8$). Each CTA reads the flat POD `StructuredBlobHeader` directly (zero host-side deserialization), cooperatively computes $Z_{\text{smem}} = V^T X_{\text{tile}} \in \mathbb{Z}^{r \times 64}$ inside **$4,096\text{ B}$** of static CTA shared memory (`int64_t z_smem[8][64]`), synchronizes once within the CTA (`__syncthreads()`), and fuses $Y_{\text{tile}} = \frac{1}{D} U_{\text{tile}} Z_{\text{smem}} + R_{\text{tile}} X_{\text{tile}}$ into a single kernel launch (`kernel_launches = 1`, `inter_kernel_syncs = 0`, `global_z_bytes = 0`). Supports all packed factor widths ($u \in \{1,2,4\}$ B, $v \in \{1,2\}$ B, `col_idx` $\in \{u16, u32\}$) and exact rational denominators $D \ge 1$.
  - *Decision (D8a)*: **PASS (CPU bit-exact CTA simulation & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` passes **bit-exact** `int64_t` parity against both `ExactLowRankMatrix::gemm` and an independent naive dense oracle across shapes `(67x71, 130x97, 256x256)`, ranks $r \in \{1,2,4,8\}$, batch widths $K \in \{1,7,16,33,64,100\}$, $D \in \{1, 3, 100000\}$, all packed width combinations, signed extremes (`-128`/`127`), and 13 corruption/rejection cases under both Release and Debug+ASan/UBSan.
    - In the 324-cell **`HYPOTHETICAL_GPU_SIMULATION`** roofline sweep (`tools/gpu_roofline_sensitivity.py`), `ExactLowRank_Fused1K` beats 2-kernel `ExactLowRank` in **324/324 (100.0%)** cells (**1.18×–2.43×**, median **2.33×**) and raises the win rate vs Dense INT8 Tensor Cores from **0/324 (0.0%)** to **288/324 (88.9%)** (e.g., on $1024 \times 1024$ nominal: Orin $K=1$ `0.55x -> 1.23x`, A100 $K=64$ `0.56x -> 1.23x`, H100 $K=64$ `0.49x -> 1.11x`).
    - *Explicit Hardware Boundary*: `src/structured_cuda.cu` is an **experimental prototype** gated under `NSE_ENABLE_CUDA` and has **not** been compiled with `nvcc` or executed on physical GPU hardware (tracked under Issue #1).
- **H8b (Adversarial-Outlier-Resilient Multi-Offset Subsampled RPCA — `include/nse/exact_lowrank.h`)**:
  - *Method*: Adds a fast half-stride shifted-grid probe `(stride_r / 2, stride_c / 2)` invoked **only** when the primary grid `(0, 0)` fails or leaves $>10\%$ residual entries, plus a strict inlier-support guard preventing outlier-contaminated submatrices from corrupting the basis. On incompressible random matrices where the primary grid exits immediately on `iter == 0`, the shifted probe is gated by a lightweight variance/rank check to avoid doubling cold-prepare overhead.
  - *Decision (D8b)*: **PASS** — `test_adversarial_grid_outliers_h8b()` verifies exact rank-4 recovery (`nnz_residual > 0`, exact `int64_t` GEMM parity, `< 30%` of raw size) even when **100%** of primary strided rows and columns are adversarially corrupted, while `random_incompressible_neg` cold-prepare stays flat (`5.007 ms` vs H7 `4.675 ms`).
- **H8c (Zero-Copy Constant-Plane & `int32_t`-Tiled Dense `BytePlane` Hot GEMM — `include/nse/byte_plane.h`)**:
  - *Method*: Lazily computes `x_plane` only when a `Sparse` or `Dense` plane actually needs it; evaluates `Constant` planes using a stack-buffered column-sum accumulator with zero heap allocation; tiles `Dense` planes across blocks of $\le 65,536$ elements using `int32_t` stack accumulators (mathematically overflow-free since $65,536 \times 128 \times 128 = 2^{30} < 2^{31}-1$) before widening to `int64_t`; reports exact reduced `scratch_bytes()`.
  - *Decision (D8c)*: **PASS** — `bf16_dense_mantissa_heldout` hot CPU GEMM drops from `0.1391 ms` (H7) to **`0.0769 ms`** (**1.81× faster hot BytePlane GEMM**, **`3.55×` vs Dense**, $N^*$ `33 -> 20`, `CacheB` `72,144 -> 72,016 B`); `test_byte_plane_zero_copy_constant_multi_k_h8c()` verifies exact `int64_t` parity across $K \in \{1, 7, 16, 33\}$ and extreme signed inputs (`-128`/`127`).

### 7.3 Measured CPU Progression: H7 → H8 (`docs/storage-structured-eval.json`, Release, $K=16$, 100 hot calls)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times recorded verbatim in `docs/storage-structured-eval.json`. They are **not** physical GPU measurements.

| Held-Out Dataset ($256 \times 256$) | Route | Cache (B) | H8 Cold (ms) | H8 Hot (ms) | Dense Hot (ms) | H8 Hot Spd vs Dense | H8 $N^*$ | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense_mantissa_heldout` | `BytePlane` | 72,016 | 7.075 | **0.0769** | 0.2728 | **3.55×** | **20** | 100/100 |
| `bf16_structured_heldout` | `ExactLowRank` | 51,904 | 7.423 | **0.0131** | 0.2772 | **21.09×** | **18** | 100/100 |
| `int32_structured_heldout` | `SparseCSR` | 50,412 | 4.836 | **0.0138** | 0.2579 | **18.64×** | **9** | 100/100 |
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 46,086 | 7.508 | **0.0218** | 0.4506 | **20.63×** | **14** | 100/100 |
| `nn_pruned_98_heldout` | `SparseCSR` | 44,607 | 6.565 | **0.0078** | 0.2626 | **33.65×** | **15** | 100/100 |
| `random_incompressible_neg` | `Dense` | 102,640 | 5.007 | 0.2618 | 0.2681 | 1.02× | N/A | 100/100 |

- **4-Layer Interleaved Inference (4 layers × 100 steps = 400 calls, $K=16$, including all 4 cold prepares)**:
  - Multi-entry LRU (`4 entries, 218,939 B`): **`33.684 ms`** (`396/396` hot hits) — **`4.21×` faster than Dense-only (`141.929 ms`)** and **`69.39×` faster than single-slot thrashing (`2,337.346 ms`)**.

### 7.4 Remaining Counter-Hypotheses & Uncertainties (C8 / U8)
- **C8 (CTA-replication bandwidth crossover on `ExactLowRank_Fused1K`)**: Because each M-tile CTA redundantly reads $V$ and $X_{\text{tile}}$ to compute $Z_{\text{smem}}$ locally without global synchronization, when $K \ge 128$ on bandwidth-constrained edge profiles (`edge_orin_class`, $1024 \times 1024$), `ExactLowRank_Fused1K` crosses below Dense Tensor Cores (`0.90×`), whereas `BytePlane` (`1.12×`) remains faster. At large $K$ on large matrices, a hybrid heuristic choosing between 1-kernel fused (small/medium $K$) and 2-kernel or Tensor-Core fallback (large $K$) is warranted.
- **U8**: Physical CUDA compilation (`nvcc`), warp-level occupancy, shared-memory bank-conflict profiling, and hardware timing parity for `src/structured_cuda.cu` remain unverified until GPU CI or hardware access is available (Issue #1).

## 8. Falsifiable Research Record — H9 (Incremental Sparse-Delta Plan Patching + Persistent-CTA Z-Reuse 1-Kernel ExactLowRank)

### 8.1 Bottlenecks Targeted (from C6 / C8 / U8)
1. **Post-write cold re-prepare cliff (`C6`)**: Previously, calling `StorageService::write()` to update even 0.5% of entries in a cached `ExactLowRank` or `SparseCSR` object evicted its cached plan and forced a full cold re-prepare (`4.5–8.5 ms` on $256 \times 256$) on the next `submit_gemm`.
2. **CTA-replication bandwidth crossover on `ExactLowRank_Fused1K` (`C8`)**: In H8a, launching `grid_y = ceil(M / 64)` CTAs replicated $Z_{\text{smem}} = V^T X_{\text{tile}}$ across all 16 M-tiles at $1024 \times 1024$, pushing `edge_orin_class` ($K=128$) below Dense Tensor Cores (`0.90×`).

### 8.2 Hypotheses & Decisions (H9a / H9b)
- **H9a (O(nnz) Incremental Sparse-Delta Plan Patching — `include/nse/sparse_csr.h`, `include/nse/exact_lowrank.h`, `include/nse/structured_compute.h`, `include/nse/storage.h`, `src/storage.cpp`, `tests/test_storage_structured.cpp`)**:
  - *Method*: For `SparseCSR` ($A = S$) and `ExactLowRank` ($A = \frac{1}{D} U V^T + R$), sparse mutations $\Delta A = A_{\text{new}} - A_{\text{old}}$ ($|\Delta| \le \max(64, MN/16)$, i.e. $\le 6.25\%$) are algebraically additive: `ExactLowRank` freezes $(U, V, D)$ and merges $\Delta A$ into the `int16_t` sparse residual CSR $R' = R + \Delta A$ in $O(\text{nnz}(R) + |\Delta|)$ time; `SparseCSR` merges $S' = S + \Delta A$ in $O(\text{nnz}(S) + |\Delta|)$ time. `StorageService::write()` builds an immutable patched `std::shared_ptr<const StructuredDispatch>` bound to `new_ver` **without mutating `old_ver`** (preserving strict CoW isolation for pinned queued/prepared jobs), enforces `max_working_bytes` and `max_prepared_cache_bytes`, and tracks patches via `incremental_plan_patches()`. Dense overwrites ($>6.25\%$) or residual growth past the Pareto cap fall back cleanly to normal invalidation + cold re-prepare.
  - *Decision (D9a)*: **PASS** — `test_h9a_sparse_delta_primitives()` and `test_h9a_incremental_plan_patching_lifecycle()` pass under Release (`27/27` CTest) and Debug+ASan/UBSan (`6/6` targeted CTest, 0 findings). On 4 periodic 0.5% sparse writes (328 mutated entries/write, $K=16$, `CPU_MEASURED_SERVICE_END_TO_END`):
    - `nn_lora_r4_out3_heldout` (`ExactLowRank`): `4/4` incremental patches, `4/4` immediate post-write cache hits, post-write `submit_gemm` latency **`0.0307 ms`** vs cold re-prepare **`8.4585 ms`** (**`275.4×`** faster) and vs Dense **`1.4850 ms`** (**`48.4×`** faster), with 0 bit-exact mismatches.
    - `nn_pruned_98_heldout` (`SparseCSR`): `4/4` incremental patches, `4/4` immediate post-write cache hits, post-write `submit_gemm` latency **`0.0234 ms`** vs cold re-prepare **`4.4926 ms`** (**`192.2×`** faster) and vs Dense **`2.9004 ms`** (**`124.1×`** faster), with 0 bit-exact mismatches.
- **H9b (Persistent-CTA Z-Reuse 1-Kernel `ExactLowRank` + Experimental CUDA Prototype + 324-Cell Roofline — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*: Adds `FusedCtaLaunchConfig { m_tiles_per_cta }`, closed-form SM-aware selector `select_fused_lowrank_m_tiles_per_cta(rows, k_cols, sm_count)`, and `fused_exact_lowrank_gemm_cta_persistent(...)` (plus matching experimental CUDA kernel `launch_fused_exact_lowrank_persistent_gemm_cuda`). Each CTA computes `z_smem[8][64]` (**4 KiB SMEM**) **once**, synchronizes **once**, and streams through `m_tiles_per_cta` row tiles of $U$ and $R$ reusing `z_smem` (`global_z_bytes = 0`, `kernel_launches = 1`, `inter_kernel_syncs = 0`).
  - *Decision (D9b)*: **PASS (CPU bit-exact CTA verification & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` (8 suites, Release & Debug+ASan/UBSan) verifies bit-exact `int64_t` parity across `m_tiles_per_cta` $\in \{1,2,4,8,16\}$, non-multiple shapes, ranks $\{1,4,8\}$, $D \in \{1,3\}$, signed extremes, and strict monotonic decrease of `z_projections_computed` (`32 -> 16 -> 8 -> 4 -> 2` on `1024x64, K=100`).
    - In the 324-cell **`HYPOTHETICAL_GPU_SIMULATION`** sweep (`tools/gpu_roofline_sensitivity.py`), `ExactLowRank_Fused1K_Persistent` resolves the H8a `C8` crossover (`edge_orin_class` $1024 \times 1024, K=128$: `0.90x -> 1.22x` vs Dense, `1.35x` vs Fused1K), beats or ties `Fused1K` in **324/324 (100%)** cells (243 wins, 81 ties, 0 regressions, up to `1.62x`), beats 2-kernel in **324/324 (100%)** cells (`1.92x–2.43x`, median `2.36x`), and lifts Dense Tensor-Core win rate from **0/324 (0.0%)** (2K) $\rightarrow$ **288/324 (88.9%)** (H8a Fused1K) $\rightarrow$ **321/324 (99.1%)** (H9b Persistent).

### 8.3 Measured CPU Results — H9a Incremental Sparse-Delta Plan Patching (`docs/storage-structured-eval.json`, Release, $K=16$)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times recorded verbatim in `docs/storage-structured-eval.json`. They are **not** physical GPU measurements.

| Dataset ($256 \times 256$, 4 × 0.5% sparse writes) | Route | Patches | Post-Write Hits | Patched GEMM (ms) | Cold Re-Prepare (ms) | Dense GEMM (ms) | Speedup vs Cold | Speedup vs Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 4/4 | 4/4 | **0.0307** | 8.4585 | 1.4850 | **275.4×** | **48.4×** |
| `nn_pruned_98_heldout` | `SparseCSR` | 4/4 | 4/4 | **0.0234** | 4.4926 | 2.9004 | **192.2×** | **124.1×** |

- **4-Layer Interleaved Read-Only LRU (`docs/storage-structured-eval.json`, 400 calls, $K=16$, incl. cold)**: `396/396` hot hits, `35.958 ms` total (**`3.23×`** faster than Dense-only `116.321 ms`, **`63.41×`** faster than single-slot thrashing `2,280.270 ms`, `218,939 B`).

### 8.4 Remaining Counter-Hypotheses & Uncertainties (C9 / U9)
- **C9**: Under sustained cumulative sparse mutations to an `ExactLowRank` object, $R'$ eventually grows until $\text{nnz}(R') > MN / 6$ (or `patched_work >= dense_work`), at which point incremental patching automatically falls back to full cold re-prepare (re-factorizing $(U, V, D)$ to re-absorb the drift). In the 324-cell `HYPOTHETICAL_GPU_SIMULATION`, the 3 remaining losses of `ExactLowRank_Fused1K_Persistent` vs Dense (`0.997x–0.999x`) occur on small `256x256` matrices at $K=128$ under pessimistic `sparse_bw_eff = 0.25`.
- **U9**: Physical CUDA compilation (`nvcc`), warp-level occupancy, shared-memory bank-conflict profiling, and hardware timing parity for both `gemm_exact_lowrank_fused1k_kernel` and `gemm_exact_lowrank_fused1k_persistent_kernel` in `src/structured_cuda.cu` remain unverified until GPU CI or hardware access is available (Issue #1).

## 9. Falsifiable Research Record — H10 (Online Low-Rank Algebraic Append/Merge + Fused 1-Kernel BytePlane CTA & 324-Cell Hybrid Dispatcher)

### 9.1 Bottlenecks Targeted (from C9 / U9)
1. **100%-dense LoRA / low-rank weight updates bypassing H9a sparse-delta patching**: In H9a, sparse-delta patching triggers only when $|\Delta| \le \max(64, MN/16)$ (6.25%). A rank-1 or rank-$r$ LoRA update $\Delta W = \Delta U \Delta V^T$ mutates up to 100% of matrix entries, forcing eviction and a full `~11–13 ms` cold RPCA re-prepare on every step.
2. **Missing 1-kernel fused CTA model for `BytePlane` and residual 3/324 `edge_orin_class` roofline losses**: While H9b lifted `ExactLowRank_Fused1K_Persistent` to `321/324 (99.1%)`, `BytePlane` lacked a fused shared-memory unpack CTA simulator/CUDA prototype, and 3 small-matrix `edge_orin_class` (`256x256, K=128, sparse_bw_eff=0.25`) cells remained `0.997x–0.999x` below Dense Tensor Cores.

### 9.2 Hypotheses & Decisions (H10a / H10b)
- **H10a (Online Low-Rank Algebraic Append, Collinear Factor Merging & Automatic Low-Rank Delta Detection — `include/nse/exact_lowrank.h`, `include/nse/structured_compute.h`, `include/nse/storage.h`, `src/storage.cpp`, `tests/test_storage_structured.cpp`)**:
  - *Method*:
    - `patch_exact_lowrank_factors(...)` algebraically appends exact integer low-rank updates $(\Delta U, \Delta V)$ to $W = \frac{1}{D} U V^T + R$ in $O((M+N)\Delta r)$ time without touching $R$ or mutating the prior CoW version. When `enable_collinear_merge` is enabled, incoming rank-1 factors matching $\pm u_j$ or $\pm v_j$ of an existing column merge in place (keeping rank constant across repeated LoRA steps on a shared subspace and dropping cancelled zero columns), with strict overflow checks and Theorem 2 `int64_t` safety verification.
    - `StorageService::write_lowrank_delta(...)` validates strict `int8_t` `[-128, 127]` bounds via `__int128` accumulation, commits a new CoW version, and patches cached `ExactLowRank` plans in place.
    - `try_patch_exact_lowrank_dense_delta(...)` runs automatically inside `StructuredDispatch::try_patch_sparse_delta(...)` whenever a plain `StorageService::write()` exceeds the sparse-delta budget: it uses deterministic rank-1 consensus peeling (with integer-mode outlier rejection) + exact Bareiss skeleton fallback to decompose $\Delta W = \Delta U \Delta V^T + \Delta R_{\text{sparse}}$, merges $(\Delta U, \Delta V)$ and $\Delta R_{\text{sparse}}$, and guards output with a full `reconstruct() == new_w` bit-exact check.
  - *Decision (D10a)*: **PASS** — Release (`27/27` CTest, 0 warnings in modified files) and Debug+ASan/UBSan (`6/6` targeted CTest, 0 sanitizer findings). On 4 consecutive **100%-mutated** (`65,536/65,536` entries/step) rank-1 LoRA updates ($256 \times 256, K=16$, `CPU_MEASURED_SERVICE_END_TO_END`, 0 bit-exact mismatches):
    - `nn_lora_r4_mutable [write_lowrank_delta]`: `4/4` factor patches, `3` collinear merges (constant rank across steps 2–4), `4/4` post-write cache hits, **`0.0290 ms`** vs cold re-prepare **`11.5268 ms`** (**`397.9×`** faster) and vs Dense **`3.0677 ms`** (**`105.9×`** faster).
    - `nn_lora_r4_mutable [plain_write_auto_lowrank]` (rank-1 + 32 sparse outlier perturbations via plain `write()`): `4/4` auto low-rank patches, `1` collinear merge, `4/4` post-write cache hits, **`0.0354 ms`** vs cold re-prepare **`12.9033 ms`** (**`364.9×`** faster) and vs Dense **`1.5608 ms`** (**`44.1×`** faster).
- **H10b (Fused 1-Kernel `BytePlane` Shared-Memory Unpack-GEMM CTA + Experimental CUDA Kernel + 324-Cell Hybrid Auto-Dispatcher — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*: Adds `BytePlaneDeviceView`, `FusedBytePlaneCtaConfig`, `FusedBytePlaneCtaStats`, SM-aware `select_fused_byteplane_m_tiles_per_cta`, CPU CTA simulator `fused_byteplane_cta_gemm_cpu_sim` (supporting all 4 `BytePlaneCodec` modes with zero global decompression writes and constant-plane SMEM column-sum skipping), and experimental CUDA prototype `fused_byteplane_gemm_kernel` / `launch_fused_byteplane_gemm_cuda` (gated under `NSE_ENABLE_CUDA`, uncompiled/unverified on physical GPU hardware per Issue #1). Extends `tools/gpu_roofline_sensitivity.py` with `BytePlane_Fused1K` and a closed-form analytical `Hybrid_Fused1K_Auto` dispatcher over `ExactLowRank_Fused1K_Persistent`, `BytePlane_Fused1K`, `SparseCSR`, and `Dense` fallback.
  - *Decision (D10b)*: **PASS (CPU bit-exact CTA verification & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` passes bit-exact parity across mixed `Constant`+`Dense`, all-constant, all-dense, stride-4 mixed (`Dense`+`SparseCSR`+`ExactLowRank`+`Constant`), non-divisible edge shapes (`M=73, N=114/116, K=19`), and `m_tiles_per_cta` $\in \{1,2,4\}$, verifying `skipped_constant_planes > 0`, `global_bytes_written == M * K * sizeof(int64_t)`, and reduced global reads (`10,240 B < 16,384 B`).
    - In the 324-cell **`HYPOTHETICAL_GPU_SIMULATION`** sweep: `BytePlane_Fused1K` wins **`297/324 (91.7%)`** vs Dense; `Hybrid_Fused1K_Auto` achieves **`324/324 (100.0%)`** non-regressing cells vs Dense (**`321/324 (99.1%)`** strict wins, `3/324` exact ties via automatic `Dense` fallback on the `edge_orin_class` `256x256, K=128, sparse_bw_eff=0.25` cells, speedup `1.00×–1.52×`, median `1.04×`; route selections: `ExactLowRank_Fused1K_Persistent` 294, `SparseCSR` 21, `BytePlane_Fused1K` 6, `Dense` 3).

### 9.3 Measured CPU Results — H10a Online Low-Rank Updates (`docs/storage-structured-eval.json`, Release, $K=16$)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times recorded verbatim in `docs/storage-structured-eval.json`. They are **not** physical GPU measurements.

| Dataset ($256 \times 256$, 4 × 100%-mutated rank-1 steps) | Mode | Patches | Collinear Merges | Post-Write Hits | Patched GEMM (ms) | Cold Re-Prepare (ms) | Dense GEMM (ms) | Speedup vs Cold | Speedup vs Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_lora_r4_mutable` | `write_lowrank_delta` | 4/4 | 3 | 4/4 | **0.0290** | 11.5268 | 3.0677 | **397.9×** | **105.9×** |
| `nn_lora_r4_mutable` | `plain_write_auto_lowrank` | 4/4 | 1 | 4/4 | **0.0354** | 12.9033 | 1.5608 | **364.9×** | **44.1×** |

### 9.4 Remaining Counter-Hypotheses & Uncertainties (C10 / U10)
- **C10**: Non-collinear low-rank updates eventually accumulate past `max_rank` (default 16), at which point `patch_exact_lowrank_factors` cleanly falls back to selective invalidation + cold re-prepare to re-compress the subspace.
- **U10**: Physical CUDA compilation (`nvcc`), warp-level occupancy, shared-memory bank-conflict profiling, and hardware timing parity for all experimental kernels in `src/structured_cuda.cu` (`ExactLowRank` 1K, persistent 1K, and `BytePlane` 1K) remain unverified until physical GPU hardware/CI access is available (Issue #1).

## 10. Falsifiable Research Record — H11 (Persistent Binary Plan Sidecar, Cross-Handle Content Dedup, Shared-Input Multi-Projection GEMM & Fused 1-Kernel SparseCSR / QKV CTA)

### 10.1 Bottlenecks Targeted
1. **Cold-start penalty after `StorageService` restart**: Restarting a service or reopening a snapshot discarded all cached structured plans, forcing `~89 ms` of cold re-prepare across 4 structured layers before the first GEMM could hit cache.
2. **Duplicate plan preparation across identical tensors & multi-projection QKV dispatch**: Identical tensors stored under separate handles prepared separate copies of identical plans, and Transformer QKV / Gate+Up projections lacked an atomic shared-input multi-projection API.
3. **Incomplete 1-kernel fused CTA triad**: H8a/H9b (`ExactLowRank`) and H10b (`BytePlane`) had 1-kernel fused CTA simulators and experimental CUDA kernels, while `SparseCSR` still lacked its persistent-CTA `X`-reuse simulator/kernel and 3-projection shared-`X` QKV roofline analysis.

### 10.2 Hypotheses & Decisions (H11a / H11b)
- **H11a (Persistent Binary Plan Sidecar, Cross-Handle Content Dedup & `execute_multi_gemm` — `include/nse/structured_compute.h`, `include/nse/storage.h`, `src/storage.cpp`, `tests/test_storage_structured.cpp`)**:
  - *Method*:
    - Added deterministic 64-bit content hashing (`structured_content_hash64`) and lossless `"NSEP"` v1 binary plan serialization/deserialization (`StructuredDispatch::serialize_plan` / `deserialize_plan`) across all 6 routes (`SparseCSR`, `ExactLowRank`, `BytePlane`, `Dictionary`, `Direct`, `Dense`) with IEEE 802.3 CRC-32 and strict structural invariant validation.
    - Added atomic `"NSES"` v1 sidecar persistence (`StorageService::save_plan_cache` / `load_plan_cache`), cross-handle content-addressed plan deduplication (`content_dedup_hits`, byte-for-byte equality verified on hash match, 0 duplicate plan RAM charge), and `StorageService::execute_multi_gemm(...)` for atomic CoW-pinned shared-input multi-projection GEMM.
  - *Decision (D11a)*: **PASS** — Release (`27/27` CTest, 0 warnings in modified files) and Debug+ASan/UBSan (`6/6` targeted CTest, 0 sanitizer findings). All 6 routes pass binary round-trip bit-exact parity and single-bit corruption/truncation rejection.
  - *Measured CPU Results (`docs/storage-structured-eval.json`, `CPU_MEASURED_SERVICE_END_TO_END`, Release, $K=16$)*:
    - **4-Layer Persistent Sidecar Restart**: `saved=4`, `loaded=4`, **`4/4` immediate first-call cache hits**, **`18.8094 ms`** vs cold restart **`88.9669 ms`** (**`4.73×`** faster restart, 0 bit-exact mismatches).
    - **3-Projection Shared-Input QKV `execute_multi_gemm`** (`ExactLowRank` + `SparseCSR` + `BytePlane`, 100 hot iters): `3/3` hot cache hits, **`0.3138 ms`** vs `3× Dense` **`2.3820 ms`** (**`7.59×`** faster than Dense, 0 bit-exact mismatches), and `0.98×` vs `3× separate submit_gemm` (`0.3079 ms`, reflecting that a `256 × 16 = 4 KiB` input already resides in CPU L1 cache).
- **H11b (Fused 1-Kernel `SparseCSR` Persistent-CTA Simulator + Experimental CUDA Kernel + Fused QKV Shared-`X` CTA & Roofline — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*: Adds `SparseCsrDeviceView`, `FusedSparseCsrCtaConfig`, `FusedSparseCsrCtaStats`, SM-aware `select_fused_sparse_csr_m_tiles_per_cta`, `fused_sparse_csr_cta_gemm_cpu_sim` (0 global decompression writes, $O(1)$ empty-row skipping), `fused_qkv_sparse_csr_cta_gemm_cpu_sim` (1 SMEM `X_tile` load shared across Q/K/V, cutting `X` global traffic by **3.0×**), and experimental CUDA prototype `fused_sparse_csr_gemm_kernel` / `launch_fused_sparse_csr_gemm_cuda` (gated under `NSE_ENABLE_CUDA`, uncompiled/unverified on physical GPU per Issue #1).
  - *Decision (D11b)*: **PASS (CPU bit-exact CTA verification & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` passes bit-exact parity across 98%-sparse, empty-row heavy, non-divisible (`M=73, N=113, K=19`), and signed extreme (`-128/127`) matrices, and verifies exact `3.0×` `X` traffic cut in `fused_qkv_sparse_csr_cta_gemm_cpu_sim`.
    - In the 324-cell **`HYPOTHETICAL_GPU_SIMULATION`** sweep (`tools/gpu_roofline_sensitivity.py`): `SparseCSR_Fused1K` lifts Dense win rate from **255/324 (78.7%)** to **288/324 (88.9%)**; `Hybrid_Fused1K_Auto` maintains **324/324 (100.0%)** non-regressing cells vs Dense (**321/324 [99.1%]** strict wins, 3 ties, `1.00×–1.52×`, median `1.04×`).
    - In the 3-projection **Fused QKV Shared-`X` Roofline (`1024×1024`, `HYPOTHETICAL_GPU_SIMULATION`)**: **`1.99×–2.77×`** faster than `3× Separate GEMM` and **`2.00×–3.17×`** faster than `3× Dense` across `edge_orin_class`, `datacenter_a100_class`, and `datacenter_h100_class` (`K in [16, 64, 128]`), with exact **3.0×** `X` global traffic reduction.

### 10.3 Remaining Counter-Hypotheses & Uncertainties (C11 / U11)
- **C11**: On CPU for small `256×16` activations (`4 KiB`), `X` fits in L1 cache so `execute_multi_gemm` matches `3× separate submit_gemm` (`0.98×`) rather than outperforming it; its primary CPU benefits are atomic CoW multi-handle pinning and single-call validation, whereas bandwidth/launch savings materialize on larger matrices and GPU launch-bound regimes (`1.99×–2.77×` in `HYPOTHETICAL_GPU_SIMULATION`).
- **U11**: Physical CUDA compilation (`nvcc`) and hardware validation for all experimental kernels in `src/structured_cuda.cu` (`ExactLowRank`, `BytePlane`, `SparseCSR`) remain tracked in Issue #1.
## 11. Falsifiable Research Record — H12 (Shared-Basis `V*X` Cache, Zero-Decompression 2-Layer Fused MLP, Adaptive Drift Compaction, Epilogue-Fused `int8` Requantization & Full 7-GEMM Transformer Block Roofline)

### 11.1 Bottlenecks Targeted
1. **Redundant `V*X` projection across shared-basis `ExactLowRank` handles**: Multi-projection blocks (e.g., LoRA/adapter-patched QKV heads sharing a common low-rank right basis $V$) recomputed $Z = V^T X$ once per handle in `execute_multi_gemm`.
2. **Inter-layer activation decompression & traffic in 2-layer MLPs**: Chaining `W1 -> activation -> W2` through separate `submit_gemm` calls required materializing wide `int64_t` intermediate buffers (`8 B/elem`) between layers and separate handle-pinning calls.
3. **Accumulated residual/rank drift after repeated incremental writes**: Repeated H9a/H10a patches grow residual `nnz` or low-rank factors until cold re-compression becomes cheaper than patched execution, requiring an explicit bounded compaction policy.
4. **Block-level GPU roofline gap**: Prior roofline sweeps modeled individual GEMMs or 3-projection QKV, leaving the end-to-end 7-GEMM Transformer decoder block (`QKV + O_proj + Gate/Up + Down_proj`) unquantified.

### 11.2 Hypotheses & Decisions (H12a / H12b)
- **H12a (Shared-Basis `V*X` Cache, Zero-Decompression 2-Layer Fused MLP & Adaptive Plan-Cache Drift Compaction — `include/nse/exact_lowrank.h`, `include/nse/structured_compute.h`, `include/nse/storage.h`, `src/storage.cpp`, `tests/test_storage_structured.cpp`, `tools/storage_structured_bench.cpp`)**:
  - *Method*:
    - Added deterministic `v_basis_hash64()` and exact equality (`shares_v_basis`) on `ExactLowRankMatrix` / `StructuredPlan`, plus split `compute_lowrank_vx` / `gemm_i8_i64_with_precomputed_z` execution so `StorageService::execute_multi_gemm` caches and reuses $Z = V^T X$ across `ExactLowRank` handles sharing an identical $V$ basis (`shared_vx_hits`, `shared_vx_cache_hits()`).
    - Added `StorageService::execute_fused_mlp(...)` chaining two compressed handles (`W1 -> activation [Identity / ReLU / ClampI8] + symmetric int8 requantization -> W2`) under atomic dual-handle CoW pinning with zero dense weight decompression.
    - Added `StorageService::compact_drifted_plans(max_residual_ratio, max_rank)` to re-compress only plans whose incremental sparse residuals or rank exceeded configured drift thresholds, keeping clean plans untouched.
  - *Decision (D12a)*: **PASS** — Release (`27/27` CTest, 0 warnings in modified files) and Debug+ASan/UBSan (`6/6` targeted CTest, 0 sanitizer findings), including `test_h12a_shared_basis_vx_cache`, `test_h12a_execute_fused_mlp`, and `test_h12a_compact_drifted_plans`.
  - *Measured CPU Results (`docs/storage-structured-eval.json`, `CPU_MEASURED_SERVICE_END_TO_END`, Release, $K=16$, 100 hot iters, 0 bit-exact mismatches)*:
    - **Zero-Decompression 2-Layer Fused MLP (`ExactLowRank -> SparseCSR`)**: `hot_cache_hits=2/2`, **`0.0306 ms`** vs Dense MLP **`0.7439 ms`** (**`24.28×`** faster than Dense).
    - **Shared-Basis `V*X` Multi-GEMM (`3 × ExactLowRank` sharing $V$ with distinct sparse residuals)**: **`shared_vx_hits=2/2`**, **`0.0569 ms`** vs `3× Dense` **`0.8223 ms`** (**`14.44×`** faster than Dense).
- **H12b (Epilogue-Fused `int8_t` Requantization, 2-Layer Compressed MLP CTA Simulator, Experimental CUDA Kernel & Full 7-GEMM Transformer Decoder Block Roofline — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*:
    - Added `FusedActivationKind` (`None`, `ReLU`), `FusedEpilogueI8Config`, `FusedEpilogueI8Stats`, `FusedMlp2LayerCtaStats`, `fused_exact_lowrank_epilogue_i8_cta_cpu_sim`, and `fused_mlp_2layer_cta_cpu_sim` (`ExactLowRank -> ReLU + int8 epilogue -> SparseCSR`), cutting intermediate activation writeback by **8.0×** (`M1 * K * 8 B -> M1 * K * 1 B`) with `zero_global_weight_decompression = true`.
    - Added experimental CUDA prototype `fused_exact_lowrank_epilogue_i8_kernel` / `launch_fused_exact_lowrank_epilogue_i8_cuda` (gated under `NSE_ENABLE_CUDA`, **uncompiled and unverified on physical GPU hardware per Issue #1**).
    - Extended `tools/gpu_roofline_sensitivity.py` with **Section 7: Full 7-GEMM Transformer Decoder Block Roofline** (`4` fused kernel launches: `QKV` fused shared-`X` `[SparseCSR_Fused1K]` + `O_proj` `[BytePlane_Fused1K]` + `Gate/Up` fused shared-`X` `[ExactLowRank_Fused1K_Persistent]` + `Down_proj` `[SparseCSR_Fused1K]` with epilogue `int8_t` activation writeback, vs `7× Dense INT8 Tensor Cores`).
  - *Decision (D12b)*: **PASS (CPU bit-exact CTA verification & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` passes `test_fused_epilogue_requant_i8_parity` and `test_fused_mlp_2layer_cta_parity_and_stats` with bit-exact parity, exact **8.0×** intermediate writeback reduction, and `zero_global_weight_decompression = true`.
    - In the **`HYPOTHETICAL_GPU_SIMULATION`** Full 7-GEMM Transformer Decoder Block sweep (`edge_orin_class`, `datacenter_a100_class`, `datacenter_h100_class`, shapes `1024×1024` & `4096×4096`, $K \in \{1, 16, 64, 128\}$): **24/24 (100.0%) wins vs `7× Dense`**:
      - `edge_orin_class` `4096×4096`: **`4.50×`** ($K=1$: `150.56 us` vs `678.19 us`), `4.19×` ($K=16$), `3.22×` ($K=64$), `2.23×` ($K=128$); `1024×1024`: `2.08×` ($K=1$) to `1.76×` ($K=128$).
      - `datacenter_a100_class` `4096×4096`: **`2.90×`** ($K=1$: `27.23 us` vs `78.96 us`), `2.33×` ($K=16$), `1.32×` ($K=64$), `1.02×` ($K=128$); `1024×1024`: `1.82×` ($K=1$) to `1.60×` ($K=128$).
      - `datacenter_h100_class` `4096×4096`: **`2.78×`** ($K=1$: `18.18 us` vs `50.48 us`), `2.41×` ($K=16$), `1.60×` ($K=64$), `1.25×` ($K=128$); `1024×1024`: `1.81×` ($K=1$) to `1.68×` ($K=128$).

### 11.3 Remaining Counter-Hypotheses & Uncertainties (C12 / U12)
- **C12**: Shared-basis `V*X` caching triggers only when multiple `ExactLowRank` handles in an `execute_multi_gemm` call share the exact same `V` matrix (verified by hash + exact element equality); independent matrices with distinct `V` bases pay only a negligible O(1) hash check and compute their own `V*X` normally.
- **U12**: Physical CUDA compilation (`nvcc`), warp-level occupancy, shared-memory bank-conflict profiling, and hardware timing parity for all experimental kernels in `src/structured_cuda.cu` (`ExactLowRank` 1K, persistent 1K, epilogue `int8` 1K, `BytePlane` 1K, and `SparseCSR` 1K) remain unverified until physical GPU hardware/CI access is available (Issue #1).
## 12. Falsifiable Research Record — H13 (Zero-Decompression Streaming Compressed KV-Cache, Direct Integer Attention, 1-Kernel Flash-Compressed KV CTA & Long-Context `L=1K..32K` Decode Roofline)

### 12.1 Bottlenecks Targeted
1. **Dynamic KV-Cache memory & bandwidth wall in autoregressive LLM decoding**: Unlike static weight matrices, KV-Cache grows token-by-token (`append`) during generation, forcing dense `K`/`V` storage or expensive full-cache re-compression on every token.
2. **Two-pass $O(L \cdot Q)$ attention score matrix HBM round-trip**: Standard attention materializes `int64_t` logits `S = K * Q^T` (`8 B/elem`) in global HBM before reading them back for `V^T * P`.
3. **Long-context (`L = 1K..32K`) decode latency**: At `L = 32,768`, dense INT8 KV-Cache traffic exceeds the 7-GEMM weight traffic on both edge and datacenter GPUs.

### 12.2 Hypotheses & Decisions (H13a / H13b)
- **H13a (Zero-Decompression Streaming `CompressedKvCache` & Direct Integer Attention — `include/nse/compressed_kv_cache.h`, `tests/test_storage_structured.cpp`, `tools/storage_structured_bench.cpp`)**:
  - *Method*:
    - Layered header-only `nse::CompressedKvCache` directly on `StorageService`, storing `K` as `(max_seq_len x d_head)` and `V^T` as `(d_head x max_seq_len)` so both Phase 1 (`S = K * Q^T`) and Phase 3 (`C = V^T * P_i8`) execute as direct compressed GEMMs with zero transposition and zero dense KV decompression.
    - Online `append_tokens(...)` updates `K` and `V^T` via compact `StorageService::write(...)` calls, triggering H9a incremental sparse-delta patching so both compressed plans stay hot in cache across every appended token, plus `compact(...)` (H12a) and `"NSES"` sidecar checkpointing (`save_checkpoint` / `load_checkpoint`, H11a).
  - *Decision (D13a)*: **PASS** — Release (`27/27` CTest, 0 warnings in H13 files) and Debug+ASan/UBSan (`6/6` targeted CTest, 0 sanitizer findings), including `test_h13a_compressed_kv_prefill_and_direct_attention`, `test_h13a_streaming_token_append_hot_cache_and_compaction`, and `test_h13a_kv_sidecar_checkpoint_restart` (all 100% bit-exact `int64_t` parity on both `scores_i64` and `context_i64`).
  - *Measured CPU Results (`docs/storage-structured-eval.json`, `CPU_MEASURED_SERVICE_END_TO_END`, Release, `max_seq_len=256`, `prefill=128 + 8 streamed tokens`, `d_head=64`, `Q=16`, 100 hot iters, 0 bit-exact mismatches)*:
    - Routes: `exact_lowrank` (`K`) + `sparse_csr` (`V^T`); incremental patches **`8/8` (`K`)** and **`8/8` (`V^T`)**; streaming hot cache hits **`16/16` (100%)**; hot attend **`0.0278 ms`** vs Dense KV attend **`0.1478 ms`** (**`5.32×`** faster on CPU).
- **H13b (Fused 1-Kernel Flash-Compressed KV Attention CTA Simulator, Experimental CUDA Kernel & Long-Context `L=1K..32K` Decode Roofline — `include/nse/fused_structured_cta.h`, `include/nse/structured_cuda.h`, `src/structured_cuda.cu`, `tests/test_fused_structured_cta.cpp`, `tools/gpu_roofline_sensitivity.py`)**:
  - *Method*:
    - Added `fused_compressed_kv_attention_cta_cpu_sim` computing `Z_K = V_K^T * Q^T` once per CTA Q-tile in SMEM, streaming `K` in `kv_tile_s` tiles with register-fused `ReLU` + right-shift + `int8_t` clamp into SMEM `p_i8` (0 global score-matrix writeback), and accumulating `V^T * p_i8` directly from `SparseCsrDeviceView` (0 global KV decompression, `smem <= 48 KiB`).
    - Added experimental CUDA prototype `fused_compressed_kv_qk_kernel` / `launch_fused_compressed_kv_qk_cuda` (gated under `NSE_ENABLE_CUDA`, **not yet compiled or run on physical GPU hardware per Issue #1**).
    - Added **Section 8** to `tools/gpu_roofline_sensitivity.py`: Long-Context End-to-End LLM Decode Roofline (`L in {1024, 4096, 16384, 32768}`, `d_model = 4096`, `K in {1, 16}`).
  - *Decision (D13b)*: **PASS (CPU bit-exact CTA verification & analytical roofline; CUDA kernel uncompiled/unverified on physical GPU)**:
    - `nse_fused_structured_cta_tests` passes `test_h13b_fused_compressed_kv_attention_cta_parity_and_stats` across non-divisible (`137x73x19`) and tiled (`256x64x16`, `192x64x70`) shapes with 100% bit-exact `int64_t` parity, `zero_global_kv_decompression = true`, `zero_global_score_matrix_writeback = true`, `smem_bytes_used <= 1,824 B`, and **`5.56×–6.08×`** global read reduction (`7,596 B vs 42,213 B`; `10,950 B vs 66,560 B`).
    - In the **`HYPOTHETICAL_GPU_SIMULATION`** Section 8 long-context sweep (`L = 1K..32K`, `K in {1, 16}`, 3 GPU classes): **24/24 (100.0%) KV-only wins** (`2.29×–4.65×`, median `3.23×`) and **24/24 (100.0%) End-to-End Layer wins** (`2.33×–4.52×`, median `3.21×`):
      - `edge_orin_class` (`L=32768, K=16`): KV **`4.65×`** (`444.16 us` vs `2064.38 us`), End-to-End **`4.52×`** (`608.77 us` vs `2753.43 us`).
      - `datacenter_a100_class` (`L=16384, K=1`): KV **`3.50×`** (`24.03 us` vs `84.06 us`), End-to-End **`3.18×`** (`51.26 us` vs `163.02 us`); (`L=32768, K=1`): End-to-End **`3.07×`**.
      - `datacenter_h100_class` (`L=32768, K=16`): KV **`4.48×`** (`30.24 us` vs `135.44 us`), End-to-End **`3.63×`** (`51.37 us` vs `186.40 us`).

### 12.3 Remaining Counter-Hypotheses & Uncertainties (C13 / U13)
- **C13**: Streaming `append_tokens` triggers H9a incremental patching only while accumulated sparse residuals remain below the patch budget; periodic `compact(...)` calls are required on very long streams to re-factor drifted KV blocks back into compact `ExactLowRank`/`SparseCSR` form.
- **U13**: Physical CUDA compilation (`nvcc`) and hardware verification of all experimental kernels in `src/structured_cuda.cu` (including `fused_compressed_kv_qk_kernel`) remain tracked in Issue #1.
