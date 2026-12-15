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
