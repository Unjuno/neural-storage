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
2. **Mutually Exclusive Single-Entry Plan Cache**:
   - `Control` retains at most one cached plan (`PreparedDispatch` **or** `StructuredDispatch`), strictly bounded by `StorageOptions::max_prepared_cache_bytes`.
   - `prepared_cache_charge()` always reflects the active slot and never exceeds `max_prepared_cache_bytes`.
   - Cache reuse requires: (a) live authorization (`authorize(..., Compute, true)`), (b) identical immutable `Version` pointer, (c) identical `StructuredDispatchOptions`, and (d) `runtime_working_bytes(k_cols) <= max_working_bytes`.
   - Every committed mutation (`create`, `write`, `optimize`, `grant`, `revoke`, `erase`) clears the cache; queued old-version CoW jobs complete on their pinned version without polluting the cache; failed tight-budget jobs never evict an existing valid cache entry.
3. **3-Phase `ComputeJob` & `StorageScheduler` Integration**:
   - `Queued -> Prepared -> Computed -> Completed` re-checks capability authorization before every phase; mid-flight `revoke()` suppresses both `result()` and `gemm_stats()`.
   - `StorageScheduler` schedules legacy `submit()` and structured `submit_gemm()` jobs seamlessly across priorities `0..3`.

## 4. Falsifiable Research Record (H5 / T5 / D5 / C5 / U5)

- **H5 (Hypothesis)**: Integrating 6-route `StructuredDispatch` + version-pinned plan caching into `StorageService::submit_gemm` (with $K$-amortized cost modeling) achieves (a) 0 bit-exact mismatches across all 6 routes and lifecycle states, (b) $\ge 1.5\times$ hot end-to-end speedup on realistic full-rank-mantissa BF16 and $\ge 10\times$ on structured BF16/INT32/LoRA/pruned matrices at $K=16$, (c) 100% cache hit rate on immutable versions, and (d) 0 budget/authorization/CoW violations.
- **T5 (Minimal Verification)**:
  - Unit & lifecycle suite: `nse_storage_structured_tests` (all 6 routes, cache reuse/eviction, pre-sized `batch_cols`, tight budget rejection, legacy/structured interleaving, CoW pinning, mid-flight revocation, mixed `StorageScheduler`, journal reopen) + all 25 existing CTest suites in Release (`26/26 PASS`) and Debug+ASan/UBSan (`5/5` storage/structured/dispatch/journal suites PASS, 0 warnings under `-Wall -Wextra -Wpedantic`).
  - End-to-end CPU benchmark: `./build-rel/nse_storage_structured_bench --k 16 --iters 100 --json > docs/storage-structured-eval.json` on 6 held-out $256 \times 256$ datasets (distinct RNG seeds `7000..7005`).
- **D5 (Decision)**: **PASS** (all correctness, lifecycle, sanitizer, and hot-speedup criteria met; break-even and negative-control trade-offs recorded below).

### Measured End-to-End CPU Results (`docs/storage-structured-eval.json`, Release, $K=16$, 100 hot calls)

> **Measurement Boundary**: All timings below are **CPU-measured x86_64** end-to-end `StorageService::submit_gemm` + 3-phase `ComputeJob::step()` wall times (including capability checks and result publication). They are **not** physical GPU measurements.

| Held-Out Dataset ($256 \times 256$) | Selected Route | Cache Charge (B) | Cold Auto (ms) | Hot Auto (ms) | Hot Dense (ms) | Hot Speedup | Break-Even $N^*$ | Cache Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense_mantissa_heldout` | `BytePlane` | 72,144 | 22.334 | 0.1371 | 0.2571 | **1.88×** | **161** | 100/100 |
| `bf16_structured_heldout` | `ExactLowRank` | 51,904 | 181.475 | 0.0136 | 0.2652 | **19.44×** | **710** | 100/100 |
| `int32_structured_heldout` | `SparseCSR` | 50,412 | 144.917 | 0.0130 | 0.2521 | **19.45×** | **596** | 100/100 |
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 46,086 | 139.955 | 0.0208 | 0.2619 | **12.61×** | **575** | 100/100 |
| `nn_pruned_98_heldout` | `SparseCSR` | 44,607 | 217.146 | 0.0077 | 0.2582 | **33.45×** | **857** | 100/100 |
| `random_incompressible_neg` | `Dense` | 102,640 | 21.297 | 0.2629 | 0.2602 | 0.99× | N/A | 100/100 |

- **C5 (Counter-Hypothesis / Failure Conditions)**:
  - **Low-reuse / write-heavy workloads**: When an object is queried fewer than $N^*$ times (~161–857 calls at $256 \times 256, K=16$) before `write()` invalidates the cache, cold candidate probing (`ExactLowRank` + `BytePlane` + `SparseCSR`) dominates total latency.
  - **Incompressible random data**: Cleanly falls back to `Dense` (0.99× hot parity), paying ~19.8 ms one-time cold probe overhead (`21.30 ms` vs `1.49 ms`).
  - **Cache disabled (`max_prepared_cache_bytes == 0`)**: Every `submit_gemm` pays cold preparation.
- **U5 (Uncertainties & Next Bottlenecks)**:
  - Single-entry cache in `StorageService` will thrash if two distinct immutable objects are interleaved (`submit_gemm(A)` then `submit_gemm(B)`). Extending to a bounded multi-entry LRU plan cache within `max_prepared_cache_bytes` is a direct next optimization.
  - Cold `prepare` time (~140–217 ms on structured matrices) is dominated by `ExactLowRank` + `BytePlane` probing; fast structural pre-screening (e.g., skipping low-rank ALS when sparsity > 95% or byte-plane entropy is uniform) can reduce $N^*$ by an order of magnitude.
  - Physical GPU execution and GPU-Native OS shared-memory ring integration remain unverified without hardware.
