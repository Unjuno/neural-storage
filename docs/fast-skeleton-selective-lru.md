# Fast Subsampled Skeleton Cold-Prepare & Selective Per-Handle LRU Invalidation (H7a / H7b)

**Date:** 2026-12-11  
**Branch:** `rd/phase-bc-fast-skeleton-selective-lru` (stacked on `rd/phase-cd-lru-cache-fast-prepare`)  
**Scope:** CPU functional reference and host-side `StorageService` benchmark (`x86_64`, Release `-O3`). No CUDA kernel changes and no physical GPU execution are claimed in this document.

---

## 1. Motivation & Bottlenecks

In the prior cycle (`rd/phase-cd-lru-cache-fast-prepare`, H6a/H6b), sparsity-aware pruning reduced `SparseCSR` cold-prepare latency on $256 \times 256$ matrices to ~4.6–4.8 ms, and a bounded multi-entry LRU plan cache eliminated inter-layer thrashing on read-only interleaved inference. Two bottlenecks remained:

1. **Dense low-rank cold-prepare (`H7a`):** `ExactLowRankMatrix::try_encode` ran full-matrix $O(m n \cdot r)$ Gaussian elimination and full-matrix RPCA power iterations over all $m \times n$ entries in `double`, costing **68.9–74.2 ms** on $256 \times 256$ dense low-rank matrices (`bf16_structured_heldout`, `nn_lora_r4_out3_heldout`) and **22.1–23.1 ms** even on full-rank `BytePlane` or random matrices before rejection.
2. **Global cache flush on object mutation (`H7b`):** `StorageService::commit` cleared the entire LRU plan cache on every `replace()` (write), `erase()`, `create()`, `grant()`, or `revoke()`. In multi-layer inference with periodic per-layer weight or KV updates, mutating one handle forced cold re-preparation of all untouched layers as well.

---

## 2. Architecture & Implementation

### 2.1 H7a: Deterministic-Seed Subsampled Skeleton & Branch-and-Bound Pruning

* **Adaptive Cross Approximation (ACA) for clean exact low-rank (`include/nse/exact_lowrank.h`, `try_exact_skeleton`):**  
  Replaces full-matrix $O(m n r)$ dense `double` elimination with deterministic ACA using only $O(r(m + n))$ scratch storage and $O(r^2(m + n))$ pivot discovery. Exact integer divisibility and lossless sparse residual extraction still run over the full matrix via exact `__int128` Bareiss adjugates (`build_from_cur`), guaranteeing bit-exact reconstruction and exact `int64_t` GEMM parity.
* **Deterministic-seed compact sketch RPCA + L1-IRLS extension (`include/nse/exact_lowrank.h`, `try_rpca_skeleton`):**  
  Samples a deterministic SplitMix64 row/column subset $I \times J$ of size $s_r \times s_c$ ($s_r, s_c \le 64$).
  1. Applies Winsorized initialization (`clip_cap = max(8.0, 4.0 * p75(|A_sub|))`) to prevent sparse high-amplitude spikes from dominating iteration-0 power projections, while keeping the unclipped `A_sub` for residual checks and fitting.
  2. Runs a fast rank-$r_{\max}$ pre-screen on the $s_r \times s_c$ sketch (`p75 > 20.0` rejects high-rank / incompressible matrices in ~0.2 ms).
  3. Runs alternating projection (up to 8 iterations) and 2-pass L1-IRLS refinement on the tiny sketch, picks $r$ well-conditioned pivots on the rounded clean submatrix, and extends $U_{\text{sub}}, V_{\text{sub}}$ to full factors $U_{\text{full}} \in \mathbb{R}^{m \times r}$, $V_{\text{full}} \in \mathbb{R}^{n \times r}$ in $O((m + n) s r^2)$ via L1-IRLS + clean-inlier OLS.
  4. Computes the exact `__int128` Bareiss integer skeleton and lossless sparse CSR residual over the entire $m \times n$ matrix, with a 5% residual early-exit when an invalid rank candidate explodes residual density.
  5. When clean ACA returns `rank >= 3` with zero residual, also checks lower-rank RPCA (`1 .. rank - 1`) and selects the candidate minimizing direct-compute work `(rows + cols) * rank + nnz_residual` (breaking ties by serialized bytes).
* **Exact `BytePlane` work-bound pruning (`include/nse/byte_plane.h`, `include/nse/structured_compute.h`):**  
  Passes the best already-admitted route's work cost into `BytePlaneMatrix::try_encode(..., work_bound)` so higher-work byte-plane encodings abort early without changing any admitted route selection.

### 2.2 H7b: Selective Per-Handle LRU Plan Cache Invalidation

* **Per-handle secondary index (`include/nse/storage.cpp`, `include/nse/storage.h`):**  
  Each `CacheEntry` records its owning `handle`, and `Control` maintains `std::unordered_map<uint64_t, std::vector<CacheIter>> cache_by_handle` alongside the global `std::list<CacheEntry> cache_lru` and `cache_charge`.
* **Selective invalidation (`invalidate_handle(uint64_t h)`):**  
  `noexcept` O(entries-for-`h`) eviction removes only cached legacy and structured plans belonging to `h`, decrements `cache_charge` by the exact sum of evicted entry charges, and erases `h` from `cache_by_handle`. Untouched handles remain hot in `cache_lru`.
* **Consistent commit semantics:**  
  * `replace(h, ...)` (write), `erase(h)`, `grant(h, ...)`, and `revoke(h, ...)` invalidate only `h` when `StorageOptions::selective_cache_invalidation` is `true` (default), or flush the entire cache when explicitly set to `false` (for controlled A/B benchmarking).
  * `create()` allocates a fresh handle with no pre-existing cache entries and leaves existing handles' cached plans intact.
  * `StorageService::prepared_cache_bytes()` is exposed as an alias of `prepared_cache_charge()` for exact byte-budget accounting.

---

## 3. Deterministic Invariants (Exact, Non-Timing)

All parity, route, byte-size, and cache-hit assertions below are deterministic across runs:

* **Lossless bit-exact reconstruction & `int64_t` GEMM parity:** Verified across `ExactLowRankMatrix` ranks 1..8 (clean and with 0.4%–2% heavy INT8 outliers), rectangular/prime shapes (`17×257`, `257×19`, `33×66`, `129×7`, `5×131`, `73×101`), `BytePlaneMatrix` odd shapes, and incompressible random fallback (`Dense`).
* **Identical admitted routes and stored cache bytes on all 6 held-out $256 \times 256$ benchmark datasets:**
  * `bf16_dense_mantissa_heldout`: `BytePlane`, **72,144 B**
  * `bf16_structured_heldout`: `ExactLowRank`, **51,904 B**
  * `int32_structured_heldout`: `SparseCSR`, **50,412 B**
  * `nn_lora_r4_out3_heldout`: `ExactLowRank`, **46,086 B**
  * `nn_pruned_98_heldout`: `SparseCSR`, **44,607 B**
  * `random_incompressible_neg`: `Dense`, **102,640 B**
* **Deterministic cache hit counts on 4-layer × 100-step mutation workload (400 calls, 1 layer mutated every 20 steps = 4 mutations):**
  * Full-cache flush (`selective_cache_invalidation = false`): **380 / 400** hits (**20** cold prepares: 4 initial + 4 × 4 post-mutation).
  * Selective per-handle invalidation (`selective_cache_invalidation = true`): **392 / 400** hits (**8** cold prepares: 4 initial + 4 × 1 mutated handle; **0** cold re-prepares for untouched layers).

---

## 4. Measured Host CPU Benchmarks (Release `-O3`, `K = 16`, `hot_iters = 100`)

Measured on the same x86_64 host via `./build-rel/nse_storage_structured_bench --k 16 --iters 100 --json` (exact JSON stored in `docs/storage-structured-eval.json`).

### 4.1 H7a: Single-Object Cold-Prepare & Break-Even Amortization ($256 \times 256$, $K=16$)

| Dataset | Route | Cache (B) | PR #13 Cold (ms) | H7a Cold (ms) | Cold Speedup | PR #13 $N^*$ | H7a $N^*$ | H7a Hot (ms) | Hot vs Dense |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_structured_heldout` | `ExactLowRank` | 51,904 | 68.916 | **6.814** | **10.11×** | 280 | **16** | 0.0148 | 17.94× |
| `nn_lora_r4_out3_heldout` | `ExactLowRank` | 46,086 | 74.190 | **12.236** | **6.06×** | 319 | **45** | 0.0213 | 12.39× |
| `bf16_dense_mantissa_heldout` | `BytePlane` | 72,144 | 23.057 | **5.211** | **4.42×** | 170 | **18** | 0.1439 | 1.85× |
| `int32_structured_heldout` | `SparseCSR` | 50,412 | 4.833 | **3.532** | **1.37×** | 10 | **4** | 0.0140 | 18.70× |
| `nn_pruned_98_heldout` | `SparseCSR` | 44,607 | 4.640 | **3.329** | **1.39×** | 8 | **3** | 0.0081 | 33.98× |
| `random_incompressible_neg` | `Dense` | 102,640 | 22.145 | **3.401** | **6.51×** | — | — | 0.2576 | 1.00× |

### 4.2 4-Layer Interleaved Inference (Read-Only, 4 × 100 = 400 calls, $K=16$)

| Configuration | Hits / Hot Calls | Total Wall Time (ms) | Speedup vs Dense |
| :--- | ---: | ---: | ---: |
| PR #13 Multi-entry LRU (baseline) | 396 / 396 | 116.804 | 1.01× |
| **H7a Multi-entry LRU (219,067 B)** | **396 / 396** | **37.397** | **3.11×** (48.39× vs single-slot 1,809.79 ms) |
| Dense-only baseline (4 cached Dense) | 396 / 396 | 116.194 | 1.00× |

### 4.3 H7b: 4-Layer Transformer + Periodic Mutation (4 × 100 = 400 calls, 1 layer mutated every 20 steps, $K=16$)

| Configuration | Cache Hits | Cold Prepares | Post-Mutation Re-Prepare (ms) | Total Wall Time (ms) | Speedup vs Full-Flush | Speedup vs Dense |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-cache flush on mutation (`H7a` only) | 380 / 400 (95.0%) | 20 | 105.208 | 164.129 | 1.00× | 0.84× |
| **Selective per-handle invalidation (`H7b` + `H7a`)** | **392 / 400 (98.0%)** | **8** | **26.087** | **86.725** | **1.89×** | **1.59×** |
| Dense-only baseline (4 cached Dense) | 392 / 400 (98.0%) | 8 | — | 138.319 | 1.19× | 1.00× |

---

## 5. Hypothetical GPU Impact (Analytical Only — Not Measured)

No CUDA kernels were modified or executed in this cycle. Analytically, cold-prepare (`try_encode`) and LRU cache invalidation remain host-side admission/control-plane operations; reducing host cold-prepare from ~70 ms to ~7–12 ms and avoiding 75% of unnecessary re-preparations on single-layer mutations lowers host-side stall before device upload, but actual device-side GEMM latency and PCIe/VRAM transfer overheads remain unverified on physical GPU hardware.

---

## 6. Verification

* **Release (`-DCMAKE_BUILD_TYPE=Release` with `-Wall -Wextra -Wpedantic`):** **0 compiler warnings** across all modified and added files; **27 / 27** CTest suites PASS (`nse_fast_skeleton_selective_lru_tests` uses `NSE_CHECK` active under `-DNDEBUG`).
* **Debug + ASan/UBSan (`-DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=ON`):** **9 / 9** structured/storage/dispatch/journal/fast-skeleton CTest suites PASS with **0** sanitizer, leak, or undefined-behavior errors.

---

## 7. Honest Limitations

1. **Subsampled sketch visibility:** `try_rpca_skeleton` samples up to $64 \times 64$ rows/columns deterministically. If a low-rank structure is confined to a tiny un-sampled sub-block of a very large matrix, the sketch may miss it and fall back cleanly to `BytePlane` or `Dense` (correctness is never affected because reconstruction and residual checks are always exact over the full matrix).
2. **Host CPU measurements only:** All timings are measured on a single x86_64 host CPU without frequency locking; no GPU execution or PCIe transfer timing is claimed.
3. **Mutated handle still re-prepares from scratch:** Selective per-handle invalidation (`H7b`) eliminates redundant re-prepares on untouched handles, but the mutated handle itself still runs a full cold-prepare rather than an incremental rank-1 or delta-residual update.
4. **In-memory cache scope:** The LRU plan cache lives in process memory inside `StorageService`; reopening from the journal starts with a cold cache.
