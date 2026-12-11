# Unified GPU-Native OS Neural Storage Stack (Phases A–D) Evaluation

Date: 2026-12-12  
Branch: `rd/phase-abcd-unified-gpu-os-stack` (unifies CVAS Track PR #23 `rd/phase-cd-cvas-dedup-input-reuse` and Structured Compute Track PR #24 `rd/phase-bc-incremental-delta-update`)  
Reproducible CLI: `./build-release/nse_unified_gpu_os_bench --json docs/unified-gpu-os-eval.json`  
Integration Test: `./build-release/nse_unified_gpu_os_runtime_tests`

## Verification & Measurement Boundary

This report strictly separates three categories of evidence:

1. **Deterministic Byte, Hit, and Write-Amplification Metrics**: Exact byte counts, deduplication ratios, journal sizes, compaction sizes, cache hit/miss counts, incremental patch counts, and bit-exact `int64_t` GEMM parity verified against an independent dense INT8/INT64 oracle. These values are deterministic across runs.
2. **Host CPU Wall-Clock Timings**: Single-threaded C++17 `std::chrono::steady_clock` measurements collected on the local Linux x86_64 host CPU in a Release (`-O3`) build. They reflect CPU functional reference execution and will vary across host microarchitectures and system load.
3. **Hypothetical GPU Analytical Models**: No physical CUDA kernel execution, NVMe-to-VRAM DMA, or device-side synchronization is claimed or measured here. Any GPU transfer or overlap projections in component reports (`docs/gno-cvas-adapter.md`, `docs/structured-direct-compute.md`) remain explicitly hypothetical analytical models until validated on real GPU hardware.

## 1. Deterministic Physical Memory Reduction (4-Tenant CVAS Dedup + CoW)

Four independent ASIDs (tenants 0–3) each admit a 256 × 512 (131,072 B, 32 × 4 KiB pages) tensor into `GnoCvasAdapter` (4× raw = 524,288 B), followed by 2 distinct per-tenant CoW page mutations (8 private delta pages total, leaving 32 shared base extents + 8 private extents = 40 live extents vs. 128 without dedup):

| Workload | 4× Raw (B) | No-Dedup Base (B) | Dedup Base (B) | Base Dedup Ratio | No-Dedup + CoW (B) | Dedup + CoW (B) | Post-CoW Dedup Ratio | Effective vs. 4× Raw | Dedup Hits | Saved (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32_weight_tensor` | 524,288 | 50,532 | 12,633 | 4.00× | 50,800 | 15,991 | 3.18× | 32.79× | 96 | 37,899 |
| `bf16_weight_tensor` | 524,288 | 54,056 | 13,514 | 4.00× | 54,214 | 16,984 | 3.19× | 30.87× | 96 | 40,542 |
| `os_page_table_32bit` | 524,288 | 49,528 | 12,382 | 4.00× | 49,760 | 15,798 | 3.15× | 33.19× | 96 | 37,146 |

All 4 tenants maintain 100% CoW isolation verified by full `read_range` and `submit_gemm_job_prepared` oracle checks.

## 2. Deterministic Persistent Write Amplification (POSIX `FileDeltaJournal`)

All 4 tenants checkpoint their compressed `fp32_weight_tensor` snapshots to a POSIX file-backed `FileDeltaJournal` (`write()` + `fsync()`), then apply 4 CoW page mutations per tenant (16 CoW deltas total) compared against logging full compressed checkpoints on each update, followed by atomic `compact()` (`fsync` temp file + `rename` + parent-directory `fsync`):

| Metric | Value |
|---|---:|
| Tenants × CoW deltas | 4 × 4 (16 deltas) |
| Full compressed snapshots total | 275,930 B |
| `FileDeltaJournal` initial checkpoints (4 tenants) | 54,860 B |
| `FileDeltaJournal` 16 CoW page deltas | 8,082 B |
| `FileDeltaJournal` total before compaction | 62,942 B |
| Write-amplification reduction vs. full snapshots | **4.38×** |
| Atomic `compact()` final size on disk | 55,512 B (**1.13×** shrink) |
| Post-compaction recovery & GEMM parity | **Exact (100%)** |

In `tests/test_unified_gpu_os_runtime.cpp`, a simulated power-loss torn tail (`::truncate(path, size - 13)`) is additionally injected on disk, cleanly repaired back to `valid_bytes` by `FileDeltaJournal::recover()`, and verified with exact byte-for-byte and batched GEMM parity across all 4 ASIDs.

## 3. Mutation-Time Compute Efficiency (4-Layer Transformer, Host CPU)

Four 256 × 256 Transformer layers (`bf16_dense_mantissa` → `BytePlane`, `lora_r4_outliers` → `ExactLowRank`, `pruned_98` → `SparseCSR`, `bf16_structured` → `ExactLowRank`) execute 100 interleaved steps at $K = 16$ (400 `StorageService::submit_gemm` calls), with a 16-byte localized `patch_region()` mutation applied to one layer every 20 steps (4 mutations total):

| Mode | Cache Hits | Cold Prepares | Incremental Patches | Post-Mutation Re-Prepare (ms) | Total Wall Time (ms) | Speedup vs. H7a Full-Flush | Speedup vs. Dense-Forced |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h7a_full_flush` | 380 / 400 | 20 | 0 | 90.84 | 143.07 | 1.00× | 1.12× |
| `h7b_selective_lru` | 392 / 400 | 8 | 0 | 23.04 | 75.40 | 1.90× | 2.12× |
| `h8a_incremental_patch` | **396 / 400** | **4** | **4** | **0.00** | **52.52** | **2.72×** | **3.05×** |
| `dense_forced` | 392 / 400 | 8 | 0 | 8.20 | 159.93 | 0.89× | 1.00× |

Deterministic cache counters show H8a eliminates all 4 post-mutation cold re-prepares (reducing cold prepares from 20 → 8 → 4), cutting host CPU wall time by **1.44×** vs. H7b selective LRU, **2.72×** vs. H7a full-flush, and **3.05×** vs. Dense-forced execution.

## 4. Warm Sidecar Restart Efficiency (Cold Journal vs. H8b Sidecar, Host CPU)

Reopening a 4-layer journal-backed `StorageService` and executing 100 steps ($K = 16$, 400 calls):

| Metric | Cold Journal Restart | H8b Warm Plan Sidecar | Improvement |
|---|---:|---:|---:|
| Sidecar size on disk | — | 52,623 B | — |
| `load_plan_cache()` time | — | **0.65 ms** | `< 1 ms` |
| Step-0 startup latency (all 4 layers) | 23.14 ms | **0.86 ms** | **26.80×** |
| Total 400-call wall time | 40.72 ms | **18.38 ms** | **2.22×** |
| Warm cache hits | 396 / 400 | **400 / 400 (100%)** | 0 cold prepares |
| Bit-exact `int64_t` parity | Exact | Exact | Verified |

## 5. Direct Compute Speedup Across All 5 Codecs (Host CPU)

Per-call hot GEMM latency compared against a dense/raw baseline on the exact same tensor and batch width $K$, with 100% bit-exact `int64_t` parity verified:

| Codec | Stack Layer | Shape | $K$ | Direct / Structured (ms) | Dense / Raw Baseline (ms) | Host CPU Speedup | Parity |
|---|---|---|---:|---:|---:|---:|---|
| `BytePlaneDirect4` | CVAS (`submit_gemm_job_prepared`) | 256 × 512 | 8 | 0.0628 | 0.7495 | **11.94×** | Exact |
| `BytePlaneDirect` | CVAS (`submit_gemm_job_prepared`) | 256 × 512 | 8 | 0.0975 | 0.8203 | **8.41×** | Exact |
| `Fused BlockLz` | CVAS (`submit_gemm_job_prepared`) | 128 × 512 | 8 | 0.1389 | 0.3918 | **2.82×** | Exact |
| `ExactLowRank` | `StorageService` (`submit_gemm`) | 256 × 256 | 16 | 0.0214 | 0.2521 | **11.78×** | Exact |
| `SparseCSR` | `StorageService` (`submit_gemm`) | 256 × 256 | 16 | 0.0078 | 0.2579 | **33.16×** | Exact |

## 6. Honest Limitations

1. **Two Distinct Persistence Formats**: CVAS (`GnoCvasAdapter`) uses page-granular `FileDeltaJournal` (`.gnoj`) for multi-ASID compressed virtual pages, while `StorageService` uses snapshot journaling plus the H8b plan sidecar (`.sidecar`) for structured matrix plans. Unifying both into a single device-native transactional log remains future work.
2. **Host CPU Single-Threaded Execution**: All timings in Sections 3–5 are single-threaded x86_64 CPU measurements. Multi-threaded CPU scaling and CUDA/GPU kernel execution (including warp-cooperative direct GEMM and device-side hash tables for `PageDedupIndex`) are not yet implemented or benchmarked on hardware.
3. **Synthetic Structured Workloads**: The 4-tenant FP32/BF16/PTE and 4-layer Transformer matrices are deterministic synthetic distributions representing structured model weights and OS page tables. High-entropy incompressible payloads (such as encrypted blobs or dense Gaussian weights) correctly fall back to `Raw` / `Dense` with ~1.00× compute speedup and no compression gain.
4. **Control-Plane Metadata Outside Arena Budget**: `PageDedupIndex` and host-side scheduler tables live in host C++ containers outside `StorageArena`'s byte cap; a GPU-resident OS would require fixed-capacity device tables with bounded probe lengths.
5. **Incremental Patch Scope**: H8a zero-reprepare patching applies to localized mutations within `incremental_patch_max_fraction` (default 2% of elements) and Pareto/working-set bounds; bulk weight updates cleanly fall back to H7b selective per-handle invalidation.
