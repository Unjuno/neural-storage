# Super-Track 1: Main Grand Unification v1 (`rd/main-grand-unification-v1`)

## 1. Unified Architecture Summary

Branch `rd/main-grand-unification-v1` unites all verified Phase A–D breakthroughs of `Unjuno/neural-storage` directly onto `main` (`4c09149`, extending `3778d7dd` with PR #36) with 100% backward compatibility, zero merge conflicts, and a zero-bank-conflict QoS scheduler upgrade:

1. **Main Baseline + PR #36 (Cycle 7 & Cycle 8 — Phase A.5 / B.7–B.8 / C.5–C.7)**
   - Content-addressed `PagePool` CoW/dedup (`include/nse/page_pool.h`), pooled edit-invariant 400 B `BLSH` shared Huffman models, adaptive Phase B.5 Pareto selector, and `ComputeRoute::PageFused` single-pass batched GEMM.
   - Cycle 8 cached 12 KiB `SharedHuffLutCache` + 48-bit bulk refill (`include/nse/block_lz.h`), host Slicing-by-8 IEEE CRC-32 (`include/nse/codec.h`), exact `int32_t` 8-wide `PageFused` GEMM (`include/nse/dispatch.h`), and zero-extra-SMEM (`16,436 B`) CUDA cooperative LUT/transform decode (`src/compute_cuda.cu`).
2. **Track B Grand Unified Stack (`rd/phase-abcd-grand-unified-qos-cuda-envelope`)**
   - 6-route `StructuredDispatch` (`SparseCSR`, `ExactLowRank`, `BytePlane`, `Direct`, `Dictionary`, `Dense`) integrated into `StorageService` alongside `PreparedDispatch` via unified multi-entry LRU plan caching, selective per-handle invalidation, localized `patch_region()` incremental plan patching, and CRC-verified `plans.sidecar` persistence.
   - `UnifiedStorageEnvelope` (`include/nse/unified_envelope.h`): 92-byte atomic dual-CRC manifest (`manifest.nseenv`) coordinating `cvas.gnoj`, `service.nsj`, and `plans.sidecar` with 6/6 POSIX fault-injection crash recovery and 4.91× full-envelope compaction.
   - `GnoCvasAdapter` / `GnoCvasEngine` (`include/nse/gno_cvas.h`): 16-ASID CVAS with cross-ASID dedup, stride-4 `BytePlaneDirect4`, lazy `PreparedGemmInput`, and shared-basis `ExactLowRank` `V*X` caching.
3. **PR #37 Zero-Bank-Conflict Swizzled & Cooperative Warp-32 Kernels (`rd/phase-cd-zero-conflict-swizzled-warp-kernels`)**
   - `gno_warp_byteplane_direct4_swizzled_gemm` (XOR-swizzled 32-bank SMEM prefix tables, exact `0` bank conflicts), `gno_warp_fused_blocklz_coop_gemm` (32-token batched cooperative LZ + 8 KiB `X` tile SMEM staging, `0` bank conflicts, up to `85.6%` active-lane efficiency, `-45.7%` to `-89.0%` standalone HBM reduction), and `gno_warp_shared_basis_lowrank_batch_gemm`.
4. **Zero-Conflict QoS Upgrade (`include/nse/gno_qos_scheduler.h`)**
   - `GnoQoSScheduler` now dispatches `DirectKernelRoute::WarpBytePlaneDirect4` through `gno_warp_byteplane_direct4_swizzled_gemm` (`GnoBp4SwizzledSharedState`) and `DirectKernelRoute::WarpFusedBlockLZ` through `gno_warp_fused_blocklz_coop_gemm` (`GnoBlockLzCoopSharedState`), preserving 100% API compatibility, `<= 48 KiB` SMEM, and `0 B` decompressed HBM writeback.

## 2. Upgraded Unified QoS + Warp-32 Metrics (`docs/grand-unified-qos-eval.json`)

Workload: 4 tenants, 8 jobs, 44 tiles (`cols=256`, `K=8`, `tile_rows=16`), 100% bit-exact `int64_t` parity across all 8 jobs.

| Metric | Before (PR #34 Kernels) | After (PR #37 Swizzled/Coop) | Delta |
| --- | ---: | ---: | --- |
| `WarpBytePlaneDirect4` Bank Conflicts | 6,008 | **0** | **-100%** (exact 0) |
| `WarpFusedBlockLZ` Bank Conflicts | 0 | **0** | Maintained 0 |
| `WarpFusedBlockLZ` Fused HBM Bytes | 2,685,184 B | **227,968 B** | **-91.5%** (`21.66×` vs. baseline) |
| Aggregate PreemptiveQoS HBM Speedup | 2.46× | **4.32×** | **+75.9%** (`3.00 MB` vs. `12.97 MB`) |
| Total Bank Conflicts (All 8 Jobs) | 6,059 | **51** (`WarpLowRank` only) | **-99.16%** |
| Decompressed HBM Writeback | 0 B | **0 B** | Zero writeback invariant |
| Max Shared Memory / Block | 34,824 B | **39,048 B** | Strictly `<= 48 KiB` |
| `Realtime` Max Wait / Turnaround (tiles) | 0 / 2 (FIFO: 27 / 29) | **0 / 2** (FIFO: 27 / 29) | `<= 1` tile bound preserved |
| `Interactive` Max Wait / Turnaround (tiles) | 0 / 6 (FIFO: 26 / 30) | **0 / 6** (FIFO: 26 / 30) | HoL blocking eliminated |
| Indicative Host `Realtime` P50 / P99 | 2.36 / 4.11 ms | **2.49 / 4.29 ms** (FIFO: 64.45 / 67.16 ms) | 25.9× P50 / 15.6× P99 vs. FIFO |
| Warm `UnifiedStorageEnvelope` Recovery | 0.838 ms | **0.477 ms** (`15,567 B`, bit-exact) | 100% post-recovery parity |

*(Note: HBM traffic speedups, bank conflicts, and tile-wait bounds are deterministic analytical/Warp-32 simulator metrics; host CPU latencies are indicative x86_64 timings. Physical GPU wall-clock validation remains tracked in Issue #1.)*

## 3. Backward-Compatible `StorageService::submit_gemm` Unification

`StorageService` preserves both Phase A.5/B/C/Cycle-8 `PreparedDispatch` (`Direct`/`Dictionary`/`PageFused`/`Dense`) and Track B 6-route `StructuredDispatch` (`SparseCSR`/`ExactLowRank`/`BytePlane`/`Direct`/`Dictionary`/`Dense`) through non-ambiguous overloads:
- `submit_gemm(..., DispatchOptions)` explicitly dispatches `PreparedDispatch`.
- `submit_gemm(..., StructuredDispatchOptions)` explicitly dispatches `StructuredDispatch`.
- 4-argument `submit_gemm(cap, caller, input, k_cols)` automatically routes to `PreparedDispatch` when Phase A.5/B/C options (`enable_page_cow_dedup`, `enable_page_fused_compute`, `direct_compute_bonus_permille`, `adaptive_compute_col_threshold`, or `page_fused_min_rho_permille`) are configured, and to `StructuredDispatch` otherwise.
