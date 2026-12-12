# Grand Unified GPU-Native OS Stack v2: Preemptive Multi-Tenant QoS/SLA Tile Scheduler, Analytical Roofline Dispatcher & CUDA Warp-32 Kernels inside `UnifiedStorageEnvelope`

## 1. Overview & Motivation

Branch `rd/phase-abcd-grand-unified-qos-cuda-envelope` unifies two foundational tracks of `Unjuno/neural-storage`—PR #33 (`UnifiedStorageEnvelope` + folded PR #26 lazy `PreparedGemmInput` & shared-basis `ExactLowRank` `V*X` reuse + PR #27 unified Phase A–D stack) and PR #34 (dual-compile `NSE_HD` Host/CUDA Warp-32 fused direct GEMM kernels & deterministic Warp-32 profiler)—and adds a deterministic, header-only **Preemptive Multi-Tenant QoS/SLA Tile Scheduler & Analytical Roofline Dispatcher** (`include/nse/gno_qos_scheduler.h`).

In multi-tenant compressed-memory GPU-native OS workloads, long-running background `Batch` GEMM jobs cause severe head-of-line (HoL) blocking for latency-sensitive `Realtime` and `Interactive` tenants under non-preemptive FIFO execution. At the same time, naive decompress-to-HBM pipelines incur redundant global-memory writeback traffic and multi-kernel launch overhead. Track B resolves both bottlenecks simultaneously while preserving crash-consistent single-envelope persistence and 100% bit-exact `int64_t` parity.

## 2. Architecture

### 2.1 Analytical Roofline Dispatcher (`select_optimal_kernel`)

Before scheduling a tenant's GEMM job (`rows × cols` compressed CVAS object multiplied by dense INT8 `X` of shape `cols × K`), `select_optimal_kernel()` runs a zero-overhead analytical cost model over the object's compressed page descriptors (`GnoExtentDesc`), batch width `K`, and shared-memory budgets (`<= 48 KiB` per thread block):

- **`DirectKernelRoute::WarpBytePlaneDirect4`**: Selected for `BytePlaneDirect4`-dominant objects when `4 * (cols + 1) <= GnoBp4SharedState::kMaxPrefixEntries` (mod-4 column prefix sums fit in `<= 48 KiB` shared memory). Executes `gno_dev::gno_warp_byteplane_direct4_gemm` directly over compressed stride-4 planes with **0 B** decompressed HBM writeback.
- **`DirectKernelRoute::WarpLowRank`**: Selected for `ExactLowRankPage`-dominant objects with a valid shared integer basis `V` (`rank <= 4`, `denom > 0`). Executes `gno_dev::gno_warp_lowrank_gemm`, fusing `V * X`, `U * (V * X)`, sparse exact residuals, and `/ denom` in one launch with **0 B** decompressed HBM writeback.
- **`DirectKernelRoute::WarpFusedBlockLZ`**: Selected for `BlockLz`-dominant objects. Executes `gno_dev::gno_warp_fused_blocklz_gemm`, streaming compressed payloads through a 4 KiB shared-memory ring buffer (`0` bank conflicts) with **0 B** decompressed HBM writeback.
- **`DirectKernelRoute::HostFallback`**: Selected when an object contains host-only codecs (`Neural`, stride-2 `BytePlaneDirect`, `SparsePage`, `BytePlaneLz`), is `Raw`-only, or exceeds the 48 KiB shared-memory prefix limit. Maintains 100% bit-exact `int64_t` host execution while still participating in deterministic tile-boundary preemption.

### 2.2 Deterministic Tile-Boundary Preemptive QoS Scheduler (`GnoQoSScheduler`)

`GnoQoSScheduler` manages three strict priority tiers—`QoSTier::Realtime` (highest), `QoSTier::Interactive` (medium), and `QoSTier::Batch` (background)—and decomposes each tenant GEMM into deterministic row tiles of `tile_rows` (default `16` rows per preemption quantum):

1. **Tile-Quantum Execution (`step_tile`)**: Each `step_tile()` call executes exactly one row-tile quantum `[next_row, min(rows, next_row + tile_rows))` of the highest-priority ready job, dispatching the corresponding compressed pages to the selected Warp-32 kernel (or `HostFallback`).
2. **Preemption & Exact State Preservation**: When a higher-priority `Realtime` or `Interactive` job arrives while a lower-priority `Batch` (or `Interactive`) job is mid-flight, the scheduler preempts the active job at the next tile boundary, preserving its exact `next_row` cursor, `next_page` cursor, partial `int64_t` output buffer `Y`, and accumulated `GnoWarpProfile`. Once all higher-priority jobs drain, the preempted job resumes and completes with **100% bit-exact `int64_t` parity**.
3. **Provable Wait-Tile Bound**: Under `SchedulingPolicy::PreemptiveQoS`, a `Realtime` job arriving against any number of active lower-priority `Batch` or `Interactive` jobs waits **at most 1 tile quantum** (`0` tiles at tile boundaries, `<= 1` tile if arriving mid-tile), eliminating unbounded FIFO head-of-line blocking.

### 2.3 `UnifiedStorageEnvelope` Crash-Recovery Continuity

`GnoQoSScheduler::checkpoint_envelope()` and `recover_envelope()` integrate directly with `UnifiedStorageEnvelope` (`include/nse/unified_envelope.h`): multi-tenant CVAS checkpoints/CoW deltas (`cvas.gnoj`), `StorageService` snapshots (`service.nsj`), and H8b plan sidecars (`plans.sidecar`) commit atomically under a 92-byte dual-CRC manifest (`manifest.nseenv`). On simulated crash (uncommitted post-manifest tail bytes + orphan `.tmp` manifest), warm recovery truncates uncommitted tails, restores all tenant CVAS handles, and resumes preemptive Warp-32 QoS scheduling with **100% bit-exact `int64_t` parity**.

## 3. Experimental Evaluation & Measurement Rigor

All results below are produced directly by `./build-rel/nse_grand_unified_qos_bench --json docs/grand-unified-qos-eval.json` (Release `-O3`, x86_64 host CPU). Metrics are explicitly separated into three categories:

1. **Deterministic Structural / Scheduling Metrics**: Tile wait bounds, preemption counts, `0 B` decompressed HBM writeback, shared-memory footprints, bank-conflict counts, and bit-exact `int64_t` parity (exact and hardware-independent).
2. **Analytical Warp-32 HBM Roofline Ratios**: Computed from `SimWarpCtx` 128-byte coalesced HBM read/write transaction counts comparing fused direct kernels vs. naive 2-kernel decompress-to-HBM-then-GEMM. These are analytical bandwidth-traffic ratios, **not** physical GPU wall-clock speedups.
3. **Indicative Host CPU Timings**: Measured via `std::chrono::steady_clock` on x86_64 host CPU (which includes Warp-32 software simulation overhead). **Physical GPU execution and wall-clock validation remain pending Issue #1.**

### 3.1 Non-Preemptive FIFO vs. Preemptive QoS (4 Tenants, 8 Jobs, `cols=256`, `K=8`, `tile_rows=16`)

| Metric | Non-Preemptive FIFO | Preemptive QoS | Observation |
| --- | ---: | ---: | --- |
| Bit-Exact `int64_t` Parity | 8 / 8 (100%) | 8 / 8 (100%) | Zero numerical drift |
| Total Tiles Executed | 44 | 44 | Identical work |
| Preemptions Count | 0 | 5 | Deterministic tile-boundary |
| `Realtime` Max Wait (tiles) | 27 | **0** (`<= 1` bound) | HoL blocking eliminated |
| `Realtime` Max Turnaround (tiles) | 29 | **2** | 14.5× shorter turnaround |
| `Interactive` Max Wait (tiles) | 26 | **0** | HoL blocking eliminated |
| `Interactive` Max Turnaround (tiles) | 30 | **6** | 5.0× shorter turnaround |
| Decompressed HBM Writeback | 0 B | **0 B** | Zero HBM staging invariant |
| Max Shared Memory / Block | 34,824 B | 34,824 B | Strictly `<= 48 KiB` |
| Analytical HBM Speedup (Aggregate) | 2.62× | 2.46× | 128B-coalesced traffic ratio |
| Indicative Host CPU `Realtime` P50 / P99 | 69.82 / 71.18 ms | **2.36 / 4.11 ms** | 29.5× P50 / 17.3× P99 reduction |
| Indicative Host CPU `Interactive` P50 / P99 | 68.50 / 69.32 ms | **9.00 / 10.59 ms** | 7.6× P50 / 6.5× P99 reduction |

*(Note: Small differences in aggregate 128B-coalesced HBM bytes between FIFO and QoS runs—4,876,544 B vs. 5,382,912 B—reflect host `malloc` 16-byte buffer alignment modulo 128 B in `SimWarpCtx`; on CUDA hardware, `cudaMalloc` enforces 256-byte alignment.)*

### 3.2 Per-Codec Warp-32 Fused Kernel Breakdown (Preemptive QoS Run)

| Route | Jobs | Fused HBM Bytes | Baseline HBM Bytes | Analytical HBM Speedup | Writeback Bytes | Max Smem / Block | Smem Bank Conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `WarpBytePlaneDirect4` | 3 | 1,518,336 B | 5,809,664 B | **3.83×** | 0 B | 34,824 B | 6,008 |
| `WarpLowRank` | 3 | 1,179,392 B | 2,310,656 B | **1.96×** | 0 B | 1,544 B | 51 |
| `WarpFusedBlockLZ` | 2 | 2,685,184 B | 5,105,920 B | **1.90×** | 0 B | 8,488 B | 0 |

### 3.3 `UnifiedStorageEnvelope` Crash-Recovery Continuity

- **Committed 4-tenant envelope size**: `15,567 B`
- **Indicative warm recovery time (host CPU)**: `0.838 ms`
- **Post-recovery QoS + Warp-32 parity**: `100%` bit-exact `int64_t` match (plus torn-tail truncation of `37 B` uncommitted CVAS bytes verified in `tests/test_grand_unified_qos_cuda.cpp`).

## 4. Verification & Reproducibility

```sh
cmake -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j
ctest --test-dir build-rel --output-on-failure
./build-rel/nse_grand_unified_qos_bench --json docs/grand-unified-qos-eval.json

cmake -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNSE_ENABLE_SANITIZERS=ON
cmake --build build-asan --target nse_grand_unified_qos_cuda_tests nse_unified_envelope_crash_tests nse_gno_warp_kernels_tests -j
```
