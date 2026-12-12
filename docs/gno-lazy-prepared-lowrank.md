# Lazy `PreparedGemmInput` Plane Materialization, Shared-Basis `ExactLowRank` `V * X` Cache & K-Tiled `BytePlaneDirect` GEMM (Phase C.2)

Date: 2026-12-12
Branch: `rd/phase-cd-lazy-prepared-lowrank-reuse` (stacked on `rd/phase-cd-cvas-dedup-input-reuse` / PR #23)

## Scope and Verification Boundary

All materialized plane counts, `ExactLowRank` `V * X` cache hit/miss counts, collision checks, and bit-exact GEMM parity assertions in this document are **deterministic CPU reference measurements** executed inside `GnoCvasAdapter`. All GEMM timings are **single-threaded host CPU wall-clock medians** (7 runs, Release `-O3`) measured on the local Linux build environment. No physical GPU kernel execution or device timing is claimed.

## 1. Engineering Changes

### 1.1 Lazy On-Demand Prefix-Plane Materialization (`PreparedGemmInput`)

In PR #23, `GnoCvasAdapter::prepare_gemm_input` eagerly built all 7 column prefix-sum arrays (`prefix_full`, `prefix_even`, `prefix_odd`, `prefix_mod4[0..3]`) upfront. On narrow `cols = 512` workloads touching only 1 plane (`Neural`) or 2 planes (`BytePlaneDirect`), the eager 7-plane build cost offset much of the 8-projection reuse benefit (`0.98×–1.06×`).

`PreparedGemmInput` (`include/nse/gno_cvas.h`) now performs **zero prefix-sum work upfront** in `prepare_gemm_input(X, cols, K)` (copying only `X` and setting `ready_mask = 0`) and materializes planes lazily via `mutable` buffers and `const` accessors (`ensure_full_prefix()`, `ensure_stride2_prefix()`, `ensure_stride4_prefix()`):

- `Neural` (`BitProgram`) tiles materialize only `prefix_full` (1 of 7 planes).
- `BytePlaneDirect` tiles materialize only `prefix_even` and `prefix_odd` (2 of 7 planes).
- `BytePlaneDirect4` tiles materialize only `prefix_mod4[0..3]` (4 of 7 planes).
- `ExactLowRankPage`, `SparsePage`, `BlockLz`, and `Raw` tiles materialize **0 of 7** prefix planes.
- Mixed-codec reuse across a shared `PreparedGemmInput` materializes only the union of planes actually touched.

All PR #23 `prepare_gemm_input` and `submit_gemm_job_prepared` (sync `std::vector<int64_t>&`, sync `int64_t*`, and async `std::shared_ptr<const PreparedGemmInput>`) overloads remain 100% API backward-compatible.

### 1.2 Shared-Basis `ExactLowRank` `V * X` Projection Cache

When multiple objects or ASIDs share an `ExactLowRank` row basis `V` (for example, 4–8 tenants sharing base weights with private CoW page deltas), PR #23 recomputed `V * X` once per object.

`PreparedGemmInput` now caches `VX = V * X` in `lowrank_vx_cache`, keyed by `LowRankBasisKey = (rank, cols, denom, raw_denom, crc32(V))` with an exact byte-for-byte `basis_V` equality check to guarantee **zero hash-collision aliasing**. Each immutable `VersionSnapshot` precomputes `lowrank_v_crc32` once at admission (and copies it on CoW updates), avoiding per-job CRC-32 overhead during `submit_gemm_job_prepared`. Cache telemetry (`lowrank_vx_hits`, `lowrank_vx_misses`) is exposed on both `PreparedGemmInput` and `GnoTelemetry` (`GnoCvasStats`).

### 1.3 SIMD-Friendly K-Tile Unrolling in `BytePlaneDirect` / `BytePlaneDirect4`

`include/nse/gno_hybrid_codec.h` refactors the inner K-accumulation loops in `direct_gemm_byte_plane_direct` and `direct_gemm_byte_plane_direct4` into compiler-vectorizable `K == 1` and `K = 8`-blocked helpers (`accum_prefix_diff_k`, `accum_signed_fma_k`, `accum_vec_add_k`), preserving exact overflow-free `int32_t` / `int64_t` arithmetic parity (`|delta * x| <= 255 * 128 = 32,640 << INT32_MAX`). Both `direct_gemm_single_plane` (`kBpModePeriodicRle` fast path) and `direct_gemm_lowrank_page` now use stack-allocated scratch accumulators for common batch sizes instead of per-page heap allocations.

## 2. Host CPU 8-Projection Reuse Comparison (PR #23 vs. New)

Median of 7 host CPU runs (Release `-O3`). `Prepared` wall-clock time includes `prepare_gemm_input` amortized across all 8 projections sharing `X` (each projection has a distinct CoW page mutation):

| Workload | Shape (`rows × cols`) | `K` | PR #23 Prepared (ms) | PR #23 Speedup | New Unprepared (ms) | New Prepared (ms) | New Speedup | Lazy Planes (of 7) | LowRank `V*X` Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `os_page_meta_cow` | 256 × 512 | 1 | 0.4266 | 1.06× | 0.4007 | 0.4048 | 0.99× | 1 | 0 |
| `os_page_meta_cow` | 256 × 512 | 8 | 1.3229 | 0.98× | 1.1386 | 1.0913 | **1.04×** | 1 | 0 |
| `nn_tensor_bf16_bytes` | 256 × 512 | 1 | 0.6590 | 1.01× | 0.6363 | 0.6190 | **1.03×** | 2 | 0 |
| `nn_tensor_bf16_bytes` | 256 × 512 | 8 | 1.6272 | 1.00× | 1.6866 | 1.4859 | **1.14×** | 2 | 0 |
| `lowrank_rank2_int8` | 256 × 512 | 1 | *(not measured)* | — | 0.0914 | 0.0774 | **1.18×** | **0** | **7 / 8** |
| `lowrank_rank2_int8` | 256 × 512 | 8 | *(not measured)* | — | 0.1964 | 0.1280 | **1.53×** | **0** | **7 / 8** |
| `nn_tensor_fp32_bytes` | 256 × 512 | 1 | 0.2287 | 1.05× | 0.2567 | 0.2453 | 1.05× | 4 | 0 |
| `nn_tensor_fp32_bytes` | 256 × 512 | 8 | 0.5933 | 1.06× | 0.6481 | 0.5733 | **1.13×** | 4 | 0 |
| `os_int32_page_table` | 256 × 512 | 1 | 0.2230 | 1.05× | 0.2245 | 0.2142 | 1.05× | 4 | 0 |
| `os_int32_page_table` | 256 × 512 | 8 | 0.5130 | 1.07× | 0.5677 | 0.4957 | **1.15×** | 4 | 0 |
| `wide_fp32_64x2048` | 64 × 2048 | 1 | 0.4634 | 1.07× | 0.5584 | 0.5283 | 1.06× | 4 | 0 |
| `wide_fp32_64x2048` | 64 × 2048 | 8 | 1.3386 | 1.19× | 1.6376 | 1.3857 | 1.18× | 4 | 0 |

*(Exact values recorded in `docs/gno-hybrid-results.json`.)*

## 3. Validation

- **Release (`-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-Wall -Wextra -Wpedantic"`)**: 0 warnings in all GNO headers/tests/benchmarks; **32 / 32** CTest suites pass, including `nse_gno_lazy_prepared_lowrank_tests` (lazy plane invariants, 8-object / 4-ASID shared-basis `lowrank_vx_hits == 7`, synthetic CRC-32 basis collision safety, and bit-exact parity across all codecs, `cols % 4 ∈ {0, 1, 2, 3}`, and `K ∈ {1, 5, 8, 16}`).
- **Debug + ASan/UBSan (`-DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=ON`)**: **8 / 8** GNO CTest suites pass with 0 sanitizer, leak, or UB errors.

## 4. Honest Limitations

1. **Single-Caller Threading Model for Lazy `PreparedGemmInput`**: Because `PreparedGemmInput` uses `mutable` plane buffers and `lowrank_vx_cache` without internal mutexes, lazy materialization is designed for single-threaded / single-caller sequential reuse across objects and ASIDs. Concurrent multi-threaded sharing of the same `const PreparedGemmInput` without external synchronization (or pre-materializing required planes beforehand) is not thread-safe.
2. **Narrow `K = 1` Amortization Ceiling**: At `cols = 512, K = 1` on `os_page_meta_cow`, building a single 513-element `int64_t` prefix sum takes only a few microseconds relative to 8 × 32 tile dispatches, so reuse speedup stays near break-even (`0.99×–1.05×`, within normal host CPU jitter). Gains are largest at `K = 8`, on stride-2/stride-4 codecs (`1.13×–1.18×`), and on shared-basis `ExactLowRank` (`1.53×`).
3. **Unbounded `lowrank_vx_cache` Per `PreparedGemmInput`**: `lowrank_vx_cache` grows with the number of distinct low-rank bases queried against a single `PreparedGemmInput` instance. In typical inference batches a `PreparedGemmInput` is short-lived per input activation `X`, but long-lived reuse across thousands of distinct bases would require an eviction bound.
4. **CPU Functional Reference Only**: All timings are single-threaded host CPU measurements; no CUDA/GPU kernel execution or device-side cache synchronization is validated here.
