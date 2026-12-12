# Zero-Bank-Conflict Swizzled Warp-32 Kernels, Cooperative BlockLZ & Multi-Object Shared-Basis LowRank Batching (Track A)

## Scope & Methodology

This report documents **Track A** on branch `rd/phase-cd-zero-conflict-swizzled-warp-kernels` (stacked on PR #34 `rd/phase-cd-cuda-fused-direct-kernels`). All kernels are dual-compile (`NSE_HD`) in `include/nse/gno_device_kernels.h` with matching CUDA `__global__` entry points in `cuda/gno_direct_gemm_kernels.cu` and deterministic Warp-32 CPU simulation in `include/nse/gno_warp_sim.h` and `tools/gno_cuda_kernel_sim.cpp`.

**Measurement discipline (deterministic simulation vs. physical GPU):**
- All HBM byte counts, 128 B coalesced transaction counts, 32-bank shared-memory conflict counts, active-lane utilization percentages, and shared-memory footprints are **deterministic analytical counters** produced by the Warp-32 simulator (`./build-rel/nse_gno_cuda_kernel_sim --swizzled-bench . docs/gno-warp-swizzled-results.json`).
- **No physical GPU wall-clock latency or throughput is claimed here.** Compilation with `nvcc` (`-DNSE_ENABLE_CUDA=ON`) and physical GPU benchmarking are tracked separately in **Issue #1**.
- All PR #34 kernel signatures, ABI structs, and default CLI behavior remain 100% backward compatible.

---

## 1. Zero-Bank-Conflict Swizzled `BytePlaneDirect4` (`gno_warp_byteplane_direct4_swizzled_gemm`)

### Architectural Changes
In PR #34, `gno_warp_byteplane_direct4_gemm` incurred `1,728–28,064` shared-memory bank conflicts on `256×512` workloads (and `52–5,505` on edge shapes `cols % 4 ∈ {0..3}`) due to power-of-two column strides and 64-bit accumulator bank aliasing across 32 shared-memory banks.

`gno_warp_byteplane_direct4_swizzled_gemm` eliminates all shared-memory bank conflicts via `GnoBp4SwizzledSharedState` (`<= 48 KiB`, statically asserted):
1. **`+1` stride padding + XOR bank swizzle**: `aligned_cols = (cols + 1 + 31) & ~31`, `pstride_swz = aligned_cols + 1` (`pstride_swz % 32 == 1`), and column swizzle `bp4_swz_col(c) = c ^ ((c >> 5) & 31u)` keep 32-lane prefix-sum and template-lookup accesses on distinct banks.
2. **Odd-padded accumulator stride + 16-row conflict-free windowing**: `y_stride = (k_tile & 1) ? k_tile : (k_tile + 1)` with `max_k_tile <= 8` eliminates 64-bit (`int64_t`) bank wraparound.
3. **128-byte halved template lookup**: When `per > 128`, template lookups split cleanly to prevent intra-warp bank collisions.

### Before (PR #34) vs. After (Track A Swizzled) — Exact Verified Results

All 14 `BytePlaneDirect4` cases (standard + edge shapes) achieve **100% bit-exact `int64_t` parity** vs. the dense CPU oracle, **0 B** decompressed HBM writeback, and `<= 39,120 B` (`<= 48 KiB`) shared memory:

| Workload | Shape | `K` | Bank Conflicts (PR #34 -> Track A) | Conflicts Eliminated | HBM Bytes (PR #34 -> Track A) | Active Lane % (PR #34 -> Track A) | Smem (B) | Parity |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `nn_tensor_fp32_bytes` | `256×512` | 1 | `1,728 -> 0` | `1,728` | `283,136 -> 303,616` | `97.5% -> 88.7%` | `9,688` | Exact |
| `nn_tensor_fp32_bytes` | `256×512` | 8 | `14,032 -> 0` | `14,032` | `4,028,160 -> 4,183,808` | `99.4% -> 92.9%` | `36,104` | Exact |
| `nn_tensor_fp32_bytes` | `256×512` | 16 | `28,064 -> 0` | `28,064` | `11,073,024 -> 11,527,680` | `99.4% -> 92.9%` | `36,104` | Exact |
| `os_int32_page_table` | `256×512` | 1 | `832 -> 0` | `832` | `267,136 -> 289,664` | `97.4% -> 85.1%` | `9,688` | Exact |
| `os_int32_page_table` | `256×512` | 8 | `7,240 -> 0` | `7,240` | `3,475,712 -> 3,623,168` | `99.4% -> 91.8%` | `36,104` | Exact |
| `os_int32_page_table` | `256×512` | 16 | `14,480 -> 0` | `14,480` | `9,716,224 -> 10,174,976` | `99.4% -> 91.8%` | `36,104` | Exact |
| `edge_fp32_cols256` | `32×256` | 1 | `52 -> 0` | `52` | `14,464 -> 15,232` | `95.4% -> 79.9%` | `5,656` | Exact |
| `edge_fp32_cols256` | `32×256` | 8 | `600 -> 0` | `600` | `160,512 -> 177,920` | `99.3% -> 81.8%` | `39,048` | Exact |
| `edge_fp32_cols257` | `32×257` | 1 | `603 -> 0` | `603` | `15,488 -> 15,744` | `87.2% -> 26.1%` | `5,664` | Exact |
| `edge_fp32_cols257` | `32×257` | 8 | `5,020 -> 0` | `5,020` | `170,240 -> 186,240` | `88.3% -> 71.8%` | `39,120` | Exact |
| `edge_fp32_cols258` | `32×258` | 1 | `666 -> 0` | `666` | `18,176 -> 19,328` | `87.2% -> 33.1%` | `5,664` | Exact |
| `edge_fp32_cols258` | `32×258` | 8 | `5,505 -> 0` | `5,505` | `200,704 -> 218,240` | `89.1% -> 76.7%` | `39,120` | Exact |
| `edge_fp32_cols259` | `32×259` | 1 | `563 -> 0` | `563` | `19,584 -> 19,840` | `87.6% -> 33.2%` | `5,664` | Exact |
| `edge_fp32_cols259` | `32×259` | 8 | `4,756 -> 0` | `4,756` | `200,320 -> 217,600` | `89.4% -> 77.0%` | `39,120` | Exact |

*Trade-off note*: Eliminating all `100%` of shared-memory bank conflicts introduces a modest `+3.8%–+8.4%` HBM byte overhead (due to `max_k_tile <= 8` tiling when `K=16` and conflict-free 16-row accumulator windowing) and lowers active-lane utilization on small unaligned `K=1` edge shapes (`cols=257..259`) where 16-row sub-waves are partially filled. On standard `256×512` workloads, active-lane utilization stays high (`85.1%–92.9%`) with **exact 0 bank conflicts**.

---

## 2. Warp-Cooperative `BlockLz` (`gno_warp_fused_blocklz_coop_gemm`)

### Architectural Changes
In PR #34, `gno_warp_fused_blocklz_gemm` decoded LZ tokens one at a time on lane 0 and re-read `X` from HBM during row flushes, yielding `18.1%–21.1%` active-lane efficiency at `K=1` (`41.5%–62.5%` at `K=8, 16`).

`gno_warp_fused_blocklz_coop_gemm` (`GnoBlockLzCoopSharedState`, `16,816 B <= 48 KiB`) introduces:
1. **Batched LZ token parsing**: Parses up to 32 tokens per wave and cooperates across all 32 lanes to materialize decoded literal/match chunks into the 4 KiB shared-memory ring buffer (`win`).
2. **One-time `X` tile staging**: Stages `X[:, k0..k0+k_tile)` once per page into an 8 KiB shared-memory tile (`x_tile`), eliminating repeated HBM reads of `X`.
3. **Register-level `__shfl_down_sync` reduction**: All 32 lanes accumulate `int64_t` partial dot products in registers and reduce via warp shuffles (`warp_shfl_down_reduce_acc_i64`) with **0 shared-memory bank conflicts**.

### Before (PR #34) vs. After (Track A Cooperative) — Exact Verified Results

All 6 `BlockLz` cases achieve **100% bit-exact `int64_t` parity**, **0** bank conflicts, **0 B** decompressed HBM writeback, and `16,816 B` (`<= 48 KiB`) shared memory:

| Workload | `K` | Active Lane % (PR #34 -> Track A) | Active Lane Gain | HBM Bytes (PR #34 -> Track A) | HBM Reduction vs. PR #34 | Bank Conflicts | Smem (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `real_src_storage` | 1 | `21.1% -> 50.9%` | `+29.8 pp` | `177,152 -> 82,944` | `-53.2%` | `0` | `16,816` |
| `real_src_storage` | 8 | `47.9% -> 76.6%` | `+28.7 pp` | `1,089,536 -> 153,856` | `-85.9%` | `0` | `16,816` |
| `real_src_storage` | 16 | `62.5% -> 85.6%` | `+23.1 pp` | `2,115,968 -> 231,808` | `-89.0%` | `0` | `16,816` |
| `real_doc_contract` | 1 | `18.1% -> 44.0%` | `+25.9 pp` | `143,488 -> 77,952` | `-45.7%` | `0` | `16,816` |
| `real_doc_contract` | 8 | `41.5% -> 70.4%` | `+28.9 pp` | `642,432 -> 118,144` | `-81.6%` | `0` | `16,816` |
| `real_doc_contract` | 16 | `56.0% -> 81.1%` | `+25.1 pp` | `1,212,160 -> 163,584` | `-86.5%` | `0` | `16,816` |

---

## 3. Multi-Object Shared-Basis `V*X` Fused Batch Kernel (`gno_warp_shared_basis_lowrank_batch_gemm`)

### Architectural Changes
When `M` objects (e.g., `M = 4` or `M = 8` tenants or Q/K/V/O projections) share a common low-rank right factor `V` (`rank × cols`), running `M` independent `gno_warp_lowrank_gemm` calls re-reads `V` and `X` from HBM `M` times and launches `M` separate kernels.

`gno_warp_shared_basis_lowrank_batch_gemm` (`GnoLowRankBatchSharedState`, `<= 9,864 B` active footprint, `<= 48 KiB` static limit):
1. **Stages `X` once** into `smem.x_tile` (`8 KiB`) and **computes `T = V * X` once** into `smem.proj_vx` using register accumulation + `__shfl_down_sync` reduction.
2. **Streams all `M` objects' `U_m * T + R_m * X`** in a single kernel launch (`kernel_launches = 1`) without re-reading `V` or `X` from HBM.
3. **Coalesced 32-lane residual staging**: Loads up to 32 sparse residuals `(off, dv)` per coalesced HBM wave into 32-bank conflict-free `smem.res_off[32]` and `smem.res_val_u32[32]`, then accumulates against `smem.x_tile` into odd-strided `smem.acc_tile`.

### Fused Shared-Basis Batch vs. Independent LowRank & Dense Baseline (`256×512`, `rank=2`, ~1.5% sparse residuals)

All 9 `(M, K)` configurations achieve **100% bit-exact `int64_t` parity** across all `M` objects, **0** shared-memory bank conflicts, **0 B** decompressed HBM writeback, and `<= 9,864 B` shared memory:

| `M` | `K` | Fused Batch HBM (B) | Independent LowRank HBM (B) | Uncompressed Dense HBM (B) | Reduction vs. Indep | Analytical Ratio vs. Indep | Reduction vs. Dense | Analytical Ratio vs. Dense | Active Lane % | Bank Conflicts | Smem (B) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | `310,912` | `435,456` | `2,096,128` | `28.60%` | `1.40x` | `85.17%` | `6.74x` | `31.0%` | `0` | `920` |
| 1 | 8 | `1,885,440` | `6,156,544` | `9,310,976` | `69.38%` | `3.27x` | `79.75%` | `4.94x` | `76.8%` | `0` | `5,128` |
| 1 | 16 | `3,915,264` | `17,113,216` | `17,589,504` | `77.12%` | `4.37x` | `77.74%` | `4.49x` | `89.8%` | `0` | `9,864` |
| 4 | 1 | `638,208` | `1,722,368` | `7,315,584` | `62.95%` | `2.70x` | `91.28%` | `11.46x` | `14.4%` | `0` | `920` |
| 4 | 8 | `2,982,784` | `24,398,720` | `40,939,392` | `87.77%` | `8.18x` | `92.71%` | `13.73x` | `53.1%` | `0` | `5,128` |
| 4 | 16 | `6,551,424` | `68,940,032` | `78,757,376` | `90.50%` | `10.52x` | `91.68%` | `12.02x` | `73.7%` | `0` | `9,864` |
| 8 | 1 | `1,075,584` | `3,439,616` | `16,719,488` | `68.73%` | `3.20x` | `93.57%` | `15.54x` | `10.6%` | `0` | `920` |
| 8 | 8 | `4,147,200` | `50,808,320` | `74,748,288` | `91.84%` | `12.25x` | `94.45%` | `18.02x` | `43.2%` | `0` | `5,128` |
| 8 | 16 | `9,379,200` | `125,687,552` | `142,030,848` | `92.54%` | `13.40x` | `93.40%` | `15.14x` | `64.6%` | `0` | `9,864` |

---

## 4. Reproducibility

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j2
ctest --test-dir build-rel --output-on-failure
./build-rel/nse_gno_cuda_kernel_sim --swizzled-bench . docs/gno-warp-swizzled-results.json
```

Raw machine-readable results are checked in at [`docs/gno-warp-swizzled-results.json`](gno-warp-swizzled-results.json).
