# Hybrid Multi-Codec CVAS & Direct Batched GEMM (Phase B/C/D Integration)

## 1. Bottlenecks Identified in PR #9 and Motivation

In PR #9 (`docs/gno-cvas-results.json`), the initial `GnoCvasAdapter` supported only `kRaw` and `kNeural` (`kCoordinateModel` / `kEntropyModel`) page codecs and single-vector `matvec` ($K=1$). Empirical evaluation across 10 workloads exposed four concrete bottlenecks:

1. **Low-rank INT8 matrices (`lowrank_rank2_int8`)**: Coordinate models failed to compress (`130,308 B` vs `131,072 B` raw, `0.06x` CPU speed, `1.01x` simulated 16 MiB GPU speedup).
2. **Interleaved BF16/FP16 tensors (`nn_tensor_bf16_bytes`)**: Stride-2 mantissa/exponent interleaving degraded compression (`78,095 B` vs `Dfl4K` `19,599 B`).
3. **General-purpose source/docs (`real_src_storage`, `real_doc_contract`)**: Fell back to uncompressed `Raw` (`1.00x`).
4. **Zero-predictor sparse weights (`nn_weights_int8_pruned`, `sparse_1pct`) & Batched GEMM ($K > 1$)**: Redundant per-segment `BitProgram` evaluation on zero-predictor pages held `nn_weights_int8_pruned` to `0.39x` on CPU, and $K > 1$ batched queries could not reuse input projections.

This milestone adds a self-contained, page-local hybrid lossless codec suite (`include/nse/gno_hybrid_codec.h`), Pareto-aware auto-admission (`admit_hybrid_object`), zero-`BitProgram` fast-path execution, and direct batched GEMM (`submit_gemm_job` + `GnoOpcode::DirectGemm`) on top of `GnoCvasAdapter`, preserving 100% backward compatibility with all existing APIs, wire formats v1–v5, and PR #9 tests.

Implementation sources:
- [Backward-compatible ABI extensions (`kGnoCodec*`, `GnoOpcode::DirectGemm`)](../include/nse/gno_abi.h)
- [Page-local hybrid codecs (`BlockLz`, `BytePlaneLz`, `SparsePage`, `ExactLowRankPage`) and direct GEMM kernels](../include/nse/gno_hybrid_codec.h)
- [Hybrid CVAS auto-admission, CoW re-encoding, and batched GEMM tile scheduler](../include/nse/gno_cvas.h)
- [Unit, corruption, boundary, INT64 overflow, and 128-seed oracle test suite](../tests/test_gno_hybrid_cvas.cpp)
- [10-workload PR #9 vs Hybrid benchmark](../tools/gno_hybrid_bench.cpp) and [evaluation harness](../tools/phase_d_hybrid_eval.py)
- [Reproducible measurement data](gno-hybrid-results.json)

## 2. Mathematical Formulation

### Theorem 1 (Exact Integer Skeleton Low-Rank Identity with Zero Rounding Error)

For a row-aligned page submatrix $M \in \mathbb{Z}^{R_p \times C}$ ($M_{i,j} \in [-128, 127]$) and a shared rank-$r$ ($1 \le r \le 4$) pivot-row basis $V \in \mathbb{Z}^{r \times C}$ with exact integer denominator $D > 0$, define exact integer row weights $U \in \mathbb{Z}^{R_p \times r}$ and exact scaled sparse residuals:
$$\Delta_{i,j} = D \cdot M_{i,j} - \sum_{t=0}^{r-1} U_{i,t} V_{t,j}.$$
Then for **every** input matrix $X \in \mathbb{Z}^{C \times K}$ ($K \ge 1$):
$$D \cdot (M X)_{i,k} = \sum_{t=0}^{r-1} U_{i,t} \underbrace{\left(\sum_{j=0}^{C-1} V_{t,j} X_{j,k}\right)}_{P_{t,k}} + \sum_{(i,j) \in \text{supp}(\Delta)} \Delta_{i,j} X_{j,k}.$$
Because every term $D \cdot M_{i,j}$ is an integer multiple of $D$, the right-hand side is guaranteed to be divisible by $D$ in $\mathbb{Z}$ with zero remainder. Computing $P = V X$ once per job reduces total MACs across an $R \times C$ matrix from $R C K$ to $(r(R + C) + |\text{supp}(\Delta)|) K$. With $|U_{i,t}| \le 10^7$, $|\Delta_{i,j}| \le 10^7$, $r \le 4$, and $C \le 4096$, the intermediate sum is bounded by $2.7 \times 10^{15} \ll 2^{63}-1$, preventing `int64_t` overflow. $\square$

### Theorem 2 (Total-Capacity Accounting for Shared Basis Adoption)

`admit_hybrid_object` adopts `kGnoCodecLowRankPage` and retains the shared basis $V$ (`byte_size = 16 + r * cols`) **only** if:
$$|V|_{\text{bytes}} + \sum_{p=0}^{M-1} C_p^{\text{with-LR}} < \sum_{p=0}^{M-1} C_p^{\text{no-LR}}.$$
Every page retains independent 4 KiB CoW mutability: `update_page_cow` re-encodes only the mutated page against all 6 codecs (`Neural`, `SparsePage`, `LowRankPage` against the shared basis, `BytePlaneLz`, `BlockLz`, `Raw`), absorbing localized mutations into sparse $\Delta$ or switching that single page's codec cleanly. $\square$

## 3. Empirical Evaluation: PR #9 vs Hybrid Multi-Codec CVAS (10 Workloads)

Executed on Linux x86_64 (GCC 12.2.0 `-O3`, 0 oracle mismatches across $K=1$, $K=8$, and post-CoW/compaction checks) via `python3 tools/phase_d_hybrid_eval.py ./build-hyb-rel/nse_gno_hybrid_bench . docs/gno-hybrid-results.json`.

> **Evidence boundary:** `PR9_B`, `HybB` (arena payload + shared basis), `Dfl4K`, and `Zstd` are exact deterministic byte counts. `CPU K=1` and `CPU K=8` are measured host CPU wall-clock speedups vs dense `int8×int8→int64` GEMM. `GPU 16M Sim` is an **explicitly hypothetical analytical simulation**, NOT a physical CUDA timing.

| Workload | Raw (B) | PR #9 (B) | Hybrid Total (B) | Dfl4K (B) | Zstd (B) | Dominant Codec | CPU K=1 | CPU K=8 | GPU 16M Sim |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `lowrank_rank2_int8` | 131,072 | 130,308 | **2,256** | 8,320 | 2,212 | `LowRank` | **17.36x** | **30.59x** | **28.98x** |
| `nn_tensor_bf16_bytes` | 131,072 | 78,095 | **14,334** | 19,599 | 9,562 | `BytePlaneLz` | 0.06x | 0.22x | **8.90x** |
| `sparse_1pct` | 131,072 | 3,956 | **3,956** | 7,271 | 3,976 | `Neural` (0-prog) | **16.94x** | **30.85x** | **29.53x** |
| `nn_weights_int8_pruned` | 131,072 | 19,769 | **19,769** | 22,593 | 16,959 | `Neural` (0-prog) | **4.93x** | **7.54x** | **6.52x** |
| `os_page_meta_cow` | 131,072 | 3,953 | **3,953** | 11,098 | 4,496 | `Neural` | **1.87x** | **3.10x** | **29.55x** |
| `structured_coord_affine` | 131,072 | 0 | **0** | 3,808 | 1,595 | `Neural` | **11.51x** | **7.64x** | **43.34x** |
| `frequent_update_trace` | 65,536 | 0 | **0** | 1,600 | 563 | `Neural` | **10.97x** | **7.73x** | **28.98x** |
| `real_src_storage` | 25,344 | 25,344 | **13,368** | 9,691 | 7,501 | `BlockLz` | 0.06x | 0.21x | 1.90x |
| `real_doc_contract` | 17,664 | 17,664 | **12,775** | 8,705 | 7,136 | `BlockLz` | 0.06x | 0.21x | 1.39x |
| `random_incompressible` | 131,072 | 131,072 | **131,072** | 131,904 | 131,085 | `Raw` | 0.07x | 0.23x | 1.00x |

### Honest Failure Modes & Trade-Offs

1. **Byte-aligned `BlockLz` vs entropy-coded `Dfl4K`/`Zstd` on text:** On `real_src_storage` and `real_doc_contract`, `BlockLz` cuts storage by 28–47% vs PR #9 (`Raw`) while preserving 4 KiB random access and simple branch-light decoding, but remains 38–47% larger than `Dfl4K` because it omits Huffman/FSE entropy coding.
2. **Checked-fallback CPU overhead on non-direct codecs (`0.06x–0.23x`):** `BlockLz`, `BytePlaneLz`, and `Raw` pages still require full 4 KiB page decoding + CRC-32 per tile on CPU, though batching $K=8$ amortizes per-tile decode cost by ~3.5× (`0.06x → 0.22x`).
3. **Low-rank row-alignment constraint:** `ExactLowRankPage` requires `cols <= 4096` and `4096 % cols == 0` so every row in a page is complete; odd shapes (`17×4097`, `3×5000`) fall back cleanly to `SparsePage`/`BlockLz`/`Neural`/`Raw`.

## 4. H / T / D / C / U Validation Protocol

- **H (Falsifiable Hypothesis):** Adding `BlockLz`, `BytePlaneLz`, `SparsePage`, `ExactLowRankPage`, zero-`BitProgram` fast path, and batched GEMM ($K \ge 1$) to `GnoCvasAdapter` eliminates PR #9's compression failures on low-rank, BF16, and source/doc workloads and achieves $> 4\times$ CPU direct GEMM speedup on sparse and low-rank workloads with 0 oracle mismatches and 0 regressions on existing tests.
- **T (Minimal Verification):**
  - `nse_gno_hybrid_cvas_tests`: Round-trip + corruption rejection for all 4 new codecs, `LowRankPage` + `SparsePage` direct batched GEMM ($K=1, 4, 16$), `DirectGemm` command ring opcode, CoW updates creating non-zero $\Delta$ residuals, sliding compaction, 4 odd shapes (`1×1`, `3×5000`, `17×4097`, `64×256`), INT64 overflow (`> INT32_MAX`), and **128 seeded hybrid lifecycle traces** (1,536 random CoW/GEMM/compaction/read operations).
  - Full Release CTest (`28/28` PASS) and Debug + ASan/UBSan (`-DNSE_SANITIZE=ON`, 0 errors).
- **D (Decision):** **PASS** for CPU functional exactness, compression gains, direct batched GEMM speedups, and sanitizer cleanliness; **UNCERTAIN** for physical GPU CUDA kernel timings.
- **C / U (Competing Hypotheses & Uncertainties):** Host CPU timings reflect single-threaded scalar C++17 execution; physical GPU warp-level `BlockLz`/`BytePlaneLz` decode throughput and Tensor Core tile utilization remain unmeasured without GPU hardware.
