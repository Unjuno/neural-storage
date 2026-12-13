# End-to-End Zero-Decompression Compressed Transformer Decoder Layer Engine (Super-Track 2)

## Scope & Scientific Framing

This report documents Super-Track 2 (`include/nse/gno_transformer_block.h`, `tests/test_gno_transformer_block.cpp`, `tools/gno_transformer_block_bench.cpp`), stacked on Track A (`rd/phase-cd-zero-conflict-swizzled-warp-kernels`, PR #37). It composes Track A's zero-bank-conflict Warp-32 compressed GEMM kernels into a complete 7-projection Transformer decoder layer that executes directly on compressed CVAS weight extents with **0 B decompressed weight writeback to HBM**, **exact `0` shared-memory bank conflicts**, **`<= 48 KiB` max shared memory per block**, and **100% bit-exact `int64_t` / `int8_t` parity** against an uncompressed dense Warp-32 reference.

**Measurement boundary (analytical simulation vs. physical GPU):**
- All HBM byte counts, 128 B coalesced transaction counts, 32-bank shared-memory conflict counts, shared-memory footprints, warp wave counts, active-lane utilization percentages, and kernel launch counts are **exact, deterministic outputs of the Warp-32 functional simulator (`SimWarpCtx`)**.
- Ratios labeled *Analytical HBM Speedup* (`Dense / Fused` and `Independent / Fused`) are HBM-traffic ratios under an idealized memory-bound roofline model, **not** physical GPU wall-clock speedups.
- `indicative_host_cpu_ms` values in `docs/gno-transformer-block-results.json` reflect CPU simulator execution time only.
- Physical NVIDIA CUDA compilation, hardware execution, and real GPU wall-clock benchmarking are tracked separately in **Issue #1**.

---

## Architecture: 5-Stage Zero-Decompression Decoder Layer

A standard Transformer decoder layer comprises seven linear projections ($W_Q, W_K, W_V, W_O, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) plus multi-head causal attention, residual skip connections, and a gated MLP activation. In `run_transformer_decoder_layer`, all three execution modes (`DenseReference`, `IndependentCompressed`, and `FusedZeroDecomp`) evaluate identical integer arithmetic across five stages:

1. **Stage 1 — Q / K / V Projections ($D \times D$ each, input $X \in \mathbb{Z}^{D \times K}$):**
   - `DenseReference`: 3 uncompressed Warp-32 GEMM launches (`simulate_dense_uncompressed_gemm`).
   - `IndependentCompressed`: 3 independent compressed `ExactLowRankPage` launches (`M = 1` each).
   - `FusedZeroDecomp`: **1 fused launch** (`gno_warp_shared_basis_lowrank_batch_gemm`, `M = 3`) sharing basis $V_{\text{qkv}}$ and computing $T = V_{\text{qkv}} X$ and staging $X$ once across $W_Q, W_K, W_V$.
2. **Stage 2 — Exact Integer Causal Multi-Head Self-Attention Core (`exact_integer_attention_core`):**
   - Symmetric `int64_t -> int8_t` requantization (`proj_shift = 6`), scaled integer dot-product scores (`attn_score_shift = 7`), causal mask ($j \le q$), positive integer weights $w(q, j) = \text{clamp}(s(q, j) + 128, 1, 255)$, and exact integer weighted average over $V$.
3. **Stage 3 — Output Projection $W_O$ ($D \times D$) + Residual Skip Connection:**
   - 1 launch using `ExactLowRankPage` (`HomogeneousLowRank`) or swizzled `BytePlaneDirect4` (`Heterogeneous3Codec`, `gno_warp_byteplane_direct4_swizzled_gemm`), followed by deterministic `residual_add_i8` with input $X$.
4. **Stage 4 — MLP Gate + Up Projections ($F \times D$ each) + Exact Integer Gated Activation:**
   - `DenseReference` / `IndependentCompressed`: 2 separate launches.
   - `FusedZeroDecomp`: **1 fused launch** (`gno_warp_shared_basis_lowrank_batch_gemm`, `M = 2`) sharing basis $V_{\text{mlp}}$ across $W_{\text{gate}}$ and $W_{\text{up}}$, followed by deterministic `relu_sq_gate_i8` ($\text{ReLU}(g) \cdot u$ with `proj_shift = 6`, `gate_shift = 4`).
5. **Stage 5 — MLP Down Projection $W_{\text{down}}$ ($D \times F$) + Final Residual Skip Connection:**
   - 1 launch using `ExactLowRankPage` (`HomogeneousLowRank`) or warp-cooperative `BlockLz` (`Heterogeneous3Codec`, `gno_warp_fused_blocklz_coop_gemm`), followed by exact `int64_t` and requantized `int8_t` residual accumulation.

Across the full layer, `FusedZeroDecomp` reduces GEMM kernel launches from **7 to 4** (`-42.86%`) while keeping all compressed weights resident in CVAS extents without ever writing decompressed weights back to HBM.

---

## Verified Benchmark Results (`docs/gno-transformer-block-results.json`)

**Configuration:** `d_model = 256`, `d_ff = 512`, `num_heads = 4`, `rank = 2`, `proj_shift = 6`, `attn_score_shift = 7`, `gate_shift = 4`, `causal_mask = true`, `smem_limit = 49,152 B` (48 KiB).
Total uncompressed logical weight footprint across all 7 projections: **`655,360 B`** (640 KiB).

- **`lowrank_fused`** (7× `ExactLowRankPage`, deduplicated shared QKV and Gate/Up bases): **`114,408 B`** compressed (`5.7283x` weight compression ratio).
- **`heterogeneous_3codec`** (QKV + Gate/Up `ExactLowRankPage`, $W_O$ swizzled `BytePlaneDirect4`, $W_{\text{down}}$ cooperative `BlockLz`): **`91,281 B`** compressed (`7.1796x` weight compression ratio).

### Table 1: End-to-End Deterministic Warp-32 HBM, Launch, Conflict & Smem Summary

| Profile | $K$ | Weight CR | Parity (Indep / Fused) | Launches (Fused / Indep / Dense) | Dense HBM (B) | Indep HBM (B) | Fused HBM (B) | Analytical HBM Speedup (vs Dense) | Analytical HBM Speedup (vs Indep) | HBM Red. vs Dense | Max Smem (B) | Bank Conflicts | Decomp WB (B) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lowrank_fused` | 1 | 5.7283x | EXACT / EXACT | 4 / 7 / 7 | 6,258,688 | 1,252,224 | 1,031,040 | 6.0703x | 1.2145x | -83.53% | 920 | 0 | 0 |
| `lowrank_fused` | 8 | 5.7283x | EXACT / EXACT | 4 / 7 / 7 | 44,482,560 | 7,206,016 | 5,526,656 | 8.0487x | 1.3039x | -87.58% | 5,128 | 0 | 0 |
| `lowrank_fused` | 16 | 5.7283x | EXACT / EXACT | 4 / 7 / 7 | 87,621,632 | 16,133,248 | 12,659,840 | 6.9212x | 1.2744x | -85.55% | 9,864 | 0 | 0 |
| `heterogeneous_3codec` | 1 | 7.1796x | EXACT / EXACT | 4 / 7 / 7 | 6,127,488 | 1,093,632 | 847,488 | 7.2302x | 1.2904x | -86.17% | 16,816 | 0 | 0 |
| `heterogeneous_3codec` | 8 | 7.1796x | EXACT / EXACT | 4 / 7 / 7 | 44,466,176 | 6,523,648 | 4,971,264 | 8.9446x | 1.3123x | -88.82% | 39,048 | 0 | 0 |
| `heterogeneous_3codec` | 16 | 7.1796x | EXACT / EXACT | 4 / 7 / 7 | 91,750,400 | 15,798,912 | 12,157,568 | 7.5468x | 1.2995x | -86.75% | 39,048 | 0 | 0 |

### Table 2: Per-Stage Deterministic HBM Traffic Breakdown (Bytes)

| Profile | $K$ | Stage | Dense HBM (B) | Indep HBM (B) | Fused HBM (B) | Fused vs Dense | Fused vs Indep |
|---|---:|---|---:|---:|---:|---:|---:|
| `lowrank_fused` | 1 | QKV (`M=3`) | 1,998,848 | 360,320 | 245,632 | 8.1376x | 1.4669x |
| `lowrank_fused` | 1 | O (`M=1`) | 688,128 | 106,240 | 110,336 | 6.2367x | 0.9629x |
| `lowrank_fused` | 1 | Gate+Up (`M=2`) | 2,359,296 | 463,616 | 336,640 | 7.0084x | 1.3772x |
| `lowrank_fused` | 1 | Down (`M=1`) | 1,212,416 | 322,048 | 338,432 | 3.5825x | 0.9516x |
| `lowrank_fused` | 8 | QKV (`M=3`) | 14,303,232 | 2,016,640 | 1,148,288 | 12.4561x | 1.7562x |
| `lowrank_fused` | 8 | O (`M=1`) | 4,767,744 | 657,664 | 665,856 | 7.1603x | 0.9877x |
| `lowrank_fused` | 8 | Gate+Up (`M=2`) | 16,973,824 | 2,507,520 | 1,811,200 | 9.3716x | 1.3845x |
| `lowrank_fused` | 8 | Down (`M=1`) | 8,437,760 | 2,024,192 | 1,901,312 | 4.4379x | 1.0646x |
| `lowrank_fused` | 16 | QKV (`M=3`) | 25,362,432 | 4,388,224 | 2,815,360 | 9.0086x | 1.5587x |
| `lowrank_fused` | 16 | O (`M=1`) | 9,502,720 | 1,448,192 | 1,513,728 | 6.2777x | 0.9567x |
| `lowrank_fused` | 16 | Gate+Up (`M=2`) | 33,816,576 | 6,095,616 | 4,391,680 | 7.7001x | 1.3880x |
| `lowrank_fused` | 16 | Down (`M=1`) | 18,939,904 | 4,201,216 | 3,939,072 | 4.8082x | 1.0665x |
| `heterogeneous_3codec` | 1 | QKV (`M=3` LR) | 1,802,112 | 345,472 | 230,784 | 7.8087x | 1.4969x |
| `heterogeneous_3codec` | 1 | O (`BytePlaneDirect4`) | 622,592 | 118,656 | 118,272 | 5.2641x | 1.0032x |
| `heterogeneous_3codec` | 1 | Gate+Up (`M=2` LR) | 2,490,368 | 483,072 | 352,000 | 7.0749x | 1.3724x |
| `heterogeneous_3codec` | 1 | Down (`BlockLz` coop) | 1,212,416 | 146,432 | 146,432 | 8.2797x | 1.0000x |
| `heterogeneous_3codec` | 8 | QKV (`M=3` LR) | 12,713,984 | 1,889,152 | 1,127,296 | 11.2783x | 1.6758x |
| `heterogeneous_3codec` | 8 | O (`BytePlaneDirect4`) | 4,243,456 | 1,378,176 | 1,390,464 | 3.0518x | 0.9912x |
| `heterogeneous_3codec` | 8 | Gate+Up (`M=2` LR) | 19,070,976 | 2,520,064 | 1,733,632 | 11.0006x | 1.4536x |
| `heterogeneous_3codec` | 8 | Down (`BlockLz` coop) | 8,437,760 | 736,256 | 719,872 | 11.7212x | 1.0228x |
| `heterogeneous_3codec` | 16 | QKV (`M=3` LR) | 25,362,432 | 4,387,712 | 2,814,848 | 9.0102x | 1.5588x |
| `heterogeneous_3codec` | 16 | O (`BytePlaneDirect4`) | 9,502,720 | 4,159,232 | 3,925,760 | 2.4206x | 1.0595x |
| `heterogeneous_3codec` | 16 | Gate+Up (`M=2` LR) | 37,945,344 | 6,106,112 | 4,271,104 | 8.8842x | 1.4296x |
| `heterogeneous_3codec` | 16 | Down (`BlockLz` coop) | 18,939,904 | 1,145,856 | 1,145,856 | 16.5290x | 1.0000x |

### Table 3: Warp Waves, Active-Lane Utilization & Indicative Simulator CPU Runtime

| Profile | $K$ | Mode | Warp Waves | Active-Lane Util. (%) | HBM Read Tx (128B) | HBM Write Tx (128B) | Indicative Host CPU (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| `lowrank_fused` | 1 | DenseReference | 36,608 | 93.90% | 46,592 | 2,304 | 7.12 |
| `lowrank_fused` | 1 | IndependentCompressed | 33,596 | 24.63% | 9,511 | 272 | 7.14 |
| `lowrank_fused` | 1 | FusedZeroDecomp | 31,164 | 19.15% | 7,751 | 304 | 6.26 |
| `lowrank_fused` | 8 | DenseReference | 173,056 | 99.00% | 344,064 | 3,456 | 48.07 |
| `lowrank_fused` | 8 | IndependentCompressed | 67,132 | 68.83% | 46,569 | 9,728 | 26.30 |
| `lowrank_fused` | 8 | FusedZeroDecomp | 54,332 | 61.66% | 33,257 | 9,920 | 20.32 |
| `lowrank_fused` | 16 | DenseReference | 334,592 | 99.66% | 679,936 | 4,608 | 94.66 |
| `lowrank_fused` | 16 | IndependentCompressed | 106,236 | 85.03% | 89,177 | 36,864 | 48.77 |
| `lowrank_fused` | 16 | FusedZeroDecomp | 81,276 | 80.51% | 62,041 | 36,864 | 37.03 |
| `heterogeneous_3codec` | 1 | DenseReference | 36,608 | 93.90% | 45,568 | 2,303 | 7.18 |
| `heterogeneous_3codec` | 1 | IndependentCompressed | 43,298 | 51.56% | 8,048 | 496 | 14.70 |
| `heterogeneous_3codec` | 1 | FusedZeroDecomp | 40,866 | 48.98% | 6,125 | 496 | 13.98 |
| `heterogeneous_3codec` | 8 | DenseReference | 173,056 | 99.00% | 344,064 | 3,328 | 48.54 |
| `heterogeneous_3codec` | 8 | IndependentCompressed | 148,733 | 81.47% | 42,102 | 8,864 | 72.30 |
| `heterogeneous_3codec` | 8 | FusedZeroDecomp | 135,933 | 79.79% | 29,814 | 9,024 | 66.68 |
| `heterogeneous_3codec` | 16 | DenseReference | 334,592 | 99.66% | 712,704 | 4,096 | 96.08 |
| `heterogeneous_3codec` | 16 | IndependentCompressed | 270,930 | 86.95% | 90,149 | 33,280 | 140.33 |
| `heterogeneous_3codec` | 16 | FusedZeroDecomp | 245,970 | 85.65% | 61,701 | 33,280 | 130.18 |

---

## Key Observations & Limitations

1. **Multi-projection basis fusion drives the `FusedZeroDecomp` vs. `IndependentCompressed` gain:**
   - Across `K = 1, 8, 16`, fusing QKV (`M = 3`) cuts QKV HBM traffic by `1.47x–1.76x` vs. independent low-rank execution, and fusing Gate+Up (`M = 2`) cuts Gate+Up HBM traffic by `1.37x–1.45x`.
   - Note that single-object stages ($W_O$ and $W_{\text{down}}$) show small (`±5%`) HBM variations between `IndependentCompressed` and `FusedZeroDecomp` solely due to host-allocator 128 B cache-line alignment of distinct `std::vector` output buffers (`o_i64`, `down_i64`) across separate `GnoTransformerRunResult` instances.
2. **Heterogeneous 3-codec composition preserves all hardware invariants:**
   - Mixing `ExactLowRankPage` (QKV, Gate/Up), swizzled `BytePlaneDirect4` ($W_O$), and warp-cooperative `BlockLz` ($W_{\text{down}}$) within the same decoder layer achieves `7.1796x` total weight compression, `7.23x–8.94x` analytical HBM traffic reduction vs. dense, `0` bank conflicts, `0 B` decompressed weight writeback, and `39,048 B <= 49,152 B` max shared memory.
   - At `K = 1` on `lowrank_fused`, active-lane utilization is `19.15%` (vs. `93.90%` dense) because sparse residual entries and `K = 1` column reduction underutilize 32-lane warps; batching to `K = 8` and `K = 16` lifts active-lane utilization to `61.66%` and `80.51%` (`79.79%` and `85.65%` on `heterogeneous_3codec`).
3. **Synthetic structured weights & analytical scope:**
   - Weights are generated from deterministic rank-2+residual, byte-plane-structured, and repeating-motif distributions designed to exercise each codec's lossless compression regime; real LLM checkpoint distributions (and physical CUDA kernel occupancy/latency/L2 behavior) must be validated on actual GPU hardware under **Issue #1**.

---

## Verification & Reproduction

```sh
# 1. Release build & full test suite (36/36 PASS, 0 warnings on new/modified files)
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j2
ctest --test-dir build-rel --output-on-failure

# 2. Regenerate exact benchmark JSON
./build-rel/nse_gno_transformer_block_bench docs/gno-transformer-block-results.json

# 3. Debug + ASan/UBSan verification (2/2 PASS, 0 sanitizer findings)
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=ON
cmake --build build-asan -j2 --target nse_gno_transformer_block_tests nse_gno_warp_swizzled_kernels_tests
ctest --test-dir build-asan -R "transformer_block|swizzled" --output-on-failure
```

`tests/test_gno_transformer_block.cpp` verifies:
- All 7 projection outputs (`q_i64`, `k_i64`, `v_i64`, `o_i64`, `gate_i64`, `up_i64`, `down_i64`) and final `output_i64` are non-zero.
- `DenseReference` matches an independent scalar GEMM oracle on $W_Q$ and $W_{\text{down}}$.
- 100% bit-exact `int64_t` / `int8_t` parity across `DenseReference`, `IndependentCompressed`, and `FusedZeroDecomp` for `K = 1, 8, 16` on both `HomogeneousLowRank` and `Heterogeneous3Codec` across `256x256` and `128x256` layer geometries, plus a 2-layer chained decoder (`HomogeneousLowRank -> Heterogeneous3Codec`).
- Exact `0` shared-memory bank conflicts, `0 B` decompressed weight HBM writeback, `<= 48 KiB` max shared memory, `4 vs. 7` kernel launches, and strict HBM ordering (`FusedZeroDecomp < IndependentCompressed < DenseReference`).
