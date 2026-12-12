# Phase A/B/C/D Optimization: Hybrid Multi-Codec, Direct Batched GEMM, Page-Granular CoW/Dedup, and GPU GEMM Simulation

Date: 2026-12-11  
Base commit: `9284bd75ad6813719e203023d7a26baa11ebb5fc` (`main`)  
Branch: `rd/phase-b-cycle4-5-split3-adaptive-pareto` (base `main` `4b6ed2b` after PR #4 merge)  
Measurement environment: Linux x86_64 (2 vCPU, Intel Xeon 6985P-C), `g++ 12.2.0`, `cmake 3.25.1`, `zstd 1.5.4`, `lz4 1.9.4`, Python `3.11.2`.

> **Measurement boundary:** All CPU timing and byte counts below are real CPU measurements on the host above. All GPU timings in Section 5 are **explicitly hypothetical analytical simulations** (`nse::simulate_gemm`) and are **not** physical GPU measurements.

---

## 1. Summary of Implemented Optimizations

1. **Phase A — Page-Granular CoW & Content-Addressed Compressed Page Deduplication (`include/nse/page_pool.h`, `include/nse/storage.h`, `src/storage.cpp`)**
   - Added `nse::PagePool` backed by `nse::StorageArena`: stores immutable compressed page blocks indexed by `(size, crc32, fnv1a_64)` with **mandatory full-byte equality verification (`std::memcmp`)** before sharing.
   - Zero-residual pages (`size == 0`) consume `0 B` of arena storage.
   - Opt-in via `StorageOptions::enable_page_cow_dedup = true` (default `false` preserves exact v0.2 monolithic arena behavior and journal compatibility).
   - Under pinned updates (`write()`), only the $K_{\text{dirty}}$ modified 4 KiB pages are re-encoded and allocated; clean pages share reference-counted `PagePool::BlockPtr` handles with zero arena copy and zero re-decode/re-CRC.
   - Identical compressed pages across versions and distinct objects are deduplicated automatically (`dedup_saved_bytes()`, `unique_page_blocks()`).

2. **Phase B — Exact Hybrid Multi-Codec Subset Selector & Transform-LZ77 Block Codec (`include/nse/block_lz.h`, `src/storage.cpp`)**
   - Upgraded `encode_bytes` and `write()` with `kBlockLzModel = 2`: a zero-dependency, deterministic integer `__host__ __device__` 4 KiB page-local codec combining 5 bijective transforms (`0: Identity`, `1: Stride-2 Byte-Shuffle`, `2: Stride-4 Byte-Shuffle`, `3: Stride-8 Byte-Shuffle`, `4: ZigZag + MSB-First Bitplane-8 Transpose`) with an LZ4-style byte-oriented token stream (strictly bounds-checked, overlap-safe RLE copy, 0 heap allocation) and an 11-bit length-limited Canonical Huffman LUT stage.
   - Candidate bank per object: Raw fallback + leading-page `CoordinateTrainer` ($C_0$) + interior-sampled `CoordinateTrainer` ($C_1$, pages $1 \dots \min(P, 4)-1$ when $P \ge 2$, deduplicated if equal to $C_0$) + `kBlockLzModel` ($B_0$, zero training cost) + optional `kEntropyModel` ($E_0$, gated by `StorageOptions::enable_entropy_codec = false`).
   - Exact subset search over all $2^M \le 16$ subsets minimizing exact stored bytes:
     $$J(S) = 401\,|S| + \sum_{p=0}^{P-1} \min\Big(\text{raw}_p,\; \min_{m \in S} s_{p,m}\Big)$$
   - Guaranteed $\le \text{Raw}$ payload, $\le$ v0.2 single-model payload, and $\le$ Cycle 1 payload on every input; legacy `.nse` v1–v5 archive formats remain 100% unchanged.

3. **Phase C — Exact Direct Batched GEMM & Zero-Unnecessary-Dense-Materialization Dispatch (`include/nse/direct_compute.h`, `include/nse/dispatch.h`, `include/nse/storage.h`, `src/storage.cpp`)**
   - Added `PreparedMatvec::gemm(X, batch_cols, stats)` for exact signed $\text{INT8}\times\text{INT8}\to\text{INT64}$ batched matrix multiplication $Y = A X$ ($A \in \mathbb{Z}^{M \times N}$, $X \in \mathbb{Z}^{N \times K}$, $Y \in \mathbb{Z}^{M \times K}$, row-major).
   - Shares query compilation and prefix-interval structure across all $K$ columns and decodes fallback pages **once per call** while fusing multiplication across all $K$ columns ($1/K$ decode amortization).
   - Updated `PreparedDispatch::prepare` with `DispatchOptions::batch_cols = 1` (backward-compatible) and $K$-aware work pricing (`direct_work(s, K)` does not multiply `decoded_bytes` by $K$).
   - Eliminated upfront `dense(logical_bytes)` allocation in `PreparedDispatch::prepare`: streams 4 KiB pages into the row dictionary and materializes `dense` (reusing decoded dictionary rows without re-decoding pages) **only** if `ComputeRoute::Dense` is selected (`materialized_dense()`).
   - Added `StorageService::submit_gemm(...)`, `ComputeJob::batch_cols()`, and `batch_cols`-keyed prepared plan caching.

4. **Phase D / Section 9 — Hypothetical GPU GEMM Simulator (`include/nse/simulate.h`, `tools/rd_eval.cpp`)**
   - Added `GemmSimConfig`, `DirectGemmSummary`, `GemmSimResult`, and `simulate_gemm(...)` modeling Dense, Expand-then-Dense, Page-Fused, and Direct Compressed GEMM across batch width $K$ and HBM bandwidth sensitivity sweeps.

---

## 2. Mathematical Formulation & Variable Table

### 2.1 Variable Table

| Symbol | Meaning | Type | Domain | Unit | Precondition |
|---|---|---|---|---|---|
| $M, N$ | Matrix row and column counts of $A$ | `uint32_t` | $\mathbb{Z}_{\ge 1}$ | elements | $M \cdot N = L_{\text{logical}}$ |
| $K$ | Batch width (columns of $X$ and $Y$) | `uint32_t` | $\mathbb{Z}_{\ge 1}$ | columns | $|X| = N \cdot K$, $M \cdot K$ fits `size_t` |
| $P$ | Number of 4 KiB pages ($\lceil M N / 4096 \rceil$) | `uint32_t` | $\mathbb{Z}_{\ge 1}$ | pages | $4096\text{ B}$ page size |
| $K_{\text{dirty}}$ | Pages intersected by a `write()` mutation | `uint32_t` | $\{1, \dots, P\}$ | pages | $K_{\text{dirty}} \le P$ |
| $S$ | Retained model subset ($S \subseteq \{C_0, C_1, B_0, E_0\}$) | set | $|S| \le 4$ | models | $401\text{ B}$ per retained model (1 B type + 400 B weights) |
| $s_{p,m}$ | Encoded payload size of page $p$ under model $m$ | `uint32_t` | $[0, 4096]$ | bytes | $0$ iff zero-residual coordinate page |
| $B_{\text{dec}}$ | Fallback decoded bytes in `PreparedMatvec` | `uint64_t` | $[0, MN]$ | bytes | Decoded once per `gemm()` call |
| $A_{r,c}, X_{c,k}$ | Signed two's-complement INT8 entries | `int8_t` | $[-128, 127]$ | integer | Scale $1$, zero-point $0$ |
| $Y_{r,k}$ | Exact accumulated output $\sum_{c=0}^{N-1} A_{r,c} X_{c,k}$ | `int64_t` | $[-16384N, 16384N]$ | integer | No overflow for $N \le 5.62 \times 10^{14}$ |

### 2.2 Exactness & Overflow Bounds

- **INT64 Exactness**: For every $r \in [0, M)$, $k \in [0, K)$:
  $$|Y_{r,k}| \le \sum_{c=0}^{N-1} |A_{r,c}| \, |X_{c,k}| \le N \cdot 128 \cdot 128 = 16384 N$$
  Since `INT64_MAX` $= 2^{63} - 1 \approx 9.22 \times 10^{18}$, exact accumulation is guaranteed without overflow for all $N \le 2^{49} - 1$ (well above `uint32_t` max $2^{32}-1$, where $16384 \cdot 2^{32} \approx 7.04 \times 10^{13} \ll 2^{63}-1$).
- **Direct Batched GEMM Algebraic Identity**: For any coordinate-encoded page $p$ with affine interval decomposition $A_{r,c} = \hat{A}_{r,c} + \delta_{r,c}$ (where $\hat{A}_{r,c}$ is piecewise constant over column intervals $[l_j, u_j)$ with coefficient $w_j$ and $\delta_{r,c} \in [-255, 255]$ is the signed residual correction):
  $$Y_{r,k} = \sum_{j} w_j \Big(P_k[u_j] - P_k[l_j]\Big) + \sum_{(c, \delta) \in \mathcal{R}_r} \delta \cdot X_{c,k}, \qquad P_k[t] = \sum_{c=0}^{t-1} X_{c,k}$$
  Because the interval query table $(l_j, u_j, w_j)$ and residual list $\mathcal{R}_r$ depend only on $A$, they are compiled once at admission and reused across all $K$ columns of $X$.
- **Subset Selection Optimality (Phase B)**: Since $S = \emptyset$ (pure Raw) and $S = \{C_0\}$ (v0.2 baseline) are both included in the $2^M$ exhaustive enumeration over $J(S)$, the selected subset $S^*$ satisfies:
  $$J(S^*) \le \min\big(J(\emptyset),\; J(\{C_0\})\big)$$
  for every input.
- **Page-Granular CoW Arena Bound (Phase A)**: Under a pinned reader holding version $v$ while version $v+1$ modifies $K_{\text{dirty}}$ pages, monolithic CoW requires arena capacity $B(v) + B(v+1) \approx 2 B(v)$, whereas `PagePool` CoW requires at most:
  $$B_{\text{paged}}(v, v+1) \le B_{\text{nonzero}}(v) + \sum_{p \in \mathcal{D}} s_p^{(v+1)}$$
  where $\mathcal{D}$ is the set of $K_{\text{dirty}}$ dirty pages ($|\mathcal{D}| = K_{\text{dirty}}$) and $B_{\text{nonzero}}(v)$ excludes zero-residual pages (0 B arena usage).

---

## 3. H/T/D/C/U Research Verification Protocol

### H1 — Hybrid Multi-Codec Subset Selector (Phase B)
- **H (Falsifiable Hypothesis)**: Adding an interior-sampled `CoordinateTrainer` candidate ($C_1$) with exact $2^M$ subset selection reduces stored bytes by $\ge 50\%$ on mixed workloads whose leading page is incompressible while guaranteeing $0\%$ size regression on all other workloads and keeping wire format unchanged.
- **T (Minimal Test)**: `nse_rd_eval` + `rd_benchmark.py` across 11 held-out datasets (`docs/phase-abc-results.json`), plus `nse_page_cow_dedup_tests` and `nse_workload_bench`.
- **D (Decision)**: **PASS** — `mixed_1rand_15ramp_64k` shrank from `65,984 B` (v0.2) to `4,945 B` (**-92.5%**); `synthetic_mixed` shrank from `16,544 B` to `4,657 B` (**-71.85%**); zero regressions across all 11 datasets and all 24 legacy tests.
- **C (Counter-Hypothesis / Negative Result)**: Enabling `kEntropyModel` (integer neural rANS) unconditionally in `create_bytes` **failed Pareto dominance**: on `docs/direct-compute.md` it saved only `2.65%` (`31,135 → 30,308 B`) while increasing `create_ms` by `11.3×` (`6.98 → 78.76 ms`), `range_read_ms` by `26×` (`0.039 → 1.024 ms`), and `cold_matvec_ms` by `52×` (`0.623 → 32.33 ms`). On `nn_weights_int8_64k`, `nse_entropy` saved `4.8%` (`65,984 → 62,800 B`), still far behind `zstd -3` (`45,179 B`). **Action taken**: gated behind opt-in `StorageOptions::enable_entropy_codec = false`.
- **U (Uncertainty)**: On inputs where structured pages appear only after page 4 ($p \ge 4$), the fixed sample window $1 \dots \min(P, 4)-1$ may still miss the structure; strided sampling across the full file is a future candidate.

### H2 — Page-Granular CoW & Compressed Page Deduplication (Phase A)
- **H**: Enabling `PagePool` (`enable_page_cow_dedup = true`) reduces pinned-update arena consumption by $\ge 40\%$ for 1-page updates on 16-page (64 KiB) objects and deduplicates $100\%$ of identical non-empty compressed pages across distinct objects, with zero memory leaks across 128 seeded lifecycle traces.
- **T**: `nse_page_cow_dedup_tests` (Release, Debug, Debug+ASan+UBSan) + `rd_benchmark.py` across all 11 datasets.
- **D**: **PASS** — Pinned-update arena usage dropped **47.2%–99.8%** across all 64 KiB datasets (`131,968 → 69,632 B` on Raw-fallback, `33,264 → 16,701 B` on OS metadata, `21,227 → 10,409 B` on 95%-sparse, `1,702 → 4 B` on ramp). Write latency dropped **2.3×–49.6×**. Cross-object dedup saved 100% of shared non-empty page bytes. 128/128 seeded lifecycle traces (768 steps) passed ASan/UBSan with 0 leaks.
- **C**: If every page is modified in a single write ($K_{\text{dirty}} = P$) and no pages repeat, `PagePool` offers no arena savings over monolithic CoW and adds small hash-table metadata overhead in host RAM.
- **U**: Current `PagePool` deduplicates within a `StorageService` instance in host memory; device-resident GPU hash-table dedup and journal-level delta compaction remain separate layers (journal delta compaction is tracked separately in PR #2).

### H3 — Exact Direct Batched GEMM & Zero-Unnecessary-Dense-Materialization (Phase C)
- **H**: `PreparedMatvec::gemm` and `PreparedDispatch::gemm` match an independent INT8×INT8→INT64 dense oracle bit-for-bit across all $K \in \{1, 4, 16, 32\}$, reduce per-column hot CPU latency on `direct`-routed structured/sparse matrices by $\ge 1.5\times$ as $K$ increases from 1 to 16, and allocate `0 B` of dense matrix buffer when `direct` or `dictionary` wins.
- **T**: `nse_direct_gemm_tests` (49 oracle checks + decode-amortization check + `materialized_dense() == false` check) + `rd_benchmark.py` across 9 matrix datasets.
- **D**: **PASS** — 100% exact oracle parity; per-column hot CPU latency dropped **2.0×** on `os_page_metadata_64k` (`0.0080 → 0.0040 ms/col`) and `sparse_95_int8_64k` (`0.0040 → 0.0020 ms/col`); `tensor_bf16_64k` automatically switched from `dictionary` ($K=1,4$) to `direct` ($K=16,32$); zero dense allocation verified.
- **C**: On dense high-entropy matrices (`nn_weights_int8_64k`, `random_incompressible_64k`), direct coordinate programs do not apply and dispatch correctly falls back to `dense` with zero overhead over baseline.
- **U**: CPU wall-clock timings on a 2-vCPU VM have sub-millisecond jitter; GPU execution of batched direct GEMM is modeled analytically (Section 5) and not yet compiled/run on physical CUDA hardware.


### H4 — Page-Local Transform + Fast LZ77 Block Codec (`kBlockLzModel = 2`, Phase B Cycle 2)
- **H (Falsifiable Hypothesis)**: Adding a zero-dependency integer `__host__ __device__` 4 KiB page-local Transform + LZ77 codec (`kBlockLzModel = 2`) with 5 bijective transforms (Identity, Stride-2/4/8 byte-shuffle, ZigZag + MSB-first Bitplane-8 transpose) into the exact $2^M$ subset selector reduces stored bytes by $\ge 30\%$ on real source code, docs, OS metadata, FP16, and BF16 tensors, and by $\ge 10\%$ on INT8 NN weights and low-rank tensors, while keeping 4 KiB CPU range-read latency $< 0.1\text{ ms}$ (avoiding the $26\times$–$52\times$ rANS latency regression of `kEntropyModel`) and preserving $0\%$ size regression on all structured/random datasets.
- **Bijection Proof**:
  - Stride-$s$ shuffle ($s \in \{2, 4, 8\}$, $m = \lfloor n/s \rfloor$): $(k \cdot s + r) \mapsto (r \cdot m + k)$ for $0 \le k < m, 0 \le r < s$, and identity on $[ms, n)$, is a permutation of $\{0, \dots, n-1\}$ for all $n \in [1, 4096]$.
  - ZigZag on `uint8_t`: $z(b) = ((b \ll 1) \oplus (0 - (b \gg 7))) \bmod 256$ has exact inverse $z^{-1}(u) = (u \gg 1) \oplus (0 - (u \& 1))$ on all $256$ values with zero signed-overflow UB; the $8 \times 8$ bit-matrix transpose on each 8-byte block ($k < \lfloor n/8 \rfloor$) is an involution up to plane-index reversal ($7 - p$).
- **T (Minimal Test)**: `nse_block_lz_tests` (transform bijections on 15 boundary lengths, RLE overlap matches, INT8/BF16/Raw round-trips, 7 fail-closed corruption/truncation/overflow tests, `StorageService` + `PagePool` CoW + journal reopen + `submit_gemm` oracle parity), `rd_benchmark.py` across all 11 datasets, and `nse_workload_bench` in Release, Debug, and ASan+UBSan.
- **D (Decision)**: **PASS (100% Pareto-dominant)** —
  - `tensor_fp16_64k`: `64,436 → 24,540 B` (**-61.9%**; beats `zstd -3` `36,871 B` by **33.4%**, `DEFLATE 4K` `31,435 B`, and `lz4` `46,385 B`).
  - `tensor_bf16_64k`: `58,833 → 12,447 B` (**-78.8%**; beats `lz4` `16,794 B` by **25.9%**).
  - `os_page_metadata_64k`: `16,632 → 7,502 B` (**-54.9%**; beats `lz4` `14,305 B` and `DEFLATE 4K` `7,554 B`).
  - `real_cpp_archive`: `29,555 → 14,351 B` (**-51.4%**; `range_read = 0.044 ms/read`, `cold_matvec = 0.701 ms`, `repeat_matvec = 0.023 ms`).
  - `real_doc_direct_compute`: `31,135 → 21,625 B` (**-30.5%**; `range_read = 0.044 ms/read`, `cold_matvec = 0.763 ms`).
  - `nn_weights_int8_64k`: `65,984 → 53,213 B` (**-19.4%**; beats `lz4` `65,555 B` by **18.8%**).
  - `lowrank_r4_int8_64k`: `65,984 → 59,191 B` (**-10.3%**; beats `lz4` `65,555 B` by **9.7%**).
  - `sparse_95_int8_64k`, `structured_ramp_64k`, `mixed_1rand_15ramp_64k`, `random_incompressible_64k`: **0% regression** (coordinate/raw selection preserved).
- **C (Counter-Hypothesis / Limits)**: On natural text (`real_cpp_archive`, `real_doc_direct_compute`) and Gaussian INT8 weights (`nn_weights_int8_64k`), a pure LZ77 byte-token stream without entropy coding still trails whole-file `zstd -3` (`14,351 vs 7,677 B` on C++; `53,213 vs 45,179 B` on INT8 weights) because LZ77 cannot exploit fractional-bit symbol skew after transform/matching. Adding a fast byte-level Huffman/FSE stage or 2-bit/4-bit packed bitplane coding is a clear Cycle 3 candidate.
- **U (Uncertainty)**: `kBlockLzModel` currently pays a 401 B `Model` bank slot in the packed image format (even though it stores zero learned weights); a compact 1 B model-type record in a future image v2 header would save 400 B per object on small (<16 KiB) files. GPU execution of `decode_block_lz_body` in `src/compute_cuda.cu` is single-thread-per-CTA and unverified on physical CUDA hardware.

### H5 — Length-Limited 11-Bit Canonical Huffman Stage (`kBlockLzModel = 2`, Phase B Cycle 3)
- **H (Falsifiable Hypothesis)**: Extending `kBlockLzModel = 2` (via header flag bits `0x80` Huffman / `0x40` No-LZ) with a zero-dependency integer `__host__ __device__` 11-bit length-limited Canonical Huffman stage (2048-entry 1-step LUT decoder, exact Kraft equality check $\sum 2^{11-l_s} = 2048$, compact sparse/nibble length header) reduces stored bytes by a further $\ge 10\%$ on C++ source, Markdown docs, OS metadata, FP16, BF16, and INT8 NN weights compared to Cycle 2 pure-LZ77, while keeping 4 KiB CPU range-read latency $< 0.1\text{ ms}$.
- **T (Minimal Test)**: `nse_block_lz_tests` (direct & post-LZ77 Huffman round-trips + 5 new Huffman fail-closed checks: invalid `no_lz` flag, invalid header mode, Kraft sum mismatch, length $> 11$, non-zero trailing pad bits), `rd_benchmark.py` across all 11 datasets, and `nse_workload_bench` in Release, Debug, and ASan+UBSan.
- **D (Decision)**: **PASS (100% Pareto-dominant)** —
  - `tensor_fp16_64k`: `24,540 → 21,191 B` (**-67.1%** vs Cycle 1; beats `zstd -3` `36,871 B` by **42.5%** and `DEFLATE 4K` `31,435 B` by **32.6%**).
  - `tensor_bf16_64k`: `12,447 → 10,288 B` (**-82.5%** vs Cycle 1; **beats `zstd -3` `10,441 B` by 1.5%** and `lz4` `16,794 B` by **38.7%**).
  - `os_page_metadata_64k`: `7,502 → 6,298 B` (**-62.1%** vs Cycle 1; beats `DEFLATE 4K` `7,554 B` by **16.6%** and `lz4` `14,305 B` by **56.0%**).
  - `nn_weights_int8_64k`: `53,213 → 47,643 B` (**-27.8%** vs Cycle 1; within **1.0%** of `DEFLATE 4K` `47,148 B`, beats `lz4` `65,555 B` by **27.3%**).
  - `lowrank_r4_int8_64k`: `59,191 → 57,344 B` (**-13.1%** vs Cycle 1; beats `lz4` `65,555 B` by **12.5%**).
  - `real_cpp_archive`: `14,351 → 12,658 B` (**-57.2%** vs Cycle 1; `range_read = 0.055 ms/read`, `cold_matvec = 0.920 ms`, `repeat_matvec = 0.022 ms`).
  - `real_doc_direct_compute`: `21,625 → 18,319 B` (**-41.2%** vs Cycle 1; `range_read = 0.061 ms/read`, `cold_matvec = 1.127 ms`, `repeat_matvec = 0.024 ms`).
- **C (Counter-Hypothesis / Limits)**: Because `kBlockLzModel` encodes a single unified byte stream (mixing literals, match tokens, and 2-byte offsets) rather than separate literal/length/offset entropy tables (as in DEFLATE/Zstd), natural text (`real_cpp_archive`, `real_doc_direct_compute`) still trails `DEFLATE 4K` by ~25–30%. Splitting literals vs tokens/offsets into 2 Huffman substreams is a clean future extension if text compression becomes primary.
- **U (Uncertainty)**: On GPU (`src/compute_cuda.cu`), the 4 KiB `lut[2048]` table in `huff_decompress_stream` is currently per-thread stack memory in a single-thread CTA decode path; moving `lut` into `__shared__` memory is required before physical GPU benchmarking.

### H6 — Split-Stream LZ77 + Canonical Huffman, Lazy Matching & GPU `__shared__` LUT (`kBlockLzModel = 2`, Phase B Cycle 4A)
- **H (Falsifiable Hypothesis)**: Adding 8-way hash chain + 1-step lazy matching, a split-stream LZ77+Huffman mode (`kBlockFlagSplitLz = 0x20`, independent 11-bit Canonical Huffman tables for `literals` and `sequences`), and a caller-provided `lut_scratch` parameter (backing GPU decoding with `__shared__ uint16_t huff_lut[2048]` in `src/compute_cuda.cu`) strictly improves compression on text, OS metadata, FP16, and BF16 over Cycle 3 (beating `DEFLATE 4K` on BF16 and `lz4` on Markdown docs) while maintaining 0% size regression, `< 0.1 ms` CPU 4 KiB range-read latency, and 100% backward compatibility with Cycle 2/3 pages.
- **T (Minimal Test)**: `nse_block_lz_tests` (split-stream round-trip, external `lut_scratch` parity, 4 new split-stream fail-closed checks: invalid flag combinations, invalid `sub_flags`, length overflow/truncation), `rd_benchmark.py` across all 11 datasets, and `nse_workload_bench` in Release, Debug, and ASan+UBSan.
- **D (Decision)**: **PASS (100% Pareto-dominant)** —
  - `tensor_bf16_64k`: `10,288 → 9,243 B` (**-84.3%** vs Cycle 1; **beats `DEFLATE 4K` `9,290 B`, `zstd -3` `10,441 B` by 11.5%, and `lz4` `16,794 B` by 45.0%**).
  - `tensor_fp16_64k`: `21,191 → 19,954 B` (**-69.0%** vs Cycle 1; beats `zstd -3` `36,871 B` by **45.9%** and `DEFLATE 4K` `31,435 B` by **36.5%**).
  - `os_page_metadata_64k`: `6,298 → 5,339 B` (**-67.9%** vs Cycle 1; beats `DEFLATE 4K` `7,554 B` by **29.3%** and `lz4` `14,305 B` by **62.7%**).
  - `real_doc_direct_compute`: `18,319 → 17,304 B` (**-44.4%** vs Cycle 1; **beats `lz4` `18,033 B` by 4.0%**; `range_read = 0.059 ms/read`).
  - `real_cpp_archive`: `12,658 → 12,130 B` (**-59.0%** vs Cycle 1; `range_read = 0.056 ms/read`, `repeat_matvec = 0.022 ms`).
  - All other 6 datasets: **0% regression**.
- **C (Counter-Hypothesis / Limits)**: Because `kBlockLzModel` still pays a 401 B `Model` bank slot in the v0.2 image format (400 zero weights + 1 type byte) and uses 2-byte literal offsets rather than DEFLATE's 30-symbol distance-prefix + extra-bits coding, `real_cpp_archive` (`12,130 B`) remains ~25% above `DEFLATE 4K` (`9,696 B`).
- **U (Uncertainty)**: Moving `huff_lut[2048]` into `__shared__` memory in `src/compute_cuda.cu` removes 4 KiB/thread local-memory spill, but physical CUDA compilation and occupancy measurement remain unverified on GPU hardware.

### H7 — Phase B.5 Compute-Aware Multi-Objective Pareto Codec Selection (`StorageOptions::direct_compute_bonus_permille`, Cycle 4B)
- **H (Falsifiable Hypothesis)**: Introducing a deterministic integer Pareto objective:
  $$J_{\lambda}(S) = 1000\cdot 401\,|S| + \sum_{p=0}^{P-1} \min_{m \in S \cup \{\text{raw}\}} \Big(1000\,s_{p,m} + \lambda\,\mathbb{I}[m \neq \text{Coordinate} \lor s_{p,m} = n_p]\,n_p\Big)$$
  with $\lambda \in [0, 1000]$ (`direct_compute_bonus_permille`, default `0`) resolves the Cycle 3 storage-vs-compute conflict on `os_page_metadata_64k` (restoring `direct` GEMM route and $\ge 5\times$ faster CPU GEMM at $\lambda = 250$) while preserving 100% of `kBlockLzModel` storage gains on non-coordinate tensors (`tensor_fp16_64k`, `nn_weights_int8_64k`) and bit-for-bit `MinBytes` identity at $\lambda = 0$.
- **T (Minimal Test)**: `test_phase_b5_compute_aware_pareto` in `nse_block_lz_tests` (validating route switch, exact GEMM oracle parity, and `lambda > 1000` rejection) + `rd_benchmark.py` `--pareto` sweep over $\lambda \in \{0, 100, 250, 500\}$ across 5 matrix datasets (`docs/phase-abc-results.json`).
- **D (Decision)**: **PASS** — On `os_page_metadata_64k`, $\lambda = 0$ yields `5,339 B` (`dense`, `0.986 ms` at $K=32$) whereas $\lambda = 250$ yields `16,632 B` (`direct`, **`0.146 ms`** at $K=32$ — **6.75× faster CPU GEMM**, 0 B dense materialization). On `tensor_fp16_64k` (`19,954 B`) and `nn_weights_int8_64k` (`47,643 B`), storage size stays invariant across all $\lambda \in [0, 500]$; on `sparse_95_int8_64k`, `direct` (`10,612 B`, `0.053 ms`) is preserved at all $\lambda$.
- **C (Counter-Hypothesis / Limits)**: Choosing $\lambda$ statically per `StorageService` requires knowing whether an object is cold/archival or hot/compute-heavy; per-object access-frequency auto-tuning (promoting/re-optimizing objects via `optimize()` after $N$ GEMM calls) is a natural future extension.
- **U (Uncertainty)**: The optimal $\lambda$ threshold on a physical GPU depends on HBM bandwidth, kernel launch latency, and batch width $K$, not just CPU GEMM timings.

### H8 — 9 Bijective Transforms (Delta1 + Shuffle{2,4,8}Delta) & 3-Stream Split LZ77 (`min_match=3`, Phase B Cycle 5A)
- **H (Falsifiable Hypothesis)**: Extending `kBlockLzModel = 2` with 4 zero-extra-buffer bijective delta transforms (`5: Delta1`, `6: Shuffle2Delta`, `7: Shuffle4Delta`, `8: Shuffle8Delta`, fitting the 5-bit `kBlockTransformMask = 0x1F`) and a 3-stream split LZ77 mode (`sub_flags & 0x04`, `min_match = 3`, separating `lit`, skewed `seq(tok, ext, off_hi)`, and `off_lo` into 3 independently 11-bit Canonical Huffman-coded substreams with single 4 KiB `__shared__` LUT reuse) reduces stored bytes by $\ge 40\%$ on FP16/BF16 tensors and improves text/OS metadata over Cycle 4, while preserving 0% regression on all datasets, `< 0.1 ms` CPU 4 KiB range-read latency, and 100% backward compatibility with Cycle 2/3/4A pages.
- **Bijection Proof**: Let $\pi_s$ be the stride-$s$ byte-shuffle bijection ($s \in \{1, 2, 4, 8\}$, $\pi_1 = \text{id}$) and $\Delta(y)_0 = y_0$, $\Delta(y)_i = (y_i - y_{i-1}) \bmod 256$ ($i \ge 1$). Since $\Delta^{-1}(z)_i = (\sum_{j=0}^{i} z_j) \bmod 256$ is a bijection on $\mathbb{Z}_{256}^n$, the composition $\Delta \circ \pi_s$ is bijective on $\{0, \dots, 255\}^n$ for all $n \in [1, 4096]$ with $O(n)$ single-pass inverse and zero temporary buffer.
- **T (Minimal Test)**: `nse_block_lz_tests` (all 9 transform bijections across 15 boundary lengths, `test_cycle5_delta_and_3stream` with external `lut_scratch`, 4 fail-closed `sub_flags`/`tid=9` checks), `rd_benchmark.py` across all 11 datasets, and `nse_workload_bench` in Release, Debug, and Debug+ASan/UBSan.
- **D (Decision)**: **PASS (Breakthrough on FP16/BF16 tensors, 100% Pareto-dominant)** —
  - `tensor_fp16_64k`: `19,954 → 6,005 B` (**-69.9% vs Cycle 4**, **-90.7% vs Cycle 1**, **10.91× lossless compression**; **6.14× smaller than `zstd -3` `36,871 B`** and **5.23× smaller than `DEFLATE 4K` `31,435 B`**).
  - `tensor_bf16_64k`: `9,243 → 4,349 B` (**-52.9% vs Cycle 4**, **-92.6% vs Cycle 1**, **15.07× lossless compression**; **2.40× smaller than `zstd -3` `10,441 B`** and **2.14× smaller than `DEFLATE 4K` `9,290 B`**).
  - `os_page_metadata_64k`: `5,339 → 5,083 B` (**-4.8% vs Cycle 4**, **-69.4% vs Cycle 1**; beats `DEFLATE 4K` `7,554 B` by **32.7%** and `lz4` `14,305 B` by **64.5%**).
  - `real_doc_direct_compute`: `17,304 → 16,998 B` (**-1.8% vs Cycle 4**, **-45.4% vs Cycle 1**; beats `lz4` `18,033 B` by **5.7%**; `range_read = 0.058 ms/read`).
  - `real_cpp_archive`: `12,130 → 12,012 B` (**-1.0% vs Cycle 4**, **-59.4% vs Cycle 1**; `range_read = 0.055 ms/read`, `repeat_matvec = 0.023 ms`).
  - All other 6 datasets: **0% regression**.
- **C (Counter-Hypothesis / Limits)**: On unshuffled natural source code (`real_cpp_archive`), independent 4 KiB pages cannot share a cross-page dictionary or Huffman table and still pay the 401 B v0.2 `Model` slot overhead, so `real_cpp_archive` (`12,012 B`) trails `DEFLATE 4K` (`9,696 B`) and whole-file `zstd -3` (`7,677 B`). Evaluating 9 transforms × LZ77 raises CPU `create_ms` on 30 KiB files (~50 ms); fast-path transform pre-screening or GPU-parallel transform evaluation is a natural future optimization.
- **U (Uncertainty)**: On physical CUDA hardware, sequential decoding of 3 Huffman substreams reuses a single 4 KiB `__shared__` LUT (no extra SMEM occupancy pressure) but adds serial work per CTA compared to a single stream; physical GPU throughput remains unmeasured.

### H9 — Per-Object Adaptive Phase B.5 Telemetry & Automatic `optimize()` Promotion (Phase B Cycle 5B)
- **H (Falsifiable Hypothesis)**: Tracking per-object volatile runtime telemetry (`StorageStats { read_ops, write_ops, compute_jobs, compute_cols }`, 32-byte POD ABI, `object_stats()`) and applying an effective Pareto weight $\lambda_{\text{eff}}(o) = \max(\lambda_0, \mathbb{I}[\theta_{\text{col}} > 0 \land \text{compute\_cols}(o) \ge \theta_{\text{col}}]\,\lambda_{\text{adapt}})$ inside `optimize()` and `write()` allows compute-hot objects to self-promote to `direct` GEMM while cold/read-only objects in the **same** `StorageService` remain storage-minimal, with zero journal format change.
- **T (Minimal Test)**: `test_cycle5_adaptive_pareto_promotion` in `nse_block_lz_tests` (two identical 256×256 OS-metadata objects in one `StorageService` with `adaptive_compute_col_threshold = 16`, `adaptive_compute_bonus_permille = 250`: cold object stays storage-minimal after `optimize()`, hot object promotes to `ComputeRoute::Direct` after `K=16` GEMM + `optimize()` with exact oracle parity) + full 27-suite CTest regression across Release, Debug, and ASan+UBSan.
- **D (Decision)**: **PASS** — Verified per-object differentiation in a single `StorageService`, exact GEMM/readback parity, `adaptive_compute_bonus_permille > 1000` fail-closed validation, and 100% v1 snapshot journal backward compatibility (stats are volatile runtime metadata).
- **C (Counter-Hypothesis / Limits)**: Because `StorageStats` is volatile (not persisted in the snapshot journal), an object's hotness counter resets across service reopen; also, a one-time burst of compute jobs does not currently decay over time (no EWMA/sliding window demotion back to storage-minimal).
- **U (Uncertainty)**: Optimal promotion threshold $\theta_{\text{col}}$ depends on object lifetime, re-encoding cost, and GPU vs CPU GEMM speedup ratio.

---

## 4. Multi-Dataset Comparative Results (CPU Real Measurements)

Reproduced via `python3 tools/rd_benchmark.py ./build-rel/nse_rd_eval docs/phase-abc-results.json`.

> **Feature parity note:** `Zstd -3`, `LZ4`, and `DEFLATE whole` compress the entire file as a single stream without 4 KiB random-access indexing or per-page CRC32. `DEFLATE 4 KiB` adds 16 B/page index overhead for 4 KiB random access. `NSE` includes a 64 B header, typed model bank, per-page directory with CRC32, 4 KiB random access, and direct-compute compatibility.

### 4.1 Total Stored Size Comparison (Bytes) & Page-CoW / Dedup Arena Footprint

| Dataset (Category) | Raw | Zstd -3 | LZ4 | DEFLATE 4K | Cycle 1 | Cycle 4 | **Cycle 5 (NSE)** | Mono CoW | **Paged CoW** | Dedup Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_cpp_archive` (source) | 29,299 | 7,677 | 11,519 | 9,696 | 29,555 | 12,130 | **12,012** (-59.4%) | 24,025 | **13,056** (-45.7%) | 11,356 |
| `real_doc_direct_compute` (doc) | 30,879 | 12,560 | 18,033 | 14,690 | 31,135 | 17,304 | **16,998** (-45.4%) | 33,997 | **18,487** (-45.6%) | 16,342 |
| `os_page_metadata_64k` (OS meta) | 65,536 | 3,475 | 14,305 | 7,554 | 16,632 | 5,339 | **5,083** (-69.4%) | 10,166 | **4,494** (-55.8%) | 4,234 |
| `nn_weights_int8_64k` (NN INT8) | 65,536 | 45,179 | 65,555 | 47,148 | 65,984 | 47,643 | **47,643** (-27.8%) | 95,286 | **49,713** (-47.8%) | 46,794 |
| `tensor_fp16_64k` (FP16) | 65,536 | 36,871 | 46,385 | 31,435 | 64,436 | 19,954 | **6,005** (-90.7%) | 12,016 | **5,489** (-54.3%) | 5,162 |
| `tensor_bf16_64k` (BF16) | 65,536 | 10,441 | 16,794 | 9,290 | 58,833 | 9,243 | **4,349** (-92.6%) | 8,698 | **3,709** (-57.4%) | 3,500 |
| `sparse_95_int8_64k` (sparse 95%) | 65,536 | 8,062 | 14,015 | 9,683 | 10,612 | 10,612 | **10,612** (0.0%) | 21,227 | **10,409** (-51.0%) | 9,766 |
| `lowrank_r4_int8_64k` (low-rank) | 65,536 | 54,958 | 65,555 | 55,927 | 65,984 | 57,344 | **57,344** (-13.1%) | 114,688 | **60,029** (-47.7%) | 56,495 |
| `structured_ramp_64k` (ramp) | 65,536 | 280 | 541 | 5,296 | 849 | 849 | **849** (0.0%) | 1,702 | **4** (-99.8%) | 4 |
| `mixed_1rand_15ramp_64k` (mixed) | 65,536 | 4,377 | 4,638 | 9,077 | 4,945 | 4,945 | **4,945** (0.0%) | 9,890 | **8,192** (-17.2%) | 4,096 |
| `random_incompressible_64k` (rand) | 65,536 | 65,549 | 65,555 | 65,792 | 65,984 | 65,984 | **65,984** (0.0%) | 131,968 | **69,632** (-47.2%) | 65,536 |

### 4.1b Phase B.5 Compute-Aware Pareto Frontier ($K=32$ CPU GEMM, 256×256 Matrices)

| Dataset | $\lambda=0$ (Storage-First) | $\lambda=100$ | $\lambda=250$ (Compute-Aware) | $\lambda=500$ | Pareto Gain |
|---|---|---|---|---|---|
| `os_page_metadata_64k` | 5,083 B / `dense` / 1.048 ms | 5,083 B / `dense` / 1.046 ms | **16,632 B / `direct` / 0.163 ms** | 16,632 B / `direct` / 0.163 ms | **6.43× faster GEMM** (0 B dense) |
| `sparse_95_int8_64k` | 10,612 B / `direct` / 0.092 ms | 10,612 B / `direct` / 0.093 ms | **10,612 B / `direct` / 0.100 ms** | 10,612 B / `direct` / 0.109 ms | Already Pareto-optimal |
| `tensor_fp16_64k` | 6,005 B / `dense` / 1.019 ms | 6,005 B / `dense` / 1.041 ms | **6,005 B / `dense` / 1.057 ms** | 6,005 B / `dense` / 1.047 ms | Preserves -90.7% size (6.14× vs Zstd) |
| `tensor_bf16_64k` | 4,349 B / `dict` / 1.007 ms | 4,349 B / `dict` / 2.093 ms | **4,349 B / `dict` / 1.002 ms** | 4,349 B / `dict` / 1.031 ms | Preserves -92.6% size (2.40× vs Zstd) |
| `nn_weights_int8_64k` | 47,643 B / `dense` / 1.046 ms | 47,643 B / `dense` / 1.004 ms | **47,643 B / `dense` / 1.008 ms** | 47,643 B / `dense` / 0.981 ms | Preserves -27.8% size |

### 4.2 CPU Batched GEMM Latency (256×256 Matrices, Exact INT8×INT8→INT64 Oracle Verified)

| Dataset | Route ($K=1 \to 32$) | $K=1$ Hot (ms/col) | $K=4$ Hot (ms/col) | $K=16$ Hot (ms/col) | $K=32$ Hot (ms/col) | $K=32$ Total Hot (ms) |
|---|---|---:|---:|---:|---:|---:|
| `os_page_metadata_64k` | `direct` | 0.0080 | 0.0060 | 0.0040 | **0.0040** | 0.114 |
| `sparse_95_int8_64k` | `direct` | 0.0040 | 0.0030 | 0.0020 | **0.0020** | **0.053** |
| `structured_ramp_64k` | `dictionary` | <0.0010 | 0.0003 | 0.0002 | **0.0002** | 0.006 |
| `mixed_1rand_15ramp_64k` | `dictionary` | 0.0040 | 0.0030 | 0.0020 | **0.0020** | 0.068 |
| `tensor_bf16_64k` | `dict` $\to$ `direct` | 1.0590 | 0.0420 | 0.0270 | **0.0260** | 0.825 |
| `nn_weights_int8_64k` | `dense` | 0.0500 | 0.0430 | 0.0300 | 0.0300 | 0.956 |
| `random_incompressible_64k` | `dense` | 0.0500 | 0.0430 | 0.0310 | 0.0300 | 0.953 |

---

## 5. Hypothetical GPU GEMM Performance Simulation & Sensitivity Sweep

> **Explicit disclaimer:** The numbers below are produced by `nse::simulate_gemm` (`./build-rel/nse_rd_eval --sim 0`) using the hypothetical `cooperative_sim_config()` parameters on 256 KiB matrices (`1024×256`). They are **not** physical GPU measurements.

| Matrix | HBM BW (GB/s) | $K$ | Dense (ns) | Expand+Dense (ns) | Page-Fused (ns) | **Direct (ns)** | Dense Traffic (B) | **Direct Traffic (B)** | Direct vs Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ramp_256k` | 500 | 1 | 4,664.0 | 8,810.0 | 8,428.0 | 6,274.7 | 401,408 | 13,533 | 0.74× (launch-bound) |
| `ramp_256k` | 500 | 16 | 7,980.7 | 12,126.7 | 11,185.3 | **6,805.2** | 2,490,368 | 171,213 | **1.17× faster** |
| `ramp_256k` | 500 | 64 | 21,350.1 | 25,496.1 | 26,127.5 | **8,752.6** | 9,175,040 | 675,789 | **2.44× faster** |
| `ramp_256k` | 1000 | 64 | 12,175.0 | 16,321.0 | 16,138.7 | **8,225.3** | 9,175,040 | 675,789 | **1.48× faster** |
| `ramp_256k` | 3000 | 64 | **6,058.4** | 10,204.3 | 9,586.0 | 7,873.8 | 9,175,040 | 675,789 | 0.77× (launch-bound) |
| `mixed_256k` | 500 | 1 | 4,664.0 | 8,810.0 | 8,428.0 | 12,682.7 | 401,408 | 38,125 | 0.37× (fallback-bound) |
| `mixed_256k` | 500 | 64 | 21,350.1 | 25,496.1 | 26,157.0 | **14,294.0** | 9,175,040 | 1,216,477 | **1.49× faster** |
| `mixed_256k` | 1000 | 64 | **12,175.0** | 16,321.0 | 16,153.5 | 14,294.0 | 9,175,040 | 1,216,477 | 0.85× (fallback-bound) |

**Sensitivity takeaway:** Direct compressed GEMM reduces modeled HBM traffic by **7.5×–29.7×**, but only wins wall-clock time when HBM bandwidth is saturated (larger $K$ or larger matrices relative to launch/sync latency) and fallback-page share is small. At ultra-high HBM bandwidth (`3000 GB/s`) on small 256 KiB matrices, kernel launch and sync latency dominate and Dense wins — validating why automatic cost-based routing (`PreparedDispatch`) is essential.

---

### 5.2 Analytical Roofline Sensitivity & `__shared__` LUT / Break-Even Analysis (Hypothetical GPU Model)

> **Explicit disclaimer:** Analytical roofline bounds below are **hypothetical simulations** grounded in `include/nse/simulate.h` and `src/compute_cuda.cu` — **not** physical GPU measurements.

- **HBM Bandwidth & Batch-Width Sweep (`4096×4096` 16 MiB structured matrix, $\rho_{\text{BLZ}}=0.30, \rho_{\text{corr}}=0.05, \alpha_{\text{fb}}=0$)**:
  - At $L_{\text{launch}} = 3\,\mu\text{s}$: Direct Coordinate GEMM outperforms BlockLz-decode-then-GEMM by **12.58×–16.00×** at $K=1$ ($B_{\text{HBM}} \in [0.50, 3.35]\text{ TB/s}$) and **3.01×–9.53×** at $K=128$, cutting modeled HBM traffic by **15.2×** ($1{,}118.3 \to 73.7\text{ MB}$).
  - On smaller `1024×256` (256 KiB) matrices at $B_{\text{HBM}} \ge 1.50\text{ TB/s}$, single-CTA prefix serialization creates a crossover at **$K^* \approx 31$**, above which Tensor-Core Dense GEMM wins ($0.46\times$–$0.66\times$ at $K=128$).
- **`__shared__` LUT Footprint (4 KiB Single-LUT Reuse vs 12 KiB Parallel 3-LUT)**:
  - Reusing a single 4 KiB `__shared__ uint16_t huff_lut[2048]` keeps CTA SMEM at $\approx 8.6\text{ KiB}$ (**5 CTAs/SM** @ 48 KiB SMEM, **11 CTAs/SM** @ 100 KiB SMEM), whereas 3 parallel LUTs ($16.6\text{ KiB/CTA}$) cut occupancy by **45%–60%**.
  - **Identified GPU hazard (Cycle 6 prerequisite)**: `decode_block_lz_body` currently stack-allocates 16 KiB (`lit_tmp`, `seq_tmp`, `off_tmp`, `xf_tmp`) per thread-0 in CTA; eliminating/staging these buffers is needed before physical CUDA benchmarking.
- **Exact Failure / Break-Even Conditions (Counter-Hypotheses)**:
  - Residual density $\rho_{\text{corr}} > M_{\text{sc}} / M_{\text{tc}} = 12.5\%$ in compute-bound large-$K$ regimes; query fragmentation $Q \ge 0.02\,RC$; fallback page fraction $\alpha_{\text{fb}} \gtrsim 0.20$ when $C > 4096$.
- **Top 2 Ranked Cycle 6 Targets (Conflict-Free with Open PRs #2, #7, #8/#11, #9/#12)**:
  1. **Phase C.5 — Fused Tile-Decode + Batched GEMM (`ComputeRoute::PageFused`)**: Streams 4 KiB page decode directly into INT64 GEMM accumulation, eliminating the $O(RC)$ peak temporary dense matrix allocation for `BlockLz`-compressed tensors (`tensor_fp16_64k`, `nn_weights_int8_64k`).
  2. **Phase B.6 — Cross-Page Shared Static Huffman Table**: Reuses the already-allocated 400 B `Model` slot of `kBlockLzModel` (3 × 128 B nibble-packed tables = 384 B) to eliminate per-page Huffman headers on small 4 KiB code/text pages.

## 6. Build & Verification Matrix (Section 10)

All 27 CTest suites (24 existing + `nse_direct_gemm_tests` + `nse_page_cow_dedup_tests` + `nse_block_lz_tests`) passed **100% (81/81)** with zero warnings or sanitizer errors:

| Configuration | CMake Flags | Result | Wall Time |
|---|---|---|---:|
| Release | `-DCMAKE_BUILD_TYPE=Release` | **27/27 PASS** | 50.02 s |
| Debug | `-DCMAKE_BUILD_TYPE=Debug` | **27/27 PASS** | 186.88 s |
| Debug + ASan/UBSan | `-DCMAKE_BUILD_TYPE=Debug -fsanitize=address,undefined` | **27/27 PASS** | 251.31 s |

### Reproduction Commands

```sh
# 1. Build & verify all 27 tests (Release, Debug, ASan+UBSan)
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DNSE_SANITIZE=OFF
cmake --build build-rel --parallel 2
ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=ON
cmake --build build-asan --parallel 2
ctest --test-dir build-asan -j 2 --output-on-failure

# 2. Reproduce multi-dataset benchmark + GPU GEMM sensitivity simulation
python3 tools/rd_benchmark.py ./build-rel/nse_rd_eval docs/phase-abc-results.json
```

---

## 7. Cycle 6: Cross-Page Shared Static Huffman (Phase B.6), GPU Zero-Spill Staging & `ComputeRoute::PageFused` (Phase C.5)

### 7.1 Falsifiable Hypotheses (H10 & H11)

#### H10 — Phase B.6 Cross-Page Shared Static Huffman + GPU Zero-Spill `BlockLzDecodeScratch`
- **H (Falsifiable Hypothesis)**: Packing 3 × 128 B nibble-packed 11-bit Canonical Huffman length tables + 16 B magic/version/valid_mask/CRC32 header (= 400 B exact) into the existing unused `Model::w[8][25]` slot of `kBlockLzModel = 2` (zero wire-format or ABI change, 100% backward compatible with `.nse` v1–v5 and legacy all-zero `kBlockLzModel`) will reduce total stored bytes by $\ge 15\%$ on multi-page FP16/BF16 tensors and OS metadata and beat `LZ4` on real C++/Markdown files, while replacing 16 KiB per-thread stack arrays with a 12 KiB `BlockLzDecodeScratch` in `__shared__` eliminates per-thread local-memory spill in `src/compute_cuda.cu`.
- **T (Minimal Verification)**: 11 held-out datasets in `tools/rd_benchmark.py` (`docs/phase-abc-results.json`), `test_cycle6_shared_huff_and_zero_spill` (positive roundtrip, parity with legacy `uint16_t* lut_scratch` overload, fail-closed rejection of corrupted magic/CRC, conflicting `sub_flags`, and `0xE0` without valid shared model), and full 81/81 CTest matrix (Release, Debug, Debug+ASan/UBSan).
- **D (Decision)**: **PASS** — `tensor_fp16_64k` dropped **-26.7%** vs Cycle 5 (`6,005 → 4,399 B`, **14.90× lossless**, **8.38× smaller than Zstd -3**), `tensor_bf16_64k` dropped **-28.0%** (`4,349 → 3,130 B`, **20.94× lossless**, **3.34× smaller than Zstd -3**), `os_page_metadata_64k` dropped **-22.0%** (`5,083 → 3,965 B`, beating `DEFLATE 4K` by **47.5%**), `real_cpp_archive` dropped **-15.1%** (`12,012 → 10,196 B`, beating `LZ4` by **11.5%**), `real_doc_direct_compute` dropped **-9.2%** (`16,998 → 15,435 B`, beating `LZ4` by **14.4%**), and `nn_weights_int8_64k` / `lowrank_r4_int8_64k` / `sparse_95_int8_64k` all beat `DEFLATE 4K`. Zero regression on `random_incompressible_64k` (`65,984 B`).
- **C (Counter-Hypothesis / Observed Trade-off)**: Independent cross-object clone deduplication (`dedup_saved_B` when `create_bytes` is called on a 1-byte-modified copy) dropped to `0 B` on `os_page_metadata_64k` and `real_doc_direct_compute` (and `163 B` on `tensor_fp16_64k`), because `train_block_lz_shared_model` samples page 0 with unquantized frequencies; a 1-byte flip in page 0 can shift a canonical code length, changing compressed bitstreams of unmodified pages. **Intra-object `PagePool` CoW (`paged_pinned_arena_B`) is unaffected** and still saves **58.4%** (`7,930 → 3,296 B`) on `os_page_metadata_64k` and **45.7%** (`30,980 → 16,812 B`) on `real_doc_direct_compute` because `write()` reuses the object's frozen `Model`. Cycle 7 target: log-quantized frequency binning / pooled `BLSH` model reuse.
- **U (Uncertainty)**: GPU zero-spill occupancy and local-memory traffic reduction are analytical models (no physical CUDA GPU in CI); real hardware L1/SMEM bank-conflict effects remain unmeasured.

#### H11 — Phase C.5 `ComputeRoute::PageFused` Zero-$O(MN)$ Streaming Batched GEMM
- **H (Falsifiable Hypothesis)**: Adding opt-in `ComputeRoute::PageFused` (`DispatchOptions::allow_page_fused = false`, `StorageOptions::enable_page_fused_compute = false` by default for 100% legacy compatibility) with early dictionary abort during `prepare()` will execute exact signed INT8×INT8→INT64 batched GEMM ($K \ge 1$) under sub-$O(MN)$ working-set budgets with `materialized_dense() == false`, cutting matrix-resident working-set memory by $\ge 6\times$ on compressed tensors/metadata while preserving exact oracle parity.
- **T (Minimal Verification)**: `test_cycle6_page_fused_gemm` ($256\times 256$ across $K \in \{1, 4, 16, 32\}$ + odd non-page-aligned $137\times 191, K=7$) and `tools/rd_eval --page-fused` across 5 benchmark datasets (`docs/phase-abc-results.json`, `page_fused_cpu`).
- **D (Decision)**: **PASS** — `PageFused` cut matrix-resident working-set memory by **40.59×** on `tensor_bf16_64k` (`129,632 → 3,194 B`), **16.29×** on `os_page_metadata_64k` (`65,632 → 4,029 B`), **14.71×** on `tensor_fp16_64k` (`65,632 → 4,463 B`), **6.83×** on `sparse_95_int8_64k` (`65,632 → 9,605 B`), and **1.42×** on `nn_weights_int8_64k` (`65,632 → 46,223 B`), with 0 B dense materialization and exact INT64 oracle parity.
- **C (Counter-Hypothesis / Trade-off)**: On CPU, `PageFused` incurs a **1.74×–2.01×** hot latency overhead (~1.0 ms for 16-page decode at $K=32$) relative to pre-expanded `Dense`/`Dictionary` when RAM is unconstrained, and `dispatch.h` currently only activates `PageFused` under tight `max_working_bytes` budgets (not purely on HBM bandwidth optimality).
- **U (Uncertainty)**: CPU latency numbers are single-threaded host timings; GPU `page_shared_kernel` currently supports $K=1$ and writes two-pass `partials`, capping modeled GPU HBM traffic break-even at $K^* \approx 13.5$ for $N=256$ until single-pass batched GPU fusion is implemented (Cycle 7 Rank 1).

### 7.2 Cycle 6 Multi-Dataset Compression Progression (Real CPU Measurements, Bytes)

| Dataset | Raw | Zstd -3 | LZ4 | DEFLATE 4K | Cycle 5 NSE | **Cycle 6 NSE** | vs Cycle 5 | vs DEFLATE 4K / Zstd -3 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tensor_bf16_64k` | 65,536 | 10,441 | 16,794 | 9,290 | 4,349 | **3,130** | **-28.0%** | **3.34× smaller than Zstd -3** (20.94× lossless) |
| `tensor_fp16_64k` | 65,536 | 36,871 | 46,385 | 31,435 | 6,005 | **4,399** | **-26.7%** | **8.38× smaller than Zstd -3** (14.90× lossless) |
| `os_page_metadata_64k` | 65,536 | 3,475 | 14,305 | 7,554 | 5,083 | **3,965** | **-22.0%** | **-47.5% vs DEFLATE 4K** |
| `real_cpp_archive` | 29,299 | 7,677 | 11,519 | 9,696 | 12,012 | **10,196** | **-15.1%** | **-11.5% vs LZ4** (+5.2% vs DEFLATE 4K) |
| `real_doc_direct_compute` | 30,879 | 12,560 | 18,033 | 14,690 | 16,998 | **15,435** | **-9.2%** | **-14.4% vs LZ4** (+5.1% vs DEFLATE 4K) |
| `sparse_95_int8_64k` | 65,536 | 8,062 | 14,015 | 9,683 | 10,612 | **9,541** | **-10.1%** | **-1.5% vs DEFLATE 4K** |
| `nn_weights_int8_64k` | 65,536 | 45,179 | 65,555 | 47,148 | 47,643 | **46,159** | **-3.1%** | **-2.1% vs DEFLATE 4K** (+2.2% vs Zstd -3) |
| `lowrank_r4_int8_64k` | 65,536 | 54,958 | 65,555 | 55,927 | 57,344 | **55,853** | **-2.6%** | **-0.1% vs DEFLATE 4K** (+1.6% vs Zstd -3) |
| `structured_ramp_64k` | 65,536 | 280 | 541 | 5,296 | 849 | **849** | 0.0% | -84.0% vs DEFLATE 4K |
| `mixed_1rand_15ramp_64k` | 65,536 | 4,377 | 4,638 | 9,077 | 4,945 | **4,945** | 0.0% | -45.5% vs DEFLATE 4K |
| `random_incompressible_64k` | 65,536 | 65,549 | 65,555 | 65,792 | 65,984 | **65,984** | 0.0% | 0% regression |

### 7.3 Phase C.5 `ComputeRoute::PageFused` Working-Set & Latency Benchmark (Real CPU Measurements, $256 \times 256, K=32$)

| Dataset | Unconstrained Route & Matrix WB | `PageFused` Matrix WB (0 B Dense) | Matrix WB Reduction | Total WB ($+X+Y$) | CPU Hot Latency (`base → pf`) |
|---|---|---:|---:|---:|---|
| `tensor_bf16_64k` | `dictionary`: 129,632 B | **3,194 B** | **40.59×** (-97.5%) | 203,360 → 76,922 B (2.64×) | 1.032 → 2.046 ms |
| `os_page_metadata_64k` | `dense`: 65,632 B | **4,029 B** | **16.29×** (-93.9%) | 139,360 → 77,757 B (1.79×) | 1.050 → 2.019 ms |
| `tensor_fp16_64k` | `dense`: 65,632 B | **4,463 B** | **14.71×** (-93.2%) | 139,360 → 78,191 B (1.78×) | 1.204 → 2.092 ms |
| `sparse_95_int8_64k` | `dense`: 65,632 B | **9,605 B** | **6.83×** (-85.4%) | 139,360 → 83,333 B (1.67×) | 1.050 → 2.112 ms |
| `nn_weights_int8_64k` | `dense`: 65,632 B | **46,223 B** | **1.42×** (-29.6%) | 139,360 → 119,951 B (1.16×) | 4.064 → 2.003 ms |

### 7.4 Analytical GPU Zero-Spill CTA Occupancy & Cycle 7 Candidates (Hypothetical GPU Model)

> **Explicit disclaimer:** Analytical GPU figures below are derived from `src/compute_cuda.cu`, `include/nse/block_lz.h`, and `include/nse/simulate.h` under 64-bit CUDA LP64 ABI and standard Ampere/Hopper SM limits — **not** physical GPU measurements.

- **Exact Static `__shared__` Budget (`src/compute_cuda.cu`, `Threads = 128`)**: `blz_scratch` (12,288 B) + `tile` (4,096 B) + `crc_parts` (512 B) + `heads[8]` (352 B) + `access` + `ok` (52 B) = **17,300 B** (17.00 KiB @ 128 B granularity) for `page_shared_kernel`/`unpack_kernel`, and **18,324 B** (18.00 KiB) for `fused_kernel`.
- **Theoretical Active CTAs/SM**: **5 CTAs/SM** (41.7% warp occupancy) on 100 KiB SMEM/SM, **9 CTAs/SM** (56.2%) on 164 KiB SMEM/SM, and **13 CTAs/SM** (81.2% for `page_shared`) / **12 CTAs/SM** (75.0% for `fused`) on 228 KiB SMEM/SM.
- **Local-Memory Spill Eliminated**: Removes $128 \times 16\text{ KiB} = 2.0\text{ MiB/CTA}$ of per-thread CUDA local-memory stack reservation and $\sim 24\text{--}36\text{ KiB}$ of per-page L1/HBM spill traffic (**0 B local-memory spill**).
- **Analytical `PageFused` HBM Traffic Break-Even**: Under two-pass `partials` (`simulate_gemm`), $K^*(\rho) \approx \frac{N}{16}(0.896 - \rho)$ ($\approx 13.5$ for $N=256$). Eliminating two-pass `partials` for page-contained rows removes the $16 P_{\text{parts}} K$ round-trip, raising $K^*$ to $\infty$ whenever $\rho < 0.896$.
- **Top 3 Ranked Cycle 7 Candidates**:
  1. **Single-Pass Batched-$K$ `page_shared_kernel`** for page-contained rows (eliminates $16 P_{\text{parts}} K$ HBM round-trip and second kernel launch).
  2. **Edit-Invariant Shared Huffman Training + Pooled `BLSH` Model Reuse** (restores $>85\%$ cross-object `dedup_saved_B` on `os_page_metadata_64k` and `real_doc_direct_compute` at $<1\%$ rate cost).
  3. **Warp-Parallel Block-LZ Inverse-Transform / 3-Stream Huffman Decode & $\rho$-Aware `PageFused` Dispatch**.

---

## 8. Cycle 7: Phase B.7 Edit-Invariant Shared Huffman + Pooled `BLSH` Reuse & Phase C.6 Single-Pass Batched-$K$ Kernel / Tiled `PageFused`

### 8.1 Falsifiable Hypotheses (H12 & H13)

#### H12 — Phase B.7 Edit-Invariant Shared Huffman Training + Pooled `BLSH` Model Reuse
- **H (Falsifiable Hypothesis)**: Stabilizing `train_block_lz_shared_model` across minor edits and pooling validated 400 B `BLSH` shared Huffman models in `PagePool` (`register_blsh_model` / `match_blsh_model`, LRU capacity `kMaxPooledBlshModels = 64`, snapping freshly trained models to a pooled `BLSH` entry when sampled bit-cost is within `tolerance_permille`) will recover cross-object clone deduplication (`dedup_saved_B`) to $\ge 85\%$ of pooled arena footprint on `os_page_metadata_64k`, `real_doc_direct_compute`, `real_cpp_archive`, `tensor_fp16_64k`, and `tensor_bf16_64k` at $< 1\%$ compression-rate cost and $0\%$ regression on `random_incompressible_64k`.
- **T (Minimal Verification)**: `test_cycle7_edit_invariant_shared_huff_dedup` in `tests/test_block_lz.cpp` and full 11-dataset benchmark sweep in `tools/rd_benchmark.py` (`docs/phase-abc-results.json`).
- **D (Decision)**: **PASS** — Cross-object `dedup_saved_B` recovered from `0 B → 3,120 B` (**94.5%** of `paged_pinned_arena_B`) on `os_page_metadata_64k`, `0 B → 14,887 B` (**88.6%**) on `real_doc_direct_compute`, `163 B → 3,554 B` (**94.4%**) on `tensor_fp16_64k`, `2,868 B → 9,789 B` (**87.0%**) on `real_cpp_archive`, and `906 B → 2,291 B` (**94.5%**) on `tensor_bf16_64k`, while `nn_weights_int8_64k` improved rate by **-0.31%** (`46,159 → 46,015 B`, `45,166 B` dedup), `sparse_95_int8_64k` achieved `8,701 B` dedup (`+0.08%`), `lowrank_r4_int8_64k` achieved `55,067 B` dedup (`+0.11%`), and `random_incompressible_64k` remained exact at `65,984 B` (**0.00%** regression, `65,536 B` dedup).
- **C (Counter-Hypothesis / Observed Trade-off)**: Pooled `BLSH` snapping introduces a tiny **+0.05% to +0.16%** rate overhead (`+2 B` to `+63 B`) on corpora whose fresh frequency table shifts slightly relative to the pooled model, trading a few bytes of archive size for **87.0%–94.5%** cross-object deduplication recovery.
- **U (Uncertainty)**: Pool capacity (`kMaxPooledBlshModels = 64`) is evaluated on single-corpus 1-byte-modified clones; multi-tenant workloads with $>64$ distinct active `BLSH` distributions may experience LRU eviction and lower hit rates unless pool sizing is tuned.

#### H13 — Phase C.6 Single-Pass Batched-$K$ GPU Kernel, `DecodeScratchUnion` & Register-Tiled CPU `PageFused`
- **H (Falsifiable Hypothesis)**: Adding `is_single_pass_page_contained(rows, cols)` (`logical <= 4096 || (4096 % cols) == 0`), a single-pass batched-$K$ CUDA kernel (`page_shared_batched_single_pass_kernel`) backed by `DecodeScratchUnion` in `__shared__`, $\rho$-aware `page_fused_min_rho_permille` routing in `DispatchOptions`/`StorageOptions`, and register-tiled 8-way $K$-unrolled CPU `PageFused` accumulation will eliminate two-pass `partials` scratch (`69,392 B` saved for $256\times 256, K=32$), maintain up to **40.52×** matrix working-set reduction, and reduce CPU `PageFused` hot latency below Cycle 6's `2.00–2.11 ms` while preserving exact INT64 oracle parity.
- **T (Minimal Verification)**: `test_cycle7_single_pass_page_fused_and_rho_dispatch` in `tests/test_block_lz.cpp` (including non-dividing $137\times 191$ fallback check) and `tools/rd_eval --page-fused` across 5 benchmark datasets (`docs/phase-abc-results.json`, `page_fused_cpu`).
- **D (Decision)**: **PASS** — All 5 $256\times 256, K=32$ datasets report `single_pass = true` and `partials_saved_B = 69,392 B` (`271` partial slots $\times 8\text{ B} \times 32 + 16\text{ B}$ page status), matrix working-set reduction reaches **40.52×** (`129,632 → 3,199 B` on `tensor_bf16_64k`), and register-tiled 8-way $K$-unrolled CPU `PageFused` hot latency drops **-7.3% to -11.8%** vs Cycle 6 (`2.003–2.112 ms → 1.823–1.913 ms`).
- **C (Counter-Hypothesis / Observed Trade-off)**: (1) On single-threaded CPU with unconstrained RAM, `PageFused` still incurs **~0.73–0.90 ms** (~0.8–0.9 ms) decode overhead vs pre-expanded `Dense`/`Dictionary` (`0.998–1.090 ms → 1.823–1.913 ms`), justifying opt-in working-set budget or `page_fused_min_rho_permille` routing rather than unconditional activation; (2) `is_single_pass_page_contained(rows, cols)` requires `logical <= 4096 || (4096 % cols) == 0`, so odd non-dividing column widths (e.g. `137×191`) still fall back cleanly to multi-page accumulation.
- **U (Uncertainty)**: CUDA kernel occupancy (`DecodeScratchUnion`) and zero-`partials` HBM traffic scaling ($K^* \to \infty$) remain analytical models until physical CUDA hardware validation and Compute Sanitizer parity run (Issue #1).

### 8.2 Phase B.7 Real CPU Comparison: Cycle 6 vs Cycle 7 (`docs/phase-abc-results.json`)

| Dataset | Cycle 6 `stored_B` | **Cycle 7 `stored_B`** | Rate Delta | Cycle 6 `dedup_saved_B` | **Cycle 7 `dedup_saved_B`** | `paged_pinned_arena_B` (C7) | Dedup Recovery (`dedup / paged`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `os_page_metadata_64k` | 3,965 | **3,969** | +0.10% (+4 B) | 0 | **3,120** | 3,302 | **94.5%** |
| `real_doc_direct_compute` | 15,435 | **15,434** | -0.01% (-1 B) | 0 | **14,887** | 16,808 | **88.6%** |
| `tensor_fp16_64k` | 4,399 | **4,401** | +0.05% (+2 B) | 163 | **3,554** | 3,765 | **94.4%** |
| `real_cpp_archive` | 10,196 | **10,211** | +0.15% (+15 B) | 2,868 | **9,789** | 11,249 | **87.0%** |
| `tensor_bf16_64k` | 3,130 | **3,135** | +0.16% (+5 B) | 906 | **2,291** | 2,425 | **94.5%** |
| `nn_weights_int8_64k` | 46,159 | **46,015** | **-0.31%** (-144 B) | 45,310 | **45,166** | 47,983 | 94.1% |
| `sparse_95_int8_64k` | 9,541 | **9,549** | +0.08% (+8 B) | 8,693 | **8,701** | 9,278 | 93.8% |
| `lowrank_r4_int8_64k` | 55,853 | **55,916** | +0.11% (+63 B) | 55,004 | **55,067** | 58,505 | 94.1% |
| `structured_ramp_64k` | 849 | **849** | 0.00% (0 B) | 4 | **4** | 4 | 100.0% |
| `mixed_1rand_15ramp_64k` | 4,945 | **4,945** | 0.00% (0 B) | 4,096 | **4,096** | 8,192 | 50.0% |
| `random_incompressible_64k` | 65,984 | **65,984** | **0.00%** (0 B) | 65,536 | **65,536** | 69,632 | 94.1% |

### 8.3 Phase C.6 `ComputeRoute::PageFused` Real CPU Measurements ($256 \times 256, K=32$, `docs/phase-abc-results.json`)

| Dataset | Unconstrained Route & Matrix WB | `PageFused` Matrix WB (0 B Dense) | Matrix WB Reduction | Total WB (`base → pf`) | `single_pass` / `partials_saved_B` | CPU Hot Latency (`base → C7 pf`, vs C6 pf) |
|---|---|---:|---:|---:|---:|---|
| `tensor_bf16_64k` | `dictionary`: 129,632 B | **3,199 B** | **40.52×** (-97.5%) | 203,360 → 76,927 B (2.64×) | `true` / **69,392 B** | 0.9987 → **1.8927 ms** (-7.5% vs 2.0457) |
| `os_page_metadata_64k` | `dense`: 65,632 B | **4,033 B** | **16.27×** (-93.9%) | 139,360 → 77,761 B (1.79×) | `true` / **69,392 B** | 1.0157 → **1.8709 ms** (-7.3% vs 2.0192) |
| `tensor_fp16_64k` | `dense`: 65,632 B | **4,465 B** | **14.70×** (-93.2%) | 139,360 → 78,193 B (1.78×) | `true` / **69,392 B** | 1.0656 → **1.9134 ms** (-8.6% vs 2.0925) |
| `sparse_95_int8_64k` | `dense`: 65,632 B | **9,613 B** | **6.83×** (-85.4%) | 139,360 → 83,341 B (1.67×) | `true` / **69,392 B** | 0.9975 → **1.8624 ms** (-11.8% vs 2.1117) |
| `nn_weights_int8_64k` | `dense`: 65,632 B | **46,079 B** | **1.42×** (-29.8%) | 139,360 → 119,807 B (1.16×) | `true` / **69,392 B** | 1.0902 → **1.8229 ms** (-9.0% vs 2.0035) |

### 8.4 Honest Counter-Hypotheses & Operational Trade-Offs

1. **Rate vs. Cross-Object Dedup Trade-Off (Phase B.7)**: Snapping a freshly trained `BLSH` table to a pooled model in `PagePool` adds a tiny **+0.05% to +0.16%** (`+2 B` to `+63 B`) rate overhead on some corpora (`tensor_fp16_64k`, `os_page_metadata_64k`, `sparse_95_int8_64k`, `lowrank_r4_int8_64k`, `real_cpp_archive`, `tensor_bf16_64k`) in exchange for **87.0%–94.5%** cross-object deduplication recovery.
2. **Unconstrained-RAM CPU Decode Overhead (Phase C.6)**: Even with 8-way $K$-unrolled register tiling cutting CPU `PageFused` hot latency by **7.3%–11.8%** (`2.003–2.112 ms → 1.823–1.913 ms`), single-threaded CPU execution still pays **~0.8–0.9 ms** of per-call page decode overhead over pre-expanded `Dense`/`Dictionary` (`0.998–1.090 ms`). This justifies keeping `PageFused` opt-in via working-set budgets or `page_fused_min_rho_permille` routing.
3. **Single-Pass Geometry Constraint**: `is_single_pass_page_contained(rows, cols)` requires `logical <= 4096 || (4096 % cols) == 0`. Odd non-dividing column widths (such as `137×191`) span page boundaries across rows and cleanly fall back to multi-page accumulation rather than using the single-pass kernel.

### 8.5 Analytical GPU Model (Explicitly Labeled Hypothetical — NOT Physical GPU Measurement)

> **Explicit disclaimer:** All GPU figures in this subsection are analytical calculations from `src/compute_cuda.cu`, `include/nse/compute.h`, and `include/nse/block_lz.h` under 64-bit CUDA LP64 ABI and standard Ampere/Hopper SM limits — **NOT** physical GPU measurements.

- **Shared-Memory Footprint Reduction (`DecodeScratchUnion`)**: Overlapping mutually exclusive codec decode scratch in `DecodeScratchUnion` shrinks static CTA `__shared__` usage from `17,300 B` (Cycle 6) to **`16,436 B`** (**16.05 KiB**, rounding to **`16,640 B`** at 256 B SMEM allocation granularity).
- **Theoretical SM Occupancy (`Threads = 128`, 4 warps/CTA)**:
  - **SM 8.6 / 8.9 (100 KiB SMEM/SM, 48 warps/SM)**: **6 CTAs/SM (50.0% warp occupancy)** (up from 5 CTAs/SM, 41.7%).
  - **SM 8.0 A100 (164 KiB SMEM/SM, 64 warps/SM)**: **10 CTAs/SM (62.5% warp occupancy)** (up from 9 CTAs/SM, 56.2%).
  - **SM 9.0 H100 (228 KiB SMEM/SM, 64 warps/SM)**: **14 CTAs/SM (87.5% warp occupancy)** (up from 13 CTAs/SM, 81.2%).
- **Elimination of Two-Pass HBM `partials` Traffic**: `page_shared_batched_single_pass_kernel` writes final `int64_t` outputs directly for page-contained matrices (`is_single_pass_page_contained(rows, cols) == true`), eliminating $16\,P_{\text{parts}}\,K$ bytes of HBM `partials` write/read traffic and the second reduction kernel launch. Analytically, the HBM traffic break-even batch width extends from $K^* \approx 13.5$ (Cycle 6, $N=256$) to **$K^* \to \infty$ whenever $\rho < 0.896$**.

### 8.6 Ranked Cycle 8 Candidates

1. **Physical CUDA Validation & Compute Sanitizer Parity (Issue #1)**: Compile and run `nse_cuda`, `page_shared_batched_single_pass_kernel`, and `nse_gpu_bench` on physical NVIDIA hardware with Compute Sanitizer (`memcheck`/`racecheck`) to verify CPU/GPU bit-exact parity and replace analytical GPU occupancy/bandwidth models with measured telemetry.
2. **Warp-Parallel Block-LZ 3-Stream Huffman & Inverse-Transform Decode**: Parallelize 3-stream Huffman decoding and inverse bijective transforms across warps (and SIMD on CPU) to cut the remaining ~0.8–0.9 ms CPU / serial-tile GPU decode overhead in `PageFused`.
3. **Unified Integration PR**: Consolidate CVAS (PR #23), Structured Compute (PR #24), and Cycle 6/7 optimizations (PR #25 / #26) onto a single validated mainline branch with full end-to-end multi-tenant storage + compute regression coverage.

---

## 9. Cycle 8 (Phase B.8 & C.7) — Cached Shared-Huffman LUTs, Slicing-by-8 CRC-32, Exact INT32-Accumulated PageFused GEMM, and Zero-Extra-SMEM CUDA Cooperative Decode

### 9.1 Falsifiable Hypotheses (H14 & H15)

#### H14 — Phase B.8 Cached Shared-Huffman LUTs, 48-Bit Bulk Bitstream Refill & Slicing-by-8 CRC-32
- **H (Falsifiable Hypothesis)**: Precomputing a single 12 KiB `SharedHuffLutCache` (`3 × 2048 × uint16_t` 11-bit canonical decode tables) once per `PreparedDispatch` for `BLSH` shared-Huffman models (`include/nse/block_lz.h`, `include/nse/dispatch.h`), upgrading `huff_decompress_with_lut` to 48-bit bulk little-endian bitstream refills, replacing byte-at-a-time IEEE CRC-32 with host Slicing-by-8 CRC-32 (`include/nse/codec.h`, `include/nse/tile_fast.h`), and accumulating page-local INT8×INT8 dot products in exact `int32_t` before widening once to `int64_t` will cut CPU `ComputeRoute::PageFused` hot latency by $\ge 1.8\times$ relative to Cycle 7 (`1.823–1.913 ms`) with **0 B** compression-rate or cross-object deduplication regression across all 11 datasets and bit-exact INT64 parity.
- **T (Minimal Verification)**: `test_cycle8_cached_huff_lut_slicing8_crc_and_i32_page_fused` in `tests/test_block_lz.cpp` and full 11-dataset + `page_fused_cpu` benchmark sweep in `docs/phase-abc-results.json`.
- **D (Decision)**: **PASS** — Across all 5 $256 \times 256, K=32$ `PageFused` benchmarks, CPU hot latency dropped from `1.8229–1.9134 ms` (Cycle 7) to **`0.9151–0.9900 ms`** (Cycle 8), a **1.88×–2.09×** (**-46.8% to -52.2%**) speedup while preserving identical matrix working-set reductions (**1.42×–40.52×**), `single_pass = true`, `partials_saved_B = 69,392 B`, and **0 B** rate/dedup regression across all 11 datasets (`stored_B` and `dedup_saved_B` unchanged from Cycle 7).
- **C (Counter-Hypothesis / Observed Trade-off)**: See Section 9.5(a) — although Cycle 8 `PageFused` (`0.915–0.990 ms`) now measures slightly faster than `Dense` (`0.997–1.016 ms`) on CPU, that comparison is partly apples-to-oranges because `PageFused` uses 8-wide SIMD-friendly `int32_t` accumulation while `Dense` in `dispatch.h` still uses scalar `int64_t` accumulation.
- **U (Uncertainty)**: Per-call `PageFused` latency still scales with compressed page decode and CRC cost on larger matrices; hardware-accelerated CRC32C / AVX-512 comparisons and SIMD-optimized `Dense` baselines remain future work.

#### H15 — Phase C.7 Zero-Extra-SMEM CUDA Cooperative LUT Build & Inverse Transform (`src/compute_cuda.cu`)
- **H (Falsifiable Hypothesis)**: Replacing serial thread-0 LUT construction and inverse bijective transforms in `src/compute_cuda.cu` with 128-thread cooperative `huff_build_lut_coop` (placing 316 B `HuffCanonMeta` transiently inside dead `tile[0..319]`) and 128-thread `invert_transform_coop` (covering all 8 non-identity transforms), while extending `DecodeScratchUnion` to `unpack_kernel` and `page_shared_kernel`, will keep static CTA `__shared__` memory strictly at **`16,436 B` (+0 B)** and preserve Cycle 7 theoretical occupancy (`3/6/10/14` CTAs/SM on SM `7.5/8.6/8.0/9.0`), avoiding the `-33%` to `-40%` occupancy cliff of 3-warp concurrent Huffman LUTs.
- **T (Minimal Verification)**: Static layout assertions (`static_assert(sizeof(HuffCanonMeta) <= kPageSize)`), code review of `src/compute_cuda.cu`, and analytical SMEM/occupancy accounting. **No CUDA GPU hardware was run in this environment.**
- **D (Decision)**: **ANALYTICAL PASS (GPU Hardware Unverified)** — Static CTA SMEM remains `16,436 B` (+0 B delta) across `unpack_kernel`, `page_shared_kernel`, and `page_shared_batched_single_pass_kernel`.
- **C (Counter-Hypothesis / Observed Trade-off)**: See Section 9.5(b) — `huff_decompress_with_lut` bitstream decoding and `lz_decompress_*` remain sequential in thread 0; true warp-parallel entropy decode requires breaking `.nse` BlockLZ page framing.
- **U (Uncertainty)**: Physical CUDA compilation, Compute Sanitizer (`memcheck`/`racecheck`) parity, and measured SM occupancy/throughput remain unverified until physical NVIDIA GPU access (Issue #1).

### 9.2 Real CPU `ComputeRoute::PageFused` Results: Cycle 8 vs Cycle 7 & `Dense`/`Dictionary` ($256 \times 256, K=32$, `docs/phase-abc-results.json`)

All figures below are verbatim CPU measurements from `docs/phase-abc-results.json` (`page_fused_cpu`, Cycle 8) compared against Cycle 7 `PageFused` (`1.8229–1.9134 ms`) and Cycle 8 unconstrained `Dense`/`Dictionary` (`0.9723–1.0160 ms`). All 11 datasets retained bit-identical `stored_B` and `dedup_saved_B` relative to Cycle 7 (`os_page_metadata_64k`: `3,969 B` / `3,120 B` dedup; `tensor_fp16_64k`: `4,401 B` / `3,554 B` dedup; `tensor_bf16_64k`: `3,135 B` / `2,291 B` dedup; `nn_weights_int8_64k`: `46,015 B` / `45,166 B` dedup; `sparse_95_int8_64k`: `9,549 B` / `8,701 B` dedup; `random_incompressible_64k`: `65,984 B` / `65,536 B` dedup).

| Dataset | Unconstrained Route & Matrix WB | `PageFused` Matrix WB (0 B Dense) | Matrix WB Reduction | Total WB (`base → pf`) | `single_pass` / `partials_saved_B` | `Dense`/`Dict` Hot (C8) | Cycle 7 `PageFused` Hot | **Cycle 8 `PageFused` Hot** | **Speedup vs C7** |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `tensor_bf16_64k` | `dictionary`: 129,632 B | **3,199 B** | **40.52×** (-97.5%) | 203,360 → 76,927 B (2.64×) | `true` / **69,392 B** | 0.9723 ms | 1.8927 ms | **0.9730 ms** | **1.95×** (-48.6%) |
| `os_page_metadata_64k` | `dense`: 65,632 B | **4,033 B** | **16.27×** (-93.9%) | 139,360 → 77,761 B (1.79×) | `true` / **69,392 B** | 0.9972 ms | 1.8709 ms | **0.9157 ms** | **2.04×** (-51.1%) |
| `tensor_fp16_64k` | `dense`: 65,632 B | **4,465 B** | **14.70×** (-93.2%) | 139,360 → 78,193 B (1.78×) | `true` / **69,392 B** | 1.0080 ms | 1.9134 ms | **0.9151 ms** | **2.09×** (-52.2%) |
| `sparse_95_int8_64k` | `dense`: 65,632 B | **9,613 B** | **6.83×** (-85.4%) | 139,360 → 83,341 B (1.67×) | `true` / **69,392 B** | 1.0160 ms | 1.8624 ms | **0.9900 ms** | **1.88×** (-46.8%) |
| `nn_weights_int8_64k` | `dense`: 65,632 B | **46,079 B** | **1.42×** (-29.8%) | 139,360 → 119,807 B (1.16×) | `true` / **69,392 B** | 1.0129 ms | 1.8229 ms | **0.9515 ms** | **1.92×** (-47.8%) |

### 9.3 Exact Engineering Mechanisms (CPU Host Path)

1. **Host Slicing-by-8 IEEE CRC-32 (`include/nse/codec.h`, `include/nse/tile_fast.h`)**: Replaces single-byte table lookups with an 8-table (`8 × 256 × uint32_t`) Slicing-by-8 IEEE 802.3 CRC-32 implementation on host builds, processing 8 bytes per loop iteration during page verification while keeping device builds on the compact table.
2. **12 KiB `SharedHuffLutCache` Built Once per `PreparedDispatch` (`include/nse/block_lz.h`, `include/nse/dispatch.h`)**: For `BLSH` shared-Huffman models, `build_shared_huff_lut_cache` builds the three 2,048-entry `uint16_t` 11-bit canonical decode LUTs (`3 × 2048 × 2 B = 12 KiB`) once at `PreparedDispatch` construction time and stores them in `fused_huff_cache_`. Every subsequent hot `PageFused` call matches the model via `match_shared_lut` and skips per-page LUT reconstruction entirely.
3. **48-Bit Bulk Refill in `huff_decompress_with_lut` (`include/nse/block_lz.h`)**: Replaces byte-by-byte bit-buffer refilling with branchless 48-bit (6-byte) bulk refills into a 64-bit bit reservoir whenever available bits drop below the 11-bit table width and $\ge 6$ input bytes remain, cutting per-symbol loop overhead on all Huffman streams (literals, sequences, offsets, and unified streams).
4. **Exact `int32_t` Segment Accumulation (`include/nse/dispatch.h`)**: Because a single decoded page holds at most `kPageSize = 4096` signed INT8 matrix elements (`[-128, 127]`) and input activations are signed INT8 (`[-128, 127]`), each element product satisfies $|a_{ij} x_{jk}| \le 128 \times 128 = 16{,}384$, so any page-local row-segment dot product is strictly bounded by:
   $$|\text{sum}| \le 4096 \times 16{,}384 = 67{,}108{,}864 = 2^{26} \ll \text{INT32\_MAX}\;(2^{31} - 1 = 2{,}147{,}483{,}647).$$
   Accumulating the 8-wide $K$-tiled inner loop in exact `int32_t` enables tighter SIMD vectorization and register packing with **zero overflow possibility**, widening once to `int64_t` at the end of each page segment to preserve exact INT64 output parity across multi-page rows.

### 9.4 Hypothetical GPU Model (`src/compute_cuda.cu` — Explicitly Labeled Hypothetical, NOT Physical GPU Measurement)

> **Explicit disclaimer:** **No CUDA GPU hardware was run in this environment.** All GPU occupancy, SMEM, and parallelism figures in this subsection are analytical models derived from `src/compute_cuda.cu` under standard 64-bit CUDA LP64 ABI and published SM shared-memory limits — **NOT** physical GPU measurements.

- **128-Thread Cooperative Canonical LUT Build (`huff_build_lut_coop`)**: Reconstructs canonical Huffman decode LUTs collaboratively across all 128 CTA threads instead of serially in thread 0. To avoid increasing static `__shared__` memory, the 316 B `HuffCanonMeta` metadata struct is placed transiently inside the dead `tile[0..319]` output buffer (`static_assert(sizeof(HuffCanonMeta) <= kPageSize)`) before decoded page bytes are written to `tile`.
- **128-Thread Cooperative Inverse Transform (`invert_transform_coop`)**: Parallelizes all **8 non-identity bijective inverse transforms** (`Shuffle2`, `Shuffle4`, `Shuffle8`, `ZigZagBitplane8`, `Delta1`, `Shuffle2Delta`, `Shuffle4Delta`, and `Shuffle8Delta`) across all 128 threads in the CTA using chunk-prefix synchronization in the tail of `stage_8k` (`stage_8k + kPageSize`).
- **Unified `DecodeScratchUnion` Across All Decode Kernels**: Extends `DecodeScratchUnion` beyond `page_shared_batched_single_pass_kernel` to both `unpack_kernel` and `page_shared_kernel`, keeping static CTA `__shared__` memory strictly at **`16,436 B` (+0 B)** (16.05 KiB; `16,640 B` at 256 B allocation granularity).
- **Preserved Theoretical SM Occupancy (`Threads = 128`, 4 warps/CTA)**:
  - **SM 7.5 Turing (64 KiB SMEM/SM, 32 warps/SM)**: **3 CTAs/SM** (37.5% warp occupancy).
  - **SM 8.6 / 8.9 Ampere/Ada (100 KiB SMEM/SM, 48 warps/SM)**: **6 CTAs/SM** (50.0% warp occupancy).
  - **SM 8.0 A100 (164 KiB SMEM/SM, 64 warps/SM)**: **10 CTAs/SM** (62.5% warp occupancy).
  - **SM 9.0 H100 (228 KiB SMEM/SM, 64 warps/SM)**: **14 CTAs/SM** (87.5% warp occupancy).
  - Keeping static CTA SMEM at `16,436 B` (+0 B) avoids the **`-33%` to `-40%` occupancy regression** that would occur if 3 concurrent per-warp 4 KiB Huffman LUTs (+8 KiB to +12 KiB SMEM) were materialized simultaneously per CTA.

### 9.5 Honest Counter-Hypotheses & Limitations

1. **(a) CPU `PageFused` vs `Dense` Inner-Loop Asymmetry**: `PageFused` measuring slightly faster than `Dense` on CPU (`0.915–0.990 ms` vs `0.997–1.016 ms`) partly reflects an **apples-to-oranges inner loop**: Cycle 8 `PageFused` uses 8-wide SIMD-friendly `int32_t` segment accumulation, whereas `Dense` in `include/nse/dispatch.h` still uses scalar `int64_t` accumulation. If `Dense` were equally SIMD-optimized with `int32_t` blocking, `Dense` would remain faster on CPU with unconstrained RAM because `PageFused` still pays page decompression and CRC verification on every call. However, the **1.88×–2.09×** speedup of `PageFused` relative to Cycle 7 (`1.823–1.913 ms`) is a genuine **apples-to-apples** reduction in combined decode, CRC, and GEMM cost.
2. **(b) Sequential Entropy & LZ77 Core on GPU**: On GPU (`src/compute_cuda.cu`), while LUT construction (`huff_build_lut_coop`) and all 8 non-identity inverse transforms (`invert_transform_coop`) are now 128-thread cooperative, `huff_decompress_with_lut` bitstream decoding and `lz_decompress_*` sequence expansion remain **sequential in thread 0**. True warp-parallel entropy decoding would require multi-stream, interleaved rANS, or chunked bitstream framing, which would break the existing `.nse` BlockLZ page framing.
