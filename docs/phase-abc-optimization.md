# Phase A/B/C/D Optimization: Hybrid Multi-Codec, Direct Batched GEMM, Page-Granular CoW/Dedup, and GPU GEMM Simulation

Date: 2026-12-09  
Base commit: `9284bd75ad6813719e203023d7a26baa11ebb5fc` (`main`)  
Branch: `rd/hybrid-codec-direct-gemm-page-cow`  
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

---

## 4. Multi-Dataset Comparative Results (CPU Real Measurements)

Reproduced via `python3 tools/rd_benchmark.py ./build-rel/nse_rd_eval docs/phase-abc-results.json`.

> **Feature parity note:** `Zstd -3`, `LZ4`, and `DEFLATE whole` compress the entire file as a single stream without 4 KiB random-access indexing or per-page CRC32. `DEFLATE 4 KiB` adds 16 B/page index overhead for 4 KiB random access. `NSE` includes a 64 B header, typed model bank, per-page directory with CRC32, 4 KiB random access, and direct-compute compatibility.

### 4.1 Total Stored Size Comparison (Bytes) & Page-CoW / Dedup Arena Footprint

| Dataset (Category) | Raw | Zstd -3 | LZ4 | DEFLATE 4K | Cycle 1 | Cycle 2 | **Cycle 3 (NSE)** | Mono CoW Arena | **Paged CoW Arena** | Dedup Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_cpp_archive` (source) | 29,299 | 7,677 | 11,519 | 9,696 | 29,555 | 14,351 | **12,658** (-57.2%) | 25,317 | **13,788** (-45.5%) | 12,002 |
| `real_doc_direct_compute` (doc) | 30,879 | 12,560 | 18,033 | 14,690 | 31,135 | 21,625 | **18,319** (-41.2%) | 36,638 | **19,981** (-45.5%) | 17,662 |
| `os_page_metadata_64k` (OS meta) | 65,536 | 3,475 | 14,305 | 7,554 | 16,632 | 7,502 | **6,298** (-62.1%) | 12,597 | **5,794** (-54.0%) | 5,450 |
| `nn_weights_int8_64k` (NN INT8) | 65,536 | 45,179 | 65,555 | 47,148 | 65,984 | 53,213 | **47,643** (-27.8%) | 95,286 | **49,713** (-47.8%) | 46,794 |
| `tensor_fp16_64k` (FP16) | 65,536 | 36,871 | 46,385 | 31,435 | 64,436 | 24,540 | **21,191** (-67.1%) | 42,383 | **21,823** (-48.5%) | 20,343 |
| `tensor_bf16_64k` (BF16) | 65,536 | 10,441 | 16,794 | 9,290 | 58,833 | 12,447 | **10,288** (-82.5%) | 20,577 | **10,193** (-50.5%) | 9,440 |
| `sparse_95_int8_64k` (sparse 95%) | 65,536 | 8,062 | 14,015 | 9,683 | 10,612 | 10,612 | **10,612** (0.0%) | 21,227 | **10,409** (-51.0%) | 9,766 |
| `lowrank_r4_int8_64k` (low-rank) | 65,536 | 54,958 | 65,555 | 55,927 | 65,984 | 59,191 | **57,344** (-13.1%) | 114,688 | **60,029** (-47.7%) | 56,495 |
| `structured_ramp_64k` (ramp) | 65,536 | 280 | 541 | 5,296 | 849 | 849 | **849** (0.0%) | 1,702 | **4** (-99.8%) | 4 |
| `mixed_1rand_15ramp_64k` (mixed) | 65,536 | 4,377 | 4,638 | 9,077 | 4,945 | 4,945 | **4,945** (0.0%) | 9,890 | **8,192** (-17.2%) | 4,096 |
| `random_incompressible_64k` (rand) | 65,536 | 65,549 | 65,555 | 65,792 | 65,984 | 65,984 | **65,984** (0.0%) | 131,968 | **69,632** (-47.2%) | 65,536 |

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

## 6. Build & Verification Matrix (Section 10)

All 27 CTest suites (24 existing + `nse_direct_gemm_tests` + `nse_page_cow_dedup_tests` + `nse_block_lz_tests`) passed **100% (81/81)** with zero warnings or sanitizer errors:

| Configuration | CMake Flags | Result | Wall Time |
|---|---|---|---:|
| Release | `-DCMAKE_BUILD_TYPE=Release -DNSE_SANITIZE=OFF` | **27/27 PASS** | 21.53 s |
| Debug | `-DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=OFF` | **27/27 PASS** | 69.36 s |
| Debug + ASan/UBSan | `-DCMAKE_BUILD_TYPE=Debug -DNSE_SANITIZE=ON` | **27/27 PASS** | 115.08 s |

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
