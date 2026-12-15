# Stride-4 `BytePlaneDirect4` Direct GEMM, Fused Streaming `BlockLz` GEMM, and Durable POSIX `FileDeltaJournal`

This document records the Phase A/C/D systems cycle stacked on PR #14 (`rd/phase-cd-byteplane-direct-journal`). It addresses three bottlenecks remaining after PR #14:

1. **4-Byte-Stride Tensor & OS Metadata Coverage (`kGnoCodecBytePlaneDirect4 = 7`)**: PR #14 added stride-2 `BytePlaneDirect` for BF16/FP16 payloads, leaving 32-bit FP32/INT32 weights, activations, KV-cache, and OS 32-bit page-table arrays without a stride-4 zero-decode direct GEMM path.
2. **Two-Pass `BlockLz` GEMM Overhead (`real_src_storage`, `real_doc_contract`)**: In PR #14, `BlockLz` pages decoded a full 4 KiB buffer and then ran a separate `int64` scan (`0.22x` CPU K=1, `0.48x`–`0.49x` CPU K=8 vs dense reference).
3. **Real POSIX Filesystem Durability for the CVAS Delta Journal (`FileDeltaJournal`)**: PR #14's `GnoDeltaJournal` operated in memory with `std::ofstream` save/load helpers; production crash recovery requires real `write()` + `fsync()`, on-disk torn-tail `ftruncate()` + `fsync()`, fail-closed interior corruption rejection, and atomic `compact()` via temp-file `fsync()` + `rename()` + parent-directory `fsync()`.

All archive wire formats (`v1`–`v5`), PR #9 (`admit_object`), PR #12 (`admit_hybrid_object`), PR #14 (`BytePlaneDirect`, `GnoDeltaJournal`), and `Unjuno/gpu-native-os` interfaces remain 100% backward compatible.

## 1. Design & Mathematical Foundation

### 1.1 Stride-4 `BytePlaneDirect4` Codec & Mod-4 Prefix-Sum GEMM
`kGnoCodecBytePlaneDirect4 = 7` partitions any $\le 4\text{ KiB}$ page of length $L \ge 12$ into 4 stride-4 byte planes $s \in \{0, 1, 2, 3\}$ of lengths $n_s = \lfloor (L + 3 - s) / 4 \rfloor$, where plane $s$ stores bytes at page offsets $4t + s$. Each plane independently selects the smallest exact direct-computable mode:
- `ModeSparse (0)`: modal byte + sparse exceptions $(t, v)$,
- `RleRuns (1)`: run-length intervals $(v, \text{len}-1)$,
- `PeriodicRle (2)`: base period $P \in \{8, 16, 32, 64, 128, 256\}$ encoded as RLE + sparse exceptions,
- `RawPlane (3)`: uncompressed $n_s$ bytes.

The 10-byte little-endian header stores `[modes[0..3], u16 sz0, u16 sz1, u16 sz2]` (with `sz3` derived from payload length). Pages are emitted only when strictly smaller than raw and adopted by `admit_hybrid_object` / `update_page_cow` only when Pareto-better (strictly smaller, or equal size vs a non-direct codec).

For batched GEMM $Y = A X$ with $X \in [-128, 127]^{C \times K}$, `submit_gemm_job` precomputes four mod-4 column prefix-sum tables only when at least one page uses `kGnoCodecBytePlaneDirect4`:
$$P_{\ell}[k, c] = \sum_{\substack{0 \le j < c \\ j \equiv \ell \pmod 4}} \text{signed}(X[j, k]), \qquad \ell \in \{0, 1, 2, 3\}.$$

For any constant-value interval $t \in [t_0, t_1)$ on plane $s$ spanning linear bytes $g = p_0 + 4t + s$, every row $r$ intersecting $[g_{\text{lo}}, g_{\text{hi}})$ has a single constant column lane:
$$\ell(r, s) = (p_0 + s - r \cdot C) \bmod 4.$$
Thus each row segment $[c_0, c_1)$ contributes $v \cdot (P_{\ell(r,s)}[k, c_1] - P_{\ell(r,s)}[k, c_0])$ in $O(K)$ time for **all** matrix shapes ($C \bmod 4 \in \{0, 1, 2, 3\}$, arbitrary odd/even rows and columns) with **zero 4 KiB page materialization**. When `PeriodicRle` satisfies $4P \mid C$ and $p_0 \bmod C = 0$, every row in the page shares the identical periodic row dot product, computed once per page using a stack buffer for $K \le 64$.

### 1.2 Fused Single-Pass Streaming `BlockLz` Decode-and-Accumulate GEMM
`gno_hybrid::fused_gemm_block_lz` eliminates the two-pass 4 KiB decode-then-scan penalty on `kGnoCodecBlockLz` pages:
- Uses an uninitialized 4 KiB stack window (`uint8_t win[4096]`, zero heap allocation, no 4 KiB zero-fill).
- Uses fast `memcpy` for non-overlapping matches (`dist >= mlen`), `memset` for RLE matches (`dist == 1`), and chunked `memcpy` for overlapping matches (`1 < dist < mlen`).
- Streams completed row segments immediately into `Y` while hot in L1 cache, using **bit-exact** `int32_t` page-local accumulators (bounded by $4096 \times 128^2 = 67{,}108{,}864 \ll 2^{31}-1$) before widening into `int64_t Y`, with specialized register-tiled loops for `K == 1`, `K == 8`, and K-tiled general `K`.
- Supports optional `verify_crc_on_compute` CRC-32 verification over the completed window.

### 1.3 Durable POSIX `FileDeltaJournal`
`nse::gno_journal::FileDeltaJournal` (`include/nse/gno_delta_journal.h`) implements a POSIX file-backed journal sharing the exact little-endian `GNOJ` wire format with the intact in-memory `GnoDeltaJournal`:
- `open_or_create(path)`: RAII descriptor management (`O_RDWR | O_CREAT`, mode `0644`).
- `append_checkpoint(...)` / `append_cow_delta(...)`: full-loop `write()` handling `EINTR`/short writes followed by `fsync(fd)`.
- `recover(adapter)`: replays verified records into `adapter` (full per-page CRC-32 validation inside `admit_exported_snapshot`). A truncated or bad-CRC final record triggers on-disk `ftruncate(fd, valid_bytes)` + `fsync(fd)` (`repaired_torn_tail = true`) so subsequent appends remain cleanly framed. Any interior header/CRC/payload/version corruption fails closed (`std::runtime_error`) without truncating the file or publishing handles.
- `compact(...)`: replays verified state into fresh checkpoints, writes to `<path>.compact.tmp`, calls `fsync(tmp_fd)`, closes `tmp_fd`, atomically replaces `<path>` via `rename()`, calls `fsync()` on the parent directory, and reopens `fd_` on the new inode.

## 2. 12-Workload Evaluation (PR #14 vs This Cycle)

Reproduced with GCC 12.2.0 (`-O3`, Release) via:
```sh
python3 tools/phase_d_hybrid_eval.py ./build-rel/nse_gno_hybrid_bench . docs/gno-hybrid-results.json
```

**Strict separation of metrics**:
- **Deterministic metrics**: Byte counts (`Raw B`, `PR #9 B`, `Hybrid B`, `Dfl4K`, `Zstd`), direct tile counts, and journal write amplification (`Journal WA`) are exact and deterministic.
- **Host CPU wall-clock timings**: `CPU K=1` and `CPU K=8` are median host CPU speedups vs a dense `int64` reference (`tools/gno_hybrid_bench.cpp`).
- **Hypothetical GPU simulation**: `GPU 16M Sim` is an explicitly hypothetical analytical 16 MiB async I/O–compute overlap model (not physical GPU hardware execution).

| Workload | Raw B | PR #9 B | Hybrid B | Dfl4K B | Zstd B | Dominant Codec | Direct Tiles | CPU K=1 (PR #14 → New) | CPU K=8 (PR #14 → New) | GPU 16M Sim | Journal WA |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `real_src_storage` | 25,344 | 25,344 | 13,368 | 9,691 | 7,501 | `BlockLz` | 0/7 | 0.22x → **0.39x** | 0.49x → **1.00x** | 1.90x | 0.129x |
| `real_doc_contract` | 17,664 | 17,664 | 12,775 | 8,705 | 7,136 | `BlockLz` | 0/5 | 0.22x → **0.43x** | 0.48x → **1.27x** | 1.39x | 0.181x |
| `os_page_meta_cow` | 131,072 | 3,953 | 3,953 | 11,098 | 4,496 | `Neural` | 32/32 | 1.90x → 1.92x | 3.22x → 2.94x | 29.55x | 0.035x |
| `nn_weights_int8_pruned` | 131,072 | 19,769 | 19,769 | 22,593 | 16,959 | `Neural` | 32/32 | 4.92x → 4.90x | 7.52x → 7.63x | 6.52x | 0.033x |
| `nn_tensor_bf16_bytes` | 131,072 | 78,095 | 13,759 | 19,599 | 9,562 | `BytePlaneDir` | 27/32 | 1.14x → 1.24x | 2.23x → 2.28x | 9.26x | 0.032x |
| `sparse_1pct` | 131,072 | 3,956 | 3,956 | 7,271 | 3,976 | `Neural` | 32/32 | 16.23x → 17.07x | 31.49x → 24.96x | 29.53x | 0.036x |
| `lowrank_rank2_int8` | 131,072 | 130,308 | 2,256 | 8,320 | 2,212 | `LowRank` | 32/32 | 17.14x → 16.80x | 38.74x → 30.67x | 28.98x | 0.051x |
| `structured_coord_affine` | 131,072 | 0 | 0 | 3,808 | 1,595 | `Neural` | 32/32 | 11.00x → 10.61x | 8.11x → 7.45x | 43.34x | 0.000x |
| `random_incompressible` | 131,072 | 131,072 | 131,072 | 131,904 | 131,085 | `Raw` | 0/32 | 0.44x → 0.42x | 0.60x → 0.56x | 1.00x | 0.031x |
| `frequent_update_trace` | 65,536 | 0 | 0 | 1,600 | 563 | `Neural` | 16/16 | 9.41x → 9.94x | 7.75x → 7.35x | 28.98x | 0.072x |
| `nn_tensor_fp32_bytes` *(new)* | 131,072 | 110,622 | **12,702** | 18,417 | 6,790 | `BytePlaneDir4` | **32/32** | **3.76x** | **5.08x** | **10.00x** | **0.034x** |
| `os_int32_page_table` *(new)* | 131,072 | 107,329 | **12,076** | 25,397 | 5,644 | `BytePlaneDir4` | **32/32** | **3.89x** | **6.81x** | **10.50x** | **0.034x** |

All 10 existing workloads preserve identical compressed byte counts (zero regression), while:
- `real_src_storage` improved **1.77×** at K=1 (`0.22x` → `0.39x`) and **2.04×** at K=8 (`0.49x` → `1.00x`, reaching parity with dense `int64` reference despite on-the-fly LZ77 decode).
- `real_doc_contract` improved **1.95×** at K=1 (`0.22x` → `0.43x`) and **2.65×** at K=8 (`0.48x` → `1.27x`, surpassing the dense `int64` reference).
- `nn_tensor_fp32_bytes` achieves **10.32×** compression (`131,072 B` → `12,702 B`, 31% smaller than 4 KiB DEFLATE), `32/32` direct zero-decode tiles, `3.76x` CPU K=1, and `5.08x` CPU K=8.
- `os_int32_page_table` achieves **10.85×** compression (`131,072 B` → `12,076 B`, 52% smaller than 4 KiB DEFLATE), `32/32` direct zero-decode tiles, `3.89x` CPU K=1, and `6.81x` CPU K=8.

## 3. Honest Limitations & Pareto Trade-offs

- **`BlockLz` K=1 still below 1.0x (`0.39x`–`0.43x`)**: For single-vector matvec (`K=1`), LZ77 token parsing and 4 KiB sliding-window reconstruction remain more expensive per byte than a flat raw dot product on small (5–7 page) text files; the fused path reaches/exceeds dense parity only when compute amortizes decode (`K=8`: `1.00x`–`1.27x`).
- **Stream compressors (`zstd -3`) vs 4 KiB page-local codecs**: On `nn_tensor_fp32_bytes` (`12,702 B` vs `zstd 6,790 B`) and `os_int32_page_table` (`12,076 B` vs `zstd 5,644 B`), whole-stream `zstd` achieves ~2× smaller size because it exploits cross-page redundancy and entropy coding, whereas `BytePlaneDirect4` enforces strict 4 KiB random-access pages and zero-decode algebraic GEMM.
- **`BytePlaneDirect4` on high-entropy FP32 mantissas**: Arbitrary unquantized FP32 weights with uniformly random low mantissa bytes will store those planes as `RawPlane` and only compress exponent/sign planes; when total size does not beat `BlockLz`/`BytePlaneLz`/`Raw`, admission falls back cleanly.
- **POSIX durability boundary**: `FileDeltaJournal` exercises real Linux `write()`/`fsync()`/`ftruncate()`/`rename()` and parent-directory `fsync()`, which protects against process crashes and simulated torn tails, but actual power-loss durability also depends on storage-device write-cache flush semantics.
- **No physical GPU execution**: All timings are host CPU measurements; `GPU 16M Sim` values are analytical simulations only.

## 4. Verification Protocol (H/T/D/C/U)

- **H (Hypothesis)**: Stride-4 mod-4 prefix-sum GEMM (`BytePlaneDirect4`), row-flushed fused streaming `BlockLz` GEMM, and POSIX `FileDeltaJournal` extend zero-decode compute to 32-bit structured payloads, double `BlockLz` CPU throughput, and provide real POSIX crash-safe persistence without breaking ABI or accuracy.
- **T (Tests)**: `tests/test_gno_stride4_posix_journal.cpp` (using Release-active `NSE_CHECK`) verifies:
  1. `BytePlaneDirect4` lossless round-trip across all 4 plane modes, truncation/corruption rejection, non-expansion on random pages, and exact batched GEMM parity across `cols % 4 == 0, 1, 2, 3`, `K = 1, 5, 8`, and page-crossing shapes before and after CoW.
  2. Fused `BlockLz` GEMM exact parity against dense oracle on multi-page workloads (`K = 1, 8, 11`), exercising literal runs, RLE (`dist == 1`), overlapping, and non-overlapping matches under both `verify_crc_on_compute = false` and `true`.
  3. `FileDeltaJournal` real filesystem persistence (`open_or_create`, `append_checkpoint`, 16 `append_cow_delta` writes), reopen + `recover()` exactness and GEMM parity, real on-disk `truncate()` torn-tail recovery + clean post-repair append, atomic `compact()` (temp-file cleanup + new-inode reopen + post-compaction append), and interior bit-flip fail-closed rejection (no truncation, zero published handles).
- **D (Determinism)**: All codec outputs, wire records, CRC-32 checksums, and `int64` GEMM outputs are bit-exact and deterministic.
- **C (CI / Sanitizers)**: Full 30/30 Release CTest pass (0 compiler warnings under `-Wall -Wextra -Wpedantic -Werror` on all GNO targets) and 6/6 Debug + ASan/UBSan GNO test pass (0 sanitizer/leak/UB errors).
- **U (Unverified)**: Physical CUDA kernel execution and device-native NVMe persistence remain unverified without GPU hardware.
