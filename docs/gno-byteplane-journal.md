# Direct Stride-2 `BytePlaneDirect` GEMM, Zero-Copy Admitted Raw Fast Path, and Page-Granular CVAS Delta Journal

This document records the Phase A/C/D optimization cycle stacked on PR #12 (`rd/phase-d-hybrid-cvas-codecs`). It addresses the three remaining bottlenecks identified in the PR #12 10-workload evaluation:

1. **Stride-2 BF16/FP16 Compute Bottleneck (`nn_tensor_bf16_bytes`)**: PR #12 compressed BF16 bytes by 5.45× via `BytePlaneLz` (`78,095 B` → `14,334 B`), but had to decode every 4 KiB page before GEMM (`0.06x` CPU K=1, `0.22x` CPU K=8).
2. **Checked Fallback Overhead on Admitted Immutable Pages (`random_incompressible`, `BlockLz`)**: PR #12 copied raw pages into a 4 KiB stack buffer and recomputed CRC-32 on every GEMM call (`0.07x` CPU K=1 on `random_incompressible`, `0.06x` on `BlockLz`), even though `GnoCvasAdapter` already verifies every page CRC-32 at `admit_*` and `update_page_cow`.
3. **Persistent Write Amplification for CVAS CoW Updates**: Phase A.1/A.4 requires page-granular persistent delta journaling and compaction so a 1-page CoW mutation does not rewrite the entire object snapshot on disk.

All wire formats (`v1`–`v5`), PR #9 (`admit_object`), and PR #12 (`admit_hybrid_object`) remain 100% backward compatible. `Unjuno/gpu-native-os` is referenced read-only and never modified.

## 1. Mathematical Foundation

### Theorem 1 (Exact Direct Stride-2 Prefix-Sum GEMM on `BytePlaneDirect`)
Let a compressed page represent logical bytes $A[p_0 \dots p_0 + L - 1]$ partitioned into two stride-2 byte planes:
- Plane 0 (even page offsets $2j$): encoded as `ModeSparse` (mode byte $m_0$ plus sparse exceptions $(j, v)$), `RleRuns` (run-length encoded intervals), `PeriodicRle` (base period $P$ with runs), or `RawPlane`.
- Plane 1 (odd page offsets $2j + 1$): independently encoded in any of the same four modes.

For any input matrix $X \in [-128, 127]^{C \times K}$ and any row $r$, define the even-column and odd-column prefix-sum tables of $X$:
$$P_{\text{even}}[c, k] = \sum_{\substack{0 \le j < c \\ j \equiv 0 \pmod 2}} \text{signed}(X[j, k]), \qquad P_{\text{odd}}[c, k] = \sum_{\substack{0 \le j < c \\ j \equiv 1 \pmod 2}} \text{signed}(X[j, k]).$$

For any contiguous plane interval $j \in [j_0, j_1)$ with constant signed byte value $v \in [-128, 127]$ on plane $p \in \{0, 1\}$, every element maps to linear byte index $i = p_0 + 2j + p$, which splits cleanly across row boundaries $r = \lfloor i / C \rfloor$, $c = i \bmod C$. Within a single row $r$, all indices from plane $p$ share a constant column parity:
$$\text{parity}(r, p) = (p_0 + p - r \cdot C) \bmod 2.$$
Therefore, for any sub-interval of columns $[c_a, c_b)$ within row $r$ belonging to plane $p$, its exact contribution to $Y[r, k]$ is:
$$\Delta Y[r, k] = v \cdot \bigl(P_{\text{parity}(r, p)}[c_b, k] - P_{\text{parity}(r, p)}[c_a, k]\bigr),$$
computed in $O(K)$ time regardless of interval length, for **both even and odd $C$**, with zero 4 KiB page materialization. When `PeriodicRle` satisfies $2P \mid C$ and $p_0 \bmod C = 0$, every row covered by the page shares the identical periodic contribution vector, reducing work from $O(R_{\text{page}} \cdot \#\text{runs} \cdot K)$ to $O(\#\text{runs} \cdot K + R_{\text{page}} \cdot K)$.

### Theorem 2 (Immutable Arena Integrity Boundary)
Because `GnoCvasAdapter` owns its compressed `StorageArena` privately and verifies CRC-32 unconditionally on `admit_object`, `admit_hybrid_object`, `admit_exported_snapshot`, `update_page_cow`, and `read_range`, omitting per-call CRC-32 inside `submit_gemm_job` (`verify_crc_on_compute_ == false` by default, matching `PreparedMatvec` in `docs/direct-compute.md`) preserves exact bit-for-bit equality while allowing `kGnoCodecRaw` tiles to scan directly from the arena pointer with zero 4 KiB stack copy. Callers requiring per-compute corruption detection can opt in via `set_verify_crc_on_compute(true)`.

### Theorem 3 (Crash-Safe Page-Granular Delta Journal & Compaction)
`GnoDeltaJournal` (`include/nse/gno_delta_journal.h`) encodes explicit little-endian framed records (`magic = "GNOJ"`, `version = 1`, 28-byte header with independent 4-byte `header_crc32` over `header[0..23]` + payload + 4-byte `payload_crc32` over `header[0..27] || payload`):
- `Checkpoint` (type 1): full object metadata, models, optional shared low-rank basis, and compressed page extents.
- `CowPageDelta` (type 2): `(page_idx, 32-byte GnoExtentDesc, compressed_payload)` for a single CoW-mutated page with strictly monotonic `content_version`.

During `replay_into(adapter)`:
1. Every record header is verified against `header_crc32` before trusting `payload_bytes`. Any corrupted header—including an interior `payload_bytes` field inflated past EOF—fails closed immediately (`std::runtime_error`), preventing silent truncation of committed deltas.
2. After at least one verified record, a genuinely truncated **final** record (either `< 32 B` remaining or an authentic `header_crc32` whose payload ends past EOF) or a CRC-mismatched final record is treated as an incomplete crash tail (`repaired_torn_tail = true`) and safely ignored.
3. Every restored page is re-verified against its page CRC-32 inside `admit_exported_snapshot` before any handle or PTE is published.
4. `compact()` replays and validates each recovered object independently using dynamically derived arena capacity (avoiding any fixed 16 MiB total cap across ASIDs) and deterministically rewrites one fresh `Checkpoint` per object in ascending `object_tag` order.

## 2. 10-Workload Evaluation (PR #12 vs This Cycle)

Reproduced with GCC 12.2.0 (`-O3`, Release) via:
```sh
python3 tools/phase_d_hybrid_eval.py ./build-hyb-rel/nse_gno_hybrid_bench . docs/gno-hybrid-results.json
```

**Strict separation of metrics**: Byte counts and direct tile ratios are deterministic; `CPU K=1` and `CPU K=8` are host CPU median wall-clock speedups vs a dense `int64` reference; `GPU 16M Sim` is an explicitly hypothetical analytical 16 MiB async pipeline model (no physical GPU timing claim).

| Workload | Raw B | PR #12 B | New B | Codec | Direct Tiles | CPU K=1 (PR #12 → New) | CPU K=8 (PR #12 → New) | GPU 16M Sim |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `real_src_storage` | 25,344 | 13,368 | **13,368** | `BlockLz` | 0/7 | 0.06x → **0.22x** | 0.21x → **0.49x** | 1.90x |
| `real_doc_contract` | 17,664 | 12,775 | **12,775** | `BlockLz` | 0/5 | 0.06x → **0.22x** | 0.21x → **0.48x** | 1.39x |
| `os_page_meta_cow` | 131,072 | 3,953 | **3,953** | `Neural` | 32/32 | 1.88x → **1.90x** | 3.17x → **3.22x** | 29.55x |
| `nn_weights_int8_pruned` | 131,072 | 19,769 | **19,769** | `Neural` | 32/32 | 4.93x → **4.92x** | 7.54x → **7.52x** | 6.52x |
| `nn_tensor_bf16_bytes` | 131,072 | 14,334 | **13,759** | `BytePlaneDir` | **27/32** | 0.06x → **1.14x** | 0.22x → **2.23x** | 8.90x → **9.26x** |
| `sparse_1pct` | 131,072 | 3,956 | **3,956** | `Neural` | 32/32 | 16.94x → **16.23x** | 30.85x → **31.49x** | 29.53x |
| `lowrank_rank2_int8` | 131,072 | 2,256 | **2,256** | `LowRank` | 32/32 | 17.36x → **17.14x** | 30.59x → **38.74x** | 28.98x |
| `structured_coord_affine` | 131,072 | 0 | **0** | `Neural` | 32/32 | 11.46x → **11.00x** | 8.63x → **8.11x** | 43.34x |
| `random_incompressible` | 131,072 | 131,072 | **131,072** | `Raw` | 0/32 | 0.07x → **0.44x** | 0.23x → **0.60x** | 1.00x |
| `frequent_update_trace` | 65,536 | 0 | **0** | `Neural` | 16/16 | 9.99x → **9.41x** | 8.33x → **7.75x** | 28.98x |

### Persistent Delta Journal Write Amplification (Phase A.1 / A.4)

| Workload | CoW Updates | Checkpoint B | Total Delta B | Compacted B | Journal WA vs Full Checkpoint |
|---|---:|---:|---:|---:|---:|
| `real_src_storage` | 4 | 14,448 | 7,461 | 14,456 | **0.129x** (7.7× less) |
| `real_doc_contract` | 4 | 13,791 | 9,971 | 13,797 | **0.181x** (5.5× less) |
| `os_page_meta_cow` | 16 | 5,432 | 3,059 | 5,480 | **0.035x** (28.4× less) |
| `nn_weights_int8_pruned` | 4 | 21,248 | 2,816 | 21,260 | **0.033x** (30.2× less) |
| `nn_tensor_bf16_bytes` | 4 | 15,238 | 1,932 | 15,266 | **0.032x** (31.5× less) |
| `sparse_1pct` | 4 | 5,435 | 782 | 5,447 | **0.036x** (27.8× less) |
| `lowrank_rank2_int8` | 4 | 3,783 | 769 | 4,144 | **0.051x** (19.7× less) |
| `random_incompressible` | 4 | 132,150 | 16,640 | 132,150 | **0.031x** (31.8× less) |
| `frequent_update_trace` | 32 | 967 | 2,224 | 1,079 | **0.072x** (13.9× less) |

*(Note: adding the 4-byte `header_crc32` adds 4 bytes per framed journal record.)*

## 3. Honest Limitations & Pareto Trade-offs

- **5/32 pages on `nn_tensor_bf16_bytes` still pick `BytePlaneLz`**: Under the 12.5% Pareto tie-breaking budget, 5 pages compressed sufficiently better with `BytePlaneLz` than `BytePlaneDirect` to stay on `BytePlaneLz`, leaving `27/32` direct tiles. Even so, BF16 storage dropped another 4.0% (`14,334 B` → `13,759 B`) while CPU K=1 rose **19.0×** (`0.06x` → `1.14x`) and K=8 rose **10.1×** (`0.22x` → `2.23x`).
- **`random_incompressible` CPU overhead (`0.44x` K=1 / `0.60x` K=8)**: Eliminating the 4 KiB copy and per-call CRC-32 sped up K=1 by **6.3×** (`0.07x` → `0.44x`), but CVAS page-table lookup, TLB probing, and 4-band scheduler ring dispatch still incur fixed per-tile overhead compared to a flat raw pointer loop.
- **`BlockLz` text/source fallback (`0.22x` K=1 / `0.49x` K=8)**: Arbitrary LZ77 back-references over ASCII source/markdown text cannot be algebraically reduced to prefix sums without a full page decode, so CPU speedup improved **3.7×** (`0.06x` → `0.22x`) solely from removing redundant CRC-32.
- **No physical GPU execution**: All timings are host CPU measurements; GPU numbers are analytical simulations only.

## 4. Verification Protocol (H/T/D/C/U)

- **H (Hypothesis)**: Direct stride-2 prefix-sum GEMM (`BytePlaneDirect`), zero-copy admitted raw scan, and header-CRC-protected page-granular delta journaling eliminate the BF16 compute bottleneck, raw fallback regression, full-snapshot persistent write amplification, and interior-length truncation ambiguity without breaking ABI or accuracy.
- **T (Tests)**: `tests/test_gno_byteplane_journal.cpp` verifies all 4 `BytePlaneDirect` plane modes + truncation/header corruption rejection, exact batched GEMM across odd/even/prime shapes (`1×1`, `3×5000`, `17×4097`, `64×256`, `256×512`, `19×313`) before and after CoW, zero-copy Raw vs `set_verify_crc_on_compute(true)` parity, 32-delta persistent journaling + file save/load + crash torn-tail recovery (truncated and bad-CRC tails) + fail-closed interior payload and interior `payload_bytes` length corruption rejection + `compact()` (including two 9 MiB objects across distinct ASIDs totaling 18 MiB > 16 MiB), and a 64-seed randomized end-to-end persist→compact→recover→GEMM oracle.
- **D (Determinism)**: All codec outputs, wire records, CRC-32 checksums, compacted checkpoint ordering, and `int64` GEMM outputs are bit-exact and deterministic across runs.
- **C (CI / Sanitizers)**: Verified via GitHub Actions Release (`-O3`) and Debug + ASan/UBSan (`-DNSE_SANITIZE=ON`) CTest pipelines.
- **U (Unverified)**: Physical CUDA kernel execution and NVMe direct persistence remain unverified without GPU hardware.
