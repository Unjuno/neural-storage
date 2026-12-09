# Compressed Memory Arena Anti-Fragmentation (Phase A.5)

## Problem Statement and Bottleneck Analysis

In `Unjuno/neural-storage`, compressed pages and packed objects have highly variable sizes (e.g., 0 B for exact zero-residual neural pages, 64–512 B for sparse residuals, up to 4096 B for incompressible raw pages). Under copy-on-write updates and evictions, `StorageArena` previously suffered from two Phase A.5 bottlenecks:

1. **First-fit hole splitting:** `StorageArena::allocate()` scanned `chunks_` linearly with First-Fit only, repeatedly carving small requests out of large contiguous holes.
2. **Irrecoverable external fragmentation:** When total free bytes satisfied `n <= capacity() - used_` but no single contiguous free extent had length $\ge n$, `allocate()` immediately threw `"arena fragmented: no contiguous extent"` with no observability (`stats()`) and no defragmentation mechanism (`compact()`).

## Design and Compatibility Guarantees

All additions in `include/nse/storage_arena.h` preserve 100% backward compatibility with existing callers, tests, and ABIs:

- **ABI preserved:** `sizeof(StorageArena::Extent) == 24` unchanged; `StorageArena::Relocation` is fixed at `32` bytes (`static_assert`).
- **Default behavior preserved:** `StorageArena(capacity)` defaults to `AllocationPolicy::FirstFit`, preserving exact First-Fit placement and fixed-pointer stability for all existing callers.
- **No-throw `release()` preserved:** `AllocationPolicy::BestFit` scans `chunks_` without auxiliary heap-allocated free-tree structures, so `release()` remains strictly allocation-free and no-throw.
- **Strong-exception-safe sliding compaction (`compact()`):**
  - Pre-builds the compacted chunk map and `std::vector<Relocation>` before touching `bytes_` or `chunks_`. Any `std::bad_alloc` leaves the arena completely untouched.
  - Only live extents whose offset changes are moved and reported in `CompactionResult::relocations`; any already-packed prefix at `[0, k)` is untouched and retains pointer stability.
  - Tokens are never mutated or reissued during compaction; stale pre-compaction `Extent{token, old_offset, length}` handles are deterministically rejected by `checked()`.

## Mathematical Model and Correctness Proof

Bytes (`B`) denote 8-bit octets; counts are dimensionless (`1`).

| Symbol | Meaning | Unit | Domain / Assumptions | Type |
|---|---|---|---|---|
| $C$ | Arena capacity (`capacity()`) | B | $0 \le C \le \text{SIZE\_MAX}$ | Scalar integer |
| $U$ | Live allocated bytes (`used_bytes()`) | B | $0 \le U \le C$ | Scalar integer |
| $F$ | Total free bytes (`C - U`) | B | $0 \le F \le C$ | Scalar integer |
| $L_{\max}$ | Largest contiguous free extent | B | $0 \le L_{\max} \le F$ | Scalar integer |
| $R_{\text{frag}}$ | External fragmentation ratio | 1 | $0$ if $F=0$; else $1 - L_{\max}/F \in [0, 1)$ | Real scalar |
| $c_0, \dots, c_{m-1}$ | Live chunks ordered by offset $o_0 < \dots < o_{m-1}$ | — | Disjoint intervals $[o_i, o_i + \ell_i) \subseteq [0, C)$, $\ell_i \ge 1$ | Sequence |
| $n_i$ | Post-compaction offset of $c_i$ | B | $n_i = \sum_{j=0}^{i-1} \ell_j$ | Scalar integer |

**Theorem (In-Place Left-Slide Safety):** Sliding $c_0, \dots, c_{m-1}$ sequentially from $o_i$ to $n_i$ via `std::memmove` in increasing index order $i = 0, \dots, m-1$ preserves every live byte without auxiliary buffer allocation.

*Proof:*
1. Because live chunks are disjoint in $[0, C)$, all preceding chunks $c_0, \dots, c_{i-1}$ lie strictly before $o_i$, so $o_i \ge \sum_{j=0}^{i-1} \ell_j = n_i$ for all $i$.
2. When moving $c_i$ to $[n_i, n_i + \ell_i)$, every already-moved chunk $c_j$ ($j < i$) occupies $[n_j, n_j + \ell_j) \subseteq [0, n_i)$, which is disjoint from $[n_i, n_i + \ell_i)$.
3. Every not-yet-moved chunk $c_k$ ($k > i$) starts at $o_k \ge o_{i+1} \ge n_{i+1} = n_i + \ell_i$, which is also disjoint from $[n_i, n_i + \ell_i)$.
4. Thus $[n_i, n_i + \ell_i)$ can overlap only with $c_i$'s own source $[o_i, o_i + \ell_i)$, for which `std::memmove` has exact defined overlapping semantics.
5. After all moves, live chunks occupy $[0, U)$ contiguously and the single remaining free chunk (if $U < C$) occupies $[U, C)$ with $L_{\max} = F = C - U$, hence $R_{\text{frag}} = 0$. $\square$

## H / T / D / C / U Protocol

- **H (Falsifiable Hypothesis):**
  1. `AllocationPolicy::BestFit` matches an independent maximal-free-run Best-Fit oracle on 100% of 2048 seeded variable-size allocation/release steps with zero payload corruption.
  2. `StorageArena::compact()` reduces external fragmentation ratio $R_{\text{frag}}$ to exactly $0.0$, eliminates 100% of fragmentation-induced allocation failures when $n \le C - U$ on a 1500-step variable-size compressed-page churn workload (`64 KiB` arena), and preserves bit-identical payloads including overlapping self-moves.
- **T (Minimal Verification):** `arena_best_fit_and_compaction()` in `tests/test_storage_primitives.cpp`, executed via GitHub Actions CI (`Release` and `Debug` with `NSE_SANITIZE=ON` ASan+UBSan).
- **D (Decision Criteria):** `PASS` iff all CI matrix jobs compile cleanly and pass all CTest targets including `nse_storage_primitives_tests` with zero sanitizer errors and `bfc.frag_failures == 0`. `FAIL` on any oracle mismatch, payload mismatch, stale-extent acceptance, or sanitizer error. `UNCERTAIN` for GPU HBM compaction bandwidth and concurrent-kernel pause latency.
- **C (Alternative / Counter-Hypotheses):**
  - Compaction requires callers (e.g., `StorageService` / `PagePool` / GPU page directory) to update stored `Extent::offset` handles and ensure no raw pointer or in-flight GPU kernel references moved extents during the compaction barrier.
  - Under pathological steady-state churn near 99% occupancy, frequent compaction increases write amplification (`moved_bytes`). In production, compaction should be gated by an explicit threshold (e.g., on-demand on fragmentation failure or when $R_{\text{frag}} > \theta$).
  - Best-Fit linear scan is $O(N_{\text{chunks}})$ per allocation; for arenas with tens of thousands of small chunks, a size-indexed free structure (with pre-allocated intrusive nodes to preserve no-throw `release()`) will be required.
- **U (Uncertainties & Limitations):**
  - Verification runs on GitHub Actions CPU runners (`ubuntu-latest`); GPU-resident HBM compaction (async DMA / warp-cooperative sliding copy + GPU page table epoch swap) is not yet benchmarked on real GPU hardware.
  - Integration of `StorageArena::compact()` with `StorageService` / `PagePool` live extent tables is intentionally decoupled here so this PR remains conflict-free with open Phase A PRs (#2, #3, and `rd/hybrid-codec-direct-gemm-page-cow`).
