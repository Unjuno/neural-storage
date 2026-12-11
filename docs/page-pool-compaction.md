# PagePool × StorageArena Synchronized Defragmentation (Phase A.5 / Issue #10)

## 1. Bottleneck Analysis

On `main` (`4b6ed2bf`), `StorageArena` (PR #6) provided `AllocationPolicy::BestFit`, fragmentation telemetry (`stats()`), and strong-exception-safe sliding compaction (`compact()`), while `PagePool` (PR #4) provided content-addressed page-granular Copy-on-Write and deduplication (`enable_page_cow_dedup = true`). However, the two layers were decoupled:

1. **Fragmentation-induced OOM in `PagePool::intern()`**: Variable-size compressed pages (64 B–4096 B across `kCoordinateModel`, `kBlockLzModel`, and `kRaw`) fragment `StorageArena` under CoW churn. Even when total free bytes $C - U \ge s$, `arena_->allocate(copy)` threw `"arena fragmented: no contiguous extent"`.
2. **Stale `Block::extent.offset` handles**: Calling `StorageArena::compact()` directly invalidated every moved `PagePool::Block::extent`, because `PagePool` had no $O(|\mathcal{R}|)$ token-to-block relocation index.

## 2. Architecture & Invariants

`include/nse/page_pool.h` closes this gap with zero ABI changes and zero modifications to `StorageService` callers:

- **Token relocation index (`by_token_`)**: Maps each live `Extent::token` to `std::weak_ptr<Block>` (non-const `Block` internally; `BlockPtr = std::shared_ptr<const Block>` externally via implicit conversion, eliminating any `const_cast` UB).
- **$O(|\mathcal{R}|)$ synchronized compaction (`PagePool::compact()`)**:
  1. Invokes `arena_->compact()`, which pre-builds compacted chunk metadata before moving any bytes (strong exception safety).
  2. Iterates the fixed 32-byte `StorageArena::Relocation` list $\mathcal{R}$ and updates `b->extent.offset = rel.new_offset` via `by_token_.find(rel.token)` with zero heap allocations and no-throw commit.
- **On-demand anti-fragmentation (`auto_compact = true` default)**:
  - `PagePool::intern()` checks the content-addressed dedup cache (`index_`) first ($O(1)$ hit without touching the arena).
  - On a miss, copies the caller payload into a standalone buffer (preventing aliasing invalidation if the caller passed a pointer into the arena), then triggers `compact()` **if and only if** `auto_compact_ && size <= C - U && L_max < size`. Genuine capacity exhaustion (`size > C - U`) fails immediately without wasted compaction.
- **Strong exception safety on `intern()`**: If `by_token_.emplace(...)` throws `std::bad_alloc`, the `index_` insertion is rolled back, `block->registered` remains `false`, and `~Block()` releases the arena extent without corrupting `unique_blocks_`.
- **Proactive threshold helper**: `compact_if_fragmented(double max_fragmentation_ratio)` compacts when $F = 1 - L_{\max}/(C-U) > \tau$.

## 3. Mathematical Model & Variable Table

| Symbol | Meaning | Type | Domain | Unit | Precondition |
|---|---|---|---|---|---|
| $C$ | Backing arena capacity | `uint64_t` | $\mathbb{Z}_{\ge 1}$ | B | $C \le \text{SIZE\_MAX}$ |
| $U$ | Live allocated bytes in arena | `uint64_t` | $[0, C]$ | B | $U = \sum_{b \in \mathcal{L}} \ell_b$ |
| $L_{\max}$ | Largest contiguous free extent | `uint64_t` | $[0, C - U]$ | B | Computed by `StorageArena::stats()` |
| $F$ | External fragmentation ratio | `double` | $[0, 1)$ | 1 | $0$ if $C = U$, else $1 - L_{\max}/(C-U)$ |
| $s$ | New compressed page size | `uint32_t` | $[1, 4096]$ | B | $s = 0$ uses `empty_block_` (0 B arena) |
| $\mathcal{R}$ | Relocation descriptor set | `vector<Relocation>` | $|\mathcal{R}| \le |\mathcal{L}|$ | 1 | Returned by `StorageArena::compact()` |

**Theorem (Zero Fragmentation Failure under On-Demand Compaction):** For any allocation request of size $s$ satisfying $1 \le s \le C - U$, `PagePool::intern()` with `auto_compact = true` succeeds without fragmentation failure and preserves bit-exact payload equality for all live `BlockPtr` handles.

*Proof:*
1. If $L_{\max} \ge s$, `StorageArena::allocate()` finds a free chunk of length $\ge s$ directly.
2. If $L_{\max} < s \le C - U$, `PagePool::intern()` executes `compact()`. By the In-Place Left-Slide Safety Theorem (`docs/arena-defragmentation.md`), all live extents occupy $[0, U)$ contiguously with preserved bytes and the single remaining free chunk occupies $[U, C)$ with $L_{\max}' = C - U \ge s$ and $F' = 0$.
3. Because every live `Block` allocated by `PagePool::intern()` is registered in `by_token_[token]` until `~Block()` releases its extent, every `rel` in $\mathcal{R}$ updates the corresponding `Block::extent.offset` to `rel.new_offset` in $O(1)$ expected time ($O(|\mathcal{R}|)$ total). Subsequent `Block::data()` calls resolve `arena->data(extent)` to the relocated payload.
4. Immediately after `compact()`, `arena_->allocate(copy)` succeeds in $[U, U+s) \subseteq [U, C)$. $\square$

## 4. H / T / D / C / U Research Verification Protocol

- **H (Falsifiable Hypothesis)**: Under a 1,500-step bimodal variable-size compressed-page churn trace (64–4096 B, 64 KiB Best-Fit arena, ~85% occupancy target), `PagePool` with `auto_compact = true` reduces fragmentation-induced allocation failures to exactly `0`, achieves $F = 0.0$ post-compaction, maintains 100% bit-identical payload reads across all live blocks and pinned `StorageService::submit_gemm()` jobs, and produces 0 arena/block leaks.
- **T (Minimal Verification)**: `test_page_pool_compaction_and_churn()` and `test_storage_service_tight_arena_compaction()` in `tests/test_page_cow_dedup.cpp`, executed via GitHub Actions CI (`Release` and `Debug` with `NSE_SANITIZE=ON` ASan+UBSan).
- **D (Decision Criteria)**: **PASS** iff all GitHub Actions CI jobs (`Release` and `Debug` ASan+UBSan) compile cleanly and pass all CTest targets with `frag_failures == 0`, 100% oracle parity, and 0 sanitizer errors. **FAIL** on any stale-offset read, payload mismatch, leak, or test regression. **UNCERTAIN** for physical GPU HBM parallel prefix-sum compaction latency.
- **C (Counter-Hypotheses & Limits)**:
  - For uniform-size workloads (e.g., all 4096 B Raw pages), external fragmentation never occurs ($F = 0$), so `auto_compact` incurs only the $O(N_{\text{chunks}})$ `stats()` scan on cache misses when `size <= C - U`.
  - Under extreme near-100% occupancy churn, repeated full-arena slides increase `moved_bytes` write amplification; callers can combine `BestFit` with `compact_if_fragmented(tau)` or higher headroom.
  - Because `StorageService` currently constructs `StorageArena(options.arena_bytes)` with default `FirstFit`, `PagePool` auto-compaction works under both `FirstFit` and `BestFit` without modifying `src/storage.cpp`.
- **U (Uncertainties)**:
  - Verification runs on GitHub Actions CPU runners (`ubuntu-latest`); GPU-resident HBM compaction (async DMA / warp-cooperative sliding copy + GPU page-table epoch barrier) is not yet benchmarked on physical GPU hardware.
  - Rebase integration of PR #2 (`rd/adaptive-journal-delta`) onto `main` remains tracked in Issue #10 separately so this PR stays strictly conflict-free with `storage.h`/`src/storage.cpp`.
