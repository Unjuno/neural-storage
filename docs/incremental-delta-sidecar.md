# Incremental Delta-Residual Plan Patching & Persistent Plan-Sidecar Serialization (H8a / H8b)

This document records the design, invariants, deterministic metrics, host CPU measurements, and limitations for the **H8a** (zero-reprepare incremental delta-residual patching) and **H8b** (persistent plan-sidecar serialization) cycle stacked on H7a/H7b (`rd/phase-bc-fast-skeleton-selective-lru`).

## 1. H8a: Zero-Reprepare Incremental Delta-Residual Patching

### Mechanism
In H7b, mutating 1 of 4 cached Transformer layers preserved the 3 untouched layers in the LRU plan cache, but the mutated layer itself was evicted and incurred a full cold re-prepare on its next `submit_gemm()` call.

H8a adds exact, atomic, in-place delta patching across the four structured execution plans (`ExactLowRankMatrix`, `SparseCsrMatrix`, `BytePlaneMatrix`, and `Dense`) and integrates it into `StorageService::write()` and `StorageService::patch_region()`:

- **`ExactLowRankMatrix::try_patch_entries(diffs, max_residual_nnz)`** (`include/nse/exact_lowrank.h`):
  - Preserves exact integer factors $(U, V, D)$ untouched (preserving Theorem 1 exact divisibility and Theorem 2 `int64_t` overflow safety) and updates only the exact sparse CSR residual $R$:
    $$R_{r,c}^{\text{new}} = R_{r,c}^{\text{old}} + \big(\text{to\_i8}(a^{\text{new}}_{r,c}) - \text{to\_i8}(a^{\text{old}}_{r,c})\big).$$
  - Removes residual entries that cancel back to `0` (including clearing `res_row_ptr_` when `nnz_residual()` returns to `0`).
  - Runs in $O(\Delta \log \Delta + \text{nnz\_in\_touched\_rows})$ (with a zero-allocation fast path when row structure is unchanged) and fails atomically (`return false`, leaving the matrix unmodified) if `new_nnz > max_residual_nnz` or any residual exceeds `[-32767, 32767]`.
- **`SparseCsrMatrix::try_patch_entries(diffs, max_nnz)`** (`include/nse/sparse_csr.h`):
  - Merges sorted row deltas into CSR in-place, removing entries that become `0` and failing atomically if `new_nnz > max_nnz`.
- **`BytePlaneMatrix::try_patch_entries(diffs, k_hint, max_work_units)`** (`include/nse/byte_plane.h`):
  - Routes each `(row, col)` delta to plane `s = col % stride` at column `col / stride`.
  - Updates `Dense`, `SparseCSR`, and `ExactLowRank` planes directly; promotes a mutated `Constant` plane cleanly to `SparseCSR` (if `const_val == 0`) or a rank-1 `ExactLowRankMatrix` with sparse residual (`U = 1, V = const_val, D = 1`) when within `max_work_units`.
- **`StructuredDispatch::try_patch_entries(diffs, batch_cols_hint)`** (`include/nse/structured_compute.h`):
  - Enforces both the Pareto work bound (patched route work strictly below Dense GEMM work) and `max_working_bytes`, updating `working_bytes()` and `stored_bytes()` accurately.
- **`StorageService::write()` / `patch_region()`** (`include/nse/storage.h`, `src/storage.cpp`):
  - Collects exact `(row, col, old_val, new_val)` diffs directly from the already-decoded intersecting 4 KiB pages (zero extra page decodes), bounded by `StorageOptions::incremental_patch_max_fraction` (default `0.02` = 2% of logical elements).
  - Copy-on-Write safety: if an in-flight `ComputeJob` holds a `shared_ptr<const StructuredDispatch>` to the cached plan (`use_count() > 1`), `StorageService` patches a deep `clone()` so the pinned old job completes with the exact pre-mutation result while new jobs immediately hit the patched plan.
  - Updates `prepared_cache_bytes()` accurately, enforces `max_prepared_cache_bytes` via LRU eviction, and tracks `incremental_plan_patches()` and `incremental_plan_fallbacks()`.
  - Any mutation exceeding the 2% diff threshold, exceeding Pareto/memory bounds, or targeting a non-patchable route (`Direct`, `Dictionary`) falls back cleanly to H7b selective per-handle invalidation.

## 2. H8b: Persistent Plan-Sidecar Serialization

### Wire Format & Safety Guarantees
`StorageService::serialize_plan_cache()`, `save_plan_cache(path)`, `load_plan_cache_bytes(bytes)`, and `load_plan_cache(path)` persist and restore hot `StructuredDispatch` plans (`ExactLowRank`, `SparseCSR`, `BytePlane`, `Dense`) in an explicit little-endian binary format:

- **32-byte File Header**: magic `"NSEPLC01"`, version `1`, `entry_count`, `payload_bytes`, `payload_crc32`, and `header_crc32` (CRC-32 over header bytes `[0..27]`).
- **Per-Entry Record (56-byte header + plan blob)**: `(handle, content_version, raw_crc32, rows, cols, route, opt_flags, reserved=0, batch_cols, max_rank, max_working_bytes, blob_bytes, blob_crc32)` followed by the route's self-verified binary blob (`StructuredBlobHeader` dual CRC-32 for `ExactLowRank`/`SparseCSR`/`BytePlane`, or raw bytes for `Dense`).
- **Fail-Closed Verification**:
  - `raw_crc32` hashes `(rows, cols, logical_bytes, page_count, page[p].crc...)` using the verified per-page plaintext CRCs already stored in the recovered `Version`, requiring zero page decompression on warm restart.
  - Any header/payload CRC mismatch fails closed (0 entries loaded, existing cache untouched).
  - Any entry whose `(handle, content_version, rows, cols, raw_crc32)` does not match the currently live object version is skipped (`skipped_stale`), guaranteeing stale math is never served.
  - Entries exceeding `max_prepared_cache_bytes` are skipped (`skipped_budget`) and LRU eviction bounds total `prepared_cache_bytes()`.
- **CPU CRC-32 & Deserialization Speedup**:
  - Added a standard IEEE 802.3 256-entry lookup table for CPU `crc32()` in `include/nse/codec.h` (bit-exact with the CUDA bit-serial path) and switched `ExactLowRankMatrix::deserialize()`'s `denominator > 1` divisibility check from `__int128` modulo to overflow-proven `int64_t` modulo (already bounded by `check_lowrank_overflow_safe`).

## 3. Verified Evaluation (`docs/storage-structured-eval.json`)

All measurements below are from Release (`-O3`) builds on a single x86_64 host CPU (`./build/nse_storage_structured_bench --k 16 --iters 100 --json`). Deterministic counts (hits, cold prepares, patches, bytes) are invariant across runs; wall-clock milliseconds are host-CPU measurements subject to system load.

### 3.1 H8a: 4-Layer Transformer + Periodic Mutation (4 layers × 100 steps = 400 GEMM calls, 1 layer mutated every 20 steps, 4 mutations, $K=16$)

Layers: `bf16_dense_mantissa_heldout` (`BytePlane`), `bf16_structured_heldout` (`ExactLowRank`), `nn_lora_r4_out3_heldout` (`ExactLowRank`), `nn_pruned_98_heldout` (`SparseCSR`), each $256\times 256$.

| Mode | Cache Hits (deterministic) | Cold Prepares (deterministic) | Incremental Patches (deterministic) | Post-Mutation Re-Prepare (ms, host CPU) | Total Wall Time (ms, host CPU) | Speedup vs Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-Flush (H7a) | 380 / 400 | 20 | 0 | 86.5216 | 135.5758 | 1.00× |
| Selective Invalidation (H7b) | 392 / 400 | 8 | 0 | 21.5096 | 71.1064 | 1.91× |
| **Incremental Delta Patch (H8a)** | **396 / 400** | **4** | **4** | **0.0000** | **52.2711** | **2.59× (1.36× vs H7b, 2.31× vs Dense)** |
| Dense-only (4 cached Dense) | 392 / 400 | 8 | 0 | — | 120.5567 | 1.12× |

Bit-exact `int64_t` parity against the Dense oracle is verified in both the benchmark and `tests/test_incremental_delta_sidecar.cpp`.

### 3.2 H8b: 4-Layer Cold Restart vs. Warm Sidecar Restart (4 layers × 100 steps = 400 GEMM calls, $K=16$)

| Restart Mode | Sidecar Size (deterministic) | Cache Hits (deterministic) | Cold Prepares (deterministic) | Sidecar Load (ms, host CPU) | Startup Time: Step 0 (ms, host CPU) | Total Wall Time (ms, host CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold Restart (journal only) | 0 B | 396 / 400 | 4 | 0.0000 | 23.1226 | 41.4402 |
| **Warm Restart (plan sidecar)** | **51,693 B** | **400 / 400 (100%)** | **0** | **0.6470** | **0.8509** | **18.8542** |
| **H8b Speedup** | — | — | — | — | **27.17×** | **2.20×** |

## 4. Honest Limitations

1. **Cumulative residual drift**: Repeated incremental patches on an `ExactLowRankMatrix` accumulate entries in the sparse residual $R$ without refitting $(U, V)$. Once $R$ reaches the Pareto work bound (or `max_residual_nnz` / `max_working_bytes`), `try_patch_entries()` returns `false` and triggers a clean cold re-prepare to refit the low-rank basis.
2. **Route coverage**: `Direct` and `Dictionary` routes are not incrementally patched or persisted in the plan sidecar; they fall back to H7b selective invalidation and cold prepare.
3. **Sidecar lifecycle**: `save_plan_cache()` / `load_plan_cache()` are explicit caller-invoked operations (not automatically updated on every `write()`), so a crash between `write()` and `save_plan_cache()` causes only the mutated handle's sidecar entry to be safely skipped as stale on restart while untouched handles still load hot.
4. **CPU-only measurement**: All timings are single-threaded x86_64 host CPU measurements; no GPU/CUDA execution or hardware NVMe persistence claims are made.
