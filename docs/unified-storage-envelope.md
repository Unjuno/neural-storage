# Unified Crash-Consistent Single-Envelope Persistence (`UnifiedStorageEnvelope`)

## Overview

Prior to this change, the Phase A–D stack persisted CVAS (`GnoCvasAdapter` via `.gnoj` `FileDeltaJournal`) and `StorageService` (`SnapshotJournal` + H8b `.sidecar`) into independent files with no cross-store atomic commit boundary. A crash between a CVAS delta write and a `StorageService` snapshot write could leave the two stores at different logical epochs.

`include/nse/unified_envelope.h` introduces `nse::UnifiedStorageEnvelope`, which manages a single POSIX directory bundle containing:

- `cvas.gnoj` — page-granular CVAS delta journal (`FileDeltaJournal`, `fsync` per append)
- `service.nsj` — `StorageService` snapshot journal (`SnapshotJournal`, exclusive `flock` + `fsync`)
- `plans.sidecar` — H8b persistent structured-plan cache bound to `(handle, content_version, raw_crc32)`
- `manifest.nseenv` — 92-byte explicit little-endian generation-stamped atomic manifest

This branch also folds in PR #26 (`origin/rd/phase-cd-lazy-prepared-lowrank-reuse`): lazy `PreparedGemmInput` plane materialization (`ready_mask = 0` on prepare), zero-collision shared-basis `ExactLowRank` `V * X` projection caching (`lowrank_vx_hits` / `lowrank_vx_misses`), and `K = 8`-tiled `BytePlaneDirect` / `BytePlaneDirect4` accumulation.

## On-Disk Manifest Wire Format (`manifest.nseenv`, 92 B, Explicit Little-Endian)

| Offset | Size (B) | Field | Description |
| --- | --- | --- | --- |
| `0..7` | 8 | `magic` | ASCII `"NSEENV01"` |
| `8..11` | 4 | `version` | Format version (`1`) |
| `12..15` | 4 | `flags` | Bit 0: `has_sidecar`; Bit 1: `compacted_epoch` |
| `16..23` | 8 | `epoch` | 64-bit monotonic generation counter (`>= 1`) |
| `24..31` | 8 | `cvas_valid_bytes` | Committed `cvas.gnoj` valid-byte watermark |
| `32..39` | 8 | `svc_valid_bytes` | Committed `service.nsj` valid-byte watermark |
| `40..47` | 8 | `sidecar_bytes` | Committed `plans.sidecar` byte length |
| `48..51` | 4 | `sidecar_crc32` | Committed `plans.sidecar` IEEE CRC-32 |
| `52..55` | 4 | `payload_bytes` | Payload length (`24`) |
| `56..59` | 4 | `reserved` | Must be `0` |
| `60..63` | 4 | `header_crc32` | IEEE CRC-32 over bytes `[0..59]` |
| `64..71` | 8 | `svc_journal_sequence` | Committed `StorageService` journal sequence |
| `72..75` | 4 | `cvas_prefix_crc32` | IEEE CRC-32 over `cvas.gnoj[0..cvas_valid_bytes)` |
| `76..79` | 4 | `svc_prefix_crc32` | IEEE CRC-32 over `service.nsj[0..svc_valid_bytes)` |
| `80..83` | 4 | `sidecar_plan_count` | Cached structured plan count at commit time |
| `84..87` | 4 | `reserved1` | Must be `0` |
| `88..91` | 4 | `full_crc32` | IEEE CRC-32 over bytes `[0..87]` (header + payload) |

## Durability & Recovery Protocol

1. **Transactional Commit (`commit_epoch`)**:
   - Flushes and `fsync`s `cvas.gnoj` and `service.nsj` first, computing their exact byte watermarks and prefix CRC-32 digests.
   - Serializes `plans.sidecar` via `plans.sidecar.tmp` → `fsync` → `rename` → directory `fsync`.
   - Encodes the 92-byte `manifest.nseenv` with `epoch + 1` and commits atomically via `manifest.nseenv.tmp` → `fsync(tmp_fd)` → `close()` → `rename()` → parent directory `fsync()`.
2. **Atomic Cross-Store Compaction (`compact_all`)**:
   - Stages compacted `cvas.gnoj.compact.tmp` (single checkpoint per object), compacted `service.nsj.compact.tmp` (single latest snapshot, `sequence = 1`), and refreshed `plans.sidecar.compact.tmp`, `fsync`ing all three.
   - Creates O(1) POSIX hardlink backups (`cvas.gnoj.bak`, `service.nsj.bak`) + directory `fsync` before swapping live files, then atomically commits the new `manifest.nseenv` epoch and unlinks backups.
   - Preserves existing in-memory `StorageCapability` tokens and hot `StorageService` plan cache across compaction via `detach_journal()` / `attach_journal()`.
3. **Zero-Skew Crash Recovery (`recover_all`)**:
   - Verifies `manifest.nseenv` dual CRC-32 first; fails closed (throws `std::runtime_error`, publishes 0 handles) on any manifest corruption.
   - Ignores orphan `manifest.nseenv.tmp`.
   - Checks `cvas.gnoj` and `service.nsj` prefixes against `manifest` watermarks and prefix CRCs (restoring from `.bak` if a crash occurred mid-compaction prior to manifest swap).
   - Truncates (`ftruncate` + `fsync`) any uncommitted post-manifest tail bytes in `cvas.gnoj` or `service.nsj` back to the committed watermarks so CVAS and `StorageService` never exhibit cross-store epoch skew.
   - Replays `cvas.gnoj` into `GnoCvasAdapter` (restoring cross-ASID dedup) and recovers `StorageService` in-place via `recover_from_journal()`.
   - Loads `plans.sidecar` if and only if its exact byte length and CRC-32 match `manifest.nseenv`; if missing, truncated, or corrupted, sets `sidecar_degraded = true` and falls back to cold prepare while preserving 100% bit-exact data parity.

## Deterministic Fault-Injection Matrix (`tests/test_unified_envelope_crash.cpp`)

All 6 POSIX fault-injection scenarios are deterministic and verified with non-`NDEBUG` `NSE_CHECK` assertions (plus Debug ASan/UBSan):

| Scenario | Fault Injected | Verified Outcome |
| --- | --- | --- |
| 1. Clean multi-epoch commit + warm recovery | None (2 committed epochs, 4 CVAS tenants + 4 `StorageService` layers) | `epoch == 2`, cross-ASID dedup restored (`dedup_hits = 11`), `400/400` warm hot hits (`0` cold prepares), 100% bit-exact GEMM parity |
| 2. Cross-store skew crash | Uncommitted CoW delta written to `cvas.gnoj` without `manifest.nseenv` commit | Uncommitted `4,164 B` CVAS tail truncated & synced; CVAS and `StorageService` recover in lockstep epoch 1 parity |
| 3. Torn manifest temp file | Corrupted `manifest.nseenv.tmp` left alongside valid `manifest.nseenv` | Orphan temp file ignored; epoch 1 recovered intact with warm sidecar hit |
| 4. Corrupted / missing sidecar | Bit-flip in `plans.sidecar`, then deletion of `plans.sidecar` | `sidecar_degraded = true`, bad sidecar skipped safely, cold prepare restores 100% bit-exact CVAS + `StorageService` GEMM |
| 5. Corrupted committed manifest | Bit-flip in `manifest.nseenv` | Fail-closed (`std::runtime_error` thrown); 0 CVAS arena bytes and 0 `StorageService` handles published |
| 6. Atomic `compact_all()` + mid-compact crash | 16 CVAS CoW deltas + 4 `StorageService` mutations, then `compact_all()`, plus simulated mid-swap `.bak` crash | Envelope shrinks `131,197 B → 29,673 B` (`cvas` `14,462 → 6,918 B`, `svc` `111,072 → 17,092 B`), 100% bit-exact recovery + `.bak` fallback verified |

## Full Benchmark Results (`docs/unified-gpu-os-eval.json`)

Measured on host CPU via `./build/nse_unified_gpu_os_bench --json docs/unified-gpu-os-eval.json` (4 CVAS tenants × `256×512` FP32 weights + 4 `StorageService` layers × `256×256`, `K = 16`, 16 CVAS CoW deltas + 4 `StorageService` mutations):

### Deterministic Byte & Hit Metrics (Hardware-Independent)
- **Envelope Compaction**: `1,834,468 B → 373,599 B` (**4.91×** total shrink):
  - `cvas.gnoj`: `62,353 B → 55,064 B` (`1.13×`)
  - `service.nsj`: `1,717,872 B → 264,292 B` (`6.50×`, 8 snapshots → 1 snapshot)
  - `plans.sidecar`: `54,151 B`
  - `manifest.nseenv`: `92 B`
- **Warm Recovery Restoration**: `81` restored CVAS cross-ASID dedup hits, `400/400` (`100%`) `StorageService` warm plan-cache hits, `sidecar_degraded = false`, 100% bit-exact `int64_t` GEMM parity.
- **Folded PR #26 Lazy `PreparedGemmInput` + Shared-Basis `ExactLowRank` `V*X` Cache (8 objects across 4 tenants, `256×256`, `K = 16`)**:
  - `ready_mask` after `prepare_gemm_input`: `0` (zero upfront prefix-sum work)
  - `ready_mask` after `ExactLowRankPage` dispatch: `0` (zero prefix planes materialized)
  - `lowrank_vx_hits / lowrank_vx_misses`: `7 / 1` (`87.5%` projection reuse), 100% bit-exact parity.

### Host CPU Wall-Clock Timings (Single-Host Linux Container; Indicative Only)
- `commit_epoch` (mean across 2 epochs, including `fsync`): **9.95 ms**
- `compact_all` (atomic cross-store compaction + `fsync`): **25.80 ms**
- `warm_recover` (uncompacted 1.83 MB envelope): **40.19 ms**
- `compacted_warm_recover` (compacted 373 KB envelope): **30.00 ms**
- Compact 64×256 4-tenant + 64×64 4-layer warm recovery (Scenario 1): **1.45 ms**
- `prepare_gemm_input` (lazy, `256×256`, `K = 16`): **0.0016 ms**

## Honest Limitations

1. **POSIX / Single-Host Scope**: Durability relies on POSIX `fsync()`, atomic `rename()`, and `link()` semantics on a single local filesystem. Power-loss durability still depends on the underlying filesystem and storage controller honoring `fsync` barriers; no distributed consensus or remote replication is implemented.
2. **Coordinated Single-Writer Model**: `UnifiedStorageEnvelope` assumes a single coordinated writer process per directory bundle (matching `SnapshotJournal`'s advisory `flock`). Concurrent multi-process writers to the same envelope directory are not supported.
3. **Host CPU Measurement Boundary**: All timings and GEMM parity checks are measured on host CPU (`g++ 12.2.0`, `-O3`); no physical GPU execution or GPUDirect Storage I/O is claimed.
4. **Full-Envelope Warm Recovery Scaling**: While `plans.sidecar` loading alone is sub-millisecond (`~0.65–2.69 ms`), full `recover_all()` latency scales linearly with total journal bytes because every committed page in `cvas.gnoj` and `service.nsj` undergoes full prefix CRC-32 and decode verification before handle publication.
5. **Uncommitted `StorageService` Auto-Appends**: Because `StorageService` persists each mutation directly to `service.nsj`, any mutations performed after `commit_epoch()` without a subsequent `commit_epoch()` will be rolled back on `recover_all()` to preserve cross-store lockstep parity with `manifest.nseenv`.
