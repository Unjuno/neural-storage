# Cross-ASID Content-Addressed Page Deduplication & `PreparedGemmInput` Reuse (Phase A/C/D)

Date: 2026-12-12
Branch: `rd/phase-cd-cvas-dedup-input-reuse` (stacked on `rd/phase-acd-stride4-fused-posix-journal` / PR #19)

## Scope and Verification Boundary

All byte counts, deduplication ratios, CoW isolation invariants, and hash-collision checks in this document are **deterministic CPU reference measurements** executed inside `GnoCvasAdapter`. All GEMM latencies are **host CPU wall-clock timings** measured on the local Linux build environment. No physical GPU kernel execution or device timing is claimed.

---

## 1. Cross-ASID Content-Addressed Compressed Page Deduplication (`PageDedupIndex`)

### Architecture & Zero-Collision Invariant

`GnoCvasAdapter` (`include/nse/gno_cvas.h`) adds an opt-in content-addressed compressed page deduplication index (`PageDedupIndex`, controlled via `set_enable_page_dedup(bool)`, defaulting to `false` to preserve 100% backward compatibility with existing single-tenant OOM and fragmentation tests):

- **Index Key**: `PageDedupKey = (codec_mode, compressed_bytes, raw_crc32, payload_crc32)`, mapping to a bucket of live `extent_id`s (`std::vector<uint64_t>`). Because the index stores logical `extent_id`s rather than raw arena offsets, sliding compaction (`compact_arena()`) never invalidates the dedup index.
- **Exact Byte-for-Byte Verification**: Before sharing any candidate extent, `alloc_extent_record` verifies exact equality of `codec_mode`, `compressed_bytes`, `logical_bytes`, `crc32`, `model_slot`, `model_type`, non-CoW `flags`, `has_bit_program` (and `BitProgram` parameters when present), and performs a full `std::memcmp` of the compressed payload bytes against `StorageArena`. A CRC-32 or hash collision can never cause silent aliasing or data corruption.
- **Cross-ASID Sharing & CoW Isolation**:
  - When `admit_object`, `admit_hybrid_object`, `admit_exported_snapshot`, or `update_page_cow` produces an identical compressed page, `retain_extent_ref` increments the existing extent's `refcount`, sets `kGnoExtentCowShared`, and maps the caller's CVAS PTE directly to the shared physical extent with **zero additional arena bytes allocated**.
  - When any ASID calls `update_page_cow` on a shared page, only that ASID's new `VersionSnapshot` and PTE are updated to the new private (or newly deduplicated) extent; the previous shared extent's `refcount` is decremented once unpinned, preserving **100% CoW isolation** across all other ASIDs.
  - When an extent's `refcount` reaches 0, `release_extent_ref` removes it from `PageDedupIndex`, releases its `StorageArena` span, and erases the extent record.
- **Telemetry (`GnoCvasStats` / `GnoTelemetry`)**: Exposes `dedup_hits`, `dedup_saved_bytes`, `shared_extents`, and `prepared_gemm_jobs`.

### Deterministic Multi-ASID Deduplication Results (4 Tenants + 2 CoW Delta Pages/Tenant)

Each workload admits 4 independent ASIDs (total raw = 4 × 131,072 B = 524,288 B, 32 pages/tenant) followed by 2 distinct CoW page mutations per tenant (8 private delta pages total, leaving 32 shared base extents + 8 private extents = 40 live extents vs. 128 without dedup):

| Workload | 4× Raw (B) | No-Dedup Base (B) | Dedup Base (B) | Base Dedup Ratio | No-Dedup + CoW (B) | Dedup + CoW (B) | Post-CoW Dedup Ratio | Effective vs. Raw | Dedup Hits | Saved (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_tensor_bf16_bytes` | 524,288 | 55,036 | 13,759 | 4.00× | 55,148 | 17,325 | 3.18× | 30.26× | 96 | 41,277 |
| `nn_tensor_fp32_bytes` | 524,288 | 50,808 | 12,702 | 4.00× | 51,129 | 16,152 | 3.17× | 32.46× | 96 | 38,106 |
| `os_int32_page_table` | 524,288 | 48,304 | 12,076 | 4.00× | 48,429 | 15,241 | 3.18× | 34.40× | 96 | 36,228 |

*(Exact values recorded in `docs/gno-hybrid-results.json`.)*

---

## 2. Cross-Object / Multi-ASID Input Prefix-Sum Reuse (`PreparedGemmInput`)

### Architecture

Previously, every `submit_gemm_job` call copied `X` and recomputed full, stride-2 (even/odd), or stride-4 (mod-4) column prefix sums of `X` (`O(cols * K)`). `GnoCvasAdapter` now provides:

- `PreparedGemmInput GnoCvasAdapter::prepare_gemm_input(const int8_t* X, uint32_t cols, uint32_t K)` (plus `std::vector<uint8_t>` overload): computes `prefix_full`, `prefix_even`, `prefix_odd`, and `prefix_mod4[0..3]` once in a single cache-friendly, 4-unrolled sequential pass.
- `submit_gemm_job_prepared(asid, handle, prepared_x, y_out)` (synchronous `std::vector<int64_t>&` and `int64_t*` overloads, plus async `std::shared_ptr<const PreparedGemmInput>` scheduler overload): executes all direct and fallback tile routes (`Neural`, `LowRank`, `SparsePage`, `BytePlaneDirect`, `BytePlaneDirect4`, `BlockLz`, `Raw`) using non-owning pointers into `PreparedGemmInput` with **zero copies of `X` or prefix arrays** and **100% bit-exact parity** with `submit_gemm_job` and the dense INT8/INT64 oracle across all `cols % 4 ∈ {0, 1, 2, 3}` shapes and `K ∈ {1, 8}`.

### Host CPU Multi-Projection Timing Results (8 Projections Sharing `X`)

Median of 7 host CPU runs (Release `-O3`). `Prepared` wall-clock time **includes** the one-time `prepare_gemm_input` call amortized across all 8 projections:

| Workload | Shape (`rows × cols`) | `K` | Unprepared 8-Proj (ms) | Prepared 8-Proj (ms) | Host CPU Speedup |
|---|---|---:|---:|---:|---:|
| `os_page_meta_cow` | 256 × 512 | 1 | 0.4542 | 0.4266 | 1.06× |
| `os_page_meta_cow` | 256 × 512 | 8 | 1.2962 | 1.3229 | 0.98× |
| `nn_tensor_bf16_bytes` | 256 × 512 | 1 | 0.6655 | 0.6590 | 1.01× |
| `nn_tensor_bf16_bytes` | 256 × 512 | 8 | 1.6324 | 1.6272 | 1.00× |
| `nn_tensor_fp32_bytes` | 256 × 512 | 1 | 0.2403 | 0.2287 | 1.05× |
| `nn_tensor_fp32_bytes` | 256 × 512 | 8 | 0.6300 | 0.5933 | 1.06× |
| `os_int32_page_table` | 256 × 512 | 1 | 0.2336 | 0.2230 | 1.05× |
| `os_int32_page_table` | 256 × 512 | 8 | 0.5477 | 0.5130 | 1.07× |
| `wide_fp32_64x2048` | 64 × 2048 | 1 | 0.4952 | 0.4634 | 1.07× |
| `wide_fp32_64x2048` | 64 × 2048 | 8 | 1.5926 | 1.3386 | 1.19× |

---

## 3. Honest Limitations

1. **Eager 7-Plane Prefix Build in `PreparedGemmInput`**: `prepare_gemm_input` builds all 7 prefix arrays (`full`, `even`, `odd`, `mod4[0..3]`) upfront so a single immutable struct can serve heterogeneous codecs across any ASID. On narrow-`cols` workloads (`cols = 512`) where `submit_gemm_job` only needed 1 array (`Neural`) or 2 arrays (`BytePlaneDirect`), the 7-array upfront cost nearly offsets 8 single-array builds (`0.98×–1.06×`). Amortization grows cleanly with `cols`, `K`, stride-4 codecs (`BytePlaneDirect4`), and projection count (`1.19×` on 8 wide `64 × 2048` projections at `K = 8`).
2. **LowRank `V * X` Remains Object-Specific**: Because each object snapshot owns its own low-rank basis `V`, `V * X` is still computed per object in `submit_gemm_job_prepared` (only objects sharing an identical basis could share `V * X`).
3. **Host Control-Plane Metadata Overhead**: `PageDedupIndex` resides in host `std::unordered_map` control-plane memory outside `StorageArena`'s byte budget; a GPU-native implementation would require a bounded device hash table with fixed probe limits.
4. **Opt-In Default**: `set_enable_page_dedup(bool)` defaults to `false` so existing single-tenant OOM and fragmentation unit tests retain their exact legacy behavior.
5. **CPU Functional Simulation Only**: All measurements are single-threaded host CPU timings; no CUDA/GPU kernel execution or device-side synchronization is validated here.
