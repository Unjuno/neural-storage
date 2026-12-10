# GPU-Native OS Compressed Virtual Address Space, Flat POD ABI, Preemptive Tile Scheduler, and Async Overlap Model (Phase D.1–D.7)

## 1. Problem Statement and Alignment with `Unjuno/gpu-native-os`

In `Unjuno/neural-storage` (`main` at `4183d82`), `StorageService` provides a host-side object store and `docs/gpu-native-os-contract.md` specifies the required integration boundary with [`Unjuno/gpu-native-os`](https://github.com/Unjuno/gpu-native-os) (GNO-VM v4.2, GNO-MM v3.8, GNO-SCHED v3.7, GNO-SELF v4.1, GNO-HOIST v5.9), but none of the device-facing flat POD ABI, compressed virtual address translation, 64-entry software TLB, page-granular copy-on-write (CoW) extent sharing, generation-wrap slot retirement, preemptive 4-band tile scheduling, or async I/O–compute overlap modeling were implemented.

This milestone implements the complete Phase D.1–D.7 CPU functional reference, flat POD ABI, 512-trace state-machine oracle verification, and hypothetical async GPU pipeline model while keeping `Unjuno/gpu-native-os` untouched and maintaining 100% backward compatibility with all 24 existing CTest targets and wire formats v1–v5.

Implementation sources:
- [Flat POD C/device ABI and little-endian wire helpers](../include/nse/gno_abi.h)
- [Compressed Virtual Address Space (CVAS), refcounted CoW Best-Fit arena, 4-band tile scheduler, GPU command ring, and async pipeline model](../include/nse/gno_cvas.h)
- [512-trace state-machine oracle and ABI/CoW/pin/revoke/wrap/compaction test suite](../tests/test_gno_adapter.cpp)
- [10-workload Phase D benchmark](../tools/gno_os_bench.cpp) and [external compressor harness](../tools/phase_d_eval.py)
- [Reproducible measurement data](gno-cvas-results.json)

## 2. Mathematical Formulation and Proofs

### Variable Table

Storage quantities use `B` (8-bit octet); counts, indices, ratios, and integer values are dimensionless (`1`); simulated latencies use nanoseconds (`ns`); bandwidths use `B/ns` (= `GB/s`).

| Symbol | Meaning | Unit | Domain / Assumptions | Type |
|---|---|---|---|---|
| $P$ | Logical page size | B | $P = 4096$ (matches GNO-VM v4.2 & NSE) | Constant integer |
| $A$ | Address Space ID (ASID) | 1 | $A \in \{0,\dots,15\}$ (16 ASIDs, GNO-HOIST v5.9) | Scalar integer |
| $v$ | Virtual Page Number (VPN) | 1 | $v \in \{0,\dots,4095\}$ ($64 \times 64$ 2-level PT) | Scalar integer |
| $E_A$ | Current ASID capability/mapping epoch | 1 | Positive `uint32_t`, increments on revocation | Scalar integer |
| $g_s$ | Slot $s$ generation counter | 1 | $1 \le g_s \le 2^{32}-2$; retired permanently at $2^{32}-2$ | Scalar integer |
| $H$ | 64-bit capability handle | 1 | $H = (g_s \ll 32) \mid s$, `uint64_t` | Scalar integer |
| $M$ | Pages in object | 1 | $M = \lceil L / P \rceil \in [1, 4096]$ | Scalar integer |
| $L, C$ | Logical and compressed object bytes | B | $L = mn$, $0 \le C \le L$ | Scalar integer |
| $C_p'$ | Compressed bytes of updated page $p$ | B | $0 \le C_p' \le P$ | Scalar integer |
| $h_{\text{TLB}}$ | 64-entry software TLB hit rate | 1 | $h_{\text{TLB}} \in [0, 1]$ | Real scalar |
| $S$ | Async pipeline stage depth | 1 | $S \in \{1, 2, 4\}$ ($1=$ sync, $2=$ double-buffer) | Scalar integer |
| $t_{\text{io}}, t_{\text{exec}}$ | Per-tile DMA and compute+HBM time | ns | Non-negative real | Real scalar |

### Theorem 1 (Generation-Wrap Monotonicity & Stale-Handle Soundness)

For any object slot $s \in [0, 255]$, $g_s$ starts at $1$, increments by $1$ only after `pin_count == 0` and all extents of slot $s$ are unmapped and reclaimed, and transitions the slot to `retired_forever = true` once $g_s = 2^{32}-2$ (`kGnoMaxGeneration`) is retired.

*Proof:* Because $g_s$ is strictly increasing on $[1, 2^{32}-2]$ and never wraps modulo $2^{32}$, any retired handle $H = (g_s \ll 32) \mid s$ satisfies either $H.\text{generation}() < g_s^{\text{curr}}$ or `retired_forever == true`. Thus no stale handle can ever match a newly admitted object in slot $s$. $\square$

### Theorem 2 (TLB ASID-Epoch & Pin-Drain Safety)

1. **Epoch Soundness:** Every TLB hit requires `entry.asid == A`, `entry.vpn == v`, `entry.asid_epoch == E_A`, and `(entry.rights_mask & req) == req`. Incrementing $E_A$ on rights revocation invalidates all stale TLB entries for ASID $A$ in $O(1)$ without touching stored bytes or re-running CRC-32, and causes any in-flight tile job with `admitted_epoch != E_A` to cancel at the next page boundary and suppress output publication.
2. **Pin-Drain & CoW Isolation:** Every admitted job increments `ver->pin_count` on its immutable `VersionSnapshot`. Neither `update_page_cow` nor `retire_object` can release any extent belonging to `ver` while `ver->pin_count > 0`. Unmodified pages in version $k+1$ increment `extent.refcount`, guaranteeing zero dangling arena offsets across concurrent CoW updates and deferred retirements.
3. **Compaction Coherence:** `compact_arena()` updates every relocated `ExtentRecord::arena_extent.offset`, refreshes every mapped `GnoCvasPte::extent.arena_offset`, and flushes the 64-entry TLB atomically before returning, preserving exact byte identity for all live extents. $\square$

### Theorem 3 (Page-Granular CoW Write-Amplification Bound)

For a single-page mutation on an $M$-page object of logical size $L$, full-snapshot persistence rewrites $L$ logical bytes, whereas `update_page_cow` re-encodes only $1$ page into $C_p' \le P$ bytes and shares $M-1$ compressed extents via reference counting:
$$\text{WA}_{\text{CoW}} = \frac{C_p'}{L} \le \frac{P}{L} \approx \frac{1}{M}.$$
When page $p$ is sparse or coordinate-predictable ($C_p' \ll P$), $\text{WA}_{\text{CoW}}$ shrinks below $1/M$ by an additional compression factor $P / C_p'$. $\square$

### Theorem 4 (Async I/O–Compute Overlap Latency Bound — Hypothetical Model)

With $N_{\text{tiles}} \ge 2$ and $S \ge 2$ pipeline stages, the steady-state per-tile latency is $\max(t_{\text{io}}, t_{\text{exec}})$ rather than $t_{\text{io}} + t_{\text{exec}}$:
$$T_{\text{async}}(S) = T_{\text{launch}} + (t_{\text{io}} + t_{\text{exec}}) + (N_{\text{tiles}}-1)\max(t_{\text{io}}, t_{\text{exec}}) + T_{\text{ring}}(S) + T_{\text{barrier}}.$$
Thus the asymptotic overlap gain as $N_{\text{tiles}} \to \infty$ is bounded by $\frac{t_{\text{io}} + t_{\text{exec}}}{\max(t_{\text{io}}, t_{\text{exec}})} \le 2$, achieved when DMA and compute+HBM times are balanced ($t_{\text{io}} \approx t_{\text{exec}}$), while compression reduces $t_{\text{io}}$ and direct compute reduces $t_{\text{exec}}$ multiplicatively. $\square$

## 3. Empirical Evaluation (10 Diverse Workloads)

Executed on Linux x86_64 (GCC 12.2.0, `-O3` Release, 5–8 repeated queries, 0 oracle mismatches) via `python3 tools/phase_d_eval.py ./build-d-rel/nse_gno_os_bench . docs/gno-cvas-results.json`.

> **Evidence boundary:** `ArenaB`, `Dfl4K`, `Zstd`, `TLBHit`, and `CoW_WA` are exact deterministic counts. `CPU Dense/GNO` is measured host CPU wall-clock time. `GPU 16M Sim Spd` and `Async Gain` are **explicitly hypothetical analytical simulations** (`simulate_gno_async_pipeline`), NOT measured CUDA kernel timings.

| Workload | Raw (B) | Arena (B) | Dfl4K (B) | Zstd (B) | TLB Hit | CoW WA | Frag Pre → Post | CPU Dense/GNO | GPU 16M Sim Spd | 16M Low-TLB (50%) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `os_page_meta_cow` | 131,072 | **3,953** | 11,098 | 4,496 | 87.5% | **0.0010** | 0.0006 → 0.0 | **1.59x** | **29.55x** | 12.44x |
| `sparse_1pct` | 131,072 | **3,956** | 7,271 | 3,976 | 87.5% | **0.0010** | 0.0004 → 0.0 | **2.06x** | **29.53x** | 12.43x |
| `structured_coord_affine` | 131,072 | **0** | 3,808 | 1,595 | 87.5% | 0.0000 | 0.0 → 0.0 | **10.01x** | **43.34x** | 12.46x |
| `frequent_update_trace` | 65,536 | **0** | 1,600 | 563 | 80.0% | **0.0001** | 0.0 → 0.0 | **9.98x** | **28.98x** | 12.46x |
| `nn_weights_int8_pruned` | 131,072 | **19,769** | 22,593 | 16,959 | 87.5% | **0.0049** | 0.0019 → 0.0 | 0.39x | **6.52x** | 6.52x |
| `nn_tensor_bf16_bytes` | 131,072 | 78,095 | 19,599 | 9,562 | 80.0% | 0.0186 | 0.0050 → 0.0 | 0.09x | 1.68x | 1.68x |
| `lowrank_rank2_int8` | 131,072 | 130,308 | 8,320 | 2,212 | 80.0% | 0.0305 | 0.0087 → 0.0 | 0.06x | 1.01x | 1.01x |
| `real_src_storage` | 25,344 | 25,344 | 9,691 | 7,501 | 80.0% | 0.1288 | 0.0080 → 0.0 | 0.07x | 1.00x | 1.00x |
| `real_doc_contract` | 17,664 | 17,664 | 8,705 | 7,136 | 80.0% | 0.1920 | 0.0040 → 0.0 | 0.07x | 1.00x | 1.00x |
| `random_incompressible` | 131,072 | 131,072 | 131,904 | 131,085 | 80.0% | **0.0312** | 0.0045 → 0.0 | 0.07x | 1.00x | 1.00x |

### Honest Failure Modes & Sensitivity Analysis

1. **Per-tile checked fallback overhead on CPU (`0.06x–0.39x`):** On workloads where tiles fall back to full 4 KiB page decoding (`real_src_storage`, `real_doc_contract`, `lowrank_rank2_int8`, `random_incompressible`), executing per-tile CRC-32 + 4 KiB decode + TLB lookup + scheduler dispatch per query is slower than raw dense CPU matmul. Only direct-compiled coordinate workloads (`structured_coord_affine` 10.01x, `frequent_update_trace` 9.98x, `sparse_1pct` 2.06x, `os_page_meta_cow` 1.59x) overcome scheduler overhead on CPU.
2. **TLB hit-rate sensitivity on GPU:** Dropping `tlb_hit_rate` from `87.5%` to `50%` cuts 16 MiB simulated speedup on `structured_coord_affine` from `43.34x` to `12.46x` (and `os_page_meta_cow` from `29.55x` to `12.44x`), confirming that keeping the active page working set within the 64-entry software TLB is critical for GPU-native CVAS performance.
3. **General-purpose data:** Real source code and prose (`real_src_storage`, `real_doc_contract`) and `lowrank_rank2_int8` are poorly compressed by coordinate/entropy-only models compared to `Dfl4K`/`Zstd` and gain 1.00x–1.01x in GPU simulation, confirming the need to pair CVAS with block-LZ / dictionary / low-rank codecs.

## 4. H / T / D / C / U Validation Protocol

- **H (Falsifiable Hypothesis):**
  1. Every flat POD ABI struct in `gno_abi.h` is standard-layout, trivially copyable, pointer-free, and survives explicit little-endian round-trip serialization.
  2. Across all codecs, odd shapes, INT64-overflowing inputs, CoW updates, arena OOM, sliding compactions, rights/epoch revocations, pin-drain retirements, and generation-wrap events, `GnoCvasAdapter` produces zero mismatches against an independent state-machine + dense oracle.
  3. Page-granular CoW reduces update write amplification by $\ge 30\times$ on 32-page objects (`WA <= 0.0312`) and $> 1000\times$ on structured OS metadata (`WA = 0.0010`) and frequent update traces (`WA = 0.0001`).
- **T (Minimal Verification):**
  - `nse_gno_adapter_tests`: ABI/wire checks, all codecs/residual modes, 4 odd boundary shapes, zero-residual 0-byte arena check, INT64 overflow (`> INT32_MAX`), CRC corruption, OOM atomicity, CoW+pin isolation, rights/epoch revocation, pin-drain retirement, generation-wrap permanent slot retirement, sliding compaction, command ring, and **512 seeded lifecycle traces** (20 steps each = 10,240 random operations) verified against an independent state-machine oracle.
  - `nse_gno_os_bench` + `tools/phase_d_eval.py` across 10 workloads with external `Dfl4K`/`zstd`/`lz4` baselines.
  - Build matrix: Release (`-O3`, 26/26 CTest PASS) and Debug + ASan/UBSan (`-DNSE_SANITIZE=ON`, 0 errors).
- **D (Decision):**
  - **PASS** for CPU functional correctness, ABI invariants, 512-trace oracle equivalence, CoW write-amplification bounds, and sanitizer cleanliness.
  - **UNCERTAIN** for physical GPU CUDA megakernel execution, device memory-ordering (`acquire`/`release`), and hardware TLB/NVMe DMA timings (no physical GPU in test environment).
- **C (Competing Hypotheses / Failure Modes):**
  - CPU direct-compute speedup only holds on direct-compiled coordinate pages; checked per-tile fallback adds substantial CPU overhead (0.06x–0.39x vs raw dense).
  - Non-coordinate data (source code, prose, low-rank, random) sees no storage or compute benefit without pairing CVAS with block-LZ / structured codecs.
- **U (Uncertainties):**
  - Single-thread CPU simulation does not validate concurrent GPU warp memory ordering or lock-free atomic `next_tile` contention on real SM hardware.
  - GPU async pipeline numbers are analytical model projections sensitive to `tlb_hit_rate`, `nvme_bw_B_ns`, and `launch_ns`.
