# Validation record and next acceptance gates

## v0.2 complete storage workflow, 2026-12-09

The completed scope is a single-thread CPU/POSIX functional storage simulator for
nonempty contiguous signed-INT8 matrix objects. It connects compressed allocation,
range reads, copy-on-write updates, bounded model refitting, permissions, immutable
version pinning, automatic exact compute dispatch, scheduling, durable commits,
recovery and an executable CLI. The integration contract is documented; live
GPU-native OS integration and physical GPU execution remain unverified.

Local validation used Linux x86_64, Intel Xeon Platinum 8573C, nine visible logical
CPUs, GCC 14.2.0 and C++17. All 21 CPU test/demo commands registered by the Linux
CMake configuration passed after a direct `-O2 -Wall -Wextra -Wpedantic` build.
CMake is unavailable in the authoring environment; the repository's existing CI
uses CMake/CTest for both Release and ASan/UBSan Debug. The new dispatch, image/arena,
journal and service unit suites also passed local `-O1 -g` ASan/UBSan builds with
local leak detection disabled for the execution environment. Frequency was not
controlled, no GPU was used, and these are correctness checks, not timing or
throughput measurements.

| Evidence | Executed check |
|---|---|
| Exact compute dispatch | Direct, full-byte row dictionary and dense routes; independent INT8/INT64 oracle; budget edges, ownership, changed vectors and invalid admission |
| Portable object image | Independent 89-byte wire fixture; every truncation and single-byte flip; all codecs, zero payload, INT16 extrema and canonical fields |
| Arena | 2,048 deterministic allocation/release steps against an independent occupancy and payload oracle; fragmentation, coalescing and stale/foreign extent rejection |
| Storage service | 256 deterministic lifecycle traces with 2,048 top-level steps; exact bytes, object lists and arena accounting; no early-success stop |
| Version and access boundaries | Old work pinned across updates; stale generation/content rejection; revocation after computation prevents publication; capacity failure preserves published state |
| Journal | 237 valid-prefix cut/recover/append/reopen cases; 32 incomplete initial headers rejected; 268 complete-record single-byte corruptions rejected without rewriting |
| Actual write error | Isolated POSIX file-size limit produces partial `pwrite` failure; instance is poisoned and recovery permits a subsequent append |
| Recovery exhaustion | CRC-valid noncanonical exhausted slot rejects; canonical retired slot remains retired and another slot can be allocated without wrapping |
| Integrated CLI demo | All eight create/update/compute/access/reopen/partial-record recovery stages passed |
| CLI commands | Explicit init and all operational commands exercised across processes; binary output matched a separate Python oracle; invalid arguments, missing journals, stale handles and overwrite attempts rejected |

The CLI demo uses 32-by-256 matrices, vector length 256, one CPU execution thread,
a 1 MiB arena, a 64 KiB logical-object limit, 16 slots, eight access entries per
object and fixed random seed 82019. Each individual command executes one operation;
the demo also queues multiple jobs to check the four priority levels. The journal
tests use private temporary files and injected truncations or write failures, not
physical power removal. Test counts are exact coverage counts, not statistical
reliability estimates. No Gaussian uncertainty, combined timing uncertainty or
coverage factor is assigned to these Boolean outcomes.

PASS requires every expected byte/result/state comparison and every required
rejection to succeed. A reproducible mismatch is FAIL; unexecuted GPU concurrency,
physical durability, performance and live OS behavior remain UNCERTAIN. See the
[service contract](storage-service.md), [CLI procedure](storage-cli.md),
[dispatch policy](dispatch.md), [primitive checks](storage-primitives.md) and
[journal failure model](journal.md) for assumptions, limits and H/T/D/C/U criteria.

## V5 compact directory, 2026-12-08

Authoring environment: Linux x86_64, Intel Xeon Platinum 8573C, nine visible logical CPUs, GCC 14.2.0. `/proc/cpuinfo` reported approximately 2.300 GHz; frequency was not controlled or sampled during the tests. CMake was unavailable locally, so the equivalent six CPU executables were compiled directly with C++17. Release used `-O2`; Debug used `-O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer`. All six targets passed. Local LeakSanitizer startup failed with its ptrace-environment diagnostic; the successful local sanitizer executions used `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. This local result does not certify leak detection. The existing GitHub Actions workflow retains normal sanitizer settings and runs all six CTest targets in Release and Debug.

The new directory target checks independent byte fixtures for all four column flags, ties, ULEB128 boundaries, the 1,048,576-page limit, 500 seeded randomized cases and malformed encodings. The archive target checks independently constructed raw/empty v5 files, nonempty entropy-bank conversion, same-parameter legacy fallback, exact payload bytes, full/cross-page/tail reads, metadata CRCs, retained page CRCs, malformed runs/selectors/types, truncation, trailing data, expansion-limit rejection, budgets and existing-output preservation. Existing v1-v4 tests also pass.

Size results in [index-size-results.csv](index-size-results.csv) count every file byte and were identical between local Release and Debug executions (observed ranges are the listed values to those same values). Conditions: one archive processed at a time, one CPU codec thread, 4096-byte pages, eight candidate models, four training pages per candidate as defined by `pack-memory`, fixed `std::mt19937(876)` sequence for the mixed/random fixtures. Empty input has zero evaluated candidates. A separate entropy-only check uses one candidate. No GPU, elapsed-time, throughput or energy benchmark was performed. These small synthetic inputs are not evidence of broad superiority over standard compressors. The random archive remains larger than its input; its improvement is entirely metadata reduction.

## Executed in authoring environment

Linux x86_64; AMD EPYC 9V74 (5 visible logical CPUs); GCC 14.2.0; CMake 3.31.6. No GPU or nvcc present. Tests use fixed seeds and single-thread CPU codec. Release and Debug with address/undefined-behavior sanitizers: PASS (one CTest target each; 155 direct page round trips plus archive scenarios). No speed benchmark performed; CPU clock not measured.

Size comparison: four synthetic inputs, each 131072 bytes, default 16 training pages, page size 4096, CPU Release build; complete output file sizes, zstd CLI level 3, fixed pseudo-random seed 2026. See CSV. The random case can expand by 448 + 12 bytes per page. The repeated input cases are intentionally simplistic, not representative of a real workload. No compression-ratio superiority claim.

## H/T/D/C/U: next GPU acceptance gate

- H (hypothesis): for every tested page, fixed model/bytes and the same codec version, CPU and GPU produce identical payload and metadata and GPU decode restores every byte.
- T (test): run `nse_cuda_tests` on the chosen GPU with 137 pages of varied lengths and two data distributions. Add at least 10000 randomized/adversarial pages for the M1 gate; test one-page and batched calls, mixed raw/neural modes, corrupt payloads, distinct models, CPU→GPU and GPU→CPU paths; run Compute Sanitizer memcheck. Record driver, CUDA toolkit, SM, host compiler, ECC, clocks, stream count and batch size. Fixed finite sample count; stop early on first failure.
- D (decision): PASS only if every comparison is bit-identical, all invalid cases are rejected as specified, memcheck reports zero errors, and all required runs execute. FAIL on any reproducible mismatch or memory error. UNCERTAIN if build/run unavailable or tests skipped. Current GPU status: UNCERTAIN.
- C (counterhypotheses): integer/ABI mismatch, compiler or kernel defect, page isolation failure, invalid buffer use, runtime launch failure, or test coverage gap.
- U (uncertainty): no tolerance for byte equality, no floating-point measurement error; finite test coverage cannot certify universal correctness. Performance uncertainty is not estimated until repeated measurements on actual hardware. Separate GPU kernel time, end-to-end time, transfers, index and compaction; report median and spread, hardware clocks and batch sizes.

Next compression gate: compare aggregate stored bytes (including model, headers, directory), random access latency and throughput on representative tensor/text/log and incompressible datasets. Report Zstd and GPU-codec baselines with equivalent block sizes/access guarantees where possible. Use training/test splits for a shared-model generalization claim; do not interpret archive-local training as out-of-sample evidence.

## Direct structured computation (CPU functional simulation)

`nse_direct_compute_tests` compares exact bit programs against the original full
coordinate predictor, then compares prepared matvec against an independent dense
signed-INT8/INT64 oracle. The deterministic suite includes 413,696 byte predictions,
144 seeded models (96 accepted and 48 rejected in the seeded set), 14 boundary
shapes, 64 seeded model/residual cases, all supported fallback codecs, sign-changing
XOR corrections, INT64 results above INT32 range, and changed input vectors.

Admission tests reject corrupt CRCs, descriptors, models and residual structures.
Ownership tests destroy the original source arrays and move the prepared object.
Memory tests independently account for flat and RLE query references, omitted row
collection, boundary holes, and a mixed raw/direct RLE cursor. Seeds are recorded
in `tests/test_direct_compute.cpp`; the entire suite must run with zero mismatches.

The local authoring checks use GCC 14.2.0, C++17 and `-O2`, plus `-O1 -g
-fsanitize=address,undefined -fno-omit-frame-pointer`. Local leak detection is
disabled because of the execution environment; the CI Debug matrix keeps its
normal sanitizer configuration. These are correctness checks, not CPU or GPU
timing benchmarks; no clock, latency or throughput estimate follows from them.

`nse_direct_demo` checks six real encoded fixtures against a streamed dense oracle
and an independent conventional row-dictionary baseline. Its CSV accounts for
one-time verification coverage, repeated-call operations, and logical array bytes.
The comparison includes unfavorable raw, irregular and nonlinear cases.
Preparation peaks, allocator capacity, process RSS and physical GPU VRAM are not
included in logical-array figures. See [the derivation and H/T/D/C/U protocol](direct-compute.md)
and [the reproducible counts](direct-work-results.csv).


## 2026-12-10: adaptive replacement-run journal

See [adaptive journal](adaptive-journal-delta.md) and
[paired CLI results](journal-delta-results.jsonl). Local CPU-only
CMake Release and ordinary Debug each passed all 25 CTest commands
(43.16 s and 111.29 s respectively, serial CTest; timing not a workload
performance benchmark). The journal test includes exhaustive new
record suffix cuts, all single-byte-position bit flips, CRC-reframed
malformed records, randomized mutation/replay and actual partial write
failure. The service persistence suite exercises both full and delta
writer policies. The new paired benchmark runs as a CTest at four
updates per fixture. GPU and physical power-cut testing remain unverified.
