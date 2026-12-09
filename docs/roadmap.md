# Independent project roadmap

No OS integration is required to complete any milestone below. The OS repository remains untouched.

| Milestone | Deliverable | Exit criterion |
|---|---|---|
| M0 / v0.1 | CPU reference, archive v1, integer predictor, CUDA page source | CPU tests pass; explicit GPU-unverified state |
| M1 | CUDA correctness | Compile for actual SM; bitstream/metadata parity, GPU decode, sanitizer/memcheck pass |
| M2 | GPU-oriented storage layout | Batch compaction, prefix sums, packed output buffers, bounded scratch, GPU-side index |
| M3 | Competitive codec research | Per-domain model, parallel rANS lanes, integer MLP vs linear baseline; report total bytes, throughput and latency vs Zstd and GPU codecs |
| M4 | Persistent storage | Immutable object IDs, versioned model registry, checksummed index, atomic commit/recovery, backend I/O adapter |
| M5 | Neural memory research | Compare direct weight/latent representations plus lossless residual against probability coding; model and residual storage included in totals |
| M6 | Optional integration | Stable C ABI and device-resident calls for external systems; no dependency on a specific OS |

Do not label the project GPU-native storage until compression, compaction, indexing and I/O ownership are demonstrated on a GPU. Do not prioritize higher compression over reproducible correctness. Use separate versioned model IDs; never mutate the decoding model of an existing archive.

## CPU directory progress

V5 adds compact descriptor/CRC columns, exact whole-file fallback and bounded directory expansion through `pack-index`. This is progress on representation overhead, not completion of M2 or a hierarchical neural memory system: decoding still expands the host directory, and no GPU index or I/O path is added. Next decisions should be driven by representative input bytes, directory memory and random-access latency before adding a block hierarchy or joint model/index search. See [selection and limitations](index-compression.md).

## GPU-first compute direction

M2a adds a packed matrix view and fused signed-int8 matvec with exact int64 results, CPU oracle and CUDA dense/expand/fused paths. The primary target is compressed execution rather than further archive-format variants. CUDA correctness is still an acceptance gate. Next: actual device validation and measurements, packed allocation/compaction and GPU-resident index, cooperative/tensor-aware decoding and GEMM, async I/O/compute, then persistent storage and OS ABI. Do not claim a speedup or GPU-native completion before measurements.

M2b adds explicit device-array planning, synchronous resident packed ownership, and a reproducible checked CUDA benchmark. This is an implementation step toward GPU runtime management, not a completed arena allocator or GPU-native I/O. Actual CUDA compile/run and profiling remain gates before performance claims.

M2c adds a GPU-free analytical/discrete scheduler to evaluate current and hypothetical optimized decode paths, with memory budget accounting and explicit row/page amplification. Use simulations to prioritize cooperative CRC/decoding and page reuse, without replacing device correctness gates.

M2d adds page-owned decode reuse and row partial collection (functional CPU simulation, experimental CUDA kernels, expanded timing model). The next optimization is cooperative CRC/decoder work and direct structured arithmetic. Compare page-centric vs row-centric using the same budget and profiles; avoid assuming one always wins.

M2e adds cooperative CRC and sparse page-specific coordinate prediction (exact CPU functional parity, CUDA source, uncalibrated cooperative simulation). Remaining serial rANS and residual application, direct structured arithmetic, budget-aware path selection and resident allocator/I/O remain separate gates.
