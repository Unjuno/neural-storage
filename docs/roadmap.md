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

