# Neural Storage Engine (NSE) v0.2.0

Research engine for neural storage intended for [GPU-Native OS](https://github.com/Unjuno/gpu-native-os): compressed representations, exact computation on those representations, and explicit page ownership. The current deliverable is a standalone CPU functional reference and simulation, with an [OS integration contract](docs/gpu-native-os-contract.md) grounded in that OS's source. The optional CUDA backend is experimental and **not yet compiled or run on a GPU**. Live OS integration, device-native persistence and production filesystem behavior remain future work.

## Complete storage workflow in simulation

The v0.2 simulator connects the algorithms into a usable object service: create/import, compressed allocation, range reads, copy-on-write updates, bounded model refitting, access grants/revocation, version pinning, exact computation, automatic route selection, deletion/reuse, persistent commits and recovery. It has a bounded four-priority CPU phase scheduler and an executable CLI.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/nse_store --demo
```

The service backend is Linux/POSIX and is enabled by default on Linux. Set `-DNSE_ENABLE_STORAGE_SIM=OFF` to build the original portable codec/compute reference without the persistent service. The demo uses real encoded bytes and a real temporary journal, checks complete outputs, changes content while an old version is pinned, revokes queued work, and reopens the journal.

**Completion boundary:** this is an end-to-end functional storage simulator for nonempty contiguous INT8 matrix objects. It is not an installed GPU OS filesystem or a device-executed storage service. The three compute routes (direct program, exact row dictionary, dense) are selected by a documented deterministic work proxy subject to a logical-array budget; the selector does not predict calibrated GPU time. CPU job phases are synchronous and cancellation is checked between phases, not inside a preemptible GPU page kernel.

The compressed arena has a fixed byte capacity; copy-on-write may require both versions to fit while old work is pinned. The journal acknowledges a commit after file `fsync`, recovers the last complete verified record, and repairs only a canonical incomplete final record. Complete corruption fails closed. It logs full snapshots, so write amplification and append-only growth remain explicit costs. The simulated crash model and actual hardware durability are separate validation boundaries.

See [service and lifetime contract](docs/storage-service.md), [CLI commands](docs/storage-cli.md), [route-selection policy](docs/dispatch.md), [arena/image primitives](docs/storage-primitives.md), and [journal/recovery format](docs/journal.md).

## Build and run

Requires C++17, CMake >= 3.18, and a standard C++ library. No Python or ML library required for the core.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

./build/nse pack input.bin archive.nse
./build/nse info archive.nse
./build/nse verify archive.nse
./build/nse unpack archive.nse restored.bin
cmp input.bin restored.bin
# Extract exactly 1024 bytes starting at byte offset 4096 (input must be large enough).
./build/nse read archive.nse 4096 1024 segment.bin
```

Outputs must not already exist. `pack INPUT OUTPUT [TRAIN_PAGES]` optionally changes the number of leading pages used for deterministic training (default 16; zero disables updates). The model is frozen and serialized before compression. Archive extraction decodes only intersecting pages, after loading and validating the header, model and directory. `verify` decodes every page. All CLI operations currently execute on the CPU.

## Architecture

```
Input bytes -> 4 KiB independent pages -> fixed integer predictor -> binary rANS
                   |                         |                      |
                   |                     model (400 B)             raw fallback
                   +--------------------- directory + CRC ----------+
                                             |
                                          .nse v1
```

- Model: eight clipped affine neural probability heads, one per bit position; 25 integer features (bias, preceding bytes, decoded prefix). 200 signed 16-bit parameters. This is a shallow single-layer neural model, **not** a deep network or a weight-only memory system.
- Training: deterministic integer error-driven updates on leading input pages; no training state required at decoding. This deliberately simple training rule is not guaranteed to optimize cross entropy.
- Coder: binary range asymmetric numeral systems (rANS); probabilities are integers in `[1,4095]` out of 4096. Raw page fallback if coding is not smaller. Total archive may expand because metadata and weights remain.
- Random access: page-local contexts; no dependency between pages. Directory loaded once per `ArchiveReader` instance; an arbitrary byte range decodes at most its intersecting pages. CRC-32 detects accidental corruption, not malicious changes.
- CPU/GPU compatibility design: shared integer codec in `include/nse/codec.h`, no floating-point divergence. GPU launches are asynchronous, device pointers and disjoint buffers are required. The format on disk is explicitly little endian, not a memory dump of C++ structs.

## Optional CUDA backend

Requires an NVIDIA CUDA-capable GPU, toolkit with C++17 support, compatible driver and host compiler. Choose the architecture for the actual GPU (e.g. `86` for SM 8.6, not a universal value):

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DNSE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

`nse_cuda` exposes device-resident page encode/decode in `include/nse/cuda_backend.h`. Caller owns allocation, stream, synchronization and error handling. The CUDA test compares encoded bytes and metadata against CPU output, checks GPU decode of CPU-produced pages, and verifies CRC rejection. A skipped test is not a GPU pass. The initial kernel assigns one thread per page; this is a correctness baseline, not an optimized warp-cooperative implementation. Fixed-size device output slots do not themselves reduce allocated VRAM; compaction is future work. Host-side CLI archive assembly, training, and filesystem I/O are not GPU-native yet.

## Validation

The v0.2 Linux CPU suite contains 21 test/demo commands, including the complete
persistent-service demo. All passed in the local Release-equivalent build; new
component suites also passed ASan/UBSan. The existing CI runs the complete suite
with CMake in both Release and sanitizer-enabled Debug. The service checks 256
seeded lifecycle traces, old-version pinning, revoked-result suppression, failed
mutation atomicity, journal recovery and strict CLI behavior. See the
[dated validation record](docs/validation.md) for exact conditions and limitations.

Original CPU reference: Release and ASan/UBSan Debug builds passed. 155 page round trips, both raw and neural modes; full/partial restore, deterministic output, empty/tiny/boundary sizes, range checks, corruption rejection and output-overwrite guard. The tests are finite checks, not a proof of all inputs or production reliability. GPU build/runtime/parity: unverified (toolkit and device unavailable in the authoring environment).

Size-only test (all bytes counted, including model and metadata): `python3 tools/benchmark.py ./build/nse`; optional `zstd` comparison. See `docs/size-results.csv`. This is synthetic data, not a throughput benchmark or evidence of competitive general-purpose compression. Zstandard uses its ordinary file format, without NSE's page indexing/checksums; the comparison is not equivalent in access features. No GPU or timing claims.

See [format specification](docs/format-v1.md), [roadmap](docs/roadmap.md), and [validation protocol](docs/validation.md).

Research references (design context, not a reproduction or copied implementation):
- J. Duda, *Asymmetric numeral systems: entropy coding combining speed of Huffman coding with compression rate of arithmetic coding*, https://arxiv.org/abs/1311.2540
- M. Goyal et al., *DeepZip: Lossless Data Compression Using Recurrent Neural Networks*, DCC 2019, https://doi.org/10.1109/DCC.2019.00087

Repository visibility is public at initialization; no project license has been selected. Public visibility alone does not grant an open-source license.

## Exact-byte model optimization

`./build/nse pack-opt input.bin optimized.nse 16 16` selects integer model weights by actual archive payload size, including the raw fallback. The initial model is identical to the ordinary `pack` path. Every accepted proposal strictly reduces stored bytes; the v1 file format and decoder are unchanged. See [optimization objective, limitations and validation](docs/optimization.md).

## Resource-bounded optimization

`pack-opt INPUT OUTPUT [TRAIN_PAGES [TRIALS [MAX_SCORE_BYTES]]]` optionally caps total whole-input scoring bytes (baseline included). See [resource constraints, exact scoring, GPU batch API and validation](docs/resource-optimization.md). GPU execution and CLI integration of the batched CUDA score primitive remain unverified/not implemented, respectively.

## Multi-model archives (v2)

`./build/nse pack-multi input.bin multi.nse 4 16` selects an exact minimum-cost subset of up to eight trained integer models, counting 400 bytes per retained model and all actual page bytes. Zero retained models is valid. `unpack`, `read`, `verify`, and `info` support v1/v2; `pack` and `pack-opt` retain v1 output. Old v1 readers cannot read v2. Optional final argument caps candidate scoring bytes. This is a CPU finite-bank optimizer, not a GPU-native storage implementation. See [v2 wire format](docs/format-v2.md) and [exact model-bank optimization](docs/multi-model.md).

## Architecture / precision search (v2-v3)

`./build/nse pack-arch input.bin output.nse 8 16` tests a finite bank of global/regional, full/short-context and INT8-grid variants, and evaluates exact variable model costs (dense/sparse INT16/INT8 records). The output is v3 only when strictly smaller than the dense v2 optimum on the same bank; otherwise v2. The current reader supports v1/v2/v3. Old readers cannot read v3. `pack`, `pack-opt` and `pack-multi` retain their original wire versions. See [v3 format](docs/format-v3.md) and [architecture search](docs/architecture-search.md). Disk model compression does not yet change decoder compute or GPU memory allocation.

## Coordinate neural memory (v2-v4)

`./build/nse pack-memory input.bin output.nse 8 16` fits deterministic coordinate-conditioned threshold networks and compares direct reconstruction plus lossless XOR residuals against the existing entropy codecs. A perfectly predicted page has zero payload bytes; the model and directory still count. Chooses v4 only if it beats the entropy-only optimum of the same candidate bank (otherwise v2/v3). Current readers support v1-v4; earlier readers cannot read v4. See [coordinate memory](docs/coordinate-memory.md) and [v4 wire format](docs/format-v4.md). CPU research baseline; no GPU runtime, deep INR, or persistent filesystem claims.

## Compact page directory (v2-v5)

`./build/nse pack-index input.bin output.nse 8 16` preserves the model and page choices of the same-parameter `pack-memory`, then compares a v5 directory using independently packed/RLE descriptor and CRC columns. It selects v5 only when the **complete file**, including its 64-byte header and typed model bank, is smaller. All per-page CRCs remain present, including for zero-residual pages. Empty/tiny inputs can retain their exact legacy output. The current reader supports v1-v5; existing packing commands keep their wire versions.

The v5 prototype bounds metadata expansion at 1,048,576 pages (up to 4 GiB input); larger inputs use the legacy result. The reader still expands the directory in host memory. The extra metadata pass is outside the candidate-score budget. This is metadata compression, not a hierarchical disk index, global joint optimization or a GPU implementation. See [v5 format](docs/format-v5.md), [correctness and selection](docs/index-compression.md), and [complete synthetic file sizes](docs/index-size-results.csv). For the 65,536-byte zero/address-ramp fixtures with eight candidates and four training pages, the complete file decreases from 278 to 111 bytes; representative-data superiority and throughput have not been established.

## GPU computational storage (experimental)

The primary goal is GPU-native compressed memory and compute, with v1-v5 CPU archives as a reference. `ArchiveReader::packed_matrix()` exports compressed payload and device-upload descriptors; `include/nse/compute_cuda.h` exposes signed-int8/int64 matvec with dense, expand-then-dense and fused packed paths. The fused path uses a shared page tile and does not allocate a whole plaintext matrix. Raw and zero-residual coordinate tiles are cooperative; other codecs use the reference serial tile decoder. GPU compilation, runtime parity and performance are not yet verified. No wire-format change, direct NVMe I/O, device allocator, general GEMM or GPU OS dependency. See [computational storage](docs/computational-storage.md).

## Resident GPU runtime and measurement (experimental)

`./build/nse plan-matvec matrix.nse ROWS COLS [MAX_DEVICE_BYTES]` prices explicitly requested device arrays for fused, expanded and dense matvec. `include/nse/runtime_cuda.h` adds synchronous RAII packed allocation/upload; `nse_gpu_bench` (CUDA build) compares the three resident paths with exact result checks, warmups and timing distributions. A budget can admit fused while skipping full expansion. This is not total VRAM accounting or actual GPU validation. See [GPU runtime and benchmark protocol](docs/gpu-runtime.md).

## GPU-free execution simulation

`./build/nse_sim_matvec --demo --profile reference` and `--profile improved` run a CPU discrete CTA scheduling/traffic model for dense, expand-then-dense and fused matvec. Actual archive metadata is supported with `nse_sim_matvec ARCHIVE ROWS COLS`. All rates are explicitly hypothetical and configurable. This models full-page reconstruction/CRC at every row intersection, including repeated decodes; it is not CUDA execution or a performance measurement. See [simulation protocol](docs/simulation.md).

## Page-centric fused compute (experimental)

`matvec_page_shared_cpu` functionally simulates the new page-owned two-phase CUDA path. A page is decoded once and four warps consume its row segments; a second kernel collects exact int64 partials. `plan_page_shared` includes scratch and page status. `nse_sim_matvec` now reports page-centric allocation, decode counts and hypothetical timing alongside the old paths. No new wire format or GPU validation. See [page-centric compute](docs/page-shared-compute.md).

## Cooperative exact tile decoding (experimental)

The CUDA shared tile loader separates structural decode from CRC checking, folds constant address features into sparse page-specific heads and combines 128 independent CRC chunks using an exact GF(2) tree. CPU page-centric compute uses the matching functional loader. `nse_sim_matvec --demo --profile cooperative` adds an explicitly hypothetical rate scenario; no device validation or speed claim. See [cooperative decode](docs/cooperative-decode.md).

## Direct computation on admitted neural storage

`PreparedMatvec` owns a private compressed snapshot and verifies every page's CRC at admission. It compiles eligible coordinate heads into exact integer programs, shares equal row/page queries, and evaluates them using input-vector prefix sums plus signed residual corrections. Unsupported models and raw/entropy pages retain an exact decoding fallback. A fresh input vector always gets fresh numerical summaries. INT8 means two's complement, scale 1, zero-point 0; accumulation is INT64.

The execution plan selects the smaller of flat/RLE query indices. When every row belongs to exactly one page, page jobs write final outputs directly and omit the partial buffer and collection pass. These are implemented CPU algorithms; this direct path has no CUDA kernel yet. Hot calls trust privately owned immutable memory after admission and do not rerun CRC. Use the existing checked paths if per-call corruption detection is required.

```sh
./build/nse_direct_matvec --demo
./build/nse_direct_matvec matrix.nse ROWS COLS
```

The demo creates real encoded payloads, checks every result against an independent dense oracle, and reports preparation coverage, exact algorithmic counts, logical array sizes, and a conventional exact row-dictionary baseline. It includes repeated ramps, sparse patches, odd row/page boundaries, random raw data and unsupported nonlinear heads. It contains no assumed GPU rates or GPU timing claims. Repeated identical rows also benefit conventional dictionaries; fewer coefficient products alone do not establish a speedup or novelty.

See [algorithm, full derivation, bounds and validation](docs/direct-compute.md), [reproducible work counts](docs/direct-work-results.csv), and [OS ownership / version / scheduling contract](docs/gpu-native-os-contract.md). No archive wire-format change is required.

## Practical workload validation

`./build/nse_workload_bench .` measures CPU service operations on checked-in source/docs and synthetic matrices, checks exact results, and reports timing ranges and encoded sizes. `python3 tools/cli_real_data.py ./build/nse_store .` verifies independent CLI processes and compares size against independently framed 4 KiB DEFLATE pages. Snapshot writer omits never-used trailing slot records; optional `StorageOptions::max_prepared_cache_bytes` retains one immutable prepared plan within a conservative logical charge. See [practical validation](docs/practical-validation.md). No GPU performance claim.

## GPU-Native OS compressed virtual address space & flat POD ABI (Phase D.1–D.7)

`include/nse/gno_abi.h` and `include/nse/gno_cvas.h` implement the flat POD C/device ABI (zero host pointers, explicit little-endian wire helpers, generation-tagged 64-bit capability handles with wrap-safe permanent slot retirement), a 16-ASID 64×64 Compressed Virtual Address Space (CVAS) with a 64-entry software TLB and ASID-epoch shootdown, refcounted page-granular Copy-on-Write (CoW) updates backed by `StorageArena` (Best-Fit + sliding compaction), a 4-band × 8-slot preemptive tile scheduler with pin-drain retirement and page-boundary cancellation, a GPU-initiated binary command ring, and an explicitly hypothetical analytical async I/O–compute overlap model.

```sh
./build/nse_gno_adapter_tests
python3 tools/phase_d_eval.py ./build/nse_gno_os_bench .
```

See [Phase D architecture, proofs, 10-workload evaluation, and H/T/D/C/U protocol](docs/gno-cvas-adapter.md) and [reproducible results](docs/gno-cvas-results.json). CPU functional simulation and hypothetical analytical GPU model only; no physical GPU timing claim.

### Hybrid Multi-Codec CVAS & Direct Batched GEMM (Phase B/C/D)

`include/nse/gno_hybrid_codec.h` extends `GnoCvasAdapter` with page-local `BlockLz` (16-deep hash-chain LZ77), `BytePlaneLz` (stride-2 de-interleaving for BF16/FP16), `SparsePage` (zero-skipping direct GEMM), and `ExactLowRankPage` (exact integer skeleton $D \cdot M = U V + \Delta$ with shared row-basis accounting), plus `admit_hybrid_object`, `submit_gemm_job` ($K \ge 1$), and `GnoOpcode::DirectGemm`.

```sh
./build/nse_gno_hybrid_cvas_tests
python3 tools/phase_d_hybrid_eval.py ./build/nse_gno_hybrid_bench .
```

See [Hybrid Multi-Codec CVAS report](docs/gno-hybrid-cvas.md) and [reproducible results](docs/gno-hybrid-results.json).

### Direct Stride-2 `BytePlaneDirect` GEMM & Page-Granular CVAS Delta Journal (Phase A/C/D)

`include/nse/gno_hybrid_codec.h` (`kGnoCodecBytePlaneDirect = 6`) adds direct zero-decode batched GEMM on stride-2 byte-plane pages (BF16/FP16) using even/odd input prefix sums, `GnoCvasAdapter` adds a zero-copy admitted raw fast path with configurable `set_verify_crc_on_compute(bool)` (default `false` for privately owned immutable arena compute; admission, CoW, and `read_range` always verify CRC-32), and `include/nse/gno_delta_journal.h` adds a crash-safe, little-endian page-granular `Checkpoint` + `CowPageDelta` journal with `compact()`.

```sh
./build/nse_gno_byteplane_journal_tests
python3 tools/phase_d_hybrid_eval.py ./build/nse_gno_hybrid_bench .
```

See [BytePlaneDirect & CVAS Delta Journal report](docs/gno-byteplane-journal.md) and [reproducible results](docs/gno-hybrid-results.json).

### Stride-4 `BytePlaneDirect4` GEMM, Fused Streaming `BlockLz` GEMM, and POSIX `FileDeltaJournal` (Phase A/C/D)

`include/nse/gno_hybrid_codec.h` (`kGnoCodecBytePlaneDirect4 = 7`) extends direct zero-decode batched GEMM to 4-byte-stride payloads (FP32/INT32 tensors and OS 32-bit page tables) via mod-4 column prefix sums (`cols % 4 == 0, 1, 2, 3`), adds row-flushed single-pass fused streaming `BlockLz` decode-and-accumulate GEMM (`fused_gemm_block_lz`), and `include/nse/gno_delta_journal.h` adds a real POSIX file-backed durable journal (`FileDeltaJournal`) with `write()`+`fsync()`, on-disk torn-tail `ftruncate()` recovery, fail-closed interior corruption detection, and atomic `compact()` (`fsync` temp file + `rename` + parent-directory `fsync`).

```sh
./build/nse_gno_stride4_posix_journal_tests
python3 tools/phase_d_hybrid_eval.py ./build/nse_gno_hybrid_bench .
```

See [Stride-4 BytePlaneDirect4, Fused BlockLz & POSIX FileDeltaJournal report](docs/gno-stride4-fused-journal.md) and [12-workload reproducible results](docs/gno-hybrid-results.json).

### Cross-ASID Content-Addressed Page Deduplication & `PreparedGemmInput` Reuse (Phase A/C/D)

`include/nse/gno_cvas.h` adds an opt-in zero-collision content-addressed compressed page deduplication index (`PageDedupIndex`, enabled via `set_enable_page_dedup(true)`) that maps `(codec_mode, compressed_bytes, raw_crc32, payload_crc32)` to live `StorageArena` extent IDs with full descriptor and byte-for-byte payload verification, preserving 100% cross-ASID CoW isolation and sliding-compaction integrity while exposing `dedup_hits`, `dedup_saved_bytes`, and `shared_extents` in `GnoCvasStats` (`GnoTelemetry`). It also adds `PreparedGemmInput` (`prepare_gemm_input` + `submit_gemm_job_prepared`) to precompute full, stride-2 (even/odd), and stride-4 (mod-4) column prefix sums of `X` once and reuse them across multi-ASID / multi-head projections with zero copies and bit-exact parity across all codecs.

```sh
./build/nse_gno_dedup_input_reuse_tests
python3 tools/phase_d_hybrid_eval.py ./build/nse_gno_hybrid_bench .
```

See [Cross-ASID Page Dedup & PreparedGemmInput Reuse report](docs/gno-dedup-input-reuse.md) and [reproducible results](docs/gno-hybrid-results.json).

### Lazy `PreparedGemmInput` Plane Materialization, Shared-Basis `ExactLowRank` `V * X` Cache & K-Tiled `BytePlaneDirect` GEMM (Phase C.2)

`include/nse/gno_cvas.h` refactors `PreparedGemmInput` so `prepare_gemm_input` performs zero prefix-sum work upfront and lazily materializes only the prefix planes actually touched (`full` for `Neural`, stride-2 for `BytePlaneDirect`, stride-4 for `BytePlaneDirect4`, and 0 planes for `ExactLowRankPage`/`SparsePage`/`BlockLz`/`Raw`), while adding a zero-collision shared-basis `ExactLowRank` `V * X` projection cache (`lowrank_vx_cache`, keyed by `(rank, cols, denom, raw_denom, crc32(V))` + exact `V` equality) with `lowrank_vx_hits` / `lowrank_vx_misses` telemetry. `include/nse/gno_hybrid_codec.h` adds compiler-vectorizable `K = 8`-blocked inner accumulation helpers in `BytePlaneDirect` and `BytePlaneDirect4` preserving exact `int32_t`/`int64_t` parity.

```sh
./build/nse_gno_lazy_prepared_lowrank_tests
python3 tools/phase_d_hybrid_eval.py ./build/nse_gno_hybrid_bench .
```

See [Lazy PreparedGemmInput & Shared-Basis LowRank Reuse report](docs/gno-lazy-prepared-lowrank.md) and [reproducible results](docs/gno-hybrid-results.json).

### Dual-Compile Host/CUDA Warp-Cooperative Fused Direct GEMM Kernels & Warp-32 Profiler (Phase C/D)

`include/nse/gno_device_kernels.h` and `cuda/gno_direct_gemm_kernels.cu` add flat-POD device ABI descriptors (`GnoDeviceGemmArgs`, `GnoDeviceLowRankDesc`) and three dual-compile (`NSE_HD`) 32-lane warp-cooperative fused direct GEMM kernels (`gno_warp_byteplane_direct4_gemm`, `gno_warp_lowrank_gemm`, `gno_warp_fused_blocklz_gemm`) that execute the exact same algorithmic code on CUDA warps (guarded under `-DNSE_ENABLE_CUDA=ON` for Issue #1) and in the deterministic Warp-32 / 128B-coalesced HBM / 32-bank shared-memory CPU simulator (`include/nse/gno_warp_sim.h`, `tools/gno_cuda_kernel_sim.cpp`). All three kernels maintain 100% bit-exact `int64_t` parity, **0 B** decompressed global-memory writeback, and `<= 48 KiB` shared memory per block; physical GPU wall-clock execution remains pending Issue #1.

```sh
./build/nse_gno_warp_kernels_tests
./build/nse_gno_cuda_kernel_sim . docs/gno-warp-sim-results.json
```

See [Dual-Compile Host/CUDA Warp-Cooperative Fused Direct GEMM report](docs/gno-cuda-warp-kernels.md) and [Warp-32 simulation results](docs/gno-warp-sim-results.json).

### Zero-Bank-Conflict Swizzled Warp-32 Kernels, Cooperative `BlockLz` & Multi-Object Shared-Basis `LowRank` Batching (Track A)

Stacked on the PR #34 dual-compile kernels, `include/nse/gno_device_kernels.h`, `cuda/gno_direct_gemm_kernels.cu`, and `include/nse/gno_warp_sim.h` add three backward-compatible Track A kernels (`gno_warp_byteplane_direct4_swizzled_gemm`, `gno_warp_fused_blocklz_coop_gemm`, and `gno_warp_shared_basis_lowrank_batch_gemm`) verified via `tests/test_gno_warp_swizzled_kernels.cpp`:
- **Exact `0` shared-memory bank conflicts** across all `BytePlaneDirect4` workloads (`K=1, 8, 16`) and edge shapes (`cols=256..259`), eliminating `1,728–28,064` PR #34 conflicts.
- **Warp-cooperative `BlockLz`** (`gno_warp_fused_blocklz_coop_gemm`) lifts active-lane efficiency from `18.1%–21.1%` to `44.0%–50.9%` at `K=1` (`70.4%–85.6%` at `K=8, 16`) and cuts deterministic HBM traffic by `45.7%–89.0%` vs. PR #34 with `0` bank conflicts.
- **Multi-object shared-basis `LowRank` batching** (`gno_warp_shared_basis_lowrank_batch_gemm`) computes `T = V * X` and stages `X` once across `M=1, 4, 8` objects with coalesced 32-lane residual staging, cutting deterministic HBM traffic by `62.95%–92.54%` (`2.70x–13.40x`) vs. independent per-object low-rank execution (`77.74%–94.45%` vs. dense) with `0` bank conflicts, `0 B` HBM writeback, `<= 48 KiB` smem, and 100% bit-exact `int64_t` parity (physical GPU wall-clock validation remains pending Issue #1).

```sh
./build-rel/nse_gno_warp_swizzled_kernels_tests
./build-rel/nse_gno_cuda_kernel_sim --swizzled-bench . docs/gno-warp-swizzled-results.json
```

See [Zero-Bank-Conflict Swizzled & Shared-Basis Batch report](docs/gno-cuda-zero-conflict-kernels.md) and [Track A simulation results](docs/gno-warp-swizzled-results.json).

### End-to-End Zero-Decompression Compressed Transformer Decoder Layer Engine (Super-Track 2)

Stacked on Track A (PR #37), `include/nse/gno_transformer_block.h`, `tests/test_gno_transformer_block.cpp`, and `tools/gno_transformer_block_bench.cpp` compose Track A's zero-bank-conflict Warp-32 compressed kernels into a complete 7-projection Transformer decoder layer ($W_Q, W_K, W_V$, exact integer causal multi-head attention, $W_O + \text{skip}$, $W_{\text{gate}}/W_{\text{up}} + \text{exact integer gated activation}$, $W_{\text{down}} + \text{skip}$):
- **Fused QKV (`M=3`) and Gate+Up (`M=2`) shared-basis launches** cut GEMM kernel launches from **7 to 4** (`-42.86%`) with **100% bit-exact `int64_t`/`int8_t` parity** across `DenseReference`, `IndependentCompressed`, and `FusedZeroDecomp` (`K=1, 8, 16`, plus 2-layer chained decoder).
- **Zero-decompression & zero-conflict invariants** across both `lowrank_fused` (`5.73x` weight CR) and `heterogeneous_3codec` (`7.18x` weight CR, mixing `ExactLowRankPage`, swizzled `BytePlaneDirect4`, and warp-cooperative `BlockLz`): exact **`0` shared-memory bank conflicts**, **`0 B` decompressed weight writeback**, and **`<= 39,048 B` (`<= 48 KiB`) max shared memory**.
- **Deterministic Warp-32 analytical HBM traffic reduction**: `6.07x–8.05x` (`-83.53%` to `-87.58%`) vs. dense (`1.21x–1.30x` vs. independent compressed) on `lowrank_fused`, and `7.23x–8.94x` (`-86.17%` to `-88.82%`) vs. dense (`1.29x–1.31x` vs. independent compressed) on `heterogeneous_3codec` (analytical Warp-32 simulator counters only; physical CUDA GPU wall-clock validation remains tracked in Issue #1).

```sh
./build-rel/nse_gno_transformer_block_tests
./build-rel/nse_gno_transformer_block_bench docs/gno-transformer-block-results.json
```

See [Zero-Decompression Transformer Decoder Layer report](docs/gno-transformer-block.md) and [reproducible Warp-32 results](docs/gno-transformer-block-results.json).
