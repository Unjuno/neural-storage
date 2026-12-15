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

## Phase A/B/C/D optimizations (hybrid multi-codec, direct batched GEMM, page-granular CoW/dedup)

- **Page-granular CoW & deduplication (`include/nse/page_pool.h`)**: Opt-in `StorageOptions::enable_page_cow_dedup = true` backs immutable compressed pages in a content-addressed `PagePool` (hash + exact `memcmp` verification, 0 B arena footprint for zero-residual pages). Pinned 1-page updates reduce arena usage by 47%–99.8% and deduplicate identical compressed pages across versions and objects.
- **Hybrid multi-codec subset selector + 9-Transform 3-Stream Split LZ77-Huffman + Adaptive Phase B.5 Pareto selector (`include/nse/block_lz.h`, `include/nse/storage.h`, `src/storage.cpp`)**: Evaluates Raw + leading/interior `CoordinateTrainer` + `kBlockLzModel = 2` (zero-dependency integer `__host__ __device__` 4 KiB page-local codec combining 9 bijective transforms including `Delta1` and `Shuffle{2,4,8}Delta`, 8-way lazy LZ77 `min_match=3`, and unified/2-stream/3-stream 11-bit Canonical Huffman with `__shared__`-ready LUT) + opt-in `kEntropyModel`, minimizing exact Pareto cost $J_\lambda(S) = 1000\cdot 401|S| + \sum_p \min_m (1000\,s_{p,m} + \lambda\,\mathbb{I}[m\neq\text{Coord}]\,n_p)$ (`direct_compute_bonus_permille`, plus per-object `StorageStats` + `adaptive_compute_col_threshold` auto-promotion in `optimize()`/`write()`). At $\lambda=0$, reduces FP16 tensors by **90.7%** (**6.14× smaller than `zstd -3`**, **10.91× lossless**), BF16 by **92.6%** (**2.40× smaller than `zstd -3`**, **15.07× lossless**), OS page metadata by **69.4%** (beating `DEFLATE 4K` by 32.7%), C++ source by **59.4%**, Markdown docs by **45.4%** (beating `lz4` by 5.7%), and INT8 NN weights by **27.8%** at ~55–58 µs/read CPU latency; at $\lambda=250$ (or automatically for compute-hot objects), OS metadata retains `direct` GEMM (**6.43× faster** CPU GEMM, 0 B dense materialization) while cold objects and FP16/BF16/INT8 keep full `kBlockLzModel` compression.
- **Cross-page Shared Static Huffman + GPU Zero-Spill Staging + `ComputeRoute::PageFused` (Cycle 6, `include/nse/block_lz.h`, `include/nse/dispatch.h`, `src/compute_cuda.cu`)**: Packs 3 × 128 B nibble-packed 11-bit Canonical Huffman tables + 16 B magic/CRC header (= 400 B) into `kBlockLzModel`'s existing `Model` slot (zero wire-format/ABI change), further cutting FP16 tensors to **4,399 B** (**14.90× lossless**, **8.38× smaller than `zstd -3`**), BF16 to **3,130 B** (**20.94× lossless**, **3.34× smaller than `zstd -3`**), OS metadata to **3,965 B** (**-47.5% vs `DEFLATE 4K`**), and beating `lz4` on real C++/Markdown (**-11.5% / -14.4%**) and `DEFLATE 4K` on INT8 NN weights, low-rank, and sparse matrices. Replaces 16 KiB per-thread stack arrays with a 12 KiB `BlockLzDecodeScratch` in `__shared__` (0 B local-memory spill, 17–18 KiB CTA SMEM), and adds opt-in `ComputeRoute::PageFused` (`StorageOptions::enable_page_fused_compute`) for zero-$O(MN)$ streaming batched INT8×INT8→INT64 GEMM (**6.8×–40.6×** matrix working-set reduction).
- **Edit-Invariant Shared Huffman + Pooled `BLSH` Reuse & Single-Pass Batched-$K$ / Tiled `PageFused` (Cycle 7, Phase B.7 & C.6, `include/nse/page_pool.h`, `include/nse/block_lz.h`, `include/nse/dispatch.h`, `src/compute_cuda.cu`)**: Stabilizes `BLSH` shared Huffman training and pools validated 400 B `BLSH` models in `PagePool` (`register_blsh_model`/`match_blsh_model`), recovering **87.0%–94.5%** cross-object clone deduplication (`0 → 3,120 B` on OS metadata, `0 → 14,887 B` on Markdown docs, `163 → 3,554 B` on FP16 tensors) at `-0.31%` to `+0.16%` rate delta and 0% regression on incompressible data. Adds `is_single_pass_page_contained` + `page_shared_batched_single_pass_kernel` + `DecodeScratchUnion` (16,436 B static CTA `__shared__`, hypothetical GPU occupancy up to 6/10/14 CTAs/SM on SM 8.6/8.0/9.0, eliminating **69,392 B** two-pass `partials` at $256\times 256, K=32$), $\rho$-aware `page_fused_min_rho_permille` routing, and register-tiled 8-way $K$-unrolled CPU `PageFused` cutting hot latency by **7.3%–11.8%** (`2.00–2.11 ms → 1.82–1.91 ms`) with up to **40.52×** matrix working-set reduction.
- **Cached Shared-Huffman LUTs, Slicing-by-8 CRC-32, Exact INT32 `PageFused` GEMM & Zero-Extra-SMEM CUDA Cooperative Decode (Cycle 8, Phase B.8 & C.7, `include/nse/codec.h`, `include/nse/tile_fast.h`, `include/nse/block_lz.h`, `include/nse/dispatch.h`, `src/compute_cuda.cu`)**: Precomputes a 12 KiB `SharedHuffLutCache` once per `PreparedDispatch`, upgrades `huff_decompress_with_lut` to 48-bit bulk refills, adds host Slicing-by-8 IEEE CRC-32, and accumulates page-local `PageFused` segments in exact `int32_t` ($|\text{sum}| \le 2^{26} \ll \text{INT32\_MAX}$, widened once to `int64_t`), speeding up CPU `PageFused` hot latency by **1.88×–2.09×** vs Cycle 7 (`1.823–1.913 ms → 0.915–0.990 ms`) with **0 B** rate/dedup regression and up to **40.52×** matrix working-set reduction (note: beating scalar-`int64_t` `Dense` at `0.997–1.016 ms` partly reflects the SIMD-friendly `int32_t` inner loop). In `src/compute_cuda.cu`, adds 128-thread `huff_build_lut_coop` (316 B `HuffCanonMeta` in dead `tile[0..319]`) and `invert_transform_coop` (all 8 non-identity transforms) and extends `DecodeScratchUnion` to `unpack_kernel`/`page_shared_kernel`, keeping static CTA SMEM at `16,436 B` (+0 B; hypothetical 3/6/10/14 CTAs/SM on SM 7.5/8.6/8.0/9.0, GPU hardware unverified; bitstream Huffman and LZ77 remain serial in thread 0).
- **Exact direct batched GEMM (`include/nse/direct_compute.h`, `include/nse/dispatch.h`, `StorageService::submit_gemm`)**: Extends exact signed INT8×INT8→INT64 direct computation to $Y = AX$ ($K \ge 1$ batch columns), amortizing fallback-page decode by $1/K$, adding $K$-aware dispatch routing (`DispatchOptions::batch_cols`), and avoiding dense buffer allocation when `direct` or `dictionary` wins.
- **Hypothetical GPU GEMM simulation (`include/nse/simulate.h`, `tools/rd_benchmark.py`)**: `simulate_gemm` models Dense, Expand+Dense, Page-Fused, and Direct GEMM across batch widths and HBM bandwidths (explicitly hypothetical; no physical GPU claims).

See [Phase A/B/C/D optimization report, H/T/D/C/U records, and multi-dataset results](docs/phase-abc-optimization.md) and [raw JSON benchmark output](docs/phase-abc-results.json).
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

## Exact sparse, integer low-rank & byte-plane direct compute (Phase B.2 / B.3 / C / D.7)

`include/nse/structured_abi.h` and `include/nse/structured_compute.h` add flat, pointer-free POD descriptors (`StructuredBlobHeader` 64 B, `SparseCsrDescriptor` 32 B, `LowRankDescriptor` 48 B, `BytePlaneDescriptor` 32 B) with dual CRC-32 checks, lossless `SparseCsrMatrix`, `ExactLowRankMatrix` ($A = \frac{1}{D} U V^T + R$ via `__int128` Bareiss skeleton + deterministic RPCA/masked-ALS), and `BytePlaneMatrix` (stride-2/4 byte-plane de-interleaving for BF16/FP16/INT16/INT32 tensors), a unified 6-route batch-aware `StructuredDispatch` (`direct`, `dictionary`, `sparse_csr`, `exact_lowrank`, `byte_plane`, `dense`) with resident-array and runtime-batch budget enforcement, and a hypothetical GPU GEMM/Tensor-Core analytical simulator.

```sh
./build/nse_structured_compute_tests
./build/nse_structured_bench .
python3 tools/structured_eval.py build . docs/structured-eval-results.json
```

On held-out $256\times 256$ test matrices, `ExactLowRank` achieves **5.5×–60.2×** lossless compression (**3.7×–12.6×** smaller than `zstd -3`) and **7.0×–13.1×** faster hot CPU GEMM ($K=16$) with exact `int64_t` parity; `BytePlane` achieves **11.8×–20.2×** lossless compression (**1.34×–1.60×** smaller than `zstd -3`) and **14.4×–18.2×** faster hot CPU GEMM on structured BF16 and INT32 tensors; `SparseCSR` achieves **9.4×–43.2×** faster hot CPU GEMM on 90%–98% pruned weights and OS metadata. Dense Gaussian weights, random data, and source/docs fall back cleanly to `dense` with zero regression. CPU timings are measured on x86_64; GPU numbers are explicitly labeled hypothetical simulations. See [structured direct compute specification and H/T/D/C/U validation](docs/structured-direct-compute.md) and `docs/structured-eval-results.json`.

## Service-level batched structured GEMM, fast cold-prepare pruning & multi-entry LRU cache (Phase C.2 / D.3 / D.5)

`StorageService::submit_gemm` integrates the 6-route `StructuredDispatch` into the 3-phase `ComputeJob` / `StorageScheduler` lifecycle with a bounded multi-entry LRU plan cache (`max_prepared_cache_bytes`, `prepared_cache_entries()`), $K$-amortized batched cost modeling (`SparseCSR` / `ExactLowRank` index reuse across $K$, `Direct` per-column gather/scatter accounting), and branch-and-bound / sparsity cold-prepare pruning (`ExactLowRankMatrix`, `BytePlaneMatrix`).

```sh
./build/nse_storage_structured_tests
./build/nse_storage_structured_bench --k 16 --iters 100
```

On held-out $256\times 256$ objects at $K=16$ (100 hot calls, 100/100 cache hits, exact `int64_t` parity), end-to-end CPU `StorageService::submit_gemm` achieves **1.78×** (`BytePlane` on full-rank-mantissa BF16), **11.62×–19.64×** (`ExactLowRank` on LoRA + outliers and structured BF16), and **18.74×–30.34×** (`SparseCSR` on structured INT32 and 98%-pruned weights) hot speedup over Dense-forced `submit_gemm`, while incompressible random data falls back cleanly to `Dense` (1.00×). Structural pruning cuts sparse cold-prepare time **30.4×–46.1×** (to ~4.7 ms, break-even **9 calls**) and dense low-rank cold-prepare time **1.8×–2.5×** (to ~72–78 ms, break-even 268–328 calls). On 4-layer × 100-step interleaved inference (400 calls), the multi-entry LRU cache achieves **396/396** hot hits and **85.35×** faster total wall time than a single-slot-sized budget (118.78 ms vs 10,137.73 ms). See [service-level structured GEMM & H5/H6 validation](docs/storage-structured-gemm.md) and `docs/storage-structured-eval.json`.

## Fast subsampled skeleton cold-prepare & selective per-handle LRU invalidation (H7a / H7b)

`ExactLowRankMatrix` (`include/nse/exact_lowrank.h`) replaces full-matrix $O(mnr)$ elimination and full-matrix RPCA power iterations with deterministic Adaptive Cross Approximation (ACA) and a deterministic-seed compact ($s_r, s_c \le 64$) sketch RPCA with Winsorized initialization and L1-IRLS factor extension, while still computing the exact `__int128` Bareiss skeleton and lossless sparse residual over the full matrix. `BytePlaneMatrix` adds exact `work_bound` branch-and-bound pruning. `StorageService` (`include/nse/storage.h`, `src/storage.cpp`) adds a per-handle secondary index (`cache_by_handle`) so `write()`/`replace()`, `erase()`, `grant()`, and `revoke()` evict only the affected handle's cached plans while leaving untouched handles hot (`StorageOptions::selective_cache_invalidation = true`, `prepared_cache_bytes()`).

```sh
./build/nse_fast_skeleton_selective_lru_tests
./build/nse_storage_structured_bench --k 16 --iters 100
```

On the same held-out $256\times 256$ datasets at $K=16$ (Release `-O3`, x86_64 host CPU, exact `int64_t` parity, identical admitted routes and stored bytes), dense low-rank cold-prepare drops from **68.92 ms → 6.81 ms** (**10.11×**, $N^*$: 280 → **16**) on `bf16_structured_heldout` and **74.19 ms → 12.24 ms** (**6.06×**, $N^*$: 319 → **45**) on `nn_lora_r4_out3_heldout`, while `BytePlane` cold-prepare drops **23.06 ms → 5.21 ms** (**4.42×**) and random rejection drops **22.15 ms → 3.40 ms** (**6.51×**). On 4-layer × 100-step interleaved inference with periodic single-layer mutation (400 calls, 1 layer mutated every 20 steps), selective per-handle invalidation raises cache hits from **380/400 → 392/400** (reducing cold prepares from 20 → 8 and post-mutation re-prepare time from 105.21 ms → 26.09 ms), achieving **1.89×** faster total wall time than full-cache flush (86.73 ms vs 164.13 ms) and **1.59×** faster than Dense-only (138.32 ms). Host CPU measurements only; no GPU execution claims. See [H7a/H7b technical report](docs/fast-skeleton-selective-lru.md) and `docs/storage-structured-eval.json`.

## Incremental delta-residual plan patching & persistent plan sidecar (H8a / H8b)

`ExactLowRankMatrix`, `SparseCsrMatrix`, `BytePlaneMatrix`, and `StructuredDispatch` add atomic `try_patch_entries()` for zero-reprepare localized updates (updating the exact sparse residual $R$ in $O(\Delta \log \Delta + 	ext{nnz}_{	ext{touched}})$ while preserving exact integer factors $(U, V, D)$ and falling back cleanly to H7b selective invalidation when Pareto or working-set bounds are exceeded). `StorageService` integrates automatic delta patching on `write()` and `patch_region()` with CoW clone safety, accurate `prepared_cache_bytes()` accounting, and `incremental_plan_patches()` telemetry, plus explicit little-endian plan-sidecar persistence (`save_plan_cache()` / `load_plan_cache()`) bound to `(handle, content_version, raw_crc32)` with header + payload + per-entry CRC-32 fail-closed verification.

```sh
./build/nse_incremental_delta_sidecar_tests
./build/nse_storage_structured_bench --k 16 --iters 100
```

On the 4-layer × 100-step periodic-mutation benchmark (400 GEMM calls, $K=16$, 1 layer mutated every 20 steps, Release `-O3` host CPU, exact `int64_t` parity), incremental delta patching (H8a) increases cache hits to **396/400** (**0.00 ms** post-mutation re-prepare, **4** incremental patches, **4** initial cold prepares), achieving **1.36×** faster total wall time than H7b selective invalidation (52.27 ms vs 71.11 ms), **2.59×** faster than full-cache flush (135.58 ms), and **2.31×** faster than Dense-only (120.56 ms). On 4-layer warm restart from the 51,693 B plan sidecar (H8b), `load_plan_cache()` restores all 4 plans in **0.65 ms**, achieving **400/400 (100%)** hot hits and cutting Step-0 startup from **23.12 ms → 0.85 ms** (**27.17×** startup speedup, **2.20×** total wall-time speedup). Host CPU measurements only; no GPU execution claims. See [H8a/H8b technical report](docs/incremental-delta-sidecar.md) and `docs/storage-structured-eval.json`.

## Unified GPU-Native OS Neural Storage Stack (Phases A–D)

Branch `rd/phase-abcd-unified-gpu-os-stack` unifies the CVAS multi-tenant track (`GnoCvasAdapter`, cross-ASID `PageDedupIndex`, `PreparedGemmInput` reuse, `BytePlaneDirect` / `BytePlaneDirect4` / fused `BlockLz`, POSIX `FileDeltaJournal`) and the structured compute track (`StorageService::submit_gemm`, `ExactLowRank`, `SparseCSR`, `BytePlane`, H7a fast skeleton, H7b selective LRU, H8a zero-reprepare incremental delta patching, H8b persistent plan sidecar) into one conflict-free stack with an end-to-end 4-tenant lifecycle verification suite and CLI benchmark.

```sh
./build-release/nse_unified_gpu_os_runtime_tests
./build-release/nse_unified_gpu_os_bench --json docs/unified-gpu-os-eval.json
```

Across the unified 4-tenant lifecycle (Release `-O3`, x86_64 host CPU, 100% bit-exact `int64_t` parity):
- **Physical Memory Reduction (4 tenants + 2 CoW delta pages/tenant)**: **3.15×–3.19×** post-CoW physical dedup and **30.87×–33.19×** effective reduction vs. 4× raw on FP32/BF16 weight tensors and 32-bit OS page tables.
- **Persistent Write Amplification (POSIX `FileDeltaJournal`)**: **4.38×** WA reduction vs. full compressed snapshots across 16 CoW deltas (**62,942 B** vs. **275,930 B**), compacting atomically to **55,512 B** (**1.13×** shrink) with torn-tail recovery verified across all 4 ASIDs.
- **Mutation-Time Compute & Warm Sidecar Restart**: H8a incremental patching achieves **396/400** hits (**0.00 ms** post-mutation re-prepare, **1.44×** faster than H7b, **2.72×** faster than H7a full-flush, **3.05×** faster than Dense-forced); H8b warm sidecar loads in **0.65 ms** for **400/400 (100%)** hot hits and **26.80×** Step-0 startup speedup (**23.14 ms → 0.86 ms**).
- **Direct Compute Speedup (Host CPU)**: **11.94×** (`BytePlaneDirect4`), **8.41×** (`BytePlaneDirect`), **2.82×** (`Fused BlockLz`), **11.78×** (`ExactLowRank`), and **33.16×** (`SparseCSR`).

Host CPU measurements and deterministic counters only; no physical GPU execution is claimed. See [Unified Phase A–D Evaluation](docs/unified-gpu-os-eval.md) and `docs/unified-gpu-os-eval.json`.

### Unified Crash-Consistent Single-Envelope Persistence (`UnifiedStorageEnvelope`)

`include/nse/unified_envelope.h` unifies CVAS (`cvas.gnoj`), `StorageService` (`service.nsj`), and H8b persistent plan sidecar (`plans.sidecar`) under a single 92-byte generation-stamped atomic manifest (`manifest.nseenv`, magic `NSEENV01`, explicit little-endian, dual CRC-32, `manifest.nseenv.tmp` → `fsync` → atomic `rename` → directory `fsync`), stacked on PR #27 with PR #26's lazy `PreparedGemmInput` and shared-basis `ExactLowRank` `V*X` reuse folded in.

```sh
./build/nse_unified_envelope_crash_tests
./build/nse_unified_gpu_os_bench --json docs/unified-gpu-os-eval.json
```

- **6-Scenario POSIX Fault-Injection Matrix (`tests/test_unified_envelope_crash.cpp`)**: verifies clean multi-epoch warm recovery (`400/400` hot hits + cross-ASID dedup restored), cross-store skew rollback (uncommitted CVAS tail truncated to manifest watermark), orphan `manifest.nseenv.tmp` ignore, corrupted/missing `plans.sidecar` graceful degradation (`sidecar_degraded = true` + 100% bit-exact cold prepare), fail-closed corrupted `manifest.nseenv` (`0` published handles), and atomic `compact_all()` with O(1) POSIX hardlink backup recovery.
- **Full-Envelope Compaction & Folded PR #26 Metrics**: `compact_all()` shrinks the full 4-tenant + 4-layer envelope **4.91×** (`1,834,468 B → 373,599 B`; `cvas.gnoj` `62,353 → 55,064 B`, `service.nsj` `1,717,872 → 264,292 B`, `plans.sidecar` `54,151 B`, `manifest.nseenv` `92 B`) with `81` restored CVAS dedup hits and `400/400` warm plan hits; lazy `PreparedGemmInput` achieves `ready_mask = 0/0` and `7/1` (`87.5%`) shared-basis `ExactLowRank` `V*X` reuse across 8 objects on 4 tenants.

See [Unified Storage Envelope report](docs/unified-storage-envelope.md) and `docs/unified-gpu-os-eval.json`.

### Dual-Compile Host/CUDA Warp-Cooperative Fused Direct GEMM Kernels & Warp-32 Profiler (Phase C/D)

`include/nse/gno_device_kernels.h` and `cuda/gno_direct_gemm_kernels.cu` add flat-POD device ABI descriptors (`GnoDeviceGemmArgs`, `GnoDeviceLowRankDesc`) and three dual-compile (`NSE_HD`) 32-lane warp-cooperative fused direct GEMM kernels (`gno_warp_byteplane_direct4_gemm`, `gno_warp_lowrank_gemm`, `gno_warp_fused_blocklz_gemm`) that execute the exact same algorithmic code on CUDA warps (guarded under `-DNSE_ENABLE_CUDA=ON` for Issue #1) and in the deterministic Warp-32 / 128B-coalesced HBM / 32-bank shared-memory CPU simulator (`include/nse/gno_warp_sim.h`, `tools/gno_cuda_kernel_sim.cpp`). All three kernels maintain 100% bit-exact `int64_t` parity, **0 B** decompressed global-memory writeback, and `<= 48 KiB` shared memory per block; physical GPU wall-clock execution remains pending Issue #1.

```sh
./build/nse_gno_warp_kernels_tests
./build/nse_gno_cuda_kernel_sim . docs/gno-warp-sim-results.json
```

See [Dual-Compile Host/CUDA Warp-Cooperative Fused Direct GEMM report](docs/gno-cuda-warp-kernels.md) and [Warp-32 simulation results](docs/gno-warp-sim-results.json).

### Preemptive Multi-Tenant QoS/SLA Tile Scheduler & Analytical Roofline Dispatcher (`GnoQoSScheduler`, Stack v2)

`include/nse/gno_qos_scheduler.h` folds PR #34's dual-compile Host/CUDA Warp-32 kernels (`gno_device_kernels.h`, `gno_warp_sim.h`) into `UnifiedStorageEnvelope` (`unified_envelope.h`) and `GnoCvasAdapter` (`gno_cvas.h`) under a deterministic, header-only preemptive multi-tenant tile scheduler (`QoSTier::Realtime`, `Interactive`, `Batch`) with a zero-overhead analytical roofline route selector (`select_optimal_kernel` routing across `WarpBytePlaneDirect4`, `WarpLowRank`, `WarpFusedBlockLZ`, and `HostFallback` with **0 B** decompressed HBM writeback).

```sh
./build-rel/nse_grand_unified_qos_cuda_tests
./build-rel/nse_grand_unified_qos_bench --json docs/grand-unified-qos-eval.json
```

- **Deterministic Head-of-Line Blocking Elimination (4 Tenants, 8 Jobs, 44 Tiles)**: Across mixed `BytePlaneDirect4`, `ExactLowRank`, and `BlockLZ` workloads, `PreemptiveQoS` reduces `Realtime` max queue wait from **27 → 0 tiles** (`<= 1` tile bound; turnaround **29 → 2 tiles**) and `Interactive` max queue wait from **26 → 0 tiles** across **5** deterministic tile-boundary preemptions with **100% bit-exact `int64_t` parity** on all jobs and **0 B** decompressed HBM writeback.
- **Zero-Conflict Swizzled/Coop Warp-32 Roofline & Envelope Continuity (Super-Track 1)**: Routes `WarpBytePlaneDirect4` through PR #37's `gno_warp_byteplane_direct4_swizzled_gemm` (**`6,008 → 0` bank conflicts**) and `WarpFusedBlockLZ` through `gno_warp_fused_blocklz_coop_gemm` (**`0` bank conflicts**, **-91.5%** fused HBM, **21.66×** analytical HBM speedup), lifting aggregate analytical 128B-coalesced HBM traffic speedup from **2.46× → 4.32×** (`39,048 B <= 48 KiB` max SMEM, **0 B** writeback), cutting indicative host CPU `Realtime` P50/P99 latency from **64.45 / 67.16 ms → 2.49 / 4.29 ms**, and achieving **0.477 ms** warm `UnifiedStorageEnvelope` crash recovery with 100% bit-exact post-recovery QoS scheduling. Physical GPU wall-clock validation remains tracked in Issue #1.

See [Main Grand Unification v1 Summary](docs/grand-unification-v1.md), [Grand Unified QoS + CUDA Warp-32 Architecture Report](docs/grand-unified-qos-architecture.md), and [reproducible evaluation JSON](docs/grand-unified-qos-eval.json).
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
