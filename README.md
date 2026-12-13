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
