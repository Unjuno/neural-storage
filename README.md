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

## Exact sparse, integer low-rank & byte-plane direct compute (Phase B.2 / B.3 / C / D.7)

`include/nse/structured_abi.h` and `include/nse/structured_compute.h` add flat, pointer-free POD descriptors (`StructuredBlobHeader` 64 B, `SparseCsrDescriptor` 32 B, `LowRankDescriptor` 48 B, `BytePlaneDescriptor` 32 B) with dual CRC-32 checks, lossless `SparseCsrMatrix`, `ExactLowRankMatrix` ($A = \frac{1}{D} U V^T + R$ via `__int128` Bareiss skeleton + deterministic RPCA/masked-ALS), and `BytePlaneMatrix` (stride-2/4 byte-plane de-interleaving for BF16/FP16/INT16/INT32 tensors), a unified 6-route batch-aware `StructuredDispatch` (`direct`, `dictionary`, `sparse_csr`, `exact_lowrank`, `byte_plane`, `dense`) with resident-array and runtime-batch budget enforcement, and a hypothetical GPU GEMM/Tensor-Core analytical simulator.

```sh
./build/nse_structured_compute_tests
./build/nse_structured_bench .
python3 tools/structured_eval.py build . docs/structured-eval-results.json
```

On held-out $256\times 256$ test matrices, `ExactLowRank` achieves **5.5×–60.2×** lossless compression (**3.7×–12.6×** smaller than `zstd -3`) and **7.0×–13.1×** faster hot CPU GEMM ($K=16$) with exact `int64_t` parity; `BytePlane` achieves **11.8×–20.2×** lossless compression (**1.34×–1.60×** smaller than `zstd -3`) and **14.4×–18.2×** faster hot CPU GEMM on structured BF16 and INT32 tensors; `SparseCSR` achieves **9.4×–43.2×** faster hot CPU GEMM on 90%–98% pruned weights and OS metadata. Dense Gaussian weights, random data, and source/docs fall back cleanly to `dense` with zero regression. CPU timings are measured on x86_64; GPU numbers are explicitly labeled hypothetical simulations. See [structured direct compute specification and H/T/D/C/U validation](docs/structured-direct-compute.md) and `docs/structured-eval-results.json`.

## Service-level batched structured GEMM, incremental delta patching, persistent-CTA fused low-rank & selective LRU cache (Phase A.6 / C.2 / C.5 / C.7 / D.3 / D.5)

`StorageService::submit_gemm` integrates the 6-route `StructuredDispatch` into the 3-phase `ComputeJob` / `StorageScheduler` lifecycle with a bounded multi-entry LRU plan cache (`max_prepared_cache_bytes`, `prepared_cache_entries()`) supporting **per-handle selective invalidation**, **$O(\text{nnz})$ incremental sparse-delta plan patching on `write()`** (`incremental_plan_patches()`, preserving CoW version immutability), $K$-amortized batched cost modeling, branch-and-bound / sparsity pruning, **adversarial-outlier-resilient multi-offset subsampled RPCA** (`ExactLowRankMatrix`), and **zero-copy `Constant`-plane / `int32_t`-tiled `Dense`-plane `BytePlane` hot GEMM**. In addition, `include/nse/fused_structured_cta.h` provides bit-exact CPU CTA functional simulators for **1-kernel fused & persistent-CTA shared-memory `ExactLowRank`** (`TILE_M=64, TILE_K=64`, $4\text{ KiB}$ static shared memory for $Z = V^T X_{\text{tile}}$ reused across `m_tiles_per_cta` row tiles, zero global $Z$ writes, zero inter-kernel syncs), paired with **experimental CUDA kernels** (`include/nse/structured_cuda.h`, `src/structured_cuda.cu`, gated under `NSE_ENABLE_CUDA`, **not yet compiled or run on physical GPU hardware**).

```sh
./build/nse_fused_structured_cta_tests
./build/nse_storage_structured_tests
./build/nse_storage_structured_bench --k 16 --iters 100
python3 tools/gpu_roofline_sensitivity.py
```

On 4 periodic 0.5% sparse `write()` updates ($256\times 256, K=16$, exact `int64_t` parity), H9a incremental delta patching achieves **4/4** post-write cache hits and **`0.0307 ms`** (`ExactLowRank`, **275.4×** faster than `8.4585 ms` cold re-prepare, **48.4×** faster than Dense) and **`0.0234 ms`** (`SparseCSR`, **192.2×** faster than `4.4926 ms` cold re-prepare, **124.1×** faster than Dense). On 4-layer × 100-step read-only interleaved inference (400 calls, including cold prepare), multi-entry LRU achieves **396/396** hot hits, **63.41×** faster total wall time than single-slot thrashing (`35.958 ms` vs `2,280.270 ms`), and **3.23×** faster total wall time than Dense-only (`116.321 ms`). In the explicitly hypothetical 324-cell GPU roofline sweep (`tools/gpu_roofline_sensitivity.py`), 1-kernel persistent-CTA `ExactLowRank_Fused1K_Persistent` beats 2-kernel `ExactLowRank` in **324/324 (100%)** cells (`1.92×–2.43×`, median `2.36×`), beats or ties H8a `Fused1K` in **324/324 (100%)** cells (up to `1.62×`, resolving the `edge_orin_class` $1024\times 1024, K=128$ crossover from `0.90×` to `1.22×`), and lifts Dense Tensor-Core win rate from **0/324 (0.0%)** to **321/324 (99.1%)**. H10 extends this with **online low-rank algebraic append & collinear factor merging** (`StorageService::write_lowrank_delta` and automatic dense low-rank delta detection on plain `write()`), achieving **4/4** post-write cache hits on 100%-mutated (`65,536/65,536` entries/step) rank-1 LoRA updates at **`0.0290 ms`** (`write_lowrank_delta`, **397.9×** faster than `11.5268 ms` cold re-prepare, **105.9×** vs Dense) and **`0.0354 ms`** (plain `write()` auto-detect, **364.9×** vs cold re-prepare, **44.1×** vs Dense) with 0 bit-exact mismatches, plus a **fused 1-kernel `BytePlane` SMEM unpack-GEMM CTA simulator / experimental CUDA kernel** and closed-form `Hybrid_Fused1K_Auto` roofline dispatcher reaching **324/324 (100.0%)** non-regressing cells vs Dense Tensor Cores (**321/324** strict wins, 3 automatic Dense ties) in the explicitly hypothetical 324-cell GPU simulation. H11 adds **CRC-32 verified persistent binary plan sidecars** (`save_plan_cache` / `load_plan_cache`, **4.73×** faster 4-layer restart at `18.809 ms` vs `88.967 ms` with `4/4` immediate hits), **cross-handle content-addressed plan deduplication**, **shared-input multi-projection `execute_multi_gemm`** (**7.59×** faster than 3× Dense at `0.3138 ms` vs `2.3820 ms`, 0 bit-exact mismatches), and completes the 1-kernel fused CTA triad with **`SparseCSR_Fused1K`** (**288/324 [88.9%]** vs Dense, up from `78.7%`) plus **3-projection Fused QKV Shared-`X`** (`3.0×` `X` traffic cut, **`1.99×–2.77×`** vs 3× Separate and **`2.00×–3.17×`** vs 3× Dense in `HYPOTHETICAL_GPU_SIMULATION`). H12 extends this with **shared-basis `ExactLowRank` `V*X` caching** in `execute_multi_gemm` (`2/2` `shared_vx_hits`, **`14.44×`** faster than 3× Dense at `0.0569 ms` vs `0.8223 ms`), **zero-decompression 2-layer fused MLP** (`execute_fused_mlp`, `ExactLowRank -> SparseCSR`, **`24.28×`** faster than Dense MLP at `0.0306 ms` vs `0.7439 ms`), **adaptive plan-cache drift compaction** (`compact_drifted_plans`), **epilogue-fused `int8_t` requantization** (`8.0×` intermediate activation writeback cut) + 2-layer compressed MLP CTA simulator & experimental CUDA kernel, and a **Full 7-GEMM Transformer Decoder Block Roofline** achieving **24/24 (100.0%)** wins vs `7× Dense` (up to **`4.50×`** on `edge_orin_class`, **`2.90×`** on `datacenter_a100_class`, and **`2.78×`** on `datacenter_h100_class` at `4096×4096, K=1`) in `HYPOTHETICAL_GPU_SIMULATION`. H13 adds a **zero-decompression streaming `CompressedKvCache` & direct integer attention engine** (`include/nse/compressed_kv_cache.h`, `exact_lowrank` `K` + `sparse_csr` `V^T`, `8/8` incremental patches per handle, `16/16` hot cache hits across streamed token appends, **`5.32×`** faster hot CPU attention at `0.0278 ms` vs `0.1478 ms`, 0 bit-exact mismatches), a **1-kernel Flash-Compressed KV Attention CTA simulator** (`0` global KV decompression, `0` global score-matrix HBM writeback, **`5.56×–6.08×`** global read reduction) + experimental CUDA prototype (`fused_compressed_kv_qk_kernel`), and a **Long-Context (`L = 1K..32K`) End-to-End LLM Decode Roofline** achieving **24/24 (100.0%)** KV wins (`2.29×–4.65×`) and **24/24 (100.0%)** End-to-End Layer wins (up to **`4.52×`** Orin, **`3.18×`** A100, **`3.63×`** H100) in `HYPOTHETICAL_GPU_SIMULATION`. See [service-level structured GEMM & H5–H13 validation](docs/storage-structured-gemm.md) and `docs/storage-structured-eval.json`.
