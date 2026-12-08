# GPU resident packed ownership and matvec benchmark (M2b)

The primary objective is compressed GPU execution, not another archive format. This change uses existing v1-v5 wire data and M2a's packed matvec. It introduces an explicit array-budget planner, a synchronous device allocation/upload owner, and an executable benchmark. It is not a VRAM suballocator/pool, asynchronous NVMe I/O, or a production runtime. No GPU OS changes.

## Exact requested-array accounting

| Symbol | Meaning | Unit | Definition/domain/type |
|---|---|---|---|
| m,n | rows, columns | count | positive uint32 integer scalars |
| N | logical matrix bytes | B | m*n, row-major signed INT8 bytes |
| P | pages | count | ceil(N/4096), integer |
| K | stored models | count | 0..8 integer |
| Q | packed payload length | B | integer 0..N |
| R | packed resident arrays | B | Q+24*P+401*K |
| C | common vector and output arrays | B | n+8*m |
| F | fused path arrays | B | R+C+m |
| E | expand-then-dense peak arrays | B | R+C+N+P |
| D | resident dense arrays | B | N+C |
| B_max | explicit allocation budget | B | nonnegative uint64 |

All sizes are byte counts (B is an information unit, not an SI base unit). Descriptor size is 24 B (checked ABI), weights 400 B/model and types 1 B/model. The row status is m bytes and page status P bytes. Counts are dimensionless. Integer addition is checked; per-array addressability and shape constraints are checked. F<=B_max permits the requested fused arrays; E<=B_max permits the benchmark's expanded setup. Actual cudaMalloc may still fail because of available memory, allocator overhead, context, other allocations or fragmentation. Kernel shared memory, registers/local memory, stream/event resources, host memory and runtime overhead are not included; do not call this total VRAM or a measured peak. The planner intentionally rejects arithmetic overflow rather than saturating.

The benchmark allocates common vector/output first; in the fused scope it allocates packed arrays plus row status, then frees them. In the expanded scope it allocates dense, packed and page-status arrays, validates before consuming, and releases packed and page-status arrays before resident-dense measurement. Thus the sums describe all explicitly requested live device-global arrays in each phase, under successful allocation and no unrelated allocations. No dense buffer is allocated when the expanded setup exceeds the budget. No speed-based route choice yet.

Example (the prior measured v5 coordinate ramp, 16x4096, payload 0, one model): R=785 B, C=4224 B, F=5025 B, E=70561 B, D=69760 B. The 8 KiB budget permits only fused in this example. These are calculated allocation requests, NOT measured GPU memory or speed.

## Ownership and API

`plan-matvec ARCHIVE ROWS COLS [MAX_DEVICE_BYTES]` works in the CPU executable and reports the costs/fit flags without staging plaintext or creating a CUDA context. It parses the existing archive directory in host memory. `plan_upload` additionally checks the canonical packed buffer partition, descriptor bounds, bank type and shape before device allocation; it does not verify plaintext CRC. `DevicePackedMatrix` owns four arrays and uploads them synchronously; zero payload needs no allocation. It is noncopyable/nonmovable, cleans successfully created members on constructor exceptions, and returns a nonowning device view. Host staging can be released after upload. DeviceArray and owner require the same CUDA device to remain current throughout their lifetimes; view checks ordinal, destructors do not switch devices or report cudaFree errors. Synchronize all work using buffers before releasing or copying them. No hidden fallback, direct DMA, pooled allocations or stream-ordered ownership.

## Reproducible CUDA benchmark

    cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNSE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<actual_SM>
    cmake --build build-cuda --parallel
    ctest --test-dir build-cuda --output-on-failure
    compute-sanitizer --tool memcheck ./build-cuda/nse_compute_cuda_tests
    compute-sanitizer --tool synccheck ./build-cuda/nse_compute_cuda_tests
    ./build-cuda/nse_gpu_bench matrix.nse 16 4096 20 3 8192

Replace actual_SM with the target GPU architecture. The benchmark expects an immutable archive whose original bytes match the shape, scale=1 and zero-point=0 signed int8 interpretation, exact int64 output. It validates every result against the existing packed CPU oracle (which is separately checked against a dense integer oracle in unit tests); a failed status or mismatch terminates with nonzero exit. Fixed input-vector RNG seed, one stream, 128-thread blocks, one matrix-vector operation per sample. Reports GPU name, SM, driver/runtime, nominal core clock (not actual sampled clock), shape and counts; no throughput claim based on nominal clock. For actual clocks, thermal state and HBM counters use separate device profiling.

CUDA events report median/min/max device-span milliseconds after warmups. The expanded path includes a synchronization and host page-status check before dense compute; its event span can include host idle time. Host-checked wall time also includes final result/status copies and CPU comparison. Fused and expanded paths check CRC on every operation, while resident dense reuses already verified plaintext and does not recheck CRC. This difference is intentional and must be included in interpretation. The dense kernel is a reference baseline, not cuBLAS/Tensor Core throughput. Initial allocation, host archive parsing, staging and upload are outside resident-operation timings; stage and packed allocation/upload are separately reported once, not claimed as latency distributions. No direct SSD I/O measurement. If expanded setup exceeds budget, skip both expanded and dense (dense preparation in this program uses unpack); the fused result remains verified against CPU. Do not interpret a skipped baseline as a win.

H: explicitly requested arrays fit the chosen budget, fused output equals exact dense semantics without a full matrix allocation, and for some compressible workloads fused latency can beat expanded latency.
T: CPU plan tests (1000 fixed-seed arithmetic cases, shape, overflow, malformed layout, exact fixture counts); CUDA ownership tests with mixed and zero-payload banks, host staging release, budget rejection, all three paths and status checks; device memcheck/synccheck; benchmark fixed warmups/repetitions on diverse matrix shapes, synthetic/real inputs and codec mixes, including cases with little compression. Stop on mismatch; report all samples and skipped cases.
D: correctness PASS iff exact result/status checks and required tests pass; performance PASS only for measured median and spread on the declared GPU/baseline, otherwise UNCERTAIN. No GPU test or speed benchmark is claimed until executed.
C: metadata expansion, serial entropy/patch decoding, repeated page decode, small CTA count, CRC overhead, bandwidth contention and allocation failure may dominate. A smaller packed array does not imply faster compute.
U: integer comparisons have zero tolerance; finite tests do not establish universal correctness. Repeated timings report spread, not calibrated metrological uncertainty. GPU hardware/driver/clocks, cache state and workload distributions remain sources of uncertainty.

Next step after GPU correctness: measure transfer/compute bottlenecks, build a compact resident page index/arena and cooperative tile scheduler before optimizing GEMM or asynchronous storage I/O.
