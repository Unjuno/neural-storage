# Computational storage M2a: packed signed-int8 matvec

NSE's target is a GPU-oriented memory/storage representation for compute, not a CPU file compressor. Existing v1-v5 codecs are reference representations. GPU OS remains a separate repository and is not a dependency. This milestone adds a device-resident API; it does not implement NVMe DMA, GPU-initiated I/O, GPU allocation, model training on GPU, arbitrary GEMM or a filesystem.

## Representation and contract

Treat the archive plaintext as a row-major matrix of signed two's-complement int8 bytes, with positive uint32 rows and columns supplied externally. The input vector uses the same byte interpretation (scale=1, zero-point=0, no quantization or floating point conversion). Output is exact signed int64 dot products. The maximum magnitude is 16384*UINT32_MAX < 2^63; partial sums obey the same bound. No overflow or numerical tolerance is necessary. For arbitrary float matrices this API is not applicable.

ArchiveReader::packed_matrix() copies the contiguous payload without decoding it, reconstructs the existing model bank and exports 24-byte relative-offset descriptors (size, selector, CRC and reserved zero) in logical page order. It supports the existing v1-v5 readers. No matrix shape is serialized. PackedMatrix owns host staging arrays; PackedView is a nonowning ABI struct (same header/compiler ABI on host/device, explicit 64-bit offset and static_assert for the descriptor size), not a wire format. Upload arrays separately, then construct the view with device pointers. All allocation sizes and array lifetimes are the caller's responsibility. Archive input must remain immutable. CRCs are checked at tile consumption, not during payload staging. Decoder checks lengths, selector/type, offsets and CRC; the device view does not authenticate offsets or protect against forged metadata with valid CRCs. Do not accept untrusted device pointers.

Three asynchronous CUDA APIs in compute_cuda.h:
- matvec_dense_cuda: dense baseline, one row/block.
- unpack_packed_cuda then matvec_dense_cuda: materialized baseline, requires logical_bytes global output buffer plus page status.
- matvec_packed_cuda: fused, no dense global matrix buffer; one 4 KiB shared plaintext tile per active CTA plus 128 int64 reduction slots, descriptor and flag. A CTA walks pages intersecting one row, verifies each page before accumulating dot products, and emits one int64 result. A row spanning multiple pages sums all of its segments. Rows sharing a page may decode it repeatedly; this is a correctness baseline, not optimized GEMM. Raw and zero-residual coordinate tiles are reconstructed cooperatively; causal rANS and nonempty coordinate residuals decode on lane zero. Grid-stride CTA loops cover large row/page counts. A block-wide synchronization separates the shared descriptor flag read from lane zero's serial decode status write; all lanes take the same error exit. A failed page marks every consuming row invalid; row output becomes zero, and the caller must discard the whole result if any row failed. For unpack, never launch a consumer until all page statuses and CUDA completion are checked. No CPU fallback or implicit transfer. Buffers must be disjoint and live until the supplied stream completes.

## Cost model and proof

| Symbol | Meaning | Unit | Domain/type |
|---|---|---|---|
| m,n | matrix rows and columns | count | positive uint32 scalars |
| A | signed integer matrix | dimensionless | m by n, elements -128..127 |
| x | input vector | dimensionless | length n, elements -128..127 |
| y | exact result | dimensionless | length m, signed int64 |
| P | logical pages | count | ceil(m*n/4096), nonnegative integer |
| Q | packed payload bytes | B | 0..m*n |
| K | selected models | count | 0..8 |
| M | explicitly owned packed arrays | B | Q+24*P+401*K |

Each row's logical byte interval is partitioned by its intersecting page boundaries. For a valid tile, the existing lossless decoder reconstructs the same signed bytes as A, and the CRC is checked. Each thread handles a disjoint residue class of columns in that tile; summing all thread accumulators covers every column exactly once. Integer addition is associative within the established range. Therefore the block reduction yields y_i = sum_j A_ij*x_j, exactly the dense integer oracle. This is an algorithm-level argument under codec and buffer contracts, not a formal verification of CUDA execution. All summands in M are bytes (B is not an SI base unit). The model bank expands to 400 bytes/model plus type. The compact disk directory expands to 24 bytes/page; this is deliberately not a claim of compressed resident metadata. Input vector n bytes, output 8*m bytes, row status m bytes, shared memory per CTA, context/allocator overhead and upload staging are separate. Fused path avoids the m*n-byte dense matrix allocation used by expand-then-matvec, but M may exceed dense storage on incompressible input. No bandwidth savings or speedup are guaranteed; repeated tile decoding and CTA occupancy can dominate.

## Validation gate

H: device-resident packed fusion produces exactly the same int64 vector as dense and expand-then-dense, without allocating a full dense matrix in the fused API.
T: CPU tests: mixed raw/rANS/coordinate zero/list/bitmap fixture, rows crossing page boundaries, invalid CRC/offset/type/size/selector, empty payload, int64 overflow boundary vs int32, actual archive staging v1/v4/v5. GPU test uses the same independent dense oracle, checks all three device paths, page/row status and error paths. CMake -DNSE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<actual SM>; ctest --test-dir build-cuda --output-on-failure; compute-sanitizer --tool memcheck ./build-cuda/nse_compute_cuda_tests. Extend randomized device tests before M1 exit.
D: CPU PASS only for exact equality and error rejection; GPU PASS only for actual compilation, successful runs and sanitizer checks. Skip/unavailable is UNCERTAIN. No speedup claim.
C: serial entropy decoder, row overlap, packed metadata expansion, small row count and CRC cost can defeat performance hypotheses.
U: byte/int64 equality has zero tolerance; finite tests are not a proof for all device/driver combinations. No GPU or performance measurements have been made in this change.

For the next performance gate, benchmark resident dense vs resident packed fusion vs expand-then-dense using CUDA events on the same stream (with equivalent validity checks or report their overhead separately), warmups, repeated runs and synchronization. Also measure cold file-to-device latency separately. Record GPU model, SM, driver/toolkit, clocks, matrix shapes, codec mix, actual peak allocations, and median/dispersion. Compare against appropriate cuBLAS or optimized integer baselines with equivalent arithmetic semantics. The prototype is not a Tensor Core kernel.
