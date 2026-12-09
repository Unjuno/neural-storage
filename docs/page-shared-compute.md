# Page-centric fused matvec (M2d)

GPU-native compressed execution needs to avoid reconstructing the same page for each row. The old row-owned kernel decodes every page intersecting each row. The new CUDA path uses one page-owned CTA (128 threads, four 32-lane warps), one shared 4 KiB plaintext tile, and a second kernel to collect row partial sums. It retains all codec and CRC semantics. A valid page is reconstructed once per operation, not once per row. CPU functional simulation mirrors the two phases, including scratch indexing. No new archive format; no GPU OS changes.

## Variables and invariant

| Symbol | Meaning | Unit | Definition/domain/type |
|---|---|---|---|
| m,n | matrix shape | count | positive uint32 integers |
| N | logical bytes | B | m*n, signed int8 row-major |
| P | page count | count | ceil(N/4096) |
| r,p | row and page indices | count | 0..m-1, 0..P-1 |
| I_r | row interval | B offsets | [r*n,(r+1)*n) |
| J_p | page interval | B offsets | [4096*p,min(N,4096*(p+1))) |
| V | number of nonempty intersections | count | at most m+P-1 |
| h(r,p) | scratch index | count | r+p for nonempty intersections |
| F | previous fused explicit arrays | B | from plan_matvec |
| F_shared | page-shared explicit arrays | B | F+8*(m+P-1)+P |

Proof: order nonempty intersections by their first byte. Each intersection ends at a row boundary, page boundary, or both. The next intersection increments r or p or both; hence r+p strictly increases. At the first intersection it is zero; at the last it is m+P-2. Thus h is injective in m+P-1 slots (holes at simultaneous boundaries). No atomic additions are required; the producer writes each occupied slot once, and the collector reads only occupied slots after the same-stream kernel boundary. Invalid pages set page status zero and do not need to initialize their scratch slots; collection tests status before reading. Invalid rows return zero and status zero. The caller discards the entire output if any row invalid. Each row's intervals partition its columns exactly; each warp reduces disjoint lanes for each segment. The row sum equals the dense sum by integer associativity. For signed int8, all partial sums and row sums have magnitude <=16384*n < 2^63, so no rounding or signed overflow. Units in F_shared are all bytes, including 8 B per partial and one status byte/page. No global dense matrix is allocated, but there is an extra scratch array.

API: plan_page_shared and matvec_page_shared_cpu in page_compute.h; matvec_page_shared_cuda in compute_cuda.h. The CUDA call accepts disjoint caller-owned partial/status arrays and element capacities; no scratch initialization needed. Both launches are asynchronous on the caller's stream. Check launch/completion and all row statuses. Same device, ABI, signed int8 scale=1, zero-point=0, int64 result and immutable view contracts as M2a. Shared tile, registers, CUDA/allocator overhead, host staging and actual VRAM are not counted by F_shared. Warp size 32 and shuffle support required. Serial CRC, rANS and nonzero residual code paths remain unchanged. This is not Tensor Core GEMM, a device-side allocator or direct storage I/O. CUDA source remains uncompiled/unexecuted in this iteration.

## Simulation extension

Existing nse_sim_matvec CSV appends nine page_shared fields (old columns retained). Uses same hypothetical slot/rate profiles. Page service: existing codec+CRC+tile time, plus one wave for each group of up to four row intersections; wave cost = longest segment bytes * 4 / MAC_rate + row_overhead. All four warps have equal modeled shares of the effective slot rate. Collection groups up to 128 rows per CTA; cost = maximum intersections per row in the group * 128 / MAC_rate + row_overhead, using the scalar MAC-rate share as a proxy for add rate. Traffic includes one page descriptor, payload and model/type fetch per page, n*m vector reads, 8*V partial writes, P status writes, then 8*V partial reads, V status reads and 9*m output/status writes. Two separate idealized schedule/transfer scenarios add the two kernel estimates. This is not measured HBM traffic, CUDA emulation, or a hardware timing bound. Real warp issue, occupancy, caching, transaction sizes, launch overhead, stream behavior and host validation are not modeled. Rates are not calibrated. Compare both favorable and unfavorable shapes and profiles.

Reproduce with the CPU build:
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel
    ctest --test-dir build --output-on-failure
    ./build/nse_sim_matvec --demo --profile reference
    ./build/nse_sim_matvec --demo --profile improved

For uniform 65536x256 matrix, 4096 pages: original row path makes 65536 full page visits, new path 4096. Decoded byte volume falls from 268435456 to 16777216. With zero residual and one model, explicit arrays are 688785 B row path vs 1249929 B page path (557048 B partial scratch +4096 B page status), vs 17301760 B resident dense. With the previous improved hypothetical rates, independently calculate page CTA schedule (32 waves across slots, 1284 ns per page) and collect CTA schedule (4 waves, 204 ns per CTA); idealized overlap estimate is 6000+41088+1179.648 = 48267.648 ns. This is a model result, not a speedup guarantee. The extra two-phase launch and scratch cost can outweigh reuse when rows already align to pages.

## Validation
H: exact dot products, per-row failure semantics, one page reconstruction and unique scratch slots; page-centric may improve hypothetical latency for narrow rows.
T: CPU all codecs, 100 seeded random raw shapes, mixed nonaligned and narrow rows, int64 boundary, every mixed-page CRC failure, independent uniform schedule. CUDA tests extend exact dense/CPU parity, scratch capacity rejection and corrupted-page parity; actual CUDA compilation/run and memcheck/synccheck required to certify device behavior.
D: CPU PASS only on exact results and counts; CUDA UNCERTAIN until execution; timing predictions UNCERTAIN until calibrated. C: extra workspace, extra launch, serialization and CRC can dominate; no universal speed or capacity superiority. U: no numeric tolerance for integer results, no statistical timing uncertainty for uncalibrated assumptions. GPU clocks not used. 
