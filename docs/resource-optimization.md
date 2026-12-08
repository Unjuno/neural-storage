# Resource-bounded exact model scoring (NSE v1)

## Problem and guarantees

For immutable input of N bytes split into P pages, minimize J(w) = 448 + 12*P + sum_i score_page(w, page_i), subject to lossless decoding and an explicit scoring-work budget B. Every candidate has the same 400-byte model representation and uses the existing v1 coder. This release does not optimize page size, architecture, latency or total runtime memory.

For requested t <= 128 proposals, when N > 0, require B >= N and execute q = min(t, floor(B/N)-1) proposals. The baseline counts as one evaluation; the charged work W = N*(q+1) <= B. For empty input, q=t, W=0. Division precedes multiplication to avoid overflow. The initial candidate is the ordinary trained model; accept strictly lower actual payload bytes only. Thus J never increases with accepted steps. This is a bounded local search, not a global optimum. The work charge counts input bytes per whole-input score, even if the coder exits early; it is not a time, energy or FLOP limit. Training, final encoding, disk I/O, file metadata, directory allocation and OS memory are outside this work budget. An infeasible baseline is rejected before output creation.

The templated rANS payload routine shares all probability, integer state, renormalization and raw-fallback branches between writing and score-only paths. Its compile-time flag controls only payload writes and final compaction. The score-only version needs no payload buffer or CRC; both return the same stored length for every valid immutable page under the codec contract. The writing wrapper still produces the same CRC and mode. No archive-format change.

## Device buffer budget

For K candidate models (1..129), and a resident batch of p pages, the explicitly allocated scoring buffers total

    M = K*(400+8) + 4 + p*(4096+4) bytes.

This includes weights, 64-bit totals, one invalid flag, fixed input slots and lengths. No global scratch payload is required. `plan_score_batch(K, requested_pages, budget)` returns the largest feasible batch not exceeding requested_pages, or rejects if even the fixed state / one required page cannot fit. It accounts for explicit buffer sizes only, not CUDA context, allocation granularity, kernel registers, shared memory (512 bytes per block), scheduling or other allocations. The caller allocates the buffers and sums separate batch totals; budget planning alone does not reserve VRAM.

`score_cuda` assigns one model/page pair to each thread, reduces up to 128 page scores in a block, then atomically adds the block sum to its model's 64-bit total. Device arrays are disjoint and remain valid for the stream lifetime. The function zeroes totals and the invalid flag each call. A nonzero invalid flag invalidates every score; the caller must synchronize and check both the CUDA completion status and the flag. Maximum block sum is 524288; the total is at most (2^32-1)*4096, below 2^64. CUDA build, execution, performance and actual GPU memory use are not yet verified. The CPU CLI remains the search orchestrator; the batched CUDA primitive is not wired into that CLI. Do not infer a GPU acceleration factor.

## Example

    ./build/nse pack-opt input.bin output.nse 16 16 524288
    ./build/nse verify output.nse

For 131072-byte input and budget 524288 bytes, this permits four whole-input evaluations (baseline + three proposals). Without the budget, the default permits 17 evaluations if representable. Existing `pack` / `pack-opt` calls remain compatible; the last CLI argument is optional.

## Validation record

CPU: AMD EPYC 9V74, GCC 14.2.0, Linux x86_64, single-threaded codec, Release and Debug ASan/UBSan. CPU clock not measured, no throughput claims. CTest passes. All 155 page tests check score against actual encode size, including arbitrary signed int16 models. Budget tests cover zero input, infeasible baseline, rounding, full budget, maximum integer arithmetic, exact baseline/trial equivalence, restore and output absence on rejection. Buffer planner tests cover exact fit, short/empty batch, infeasible budget, invalid model counts and maximum page count.

Compared with commit 61391cd's CPU implementation, seven synthetic inputs (empty, 5-byte, 128 KiB zeros, periodic, repeated text, pseudorandom, and 8197-byte nonaligned) produced byte-identical archives in both `pack` and `pack-opt` (14/14), and the new decoder restored each old archive. Training=16 pages, proposals=16, same fixed synthetic data and seeds as previous benchmark (nonaligned input cycles 0..12). For repeated text of 131072 B: ordinary archive 81399 B; budgeted archive 68518 B with 4 evaluations/524288 charged bytes; unrestricted 16-proposal archive 67260 B with 17 evaluations/2228224 charged bytes. Includes all archive overhead. No claim of competitive compression or representative dataset performance.

H: exact CPU/GPU candidate totals must match actual serialized payload bytes for each model; work and explicitly owned device buffer budgets must never be exceeded under their definitions.
T: CPU tests above; on a supported GPU build CUDA tests, exercise 3 models x 137 pages, empty batches, invalid lengths/model counts, then extend to >=10000 varied pages and use Compute Sanitizer memcheck. Check GPU-produced archives with CPU decode, use actual GPU/driver/toolkit/SM and measured allocations. Stop on first mismatch; record commands and results.
D: CPU PASS on tests and byte identity; GPU PASS requires actual successful build/run, exact totals and no memory errors; FAIL for mismatch, UNCERTAIN if unavailable/skipped. GPU Control repository connection and experiment admission were unavailable during this iteration.
C: possible remaining failures include compiler differences, invalid buffer ownership, resource accounting outside explicit allocations, or GPU runtime failure.
U: exact byte comparisons have no numeric tolerance; finite tests cannot certify all inputs. Real time and memory overhead require measurement. No GPU run was launched.
