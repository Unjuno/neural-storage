# Exact model-bank selection

Given P independent pages, K candidate integer models (0..8), raw page lengths n_i and actual coded lengths s_ij (with raw fallback), select a subset S of the candidates. Minimize

    J(S) = 48 + 12*P + 400*|S| + sum_i min(n_i, min_{j in S} s_ij).

The empty subset is raw-only. For a fixed S, the page choice minimizing storage is independent: choose the shortest payload; ties prefer raw, then the first stored model. Each bank model costs 400 bytes; the selector reuses the directory mode field and adds no bytes. This is a finite facility-location problem, equivalent to binary activation and assignment with a mandatory raw option. Exhaustive subset enumeration is exact for the *given candidate bank*, not a global optimum over all possible learned weights, architectures or page sizes.

Candidate 0 is identical to ordinary v1 pack training on the first train_pages. The other candidates train separately on the last train_pages of disjoint contiguous equal-sized (up to one page) segments. K is at most the requested candidate count, 8, P+1, and floor(max_score_bytes/N) for nonempty N. Reject if the budget cannot cover candidate 0; empty input uses zero candidates. Thus all-candidate score work N*K is budgeted. It excludes training, subset arithmetic, final encoding, I/O and OS resources. Default K request is 4, training pages 16. No actual runtime/latency bound or GPU VRAM bound is claimed.

For each page, compute its K exact scores once. Compute minimum scores for all subsets using the recurrence min_score[0]=n_i and min_score[mask+2^j]=min(min_score[mask],s_ij) for mask<2^j. Accumulate all subset costs, initialized with 400*popcount(mask). Select minimum total; tie-break by fewer models, then smaller mask. Cost accumulator and scratch are bounded by 256 entries each, plus the candidate bank and two page buffers. Runtime is O(P*(K*C + 2^K)) where C is one page scoring cost, plus training/final encoding; directory storage remains O(P). Since the singleton global baseline is feasible, the selected v2 size is no greater than ordinary v1 pack with identical immutable input and train_pages. The zero-model option can eliminate the 400-byte overhead when no model pays for itself. This guarantee does not extend to v1 pack-opt or competing codecs. Candidate pools for different K need not be nested; no monotonic improvement with K is promised.

The final output size must exactly match the chosen objective. Model bank is serialized once; every page independently uses its best selected model or raw. The decoder restores bytes with the same v1 integer rANS and CRC. v1 pack/pack-opt still write v1; updated read/unpack/verify/info read both versions. Old binaries cannot read v2.

## Validation protocol

CPU CTest adds 144 seeded finite-bank instances checked against independently computed brute-force scores/winners; explicit two-specialist and equal-cost/raw cases; budget and invalid-input boundaries. Archive tests include empty, tiny, partial-last-page, heterogeneous and random inputs, exact objective accounting, baseline comparison, v1/v2 reads, partial range, deterministic output, invalid selector with recomputed CRC, bank/header/payload corruption and truncation. Synthetic results do not establish competitive compression or representative throughput.

H: for fixed candidate scores, selected mask minimizes actual archive bytes and restoration is exact.
T: run Release and Debug ASan/UBSan tests; record sizes, all candidate counts, model counts, and restore results. Compare real corpora with indexed baselines next.
D: PASS only if all exact comparisons and corruption/budget tests pass; FAIL on mismatch; UNCERTAIN on unavailable build. GPU status remains unverified.
C: candidate training may be poor despite exact subset solution; scoring may be expensive; archive overhead and nonrepresentative data can undermine benefit.
U: byte equality has no numeric tolerance; finite tests are not universal proof. No throughput or GPU execution measurements.

Research context: MDL (https://arxiv.org/abs/math/0406077), learned compression (https://arxiv.org/abs/2309.10668). This is an independent finite-bank implementation.
