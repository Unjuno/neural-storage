# Finite architecture and precision search

For candidate j with frozen integer weights w_j, let c_j be its exact stored model-record length including the four-byte record header; s_ij is the existing exact page-score function. Optimize

    J_v3(S) = 48 + 12*P + sum_{j in S} c_j + sum_i min(n_i, min_{j in S} s_ij).

The empty subset uses raw pages. SubsetSearch now accepts per-model costs. The recurrence initializes each subset with its actual model cost, then adds the smallest available payload for each page. Inductively each accumulated subset cost is exact, hence selecting the minimum after all pages is globally optimal within this fixed bank. No claim of global optimality over all networks.

Simultaneously compute the same-bank dense v2 objective with cost 400 per model. Scores are computed once and reused for both objectives. Choose v3 only when its minimum is strictly smaller, otherwise choose v2. This proves non-regression versus the same-bank dense v2 optimum and ordinary pack using identical immutable input/training settings, because the latter global model is in the bank. It does NOT guarantee improvement versus pack-opt or pack-multi with their different candidate banks. Fixed page size, fixed 25-feature affine model and existing decoder remain unchanged.

## Candidate generation

For nonempty input, at most eight candidates and at most floor(score_budget / input_bytes); reject if baseline cannot fit. Empty input has zero candidates. Candidate sequence (prefix of length K):
0. Full global trained model, same as ordinary pack.
1. Global rounded to multiples of 64, signed INT8 representable.
2. Global short-context mask: retain bias, previous byte, current-byte prefix; zero connections to older bytes.
3. Short-context model rounded as above.
4/6. Independently trained full models on up to two contiguous regions, partitioned according to K, using the last train_pages in each region.
5/7. Quantized short-context variant of the preceding regional model.

Quantization uses nearest integer multiples (ties away from zero), clamped to signed INT8 before multiplying by 64. Decoding always uses exactly the same reconstructed weights, so lossy model quantization does not imply lossy data. This is finite feature-connectivity and weight precision search, not arbitrary depth/width NAS or a sparse execution kernel. Costs exclude training, subset arithmetic and final encoding from the score budget. Candidate banks for different K need not be nested.

## Validation

CTest includes exact record round trips (all four wire encodings, int16 endpoints, sparse masks, random models and quantized models); malformed records; 144 independently brute-forced weighted subset problems; v1/v2/v3 archive restoration, exact byte cost, same-bank dense fallback, budgets, deterministic bytes, ranges and bad record headers with recomputed CRC. Verbose CI logs report complete file sizes on six deterministic synthetic inputs. These are size-only tests, not representative throughput or compression measurements; runner CPU clocks not measured. CUDA implementation is unchanged and remains unverified. No GPU job launched.

H: selected archive cost equals the smaller of the two exact finite-bank objectives, and the decoder reconstructs every input byte.
T: Release and ASan/UBSan CTest, fixed seeds, reject invalid records even with valid CRC. Stop on any mismatch. Compare actual file size, model-bank bytes, v1/v2, and same-bank dense alternative; no timing interpretation.
D: PASS only for exact byte/solver agreement and all invalid-input rejections. GPU and runtime resource constraints remain UNCERTAIN.
C: finite candidate quality can limit compression; compact disk models expand at runtime; per-page overhead and candidate search work may dominate.
U: byte comparisons have zero tolerance, but finite tests do not prove universal correctness. Real datasets and repeated device benchmarks remain necessary.

Research context: minimum description length (https://arxiv.org/abs/math/0406077), integer model quantization and finite architecture search. The implementation is independent of the GPU OS.
