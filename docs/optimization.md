# Exact byte objective (v0.1)

For immutable input X split into P fixed 4096-byte pages (last page may be short), let w be the 200 signed integer weights, and s_i(w) be the actual stored payload bytes returned by encode_page on page i, including raw fallback. The v1 archive cost in bytes is J(w) = 448 + 12*P + sum_i s_i(w). The fixed overhead is independent of weights. The lossless constraint is decode(w, encode(w, X)) = X; the existing integer codec and unchanged archive format enforce the decoding contract. CRC is an error detector, not a mathematical proof or authentication.

`nse pack-opt INPUT OUTPUT [TRAIN_PAGES [TRIALS]]` initializes with the same trained model as `pack`, scores that model on all pages, and evaluates at most 128 deterministic integer perturbations (default 16). It accepts a proposal only if its exact total payload bytes strictly decrease. The first four proposals rescale all current weights by 2/4, 3/4, 5/4, 6/4; subsequent proposals perturb one weight using a fixed unsigned 32-bit PRNG and steps 32, 128, 512 or 1024. All proposed weights are clamped to [-4096,4096]. No floating-point arithmetic is used in search or decoding. Ties retain the incumbent. For each trial, J(w_next) <= J(w_current), since the algorithm retains the previous model whenever the proposal is not strictly better. Induction gives J(w_final) <= J(w_initial). This is a non-regression guarantee relative to `pack` on the same immutable input and training configuration, not a global optimality guarantee. A budget of zero produces exactly the baseline archive. The final payload size is checked against the selected score; this check cannot detect every concurrent source mutation, so immutability is required.

The cost is one full input scan and encoding per candidate, plus training and final encoding. Working memory for scoring is two page buffers and fixed model/search state; the existing archive directory still costs O(P) memory. This is an offline CPU correctness baseline. No CUDA performance, VRAM or latency constraints have been validated. The future constrained problem must optimize model size, index, page size, GPU read/write throughput and memory jointly; the fixed v1 overhead is not a proxy for those variables.

## Verification

Release and Debug ASan/UBSan CTest passed locally; tests exercise empty, tiny, multi-page structured and pseudo-random inputs, exact score accounting, zero-trial byte identity, non-regression, deterministic output, full/partial restore and rejection of out-of-range trial budgets. The synthetic score callback also exercises strict descent. Finite tests do not prove universal codec correctness.

Size-only experiment: AMD EPYC 9V74, GCC 14.2.0, Release, single CPU thread, 131072 bytes per input, training 16 pages, 16 proposals (17 evaluations), synthetic inputs from tools/benchmark.py. CPU clock not measured; no speed claims. All four optimized archives restored byte-identically. Archive sizes include all model and metadata bytes.

| Input | Baseline B | Optimized B | Accepted moves |
|---|---:|---:|---:|
| zeros | 992 | 992 | 0 |
| periodic-8 | 1152 | 992 | 1 |
| repeated-text | 81399 | 67260 | 6 |
| pseudorandom | 131904 | 131904 | 0 |

These are archive-local optimization results, not out-of-sample generalization or competitive compression. See docs/size-results.csv for historical zstd comparison. A comparable page-indexed benchmark on real data, latency and GPU execution is still required.

References: P. Grunwald, A Tutorial Introduction to the Minimum Description Length Principle (https://arxiv.org/abs/math/0406077); G. Deletang et al., Language Modeling Is Compression (https://arxiv.org/abs/2309.10668); J. Duda, Asymmetric Numeral Systems (https://arxiv.org/abs/1311.2540).
