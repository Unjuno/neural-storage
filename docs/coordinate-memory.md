# Coordinate neural memory: direct reconstruction + lossless residual

Unlike a causal probability model, the coordinate model predicts a byte directly from its absolute logical address. Its 8 threshold heads use a bias and 24 low-address-bit features. The CPU trainer accumulates signed correlations for each head and feature; selects the maximum absolute correlation, lowest index on ties; stores sign as the only nonzero weight for that head (all zero if all correlations zero). This exactly minimizes *bit* prediction errors in the one-signed-feature hypothesis class because errors = (observations - signed correlation)/2. It does not directly minimize residual byte count; the storage selector evaluates actual residual bytes. This is a sparse learned affine threshold network; no claims of nonlinear hidden-layer INR, broad semantic memory or unlimited capacity.

For immutable X, predict Y=f_theta(address), and R=X XOR Y. Decode computes Y XOR R=X by associativity and self-inverse XOR. Store only nonzero residuals using either index/value triples or a bitmap and residual bytes. If e mismatching bytes occur in a page of n bytes, the exact candidate size is 0 for e=0, otherwise min(n, 1+3*e, 1+ceil(n/8)+e). A result equal to n is raw fallback. Both model records and data are lossless, even when the learned model is a poor predictor. CRC verifies restoration; CRC alone is not proof of absence of corruption.

## Joint model/codec choice

Command: pack-memory INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]].

K <= 8 candidates total; score budget includes N*K charged input bytes; reject a nonempty input if not even one candidate fits. First ceil(K/2) candidates are entropy models from the architecture search prefix, last floor(K/2) are coordinate models. First coordinate model trains on up to train_pages leading pages; subsequent models train on up to train_pages ending pages of disjoint contiguous regions, as in earlier multi-model training (empty regions train zero weights). Candidate 0 is the ordinary entropy model. Default K=8 and train_pages=16. Training, final output and subset arithmetic are outside the score budget.

Evaluate v2 dense and v3 compact subset costs restricted to entropy candidates, and v4 typed-record costs on the full mixed bank (model record bytes plus one type byte per selected model). Score each candidate/page once, allow zero-byte coordinate scores, and accumulate exact subset minima. Choose strictly smaller v3 over v2, then strictly smaller v4 over the entropy optimum; ties retain older format. Thus exact finite-bank optimum across three wire choices, with J=48+12*P+selected model bytes+sum of actual page payloads. No regression versus the entropy-only optimum on the same bank or ordinary pack under immutable input/same training. At K=8 entropy alternative equals pack-arch with K=4, not necessarily pack-arch with K=8. No guarantee relative to different candidate banks, pack-opt or standard compressors. Candidate search is limited and score-only execution is CPU; CUDA backend is unchanged (coordinate arithmetic is host/device compatible source, not an integrated GPU kernel). Runtime memory expands records to dense int16 weights.

## Validation protocol

H: fixed candidate-bank objective equals actual serialized bytes; all pages restore exactly even if predictions are wrong; zero-length residuals still verify CRC.
T: Release and Debug ASan/UBSan CTest. Exercise learned address ramp, all residual encodings, random signed models, malformed residual positions/order, bitmap padding, bad record types with recomputed CRC, bad page CRC with recomputed directory/header CRC, truncation, full and cross-page reads, budgets and deterministic archives. Compare v1/v2/v3 entropy fallback and v4 complete sizes on six fixed synthetic inputs.
D: PASS only with exact agreement, required cases and clean sanitizers; GPU status remains UNCERTAIN without actual device testing.
C: periodic 24-bit feature limitation, one-feature head restriction, large residuals, per-page index overhead, training selection bias and slow CPU evaluation.
U: byte equality has no tolerance; finite tests are not universal correctness proof. No throughput, real dataset superiority, power-loss safety or GPU performance claim.

The INR concept is related to COIN (https://arxiv.org/abs/2103.03123); unlike that lossy image method, this reference stores exact XOR residuals and uses a deterministic integer threshold model. This is independent research code, not a reproduction of that paper.
