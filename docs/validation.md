# Validation record and next acceptance gates

## Executed in authoring environment

Linux x86_64; AMD EPYC 9V74 (5 visible logical CPUs); GCC 14.2.0; CMake 3.31.6. No GPU or nvcc present. Tests use fixed seeds and single-thread CPU codec. Release and Debug with address/undefined-behavior sanitizers: PASS (one CTest target each; 155 direct page round trips plus archive scenarios). No speed benchmark performed; CPU clock not measured.

Size comparison: four synthetic inputs, each 131072 bytes, default 16 training pages, page size 4096, CPU Release build; complete output file sizes, zstd CLI level 3, fixed pseudo-random seed 2026. See CSV. The random case can expand by 448 + 12 bytes per page. The repeated input cases are intentionally simplistic, not representative of a real workload. No compression-ratio superiority claim.

## H/T/D/C/U: next GPU acceptance gate

- H (hypothesis): for every tested page, fixed model/bytes and the same codec version, CPU and GPU produce identical payload and metadata and GPU decode restores every byte.
- T (test): run `nse_cuda_tests` on the chosen GPU with 137 pages of varied lengths and two data distributions. Add at least 10000 randomized/adversarial pages for the M1 gate; test one-page and batched calls, mixed raw/neural modes, corrupt payloads, distinct models, CPU→GPU and GPU→CPU paths; run Compute Sanitizer memcheck. Record driver, CUDA toolkit, SM, host compiler, ECC, clocks, stream count and batch size. Fixed finite sample count; stop early on first failure.
- D (decision): PASS only if every comparison is bit-identical, all invalid cases are rejected as specified, memcheck reports zero errors, and all required runs execute. FAIL on any reproducible mismatch or memory error. UNCERTAIN if build/run unavailable or tests skipped. Current GPU status: UNCERTAIN.
- C (counterhypotheses): integer/ABI mismatch, compiler or kernel defect, page isolation failure, invalid buffer use, runtime launch failure, or test coverage gap.
- U (uncertainty): no tolerance for byte equality, no floating-point measurement error; finite test coverage cannot certify universal correctness. Performance uncertainty is not estimated until repeated measurements on actual hardware. Separate GPU kernel time, end-to-end time, transfers, index and compaction; report median and spread, hardware clocks and batch sizes.

Next compression gate: compare aggregate stored bytes (including model, headers, directory), random access latency and throughput on representative tensor/text/log and incompressible datasets. Report Zstd and GPU-codec baselines with equivalent block sizes/access guarantees where possible. Use training/test splits for a shared-model generalization claim; do not interpret archive-local training as out-of-sample evidence.
