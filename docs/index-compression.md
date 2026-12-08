# Compact directory selection

`pack-index INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]]` first makes exactly the same finite-bank and per-page choices as `pack-memory` with the same arguments. It then prices a v5 representation of those same choices. The entire v5 file must be strictly smaller to be selected; otherwise the output is byte-for-byte the legacy result. Existing packing commands keep their existing wire formats and choices.

## Variables and assumptions

| Symbol | Meaning | Unit | Definition and domain | Type |
|---|---|---|---|---|
| P | Logical page count | 1, dimensionless count | Nonnegative integer; v5 considered only up to 1,048,576 | Integer scalar |
| Q | Total page payload | B, information size; not an SI base unit | Sum of the frozen per-page payload lengths; nonnegative integer | Integer scalar |
| M_old | Legacy model-bank length | B | Exact selected v2, v3 or v4 bank length | Integer scalar |
| M_5 | Typed v5 model-bank length | B | Exact same models serialized as v4 typed records; at most 3240 | Integer scalar |
| D | Encoded v5 directory length | B | Sum of the chosen descriptor and CRC column lengths; at most seven bytes per page | Integer scalar |
| A_old | Legacy archive length | B | Exact same-parameter `pack-memory` result | Integer scalar |
| A_5 | Candidate v5 archive length | B | Header plus typed bank, encoded directory and unchanged payload | Integer scalar |
| A_out | Selected output length | B | Actual file size checked after writing | Integer scalar |

The argument assumes immutable input across all passes, successful I/O, the specified integer ranges, and correct existing model-record and page-codec implementations. CRC equality alone is not a proof of input immutability. It is a format/selection argument, not a machine-checked proof of the whole C++ program.

## Complete byte accounting and non-regression

The legacy format has a 48-byte header and a 12-byte directory entry per page, so

\[
A_{old}=48\,\mathrm{B}+M_{old}+(12\,\mathrm{B})P+Q.
\]

V5 has a 64-byte header, explicitly typed models and the compact directory, so

\[
A_5=64\,\mathrm{B}+M_5+D+Q.
\]

Every summand is a byte count; page count is dimensionless. Thus both expressions have unit B. Typed-bank overhead is included even when the legacy result used untyped v2/v3 records. Payload lengths and selectors are frozen before the comparison, so both alternatives contain the same payload bytes.

For inputs within the v5 page limit, the writer selects v5 exactly when its complete length is strictly smaller, otherwise it keeps the legacy representation. Therefore

\[
A_{out}=\min(A_{old},A_5)\le A_{old}.
\]

This follows in both exhaustive cases: when the v5 candidate is smaller its value is the minimum; otherwise the legacy value is the minimum. Equality selects legacy without altering its bytes. Above the v5 page limit only legacy is eligible, and the output equals the legacy length, preserving the same inequality. The final stream position is checked against the selected length before the output is accepted.

This does not prove global v5 optimality: another model subset or page assignment could produce more compressible metadata even with a larger payload. Joint index/model optimization is deferred. The guarantee compares the same candidate bank, training and budget; it does not compare different configurations or standard compressors.

## Lossless directory argument

1. Each payload length fits unsigned 16 bits and each model selector fits unsigned 8 bits. Serializing and then reading those little-endian fields preserves their integer values. Every CRC uses all 32 bits without truncation.
2. A literal column emits one complete value per page, in order. Decoding reads those same widths and produces exactly the same sequence.
3. A run column partitions that sequence into maximal adjacent equal ranges. Its positive count is serialized exactly in unsigned LEB128. The decoder reconstructs that count, bounds it by the remaining pages and repeats the stored value that many times. Consequently each range reconstructs its original values and length. Concatenating the reconstructed ranges restores the full column, with neither omission nor addition.
4. Both reconstructed columns contain exactly the page count. Pairing entries at the same ordinal restores each original payload length, selector and CRC. Exact input consumption rejects extra encoded data.
5. The bank decodes to the same integer models, and page payloads are unchanged. Reusing the v4 page decoders therefore produces the same plaintext under their existing correctness assumptions. The retained CRC is still checked, including for zero-byte residuals.

ERROR CHECK: the extra 16 header bytes and type-byte/model-record differences are included; empty and tiny files can retain legacy; no floating-point rounding enters this change; CRC preservation is distinguished from authentication. The executable tests separately compare serialized bytes, decoded entries and restored plaintext.

## Resource accounting and validation

Candidate scoring uses the existing `MAX_SCORE_BYTES` accounting: input length times evaluated candidates. Training, subset arithmetic and final encoding remain outside that budget. `pack-index` also performs one metadata pass, including rescoring retained models and computing per-page CRCs, outside that budget. It is not a total CPU-time, total-I/O or memory limit. Final encoding checks planned selector, size and CRC agreement. Output creation and ordinary exception cleanup keep the existing single-writer behavior; atomic publish, crash recovery and fsync durability remain outside scope.

- H: with immutable input and identical packing parameters, complete output bytes do not exceed `pack-memory`, and full/range reads restore the input exactly.
- T: the existing four CPU test targets plus `nse_directory_tests` and `nse_index_tests`; independent literal-v5 and directory byte fixtures, all four column combinations, 500 seeded directory cases, ULEB128 boundaries, maximum allowed directory, malformed fields and repaired-metadata-CRC corruption. Compare seven fixed synthetic inputs, and a nonempty entropy-only bank conversion. Stop on any failure; no optional-stopping selection of favorable cases.
- D: PASS requires all byte comparisons and rejection cases, both Release and Debug ASan/UBSan builds, and exact reported/physical file lengths. A skipped build is UNCERTAIN; any reproducible mismatch or sanitizer finding is FAIL.
- C: changing input, serializer/decoder disagreement, overhead dominating a tiny file, poor run structure, different banks, or quota violation can defeat a stronger claim. The fallback protects size only relative to the stated legacy comparator.
- U: integer byte counts have no numerical tolerance. Finite fixtures and random tests do not establish universal software correctness or workload representativeness. Combined timing uncertainty and coverage factors are not estimated because this is not a timing experiment. GPU behavior remains unverified.

Related applications (proposals, not measured benefits): columnar databases can exploit independent field repetition; filesystem manifests can reduce repeated page descriptors while retaining integrity fields; minimum-description-length model selection can include representation overhead in future joint objectives. A block directory with its own lookup structure is a separate next stage if startup memory or random-access latency warrants it.
