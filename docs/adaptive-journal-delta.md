# Adaptive replacement-run journal records

## Scope and compatibility

This is the first Phase A persistence optimization after
`9284bd75ad6813719e203023d7a26baa11ebb5fc`. The existing storage state
serializer, archive formats, compressed images, capabilities, generation and
content-version semantics are unchanged. This is a CPU/POSIX reference, not
device I/O. The latest OS reference at inspection was
[`27bed43b968804f58b2982ceff7ad18a30e5accd`](https://github.com/Unjuno/gpu-native-os/commit/27bed43b968804f58b2982ceff7ad18a30e5accd)
(v8.6, warp batch coalescing and fault isolation; the root README still says
v4.2). No changes to the OS repository.

Opt in with `StorageOptions::journal_delta=true`,
`SnapshotJournal::append_delta(snapshot)`, or the CLI:

```sh
nse_store init store.nsej
nse_store --delta put store.nsej 7 1 4096 data.bin
nse_store --delta write store.nsej 7 HANDLE 0 patch.bin
nse_store read store.nsej 7 HANDLE 0 4096 restored.bin
```

Here `HANDLE` is the handle printed by put; data.bin is exactly 4096 bytes.
The flag is a per-invocation writer policy, not a persistent setting; the new
reader always accepts both record types. The first record is full. The default
writer remains byte-compatible with the previous full-only format on a new or
full-only log. Old readers reject complete v2 records; once a log contains v2
records it must not be opened with old binaries, even if later writes are full.
A full append is a checkpoint of the state but does not delete history or make
an old reader compatible. The C++ StorageOptions layout changed by addition
of a field; recompile consumers. The flat capability/info layouts and the
persisted storage state wire format do not change.

## Wire extension and validation

The journal's 32-byte file header, 40-byte record header, 32-byte footer and
existing checksums remain unchanged. Header offset 28 (u32 LE) distinguishes
full record 1 from replacement-run record 2. The first record must be kind 1.
Both the stored payload and reconstructed state lengths obey the configured
bound (at most UINT32_MAX). All integers in the delta payload are u32 LE.

| Offset | Width | Field |
|---:|---:|---|
| 0 | 4 B | Preceding reconstructed snapshot length |
| 4 | 4 B | Result snapshot length |
| 8 | 4 B | CRC-32 of the entire result |
| 12 | 4 B | Literal run count |
| 16 onward | 8 B + literal length per run | Result offset, positive length, literal bytes |

Runs must be sorted and non-overlapping, fully contained in the result and
wire payload, and consume the payload exactly. A result can shrink; bytes
outside its new length are discarded. Unlisted bytes at existing offsets copy
the preceding snapshot. Every newly appended offset must be covered by a
literal, including literal zero bytes. A delta is only valid if its complete
payload is strictly shorter than its reconstructed result. Empty results,
incompressible changes, and ties use the legacy full record.

The preceding state is implicit in the strictly increasing journal sequence
and verified history; the base length is checked explicitly. Each record
continues to verify header, payload, and commit footer checksums; the
reconstructed result CRC additionally checks delta application. The new
reader verifies every complete record, including superseded ones. CRC is
accidental error detection, not cryptographic authentication. Recovery of
a complete delta never occurs before the complete verified footer. A
canonical incomplete last record may be truncated under the existing
exclusive lock; malformed complete records fail closed without truncation.

Construction, delta comparison, result copying and all allocations precede
writes; a failed write/fsync poisons the journal. Publication of the new
acknowledged in-memory snapshot is a no-throw vector move after fsync.
The existing Linux/POSIX single-writer and uncertain-acknowledgement contract
in [journal.md](journal.md) remains in force.

## Exact objective and proof

B denotes an eight-bit byte (not an SI base unit); count and index units are 1.

| Symbol | Meaning (日本語) | Unit | Definition / domain | Type |
|---|---|---|---|---|
| A | 旧スナップショット | B | Byte array, length a in [0, UINT32_MAX] | Vector<uint8> |
| B | 新スナップショット | B | Byte array, length b in [0, UINT32_MAX] | Vector<uint8> |
| a,b | 旧・新の長さ | B | Lengths of A,B, bounded by configured max | Nonnegative integer |
| i | バイト位置 | 1 | Integer index, 0 <= i < b | Integer |
| M | 変更必須位置集合 | 1 | i where i >= a or A[i] != B[i] | Set of integers |
| r | リテラル区間数 | 1 | Nonnegative run count | Integer |
| l_j | 第j区間の長さ | B | Positive integer, j=1..r | Integer |
| g | 変更位置間の等値ギャップ | B | Count of unchanged intervening bytes | Nonnegative integer |
| D | 差分ペイロード長 | B | 16 + sum_j(8+l_j) | Integer |
| F | 固定レコードフレーム | B | 40+32=72 | Integer |
| W | 選択方式の追記長 | B | F + min(b,D), first append F+b | Integer |

Exactness: every index in M belongs to a literal run by construction. For
an index in M, the decoder uses the literal B[i]. For any index not in M,
i<a and A[i]=B[i]; if a merged run covers the index, its literal is B[i],
otherwise the decoder copies A[i]=B[i]. These cases exhaust 0<=i<b.
The decoder truncates or extends to b and requires full coverage of all
extended positions. Therefore the result is exactly B. Inductively, the
first full snapshot is exact; if the recovered prior snapshot is exact,
a valid writer-produced delta or full record yields the exact next
snapshot. The complete-verified-footer publication rule makes any suffix cut
recover the last committed state under the documented interruption model.

Within the restricted same-offset literal-run representation, an optimal
solution can trim any unchanged prefix/suffix of a literal run without
removing required positions. Two consecutive required groups separated by
g equal bytes cost 16 bytes of headers plus both literal lengths if
separate, or 8 bytes of headers plus both literal lengths plus g if
merged. Merging changes the cost by g-8 B. Thus the independent decision
for each gap is to merge iff g<=8 (ties merged). This is exactly the
implemented scan. The 16-byte fixed delta header does not affect gap
decisions. All later runs have positive costs, so if the partial delta
reaches the full payload length, early fallback cannot miss a strictly
smaller aligned delta. If b<=16 no delta can be strictly smaller.
This is an optimum in the aligned model, not a general edit-distance,
dictionary, or content-defined chunking optimum.

Since full and delta share F, W<=F+b for every append. Strict improvement
holds exactly when a prior record exists and D<b. Unit check:
the run count is dimensionless; headers and literal lengths are bytes;
all terms in D and W are bytes. The 32-byte file header is identical
in both modes and cancels in a paired comparison.
For a 4096-byte snapshot with four changed bytes in three well-separated
runs, D=16+3*8+4=44 B and W=116 B versus 4168 B full (97.22% less).
The independent fixture in test_journal.cpp exercises this exact case.

## H / T / D / C / U

- H: for every successful adaptive append, logical record bytes never
  exceed a full record for the identical target. For 4 KiB of stable
  length with four changed bytes in three separated runs, save at least
  95% of record bytes. On the fixed incompressible 64 KiB paired workload
  with eight mixed-size edits, require at least 80% less update log growth.
- T: full-only and adaptive writer on identical byte snapshots; 117
  delta suffix cuts, 116 single-bit complete-record alterations, ten
  malformed fields with outer CRCs recomputed, growth, shrink, dense
  fallback, first-record rejection, uncovered extension, actual
  RLIMIT_FSIZE partial delta I/O, 256 seeded mutations / 17 reopen checks;
  rerun the existing service persistence tests with both policies.
  Black-box benchmark invokes separate CLI processes, uses source/docs,
  fixed random and ramp, and mixed objects with the same edits in both
  modes. Compare every reopened object against an independent bytearray
  oracle. No learned parameter tuning on evaluation fixtures.
- D: PASS for the bounded byte theorem iff tests maintain exact state
  and each measured record is no larger than its matched full record.
  Sparse fixture PASS iff observed 116 B vs 4168 B. Workload threshold
  PASS iff adaptive growth <=0.20 times the full growth for the specified
  random workload. FAIL on any mismatch, unexpected successful malformed
  recovery, or threshold violation. UNCERTAIN for speedup, energy,
  physical-media write amplification, GPU bandwidth and power-loss behavior.
- C: equal-offset alignment may be destroyed by insertion/removal in the
  middle of a serialized compressed image; then much of an otherwise
  unchanged suffix is different at its old offsets. Dense changes may
  require full fallback. Delta scan and recovery reconstruction add CPU
  work and memory; a smaller log need not mean faster commits/reopens.
- U: logical byte lengths are integer counts (resolution 1 B, no sampling
  uncertainty in these files). They are not physical writes; allocation
  blocks, filesystem COW, fsync/device caches, controller amplification,
  and CPU scheduling are not measured. CLI wall timing includes process
  startup, serialization, encoding, CRC, and full replay; no calibrated
  device timing. Small samples, uncontrolled clock and filesystem effects
  preclude a reliable speed inference or expanded uncertainty interval.

## Remaining work

This reduces the on-disk journal bytes, **not** the full-state serialization
or temporary full-state allocation. The comparison scan is linear in
snapshot length; recovery still reads all history, reconstructs delta
snapshots, and validates full-result CRC. No disk compaction, per-page
sharing, page deduplication, native GPU I/O, or physical GPU benchmark.
For workloads dominated by shifting compressed-image offsets, the next
candidate is stable object/page identifiers and immutable compressed page
references; compare metadata costs and bound replay/checkpoint overhead.

Run the reproducible comparison:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python3 tools/journal_delta_bench.py build/nse_store . --updates 8
```

## Recorded CPU result (2026-12-10 JST)

Baseline: same executable and same storage state serialization, full writer
vs opt-in adaptive writer; same fixtures and update order. Four evaluation
workloads, eight writes per workload per mode, 112 reopened object reads
compared byte-for-byte with an independent Python oracle. The measured
initial sizes may differ for multiple-object admission (adaptive may
already save after its first full record). The table excludes initial
creation and counts subsequent actual logical file growth, including all
72-byte record frames and 16/8-byte delta metadata. Raw output with input
SHA-256 and individual record lengths:
[journal-delta-results.jsonl](journal-delta-results.jsonl).

| Workload | Logical object sizes (B) | Full update growth (B) | Adaptive growth (B) | Reduction |
|---|---|---:|---:|---:|
| source + docs | 29,299 + 30,879 | 487,216 | 9,480 | 98.05% |
| seeded incompressible | 65,536 | 529,120 | 9,480 | 98.21% |
| structured ramp | 65,536 | 38,874 | 13,301 | 65.78% |
| mixed objects | 65,536 + 65,536 + 29,299 | 798,880 | 297,260 | 62.79% |

The eight updates change 8,200 logical bytes per case, including two
4 KiB replacements, two page-boundary two-byte patches and four one-byte
patches. All 32 adaptive update records were smaller than their matched
full record; the random-case 80% threshold and sparse fixture 95%
threshold pass. Some mixed-object records are only marginally smaller
(95,770 B vs 96,664 B), confirming the offset-shift counterexample as an
important remaining target.

CPU wall times (ms, median [min, max], eight writes/mode/case):
AMD EPYC 9254, VM with four online logical CPUs, x86_64 Linux 6.8.0-142,
glibc 2.39, GCC 13.3.0, CMake Release, single CLI process per invocation,
one operation per invocation, uncontrolled clock, filesystem cache and
host contention. Debug regression tests also ran during these measurements.
These times are descriptive, not an isolated speed benchmark.

| Workload | Full write ms | Adaptive write ms |
|---|---:|---:|
| source + docs | 67.10 [59.62,74.64] | 63.69 [52.43,83.21] |
| incompressible | 70.87 [58.98,89.14] | 65.67 [58.01,79.87] |
| structured ramp | 58.32 [51.33,67.46] | 69.11 [57.08,80.75] |
| mixed objects | 73.42 [64.24,92.10] | 83.19 [76.24,97.29] |

Negative finding: median wall time regressed for the structured and mixed
cases. No latency win established; policy remains opt-in. No measured GPU
or device write rates, no representative NN weights/FP16/BF16 or real OS
update traces in this experiment. This experiment isolates journal
encoding, not conventional page codec quality (Zstd/LZ4/DEFLATE comparisons
do not establish journal parity without matching framing/CRC/replay).
The logical-byte result has 1 B resolution; combined and expanded timing
uncertainty are not established from this sample.
