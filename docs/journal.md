# Recoverable snapshot journal

## Status, API and backend

`SnapshotJournal` is the persistent opaque-snapshot backend for the CPU storage
simulator. It writes real files, recovers after reopen, and is exercised with
deterministic interrupted-write fixtures. It is not a GPU-initiated storage driver
or a physical power-cut certification.

The implementation requires Linux/POSIX, C++17, 8-bit bytes, fixed-width integers,
and 64-bit `off_t`. It uses positional reads/writes, an exclusive nonblocking
`flock` held for the object's lifetime, and `fsync` before acknowledging an append.
New-file initialization synchronizes both the file and its parent directory.
Access to one C++ instance must be serialized; other writers must honor the same
advisory lock and must not replace or modify the log behind its open descriptor.

Linux's documented `fsync` contract includes file data and associated metadata;
directory-entry persistence requires synchronizing the directory separately.
`flock` is advisory and its lock belongs to the open file description. These
backend assumptions come from the primary Linux interface documentation:
[fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html) and
[flock(2)](https://man7.org/linux/man-pages/man2/flock.2.html).
Filesystem/device compliance remains an environmental assumption.

```cpp
nse::SnapshotJournal journal(path, 64ull * 1024 * 1024);
auto bytes = journal.recover();
auto committed_sequence = journal.sequence();
journal.append(new_snapshot); // Returns after successful file fsync.
```

Construction creates a missing file, acquires the lock, validates the file header,
scans all records and repairs an allowed incomplete final record. Existing invalid
or incomplete file headers are rejected without overwriting them. A new empty
store should therefore use a nonexistent path. An empty committed snapshot is
valid; sequence zero specifically means that no snapshot has been committed.

`recover()` returns the cached last verified snapshot from the constructor scan;
it does not reopen the path on every call. `repaired_tail()` records whether the
constructor removed an incomplete final record. `poisoned()` identifies an I/O
failure whose disk outcome requires close/reopen recovery. The journal is neither
copyable nor movable, so an owning service can use `std::unique_ptr` when needed.

## 1. Normative wire format

All integer fields are unsigned and little endian. The writer never dumps a
native C++ structure. CRCs use the same CRC-32/ISO-HDLC primitive as the page codec:
reflected polynomial `0xedb88320`, initial state and final XOR `0xffffffff`.
The record checksum uses that same algorithm over header followed by payload.

### File header: 32 bytes

| Offset | Width | Meaning / required value |
|---:|---:|---|
| 0 | 8 B | ASCII bytes `NSEJNL1` followed by newline |
| 8 | 4 B | Format version, 1 |
| 12 | 4 B | File-header length, 32 |
| 16 | 4 B | Record-header length, 40 |
| 20 | 4 B | Record-footer length, 32 |
| 24 | 4 B | Reserved, zero |
| 28 | 4 B | CRC of bytes 0 through 27 |

### Record header: 40 bytes

| Offset | Width | Meaning / required value |
|---:|---:|---|
| 0 | 8 B | ASCII bytes `NSEBEG1` followed by newline |
| 8 | 8 B | Sequence number; starts at 1, increases by exactly 1 |
| 16 | 8 B | Payload byte length |
| 24 | 4 B | CRC of the payload, including zero for an empty payload |
| 28 | 4 B | Record format version, 1 |
| 32 | 4 B | Reserved, zero |
| 36 | 4 B | CRC of header bytes 0 through 35 |

The payload follows the record header without padding. The configured payload
bound defaults to 64 MiB. Bounds from zero through `UINT32_MAX` are supported,
subject to host addressability; a zero bound permits only empty snapshots. A
reader with a smaller configured bound rejects an already stored larger record
and does not discard it.

### Commit footer: 32 bytes

| Offset | Width | Meaning / required value |
|---:|---:|---|
| 0 | 8 B | ASCII bytes `NSECOM1` followed by newline |
| 8 | 8 B | The same record sequence number |
| 16 | 8 B | Total record length: header, payload and footer |
| 24 | 4 B | CRC of the entire record header followed by its payload |
| 28 | 4 B | CRC of footer bytes 0 through 27 |

Every complete record is validated, including earlier records superseded by a
later snapshot. Corruption of a complete earlier record is not silently skipped.
The complete journal grows append-only; this version does not implement log
compaction or a disk-quota policy. Each commit stores a complete opaque snapshot,
so write cost scales with snapshot size rather than with only modified bytes.

## 2. Commit and failure contract

Before writing, `append` validates the payload bound, sequence bound and file-offset
bound and allocates a private copy of the payload. Argument or allocation failure
at this stage leaves the acknowledged state and log unchanged.

It then writes the header, payload and footer at the known valid end, handling
short writes and interrupted system calls. A successful `fsync` precedes updates
to the in-memory acknowledged sequence, snapshot and valid-end offset. Those
updates are scalar assignments and a no-throw vector move. A caller should publish
its new service state only after `append` returns successfully.

If writing or synchronization fails, the instance is poisoned. Further appends
and cached recovery calls throw. The old sequence accessor continues to describe
the last acknowledged in-memory state; it does not establish what reached the
file. Close and reopen to determine the recovered outcome.

**An unsuccessful or interrupted append may still be present as a complete valid
record after reopen.** This is an ordinary uncertain-acknowledgement boundary:
recovery identifies the latest valid commit, not whether the caller observed a
successful return. Applications needing retry deduplication should place their
transaction identity in the opaque snapshot.

CRC detects accidental changes within its error-detection limits. It does not
authenticate a record or make deliberate modification impossible.

## 3. Recovery and exact suffix-cut reasoning

### Variable table

Storage lengths use B for an eight-bit byte, an information unit rather than an
SI base unit. Sequence numbers and record indices have SI unit 1.

| Symbol | 意味（日本語） | Unit | Definition | Domain / assumptions | Type |
|---|---|---|---|---|---|
| F | ファイルヘッダ長 | B | 32 | Fixed format version 1 | Scalar integer |
| H | レコードヘッダ長 | B | 40 | Fixed format version 1 | Scalar integer |
| C | コミットフッタ長 | B | 32 | Fixed format version 1 | Scalar integer |
| i | レコード番号 | 1 | Physical append order, also the sequence number | Starts at 1; no gaps or wrap | Scalar integer |
| L_i | ペイロード長 | B | Length validated from record i's checked header | Zero through the configured bound | Scalar integer |
| R_i | 全レコード長 | B | H + L_i + C | Fits remaining file offsets when complete | Scalar integer |
| E_i | レコードiの終了位置 | B | F + sum of R_j for j from 1 through i; E_0 is F | Position from file start | Scalar integer |
| K | クラッシュ後に残った接頭辞長 | B | Number of retained leading bytes in the suffix-cut model | Zero through complete original file length | Scalar integer |
| q | 復旧した最後のレコード番号 | 1 | Largest i with E_i at or before K | Zero if only a complete file header remains | Scalar integer |

**Unit check:** record sizes add byte lengths to byte lengths. File offsets are
also byte lengths. Sequence numbers are compared as dimensionless integers and
are not interpreted as elapsed time or byte offsets.

The recovery argument is conditional on a validated file header and a retained
prefix of a previously canonical sequence of writes. It proceeds as follows:

1. The scanner starts exactly at the end of the 32-byte file header. No unverified
   length influences this starting position.
2. Before using a full record header's payload length, the scanner validates its
   magic, version, reserved field, expected next sequence and header CRC. It then
   checks the configured length bound before allocating the payload.
3. For a complete record, it checks the payload CRC and every commit-footer field,
   including the checksum that binds header and payload. Only then can the latest
   snapshot, acknowledged sequence and scan position advance to that record's end.
4. By induction, every scan position reached this way is the end of the last fully
   verified consecutive record. No skipped bytes or guessed next record positions
   enter the state.
5. Under a suffix cut, a record whose end is at or before the retained prefix end
   remains fully present and advances the scanner. The first record whose end is
   beyond the prefix end is incomplete; no later record is present in this model.
6. An incomplete header must match every available canonical fixed/sequence field.
   Any available payload-length prefix must still permit the configured bound;
   available header-CRC bytes are checked once the CRC input is complete. If the
   full payload is present, its CRC is checked and the available footer bytes must
   match the expected footer. Only such an incomplete final record is repairable.
7. The scanner truncates the incomplete final record back to the preceding verified
   end and synchronizes that truncation while retaining the writer lock. Appending
   can therefore continue from a complete canonical prefix with the next sequence.

These steps recover exactly record q for every valid suffix-cut position at or
after the complete file header. Prefixes shorter than the file header are rejected,
as are complete-record corruption and noncanonical trailing bytes. The algorithm
does not infer a physical device's torn-write ordering from these tests. A failure
pattern outside the prefix model may be rejected instead of repaired.

### ERROR CHECK

- Header checks precede payload-length allocation and sequence advancement.
- Empty payloads and no committed payload have distinct sequence states.
- Commit-footer identity, length and checksums bind the exact preceding record.
- A complete corrupted record is never treated as an incomplete tail.
- File-header damage is not repaired by resetting the store to empty.
- In-memory publication follows successful synchronization, with allocations
  already completed.
- I/O failure makes future use explicit: reopen and recover the uncertain outcome.

## 4. Executed validation / H, T, D, C, U

| Item | Protocol and observed scope |
|---|---|
| H | A complete canonical journal reopens at its latest snapshot. Every retained prefix after the file header recovers the last complete record, and future appends continue from that point. Complete corruption rejects without altering the file. |
| T | Three short commits containing binary, empty and repeated payloads; all 269 retained-prefix lengths of their 268-byte journal; a single-bit change at each of the 268 byte positions; independent sequence/boundary calculations; lock, symlink, record-bound and malformed-file cases. A separate child process uses a small file-size limit to trigger a real partial write and EFBIG without filling storage. The entire deterministic case set runs; no early success stop. |
| D | PASS requires all 237 valid-prefix recoveries and post-repair appends, 32 incomplete-file-header rejections, 268 complete-byte corruption rejections, correct last-snapshot results, exclusive-writer behavior and poisoned-instance recovery. Any discrepancy is FAIL. |
| C | A faulty implementation might accept a missing footer, skip earlier corruption, reuse an old offset after short write, advance state before fsync, or silently reset a damaged header. The fixtures exercise these distinctions. |
| U | CPU tests cover specified process/interrupted-write states and exact bytes. They do not prove real device power-loss behavior, firmware flush compliance, remote-filesystem semantics or a latency distribution. No combined timing uncertainty or coverage factor is estimated. |

The tests pass with GCC 14.2.0, C++17, `-O2 -Wall -Wextra -Wpedantic`, and with
ASan/UBSan at `-O1 -g`. Local leak detection is disabled for the execution
environment; CI can run its ordinary sanitizer configuration. These are functional
checks, not persistence-throughput benchmarks. The fault-injection child is isolated
from the parent process's file-size limit.

Sources: [implementation](../src/journal.cpp), [public API](../include/nse/journal.h),
and [deterministic independent tests](../tests/test_journal.cpp).

## Opt-in record version 2 extension

The original record-version-1 contract above remains the default writer policy.
The new reader also supports record version 2 (replacement-run deltas), selected
explicitly with `append_delta`. See [adaptive journal records](adaptive-journal-delta.md)
for the normative additional payload layout, bounds, checksums, compatibility
and proof. Logs containing record version 2 require a new reader.
