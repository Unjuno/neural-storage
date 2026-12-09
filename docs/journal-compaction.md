# Atomic Journal Checkpointing and Compaction (Phase A.4)

## Scope and Compatibility

This change builds directly on `rd/adaptive-journal-delta` (PR #2) and addresses two structural bottlenecks of the append-only snapshot journal:

1. **Unbounded on-disk growth:** Even with v2 replacement-run deltas, every commit appends a new framed record. Superseded snapshots and historical delta chains are never reclaimed.
2. **Linear reopen replay cost:** `SnapshotJournal::scan()` validates and replays every historical record from offset 32 on every open.

`SnapshotJournal::compact()` (and `StorageService::compact_journal()`) atomically rewrites the journal to a single canonical v1 full-snapshot record (`sequence = 1`, `kind = 1`) holding the latest verified state. No wire-format change is introduced; a compacted journal is byte-compatible with both v1 and v2 readers. `StorageCapability` (40 B) and `StorageInfo` (56 B) ABIs are unchanged.

## Atomic Pre-Locked Swap Protocol

A naive temp-file + `rename()` breaks advisory `flock(2)` exclusivity because the original lock belongs to the unlinked inode, opening a TOCTOU window where another writer could open and lock the new file before the compactor re-locks it.

The implemented protocol eliminates that window:

1. Validate `require_healthy()`. Return `false` (no-op) if `sequence_ == 0` or the log is already a single canonical v1 full record (`sequence_ == 1`, `valid_end_ == 104 + |latest_|`, `!repaired_tail_`).
2. Create an exclusive temporary file in the same parent directory (`O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK`, mode `0600`).
3. **Acquire `flock(temp_fd, LOCK_EX | LOCK_NB)` before `rename()`.**
4. Write the 32-byte file header, 40-byte v1 record header (`seq = 1`, `kind = 1`), `latest_` payload, and 32-byte commit footer; execute `fsync(temp_fd)`.
5. On any failure in steps 3–4, `close(temp_fd)` and `unlink(temp_path)`. The original `fd_`, file, and in-memory state remain completely untouched and **not poisoned**.
6. Execute `rename(temp_path, path_)`. Because both the old inode (`fd_`) and the new inode (`temp_fd`) hold `LOCK_EX` across the rename boundary, no concurrent cooperating writer can acquire a lock at any instant.
7. Swap `fd_ = temp_fd`, update `valid_end_`, `sequence_ = 1`, `repaired_tail_ = false`, and `close(old_fd)` (all no-throw).
8. Synchronize the parent directory (`sync_parent(path_)`). If directory sync fails after rename, mark `poisoned_ = true` and rethrow so the caller reopens to verify durable state.

## Mathematical Model and Bounds

Bytes (`B`) denote 8-bit octets; counts have dimensionless unit `1`.

| Symbol | Meaning (日本語) | Unit | Domain / Assumptions | Type |
|---|---|---|---|---|
| $F$ | ファイルヘッダ長 | B | $32$ (fixed v1) | Scalar integer |
| $R_{\text{frame}}$ | レコード固定フレーム長 | B | $40 + 32 = 72$ | Scalar integer |
| $N$ | コンパクション前のコミット数 | 1 | $N \ge 1$ | Scalar integer |
| $L_k$ | 第 $k$ レコードのワイヤペイロード長 | B | $0 \le L_k \le \text{max\_record\_bytes}$ | Scalar integer |
| $L_{\text{latest}}$ | 最新スナップショット長 | B | $0 \le L_{\text{latest}} \le \text{max\_record\_bytes}$ | Scalar integer |
| $S_{\text{before}}$ | コンパクション前ファイル長 | B | $F + \sum_{k=1}^{N}(R_{\text{frame}} + L_k)$ | Scalar integer |
| $S_{\text{after}}$ | コンパクション後ファイル長 | B | $F + R_{\text{frame}} + L_{\text{latest}} = 104 + L_{\text{latest}}$ | Scalar integer |

**Exact size reduction:**
$$\Delta S = S_{\text{before}} - S_{\text{after}} = (N - 1) R_{\text{frame}} + \sum_{k=1}^{N-1} L_k + (L_N - L_{\text{latest}})$$

- For $N$ full snapshots of constant size $L$, $S_{\text{after}} / S_{\text{before}} = (104 + L) / (32 + N(72 + L)) = \Theta(1/N)$.
- For $N-1$ v2 delta commits after a base snapshot of size $L$, startup replay drops from reading and CRC-verifying $N$ records plus $N-1$ delta applications ($O(N \cdot L)$ CPU work) to reading 1 record and computing 1 payload CRC ($O(L)$).
- **Dimensional check:** All terms in $S_{\text{before}}$, $S_{\text{after}}$, and $\Delta S$ have unit `B`; $N$ is dimensionless (`1`).

## H / T / D / C / U Protocol

- **H (Falsifiable Hypothesis):** After $N \ge 2$ commits (full or v2 delta), `SnapshotJournal::compact()` reduces on-disk size to exactly $104 + L_{\text{latest}}$ B, preserves bit-identical `recover()` output across reopen, maintains continuous `flock` exclusivity without a lock gap, and leaves the original journal intact and unpoisoned on pre-rename I/O failure (`EFBIG`).
- **T (Minimal Verification):** `compaction_and_failure_safety()` in `tests/test_journal.cpp`, executed under GitHub Actions CI (`Release` and `Debug` with `NSE_SANITIZE=ON` ASan+UBSan):
  - Empty and single-record no-op checks.
  - 9-commit chain (1 base + 8 v2 deltas) compacted, verified for exact byte length, `seq=1`/`kind=1` wire header, continuous `flock` rejection, post-compaction delta append, reopen parity, and zero leftover temp files.
  - Forked child with `RLIMIT_FSIZE = 64` forcing real `EFBIG` during temp-file write, verifying exception, `!poisoned()`, intact original file size, zero leftover temp files, and exact parent reopen.
- **D (Decision Criteria):** `PASS` iff all CI matrix jobs (`Release` and `Debug` ASan+UBSan) compile cleanly and pass all CTest targets including `compaction_and_failure_safety()`. `FAIL` on any byte mismatch, lock leak, leftover temp file, or poisoned state on pre-rename failure. `UNCERTAIN` for physical power-loss durability, SSD write amplification, and GPU I/O latency.
- **C (Alternative / Counter-Hypotheses):**
  - Compacting too frequently (e.g., every commit) turns $O(\Delta)$ delta writes into $O(L_{\text{latest}})$ full rewrites plus `fsync` + `rename` + directory `fsync`, increasing total write amplification. Compaction should be triggered by a policy threshold (e.g., when $S_{\text{before}} \ge 2 \cdot S_{\text{after}}$ or replay chain length exceeds a bound).
  - Temporary peak disk space during compaction requires $S_{\text{before}} + S_{\text{after}}$ bytes simultaneously.
- **U (Uncertainties & Limitations):**
  - Local CPU/GPU hardware execution was not performed directly in the authoring environment; verification relies on GitHub Actions CI runners (`ubuntu-latest`, CPU-only).
  - Physical filesystem/storage controller crash ordering beyond POSIX `fsync`/`rename` contracts is untested.
  - Remaining Phase A bottleneck: `StorageService::write()` still re-serializes the full object image and state snapshot in memory; per-page copy-on-write and immutable compressed page deduplication remain the next priority.
