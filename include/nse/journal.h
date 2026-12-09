#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

namespace nse {
// Linux/POSIX, single-writer, append-only opaque snapshot journal. Its on-disk
// format is explicit little endian; native object layouts are never persisted.
// An exclusive advisory lock is held for the object's lifetime. All callers
// must cooperate with that lock and serialize access to this C++ instance.
class SnapshotJournal {
public:
    explicit SnapshotJournal(const std::filesystem::path& path,
                             uint64_t max_record_bytes=64ull*1024*1024);
    ~SnapshotJournal();
    SnapshotJournal(const SnapshotJournal&)=delete;
    SnapshotJournal& operator=(const SnapshotJournal&)=delete;
    SnapshotJournal(SnapshotJournal&&)=delete;
    SnapshotJournal& operator=(SnapshotJournal&&)=delete;

    // Returns the last completely verified snapshot, or empty if sequence()==0.
    // Construction scans and recovers the log once under the exclusive lock.
    // An intentionally empty committed payload is distinguished by sequence().
    std::vector<uint8_t> recover() const;
    uint64_t sequence() const noexcept{return sequence_;}
    uint64_t valid_end() const noexcept{return valid_end_;}
    bool repaired_tail() const noexcept{return repaired_tail_;}
    bool poisoned() const noexcept{return poisoned_;}

    // Complete header, payload and commit footer are written before fsync.
    // Only successful fsync advances this instance's acknowledged state.
    // A write/fsync failure poisons the instance: reopen to learn the outcome.
    // A complete record may survive even if the append did not return success.
    void append(const std::vector<uint8_t>& payload);

    // Opt-in format extension: write a checked replacement-run delta only
    // when its entire wire payload is strictly smaller than a full snapshot.
    // The first record is always full. Older readers cannot read delta records.
    void append_delta(const std::vector<uint8_t>& payload);

    // Atomically rewrite the journal into a single canonical v1 full record
    // containing the latest verified snapshot (sequence resets to 1). Uses a
    // pre-locked temporary file in the same directory and atomic rename so
    // the exclusive writer lock is never dropped. Returns false if no rewrite
    // was needed (empty journal or already a single canonical full record).
    // Pre-rename I/O errors remove the temporary file and leave the journal
    // healthy and unchanged; a post-rename directory sync error poisons it.
    bool compact();

private:
    std::filesystem::path path_;
    int fd_=-1;
    uint64_t max_record_bytes_=0,sequence_=0,valid_end_=0;
    bool repaired_tail_=false,poisoned_=false;
    std::vector<uint8_t> latest_;
    void append_impl(const std::vector<uint8_t>& payload,bool adaptive);
    void scan();
    void require_healthy() const;
};
}
