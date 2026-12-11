#pragma once
#include "gno_cvas.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nse {

// ============================================================================
// Phase A.1 / A.4 + Phase D.6: Page-Granular CVAS Delta Journal & Compaction
// ============================================================================
// Explicit little-endian binary log format (zero host pointers):
//   Record header (28 B):
//     [0..3]   magic           = 0x4A4F4E47 ("GNOJ")
//     [4..7]   version         = 1
//     [8..11]  record_type     = 1 (Checkpoint) | 2 (CowPageDelta)
//     [12..15] object_tag      = caller-assigned logical object ID
//     [16..19] content_version = immutable object content version
//     [20..23] payload_bytes   = payload length in bytes
//     [24..27] header_crc32    = CRC-32 over header[0..23]
//   Followed by:
//     [payload_bytes] payload
//     [4 B]           payload_crc32 (CRC-32 over header[0..27] || payload)
//
// Crash-recovery contract:
// - Header framing is independently protected by header_crc32 so corrupted
//   interior lengths (e.g., payload_bytes inflated past EOF) fail closed rather
//   than masquerading as a truncated final record.
// - After at least one verified record, a truncated final record (either < 32 B
//   remaining or valid header_crc32 with truncated payload) or bad-CRC final
//   record is treated as an incomplete crash tail and safely ignored.
// - Any corrupted header, initial record, or interior record fails closed.
// - Every restored page is verified against its CRC-32 inside GnoCvasAdapter
//   before any CVAS handle or PTE is published.

namespace gno_journal {

constexpr uint32_t kJournalMagic = 0x4A4F4E47u; // "GNOJ"
constexpr uint32_t kJournalVersion = 1u;
constexpr uint32_t kRecordCheckpoint = 1u;
constexpr uint32_t kRecordCowDelta = 2u;
constexpr uint32_t kRecordHeaderCoreBytes = 24u;
constexpr uint32_t kRecordHeaderBytes = 28u;
constexpr uint32_t kRecordTrailerBytes = 4u;

namespace wire {

inline void append_u8(std::vector<uint8_t>& buf, uint8_t v) { buf.push_back(v); }
inline void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    uint8_t b[2];
    gno_wire::put_u16(b, v);
    buf.insert(buf.end(), b, b + 2);
}
inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t b[4];
    gno_wire::put_u32(b, v);
    buf.insert(buf.end(), b, b + 4);
}
inline void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    uint8_t b[8];
    gno_wire::put_u64(b, v);
    buf.insert(buf.end(), b, b + 8);
}

struct Reader {
    const uint8_t* data;
    size_t size;
    size_t pos = 0;

    bool read_u8(uint8_t& out) {
        if (pos + 1u > size) return false;
        out = data[pos++];
        return true;
    }
    bool read_u16(uint16_t& out) {
        if (pos + 2u > size) return false;
        out = gno_wire::get_u16(data + pos);
        pos += 2u;
        return true;
    }
    bool read_u32(uint32_t& out) {
        if (pos + 4u > size) return false;
        out = gno_wire::get_u32(data + pos);
        pos += 4u;
        return true;
    }
    bool read_u64(uint64_t& out) {
        if (pos + 8u > size) return false;
        out = gno_wire::get_u64(data + pos);
        pos += 8u;
        return true;
    }
    bool read_bytes(uint8_t* dst, size_t n) {
        if (pos + n > size) return false;
        if (n) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
};

inline void append_framed_record(std::vector<uint8_t>& log, uint32_t record_type,
                                 uint32_t object_tag, uint32_t content_version,
                                 const std::vector<uint8_t>& payload) {
    const size_t start = log.size();
    append_u32(log, kJournalMagic);
    append_u32(log, kJournalVersion);
    append_u32(log, record_type);
    append_u32(log, object_tag);
    append_u32(log, content_version);
    append_u32(log, uint32_t(payload.size()));
    const uint32_t hcrc = crc32(log.data() + start, kRecordHeaderCoreBytes);
    append_u32(log, hcrc);
    log.insert(log.end(), payload.begin(), payload.end());
    const uint32_t crc = crc32(log.data() + start, log.size() - start);
    append_u32(log, crc);
}

inline std::vector<uint8_t> encode_checkpoint_payload(const GnoCvasAdapter::ExportedSnapshot& snap) {
    std::vector<uint8_t> p;
    append_u32(p, snap.asid);
    append_u32(p, snap.rows);
    append_u32(p, snap.cols);
    append_u32(p, snap.rights_mask);
    append_u8(p, snap.hybrid_codecs_enabled ? 1u : 0u);
    append_u32(p, uint32_t(snap.models.size()));
    for (size_t m = 0; m < snap.models.size(); ++m) {
        append_u8(p, snap.types[m]);
        for (int b = 0; b < 8; ++b) {
            for (uint32_t f = 0; f < kFeatures; ++f) {
                append_u16(p, uint16_t(snap.models[m].w[b][f]));
            }
        }
    }
    append_u8(p, snap.lowrank_basis.valid ? 1u : 0u);
    if (snap.lowrank_basis.valid) {
        const auto& lr = snap.lowrank_basis;
        append_u32(p, lr.rank);
        append_u32(p, lr.cols);
        append_u64(p, uint64_t(lr.denom));
        append_u64(p, uint64_t(lr.raw_denom));
        for (uint32_t pc : lr.pivot_cols) append_u32(p, pc);
        for (int64_t a : lr.adj_signed) append_u64(p, uint64_t(a));
        for (int8_t v : lr.V) append_u8(p, uint8_t(v));
    }
    append_u32(p, uint32_t(snap.pages.size()));
    for (const auto& pg : snap.pages) {
        uint8_t enc_desc[32];
        gno_wire::encode_extent(pg.desc, enc_desc);
        p.insert(p.end(), enc_desc, enc_desc + 32);
        p.insert(p.end(), pg.payload.begin(), pg.payload.end());
    }
    return p;
}

inline bool decode_checkpoint_payload(const uint8_t* data, size_t size, uint32_t content_version,
                                      GnoCvasAdapter::ExportedSnapshot& out) {
    Reader r{data, size, 0};
    out = GnoCvasAdapter::ExportedSnapshot{};
    out.content_version = content_version;
    uint8_t hyb = 0;
    uint32_t nmodels = 0;
    if (!r.read_u32(out.asid) || !r.read_u32(out.rows) || !r.read_u32(out.cols) ||
        !r.read_u32(out.rights_mask) || !r.read_u8(hyb) || !r.read_u32(nmodels)) {
        return false;
    }
    out.hybrid_codecs_enabled = (hyb != 0u);
    if (nmodels > 64u) return false;
    out.models.resize(nmodels);
    out.types.resize(nmodels);
    for (uint32_t m = 0; m < nmodels; ++m) {
        if (!r.read_u8(out.types[m])) return false;
        for (int b = 0; b < 8; ++b) {
            for (uint32_t f = 0; f < kFeatures; ++f) {
                uint16_t wv = 0;
                if (!r.read_u16(wv)) return false;
                out.models[m].w[b][f] = int16_t(wv);
            }
        }
    }
    uint8_t lr_valid = 0;
    if (!r.read_u8(lr_valid)) return false;
    if (lr_valid) {
        auto& lr = out.lowrank_basis;
        lr.valid = true;
        uint64_t dn = 0, rdn = 0;
        if (!r.read_u32(lr.rank) || !r.read_u32(lr.cols) || !r.read_u64(dn) || !r.read_u64(rdn)) {
            return false;
        }
        if (lr.rank == 0u || lr.rank > 4u || lr.cols == 0u || lr.cols > kGnoPageSize) return false;
        lr.denom = int64_t(dn);
        lr.raw_denom = int64_t(rdn);
        if (lr.denom <= 0) return false;
        lr.pivot_cols.resize(lr.rank);
        for (uint32_t i = 0; i < lr.rank; ++i) {
            if (!r.read_u32(lr.pivot_cols[i]) || lr.pivot_cols[i] >= lr.cols) return false;
        }
        lr.adj_signed.resize(size_t(lr.rank) * lr.rank);
        for (size_t i = 0; i < lr.adj_signed.size(); ++i) {
            uint64_t av = 0;
            if (!r.read_u64(av)) return false;
            lr.adj_signed[i] = int64_t(av);
        }
        lr.V.resize(size_t(lr.rank) * lr.cols);
        for (size_t i = 0; i < lr.V.size(); ++i) {
            uint8_t vv = 0;
            if (!r.read_u8(vv)) return false;
            lr.V[i] = int8_t(vv);
        }
    }
    uint32_t npages = 0;
    if (!r.read_u32(npages) || npages > kGnoPagesPerAsid) return false;
    out.pages.resize(npages);
    for (uint32_t p = 0; p < npages; ++p) {
        uint8_t enc_desc[32];
        if (!r.read_bytes(enc_desc, 32)) return false;
        out.pages[p].desc = gno_wire::decode_extent(enc_desc);
        if (out.pages[p].desc.compressed_bytes > kGnoPageSize) return false;
        out.pages[p].payload.resize(out.pages[p].desc.compressed_bytes);
        if (!r.read_bytes(out.pages[p].payload.data(), out.pages[p].payload.size())) return false;
    }
    return r.pos == r.size;
}

inline std::vector<uint8_t> encode_cow_delta_payload(uint32_t page_idx,
                                                     const GnoCvasAdapter::ExportedPage& page) {
    std::vector<uint8_t> p;
    append_u32(p, page_idx);
    uint8_t enc_desc[32];
    gno_wire::encode_extent(page.desc, enc_desc);
    p.insert(p.end(), enc_desc, enc_desc + 32);
    p.insert(p.end(), page.payload.begin(), page.payload.end());
    return p;
}

inline bool decode_cow_delta_payload(const uint8_t* data, size_t size, uint32_t& out_page_idx,
                                     GnoCvasAdapter::ExportedPage& out_page) {
    Reader r{data, size, 0};
    uint8_t enc_desc[32];
    if (!r.read_u32(out_page_idx) || !r.read_bytes(enc_desc, 32)) return false;
    out_page.desc = gno_wire::decode_extent(enc_desc);
    if (out_page.desc.compressed_bytes > kGnoPageSize) return false;
    out_page.payload.resize(out_page.desc.compressed_bytes);
    if (!r.read_bytes(out_page.payload.data(), out_page.payload.size())) return false;
    return r.pos == r.size;
}

} // namespace wire

struct JournalRecoveryStats {
    uint32_t checkpoints_replayed = 0;
    uint32_t deltas_replayed = 0;
    bool repaired_torn_tail = false;
    size_t valid_bytes = 0;
    std::unordered_map<uint32_t, GnoHandle> restored_handles;
};

class GnoDeltaJournal {
public:
    void clear() { log_.clear(); }
    const std::vector<uint8_t>& bytes() const noexcept { return log_; }
    std::vector<uint8_t>& mutable_bytes() noexcept { return log_; }
    size_t size_bytes() const noexcept { return log_.size(); }

    size_t append_checkpoint(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                             uint32_t object_tag) {
        const auto snap = adapter.export_snapshot(h, asid);
        const auto payload = wire::encode_checkpoint_payload(snap);
        const size_t before = log_.size();
        wire::append_framed_record(log_, kRecordCheckpoint, object_tag, snap.content_version, payload);
        return log_.size() - before;
    }

    size_t append_cow_delta(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                            uint32_t object_tag, uint32_t page_idx) {
        const auto page = adapter.export_page(h, asid, page_idx);
        const uint32_t ver = adapter.object_version(h, asid);
        const auto payload = wire::encode_cow_delta_payload(page_idx, page);
        const size_t before = log_.size();
        wire::append_framed_record(log_, kRecordCowDelta, object_tag, ver, payload);
        return log_.size() - before;
    }

    // Replays checkpoint + page-granular CoW deltas into `adapter`.
    // Tolerates a single torn/truncated final record (crash recovery); fails closed on interior corruption.
    JournalRecoveryStats replay_into(GnoCvasAdapter& adapter) const {
        JournalRecoveryStats stats{};
        std::unordered_map<uint32_t, GnoCvasAdapter::ExportedSnapshot> state;
        parse_log_snapshots(state, stats);

        std::vector<uint32_t> tags;
        tags.reserve(state.size());
        for (const auto& kv : state) tags.push_back(kv.first);
        std::sort(tags.begin(), tags.end());

        // Admit every recovered snapshot into the adapter (full page CRC-32 verification!)
        for (uint32_t tag : tags) {
            stats.restored_handles[tag] = adapter.admit_exported_snapshot(state.at(tag));
        }
        return stats;
    }

    // Compacts checkpoint + N CoW deltas into a single fresh checkpoint per object.
    // Validates each recovered object independently with dynamically sized arena storage
    // so multi-ASID journals exceeding 16 MiB total payload compact without artificial caps.
    size_t compact() {
        JournalRecoveryStats stats{};
        std::unordered_map<uint32_t, GnoCvasAdapter::ExportedSnapshot> state;
        parse_log_snapshots(state, stats);

        std::vector<uint32_t> tags;
        tags.reserve(state.size());
        for (const auto& kv : state) tags.push_back(kv.first);
        std::sort(tags.begin(), tags.end());

        std::vector<uint8_t> compacted;
        for (uint32_t tag : tags) {
            const auto& snap = state.at(tag);
            size_t payload_sum = 0;
            for (const auto& pg : snap.pages) payload_sum += pg.payload.size();
            const size_t required_arena =
                std::max<size_t>(1ULL << 20, payload_sum + snap.pages.size() * 64u + 65536u);
            GnoCvasAdapter tmp_adapter(required_arena);
            const GnoHandle h = tmp_adapter.admit_exported_snapshot(snap);
            const auto verified = tmp_adapter.export_snapshot(h, snap.asid);
            const auto payload = wire::encode_checkpoint_payload(verified);
            wire::append_framed_record(compacted, kRecordCheckpoint, tag,
                                       verified.content_version, payload);
        }
        log_ = std::move(compacted);
        return log_.size();
    }

    void save_to_file(const std::string& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("GnoDeltaJournal: cannot open file for write");
        if (!log_.empty()) {
            out.write(reinterpret_cast<const char*>(log_.data()), std::streamsize(log_.size()));
        }
        if (!out) throw std::runtime_error("GnoDeltaJournal: write failed");
    }

    void load_from_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("GnoDeltaJournal: cannot open file for read");
        log_.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

private:
    void parse_log_snapshots(std::unordered_map<uint32_t, GnoCvasAdapter::ExportedSnapshot>& state,
                             JournalRecoveryStats& stats) const {
        size_t pos = 0;
        const size_t total = log_.size();

        while (pos < total) {
            if (total - pos < size_t(kRecordHeaderBytes) + size_t(kRecordTrailerBytes)) {
                if (pos == 0u) {
                    throw std::runtime_error("GnoDeltaJournal: truncated initial record");
                }
                stats.repaired_torn_tail = true;
                break;
            }
            const uint32_t magic = gno_wire::get_u32(log_.data() + pos + 0u);
            const uint32_t version = gno_wire::get_u32(log_.data() + pos + 4u);
            const uint32_t rtype = gno_wire::get_u32(log_.data() + pos + 8u);
            const uint32_t otag = gno_wire::get_u32(log_.data() + pos + 12u);
            const uint32_t cver = gno_wire::get_u32(log_.data() + pos + 16u);
            const uint32_t plen = gno_wire::get_u32(log_.data() + pos + 20u);
            const uint32_t stored_hcrc = gno_wire::get_u32(log_.data() + pos + 24u);
            const uint32_t calc_hcrc = crc32(log_.data() + pos, kRecordHeaderCoreBytes);

            // Fail closed on any header corruption (including inflated interior payload_bytes).
            if (magic != kJournalMagic || version != kJournalVersion || stored_hcrc != calc_hcrc) {
                throw std::runtime_error("GnoDeltaJournal: corrupted record header");
            }

            const uint64_t rec_total_u64 =
                uint64_t(kRecordHeaderBytes) + uint64_t(plen) + uint64_t(kRecordTrailerBytes);
            if (rec_total_u64 > uint64_t(total - pos)) {
                // Header CRC verified authentic payload_bytes -> genuinely truncated final write.
                if (pos == 0u) {
                    throw std::runtime_error("GnoDeltaJournal: truncated initial record");
                }
                stats.repaired_torn_tail = true;
                break;
            }

            const size_t rec_total = size_t(rec_total_u64);
            const uint32_t stored_crc =
                gno_wire::get_u32(log_.data() + pos + size_t(kRecordHeaderBytes) + size_t(plen));
            const uint32_t calc_crc =
                crc32(log_.data() + pos, size_t(kRecordHeaderBytes) + size_t(plen));
            const bool is_last = (pos + rec_total == total);
            if (stored_crc != calc_crc) {
                if (is_last && pos > 0u) {
                    stats.repaired_torn_tail = true;
                    break;
                }
                throw std::runtime_error("GnoDeltaJournal: CRC mismatch in interior record");
            }

            const uint8_t* pdata = log_.data() + pos + kRecordHeaderBytes;
            if (rtype == kRecordCheckpoint) {
                GnoCvasAdapter::ExportedSnapshot snap{};
                if (!wire::decode_checkpoint_payload(pdata, plen, cver, snap)) {
                    throw std::runtime_error("GnoDeltaJournal: malformed checkpoint payload");
                }
                state[otag] = std::move(snap);
                ++stats.checkpoints_replayed;
            } else if (rtype == kRecordCowDelta) {
                auto it = state.find(otag);
                if (it == state.end()) {
                    throw std::runtime_error("GnoDeltaJournal: delta without prior checkpoint");
                }
                uint32_t pidx = 0;
                GnoCvasAdapter::ExportedPage page{};
                if (!wire::decode_cow_delta_payload(pdata, plen, pidx, page) ||
                    pidx >= it->second.pages.size()) {
                    throw std::runtime_error("GnoDeltaJournal: malformed delta payload");
                }
                if (cver <= it->second.content_version) {
                    throw std::runtime_error("GnoDeltaJournal: non-monotonic delta version");
                }
                it->second.pages[pidx] = std::move(page);
                it->second.content_version = cver;
                ++stats.deltas_replayed;
            } else {
                throw std::runtime_error("GnoDeltaJournal: unknown record type");
            }

            pos += rec_total;
            stats.valid_bytes = pos;
        }
    }

    std::vector<uint8_t> log_;
};

#if defined(__unix__) || defined(__APPLE__)
namespace posix_io {

inline void write_all(int fd, const uint8_t* data, size_t len) {
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("FileDeltaJournal: write failed: ") + std::strerror(errno));
        }
        written += size_t(n);
    }
}

inline void read_all_from_start(int fd, std::vector<uint8_t>& out) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error(std::string("FileDeltaJournal: fstat failed: ") + std::strerror(errno));
    }
    if (::lseek(fd, 0, SEEK_SET) < 0) {
        throw std::runtime_error(std::string("FileDeltaJournal: lseek failed: ") + std::strerror(errno));
    }
    out.clear();
    if (st.st_size > 0) out.reserve(size_t(st.st_size));
    uint8_t buf[8192];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("FileDeltaJournal: read failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        out.insert(out.end(), buf, buf + size_t(n));
    }
}

inline void fsync_fd(int fd) {
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("FileDeltaJournal: fsync failed: ") + std::strerror(errno));
    }
}

inline void ftruncate_fd(int fd, off_t length) {
    while (::ftruncate(fd, length) != 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("FileDeltaJournal: ftruncate failed: ") + std::strerror(errno));
    }
}

inline void fsync_parent_dir(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    const std::string dir = (slash == std::string::npos)
                                ? "."
                                : (slash == 0u ? "/" : file_path.substr(0, slash));
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) {
        throw std::runtime_error(std::string("FileDeltaJournal: open parent dir failed: ") + std::strerror(errno));
    }
    try {
        fsync_fd(dfd);
    } catch (...) {
        ::close(dfd);
        throw;
    }
    ::close(dfd);
}

} // namespace posix_io

// ============================================================================
// Durable POSIX File-Backed CVAS Delta Journal (FileDeltaJournal)
// - Uses the exact same little-endian GNOJ framed wire format as GnoDeltaJournal.
// - Every append_checkpoint / append_cow_delta executes write() + fsync().
// - recover() replays verified records, truncates + fsyncs torn tails on disk,
//   and fails closed (without truncation or publication) on interior corruption.
// - compact() writes fresh checkpoints to a sibling temp file, fsyncs tmp_fd,
//   atomically rename()s over the journal path, fsyncs the parent directory,
//   and reopens the journal descriptor on the new inode.
// ============================================================================
class FileDeltaJournal {
public:
    FileDeltaJournal() = default;
    ~FileDeltaJournal() { close(); }

    FileDeltaJournal(const FileDeltaJournal&) = delete;
    FileDeltaJournal& operator=(const FileDeltaJournal&) = delete;

    FileDeltaJournal(FileDeltaJournal&& o) noexcept : path_(std::move(o.path_)), fd_(o.fd_) {
        o.fd_ = -1;
    }
    FileDeltaJournal& operator=(FileDeltaJournal&& o) noexcept {
        if (this != &o) {
            close();
            path_ = std::move(o.path_);
            fd_ = o.fd_;
            o.fd_ = -1;
        }
        return *this;
    }

    void open_or_create(const std::string& path) {
        close();
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: open_or_create failed: ") +
                                     std::strerror(errno));
        }
        if (::lseek(fd, 0, SEEK_END) < 0) {
            ::close(fd);
            throw std::runtime_error(std::string("FileDeltaJournal: lseek end failed: ") +
                                     std::strerror(errno));
        }
        path_ = path;
        fd_ = fd;
    }

    void close() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool is_open() const noexcept { return fd_ >= 0; }
    const std::string& path() const noexcept { return path_; }

    size_t size_bytes() const {
        ensure_open();
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: fstat failed: ") +
                                     std::strerror(errno));
        }
        return st.st_size > 0 ? size_t(st.st_size) : 0u;
    }

    size_t append_checkpoint(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                             uint32_t object_tag) {
        ensure_open();
        const auto snap = adapter.export_snapshot(h, asid);
        const auto payload = wire::encode_checkpoint_payload(snap);
        std::vector<uint8_t> rec;
        wire::append_framed_record(rec, kRecordCheckpoint, object_tag, snap.content_version, payload);
        append_and_sync(rec);
        return rec.size();
    }

    size_t append_cow_delta(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                            uint32_t object_tag, uint32_t page_idx) {
        ensure_open();
        const auto page = adapter.export_page(h, asid, page_idx);
        const uint32_t ver = adapter.object_version(h, asid);
        const auto payload = wire::encode_cow_delta_payload(page_idx, page);
        std::vector<uint8_t> rec;
        wire::append_framed_record(rec, kRecordCowDelta, object_tag, ver, payload);
        append_and_sync(rec);
        return rec.size();
    }

    JournalRecoveryStats recover(GnoCvasAdapter& adapter) {
        ensure_open();
        GnoDeltaJournal mem;
        posix_io::read_all_from_start(fd_, mem.mutable_bytes());
        const auto stats = mem.replay_into(adapter);
        if (stats.repaired_torn_tail) {
            posix_io::ftruncate_fd(fd_, off_t(stats.valid_bytes));
            posix_io::fsync_fd(fd_);
        }
        if (::lseek(fd_, 0, SEEK_END) < 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: lseek end failed: ") +
                                     std::strerror(errno));
        }
        return stats;
    }

    size_t compact(uint64_t replay_arena_capacity = (16ULL << 20)) {
        ensure_open();
        GnoDeltaJournal mem;
        posix_io::read_all_from_start(fd_, mem.mutable_bytes());
        (void)replay_arena_capacity;
        const size_t compacted_bytes = mem.compact();

        const std::string tmp_path = path_ + ".compact.tmp";
        const int tmp_fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (tmp_fd < 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: open temp file failed: ") +
                                     std::strerror(errno));
        }
        try {
            if (!mem.bytes().empty()) {
                posix_io::write_all(tmp_fd, mem.bytes().data(), mem.bytes().size());
            }
            posix_io::fsync_fd(tmp_fd);
        } catch (...) {
            ::close(tmp_fd);
            std::remove(tmp_path.c_str());
            throw;
        }
        if (::close(tmp_fd) != 0) {
            std::remove(tmp_path.c_str());
            throw std::runtime_error(std::string("FileDeltaJournal: close temp file failed: ") +
                                     std::strerror(errno));
        }
        if (::rename(tmp_path.c_str(), path_.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            throw std::runtime_error(std::string("FileDeltaJournal: atomic rename failed: ") +
                                     std::strerror(errno));
        }
        posix_io::fsync_parent_dir(path_);

        // Reopen journal descriptor on the newly renamed inode
        const int new_fd = ::open(path_.c_str(), O_RDWR, 0644);
        if (new_fd < 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: reopen after compact failed: ") +
                                     std::strerror(errno));
        }
        if (::lseek(new_fd, 0, SEEK_END) < 0) {
            ::close(new_fd);
            throw std::runtime_error(std::string("FileDeltaJournal: lseek end failed: ") +
                                     std::strerror(errno));
        }
        ::close(fd_);
        fd_ = new_fd;
        return compacted_bytes;
    }

    size_t compact(const GnoCvasAdapter& adapter) {
        const uint64_t cap = std::max<uint64_t>(16ULL << 20, adapter.arena_stats().capacity_bytes);
        return compact(cap);
    }

private:
    void ensure_open() const {
        if (fd_ < 0) throw std::logic_error("FileDeltaJournal: journal is not open");
    }

    void append_and_sync(const std::vector<uint8_t>& rec) {
        if (::lseek(fd_, 0, SEEK_END) < 0) {
            throw std::runtime_error(std::string("FileDeltaJournal: lseek end failed: ") +
                                     std::strerror(errno));
        }
        if (!rec.empty()) {
            posix_io::write_all(fd_, rec.data(), rec.size());
        }
        posix_io::fsync_fd(fd_);
    }

    std::string path_;
    int fd_ = -1;
};
#endif

} // namespace gno_journal
} // namespace nse
