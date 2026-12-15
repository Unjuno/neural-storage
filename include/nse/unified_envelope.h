#pragma once
#include "gno_cvas.h"
#include "gno_delta_journal.h"
#include "journal.h"
#include "storage.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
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
// Unified Crash-Consistent Single-Envelope Persistence (Phase A-D)
// ============================================================================
// Coordinates CVAS (`cvas.gnoj`), StorageService (`service.nsj`), and H8b
// persistent plan cache (`plans.sidecar`) under a single generation-stamped
// atomic manifest (`manifest.nseenv`, magic `NSEENV01`, explicit little-endian).
//
// Manifest binary wire format (92 bytes, explicit little-endian):
//   Header (64 B):
//     [0..7]   magic              = "NSEENV01"
//     [8..11]  version            = 1
//     [12..15] flags              = bit 0: has_sidecar, bit 1: compacted_epoch
//     [16..23] epoch              = 64-bit monotonic generation counter (>= 1)
//     [24..31] cvas_valid_bytes   = committed CVAS journal valid-byte watermark
//     [32..39] svc_valid_bytes    = committed StorageService journal watermark
//     [40..47] sidecar_bytes      = committed plans.sidecar byte length
//     [48..51] sidecar_crc32      = committed plans.sidecar CRC-32
//     [52..55] payload_bytes      = 24
//     [56..59] reserved           = 0
//     [60..63] header_crc32       = CRC-32 over [0..59]
//   Payload (24 B):
//     [64..71] svc_journal_seq    = committed StorageService journal sequence
//     [72..75] cvas_prefix_crc32  = CRC-32 of cvas.gnoj[0..cvas_valid_bytes)
//     [76..79] svc_prefix_crc32   = CRC-32 of service.nsj[0..svc_valid_bytes)
//     [80..83] sidecar_plan_count = cached structured plan count at commit
//     [84..87] reserved1          = 0
//   Trailer (4 B):
//     [88..91] full_crc32         = CRC-32 over [0..87] (header + payload)
//
// Crash-consistency invariants:
// 1. commit_epoch() flushes & fsyncs cvas.gnoj, service.nsj, and plans.sidecar
//    FIRST, then writes manifest.nseenv.tmp -> fsync(tmp_fd) -> close() ->
//    atomic rename() -> fsync(dir_fd).
// 2. recover_all() verifies manifest.nseenv (dual CRC-32; fails closed on any
//    corruption without publishing handles), ignores orphan manifest.nseenv.tmp,
//    truncates any uncommitted post-manifest tail bytes in cvas.gnoj and
//    service.nsj to the committed watermarks, verifies prefix CRCs, restores
//    both stores in exact lockstep epoch parity, and loads plans.sidecar iff
//    its size and CRC-32 match the manifest (gracefully degrading to cold
//    prepare with sidecar_degraded = true if missing or corrupted).
// 3. compact_all() writes compacted cvas.gnoj.compact.tmp, service.nsj.compact.tmp,
//    and refreshed plans.sidecar.compact.tmp with fsync, creates O(1) POSIX
//    hardlink backups (.bak) before replacing live files, and switches atomically
//    via a new manifest.nseenv epoch. A crash before manifest rename restores the
//    prior committed epoch via .bak; a crash after manifest rename recovers the
//    new compacted epoch.

namespace envelope_wire {

constexpr std::array<uint8_t, 8> kManifestMagic = {'N', 'S', 'E', 'E', 'N', 'V', '0', '1'};
constexpr uint32_t kManifestVersion = 1u;
constexpr uint32_t kManifestHeaderCoreBytes = 60u;
constexpr uint32_t kManifestHeaderBytes = 64u;
constexpr uint32_t kManifestPayloadBytes = 24u;
constexpr uint32_t kManifestTrailerBytes = 4u;
constexpr uint32_t kManifestTotalBytes =
    kManifestHeaderBytes + kManifestPayloadBytes + kManifestTrailerBytes; // 92 B

constexpr uint32_t kManifestFlagHasSidecar = 1u << 0;
constexpr uint32_t kManifestFlagCompacted = 1u << 1;

} // namespace envelope_wire

struct EnvelopeManifest {
    uint32_t version = envelope_wire::kManifestVersion;
    uint32_t flags = 0;
    uint64_t epoch = 0;
    uint64_t cvas_valid_bytes = 0;
    uint64_t svc_valid_bytes = 0;
    uint64_t sidecar_bytes = 0;
    uint32_t sidecar_crc32 = 0;
    uint64_t svc_journal_sequence = 0;
    uint32_t cvas_prefix_crc32 = 0;
    uint32_t svc_prefix_crc32 = 0;
    uint32_t sidecar_plan_count = 0;
};

struct EnvelopeCommitStats {
    uint64_t epoch = 0;
    uint64_t cvas_valid_bytes = 0;
    uint64_t svc_valid_bytes = 0;
    uint64_t svc_journal_sequence = 0;
    uint64_t sidecar_bytes = 0;
    uint32_t sidecar_crc32 = 0;
    uint64_t manifest_bytes = 0;
    uint64_t total_envelope_bytes = 0;
    bool compacted = false;
};

struct EnvelopeRecoveryStats {
    uint64_t recovered_epoch = 0;
    uint64_t cvas_valid_bytes = 0;
    uint64_t svc_valid_bytes = 0;
    uint64_t svc_journal_sequence = 0;
    uint64_t cvas_discarded_tail_bytes = 0;
    uint64_t svc_discarded_tail_bytes = 0;
    bool cvas_truncated_uncommitted_tail = false;
    bool svc_truncated_uncommitted_tail = false;
    bool restored_from_compaction_backup = false;
    bool sidecar_degraded = false;
    gno_journal::JournalRecoveryStats cvas_stats{};
    PlanCacheLoadStats sidecar_stats{};
};

struct EnvelopeCompactStats {
    uint64_t new_epoch = 0;
    uint64_t cvas_bytes_before = 0;
    uint64_t cvas_bytes_after = 0;
    uint64_t svc_bytes_before = 0;
    uint64_t svc_bytes_after = 0;
    uint64_t sidecar_bytes = 0;
    uint64_t total_bytes_before = 0;
    uint64_t total_bytes_after = 0;
};

namespace envelope_detail {

inline std::vector<uint8_t> encode_manifest(const EnvelopeManifest& m) {
    std::vector<uint8_t> buf(envelope_wire::kManifestTotalBytes, 0u);
    std::memcpy(buf.data(), envelope_wire::kManifestMagic.data(), 8u);
    gno_wire::put_u32(buf.data() + 8u, m.version);
    gno_wire::put_u32(buf.data() + 12u, m.flags);
    gno_wire::put_u64(buf.data() + 16u, m.epoch);
    gno_wire::put_u64(buf.data() + 24u, m.cvas_valid_bytes);
    gno_wire::put_u64(buf.data() + 32u, m.svc_valid_bytes);
    gno_wire::put_u64(buf.data() + 40u, m.sidecar_bytes);
    gno_wire::put_u32(buf.data() + 48u, m.sidecar_crc32);
    gno_wire::put_u32(buf.data() + 52u, envelope_wire::kManifestPayloadBytes);
    gno_wire::put_u32(buf.data() + 56u, 0u);
    const uint32_t hcrc = crc32(buf.data(), envelope_wire::kManifestHeaderCoreBytes);
    gno_wire::put_u32(buf.data() + 60u, hcrc);

    gno_wire::put_u64(buf.data() + 64u, m.svc_journal_sequence);
    gno_wire::put_u32(buf.data() + 72u, m.cvas_prefix_crc32);
    gno_wire::put_u32(buf.data() + 76u, m.svc_prefix_crc32);
    gno_wire::put_u32(buf.data() + 80u, m.sidecar_plan_count);
    gno_wire::put_u32(buf.data() + 84u, 0u);

    const uint32_t fcrc =
        crc32(buf.data(), envelope_wire::kManifestHeaderBytes + envelope_wire::kManifestPayloadBytes);
    gno_wire::put_u32(buf.data() + 88u, fcrc);
    return buf;
}

inline bool decode_manifest(const std::vector<uint8_t>& buf, EnvelopeManifest& out) {
    if (buf.size() != envelope_wire::kManifestTotalBytes) return false;
    if (std::memcmp(buf.data(), envelope_wire::kManifestMagic.data(), 8u) != 0) return false;

    const uint32_t version = gno_wire::get_u32(buf.data() + 8u);
    const uint32_t flags = gno_wire::get_u32(buf.data() + 12u);
    const uint64_t epoch = gno_wire::get_u64(buf.data() + 16u);
    const uint64_t cvas_valid = gno_wire::get_u64(buf.data() + 24u);
    const uint64_t svc_valid = gno_wire::get_u64(buf.data() + 32u);
    const uint64_t sidecar_len = gno_wire::get_u64(buf.data() + 40u);
    const uint32_t sidecar_crc = gno_wire::get_u32(buf.data() + 48u);
    const uint32_t payload_len = gno_wire::get_u32(buf.data() + 52u);
    const uint32_t reserved0 = gno_wire::get_u32(buf.data() + 56u);
    const uint32_t stored_hcrc = gno_wire::get_u32(buf.data() + 60u);

    const uint32_t calc_hcrc = crc32(buf.data(), envelope_wire::kManifestHeaderCoreBytes);
    if (stored_hcrc != calc_hcrc) return false;

    const uint32_t stored_fcrc = gno_wire::get_u32(buf.data() + 88u);
    const uint32_t calc_fcrc =
        crc32(buf.data(), envelope_wire::kManifestHeaderBytes + envelope_wire::kManifestPayloadBytes);
    if (stored_fcrc != calc_fcrc) return false;

    if (version != envelope_wire::kManifestVersion) return false;
    if (payload_len != envelope_wire::kManifestPayloadBytes) return false;
    if (reserved0 != 0u) return false;
    if (epoch == 0u) return false;
    if ((flags & ~(envelope_wire::kManifestFlagHasSidecar | envelope_wire::kManifestFlagCompacted)) != 0u) {
        return false;
    }

    const uint64_t svc_seq = gno_wire::get_u64(buf.data() + 64u);
    const uint32_t cvas_crc = gno_wire::get_u32(buf.data() + 72u);
    const uint32_t svc_crc = gno_wire::get_u32(buf.data() + 76u);
    const uint32_t plan_cnt = gno_wire::get_u32(buf.data() + 80u);
    const uint32_t reserved1 = gno_wire::get_u32(buf.data() + 84u);
    if (reserved1 != 0u) return false;

    out.version = version;
    out.flags = flags;
    out.epoch = epoch;
    out.cvas_valid_bytes = cvas_valid;
    out.svc_valid_bytes = svc_valid;
    out.sidecar_bytes = sidecar_len;
    out.sidecar_crc32 = sidecar_crc;
    out.svc_journal_sequence = svc_seq;
    out.cvas_prefix_crc32 = cvas_crc;
    out.svc_prefix_crc32 = svc_crc;
    out.sidecar_plan_count = plan_cnt;
    return true;
}

#if defined(__unix__) || defined(__APPLE__)

inline void fsync_dir_path(const std::filesystem::path& dir) {
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: open dir failed: ") +
                                 std::strerror(errno));
    }
    try {
        gno_journal::posix_io::fsync_fd(dfd);
    } catch (...) {
        ::close(dfd);
        throw;
    }
    ::close(dfd);
}

inline void fsync_file_path(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: open for fsync failed: ") +
                                 std::strerror(errno));
    }
    try {
        gno_journal::posix_io::fsync_fd(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}

inline bool read_file_bytes(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    out.clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    try {
        gno_journal::posix_io::read_all_from_start(fd, out);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return true;
}

inline bool read_file_prefix_crc(const std::filesystem::path& path, uint64_t prefix_len,
                                 uint64_t& out_actual_size, uint32_t& out_crc) {
    out_actual_size = 0;
    out_crc = crc32(nullptr, 0u);
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    out_actual_size = st.st_size > 0 ? uint64_t(st.st_size) : 0u;
    if (out_actual_size < prefix_len) {
        ::close(fd);
        return false;
    }
    if (prefix_len == 0u) {
        ::close(fd);
        return true;
    }

    std::vector<uint8_t> buf(static_cast<size_t>(prefix_len));
    size_t got = 0;
    while (got < buf.size()) {
        const ssize_t n = ::read(fd, buf.data() + got, buf.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) {
            ::close(fd);
            return false;
        }
        got += size_t(n);
    }
    ::close(fd);
    out_crc = crc32(buf.data(), buf.size());
    return true;
}

inline void write_file_sync(const std::filesystem::path& path, const uint8_t* data, size_t len) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: open write failed: ") +
                                 std::strerror(errno));
    }
    try {
        if (len > 0u) gno_journal::posix_io::write_all(fd, data, len);
        gno_journal::posix_io::fsync_fd(fd);
    } catch (...) {
        ::close(fd);
        std::remove(path.c_str());
        throw;
    }
    if (::close(fd) != 0) {
        std::remove(path.c_str());
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: close failed: ") +
                                 std::strerror(errno));
    }
}

inline void atomic_write_file(const std::filesystem::path& target_path,
                              const std::filesystem::path& tmp_path,
                              const std::filesystem::path& dir_path,
                              const uint8_t* data, size_t len) {
    write_file_sync(tmp_path, data, len);
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: atomic rename failed: ") +
                                 std::strerror(errno));
    }
    fsync_dir_path(dir_path);
}

inline void truncate_and_sync(const std::filesystem::path& path, uint64_t target_len) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: open for truncate failed: ") +
                                 std::strerror(errno));
    }
    try {
        gno_journal::posix_io::ftruncate_fd(fd, off_t(target_len));
        gno_journal::posix_io::fsync_fd(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}

inline void hardlink_backup(const std::filesystem::path& src, const std::filesystem::path& bak) {
    std::error_code ec;
    std::filesystem::remove(bak, ec);
    if (!std::filesystem::exists(src, ec)) return;
    if (::link(src.c_str(), bak.c_str()) != 0) {
        throw std::runtime_error(std::string("UnifiedStorageEnvelope: hardlink backup failed: ") +
                                 std::strerror(errno));
    }
}

#endif // POSIX

} // namespace envelope_detail

#if defined(__unix__) || defined(__APPLE__)
class UnifiedStorageEnvelope {
public:
    UnifiedStorageEnvelope() = default;
    ~UnifiedStorageEnvelope() { close(); }

    UnifiedStorageEnvelope(const UnifiedStorageEnvelope&) = delete;
    UnifiedStorageEnvelope& operator=(const UnifiedStorageEnvelope&) = delete;
    UnifiedStorageEnvelope(UnifiedStorageEnvelope&&) noexcept = default;
    UnifiedStorageEnvelope& operator=(UnifiedStorageEnvelope&&) noexcept = default;

    void open_or_create(const std::filesystem::path& dir_path) {
        close();
        if (dir_path.empty()) {
            throw std::invalid_argument("UnifiedStorageEnvelope: empty directory path");
        }
        std::filesystem::create_directories(dir_path);
        envelope_detail::fsync_dir_path(dir_path);

        dir_path_ = dir_path;
        cvas_path_ = dir_path / "cvas.gnoj";
        svc_path_ = dir_path / "service.nsj";
        sidecar_path_ = dir_path / "plans.sidecar";
        manifest_path_ = dir_path / "manifest.nseenv";
        manifest_tmp_path_ = dir_path / "manifest.nseenv.tmp";

        cvas_journal_.open_or_create(cvas_path_.string());
        open_ = true;
        current_epoch_ = 0u;

        // Opportunistically read current epoch if a valid manifest already exists.
        // Corrupted manifests are intentionally left for recover_all() to fail closed.
        std::vector<uint8_t> mbytes;
        if (envelope_detail::read_file_bytes(manifest_path_, mbytes)) {
            EnvelopeManifest m{};
            if (envelope_detail::decode_manifest(mbytes, m)) {
                current_epoch_ = m.epoch;
            }
        }
    }

    void close() noexcept {
        cvas_journal_.close();
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    uint64_t current_epoch() const noexcept { return current_epoch_; }

    const std::filesystem::path& dir_path() const noexcept { return dir_path_; }
    const std::filesystem::path& cvas_journal_path() const noexcept { return cvas_path_; }
    const std::filesystem::path& service_journal_path() const noexcept { return svc_path_; }
    const std::filesystem::path& sidecar_path() const noexcept { return sidecar_path_; }
    const std::filesystem::path& manifest_path() const noexcept { return manifest_path_; }
    const std::filesystem::path& manifest_tmp_path() const noexcept { return manifest_tmp_path_; }

    gno_journal::FileDeltaJournal& cvas_journal() {
        ensure_open();
        return cvas_journal_;
    }
    const gno_journal::FileDeltaJournal& cvas_journal() const {
        ensure_open();
        return cvas_journal_;
    }

    // Forwarding helpers for CVAS checkpoint and CoW delta logging
    size_t append_cvas_checkpoint(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                                  uint32_t object_tag) {
        ensure_open();
        return cvas_journal_.append_checkpoint(adapter, h, asid, object_tag);
    }

    size_t append_cvas_cow_delta(const GnoCvasAdapter& adapter, GnoHandle h, uint32_t asid,
                                 uint32_t object_tag, uint32_t page_idx) {
        ensure_open();
        return cvas_journal_.append_cow_delta(adapter, h, asid, object_tag, page_idx);
    }

    // Reads and validates the committed manifest on disk without modifying state.
    EnvelopeManifest read_manifest() const {
        ensure_open();
        std::vector<uint8_t> mbytes;
        if (!envelope_detail::read_file_bytes(manifest_path_, mbytes)) {
            throw std::runtime_error("UnifiedStorageEnvelope: manifest.nseenv missing or unreadable");
        }
        EnvelopeManifest m{};
        if (!envelope_detail::decode_manifest(mbytes, m)) {
            throw std::runtime_error("UnifiedStorageEnvelope: manifest.nseenv failed CRC/format check");
        }
        return m;
    }

    // Flushes & fsyncs cvas.gnoj, service.nsj, and plans.sidecar FIRST, then
    // atomically commits manifest.nseenv with the next monotonic epoch.
    EnvelopeCommitStats commit_epoch(const GnoCvasAdapter& cvas_adapter,
                                     const StorageService& storage_service) {
        ensure_open();
        (void)cvas_adapter;

        // 1. Sync & watermark cvas.gnoj
        envelope_detail::fsync_file_path(cvas_path_);
        uint64_t cvas_size = cvas_journal_.size_bytes();
        uint64_t actual_cvas = 0;
        uint32_t cvas_crc = crc32(nullptr, 0u);
        if (!envelope_detail::read_file_prefix_crc(cvas_path_, cvas_size, actual_cvas, cvas_crc)) {
            throw std::runtime_error("UnifiedStorageEnvelope: failed to checksum cvas.gnoj");
        }

        // 2. Sync & watermark service.nsj (create header-only journal if absent)
        std::error_code ec;
        uint64_t svc_seq = storage_service.journal_sequence();
        if (!std::filesystem::exists(svc_path_, ec)) {
            const auto opts = storage_service.options();
            const uint64_t metadata =
                64u + uint64_t(opts.max_objects) * (40u + uint64_t(opts.max_grants) * 16u);
            SnapshotJournal tmp_j(svc_path_, opts.arena_bytes + metadata);
            const auto state_bytes = storage_service.serialize_state();
            if (!state_bytes.empty()) {
                tmp_j.append(state_bytes);
            }
            svc_seq = tmp_j.sequence();
        }
        envelope_detail::fsync_file_path(svc_path_);
        const uint64_t svc_size = uint64_t(std::filesystem::file_size(svc_path_));
        uint64_t actual_svc = 0;
        uint32_t svc_crc = crc32(nullptr, 0u);
        if (!envelope_detail::read_file_prefix_crc(svc_path_, svc_size, actual_svc, svc_crc)) {
            throw std::runtime_error("UnifiedStorageEnvelope: failed to checksum service.nsj");
        }

        // 3. Serialize & atomically persist plans.sidecar
        const auto sidecar_bytes = storage_service.serialize_plan_cache();
        const uint32_t sidecar_crc =
            crc32(sidecar_bytes.empty() ? nullptr : sidecar_bytes.data(), sidecar_bytes.size());
        const auto sidecar_tmp = dir_path_ / "plans.sidecar.tmp";
        envelope_detail::atomic_write_file(sidecar_path_, sidecar_tmp, dir_path_,
                                           sidecar_bytes.empty() ? nullptr : sidecar_bytes.data(),
                                           sidecar_bytes.size());

        // 4. Atomically commit manifest.nseenv via manifest.nseenv.tmp -> fsync -> rename -> dir fsync
        EnvelopeManifest m{};
        m.version = envelope_wire::kManifestVersion;
        m.flags = envelope_wire::kManifestFlagHasSidecar;
        m.epoch = current_epoch_ + 1u;
        m.cvas_valid_bytes = cvas_size;
        m.svc_valid_bytes = svc_size;
        m.sidecar_bytes = sidecar_bytes.size();
        m.sidecar_crc32 = sidecar_crc;
        m.svc_journal_sequence = svc_seq;
        m.cvas_prefix_crc32 = cvas_crc;
        m.svc_prefix_crc32 = svc_crc;
        m.sidecar_plan_count = uint32_t(storage_service.prepared_cache_entries());

        const auto encoded = envelope_detail::encode_manifest(m);
        envelope_detail::atomic_write_file(manifest_path_, manifest_tmp_path_, dir_path_,
                                           encoded.data(), encoded.size());
        current_epoch_ = m.epoch;

        EnvelopeCommitStats st{};
        st.epoch = m.epoch;
        st.cvas_valid_bytes = m.cvas_valid_bytes;
        st.svc_valid_bytes = m.svc_valid_bytes;
        st.svc_journal_sequence = m.svc_journal_sequence;
        st.sidecar_bytes = m.sidecar_bytes;
        st.sidecar_crc32 = m.sidecar_crc32;
        st.manifest_bytes = encoded.size();
        st.total_envelope_bytes =
            m.cvas_valid_bytes + m.svc_valid_bytes + m.sidecar_bytes + encoded.size();
        st.compacted = false;
        return st;
    }

    // Atomically compacts BOTH cvas.gnoj and service.nsj + refreshes plans.sidecar
    // and commits a new manifest epoch. Uses O(1) POSIX hardlink backups so a crash
    // mid-compaction cleanly restores either the prior or new committed epoch.
    EnvelopeCompactStats compact_all(GnoCvasAdapter& cvas_adapter, StorageService& storage_service) {
        ensure_open();
        (void)cvas_adapter;

        std::error_code ec;
        const uint64_t cvas_before = cvas_journal_.size_bytes();
        const uint64_t svc_before =
            std::filesystem::exists(svc_path_, ec) ? uint64_t(std::filesystem::file_size(svc_path_)) : 0u;
        const uint64_t sidecar_before =
            std::filesystem::exists(sidecar_path_, ec)
                ? uint64_t(std::filesystem::file_size(sidecar_path_))
                : 0u;
        const uint64_t manifest_before =
            std::filesystem::exists(manifest_path_, ec)
                ? uint64_t(std::filesystem::file_size(manifest_path_))
                : 0u;

        // 1. Stage compacted cvas.gnoj.compact.tmp
        const auto cvas_tmp = dir_path_ / "cvas.gnoj.compact.tmp";
        std::vector<uint8_t> cvas_raw;
        (void)envelope_detail::read_file_bytes(cvas_path_, cvas_raw);
        gno_journal::GnoDeltaJournal mem_cvas;
        mem_cvas.mutable_bytes() = std::move(cvas_raw);
        if (!mem_cvas.bytes().empty()) {
            (void)mem_cvas.compact();
        }
        envelope_detail::write_file_sync(
            cvas_tmp, mem_cvas.bytes().empty() ? nullptr : mem_cvas.bytes().data(),
            mem_cvas.bytes().size());
        const uint64_t cvas_after = mem_cvas.bytes().size();
        const uint32_t cvas_crc = crc32(
            mem_cvas.bytes().empty() ? nullptr : mem_cvas.bytes().data(), mem_cvas.bytes().size());

        // 2. Stage compacted service.nsj.compact.tmp (single latest snapshot, sequence = 1)
        const auto svc_tmp = dir_path_ / "service.nsj.compact.tmp";
        std::filesystem::remove(svc_tmp, ec);
        const auto opts = storage_service.options();
        const uint64_t metadata =
            64u + uint64_t(opts.max_objects) * (40u + uint64_t(opts.max_grants) * 16u);
        const auto state_bytes = storage_service.serialize_state();
        uint64_t new_svc_seq = 0;
        {
            SnapshotJournal tmp_j(svc_tmp, opts.arena_bytes + metadata);
            tmp_j.append(state_bytes);
            new_svc_seq = tmp_j.sequence();
        }
        const uint64_t svc_after = uint64_t(std::filesystem::file_size(svc_tmp));
        uint64_t actual_svc_tmp = 0;
        uint32_t svc_crc = crc32(nullptr, 0u);
        if (!envelope_detail::read_file_prefix_crc(svc_tmp, svc_after, actual_svc_tmp, svc_crc)) {
            std::filesystem::remove(cvas_tmp, ec);
            std::filesystem::remove(svc_tmp, ec);
            throw std::runtime_error("UnifiedStorageEnvelope: failed to checksum compacted service.nsj");
        }

        // 3. Stage refreshed plans.sidecar.compact.tmp
        const auto sidecar_tmp = dir_path_ / "plans.sidecar.compact.tmp";
        const auto sidecar_bytes = storage_service.serialize_plan_cache();
        const uint32_t sidecar_crc =
            crc32(sidecar_bytes.empty() ? nullptr : sidecar_bytes.data(), sidecar_bytes.size());
        envelope_detail::write_file_sync(
            sidecar_tmp, sidecar_bytes.empty() ? nullptr : sidecar_bytes.data(),
            sidecar_bytes.size());

        // 4. Create O(1) hardlink backups of live journals before swap
        const auto cvas_bak = dir_path_ / "cvas.gnoj.bak";
        const auto svc_bak = dir_path_ / "service.nsj.bak";
        envelope_detail::hardlink_backup(cvas_path_, cvas_bak);
        envelope_detail::hardlink_backup(svc_path_, svc_bak);
        envelope_detail::fsync_dir_path(dir_path_);

        // 5. Detach live descriptors, swap compacted files, and atomically commit manifest
        cvas_journal_.close();
        storage_service.detach_journal();

        if (::rename(cvas_tmp.c_str(), cvas_path_.c_str()) != 0 ||
            ::rename(svc_tmp.c_str(), svc_path_.c_str()) != 0 ||
            ::rename(sidecar_tmp.c_str(), sidecar_path_.c_str()) != 0) {
            throw std::runtime_error(std::string("UnifiedStorageEnvelope: compact rename failed: ") +
                                     std::strerror(errno));
        }
        envelope_detail::fsync_dir_path(dir_path_);

        EnvelopeManifest m{};
        m.version = envelope_wire::kManifestVersion;
        m.flags = envelope_wire::kManifestFlagHasSidecar | envelope_wire::kManifestFlagCompacted;
        m.epoch = current_epoch_ + 1u;
        m.cvas_valid_bytes = cvas_after;
        m.svc_valid_bytes = svc_after;
        m.sidecar_bytes = sidecar_bytes.size();
        m.sidecar_crc32 = sidecar_crc;
        m.svc_journal_sequence = new_svc_seq;
        m.cvas_prefix_crc32 = cvas_crc;
        m.svc_prefix_crc32 = svc_crc;
        m.sidecar_plan_count = uint32_t(storage_service.prepared_cache_entries());

        const auto encoded = envelope_detail::encode_manifest(m);
        envelope_detail::atomic_write_file(manifest_path_, manifest_tmp_path_, dir_path_,
                                           encoded.data(), encoded.size());
        current_epoch_ = m.epoch;

        // 6. Remove hardlink backups and reattach live descriptors on the new inodes
        std::filesystem::remove(cvas_bak, ec);
        std::filesystem::remove(svc_bak, ec);
        envelope_detail::fsync_dir_path(dir_path_);

        cvas_journal_.open_or_create(cvas_path_.string());
        storage_service.attach_journal(svc_path_);

        EnvelopeCompactStats st{};
        st.new_epoch = m.epoch;
        st.cvas_bytes_before = cvas_before;
        st.cvas_bytes_after = cvas_after;
        st.svc_bytes_before = svc_before;
        st.svc_bytes_after = svc_after;
        st.sidecar_bytes = sidecar_bytes.size();
        st.total_bytes_before = cvas_before + svc_before + sidecar_before + manifest_before;
        st.total_bytes_after = cvas_after + svc_after + sidecar_bytes.size() + encoded.size();
        return st;
    }

    // Zero-skew crash recovery:
    // - Verifies manifest.nseenv (dual CRC-32; fails closed on corruption without
    //   publishing any handles).
    // - Ignores orphan manifest.nseenv.tmp.
    // - Restores prior epoch from .bak if a crash occurred mid-compaction.
    // - Truncates any uncommitted post-manifest tail bytes in cvas.gnoj and
    //   service.nsj to the committed watermarks and verifies prefix CRCs.
    // - Loads plans.sidecar iff its length and CRC-32 match the manifest;
    //   otherwise sets sidecar_degraded = true and falls back to cold prepare.
    EnvelopeRecoveryStats recover_all(GnoCvasAdapter& cvas_adapter,
                                      StorageService& storage_service) {
        ensure_open();

        // 1. Verify committed manifest FIRST (fail-closed before touching any state)
        const EnvelopeManifest m = read_manifest();
        const StorageOptions opts = storage_service.options();

        EnvelopeRecoveryStats stats{};
        stats.recovered_epoch = m.epoch;
        stats.cvas_valid_bytes = m.cvas_valid_bytes;
        stats.svc_valid_bytes = m.svc_valid_bytes;
        stats.svc_journal_sequence = m.svc_journal_sequence;

        // 2. Verify cvas.gnoj & service.nsj against manifest watermarks + prefix CRCs
        //    (checking .bak fallback if a crash occurred mid-compaction before manifest swap)
        const auto cvas_bak = dir_path_ / "cvas.gnoj.bak";
        const auto svc_bak = dir_path_ / "service.nsj.bak";

        bool cvas_use_bak = false;
        uint64_t cvas_actual_size = 0;
        if (!verify_store_candidate(cvas_path_, cvas_bak, m.cvas_valid_bytes, m.cvas_prefix_crc32,
                                    cvas_use_bak, cvas_actual_size)) {
            throw std::runtime_error(
                "UnifiedStorageEnvelope: cvas.gnoj failed committed watermark/CRC verification");
        }

        bool svc_use_bak = false;
        uint64_t svc_actual_size = 0;
        if (!verify_store_candidate(svc_path_, svc_bak, m.svc_valid_bytes, m.svc_prefix_crc32,
                                    svc_use_bak, svc_actual_size)) {
            throw std::runtime_error(
                "UnifiedStorageEnvelope: service.nsj failed committed watermark/CRC verification");
        }

        // 3. Reconcile on-disk files (restore .bak if needed, truncate uncommitted tails)
        cvas_journal_.close();
        storage_service.detach_journal();

        if (cvas_use_bak) {
            if (::rename(cvas_bak.c_str(), cvas_path_.c_str()) != 0) {
                throw std::runtime_error("UnifiedStorageEnvelope: failed to restore cvas.gnoj.bak");
            }
            envelope_detail::fsync_dir_path(dir_path_);
            stats.restored_from_compaction_backup = true;
        }
        if (svc_use_bak) {
            if (::rename(svc_bak.c_str(), svc_path_.c_str()) != 0) {
                throw std::runtime_error("UnifiedStorageEnvelope: failed to restore service.nsj.bak");
            }
            envelope_detail::fsync_dir_path(dir_path_);
            stats.restored_from_compaction_backup = true;
        }

        if (cvas_actual_size > m.cvas_valid_bytes) {
            envelope_detail::truncate_and_sync(cvas_path_, m.cvas_valid_bytes);
            stats.cvas_truncated_uncommitted_tail = true;
            stats.cvas_discarded_tail_bytes = cvas_actual_size - m.cvas_valid_bytes;
        }
        if (svc_actual_size > m.svc_valid_bytes) {
            envelope_detail::truncate_and_sync(svc_path_, m.svc_valid_bytes);
            stats.svc_truncated_uncommitted_tail = true;
            stats.svc_discarded_tail_bytes = svc_actual_size - m.svc_valid_bytes;
        }

        // 4. Recover StorageService in-place (reuses pre-allocated empty arena for <1 ms warm recovery)
        (void)opts;
        storage_service.recover_from_journal(svc_path_, m.svc_journal_sequence);

        // 5. Recover CVAS journal into cvas_adapter
        cvas_journal_.open_or_create(cvas_path_.string());
        if (m.cvas_valid_bytes > 0u) {
            stats.cvas_stats = cvas_journal_.recover(cvas_adapter);
        }

        // 6. Verify & load plans.sidecar if exact size + CRC-32 match; otherwise degrade gracefully
        if ((m.flags & envelope_wire::kManifestFlagHasSidecar) != 0u) {
            std::vector<uint8_t> sidecar_bytes;
            const bool exists = envelope_detail::read_file_bytes(sidecar_path_, sidecar_bytes);
            if (!exists || sidecar_bytes.size() != m.sidecar_bytes) {
                stats.sidecar_degraded = true;
            } else {
                const uint32_t calc_crc = crc32(
                    sidecar_bytes.empty() ? nullptr : sidecar_bytes.data(), sidecar_bytes.size());
                if (calc_crc != m.sidecar_crc32) {
                    stats.sidecar_degraded = true;
                } else {
                    stats.sidecar_stats = storage_service.load_plan_cache_bytes(sidecar_bytes);
                    if (!stats.sidecar_stats.header_valid || stats.sidecar_stats.skipped_corrupt > 0u) {
                        stats.sidecar_degraded = true;
                    }
                }
            }
        }

        // 7. Update envelope epoch
        current_epoch_ = m.epoch;

        // 8. Clean up any leftover compaction backup/temp files (manifest.nseenv.tmp ignored)
        std::error_code ec;
        std::filesystem::remove(cvas_bak, ec);
        std::filesystem::remove(svc_bak, ec);
        std::filesystem::remove(dir_path_ / "cvas.gnoj.compact.tmp", ec);
        std::filesystem::remove(dir_path_ / "service.nsj.compact.tmp", ec);
        std::filesystem::remove(dir_path_ / "plans.sidecar.compact.tmp", ec);

        return stats;
    }

private:
    void ensure_open() const {
        if (!open_) throw std::logic_error("UnifiedStorageEnvelope: envelope is not open");
    }

    static bool verify_store_candidate(const std::filesystem::path& live_path,
                                       const std::filesystem::path& bak_path,
                                       uint64_t expected_bytes, uint32_t expected_crc,
                                       bool& out_use_bak, uint64_t& out_actual_size) {
        out_use_bak = false;
        out_actual_size = 0;

        uint64_t live_size = 0;
        uint32_t live_crc = 0;
        if (envelope_detail::read_file_prefix_crc(live_path, expected_bytes, live_size, live_crc) &&
            live_crc == expected_crc) {
            out_actual_size = live_size;
            return true;
        }

        uint64_t bak_size = 0;
        uint32_t bak_crc = 0;
        if (envelope_detail::read_file_prefix_crc(bak_path, expected_bytes, bak_size, bak_crc) &&
            bak_crc == expected_crc) {
            out_use_bak = true;
            out_actual_size = bak_size;
            return true;
        }

        return false;
    }

    bool open_ = false;
    uint64_t current_epoch_ = 0;
    std::filesystem::path dir_path_;
    std::filesystem::path cvas_path_;
    std::filesystem::path svc_path_;
    std::filesystem::path sidecar_path_;
    std::filesystem::path manifest_path_;
    std::filesystem::path manifest_tmp_path_;
    gno_journal::FileDeltaJournal cvas_journal_;
};
#endif // POSIX

} // namespace nse
