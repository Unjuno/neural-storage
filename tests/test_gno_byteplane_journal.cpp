#include "nse/gno_delta_journal.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace {

std::vector<int64_t> dense_gemm_ref(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                    const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(A[size_t(r) * cols + c]));
            for (uint32_t k = 0; k < K; ++k) {
                Y[size_t(r) * K + k] += a * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

std::vector<uint8_t> make_bf16_like(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; i += 2) {
        out[i] = uint8_t((i >> 4) & 0x0Fu);
        if (i + 1 < n) {
            out[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
        }
    }
    return out;
}

void test_byteplane_direct_modes_and_corruption() {
    // 1. PeriodicRle (plane0) + ModeSparse (plane1): BF16-like
    {
        auto src = make_bf16_like(nse::kGnoPageSize, 101);
        std::vector<uint8_t> enc;
        NSE_CHECK(nse::gno_hybrid::encode_byte_plane_direct(src.data(), uint32_t(src.size()), enc));
        NSE_CHECK(enc.size() < 700u); // Much smaller than 4096 B
        std::array<uint8_t, nse::kGnoPageSize> dec{};
        NSE_CHECK(nse::gno_hybrid::decode_byte_plane_direct(enc.data(), enc.size(), dec.data(),
                                                         uint32_t(src.size())));
        NSE_CHECK(std::equal(src.begin(), src.end(), dec.begin()));

        // Corruption & truncation rejection
        NSE_CHECK(!nse::gno_hybrid::decode_byte_plane_direct(enc.data(), enc.size() - 1u, dec.data(),
                                                          uint32_t(src.size())));
        auto bad_hdr = enc;
        bad_hdr[0] = 0xFFu;
        NSE_CHECK(!nse::gno_hybrid::decode_byte_plane_direct(bad_hdr.data(), bad_hdr.size(), dec.data(),
                                                          uint32_t(src.size())));
    }

    // 2. RleRuns (long non-periodic runs on plane0) + RawPlane (random plane1)
    {
        std::vector<uint8_t> src(1023, 0); // Odd length!
        std::mt19937 rng(202);
        for (size_t i = 0; i < src.size(); ++i) {
            if ((i & 1u) == 0u) {
                src[i] = uint8_t((i / 70u) * 13u + 5u);
            } else {
                src[i] = uint8_t(rng() & 0xFFu);
            }
        }
        std::vector<uint8_t> enc;
        NSE_CHECK(nse::gno_hybrid::encode_byte_plane_direct(src.data(), uint32_t(src.size()), enc));
        std::vector<uint8_t> dec(src.size(), 0);
        NSE_CHECK(nse::gno_hybrid::decode_byte_plane_direct(enc.data(), enc.size(), dec.data(),
                                                         uint32_t(src.size())));
        NSE_CHECK(dec == src);
    }

    // 3. Incompressible both planes -> encode_byte_plane_direct returns false (never expands)
    {
        std::vector<uint8_t> rnd(nse::kGnoPageSize);
        std::mt19937 rng(303);
        for (auto& b : rnd) b = uint8_t(rng());
        std::vector<uint8_t> enc;
        NSE_CHECK(!nse::gno_hybrid::encode_byte_plane_direct(rnd.data(), uint32_t(rnd.size()), enc));
    }
}

void test_byteplane_direct_gemm_all_shapes() {
    struct Shape {
        uint32_t rows;
        uint32_t cols;
        uint32_t K;
    };
    const Shape shapes[] = {
        {1, 1, 1},
        {3, 5000, 4},   // odd cols > page size (page starts at odd & even col offsets)
        {17, 4097, 3},  // odd cols crossing page boundaries
        {64, 256, 16},  // aligned even cols, PeriodicRle identical-row fast path
        {256, 512, 8},  // benchmark BF16 shape
        {19, 313, 5},   // prime rows & prime cols
    };

    uint32_t seed = 400;
    for (const auto& sh : shapes) {
        const auto plain = make_bf16_like(size_t(sh.rows) * sh.cols, seed++);
        std::vector<uint8_t> X(size_t(sh.cols) * sh.K);
        std::mt19937 rng(seed + 999);
        for (auto& v : X) v = uint8_t(rng());

        nse::GnoCvasAdapter adapter(4ULL << 20);
        const auto h = adapter.admit_hybrid_object(0, plain, sh.rows, sh.cols,
                                                   nse::kGnoRightsAll, {}, {});
        const auto y_ref = dense_gemm_ref(plain, sh.rows, sh.cols, X, sh.K);

        const uint64_t jid = adapter.submit_gemm_job(h, 0, 0, X, sh.K);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        NSE_CHECK(rec && rec->published);
        NSE_CHECK(rec->output == y_ref);

        if (plain.size() >= 1024u) {
            const auto cs = adapter.object_codec_summary(h, 0);
            NSE_CHECK(cs.byte_plane_direct_pages > 0u);
            NSE_CHECK(adapter.telemetry().direct_byteplane_tiles > 0u);
        }

        // Also verify post-CoW exactness on page 0
        std::vector<uint8_t> cur = plain;
        const uint32_t p0len = uint32_t(std::min<size_t>(nse::kGnoPageSize, cur.size()));
        std::vector<uint8_t> p0(cur.begin(), cur.begin() + p0len);
        p0[0] ^= 0x37u;
        if (p0len > 1) p0[p0len - 1u] ^= 0x5Au;
        (void)adapter.update_page_cow(h, 0, 0, p0);
        std::copy(p0.begin(), p0.end(), cur.begin());

        const auto y_ref2 = dense_gemm_ref(cur, sh.rows, sh.cols, X, sh.K);
        const uint64_t jid2 = adapter.submit_gemm_job(h, 0, 0, X, sh.K);
        adapter.drain_scheduler();
        const auto* rec2 = adapter.find_completed_job(jid2);
        NSE_CHECK(rec2 && rec2->published);
        NSE_CHECK(rec2->output == y_ref2);
    }
}

void test_zero_copy_raw_and_crc_toggle() {
    const uint32_t rows = 64, cols = 256, K = 8;
    std::vector<uint8_t> plain(size_t(rows) * cols);
    std::mt19937 rng(555);
    for (auto& b : plain) b = uint8_t(rng());
    std::vector<uint8_t> X(size_t(cols) * K);
    for (auto& v : X) v = uint8_t(rng());

    nse::GnoCvasAdapter adapter(1ULL << 20);
    NSE_CHECK(!adapter.verify_crc_on_compute()); // Default false for admitted immutable arena
    const auto h = adapter.admit_hybrid_object(0, plain, rows, cols, nse::kGnoRightsAll, {}, {});
    const auto cs = adapter.object_codec_summary(h, 0);
    NSE_CHECK(cs.raw_pages == 4u);

    const auto y_ref = dense_gemm_ref(plain, rows, cols, X, K);

    // Fast path (verify_crc_on_compute = false)
    const uint64_t j1 = adapter.submit_gemm_job(h, 0, 0, X, K);
    adapter.drain_scheduler();
    const auto* r1 = adapter.find_completed_job(j1);
    NSE_CHECK(r1 && r1->published && r1->output == y_ref);

    // Strict compute CRC path (verify_crc_on_compute = true)
    adapter.set_verify_crc_on_compute(true);
    NSE_CHECK(adapter.verify_crc_on_compute());
    const uint64_t j2 = adapter.submit_gemm_job(h, 0, 0, X, K);
    adapter.drain_scheduler();
    const auto* r2 = adapter.find_completed_job(j2);
    NSE_CHECK(r2 && r2->published && r2->output == y_ref);

    // read_range always returns exact bytes regardless of verify_crc_on_compute
    adapter.set_verify_crc_on_compute(false);
    const auto rd = adapter.read_range(h, 0, 123, 5000);
    NSE_CHECK(std::equal(rd.begin(), rd.end(), plain.begin() + 123));
}

void test_delta_journal_cow_crash_and_compaction() {
    const uint32_t rows = 128, cols = 512; // 64 KiB = 16 pages
    auto plain = make_bf16_like(size_t(rows) * cols, 707);

    nse::GnoCvasAdapter src_adapter(2ULL << 20);
    const auto h = src_adapter.admit_hybrid_object(2, plain, rows, cols, nse::kGnoRightsAll, {}, {});

    nse::gno_journal::GnoDeltaJournal journal;
    const size_t ckpt_bytes = journal.append_checkpoint(src_adapter, h, 2, 42u);
    NSE_CHECK(ckpt_bytes > 0u);

    // Apply 32 page-granular CoW updates and log each as a single-page delta
    std::vector<uint8_t> cur = plain;
    size_t total_delta_bytes = 0;
    for (uint32_t u = 0; u < 32u; ++u) {
        const uint32_t pidx = (u * 5u) % 16u;
        std::vector<uint8_t> pg(cur.begin() + size_t(pidx) * nse::kGnoPageSize,
                                cur.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
        pg[(u * 17u) % nse::kGnoPageSize] ^= uint8_t(1u + (u & 0x3Fu));
        (void)src_adapter.update_page_cow(h, 2, pidx, pg);
        std::copy(pg.begin(), pg.end(), cur.begin() + size_t(pidx) * nse::kGnoPageSize);
        total_delta_bytes += journal.append_cow_delta(src_adapter, h, 2, 42u, pidx);
    }

    // Persistent delta write amplification must be far below 32 full checkpoints
    NSE_CHECK(total_delta_bytes < ckpt_bytes * 6u);

    // 1. Clean replay into a fresh adapter + file save/load round-trip
    const std::string tmp_path = "/tmp/nse_test_gno_delta_journal.gnoj";
    journal.save_to_file(tmp_path);
    nse::gno_journal::GnoDeltaJournal loaded;
    loaded.load_from_file(tmp_path);
    std::remove(tmp_path.c_str());

    nse::GnoCvasAdapter dst_adapter(2ULL << 20);
    const auto st = loaded.replay_into(dst_adapter);
    NSE_CHECK(st.checkpoints_replayed == 1u);
    NSE_CHECK(st.deltas_replayed == 32u);
    NSE_CHECK(!st.repaired_torn_tail);
    NSE_CHECK(st.restored_handles.count(42u) == 1u);
    const auto rh = st.restored_handles.at(42u);
    NSE_CHECK(dst_adapter.object_asid(rh) == 2u);
    NSE_CHECK(dst_adapter.object_version(rh, 2u) == src_adapter.object_version(h, 2u));
    NSE_CHECK(dst_adapter.read_range(rh, 2u, 0, cur.size()) == cur);

    // Verify direct GEMM on recovered object
    std::vector<uint8_t> X(size_t(cols) * 4u, 7u);
    const uint64_t jid = dst_adapter.submit_gemm_job(rh, 2u, 0, X, 4u);
    dst_adapter.drain_scheduler();
    const auto* rec = dst_adapter.find_completed_job(jid);
    NSE_CHECK(rec && rec->published && rec->output == dense_gemm_ref(cur, rows, cols, X, 4u));

    // 2. Crash torn-tail recovery (truncated final record)
    {
        auto torn = loaded;
        // Append one more delta and truncate its last 11 bytes
        std::vector<uint8_t> pg0(cur.begin(), cur.begin() + nse::kGnoPageSize);
        pg0[0] ^= 0xFFu;
        (void)src_adapter.update_page_cow(h, 2, 0, pg0);
        torn.append_cow_delta(src_adapter, h, 2, 42u, 0);
        torn.mutable_bytes().resize(torn.size_bytes() - 11u);

        nse::GnoCvasAdapter crash_adapter(2ULL << 20);
        const auto cst = torn.replay_into(crash_adapter);
        NSE_CHECK(cst.repaired_torn_tail);
        NSE_CHECK(cst.deltas_replayed == 32u);
        NSE_CHECK(crash_adapter.read_range(cst.restored_handles.at(42u), 2u, 0, cur.size()) == cur);
    }

    // 3. Crash torn-tail recovery (corrupted CRC on final record)
    {
        auto bad_tail = loaded;
        bad_tail.mutable_bytes().back() ^= 0x01u;
        nse::GnoCvasAdapter crash_adapter(2ULL << 20);
        const auto cst = bad_tail.replay_into(crash_adapter);
        NSE_CHECK(cst.repaired_torn_tail);
        NSE_CHECK(cst.deltas_replayed == 31u);
    }

    // 4. Fail-closed on interior record corruption
    {
        auto bad_mid = loaded;
        bad_mid.mutable_bytes()[40] ^= 0x80u; // Inside checkpoint record while 32 deltas follow
        nse::GnoCvasAdapter fail_adapter(2ULL << 20);
        bool threw = false;
        try {
            (void)bad_mid.replay_into(fail_adapter);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        NSE_CHECK(threw);
    }

    // 5. Compaction collapses checkpoint + 32 deltas into 1 fresh checkpoint
    const size_t before_compact = loaded.size_bytes();
    const size_t after_compact = loaded.compact();
    NSE_CHECK(after_compact < before_compact);

    nse::GnoCvasAdapter cmp_adapter(2ULL << 20);
    const auto cmp_st = loaded.replay_into(cmp_adapter);
    NSE_CHECK(cmp_st.checkpoints_replayed == 1u);
    NSE_CHECK(cmp_st.deltas_replayed == 0u);
    NSE_CHECK(!cmp_st.repaired_torn_tail);
    NSE_CHECK(cmp_adapter.read_range(cmp_st.restored_handles.at(42u), 2u, 0, cur.size()) == cur);
}

void test_delta_journal_interior_length_corruption_fail_closed() {
    const uint32_t rows = 16, cols = 512; // 8 KiB = 2 pages
    auto plain = make_bf16_like(size_t(rows) * cols, 808);

    nse::GnoCvasAdapter adapter(1ULL << 20);
    const auto h = adapter.admit_hybrid_object(0, plain, rows, cols, nse::kGnoRightsAll, {}, {});

    nse::gno_journal::GnoDeltaJournal journal;
    const size_t first_delta_off = journal.append_checkpoint(adapter, h, 0, 7u);

    // Append two committed deltas after the checkpoint
    for (uint32_t p = 0; p < 2u; ++p) {
        std::vector<uint8_t> pg(plain.begin() + size_t(p) * nse::kGnoPageSize,
                                plain.begin() + size_t(p + 1u) * nse::kGnoPageSize);
        pg[0] ^= uint8_t(0x11u + p);
        (void)adapter.update_page_cow(h, 0, p, pg);
        journal.append_cow_delta(adapter, h, 0, 7u, p);
    }

    // Corrupt the first delta's payload_bytes field to exceed the remaining log length.
    // Must fail closed rather than silently discarding both committed deltas as a torn tail.
    auto bad_len = journal;
    nse::gno_wire::put_u32(bad_len.mutable_bytes().data() + first_delta_off + 20u, 0x01000000u);

    nse::GnoCvasAdapter dst(1ULL << 20);
    bool replay_threw = false;
    try {
        (void)bad_len.replay_into(dst);
    } catch (const std::runtime_error&) {
        replay_threw = true;
    }
    NSE_CHECK(replay_threw);

    const auto orig_bytes = bad_len.bytes();
    bool compact_threw = false;
    try {
        (void)bad_len.compact();
    } catch (const std::runtime_error&) {
        compact_threw = true;
    }
    NSE_CHECK(compact_threw);
    NSE_CHECK(bad_len.bytes() == orig_bytes); // Strong exception safety: log untouched
}

void test_delta_journal_multi_asid_over_16mib_compaction() {
    // Two 9 MiB incompressible objects in distinct ASIDs (18 MiB total > 16 MiB).
    // Verifies compact() derives per-object capacity dynamically instead of failing on a 16 MiB cap.
    constexpr uint32_t kRows = 2304u;
    constexpr uint32_t kCols = nse::kGnoPageSize; // 9 MiB = 2,304 pages per object (< 4,096 per ASID)
    auto make_raw_snapshot = [](uint32_t asid, uint32_t seed) {
        nse::GnoCvasAdapter::ExportedSnapshot snap{};
        snap.asid = asid;
        snap.rows = kRows;
        snap.cols = kCols;
        snap.rights_mask = nse::kGnoRightsAll;
        snap.content_version = 1u;
        snap.hybrid_codecs_enabled = false;
        snap.pages.resize(kRows);
        uint32_t x = seed ? seed : 1u;
        for (uint32_t p = 0; p < kRows; ++p) {
            auto& pg = snap.pages[p];
            pg.payload.resize(kCols);
            for (uint32_t i = 0; i < kCols; i += 4u) {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                nse::gno_wire::put_u32(pg.payload.data() + i, x);
            }
            pg.desc.logical_bytes = kCols;
            pg.desc.compressed_bytes = kCols;
            pg.desc.crc32 = nse::crc32(pg.payload.data(), kCols);
            pg.desc.content_version = 1u;
            pg.desc.codec_mode = nse::kGnoCodecRaw;
        }
        return snap;
    };

    const auto snap0 = make_raw_snapshot(0u, 0x12345678u);
    const auto snap1 = make_raw_snapshot(1u, 0x9ABCDEF0u);

    nse::GnoCvasAdapter src(24ULL << 20);
    const auto h0 = src.admit_exported_snapshot(snap0);
    const auto h1 = src.admit_exported_snapshot(snap1);

    nse::gno_journal::GnoDeltaJournal journal;
    journal.append_checkpoint(src, h0, 0u, 100u);
    journal.append_checkpoint(src, h1, 1u, 200u);

    // Mutate page 0 of each object via CoW and append page deltas
    auto p0_mod = snap0.pages[0].payload;
    p0_mod[0] ^= 0xA5u;
    (void)src.update_page_cow(h0, 0u, 0u, p0_mod);
    journal.append_cow_delta(src, h0, 0u, 100u, 0u);

    auto p1_mod = snap1.pages[0].payload;
    p1_mod[0] ^= 0x5Au;
    (void)src.update_page_cow(h1, 1u, 0u, p1_mod);
    journal.append_cow_delta(src, h1, 1u, 200u, 0u);

    const size_t before_compact = journal.size_bytes();
    const size_t after_compact = journal.compact();
    NSE_CHECK(after_compact < before_compact);

    nse::GnoCvasAdapter dst(24ULL << 20);
    const auto st = journal.replay_into(dst);
    NSE_CHECK(st.checkpoints_replayed == 2u);
    NSE_CHECK(st.deltas_replayed == 0u);
    NSE_CHECK(!st.repaired_torn_tail);

    const auto r0 = st.restored_handles.at(100u);
    const auto r1 = st.restored_handles.at(200u);
    NSE_CHECK(dst.read_range(r0, 0u, 0u, kCols) == p0_mod);
    NSE_CHECK(dst.read_range(r0, 0u, size_t(kRows - 1u) * kCols, kCols) == snap0.pages[kRows - 1u].payload);
    NSE_CHECK(dst.read_range(r1, 1u, 0u, kCols) == p1_mod);
    NSE_CHECK(dst.read_range(r1, 1u, size_t(kRows - 1u) * kCols, kCols) == snap1.pages[kRows - 1u].payload);
}

void test_64_seed_end_to_end_oracle() {
    for (uint32_t seed = 0; seed < 64u; ++seed) {
        std::mt19937 rng(9000u + seed);
        const uint32_t rows = 8u + (rng() % 25u);
        const uint32_t cols = 32u + (rng() % 300u);
        const uint32_t K = 1u + (rng() % 5u);
        const size_t total = size_t(rows) * cols;

        std::vector<uint8_t> plain(total, 0);
        const uint32_t kind = seed % 4u;
        if (kind == 0u) {
            plain = make_bf16_like(total, 12000u + seed);
        } else if (kind == 1u) {
            for (size_t i = 0; i < total; ++i) {
                if ((rng() % 40u) == 0u) plain[i] = uint8_t(1u + (rng() % 255u));
            }
        } else if (kind == 2u) {
            for (uint32_t r = 0; r < rows; ++r) {
                const int u = int(r % 5u) - 2;
                for (uint32_t c = 0; c < cols; ++c) {
                    const int v = int(c % 7u) - 3;
                    plain[size_t(r) * cols + c] = uint8_t(u * v);
                }
            }
        } else {
            for (auto& b : plain) b = uint8_t(rng());
        }

        nse::GnoCvasAdapter a1(2ULL << 20);
        const auto h1 = a1.admit_hybrid_object(0, plain, rows, cols, nse::kGnoRightsAll, {}, {});
        nse::gno_journal::GnoDeltaJournal j;
        j.append_checkpoint(a1, h1, 0, 1u);

        const uint32_t npages = uint32_t((total + nse::kGnoPageSize - 1u) / nse::kGnoPageSize);
        std::vector<uint8_t> cur = plain;
        for (uint32_t u = 0; u < 3u; ++u) {
            const uint32_t pidx = rng() % npages;
            const uint32_t plen = uint32_t(std::min<size_t>(nse::kGnoPageSize, total - size_t(pidx) * nse::kGnoPageSize));
            std::vector<uint8_t> pg(cur.begin() + size_t(pidx) * nse::kGnoPageSize,
                                    cur.begin() + size_t(pidx) * nse::kGnoPageSize + plen);
            pg[rng() % plen] ^= uint8_t(1u + (rng() % 127u));
            (void)a1.update_page_cow(h1, 0, pidx, pg);
            std::copy(pg.begin(), pg.end(), cur.begin() + size_t(pidx) * nse::kGnoPageSize);
            j.append_cow_delta(a1, h1, 0, 1u, pidx);
        }

        if ((seed & 1u) != 0u) {
            j.compact();
        }

        nse::GnoCvasAdapter a2(2ULL << 20);
        const auto st = j.replay_into(a2);
        const auto h2 = st.restored_handles.at(1u);
        NSE_CHECK(a2.read_range(h2, 0, 0, total) == cur);

        std::vector<uint8_t> X(size_t(cols) * K);
        for (auto& v : X) v = uint8_t(rng());
        const uint64_t jid = a2.submit_gemm_job(h2, 0, 0, X, K);
        a2.drain_scheduler();
        const auto* rec = a2.find_completed_job(jid);
        NSE_CHECK(rec && rec->published && rec->output == dense_gemm_ref(cur, rows, cols, X, K));
    }
}

} // namespace

int main() {
    test_byteplane_direct_modes_and_corruption();
    test_byteplane_direct_gemm_all_shapes();
    test_zero_copy_raw_and_crc_toggle();
    test_delta_journal_cow_crash_and_compaction();
    test_delta_journal_interior_length_corruption_fail_closed();
    test_delta_journal_multi_asid_over_16mib_compaction();
    test_64_seed_end_to_end_oracle();
    std::cout << "test_gno_byteplane_journal: ALL PASSED\n";
    return 0;
}
