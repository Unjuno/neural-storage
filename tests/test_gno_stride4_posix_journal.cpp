#include "nse/gno_delta_journal.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::remove(path.c_str());
            std::remove((path + ".compact.tmp").c_str());
        }
    }
};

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

std::vector<uint8_t> make_stride4_fp32_like(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; i += 4) {
        const uint32_t elem = uint32_t(i >> 2);
        out[i + 0] = ((rng() % 32) == 0) ? uint8_t(1u + (rng() % 15u)) : 0x00u;
        if (i + 1 < n) out[i + 1] = uint8_t(((elem >> 2) & 0x07u) << 4);
        if (i + 2 < n) out[i + 2] = uint8_t(0x80u | ((elem & 0x1Fu) << 2));
        if (i + 3 < n) out[i + 3] = ((rng() % 16) == 0) ? 0xBFu : 0x3Fu;
    }
    return out;
}

void test_byteplane_direct4_modes_and_corruption() {
    // 1. Mixed PeriodicRle + ModeSparse across 4 planes (FP32-like)
    {
        auto src = make_stride4_fp32_like(nse::kGnoPageSize, 1001);
        std::vector<uint8_t> enc;
        NSE_CHECK(nse::gno_hybrid::encode_byte_plane_direct4(src.data(), uint32_t(src.size()), enc));
        NSE_CHECK(enc.size() < 900u);
        std::array<uint8_t, nse::kGnoPageSize> dec{};
        NSE_CHECK(nse::gno_hybrid::decode_byte_plane_direct4(enc.data(), uint32_t(enc.size()),
                                                             dec.data(), uint32_t(src.size())));
        NSE_CHECK(std::equal(src.begin(), src.end(), dec.begin()));

        // Truncation & invalid mode corruption rejection
        NSE_CHECK(!nse::gno_hybrid::decode_byte_plane_direct4(enc.data(), uint32_t(enc.size()) - 1u,
                                                              dec.data(), uint32_t(src.size())));
        auto bad_hdr = enc;
        bad_hdr[2] = 0xFEu;
        NSE_CHECK(!nse::gno_hybrid::decode_byte_plane_direct4(bad_hdr.data(), uint32_t(bad_hdr.size()),
                                                              dec.data(), uint32_t(src.size())));
    }

    // 2. Odd length (len % 4 == 3) with RleRuns + RawPlane + ModeSparse + PeriodicRle
    {
        std::vector<uint8_t> src(1027, 0);
        std::mt19937 rng(2002);
        for (size_t i = 0; i < src.size(); ++i) {
            const uint32_t lane = uint32_t(i & 3u);
            const uint32_t idx = uint32_t(i >> 2);
            if (lane == 0u) {
                src[i] = uint8_t((idx / 40u) * 9u + 3u); // RleRuns
            } else if (lane == 1u) {
                src[i] = uint8_t(rng() & 0xFFu); // RawPlane
            } else if (lane == 2u) {
                src[i] = ((rng() % 25u) == 0u) ? 0x77u : 0x11u; // ModeSparse
            } else {
                src[i] = uint8_t((idx & 15u) * 5u); // PeriodicRle
            }
        }
        std::vector<uint8_t> enc;
        NSE_CHECK(nse::gno_hybrid::encode_byte_plane_direct4(src.data(), uint32_t(src.size()), enc));
        std::vector<uint8_t> dec(src.size(), 0);
        NSE_CHECK(nse::gno_hybrid::decode_byte_plane_direct4(enc.data(), uint32_t(enc.size()),
                                                             dec.data(), uint32_t(src.size())));
        NSE_CHECK(dec == src);
    }

    // 3. Incompressible 4 KiB page -> never expands
    {
        std::vector<uint8_t> rnd(nse::kGnoPageSize);
        std::mt19937 rng(3003);
        for (auto& b : rnd) b = uint8_t(rng());
        std::vector<uint8_t> enc;
        NSE_CHECK(!nse::gno_hybrid::encode_byte_plane_direct4(rnd.data(), uint32_t(rnd.size()), enc));
    }
}

void test_byteplane_direct4_gemm_all_mod4_shapes() {
    struct Shape {
        uint32_t rows;
        uint32_t cols; // Explicitly exercises cols % 4 == 0, 1, 2, 3
        uint32_t K;
    };
    const Shape shapes[] = {
        {32, 256, 1},   // cols % 4 == 0, K=1 (row-aligned fast path)
        {32, 256, 8},   // cols % 4 == 0, K=8 (row-aligned fast path)
        {19, 313, 1},   // cols % 4 == 1, K=1 (odd rows & odd cols)
        {19, 313, 8},   // cols % 4 == 1, K=8
        {15, 258, 1},   // cols % 4 == 2, K=1
        {15, 258, 8},   // cols % 4 == 2, K=8
        {17, 307, 1},   // cols % 4 == 3, K=1
        {17, 307, 8},   // cols % 4 == 3, K=8
        {5, 4099, 1},   // cols % 4 == 3 > 4096 (crosses page boundaries at non-4 offsets)
        {5, 4099, 8},   // cols % 4 == 3 > 4096, K=8
        {21, 130, 5},   // cols % 4 == 2, non-power-of-2 K=5
    };

    uint32_t seed = 4100;
    for (const auto& sh : shapes) {
        const auto plain = make_stride4_fp32_like(size_t(sh.rows) * sh.cols, seed++);
        std::vector<uint8_t> X(size_t(sh.cols) * sh.K);
        std::mt19937 rng(seed + 777);
        for (auto& v : X) v = uint8_t(rng());

        nse::GnoCvasAdapter adapter(4ULL << 20);
        const auto h = adapter.admit_hybrid_object(0, plain, sh.rows, sh.cols,
                                                   nse::kGnoRightsAll, {}, {});
        const auto cs = adapter.object_codec_summary(h, 0);
        NSE_CHECK(cs.byte_plane_direct4_pages > 0u);

        const auto y_ref = dense_gemm_ref(plain, sh.rows, sh.cols, X, sh.K);
        const uint64_t jid = adapter.submit_gemm_job(h, 0, 0, X, sh.K);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        NSE_CHECK(rec && rec->published);
        NSE_CHECK(rec->output == y_ref);
        NSE_CHECK(adapter.telemetry().direct_byteplane4_tiles > 0u);

        // Verify post-CoW exactness on page 0
        std::vector<uint8_t> cur = plain;
        const uint32_t p0len = uint32_t(std::min<size_t>(nse::kGnoPageSize, cur.size()));
        std::vector<uint8_t> p0(cur.begin(), cur.begin() + p0len);
        p0[0] ^= 0x29u;
        p0[p0len / 2u] ^= 0x55u;
        p0[p0len - 1u] ^= 0xA3u;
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

void test_fused_block_lz_gemm_parity() {
    // Construct a multi-page text/structured workload that triggers BlockLz with:
    // - literal runs
    // - RLE matches (dist == 1, long runs of spaces/dashes)
    // - overlapping matches (1 < dist < mlen, repeating 3-byte patterns)
    // - non-overlapping matches (dist >= mlen, repeated code/text lines)
    std::string corpus;
    const std::string line_a = "    const uint64_t extent_offset = arena_.allocate(page_payload);\n";
    const std::string line_b = "    // ---------------- repeated delimiter ----------------\n";
    const std::string line_c = "    abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc\n";
    for (int i = 0; i < 400; ++i) {
        corpus += line_a;
        corpus += "    // idx=" + std::to_string(i * 17 + 3) + " tag=0x" + std::to_string(i & 63) + "\n";
        if ((i % 3) == 0) corpus += line_b;
        if ((i % 5) == 0) corpus += line_c;
    }

    struct Shape {
        uint32_t rows;
        uint32_t cols;
        uint32_t K;
    };
    const Shape shapes[] = {
        {96, 256, 1},   // Aligned multi-page, K=1
        {96, 256, 8},   // Aligned multi-page, K=8
        {67, 311, 1},   // Odd prime rows & cols crossing page boundaries, K=1
        {67, 311, 8},   // Odd prime rows & cols crossing page boundaries, K=8
        {41, 277, 11},  // General K-tiled path (K=11 = 8 + 3)
    };

    uint32_t seed = 6100;
    for (const auto& sh : shapes) {
        const size_t total = size_t(sh.rows) * sh.cols;
        NSE_CHECK(corpus.size() >= total);
        std::vector<uint8_t> plain(corpus.begin(), corpus.begin() + std::ptrdiff_t(total));
        std::vector<uint8_t> X(size_t(sh.cols) * sh.K);
        std::mt19937 rng(seed++);
        for (auto& v : X) v = uint8_t(rng());
        const auto y_ref = dense_gemm_ref(plain, sh.rows, sh.cols, X, sh.K);

        nse::GnoCvasAdapter adapter(4ULL << 20);
        const auto h = adapter.admit_hybrid_object(0, plain, sh.rows, sh.cols,
                                                   nse::kGnoRightsAll, {}, {});
        const auto cs = adapter.object_codec_summary(h, 0);
        NSE_CHECK(cs.block_lz_pages > 0u);

        // Fast path (verify_crc_on_compute = false)
        const uint64_t j1 = adapter.submit_gemm_job(h, 0, 0, X, sh.K);
        adapter.drain_scheduler();
        const auto* r1 = adapter.find_completed_job(j1);
        NSE_CHECK(r1 && r1->published && r1->output == y_ref);
        NSE_CHECK(adapter.telemetry().fused_blocklz_tiles >= cs.block_lz_pages);

        // Checked CRC path (verify_crc_on_compute = true)
        adapter.set_verify_crc_on_compute(true);
        const uint64_t j2 = adapter.submit_gemm_job(h, 0, 0, X, sh.K);
        adapter.drain_scheduler();
        const auto* r2 = adapter.find_completed_job(j2);
        NSE_CHECK(r2 && r2->published && r2->output == y_ref);
    }
}

void test_posix_file_delta_journal() {
    const std::string jpath =
        "/tmp/nse_test_posix_file_delta_journal_" + std::to_string(long(::getpid())) + ".gnoj";
    TempFileGuard guard{jpath};
    std::remove(jpath.c_str());

    const uint32_t rows = 64, cols = 512; // 32 KiB = 8 pages
    auto plain = make_stride4_fp32_like(size_t(rows) * cols, 8080);

    nse::GnoCvasAdapter src(2ULL << 20);
    const auto h = src.admit_hybrid_object(3, plain, rows, cols, nse::kGnoRightsAll, {}, {});
    NSE_CHECK(src.object_codec_summary(h, 3).byte_plane_direct4_pages == 8u);

    // 1. Real POSIX open_or_create + append_checkpoint + 16 CoW deltas with write()+fsync()
    std::vector<uint8_t> cur = plain;
    size_t ckpt_bytes = 0;
    size_t delta_bytes = 0;
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(jpath);
        NSE_CHECK(fj.is_open());
        ckpt_bytes = fj.append_checkpoint(src, h, 3, 99u);
        NSE_CHECK(ckpt_bytes > 0u);
        for (uint32_t u = 0; u < 16u; ++u) {
            const uint32_t pidx = (u * 3u) % 8u;
            std::vector<uint8_t> pg(cur.begin() + size_t(pidx) * nse::kGnoPageSize,
                                    cur.begin() + size_t(pidx + 1u) * nse::kGnoPageSize);
            pg[(u * 29u) % nse::kGnoPageSize] ^= uint8_t(1u + (u & 0x1Fu));
            (void)src.update_page_cow(h, 3, pidx, pg);
            std::copy(pg.begin(), pg.end(), cur.begin() + size_t(pidx) * nse::kGnoPageSize);
            delta_bytes += fj.append_cow_delta(src, h, 3, 99u, pidx);
        }
        NSE_CHECK(fj.size_bytes() == ckpt_bytes + delta_bytes);
        fj.close();
    }

    // 2. Reopen & recover into fresh adapter + verify exact bytes and direct GEMM
    const size_t clean_size = ckpt_bytes + delta_bytes;
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(jpath);
        nse::GnoCvasAdapter dst(2ULL << 20);
        const auto st = fj.recover(dst);
        NSE_CHECK(st.checkpoints_replayed == 1u);
        NSE_CHECK(st.deltas_replayed == 16u);
        NSE_CHECK(!st.repaired_torn_tail);
        NSE_CHECK(st.valid_bytes == clean_size);
        const auto rh = st.restored_handles.at(99u);
        NSE_CHECK(dst.object_asid(rh) == 3u);
        NSE_CHECK(dst.object_version(rh, 3u) == src.object_version(h, 3u));
        NSE_CHECK(dst.read_range(rh, 3u, 0, cur.size()) == cur);

        std::vector<uint8_t> X(size_t(cols) * 8u, 5u);
        const uint64_t jid = dst.submit_gemm_job(rh, 3u, 0, X, 8u);
        dst.drain_scheduler();
        const auto* rec = dst.find_completed_job(jid);
        NSE_CHECK(rec && rec->published && rec->output == dense_gemm_ref(cur, rows, cols, X, 8u));
    }

    // 3. Real torn-tail truncation recovery on disk
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(jpath);
        // Append one more delta, then simulate power-loss torn tail by truncating 13 bytes
        std::vector<uint8_t> pg0(cur.begin(), cur.begin() + nse::kGnoPageSize);
        pg0[7] ^= 0xC3u;
        (void)src.update_page_cow(h, 3, 0, pg0);
        const size_t extra = fj.append_cow_delta(src, h, 3, 99u, 0);
        NSE_CHECK(fj.size_bytes() == clean_size + extra);
        fj.close();

        NSE_CHECK(::truncate(jpath.c_str(), off_t(clean_size + extra - 13u)) == 0);

        fj.open_or_create(jpath);
        nse::GnoCvasAdapter rec_adapter(2ULL << 20);
        const auto st = fj.recover(rec_adapter);
        NSE_CHECK(st.repaired_torn_tail);
        NSE_CHECK(st.deltas_replayed == 16u);
        NSE_CHECK(st.valid_bytes == clean_size);
        // File on disk must have been cleanly truncated back to valid_bytes
        NSE_CHECK(fj.size_bytes() == clean_size);
        NSE_CHECK(rec_adapter.read_range(st.restored_handles.at(99u), 3u, 0, cur.size()) == cur);

        // Appending a new valid delta after torn-tail repair must succeed
        std::copy(pg0.begin(), pg0.end(), cur.begin());
        const size_t new_delta = fj.append_cow_delta(src, h, 3, 99u, 0);
        NSE_CHECK(fj.size_bytes() == clean_size + new_delta);
    }

    // 4. Atomic compact() via temp file + fsync + rename + parent dir fsync
    {
        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(jpath);
        const size_t before_compact = fj.size_bytes();
        const size_t after_compact = fj.compact(src);
        NSE_CHECK(after_compact < before_compact);
        NSE_CHECK(fj.size_bytes() == after_compact);

        // Temp file must not remain after atomic rename
        struct stat st_tmp{};
        NSE_CHECK(::stat((jpath + ".compact.tmp").c_str(), &st_tmp) != 0);

        // Verify fd was reopened on new inode: append one more delta after compaction
        std::vector<uint8_t> pg1(cur.begin() + nse::kGnoPageSize, cur.begin() + 2u * nse::kGnoPageSize);
        pg1[19] ^= 0x5Au;
        (void)src.update_page_cow(h, 3, 1, pg1);
        std::copy(pg1.begin(), pg1.end(), cur.begin() + nse::kGnoPageSize);
        const size_t post_cmp_delta = fj.append_cow_delta(src, h, 3, 99u, 1);
        NSE_CHECK(fj.size_bytes() == after_compact + post_cmp_delta);
        fj.close();

        // Reopen and recover compacted checkpoint + post-compaction delta
        fj.open_or_create(jpath);
        nse::GnoCvasAdapter cmp_dst(2ULL << 20);
        const auto cst = fj.recover(cmp_dst);
        NSE_CHECK(cst.checkpoints_replayed == 1u);
        NSE_CHECK(cst.deltas_replayed == 1u);
        NSE_CHECK(!cst.repaired_torn_tail);
        NSE_CHECK(cmp_dst.read_range(cst.restored_handles.at(99u), 3u, 0, cur.size()) == cur);
    }

    // 5. Interior bit-flip fail-closed rejection (must throw and NOT truncate or publish)
    {
        // Flip a byte inside the checkpoint record while a trailing delta follows
        const int raw_fd = ::open(jpath.c_str(), O_RDWR);
        NSE_CHECK(raw_fd >= 0);
        struct stat st_before{};
        NSE_CHECK(::fstat(raw_fd, &st_before) == 0);
        uint8_t b = 0;
        NSE_CHECK(::pread(raw_fd, &b, 1, 36) == 1);
        b ^= 0x80u;
        NSE_CHECK(::pwrite(raw_fd, &b, 1, 36) == 1);
        ::close(raw_fd);

        nse::gno_journal::FileDeltaJournal fj;
        fj.open_or_create(jpath);
        nse::GnoCvasAdapter fail_adapter(2ULL << 20);
        bool threw = false;
        try {
            (void)fj.recover(fail_adapter);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        NSE_CHECK(threw);
        NSE_CHECK(fj.size_bytes() == size_t(st_before.st_size));
        NSE_CHECK(fail_adapter.live_extent_count() == 0u);
    }
}

} // namespace

int main() {
    test_byteplane_direct4_modes_and_corruption();
    test_byteplane_direct4_gemm_all_mod4_shapes();
    test_fused_block_lz_gemm_parity();
    test_posix_file_delta_journal();
    std::cout << "test_gno_stride4_posix_journal: ALL PASSED\n";
    return 0;
}
