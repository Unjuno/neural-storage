#include "nse/gno_cvas.h"
#include "nse/train.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("test_gno_hybrid_cvas FAIL: " + msg);
}

std::vector<int64_t> dense_gemm_oracle(const std::vector<uint8_t>& A, uint32_t rows, uint32_t cols,
                                       const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* arow = A.data() + size_t(r) * cols;
        int64_t* yrow = Y.data() + size_t(r) * K;
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t a = int64_t(nse::signed_byte(arow[c]));
            const uint8_t* xrow = X.data() + size_t(c) * K;
            for (uint32_t k = 0; k < K; ++k) {
                yrow[k] += a * int64_t(nse::signed_byte(xrow[k]));
            }
        }
    }
    return Y;
}

void test_codec_roundtrip_and_corruption() {
    // 1. BlockLz + BytePlaneLz + SparsePage + LowRankPage round-trip & corruption rejection
    std::vector<uint8_t> text(4096);
    const std::string pat = "gpu-native-os compressed virtual address space page extent ";
    for (size_t i = 0; i < text.size(); ++i) text[i] = uint8_t(pat[i % pat.size()]);

    std::vector<uint8_t> comp;
    std::vector<uint8_t> dec(4096, 0);
    check(nse::gno_hybrid::encode_block_lz(text.data(), 4096, comp), "BlockLz compresses text");
    check(comp.size() < 400u, "BlockLz achieves >10x on repetitive text");
    check(nse::gno_hybrid::decode_block_lz(comp.data(), uint32_t(comp.size()), dec.data(), 4096),
          "BlockLz decodes cleanly");
    check(dec == text, "BlockLz round-trip exact");
    // Truncation / invalid distance rejection
    check(!nse::gno_hybrid::decode_block_lz(comp.data(), uint32_t(comp.size() - 1u), dec.data(), 4096),
          "BlockLz rejects truncated input");

    // 2. BytePlaneLz on BF16-like stride-2 tensor
    std::vector<uint8_t> bf16(4096);
    std::mt19937 rng(123);
    for (size_t i = 0; i < bf16.size(); i += 2) {
        bf16[i] = uint8_t((i >> 4) & 0x0Fu);
        bf16[i + 1] = ((rng() % 16) == 0) ? 0x40u : 0x3Fu;
    }
    std::vector<uint8_t> comp_lz, comp_bp;
    check(nse::gno_hybrid::encode_block_lz(bf16.data(), 4096, comp_lz), "BlockLz compresses bf16");
    check(nse::gno_hybrid::encode_byte_plane_lz(bf16.data(), 4096, comp_bp), "BytePlaneLz compresses bf16");
    check(comp_bp.size() < comp_lz.size(), "BytePlaneLz beats plain BlockLz on interleaved BF16");
    check(nse::gno_hybrid::decode_byte_plane_lz(comp_bp.data(), uint32_t(comp_bp.size()), dec.data(), 4096),
          "BytePlaneLz decodes cleanly");
    check(dec == bf16, "BytePlaneLz round-trip exact");

    // 3. SparsePage round-trip & corruption rejection
    std::vector<uint8_t> sp(4096, 0);
    sp[7] = 0x80u; // -128
    sp[1023] = 0x7Fu; // +127
    sp[4095] = 0x01u;
    check(nse::gno_hybrid::encode_sparse_page(sp.data(), 4096, comp), "SparsePage compresses sparse");
    check(comp.size() == 2u + 3u * 3u, "SparsePage exact size 11 B");
    check(nse::gno_hybrid::decode_sparse_page(comp.data(), uint32_t(comp.size()), dec.data(), 4096),
          "SparsePage decodes cleanly");
    check(dec == sp, "SparsePage round-trip exact");
    // Unsorted offset rejection
    std::vector<uint8_t> bad_sp = comp;
    bad_sp[2] = 0xFF;
    bad_sp[3] = 0x0F; // offset 4095 before 1023
    check(!nse::gno_hybrid::decode_sparse_page(bad_sp.data(), uint32_t(bad_sp.size()), dec.data(), 4096),
          "SparsePage rejects unsorted offsets");
}

void test_hybrid_lowrank_sparse_bf16_gemm() {
    nse::GnoCvasAdapter adapter(1 << 20);

    // 1. Exact rank-2 matrix (256 x 512) -> must select LowRankPage + direct GEMM
    const uint32_t rows = 256, cols = 512;
    std::vector<uint8_t> lr(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const int u1 = int(r / 32) - 4, u2 = int(r % 4) - 2;
        for (uint32_t c = 0; c < cols; ++c) {
            const int v1 = int(c / 64) - 4, v2 = int(c % 8) - 4;
            int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
            lr[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
        }
    }
    const auto h_lr = adapter.admit_hybrid_object(0, lr, rows, cols, nse::kGnoRightsAll);
    const auto cs_lr = adapter.object_codec_summary(h_lr, 0);
    check(cs_lr.lowrank_pages == 32u, "all 32 pages of rank-2 matrix use LowRankPage");
    check(cs_lr.total_compressed_bytes() < 4096u,
          "total rank-2 compressed bytes (including shared V) < 4 KiB vs 128 KiB raw");
    check(adapter.read_range(h_lr, 0, 0, lr.size()) == lr, "LowRank full range read exact");
    check(adapter.read_range(h_lr, 0, 4090, 128) ==
              std::vector<uint8_t>(lr.begin() + 4090, lr.begin() + 4090 + 128),
          "LowRank cross-page range read exact");

    // Batched GEMM K=1, 4, 16 via both submit_gemm_job and DirectGemm command ring
    std::mt19937 rng(999);
    for (uint32_t K : {1u, 4u, 16u}) {
        std::vector<uint8_t> X(size_t(cols) * K);
        for (auto& v : X) v = uint8_t(rng());
        uint64_t jid = 0;
        if (K == 4u) {
            nse::GnoCommandEntry cmd{};
            cmd.abi_magic = nse::kGnoAbiMagic;
            cmd.abi_version = nse::kGnoAbiVersion;
            cmd.opcode = uint32_t(nse::GnoOpcode::DirectGemm);
            cmd.asid = 0;
            cmd.handle = h_lr;
            cmd.arg0 = 0; // priority band 0
            cmd.arg1 = K;
            check(adapter.execute_command(cmd, &X, nullptr, &jid) == 0u, "DirectGemm command ring OK");
        } else {
            jid = adapter.submit_gemm_job(h_lr, 0, 1, X, K);
        }
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->output == dense_gemm_oracle(lr, rows, cols, X, K),
              "LowRank direct batched GEMM matches dense oracle");
    }
    check(adapter.telemetry().direct_lowrank_tiles >= 96u, "direct_lowrank_tiles telemetry recorded");

    // CoW update on a LowRankPage with localized noise (creates non-zero Delta residual!)
    std::vector<uint8_t> p5(lr.begin() + 5 * 4096, lr.begin() + 6 * 4096);
    p5[13] ^= 0x5Au;
    p5[2047] ^= 0x33u;
    (void)adapter.update_page_cow(h_lr, 0, 5, p5);
    std::vector<uint8_t> lr_v2 = lr;
    std::copy(p5.begin(), p5.end(), lr_v2.begin() + 5 * 4096);
    check(adapter.read_range(h_lr, 0, 5 * 4096, 4096) == p5, "LowRank CoW page read exact");
    {
        std::vector<uint8_t> X(size_t(cols) * 8u);
        for (auto& v : X) v = uint8_t(rng());
        const uint64_t jid = adapter.submit_gemm_job(h_lr, 0, 0, X, 8u);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->output == dense_gemm_oracle(lr_v2, rows, cols, X, 8u),
              "LowRank post-CoW batched GEMM with Delta residuals exact");
    }

    // 2. Sparse 1% matrix -> SparsePage direct batched GEMM
    std::vector<uint8_t> sp(size_t(rows) * cols, 0);
    for (size_t i = 0; i < sp.size(); ++i) {
        if ((rng() % 100) == 0) sp[i] = uint8_t(1u + (rng() % 255u));
    }
    const auto h_sp = adapter.admit_hybrid_object(1, sp, rows, cols, nse::kGnoRightsAll);
    const auto cs_sp = adapter.object_codec_summary(h_sp, 1);
    check(cs_sp.sparse_pages == 32u, "all 32 pages of 1% sparse matrix use SparsePage");
    {
        std::vector<uint8_t> X(size_t(cols) * 8u);
        for (auto& v : X) v = uint8_t(rng());
        const uint64_t jid = adapter.submit_gemm_job(h_sp, 1, 0, X, 8u);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->output == dense_gemm_oracle(sp, rows, cols, X, 8u),
              "SparsePage direct batched GEMM exact");
    }
    check(adapter.telemetry().direct_sparse_tiles >= 32u, "direct_sparse_tiles telemetry recorded");

    // 3. Sliding compaction preserves all hybrid extents
    (void)adapter.compact_arena();
    check(adapter.read_range(h_lr, 0, 0, lr_v2.size()) == lr_v2, "LowRank intact after compaction");
    check(adapter.read_range(h_sp, 1, 0, sp.size()) == sp, "Sparse intact after compaction");
}

void test_odd_shapes_and_int64_overflow() {
    nse::GnoCvasAdapter adapter(1 << 20);
    std::mt19937 rng(4242);
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {1, 1}, {3, 5000}, {17, 4097}, {64, 256}
    };
    for (size_t s = 0; s < shapes.size(); ++s) {
        const uint32_t R = shapes[s].first, C = shapes[s].second;
        std::vector<uint8_t> A(size_t(R) * C, 0);
        for (size_t i = 0; i < A.size(); ++i) {
            if ((rng() % 25) == 0) A[i] = uint8_t(rng());
        }
        const auto h = adapter.admit_hybrid_object(uint32_t(s), A, R, C, nse::kGnoRightsAll);
        std::vector<uint8_t> X(size_t(C) * 4u);
        for (auto& v : X) v = uint8_t(rng());
        const uint64_t jid = adapter.submit_gemm_job(h, uint32_t(s), 0, X, 4u);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->output == dense_gemm_oracle(A, R, C, X, 4u),
              "odd shape hybrid GEMM exact");
    }

    // INT64 overflow check (> INT32_MAX): 1 x 200000 of -128 * -128 = 3,276,800,000 > INT32_MAX
    const uint32_t big_cols = 200000u;
    std::vector<uint8_t> big_A(big_cols, 0x80u);
    std::vector<uint8_t> big_X(size_t(big_cols) * 2u, 0x80u);
    const auto h_big = adapter.admit_hybrid_object(5, big_A, 1u, big_cols, nse::kGnoRightsAll);
    const uint64_t jid = adapter.submit_gemm_job(h_big, 5, 0, big_X, 2u);
    adapter.drain_scheduler();
    const auto* rec = adapter.find_completed_job(jid);
    const int64_t expected = int64_t(big_cols) * 128LL * 128LL;
    check(rec && rec->published && rec->output.size() == 2u &&
              rec->output[0] == expected && rec->output[1] == expected,
          "INT64 overflow (> INT32_MAX) exact in hybrid batched GEMM");
}

void test_128_seeded_hybrid_lifecycle_oracle() {
    for (uint32_t seed = 1; seed <= 128; ++seed) {
        std::mt19937 rng(seed * 7919u + 17u);
        nse::GnoCvasAdapter adapter(512 * 1024);
        const uint32_t rows = 16u + (rng() % 3u) * 16u;
        const uint32_t cols = (seed % 2u == 0u) ? 256u : 512u;
        std::vector<uint8_t> plain(size_t(rows) * cols, 0);

        if (seed % 4u == 0u) {
            // Rank-2 integer matrix
            for (uint32_t r = 0; r < rows; ++r) {
                int u1 = int(r % 5) - 2, u2 = int(r / 8) - 2;
                for (uint32_t c = 0; c < cols; ++c) {
                    int v1 = int(c % 7) - 3, v2 = int(c / 32) - 4;
                    int val = std::max(-128, std::min(127, u1 * v1 + u2 * v2));
                    plain[size_t(r) * cols + c] = uint8_t(val < 0 ? val + 256 : val);
                }
            }
        } else if (seed % 4u == 1u) {
            // Sparse 2%
            for (size_t i = 0; i < plain.size(); ++i) {
                if ((rng() % 50) == 0) plain[i] = uint8_t(1u + (rng() % 255u));
            }
        } else if (seed % 4u == 2u) {
            // BF16-like stride-2
            for (size_t i = 0; i < plain.size(); i += 2) {
                plain[i] = uint8_t((i >> 3) & 0x1Fu);
                plain[i + 1] = ((rng() % 12) == 0) ? 0x40u : 0x3Fu;
            }
        } else {
            // Repetitive text-like
            for (size_t i = 0; i < plain.size(); ++i) {
                plain[i] = uint8_t('a' + ((i * 7 + (i / 13)) % 19));
            }
        }

        const auto h = adapter.admit_hybrid_object(0, plain, rows, cols, nse::kGnoRightsAll);
        const uint32_t num_pages = uint32_t((plain.size() + nse::kPageSize - 1u) / nse::kPageSize);
        for (int step = 0; step < 12; ++step) {
            const uint32_t op = rng() % 4u;
            if (op == 0u) {
                const uint32_t pidx = rng() % num_pages;
                const uint32_t plen = uint32_t(std::min<size_t>(
                    nse::kPageSize, plain.size() - size_t(pidx) * nse::kPageSize));
                std::vector<uint8_t> mod(plain.begin() + size_t(pidx) * nse::kPageSize,
                                         plain.begin() + size_t(pidx) * nse::kPageSize + plen);
                mod[rng() % plen] ^= uint8_t(1u + (rng() % 127u));
                (void)adapter.update_page_cow(h, 0, pidx, mod);
                std::copy(mod.begin(), mod.end(), plain.begin() + size_t(pidx) * nse::kPageSize);
            } else if (op == 1u) {
                const uint32_t K = 1u + (rng() % 4u);
                std::vector<uint8_t> X(size_t(cols) * K);
                for (auto& v : X) v = uint8_t(rng());
                const uint64_t jid = adapter.submit_gemm_job(h, 0, rng() % 4u, X, K);
                adapter.drain_scheduler();
                const auto* rec = adapter.find_completed_job(jid);
                check(rec && rec->published && rec->output == dense_gemm_oracle(plain, rows, cols, X, K),
                      "seeded hybrid GEMM oracle mismatch");
            } else if (op == 2u) {
                (void)adapter.compact_arena();
            } else {
                const uint64_t off = rng() % plain.size();
                const uint64_t len = std::min<uint64_t>(plain.size() - off, 1u + (rng() % 512u));
                const auto got = adapter.read_range(h, 0, off, len);
                check(std::equal(got.begin(), got.end(), plain.begin() + off),
                      "seeded hybrid range read mismatch");
            }
        }
        adapter.retire_object(h, 0);
        check(adapter.arena_stats().used_bytes == 0u, "all arena bytes freed after retirement");
    }
}

} // namespace

int main() {
    try {
        test_codec_roundtrip_and_corruption();
        test_hybrid_lowrank_sparse_bf16_gemm();
        test_odd_shapes_and_int64_overflow();
        test_128_seeded_hybrid_lifecycle_oracle();
        std::cout << "nse_gno_hybrid_cvas_tests PASS (BlockLz, BytePlaneLz, SparsePage, ExactLowRankPage, "
                     "DirectBatchedGEMM K=1..16, odd shapes, INT64 overflow, 128 seeded oracle traces)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
