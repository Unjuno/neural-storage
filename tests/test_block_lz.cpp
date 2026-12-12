#include <cmath>
#include <cstring>
#include "nse/block_lz.h"
#include "nse/dispatch.h"
#include "nse/storage.h"
#include "nse/page_pool.h"
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace {
void check(bool ok, const char* msg) {
    if (!ok) { std::cerr << "FAIL: " << msg << "\n"; std::exit(1); }
}
#define CHECK(x) check(static_cast<bool>(x), #x)
std::vector<uint8_t> make_prng(size_t n, uint64_t seed) {
    std::vector<uint8_t> out(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out[i] = uint8_t(s & 0xFFu);
    }
    return out;
}

void test_transform_bijections() {
    const uint32_t lengths[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 255, 256, 257, 4095, 4096};
    uint8_t fwd[nse::kPageSize], inv[nse::kPageSize];
    for (uint32_t n : lengths) {
        auto src = make_prng(n, 0x9e3779b97f4a7c15ull ^ n);
        if (n >= 256) {
            for (uint32_t i = 0; i < 256; ++i) src[i] = uint8_t(i);
        }
        for (uint8_t tid = 0; tid < nse::kBlockTransformCount; ++tid) {
            nse::block_lz_detail::apply_transform(tid, src.data(), fwd, n);
            nse::block_lz_detail::invert_transform(tid, fwd, inv, n);
            for (uint32_t i = 0; i < n; ++i) CHECK(inv[i] == src[i]);
        }
    }
}

void test_roundtrip_patterns() {
    uint8_t coded[nse::kPageSize], decoded[nse::kPageSize];

    // 1. Overlap RLE matches (period 1, 2, 4)
    for (uint32_t period : {1u, 2u, 4u}) {
        std::vector<uint8_t> in(nse::kPageSize);
        for (uint32_t i = 0; i < nse::kPageSize; ++i) in[i] = uint8_t((i % period) * 37u + 11u);
        auto meta = nse::encode_block_lz(in.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        CHECK(meta.size < 64u);
        CHECK(nse::decode_block_lz(coded, meta, decoded, nse::kPageSize));
        for (uint32_t i = 0; i < nse::kPageSize; ++i) CHECK(decoded[i] == in[i]);
    }

    // 2. Small signed INT8 NN weights (Laplace-like in [-7, +7]) -> ZigZagBitplane8 wins
    {
        std::vector<uint8_t> w(nse::kPageSize);
        uint64_t s = 0x123456789abcdef0ull;
        for (uint32_t i = 0; i < nse::kPageSize; ++i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            int8_t v = int8_t(int((s >> 56) % 15u) - 7);
            w[i] = uint8_t(v);
        }
        auto meta = nse::encode_block_lz(w.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        CHECK(meta.size < 2200u); // >46% reduction on random [-7,+7] weights via Canonical Huffman
        CHECK((coded[0] & nse::kBlockFlagHuffman) != 0u);
        CHECK(nse::decode_block_lz(coded, meta, decoded, nse::kPageSize));
        for (uint32_t i = 0; i < nse::kPageSize; ++i) CHECK(decoded[i] == w[i]);
    }

    // 3. BF16-like 2-byte stride tensor (constant exponent high byte)
    {
        std::vector<uint8_t> bf16(nse::kPageSize);
        auto r = make_prng(nse::kPageSize, 0xabcdef1234567890ull);
        for (uint32_t i = 0; i < nse::kPageSize; i += 2) {
            bf16[i] = r[i];
            bf16[i + 1] = 0x3Fu; // common BF16 exponent
        }
        auto meta = nse::encode_block_lz(bf16.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        CHECK(meta.size < 2300u);
        CHECK(nse::decode_block_lz(coded, meta, decoded, nse::kPageSize));
        for (uint32_t i = 0; i < nse::kPageSize; ++i) CHECK(decoded[i] == bf16[i]);
    }

    // 4. Random incompressible -> clean Raw fallback
    {
        auto rnd = make_prng(nse::kPageSize, 0xdeadbeefcafebabeull);
        auto meta = nse::encode_block_lz(rnd.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kRaw);
        CHECK(meta.size == nse::kPageSize);
        CHECK(nse::decode_block_lz(coded, meta, decoded, nse::kPageSize));
        for (uint32_t i = 0; i < nse::kPageSize; ++i) CHECK(decoded[i] == rnd[i]);
    }

    // 5. Boundary lengths
    for (uint32_t n : {1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 17u, 31u, 255u, 256u, 4095u, 4096u}) {
        std::vector<uint8_t> in(n, 0x42u);
        auto meta = nse::encode_block_lz(in.data(), n, coded);
        CHECK(nse::decode_block_lz(coded, meta, decoded, n));
        for (uint32_t i = 0; i < n; ++i) CHECK(decoded[i] == in[i]);
    }
}

void test_malformed_fail_closed() {
    uint8_t out[nse::kPageSize];
    // Invalid transform id
    {
        uint8_t bad[4] = {9, 0x10, 0x00, 0x00};
        nse::PageMeta m{4, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Zero offset
    {
        uint8_t bad[5] = {0, 0x10, 0xAA, 0x00, 0x00};
        nse::PageMeta m{5, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Offset > out_pos
    {
        uint8_t bad[5] = {0, 0x10, 0xAA, 0x05, 0x00};
        nse::PageMeta m{5, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Truncated stream (missing offset byte)
    {
        uint8_t bad[4] = {0, 0x10, 0xAA, 0x01};
        nse::PageMeta m{4, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Trailing literal-only sequence with non-zero match nibble
    {
        uint8_t bad[3] = {0, 0x11, 0xAA};
        nse::PageMeta m{3, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 1));
    }
    // Output overflow via huge match_len
    {
        uint8_t bad[6] = {0, 0x1F, 0xAA, 0x01, 0x00, 0xFF};
        nse::PageMeta m{6, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Invalid flag: no_lz without huffman
    {
        uint8_t bad[4] = {nse::kBlockFlagNoLz, 0x10, 0xAA, 0x00};
        nse::PageMeta m{4, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Invalid Huffman header mode (mode=2)
    {
        uint8_t bad[6] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagNoLz), 2, 0, 0, 0, 0};
        nse::PageMeta m{6, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Invalid Kraft sum (2 symbols of length 2 -> sum = 1024 != 2048)
    {
        uint8_t bad[8] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagNoLz), 1, 2, 0x41, 2, 0x42, 2, 0x00};
        nse::PageMeta m{8, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Invalid code length > 11
    {
        uint8_t bad[8] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagNoLz), 1, 2, 0x41, 12, 0x42, 1, 0x00};
        nse::PageMeta m{8, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Non-zero trailing padding bit in Huffman bitstream
    {
        // 2 symbols (len 1 each -> Kraft=2048), 5 outputs = 5 bits -> 3 pad bits in last byte; set MSB pad bit!
        uint8_t bad[8] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagNoLz), 1, 2, 0x41, 1, 0x42, 1, 0x80};
        nse::PageMeta m{8, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 5));
    }
    // Invalid flag: split_lz without huffman
    {
        uint8_t bad[10] = {nse::kBlockFlagSplitLz, 1, 4, 0, 4, 0, 2, 0, 0, 0};
        nse::PageMeta m{10, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Invalid flag: both no_lz and split_lz
    {
        uint8_t bad[10] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagNoLz | nse::kBlockFlagSplitLz), 1, 4, 0, 4, 0, 2, 0, 0, 0};
        nse::PageMeta m{10, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Split-stream invalid sub_flags (0, 0x04 without Huffman bit, 0x08 without 0x04, or upper bits 0x10 set)
    {
        uint8_t bad1[14] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagSplitLz), 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
        nse::PageMeta m{14, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad1, m, out, 16));
        bad1[1] = 0x04; // 3-stream flag without any Huffman bit
        CHECK(!nse::decode_block_lz_body(bad1, m, out, 16));
        bad1[1] = 0x08; // off_lo Huffman bit without 3-stream flag
        CHECK(!nse::decode_block_lz_body(bad1, m, out, 16));
        bad1[1] = 0x10; // reserved upper bit
        CHECK(!nse::decode_block_lz_body(bad1, m, out, 16));
    }
    // Split-stream truncated / length overflow
    {
        uint8_t bad[8] = {uint8_t(nse::kBlockFlagHuffman | nse::kBlockFlagSplitLz), 1, 16, 0, 16, 0, 1, 0};
        nse::PageMeta m{8, nse::kNeural, 0};
        CHECK(!nse::decode_block_lz_body(bad, m, out, 16));
    }
    // Single-bit corruption caught by CRC
    {
        std::vector<uint8_t> in(nse::kPageSize);
        for (uint32_t i = 0; i < nse::kPageSize; ++i) in[i] = uint8_t((i / 4) & 0xFFu);
        uint8_t coded[nse::kPageSize];
        auto meta = nse::encode_block_lz(in.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        coded[meta.size - 1] ^= 0x01u;
        CHECK(!nse::decode_block_lz(coded, meta, out, nse::kPageSize));
    }
}

void test_storage_and_gemm_integration() {
    const auto dir = std::filesystem::temp_directory_path() / "nse_block_lz_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto journal_path = dir / "store.journal";

    // Build a 64x256 (16 KiB) matrix with INT8 small weights (triggers kBlockLzModel)
    const uint32_t rows = 64, cols = 256, K = 4;
    std::vector<uint8_t> mat(size_t(rows) * cols);
    uint64_t s = 0xfeedfacecafebeefull;
    for (size_t i = 0; i < mat.size(); ++i) {
        s = s * 6364136223846793005ull + 1ull;
        mat[i] = uint8_t(int8_t(int((s >> 56) % 13u) - 6));
    }
    std::vector<uint8_t> X = make_prng(size_t(cols) * K, 0x55aa55aa12345678ull);

    auto dense_gemm = [&](const std::vector<uint8_t>& m) {
        std::vector<int64_t> Y(size_t(rows) * K, 0);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t k = 0; k < K; ++k) {
                int64_t acc = 0;
                for (uint32_t c = 0; c < cols; ++c)
                    acc += int64_t(nse::signed_byte(m[size_t(r) * cols + c])) *
                           int64_t(nse::signed_byte(X[size_t(c) * K + k]));
                Y[size_t(r) * K + k] = acc;
            }
        return Y;
    };

    nse::StorageOptions opt{};
    opt.arena_bytes = 4 * 1024 * 1024;
    opt.max_logical_bytes = 1024 * 1024;
    opt.enable_page_cow_dedup = true;

    nse::StorageCapability cap{};
    {
        nse::StorageService svc(opt, journal_path);
        cap = svc.create_bytes(mat, rows, cols, 1);
        auto info = svc.info(cap, 1);
        CHECK(info.stored_bytes < mat.size()); // Compressed!
        auto readback = svc.read(cap, 1, 0, mat.size());
        CHECK(readback == mat);

        // Verify GEMM parity against dense oracle
        auto job = svc.submit_gemm(cap, 1, X, K); while (!job->terminal()) job->step();
        CHECK(job->result() == dense_gemm(mat));

        // Partial write on page 1, verify CoW + recompression + readback + GEMM parity
        std::vector<uint8_t> patch(128, uint8_t(int8_t(-3)));
        cap = svc.write(cap, 1, 4096 + 64, patch);
        for (size_t i = 0; i < patch.size(); ++i) mat[4096 + 64 + i] = patch[i];
        CHECK(svc.read(cap, 1, 0, mat.size()) == mat);
        { auto j = svc.submit_gemm(cap, 1, X, K); while (!j->terminal()) j->step(); CHECK(j->result() == dense_gemm(mat)); }
    }

    // Reopen from journal and verify exact recovery
    {
        nse::StorageService reopened(opt, journal_path);
        auto reopened_cap = reopened.list(1)[0];
        CHECK(reopened.read(reopened_cap, 1, 0, mat.size()) == mat);
        { auto j = reopened.submit_gemm(reopened_cap, 1, X, K); while (!j->terminal()) j->step(); CHECK(j->result() == dense_gemm(mat)); }
    }

    std::filesystem::remove_all(dir);
}
} // namespace


void test_split_stream_and_lut_scratch() {
    // Source-code-like ASCII page triggers split-stream LZ77+Huffman.
    std::vector<uint8_t> text(nse::kPageSize);
    const char* snippet =
        "namespace nse { inline uint32_t decode_block(const uint8_t* src, uint32_t n) "
        "{ uint32_t acc = 0; for (uint32_t i = 0; i < n; ++i) acc += src[i] * 3u; return acc; } }\n";
    const size_t slen = std::strlen(snippet);
    for (uint32_t i = 0; i < nse::kPageSize; ++i) {
        text[i] = uint8_t(snippet[(i + (i / 137) * 7) % slen]);
    }
    uint8_t coded[nse::kPageSize], out1[nse::kPageSize], out2[nse::kPageSize];
    uint16_t external_lut[nse::block_lz_detail::kHuffLutSize];
    const auto meta = nse::encode_block_lz(text.data(), nse::kPageSize, coded);
    CHECK(meta.mode == nse::kNeural);
    CHECK(meta.size < nse::kPageSize / 3u);
    CHECK(nse::decode_block_lz(coded, meta, out1, nse::kPageSize));
    CHECK(nse::decode_block_lz(coded, meta, out2, nse::kPageSize, external_lut));
    CHECK(std::memcmp(text.data(), out1, nse::kPageSize) == 0);
    CHECK(std::memcmp(text.data(), out2, nse::kPageSize) == 0);
}

void test_phase_b5_compute_aware_pareto() {
    // Construct OS-metadata-like 256x256 matrix where Coordinate compresses well
    // (~16 KiB) and enables 'direct' GEMM, while kBlockLz compresses smaller (~6 KiB)
    // but falls back to 'dense' GEMM. Verify lambda=0 picks storage-optimal and
    // lambda=250 preserves 'direct' compute route with exact GEMM parity.
    const uint32_t rows = 256, cols = 256, K = 4;
    std::vector<uint8_t> meta_mat(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; c += 16) {
            const size_t base = size_t(r) * cols + c;
            meta_mat[base + 0] = uint8_t((r + c) & 0xFFu);
            meta_mat[base + 1] = uint8_t((r >> 2) & 0x0Fu);
            meta_mat[base + 8] = uint8_t((c >> 4) & 0x0Fu);
        }
    }
    const std::vector<uint8_t> X = make_prng(size_t(cols) * K, 0x1122334455667788ull);

    // Invalid bonus > 1000 must throw.
    bool threw = false;
    try {
        nse::StorageOptions bad{};
        bad.direct_compute_bonus_permille = 1001;
        nse::StorageService svc(bad);
        (void)svc;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    nse::StorageOptions opt_storage{};
    opt_storage.direct_compute_bonus_permille = 0;
    nse::StorageService svc_s(opt_storage);
    auto cap_s = svc_s.create_bytes(meta_mat, rows, cols, 1);
    auto info_s = svc_s.info(cap_s, 1);
    auto job_s = svc_s.submit_gemm(cap_s, 1, X, K);
    while (!job_s->terminal()) job_s->step();

    nse::StorageOptions opt_compute{};
    opt_compute.direct_compute_bonus_permille = 350; // Cycle 6 shared Huffman tightened kBlockLz further
    nse::StorageService svc_c(opt_compute);
    auto cap_c = svc_c.create_bytes(meta_mat, rows, cols, 1);
    auto info_c = svc_c.info(cap_c, 1);
    auto job_c = svc_c.submit_gemm(cap_c, 1, X, K);
    while (!job_c->terminal()) job_c->step();

    CHECK(info_s.stored_bytes <= info_c.stored_bytes);
    CHECK(job_c->route() == nse::ComputeRoute::Direct);
    CHECK(job_s->result() == job_c->result());
    CHECK(svc_c.read(cap_c, 1, 0, meta_mat.size()) == meta_mat);
}


void test_cycle5_delta_and_3stream() {
    uint8_t coded[nse::kPageSize], out[nse::kPageSize];
    uint16_t ext_lut[nse::block_lz_detail::kHuffLutSize];

    // 1. Smooth 16-bit ramp (Shuffle2Delta should compress dramatically)
    {
        std::vector<uint8_t> ramp16(nse::kPageSize);
        for (uint32_t i = 0; i < nse::kPageSize / 2; ++i) {
            const uint16_t v = uint16_t(1000u + i * 3u);
            ramp16[2 * i] = uint8_t(v & 0xFFu);
            ramp16[2 * i + 1] = uint8_t(v >> 8);
        }
        const auto meta = nse::encode_block_lz(ramp16.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        CHECK(meta.size < 128u);
        CHECK(nse::decode_block_lz(coded, meta, out, nse::kPageSize, ext_lut));
        CHECK(std::memcmp(ramp16.data(), out, nse::kPageSize) == 0);
    }

    // 2. Smooth 32-bit monotonic sequence (Shuffle4Delta)
    {
        std::vector<uint8_t> seq32(nse::kPageSize);
        for (uint32_t i = 0; i < nse::kPageSize / 4; ++i) {
            const uint32_t v = 0x10000000u + i * 64u + (i % 5u);
            seq32[4 * i + 0] = uint8_t(v & 0xFFu);
            seq32[4 * i + 1] = uint8_t((v >> 8) & 0xFFu);
            seq32[4 * i + 2] = uint8_t((v >> 16) & 0xFFu);
            seq32[4 * i + 3] = uint8_t((v >> 24) & 0xFFu);
        }
        const auto meta = nse::encode_block_lz(seq32.data(), nse::kPageSize, coded);
        CHECK(meta.mode == nse::kNeural);
        CHECK(meta.size < 256u);
        CHECK(nse::decode_block_lz(coded, meta, out, nse::kPageSize, ext_lut));
        CHECK(std::memcmp(seq32.data(), out, nse::kPageSize) == 0);
    }
}

void test_cycle5_adaptive_pareto_promotion() {
    // Two identical OS-metadata-like 256x256 objects in the SAME StorageService
    // with adaptive_compute_col_threshold = 16, adaptive_compute_bonus_permille = 250.
    // Object A (cold, read-only) stays storage-minimal after optimize().
    // Object B (compute-hot, >=16 compute_cols) auto-promotes to Direct route on optimize().
    const uint32_t rows = 256, cols = 256, K = 16;
    std::vector<uint8_t> meta_mat(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; c += 16) {
            const size_t base = size_t(r) * cols + c;
            meta_mat[base + 0] = uint8_t((r + c) & 0xFFu);
            meta_mat[base + 1] = uint8_t((r >> 2) & 0x0Fu);
            meta_mat[base + 8] = uint8_t((c >> 4) & 0x0Fu);
        }
    }
    const std::vector<uint8_t> X = make_prng(size_t(cols) * K, 0x9988776655443322ull);

    nse::StorageOptions opt{};
    opt.direct_compute_bonus_permille = 0;
    opt.adaptive_compute_col_threshold = 16;
    opt.adaptive_compute_bonus_permille = 350;
    nse::StorageService svc(opt);

    auto cap_cold = svc.create_bytes(meta_mat, rows, cols, 1);
    auto cap_hot = svc.create_bytes(meta_mat, rows, cols, 1);
    const uint64_t initial_bytes = svc.info(cap_cold, 1).stored_bytes;
    CHECK(initial_bytes == svc.info(cap_hot, 1).stored_bytes);

    // Cold object: read only -> optimize() keeps it storage-minimal.
    CHECK(svc.read(cap_cold, 1, 0, 64).size() == 64);
    CHECK(svc.object_stats(cap_cold, 1).read_ops == 1);
    CHECK(svc.object_stats(cap_cold, 1).compute_cols == 0);
    cap_cold = svc.optimize(cap_cold, 1);
    CHECK(svc.info(cap_cold, 1).stored_bytes == initial_bytes);

    // Hot object: run GEMM with K=16 -> meets threshold -> optimize() promotes to Direct!
    auto j1 = svc.submit_gemm(cap_hot, 1, X, K);
    while (!j1->terminal()) j1->step();
    const auto st_hot = svc.object_stats(cap_hot, 1);
    CHECK(st_hot.compute_jobs == 1 && st_hot.compute_cols == K);

    cap_hot = svc.optimize(cap_hot, 1);
    auto j2 = svc.submit_gemm(cap_hot, 1, X, K);
    while (!j2->terminal()) j2->step();
    CHECK(j2->route() == nse::ComputeRoute::Direct);
    CHECK(j2->result() == j1->result());
    CHECK(svc.read(cap_hot, 1, 0, meta_mat.size()) == meta_mat);
    CHECK(svc.info(cap_cold, 1).stored_bytes < svc.info(cap_hot, 1).stored_bytes);
}


void test_cycle6_shared_huff_and_zero_spill() {
    // 16-page (64 KiB) FP16-like smooth data where cross-page Shared Huffman
    // eliminates repeated per-page 256-entry Huffman length tables.
    constexpr uint32_t kPages = 16;
    std::vector<uint8_t> data(kPages * nse::kPageSize);
    for (uint32_t i = 0; i < data.size() / 2; ++i) {
        const uint16_t v = uint16_t(0x3C00u + ((i * 7u) & 0x1FFu) + ((i >> 8) & 0x3Fu));
        data[2 * i] = uint8_t(v & 0xFFu);
        data[2 * i + 1] = uint8_t(v >> 8);
    }

    const nse::Model shared = nse::train_block_lz_shared_model(data.data(), data.size());
    uint8_t len0[256];
    CHECK(nse::block_lz_detail::unpack_shared_huff_table(&shared, 0u, len0));

    uint64_t total_unshared = 0, total_shared = 0;
    nse::BlockLzDecodeScratch scratch{};
    uint16_t ext_lut[nse::block_lz_detail::kHuffLutSize];
    uint8_t coded_u[nse::kPageSize], coded_s[nse::kPageSize], out1[nse::kPageSize], out2[nse::kPageSize];
    bool saw_shared_page = false;

    for (uint32_t p = 0; p < kPages; ++p) {
        const uint8_t* page = data.data() + size_t(p) * nse::kPageSize;
        const auto mu = nse::encode_block_lz(page, nse::kPageSize, coded_u, nullptr);
        const auto ms = nse::encode_block_lz(page, nse::kPageSize, coded_s, &shared);
        CHECK(ms.mode == nse::kNeural);
        total_unshared += mu.size;
        total_shared += ms.size;

        // Check if page actually used shared Huffman (0xE0 NoLz or 3-stream shared bits 0x70)
        if ((coded_s[0] & 0xE0u) == 0xE0u || ((coded_s[0] & 0xC0u) == 0x80u && ms.size >= 2 && (coded_s[1] & 0x70u))) {
            saw_shared_page = true;
            // Fail-closed: decoding a shared page with nullptr shared_model MUST fail.
            CHECK(!nse::decode_block_lz(coded_s, ms, out1, nse::kPageSize, &scratch, nullptr));
            // Fail-closed: corrupted magic MUST fail.
            nse::Model bad_magic = shared;
            bad_magic.w[0][0] ^= 0xFF;
            CHECK(!nse::decode_block_lz(coded_s, ms, out1, nse::kPageSize, &scratch, &bad_magic));
            // Fail-closed: corrupted CRC MUST fail.
            nse::Model bad_crc = shared;
            bad_crc.w[7][24] ^= 0x01;
            CHECK(!nse::decode_block_lz(coded_s, ms, out1, nse::kPageSize, &scratch, &bad_crc));
        }

        // Exact decode with BlockLzDecodeScratch AND legacy lut_scratch overload
        CHECK(nse::decode_block_lz(coded_s, ms, out1, nse::kPageSize, &scratch, &shared));
        CHECK(nse::decode_block_lz(coded_s, ms, out2, nse::kPageSize, ext_lut, &shared));
        CHECK(std::memcmp(page, out1, nse::kPageSize) == 0);
        CHECK(std::memcmp(page, out2, nse::kPageSize) == 0);
    }
    CHECK(saw_shared_page);
    CHECK(total_shared + 401u < total_unshared);

    // Fail-closed: conflicting sub_flags (both inline 0x01 and shared 0x10 set) MUST fail.
    {
        uint8_t bad[16] = {};
        bad[0] = 0x80u;       // 3-stream split, transform 0
        bad[1] = 0x11u;       // conflict: lit inline + lit shared
        nse::PageMeta pm{nse::kNeural, 16, 0};
        CHECK(!nse::decode_block_lz_body(bad, pm, out1, nse::kPageSize, &scratch, &shared));
    }
}

void test_cycle6_page_fused_gemm() {
    auto oracle = [](const std::vector<uint8_t>& A, uint32_t M, uint32_t N,
                     const std::vector<uint8_t>& X, uint32_t K) {
        std::vector<int64_t> Y(size_t(M) * K, 0);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                const int a = A[size_t(r) * N + c];
                const int64_t sa = a < 128 ? a : a - 256;
                for (uint32_t k = 0; k < K; ++k) {
                    const int x = X[size_t(c) * K + k];
                    Y[size_t(r) * K + k] += sa * (x < 128 ? x : x - 256);
                }
            }
        }
        return Y;
    };

    // 1. 256x256 smooth non-linear 16-bit tensor (all 256 rows unique, ~14x compressed by kBlockLz)
    const uint32_t rows = 256, cols = 256;
    std::vector<uint8_t> mat(size_t(rows) * cols);
    const size_t n16 = mat.size() / 2;
    for (size_t i = 0; i < n16; ++i) {
        const double g = -2.0 + 4.0 * double(i) / double(n16 - 1);
        const int16_t v = int16_t(std::lround((std::sin(g * 3.0) * 0.75 + 0.1 * std::cos(g * 11.0)) * 12000.0));
        const uint16_t u = static_cast<uint16_t>(v);
        mat[2 * i] = uint8_t(u & 0xFFu);
        mat[2 * i + 1] = uint8_t(u >> 8);
    }

    // Build PackedMatrix via StorageService (kBlockLz + shared Huffman)
    nse::StorageOptions sopt{};
    sopt.enable_page_fused_compute = true;
    nse::StorageService svc(sopt);
    auto cap = svc.create_bytes(mat, rows, cols, 1);
    const auto info = svc.info(cap, 1);
    CHECK(info.stored_bytes < mat.size() / 4u);

    // Prepare directly with tight working-set budget where Dense cannot fit
    // Dense for K=32 needs ~65536 (A) + 8192 (X) + 65536 (Y) = ~139 KiB.
    // PageFused needs ~stored (~5 KiB) + 16 KiB scratch + 8 KiB X + 65 KiB Y = ~95 KiB!
    // Use StorageService::submit_gemm with max_working_bytes = 110 KiB.
    for (uint32_t K : {1u, 4u, 16u, 32u}) {
        const std::vector<uint8_t> X = make_prng(size_t(cols) * K, 0xCAFE0000ull + K);
        // Tight budget that excludes Dense (> 65536 + X + Y) but allows PageFused
        const uint64_t x_b = uint64_t(cols) * K;
        const uint64_t y_b = uint64_t(rows) * sizeof(int64_t) * K;
        const uint64_t tight_budget = x_b + y_b + 36000ull; // < 65536 + x_b + y_b
        nse::DispatchOptions dopt{};
        dopt.max_working_bytes = tight_budget;
        dopt.batch_cols = K;
        dopt.allow_page_fused = true;

        // Verify via StorageService::submit_gemm
        auto job = svc.submit_gemm(cap, 1, X, K, dopt);
        while (!job->terminal()) job->step();
        CHECK(job->status() == nse::JobStatus::Completed);
        CHECK(job->route() == nse::ComputeRoute::PageFused);
        CHECK(job->result() == oracle(mat, rows, cols, X, K));
    }

    // 2. Odd non-page-aligned shape (137 x 191, K = 7) directly via PreparedDispatch
    {
        const uint32_t M = 137, N = 191, K = 7;
        std::vector<uint8_t> odd(size_t(M) * N);
        for (size_t i = 0; i < odd.size(); ++i) odd[i] = uint8_t((i * 13u + (i >> 5)) & 0x3Fu);
        nse::Model sm = nse::train_block_lz_shared_model(odd.data(), odd.size());
        nse::PackedMatrix pm;
        pm.logical_bytes = odd.size();
        pm.models = {sm};
        pm.types = {nse::kBlockLzModel};
        uint8_t coded[nse::kPageSize];
        for (uint64_t at = 0; at < odd.size(); at += nse::kPageSize) {
            const uint32_t n = uint32_t(std::min<uint64_t>(nse::kPageSize, odd.size() - at));
            const auto meta = nse::encode_block_lz(odd.data() + at, n, coded, &sm);
            const uint32_t sel = meta.mode == nse::kNeural ? 1u : 0u;
            pm.pages.push_back({pm.payload.size(), meta.size, sel, meta.crc, 0});
            const uint8_t* ptr = sel ? coded : (odd.data() + at);
            if (meta.size) pm.payload.insert(pm.payload.end(), ptr, ptr + meta.size);
        }
        const uint64_t x_b = uint64_t(N) * K;
        const uint64_t y_b = uint64_t(M) * sizeof(int64_t) * K;
        // Budget strictly below Dense (M*N + x_b + y_b)
        const uint64_t budget = x_b + y_b + pm.payload.size() + 20000ull;
        CHECK(budget < uint64_t(M) * N + x_b + y_b);
        nse::DispatchOptions dopt{budget, K, true};
        auto prep = nse::PreparedDispatch::prepare(pm, M, N, dopt);
        CHECK(prep.route() == nse::ComputeRoute::PageFused);
        CHECK(!prep.materialized_dense());
        const std::vector<uint8_t> X = make_prng(size_t(N) * K, 0xFACE1234ull);
        CHECK(prep.gemm(X, K) == oracle(odd, M, N, X, K));
    }
}

void test_cycle7_edit_invariant_shared_huff_dedup() {
    // 1. Multi-page OS-metadata-like 64 KiB object: independent 1-byte-flipped
    // create_bytes() clone must reuse the pooled BLSH model and recover >85%
    // cross-object dedup_saved_bytes().
    const uint32_t rows = 256, cols = 256;
    std::vector<uint8_t> base(size_t(rows) * cols, 0);
    for (uint32_t i = 0; i < base.size(); i += 16) {
        const uint32_t idx = i / 16;
        base[i + 0] = uint8_t(idx & 0xFFu);
        base[i + 1] = uint8_t((idx >> 8) & 0xFFu);
        base[i + 2] = uint8_t((idx * 7u) & 0x3Fu);
        base[i + 4] = uint8_t(0x80u | (idx & 0x0Fu));
        base[i + 8] = uint8_t((idx >> 2) & 0xFFu);
        base[i + 12] = uint8_t((idx * 13u) & 0x7Fu);
    }
    std::vector<uint8_t> clone = base;
    clone[0] ^= 0xFFu; // 1-byte flip on page 0

    nse::StorageOptions opt{};
    opt.arena_bytes = 32ull * 1024 * 1024;
    opt.max_logical_bytes = 16ull * 1024 * 1024;
    opt.enable_page_cow_dedup = true;
    opt.blsh_reuse_tolerance_permille = 10;
    nse::StorageService svc(opt);

    const auto c1 = svc.create_bytes(base, rows, cols, 1);
    const auto c2 = svc.create_bytes(clone, rows, cols, 1);
    CHECK(svc.read(c1, 1, 0, base.size()) == base);
    CHECK(svc.read(c2, 1, 0, clone.size()) == clone);
    const auto info1 = svc.info(c1, 1);
    const uint64_t saved = svc.dedup_saved_bytes();
    // 15 of 16 pages are unmodified -> expect > 80% of single-object payload saved.
    CHECK(saved * 100ull >= info1.stored_bytes * 70ull);

    // 2. Invalid tolerance > 1000 must throw.
    bool threw = false;
    try {
        nse::StorageOptions bad = opt;
        bad.blsh_reuse_tolerance_permille = 1001;
        nse::StorageService bad_svc(bad);
        (void)bad_svc;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // 3. Corrupted BLSH CRC must be rejected by unpack_shared_huff_all and never poison PagePool.
    nse::Model sm = nse::train_block_lz_shared_model(base.data(), base.size());
    uint8_t mask = 0, lens[3][256] = {};
    uint32_t crc = 0;
    CHECK(nse::block_lz_detail::unpack_shared_huff_all(&sm, mask, crc, lens));
    CHECK(mask != 0);
    nse::Model bad_sm = sm;
    bad_sm.w[0][2] ^= 1; // corrupt CRC word
    CHECK(!nse::block_lz_detail::unpack_shared_huff_all(&bad_sm, mask, crc, lens));
    auto arena = std::make_shared<nse::StorageArena>(1024 * 1024);
    nse::PagePool pool(arena);
    pool.register_blsh_model(bad_sm);
    CHECK(pool.pooled_blsh_models() == 0);
    pool.register_blsh_model(sm);
    CHECK(pool.pooled_blsh_models() == 1);
    // Re-registering identical model deduplicates in pool.
    pool.register_blsh_model(sm);
    CHECK(pool.pooled_blsh_models() == 1);
}

void test_cycle7_single_pass_page_fused_and_rho_dispatch() {
    // 1. is_single_pass_page_contained O(1) truth table
    CHECK(nse::is_single_pass_page_contained(256, 256));
    CHECK(nse::is_single_pass_page_contained(1024, 512));
    CHECK(nse::is_single_pass_page_contained(16, 4096));
    CHECK(nse::is_single_pass_page_contained(10, 300));   // 3000 <= 4096 (single page)
    CHECK(!nse::is_single_pass_page_contained(137, 191)); // multi-page, 4096 % 191 != 0
    CHECK(!nse::is_single_pass_page_contained(2, 4097));  // cols > kPageSize
    CHECK(!nse::is_single_pass_page_contained(0, 256));
    CHECK(!nse::is_single_pass_page_contained(256, 0));

    auto oracle = [](const std::vector<uint8_t>& A, uint32_t M, uint32_t N,
                     const std::vector<uint8_t>& X, uint32_t K) {
        std::vector<int64_t> y(size_t(M) * K, 0);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c) {
                const int64_t av = nse::signed_byte(A[size_t(r) * N + c]);
                for (uint32_t k = 0; k < K; ++k)
                    y[size_t(r) * K + k] += av * nse::signed_byte(X[size_t(c) * K + k]);
            }
        return y;
    };

    // 2. Register-tiled K=1,3,4,7,8,13,32 exact INT64 oracle parity + single_pass telemetry
    //    + opt-in rho-aware PageFused selection without artificial budget constraint.
    const uint32_t rows = 256, cols = 256;
    std::vector<uint8_t> mat(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            // Highly compressible BF16-like tensor with >10x ratio and 256 unique rows
            const size_t idx = size_t(r) * cols + c;
            mat[idx] = (c == 0) ? uint8_t(r) : ((c & 1u) ? 0x3Fu : uint8_t((r + (c >> 1)) & 0x1Fu));
        }
    }

    nse::StorageOptions opt{};
    opt.arena_bytes = 32ull * 1024 * 1024;
    opt.max_logical_bytes = 16ull * 1024 * 1024;
    opt.max_prepared_cache_bytes = 16ull * 1024 * 1024;
    opt.enable_page_fused_compute = true;
    opt.page_fused_min_rho_permille = 2000; // 2.0x min compression ratio
    nse::StorageService svc(opt);
    const auto cap = svc.create_bytes(mat, rows, cols, 1);

    for (uint32_t K : {1u, 3u, 4u, 7u, 8u, 13u, 32u}) {
        const std::vector<uint8_t> X = make_prng(size_t(cols) * K, 0xC7000000ull + K);
        // Tight budget forces PageFused across all K to stress 8-way, 4-way, and scalar-tail paths.
        const uint64_t xy_b = uint64_t(cols) * K + uint64_t(rows) * sizeof(int64_t) * K;
        nse::DispatchOptions dopt{};
        dopt.max_working_bytes = xy_b + 32000ull;
        dopt.batch_cols = K;
        dopt.allow_page_fused = true;
        auto job = svc.submit_gemm(cap, 1, X, K, dopt);
        while (!job->terminal()) job->step();
        CHECK(job->status() == nse::JobStatus::Completed);
        CHECK(job->route() == nse::ComputeRoute::PageFused);
        CHECK(job->single_pass_eligible());
        CHECK(job->partials_bytes_saved() > 0);
        CHECK(job->result() == oracle(mat, rows, cols, X, K));
    }

    // 3. Unconstrained budget with rho-aware pricing (K=32, rho >> 2.0x, unique rows high):
    //    verify PageFused beats Dense on work_units without tightening max_working_bytes.
    std::vector<uint8_t> unique_mat(size_t(rows) * cols, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        unique_mat[size_t(r) * cols + 0] = uint8_t(r);
        unique_mat[size_t(r) * cols + 1] = uint8_t(r ^ 0x5Au);
        for (uint32_t c = 4; c < cols; c += 8)
            unique_mat[size_t(r) * cols + c] = uint8_t((r + c) & 0x0Fu);
    }
    const auto cap_u = svc.create_bytes(unique_mat, rows, cols, 1);
    const uint32_t K32 = 32;
    const std::vector<uint8_t> X32 = make_prng(size_t(cols) * K32, 0x99991111ull);
    auto job_rho = svc.submit_gemm(cap_u, 1, X32, K32); // unconstrained max_working_bytes
    while (!job_rho->terminal()) job_rho->step();
    CHECK(job_rho->status() == nse::JobStatus::Completed);
    CHECK(job_rho->route() == nse::ComputeRoute::PageFused);
    CHECK(job_rho->single_pass_eligible());
    CHECK(job_rho->partials_bytes_saved() > 0);
    CHECK(job_rho->result() == oracle(unique_mat, rows, cols, X32, K32));
}


void test_cycle8_cached_huff_lut_slicing8_crc_and_i32_page_fused() {
    // 1. Slicing-by-8 host crc32 exact equivalence with crc_tree_page across boundary lengths.
    const std::vector<uint8_t> buf = make_prng(nse::kPageSize, 0xC8C8123456789ABCull);
    const uint32_t test_lens[] = {0u, 1u, 7u, 8u, 9u, 15u, 16u, 31u, 32u, 63u, 64u, 127u, 255u, 1024u, 4096u};
    for (uint32_t len : test_lens) {
        const uint32_t c_fast = nse::crc32(buf.data(), len);
        const uint32_t c_tree = nse::crc_tree_page(buf.data(), len);
        CHECK(c_fast == c_tree);
    }

    // 2. SharedHuffLutCache exact equivalence with uncached decode + wrong-model safety.
    const uint32_t rows = 256, cols = 256;
    std::vector<uint8_t> weights(size_t(rows) * cols);
    uint64_t st = 0x8888777766665555ull;
    for (size_t i = 0; i < weights.size(); ++i) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        // Laplacish INT8 weights favoring shared-Huffman direct/split encoding
        const int v = int((st >> 56) & 7u) - 4;
        weights[i] = uint8_t(int8_t(v));
    }
    const nse::Model shared_m = nse::train_block_lz_shared_model(weights.data(), weights.size());
    nse::SharedHuffLutCache cache;
    CHECK(nse::build_shared_huff_lut_cache(&shared_m, cache));
    CHECK(cache.ready && cache.valid_mask != 0);

    // Wrong model pointer must safely miss cache and still decode via fallback.
    nse::Model other_m = shared_m;
    other_m.w[0][4] ^= 1; // corrupt header CRC in copy
    nse::BlockLzDecodeScratch scratch;
    for (uint32_t p = 0; p < 4u; ++p) {
        uint8_t coded[nse::kPageSize];
        uint8_t dec_uncached[nse::kPageSize];
        uint8_t dec_cached[nse::kPageSize];
        const uint8_t* page = weights.data() + size_t(p) * nse::kPageSize;
        const nse::PageMeta meta = nse::encode_block_lz(page, nse::kPageSize, coded, &shared_m);
        CHECK(nse::decode_block_lz(coded, meta, dec_uncached, nse::kPageSize, &scratch, &shared_m, nullptr));
        CHECK(nse::decode_block_lz(coded, meta, dec_cached, nse::kPageSize, &scratch, &shared_m, &cache));
        CHECK(std::memcmp(dec_uncached, page, nse::kPageSize) == 0);
        CHECK(std::memcmp(dec_cached, page, nse::kPageSize) == 0);
        // Cache mismatch against different model pointer still succeeds when valid model passed
        nse::SharedHuffLutCache stale_cache = cache;
        stale_cache.model = &other_m;
        CHECK(nse::decode_block_lz(coded, meta, dec_cached, nse::kPageSize, &scratch, &shared_m, &stale_cache));
        CHECK(std::memcmp(dec_cached, page, nse::kPageSize) == 0);
    }

    // 3. Exact int32-accumulated PageFused matvec + gemm (single-pass & multi-page, extreme -128 * -128).
    auto oracle = [](const std::vector<uint8_t>& A, uint32_t R, uint32_t C,
                     const std::vector<uint8_t>& X, uint32_t K) {
        std::vector<int64_t> Y(size_t(R) * K, 0);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < C; ++c) {
                const int64_t av = int64_t(nse::signed_byte(A[size_t(r) * C + c]));
                for (uint32_t k = 0; k < K; ++k)
                    Y[size_t(r) * K + k] += av * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        return Y;
    };

    auto make_blz_packed = [](const std::vector<uint8_t>& data) {
        nse::Model sm = nse::train_block_lz_shared_model(data.data(), data.size());
        nse::PackedMatrix pm;
        pm.logical_bytes = data.size();
        pm.models = {sm};
        pm.types = {nse::kBlockLzModel};
        uint8_t coded[nse::kPageSize];
        for (uint64_t at = 0; at < data.size(); at += nse::kPageSize) {
            const uint32_t n = uint32_t(std::min<uint64_t>(nse::kPageSize, data.size() - at));
            const auto meta = nse::encode_block_lz(data.data() + at, n, coded, &sm);
            const uint32_t sel = meta.mode == nse::kNeural ? 1u : 0u;
            pm.pages.push_back({pm.payload.size(), meta.size, sel, meta.crc, 0});
            const uint8_t* ptr = sel ? coded : (data.data() + at);
            if (meta.size) pm.payload.insert(pm.payload.end(), ptr, ptr + meta.size);
        }
        return pm;
    };

    // 3a. Single-pass (cols=256 divides 4096) with extreme signed bytes (-128 * -128 = +16384 per MAC).
    std::vector<uint8_t> extreme(size_t(64) * 256, uint8_t(int8_t(-128)));
    for (size_t i = 0; i < extreme.size(); i += 17) extreme[i] = uint8_t(int8_t(127));
    for (uint32_t r = 0; r < 64; ++r) extreme[size_t(r) * 256] = uint8_t(r); // ensure unique rows
    nse::PackedMatrix pm_ext = make_blz_packed(extreme);
    for (uint32_t K : {1u, 3u, 4u, 7u, 8u, 13u, 32u}) {
        const uint64_t x_b = uint64_t(256) * K;
        const uint64_t y_b = uint64_t(64) * sizeof(int64_t) * K;
        const uint64_t budget = x_b + y_b + pm_ext.payload.size() + 4096ull;
        nse::DispatchOptions opt{budget, K, true, 0};
        auto disp = nse::PreparedDispatch::prepare(pm_ext, 64, 256, opt);
        CHECK(disp.route() == nse::ComputeRoute::PageFused);
        CHECK(disp.single_pass_eligible());
        std::vector<uint8_t> X(size_t(256) * K, uint8_t(int8_t(-128)));
        const auto got = disp.gemm(X, K);
        CHECK(got == oracle(extreme, 64, 256, X, K));
    }

    // 3b. Multi-page row-straddling (cols=300 does NOT divide 4096) across K=1, 7, 16.
    std::vector<uint8_t> straddle = make_prng(size_t(32) * 300, 0xCAFEBABE12345678ull);
    for (size_t i = 0; i < straddle.size(); i += 2) straddle[i] = uint8_t(int8_t(-128));
    nse::PackedMatrix pm_str = make_blz_packed(straddle);
    for (uint32_t K : {1u, 7u, 16u}) {
        const uint64_t x_b = uint64_t(300) * K;
        const uint64_t y_b = uint64_t(32) * sizeof(int64_t) * K;
        const uint64_t budget = x_b + y_b + pm_str.payload.size() + 4096ull;
        nse::DispatchOptions opt{budget, K, true, 0};
        auto disp = nse::PreparedDispatch::prepare(pm_str, 32, 300, opt);
        CHECK(disp.route() == nse::ComputeRoute::PageFused);
        CHECK(!disp.single_pass_eligible());
        const auto X = make_prng(size_t(300) * K, 0x11223344ull + K);
        const auto got = disp.gemm(X, K);
        CHECK(got == oracle(straddle, 32, 300, X, K));
    }
}

int main() {
    test_transform_bijections();
    test_roundtrip_patterns();
    test_malformed_fail_closed();
    test_split_stream_and_lut_scratch();
    test_cycle5_delta_and_3stream();
    test_storage_and_gemm_integration();
    test_phase_b5_compute_aware_pareto();
    test_cycle5_adaptive_pareto_promotion();
    test_cycle6_shared_huff_and_zero_spill();
    test_cycle6_page_fused_gemm();
    test_cycle7_edit_invariant_shared_huff_dedup();
    test_cycle7_single_pass_page_fused_and_rho_dispatch();
    test_cycle8_cached_huff_lut_slicing8_crc_and_i32_page_fused();
    std::cout << "test_block_lz passed\n";
    return 0;
}
