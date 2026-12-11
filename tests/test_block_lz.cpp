#include <cstring>
#include "nse/block_lz.h"
#include "nse/dispatch.h"
#include "nse/storage.h"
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
    opt_compute.direct_compute_bonus_permille = 250;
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
    opt.adaptive_compute_bonus_permille = 250;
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

int main() {
    test_transform_bijections();
    test_roundtrip_patterns();
    test_malformed_fail_closed();
    test_split_stream_and_lut_scratch();
    test_cycle5_delta_and_3stream();
    test_storage_and_gemm_integration();
    test_phase_b5_compute_aware_pareto();
    test_cycle5_adaptive_pareto_promotion();
    std::cout << "test_block_lz passed\n";
    return 0;
}
