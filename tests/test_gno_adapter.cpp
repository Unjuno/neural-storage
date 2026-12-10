#include "nse/gno_cvas.h"
#include "nse/train.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("test_gno_adapter FAIL: " + msg);
}

std::vector<int64_t> dense_matvec_oracle(const std::vector<uint8_t>& plain,
                                         uint32_t rows, uint32_t cols,
                                         const std::vector<uint8_t>& x) {
    std::vector<int64_t> y(rows, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        const uint8_t* row = plain.data() + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += int64_t(nse::signed_byte(row[c])) * int64_t(nse::signed_byte(x[c]));
        }
        y[r] = acc;
    }
    return y;
}

nse::PackedMatrix pack_plain(const std::vector<uint8_t>& plain,
                             const std::vector<nse::Model>& models,
                             const std::vector<uint8_t>& types) {
    nse::PackedMatrix pm;
    pm.logical_bytes = plain.size();
    pm.models = models;
    pm.types = types;
    std::array<uint8_t, nse::kPageSize> best{}, cand{};
    bool used_any = false;
    for (uint64_t addr = 0; addr < plain.size(); addr += nse::kPageSize) {
        const uint32_t len = uint32_t(std::min<uint64_t>(nse::kPageSize, plain.size() - addr));
        const uint8_t* src = plain.data() + addr;
        nse::PageMeta best_meta{len, nse::kRaw, nse::crc32(src, len)};
        uint32_t best_sel = 0;
        for (size_t m = 0; m < models.size(); ++m) {
            nse::PageMeta cm = (types[m] == nse::kCoordinateModel)
                                   ? nse::encode_coordinate(models[m], addr, src, len, cand.data())
                                   : nse::encode_page(models[m], src, len, cand.data());
            if (cm.mode == nse::kNeural && cm.size < best_meta.size) {
                best_meta = cm;
                best_sel = uint32_t(m + 1u);
                std::copy_n(cand.data(), cm.size, best.data());
            }
        }
        used_any = used_any || (best_sel != 0);
        pm.pages.push_back({pm.payload.size(), best_meta.size, best_sel, best_meta.crc, 0});
        const uint8_t* out = best_sel ? best.data() : src;
        pm.payload.insert(pm.payload.end(), out, out + best_meta.size);
    }
    if (!used_any) {
        pm.models.clear();
        pm.types.clear();
    }
    return pm;
}

void test_abi_and_wire() {
    nse::GnoExtentDesc d{};
    d.arena_offset = 0x0123456789ABCDEFULL;
    d.compressed_bytes = 1234u;
    d.logical_bytes = 4096u;
    d.crc32 = 0xDEADBEEFu;
    d.content_version = 7u;
    d.flags = nse::kGnoExtentValid | nse::kGnoExtentCowShared;
    d.model_slot = 2u;
    d.codec_mode = nse::kNeural;
    d.model_type = nse::kCoordinateModel;

    uint8_t wire[32]{};
    nse::gno_wire::encode_extent(d, wire);
    const auto d2 = nse::gno_wire::decode_extent(wire);
    check(std::memcmp(&d, &d2, sizeof(d)) == 0, "GnoExtentDesc little-endian round-trip");

    nse::GnoTensorView tv{};
    tv.object_handle = nse::GnoHandle::make(1, 0);
    tv.rows = 16;
    tv.cols = 64;
    tv.row_stride = 64;
    tv.base_vpn = 0;
    tv.elem_type = nse::kGnoElemInt8;
    tv.layout = nse::kGnoLayoutRowMajor;
    tv.asid = 0;
    tv.reserved = 0;
    check(nse::gno_wire::validate_tensor_view(tv), "valid TensorView accepted");

    auto bad = tv;
    bad.row_stride = 65;
    check(!nse::gno_wire::validate_tensor_view(bad), "non-contiguous stride rejected");
    bad = tv;
    bad.elem_type = 2;
    check(!nse::gno_wire::validate_tensor_view(bad), "unsupported elem_type rejected");
    bad = tv;
    bad.reserved = 1;
    check(!nse::gno_wire::validate_tensor_view(bad), "nonzero reserved rejected");
    bad = tv;
    bad.asid = nse::kGnoMaxAsids;
    check(!nse::gno_wire::validate_tensor_view(bad), "out-of-range ASID rejected");
}

void test_codecs_boundaries_and_overflow() {
    nse::GnoCvasAdapter adapter(1 << 20);
    std::mt19937 rng(42);

    // 1. All codecs & residual forms + odd boundary shapes
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {1, 1}, {3, 5000}, {17, 4097}, {64, 256}
    };
    nse::Model coord_aff{};
    coord_aff.w[1][5] = 1; // linear bit 4
    coord_aff.w[2][0] = 1; // constant bit
    nse::Model coord_nl{};
    coord_nl.w[0][0] = -1;
    coord_nl.w[0][7] = 1;
    coord_nl.w[0][8] = 1; // nonlinear 2-bit AND -> fallback tile

    for (auto [rows, cols] : shapes) {
        std::vector<uint8_t> plain(size_t(rows) * cols);
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = nse::coordinate_predict(coord_aff, i);
            if (i % 97 == 0) plain[i] ^= 0x5Au; // sparse patch list
        }
        // Train entropy model on leading page
        nse::Model ent{};
        nse::train_page(ent, plain.data(), uint32_t(std::min<size_t>(nse::kPageSize, plain.size())));

        auto pm = pack_plain(plain, {coord_aff, coord_nl, ent},
                             {nse::kCoordinateModel, nse::kCoordinateModel, nse::kEntropyModel});
        const auto h = adapter.admit_object(0, pm, rows, cols, nse::kGnoRightsAll);

        // Mutate caller's PackedMatrix to verify snapshot isolation
        if (!pm.payload.empty()) pm.payload[0] ^= 0xFFu;
        pm.models.clear();

        // Check full range read
        const auto got_all = adapter.read_range(h, 0, 0, plain.size());
        check(got_all == plain, "full read_range matches plaintext");

        // Check partial cross-page read
        if (plain.size() > 10) {
            const uint64_t off = plain.size() / 3;
            const uint64_t len = plain.size() / 2;
            const auto got_seg = adapter.read_range(h, 0, off, len);
            check(std::equal(got_seg.begin(), got_seg.end(), plain.begin() + off),
                  "partial read_range matches plaintext");
        }

        // Check matvec via tile scheduler
        std::vector<uint8_t> x(cols);
        for (auto& v : x) v = uint8_t(rng());
        const uint64_t jid = adapter.submit_matvec_job(h, 0, 0, x);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->desc.status == uint32_t(nse::GnoJobStatus::Completed),
              "matvec job completed");
        check(rec->output == dense_matvec_oracle(plain, rows, cols, x),
              "matvec matches independent dense oracle");

        adapter.retire_object(h, 0);
    }

    // 2. Zero-residual coordinate page consumes ZERO arena bytes
    {
        const uint32_t rows = 16, cols = 256;
        std::vector<uint8_t> plain(rows * cols);
        for (size_t i = 0; i < plain.size(); ++i) plain[i] = nse::coordinate_predict(coord_aff, i);
        auto pm = pack_plain(plain, {coord_aff}, {nse::kCoordinateModel});
        const uint64_t before_used = adapter.arena_stats().used_bytes;
        const auto h = adapter.admit_object(1, pm, rows, cols, nse::kGnoRightsAll);
        check(adapter.arena_stats().used_bytes == before_used,
              "zero-residual coordinate page occupies 0 arena bytes");
        std::vector<uint8_t> x(cols, 0x80u); // -128
        const uint64_t jid = adapter.submit_matvec_job(h, 1, 1, x);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        check(rec && rec->published && rec->output == dense_matvec_oracle(plain, rows, cols, x),
              "zero-residual direct matvec exact");
        adapter.retire_object(h, 1);
    }

    // 3. INT64 overflow test (> INT32_MAX: 1 x 200,000 of (-128)*(-128) = 3,276,800,000)
    {
        const uint32_t rows = 1, cols = 200000;
        nse::Model m_neg128{};
        m_neg128.w[0][0] = 1; // sign bit = 1 -> 0x80 (-128)
        std::vector<uint8_t> plain(cols, 0x80u);
        auto pm = pack_plain(plain, {m_neg128}, {nse::kCoordinateModel});
        const auto h = adapter.admit_object(2, pm, rows, cols, nse::kGnoRightsAll);
        std::vector<uint8_t> x(cols, 0x80u);
        const uint64_t jid = adapter.submit_matvec_job(h, 2, 0, x);
        adapter.drain_scheduler();
        const auto* rec = adapter.find_completed_job(jid);
        const int64_t expected = int64_t(cols) * 128LL * 128LL;
        check(expected > INT32_MAX, "overflow test exceeds INT32_MAX");
        check(rec && rec->published && rec->output.size() == 1 && rec->output[0] == expected,
              "INT64 accumulation exact above INT32_MAX");
        adapter.retire_object(h, 2);
    }

    check(adapter.arena_stats().used_bytes == 0, "all arena bytes reclaimed after retirements");
    check(adapter.live_extent_count() == 0, "all extent records reclaimed");
}

void test_corruption_oom_cow_pin_revoke_wrap_and_compact() {
    // Tight arena to test OOM atomicity, CoW, pin-drain, compaction, and generation wrap
    nse::GnoCvasAdapter adapter(32768);
    const uint32_t rows = 32, cols = 512; // 16 KiB = 4 pages
    std::vector<uint8_t> plain(rows * cols);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = uint8_t((i * 13 + 7) & 0xFFu);
    auto pm = pack_plain(plain, {}, {});

    // 1. CRC corruption rejected cleanly with zero arena leak
    {
        auto bad_pm = pm;
        bad_pm.payload[10] ^= 1u;
        bool threw = false;
        try {
            (void)adapter.admit_object(0, bad_pm, rows, cols, nse::kGnoRightsAll);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "CRC-corrupted admission rejected");
        check(adapter.arena_stats().used_bytes == 0, "zero arena leak after CRC failure");
    }

    // 2. Pin v1 with in-flight matvec, perform CoW update on page 2 (v2),
    //    verify old job still computes exact v1 while new job computes exact v2!
    const auto h = adapter.admit_object(0, pm, rows, cols, nse::kGnoRightsAll);
    std::vector<uint8_t> x(cols, 3u);
    const uint64_t j_v1 = adapter.submit_matvec_job(h, 0, 2, x);
    // Advance only 1 of 4 tiles so v1 stays pinned
    check(adapter.step_scheduler(1) == 1, "stepped 1 tile of v1 job");

    std::vector<uint8_t> page2_new(nse::kPageSize, 0x7Fu);
    const uint32_t v2 = adapter.update_page_cow(h, 0, 2, page2_new);
    check(v2 == 2u, "CoW update bumped version to 2");

    std::vector<uint8_t> plain_v2 = plain;
    std::copy(page2_new.begin(), page2_new.end(), plain_v2.begin() + 2 * nse::kPageSize);

    const uint64_t j_v2 = adapter.submit_matvec_job(h, 0, 0, x); // Higher priority band 0
    adapter.drain_scheduler();

    const auto* r_v1 = adapter.find_completed_job(j_v1);
    const auto* r_v2 = adapter.find_completed_job(j_v2);
    check(r_v1 && r_v1->published && r_v1->output == dense_matvec_oracle(plain, rows, cols, x),
          "pinned v1 job produced exact v1 output after CoW update");
    check(r_v2 && r_v2->published && r_v2->output == dense_matvec_oracle(plain_v2, rows, cols, x),
          "v2 job produced exact v2 output");
    // v1's old page 2 extent should now be reclaimed (4 live pages = 16 KiB)
    check(adapter.arena_stats().used_bytes == 16384, "old v1 extent reclaimed after pin drain");

    // 3. Rights revocation cancels in-flight job at page boundary & suppresses publication
    const uint64_t j_rev = adapter.submit_matvec_job(h, 0, 1, x);
    check(adapter.step_scheduler(1) == 1, "stepped 1 tile before revocation");
    adapter.set_object_rights(h, 0, nse::kGnoRightsRead | nse::kGnoRightsAdmin);
    adapter.drain_scheduler();
    const auto* r_rev = adapter.find_completed_job(j_rev);
    check(r_rev && !r_rev->published && r_rev->desc.status == uint32_t(nse::GnoJobStatus::Cancelled),
          "revoked job cancelled and output suppressed");

    // Restore rights and test pin-drain retirement + sliding compaction
    adapter.set_object_rights(h, 0, nse::kGnoRightsAll);
    const uint64_t j_pin = adapter.submit_matvec_job(h, 0, 1, x);
    check(adapter.step_scheduler(1) == 1, "pinned job in-flight");
    adapter.retire_object(h, 0);
    // New job on retiring handle must be rejected
    bool rejected = false;
    try {
        (void)adapter.submit_matvec_job(h, 0, 0, x);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "new job rejected on retiring handle");
    check(adapter.arena_stats().used_bytes == 16384, "extents retained while job pinned");
    adapter.drain_scheduler();
    const auto* r_pin = adapter.find_completed_job(j_pin);
    check(r_pin && r_pin->published && r_pin->output == dense_matvec_oracle(plain_v2, rows, cols, x),
          "pinned job completed during pin-drain retirement");
    check(adapter.arena_stats().used_bytes == 0, "all extents freed after pin-drain completes");

    // 4. Arena OOM atomicity (32 KiB arena cannot hold 40 KiB object)
    {
        std::vector<uint8_t> big(40960, 0x11u);
        auto big_pm = pack_plain(big, {}, {});
        bool oom = false;
        try {
            (void)adapter.admit_object(0, big_pm, 80, 512, nse::kGnoRightsAll);
        } catch (const std::exception&) {
            oom = true;
        }
        check(oom, "OOM admission rejected");
        check(adapter.arena_stats().used_bytes == 0, "zero leak on OOM admission");
    }

    // 5. Fragmentation + sliding compaction + GPU command ring
    {
        std::vector<uint8_t> small(4096, 0x33u);
        auto spm = pack_plain(small, {}, {});
        const auto h1 = adapter.admit_object(0, spm, 16, 256, nse::kGnoRightsAll);
        const auto h2 = adapter.admit_object(0, spm, 16, 256, nse::kGnoRightsAll);
        adapter.retire_object(h1, 0);
        // Compact via binary command ring
        nse::GnoCommandEntry cmd{};
        cmd.abi_magic = nse::kGnoAbiMagic;
        cmd.abi_version = nse::kGnoAbiVersion;
        cmd.opcode = uint32_t(nse::GnoOpcode::CompactArena);
        check(adapter.execute_command(cmd) == 0u, "CompactArena command succeeded");
        // Verify h2 still reads accurately after relocation
        std::vector<uint8_t> out;
        cmd.opcode = uint32_t(nse::GnoOpcode::LoadRange);
        cmd.handle = h2;
        cmd.asid = 0;
        cmd.arg0 = 0;
        cmd.arg1 = 4096;
        check(adapter.execute_command(cmd, nullptr, &out) == 0u && out == small,
              "LoadRange exact after arena sliding compaction");
        // Bad magic rejected
        cmd.abi_magic = 0x12345678u;
        check(adapter.execute_command(cmd, nullptr, &out) != 0u, "invalid ABI magic rejected");
        adapter.retire_object(h2, 0);
    }

    // 6. Generation-wrap permanent slot retirement
    {
        nse::GnoCvasAdapter wrap_adapter(16384);
        wrap_adapter.set_slot_generation_for_test(0, nse::kGnoMaxGeneration);
        std::vector<uint8_t> p(4096, 0x22u);
        auto spm = pack_plain(p, {}, {});
        const auto hw = wrap_adapter.admit_object(0, spm, 16, 256, nse::kGnoRightsAll);
        check(hw.slot() == 0 && hw.generation() == nse::kGnoMaxGeneration, "allocated max-gen slot 0");
        wrap_adapter.retire_object(hw, 0);
        check(wrap_adapter.is_slot_permanently_retired(0), "slot 0 permanently retired before wrap");
        const auto hw2 = wrap_adapter.admit_object(0, spm, 16, 256, nse::kGnoRightsAll);
        check(hw2.slot() != 0, "permanently retired slot 0 never reused");
        wrap_adapter.retire_object(hw2, 0);
    }
}

// ============================================================================
// 512 Seeded Lifecycle Traces against Independent State-Machine Oracle
// (Exceeds docs/gpu-native-os-contract.md Section 5 requirement of >= 256 traces)
// ============================================================================
void test_512_seeded_lifecycle_traces() {
    struct OracleObj {
        uint32_t asid = 0;
        uint32_t rows = 0, cols = 0;
        uint32_t rights = 0;
        bool retiring = false;
        std::vector<uint8_t> plain;
    };
    struct OracleJob {
        nse::GnoHandle handle{};
        uint32_t asid = 0;
        uint32_t admitted_epoch = 0;
        bool expect_cancelled = false;
        std::vector<int64_t> expected_y;
    };

    nse::Model m_coord{};
    m_coord.w[1][4] = 1;
    m_coord.w[3][0] = 1;

    constexpr uint32_t kNumTraces = 512;
    constexpr uint32_t kStepsPerTrace = 20;

    for (uint32_t seed = 1; seed <= kNumTraces; ++seed) {
        std::mt19937 rng(seed * 2654435761u + 17u);
        nse::GnoCvasAdapter adapter(131072);
        std::map<uint64_t, OracleObj> live_objs;
        std::map<uint64_t, OracleJob> active_jobs;
        std::array<uint32_t, nse::kGnoMaxAsids> oracle_epochs{};
        oracle_epochs.fill(1u);

        for (uint32_t step = 0; step < kStepsPerTrace; ++step) {
            const uint32_t op = rng() % 7u;
            if (op <= 1u && live_objs.size() < 4u) {
                // Admit a new object
                const uint32_t asid = rng() % 4u;
                const uint32_t rows = 8u + (rng() % 24u);
                const uint32_t cols = 128u + (rng() % 3u) * 128u;
                std::vector<uint8_t> plain(size_t(rows) * cols);
                const bool structured = (rng() % 2u) == 0u;
                for (size_t i = 0; i < plain.size(); ++i) {
                    plain[i] = structured ? nse::coordinate_predict(m_coord, i) : uint8_t(rng());
                    if (structured && (rng() % 64u) == 0u) plain[i] ^= uint8_t(1u + (rng() % 7u));
                }
                auto pm = structured ? pack_plain(plain, {m_coord}, {nse::kCoordinateModel})
                                     : pack_plain(plain, {}, {});
                try {
                    const auto h = adapter.admit_object(asid, pm, rows, cols, nse::kGnoRightsAll);
                    live_objs[h.raw] = OracleObj{asid, rows, cols, nse::kGnoRightsAll, false, std::move(plain)};
                } catch (const std::exception&) {
                    // Arena full is acceptable and must leave state consistent
                }
            } else if (op == 2u && !live_objs.empty()) {
                // Page-granular CoW update on a random live object
                auto it = live_objs.begin();
                std::advance(it, rng() % live_objs.size());
                auto& obj = it->second;
                if (obj.retiring || !(obj.rights & nse::kGnoRightsWrite)) continue;
                const uint32_t num_pages = uint32_t((obj.plain.size() + nse::kPageSize - 1u) / nse::kPageSize);
                const uint32_t pidx = rng() % num_pages;
                const uint32_t plen = uint32_t(std::min<size_t>(nse::kPageSize, obj.plain.size() - size_t(pidx) * nse::kPageSize));
                std::vector<uint8_t> newp(plen);
                for (auto& b : newp) b = uint8_t(rng());
                try {
                    (void)adapter.update_page_cow(nse::GnoHandle{it->first}, obj.asid, pidx, newp);
                    std::copy(newp.begin(), newp.end(), obj.plain.begin() + size_t(pidx) * nse::kPageSize);
                } catch (const std::exception&) {
                    // OOM CoW must leave oracle plaintext unchanged
                }
            } else if (op == 3u && !live_objs.empty()) {
                // Submit matvec job
                auto it = live_objs.begin();
                std::advance(it, rng() % live_objs.size());
                const auto& obj = it->second;
                if (obj.retiring || !(obj.rights & nse::kGnoRightsCompute)) continue;
                std::vector<uint8_t> x(obj.cols);
                for (auto& v : x) v = uint8_t(rng());
                try {
                    const uint32_t band = rng() % nse::kGnoSchedBands;
                    const uint64_t jid = adapter.submit_matvec_job(nse::GnoHandle{it->first}, obj.asid, band, x);
                    active_jobs[jid] = OracleJob{
                        nse::GnoHandle{it->first}, obj.asid, oracle_epochs[obj.asid], false,
                        dense_matvec_oracle(obj.plain, obj.rows, obj.cols, x)
                    };
                } catch (const std::exception&) {
                    // Band full
                }
            } else if (op == 4u) {
                // Step scheduler 1..3 tiles
                adapter.step_scheduler(1u + (rng() % 3u));
            } else if (op == 5u && !live_objs.empty()) {
                // Revoke rights epoch on an ASID
                const uint32_t asid = rng() % 4u;
                adapter.revoke_asid_epoch(asid);
                ++oracle_epochs[asid];
                for (auto& kv : active_jobs) {
                    if (kv.second.asid == asid && !adapter.find_completed_job(kv.first)) {
                        kv.second.expect_cancelled = true;
                    }
                }
            } else if (op == 6u && !live_objs.empty()) {
                // Compact arena or retire an object
                if ((rng() % 2u) == 0u) {
                    (void)adapter.compact_arena();
                } else {
                    auto it = live_objs.begin();
                    std::advance(it, rng() % live_objs.size());
                    if (!it->second.retiring) {
                        adapter.retire_object(nse::GnoHandle{it->first}, it->second.asid);
                        live_objs.erase(it);
                    }
                }
            }

            // Verify all newly finished jobs against independent oracle
            for (auto jit = active_jobs.begin(); jit != active_jobs.end(); ) {
                const auto* rec = adapter.find_completed_job(jit->first);
                if (!rec) {
                    ++jit;
                    continue;
                }
                if (jit->second.expect_cancelled) {
                    check(!rec->published && rec->desc.status == uint32_t(nse::GnoJobStatus::Cancelled),
                          "seed=" + std::to_string(seed) + " step=" + std::to_string(step) +
                              " revoked job must be cancelled");
                } else {
                    check(rec->published && rec->desc.status == uint32_t(nse::GnoJobStatus::Completed),
                          "seed=" + std::to_string(seed) + " step=" + std::to_string(step) +
                              " authorized job must publish");
                    check(rec->output == jit->second.expected_y,
                          "seed=" + std::to_string(seed) + " step=" + std::to_string(step) +
                              " job output mismatch vs oracle");
                }
                jit = active_jobs.erase(jit);
            }
        }

        // Drain remaining jobs and verify
        adapter.drain_scheduler();
        for (const auto& kv : active_jobs) {
            const auto* rec = adapter.find_completed_job(kv.first);
            check(rec != nullptr, "drained job must finish");
            if (kv.second.expect_cancelled) {
                check(!rec->published, "cancelled drained job must not publish");
            } else {
                check(rec->published && rec->output == kv.second.expected_y,
                      "drained job output mismatch seed=" + std::to_string(seed));
            }
        }
        // Retire remaining live objects and verify zero arena leak
        for (const auto& kv : live_objs) {
            adapter.retire_object(nse::GnoHandle{kv.first}, kv.second.asid);
        }
        check(adapter.arena_stats().used_bytes == 0,
              "arena leak at end of trace seed=" + std::to_string(seed));
        check(adapter.live_extent_count() == 0,
              "extent leak at end of trace seed=" + std::to_string(seed));
    }
}

void test_async_pipeline_sim_sanity() {
    nse::GnoAsyncPipelineConfig sync_cfg{};
    sync_cfg.pipeline_stages = 1;
    nse::GnoAsyncPipelineConfig dbl_cfg{};
    dbl_cfg.pipeline_stages = 2;

    const auto r1 = nse::simulate_gno_async_pipeline(16ULL << 20, 1ULL << 20, 4096, 4096, 100000, 16ULL << 20, 1.0, sync_cfg);
    const auto r2 = nse::simulate_gno_async_pipeline(16ULL << 20, 1ULL << 20, 4096, 4096, 100000, 16ULL << 20, 1.0, dbl_cfg);
    check(r1.is_hypothetical_simulation && r2.is_hypothetical_simulation, "sim flagged hypothetical");
    check(r2.cvas_async_overlap_ns <= r1.cvas_sync_ns, "double-buffered async overlap <= sync on large 16 MiB transfer");
    check(r2.io_reduction_ratio > 10.0, "16:1 compression reduces simulated I/O bytes > 10x");
}

} // namespace

int main() {
    try {
        test_abi_and_wire();
        test_codecs_boundaries_and_overflow();
        test_corruption_oom_cow_pin_revoke_wrap_and_compact();
        test_512_seeded_lifecycle_traces();
        test_async_pipeline_sim_sanity();
        std::cout << "nse_gno_adapter_tests PASS (ABI, codecs, boundaries, INT64 overflow, CoW/pin/revoke/wrap/compact, 512 seeded oracle traces)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
