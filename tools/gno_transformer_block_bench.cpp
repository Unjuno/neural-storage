#include "nse/gno_transformer_block.h"
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct BenchRow {
    std::string profile_name;
    std::string codecs_summary;
    uint32_t d_model = 0u;
    uint32_t d_ff = 0u;
    uint32_t num_heads = 0u;
    uint32_t rank = 0u;
    uint32_t K = 0u;
    uint64_t logical_weight_bytes = 0u;
    uint64_t compressed_weight_bytes = 0u;
    double weight_compression_ratio = 1.0;
    nse::GnoTransformerLayerComparison cmp{};
};

void write_profile_json(std::ostream& os,
                        const std::string& indent,
                        const nse::GnoTransformerRunResult& r) {
    const auto& p = r.total_profile;
    os << indent << "{\n"
       << indent << "  \"gemm_launches\": " << r.gemm_launches << ",\n"
       << indent << "  \"warp_waves\": " << p.warp_waves << ",\n"
       << indent << "  \"active_lane_utilization_pct\": " << p.active_lane_utilization_pct() << ",\n"
       << indent << "  \"hbm_read_tx_128b\": " << p.hbm_read_tx_128b << ",\n"
       << indent << "  \"hbm_write_tx_128b\": " << p.hbm_write_tx_128b << ",\n"
       << indent << "  \"total_hbm_bytes\": " << p.total_hbm_bytes() << ",\n"
       << indent << "  \"decompressed_hbm_writeback_bytes\": " << p.decompressed_hbm_writeback_bytes << ",\n"
       << indent << "  \"max_smem_bytes\": " << p.smem_footprint_bytes << ",\n"
       << indent << "  \"smem_bank_conflicts\": " << p.smem_bank_conflicts << ",\n"
       << indent << "  \"indicative_host_cpu_ms\": " << r.host_cpu_ms << ",\n"
       << indent << "  \"stage_hbm_bytes\": {\n"
       << indent << "    \"qkv\": " << r.qkv_profile.total_hbm_bytes() << ",\n"
       << indent << "    \"o_proj\": " << r.o_profile.total_hbm_bytes() << ",\n"
       << indent << "    \"gate_up\": " << r.gate_up_profile.total_hbm_bytes() << ",\n"
       << indent << "    \"down_proj\": " << r.down_profile.total_hbm_bytes() << "\n"
       << indent << "  }\n"
       << indent << "}";
}

void write_results_json(std::ostream& os, const std::vector<BenchRow>& rows) {
    os << "{\n";
    os << "  \"methodology\": \"Deterministic Warp-32 functional simulation of a complete 7-projection Transformer decoder layer (Q/K/V, exact integer multi-head causal attention, O + skip, Gate/Up + exact integer ReLU-gate, Down + skip) with 128B coalesced HBM transaction counting, 32-bank shared-memory conflict counting, and analytical HBM roofline ratios. Host CPU timings are indicative simulator runtimes only; physical CUDA GPU wall-clock validation is tracked separately in Issue #1.\",\n";
    os << "  \"warp_size\": 32,\n";
    os << "  \"hbm_cacheline_bytes\": 128,\n";
    os << "  \"smem_banks\": 32,\n";
    os << "  \"smem_limit_bytes\": " << nse::kGnoMaxSharedBytes << ",\n";
    os << "  \"results\": [\n";
    os << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n"
           << "      \"profile\": \"" << r.profile_name << "\",\n"
           << "      \"codecs\": \"" << r.codecs_summary << "\",\n"
           << "      \"d_model\": " << r.d_model << ",\n"
           << "      \"d_ff\": " << r.d_ff << ",\n"
           << "      \"num_heads\": " << r.num_heads << ",\n"
           << "      \"rank\": " << r.rank << ",\n"
           << "      \"K\": " << r.K << ",\n"
           << "      \"logical_weight_bytes\": " << r.logical_weight_bytes << ",\n"
           << "      \"compressed_weight_bytes\": " << r.compressed_weight_bytes << ",\n"
           << "      \"weight_compression_ratio\": " << r.weight_compression_ratio << ",\n"
           << "      \"bit_exact_independent_vs_dense\": "
           << (r.cmp.bit_exact_independent_vs_dense ? "true" : "false") << ",\n"
           << "      \"bit_exact_fused_vs_dense\": "
           << (r.cmp.bit_exact_fused_vs_dense ? "true" : "false") << ",\n"
           << "      \"dense_reference\": ";
        write_profile_json(os, "      ", r.cmp.dense);
        os << ",\n      \"independent_compressed\": ";
        write_profile_json(os, "      ", r.cmp.independent);
        os << ",\n      \"fused_zero_decomp\": ";
        write_profile_json(os, "      ", r.cmp.fused);
        os << ",\n"
           << "      \"analytical_hbm_speedup_fused_vs_dense\": " << r.cmp.hbm_speedup_fused_vs_dense << ",\n"
           << "      \"analytical_hbm_speedup_fused_vs_independent\": " << r.cmp.hbm_speedup_fused_vs_independent << ",\n"
           << "      \"analytical_hbm_speedup_independent_vs_dense\": " << r.cmp.hbm_speedup_independent_vs_dense << ",\n"
           << "      \"hbm_reduction_fused_vs_dense_pct\": " << r.cmp.hbm_reduction_fused_vs_dense_pct << ",\n"
           << "      \"hbm_reduction_fused_vs_independent_pct\": " << r.cmp.hbm_reduction_fused_vs_independent_pct << "\n"
           << "    }" << ((i + 1u < rows.size()) ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_json_path;
        if (argc >= 2) {
            out_json_path = argv[1];
        }

        nse::GnoTransformerConfig cfg{};
        cfg.d_model = 256u;
        cfg.d_ff = 512u;
        cfg.num_heads = 4u;
        cfg.max_rank = 2u;
        cfg.proj_shift = 6u;
        cfg.attn_score_shift = 7u;
        cfg.gate_shift = 4u;
        cfg.causal_mask = true;

        struct ProfileSpec {
            std::string name;
            std::string codecs;
            nse::GnoLayerCodecProfile profile;
        };
        const std::vector<ProfileSpec> specs = {
            {"lowrank_fused", "7x ExactLowRankPage (QKV shared V, Gate/Up shared V)",
             nse::GnoLayerCodecProfile::HomogeneousLowRank},
            {"heterogeneous_3codec", "QKV+Gate/Up ExactLowRankPage, O BytePlaneDirect4(swizzled), Down BlockLz(coop)",
             nse::GnoLayerCodecProfile::Heterogeneous3Codec},
        };

        const uint32_t ks[] = {1u, 8u, 16u};
        std::vector<BenchRow> rows;
        rows.reserve(specs.size() * 3u);

        for (const auto& sp : specs) {
            const auto layer = nse::build_transformer_decoder_layer(cfg, sp.profile, 2026u);
            const uint64_t logical_b = layer.total_logical_weight_bytes();
            const uint64_t comp_b = layer.total_compressed_weight_bytes();
            const double cr = double(logical_b) / double(std::max<uint64_t>(1u, comp_b));

            std::mt19937 rng(9090u + uint32_t(sp.profile) * 31u);
            for (uint32_t K : ks) {
                std::vector<uint8_t> X(size_t(cfg.d_model) * K, 0u);
                for (auto& b : X) b = nse::gno_tx::i8_to_u8(int8_t(int(rng() % 121u) - 60));

                const auto cmp = nse::compare_transformer_layer_modes(layer, X, K);
                if (!cmp.bit_exact_independent_vs_dense || !cmp.bit_exact_fused_vs_dense) {
                    throw std::runtime_error("Bit-exact parity FAILED on " + sp.name +
                                             " K=" + std::to_string(K));
                }
                if (cmp.fused.total_profile.smem_bank_conflicts != 0u ||
                    cmp.independent.total_profile.smem_bank_conflicts != 0u) {
                    throw std::runtime_error("Non-zero bank conflicts on " + sp.name +
                                             " K=" + std::to_string(K));
                }
                if (cmp.fused.total_profile.decompressed_hbm_writeback_bytes != 0u ||
                    cmp.fused.total_profile.smem_footprint_bytes > nse::kGnoMaxSharedBytes) {
                    throw std::runtime_error("Writeback/smem invariant violated on " + sp.name);
                }
                if (!(cmp.fused.total_profile.total_hbm_bytes() <
                          cmp.independent.total_profile.total_hbm_bytes() &&
                      cmp.independent.total_profile.total_hbm_bytes() <
                          cmp.dense.total_profile.total_hbm_bytes())) {
                    throw std::runtime_error("Strict HBM ordering violated on " + sp.name);
                }

                BenchRow row;
                row.profile_name = sp.name;
                row.codecs_summary = sp.codecs;
                row.d_model = cfg.d_model;
                row.d_ff = cfg.d_ff;
                row.num_heads = cfg.num_heads;
                row.rank = layer.qkv_shared_basis.rank;
                row.K = K;
                row.logical_weight_bytes = logical_b;
                row.compressed_weight_bytes = comp_b;
                row.weight_compression_ratio = cr;
                row.cmp = cmp;
                rows.push_back(row);

                std::cout << std::fixed << std::setprecision(2)
                          << sp.name << " K=" << K
                          << " | CR=" << cr << "x"
                          << " | Launches=" << cmp.fused.gemm_launches << " vs " << cmp.independent.gemm_launches
                          << " | HBM(Fused/Indep/Dense)="
                          << cmp.fused.total_profile.total_hbm_bytes() << " / "
                          << cmp.independent.total_profile.total_hbm_bytes() << " / "
                          << cmp.dense.total_profile.total_hbm_bytes()
                          << " | Speedup(vsDense/vsIndep)="
                          << cmp.hbm_speedup_fused_vs_dense << "x / "
                          << cmp.hbm_speedup_fused_vs_independent << "x"
                          << " | Conflicts=" << cmp.fused.total_profile.smem_bank_conflicts
                          << " | MaxSmem=" << cmp.fused.total_profile.smem_footprint_bytes << "B"
                          << " | WB=" << cmp.fused.total_profile.decompressed_hbm_writeback_bytes << "B"
                          << " | ActiveLane=" << cmp.fused.total_profile.active_lane_utilization_pct() << "%"
                          << " | HostCPU=" << cmp.fused.host_cpu_ms << "ms\n";
            }
        }

        if (!out_json_path.empty()) {
            std::ofstream out(out_json_path, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("cannot open output JSON: " + out_json_path);
            write_results_json(out, rows);
            std::cout << "Wrote " << out_json_path << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gno_transformer_block_bench FAIL: " << e.what() << '\n';
        return 1;
    }
}
