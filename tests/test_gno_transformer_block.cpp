#include "nse/gno_transformer_block.h"
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define NSE_CHECK(cond)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("NSE_CHECK failed at line ") +                    \
                                     std::to_string(__LINE__) + ": " #cond);                       \
        }                                                                                          \
    } while (0)

namespace {

std::vector<int64_t> scalar_gemm_oracle(const std::vector<uint8_t>& W, uint32_t rows, uint32_t cols,
                                        const std::vector<uint8_t>& X, uint32_t K) {
    std::vector<int64_t> Y(size_t(rows) * K, 0);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const int64_t w = int64_t(nse::signed_byte(W[size_t(r) * cols + c]));
            for (uint32_t k = 0u; k < K; ++k) {
                Y[size_t(r) * K + k] += w * int64_t(nse::signed_byte(X[size_t(c) * K + k]));
            }
        }
    }
    return Y;
}

bool has_nonzero_i64(const std::vector<int64_t>& v) {
    for (int64_t x : v) {
        if (x != 0) return true;
    }
    return false;
}

void verify_layer_configuration(const nse::GnoTransformerConfig& cfg,
                                nse::GnoLayerCodecProfile profile,
                                const std::string& label) {
    const auto layer = nse::build_transformer_decoder_layer(cfg, profile, 2026u);
    NSE_CHECK(layer.qkv_can_fuse());
    NSE_CHECK(layer.gate_up_can_fuse());
    NSE_CHECK(layer.W_Q.compressed_pages == layer.W_Q.extents.size());
    NSE_CHECK(layer.W_K.compressed_pages == layer.W_K.extents.size());
    NSE_CHECK(layer.W_V.compressed_pages == layer.W_V.extents.size());
    NSE_CHECK(layer.W_O.compressed_pages == layer.W_O.extents.size());
    NSE_CHECK(layer.W_gate.compressed_pages == layer.W_gate.extents.size());
    NSE_CHECK(layer.W_up.compressed_pages == layer.W_up.extents.size());
    NSE_CHECK(layer.W_down.compressed_pages == layer.W_down.extents.size());
    NSE_CHECK(layer.total_compressed_weight_bytes() < layer.total_logical_weight_bytes());

    if (profile == nse::GnoLayerCodecProfile::Heterogeneous3Codec) {
        NSE_CHECK(layer.W_Q.codec_mode == nse::kGnoCodecLowRankPage);
        NSE_CHECK(layer.W_O.codec_mode == nse::kGnoCodecBytePlaneDirect4);
        NSE_CHECK(layer.W_down.codec_mode == nse::kGnoCodecBlockLz);
    }

    const uint32_t ks[] = {1u, 8u, 16u};
    std::mt19937 rng(7777u + uint32_t(profile) * 100u);
    for (uint32_t K : ks) {
        std::vector<uint8_t> X(size_t(cfg.d_model) * K, 0u);
        for (auto& b : X) {
            const int v = int(rng() % 121u) - 60;
            b = nse::gno_tx::i8_to_u8(int8_t(v));
        }

        const auto cmp = nse::compare_transformer_layer_modes(layer, X, K);
        NSE_CHECK(cmp.dense.ok);
        NSE_CHECK(cmp.independent.ok);
        NSE_CHECK(cmp.fused.ok);

        // Verify DenseReference itself against an independent textbook scalar oracle on Q and Down
        const auto q_scalar = scalar_gemm_oracle(layer.W_Q.plain, cfg.d_model, cfg.d_model, X, K);
        NSE_CHECK(cmp.dense.q_i64 == q_scalar);
        const auto down_scalar = scalar_gemm_oracle(
            layer.W_down.plain, cfg.d_model, cfg.d_ff, cmp.dense.mlp_act_i8, K);
        NSE_CHECK(cmp.dense.down_i64 == down_scalar);

        // Ensure all 7 projection outputs and final output are genuinely non-trivial
        NSE_CHECK(has_nonzero_i64(cmp.dense.q_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.k_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.v_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.o_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.gate_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.up_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.down_i64));
        NSE_CHECK(has_nonzero_i64(cmp.dense.output_i64));

        // 100% bit-exact parity across ALL 7 projections + final int64_t / int8_t outputs
        NSE_CHECK(cmp.bit_exact_independent_vs_dense);
        NSE_CHECK(cmp.bit_exact_fused_vs_dense);

        // Exact 0 shared-memory bank conflicts across ALL 7 projections
        NSE_CHECK(cmp.independent.total_profile.smem_bank_conflicts == 0u);
        NSE_CHECK(cmp.fused.total_profile.smem_bank_conflicts == 0u);
        NSE_CHECK(cmp.fused.qkv_profile.smem_bank_conflicts == 0u);
        NSE_CHECK(cmp.fused.o_profile.smem_bank_conflicts == 0u);
        NSE_CHECK(cmp.fused.gate_up_profile.smem_bank_conflicts == 0u);
        NSE_CHECK(cmp.fused.down_profile.smem_bank_conflicts == 0u);

        // Exact 0 B decompressed weight writeback to HBM
        NSE_CHECK(cmp.independent.total_profile.decompressed_hbm_writeback_bytes == 0u);
        NSE_CHECK(cmp.fused.total_profile.decompressed_hbm_writeback_bytes == 0u);

        // <= 48 KiB max shared memory per block
        NSE_CHECK(cmp.independent.total_profile.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);
        NSE_CHECK(cmp.fused.total_profile.smem_footprint_bytes <= nse::kGnoMaxSharedBytes);

        // Kernel launch reduction: 4 < 7
        NSE_CHECK(cmp.dense.gemm_launches == 7u);
        NSE_CHECK(cmp.independent.gemm_launches == 7u);
        NSE_CHECK(cmp.fused.gemm_launches == 4u);

        // Strict HBM traffic reduction: FusedZeroDecomp < IndependentCompressed < DenseReference
        NSE_CHECK(cmp.fused.total_profile.total_hbm_bytes() <
                  cmp.independent.total_profile.total_hbm_bytes());
        NSE_CHECK(cmp.independent.total_profile.total_hbm_bytes() <
                  cmp.dense.total_profile.total_hbm_bytes());
        NSE_CHECK(cmp.hbm_speedup_fused_vs_dense > 1.0);
        NSE_CHECK(cmp.hbm_speedup_fused_vs_independent > 1.0);

        std::cout << "[" << label << " K=" << K << "] parity=EXACT"
                  << " launches=" << cmp.fused.gemm_launches << "/" << cmp.independent.gemm_launches
                  << " conflicts=" << cmp.fused.total_profile.smem_bank_conflicts
                  << " wb=" << cmp.fused.total_profile.decompressed_hbm_writeback_bytes
                  << " smem=" << cmp.fused.total_profile.smem_footprint_bytes << "B"
                  << " hbm_fused=" << cmp.fused.total_profile.total_hbm_bytes()
                  << " hbm_indep=" << cmp.independent.total_profile.total_hbm_bytes()
                  << " hbm_dense=" << cmp.dense.total_profile.total_hbm_bytes()
                  << " speedup_vs_dense=" << cmp.hbm_speedup_fused_vs_dense << "x\n";
    }
}

void test_two_layer_chained_decoder() {
    nse::GnoTransformerConfig cfg{};
    cfg.d_model = 128u;
    cfg.d_ff = 256u;
    cfg.num_heads = 4u;
    cfg.max_rank = 2u;

    const auto layer0 = nse::build_transformer_decoder_layer(
        cfg, nse::GnoLayerCodecProfile::HomogeneousLowRank, 3001u);
    const auto layer1 = nse::build_transformer_decoder_layer(
        cfg, nse::GnoLayerCodecProfile::Heterogeneous3Codec, 3002u);

    const uint32_t K = 8u;
    std::mt19937 rng(4242u);
    std::vector<uint8_t> X(size_t(cfg.d_model) * K, 0u);
    for (auto& b : X) b = nse::gno_tx::i8_to_u8(int8_t(int(rng() % 101u) - 50));

    const auto d0 = nse::run_transformer_decoder_layer(layer0, X, K, nse::GnoTransformerExecMode::DenseReference);
    const auto d1 = nse::run_transformer_decoder_layer(layer1, d0.output_i8, K, nse::GnoTransformerExecMode::DenseReference);

    const auto f0 = nse::run_transformer_decoder_layer(layer0, X, K, nse::GnoTransformerExecMode::FusedZeroDecomp);
    const auto f1 = nse::run_transformer_decoder_layer(layer1, f0.output_i8, K, nse::GnoTransformerExecMode::FusedZeroDecomp);

    NSE_CHECK(d0.ok && d1.ok && f0.ok && f1.ok);
    NSE_CHECK(nse::transformer_results_bit_exact(f0, d0));
    NSE_CHECK(nse::transformer_results_bit_exact(f1, d1));
    NSE_CHECK(f0.total_profile.smem_bank_conflicts == 0u);
    NSE_CHECK(f1.total_profile.smem_bank_conflicts == 0u);
    NSE_CHECK(f0.total_profile.decompressed_hbm_writeback_bytes == 0u);
    NSE_CHECK(f1.total_profile.decompressed_hbm_writeback_bytes == 0u);
    NSE_CHECK(f0.gemm_launches == 4u && f1.gemm_launches == 4u);
}

} // namespace

int main() {
    try {
        nse::GnoTransformerConfig cfg_std{};
        cfg_std.d_model = 256u;
        cfg_std.d_ff = 256u;
        cfg_std.num_heads = 4u;
        cfg_std.max_rank = 2u;

        verify_layer_configuration(cfg_std, nse::GnoLayerCodecProfile::HomogeneousLowRank,
                                   "HomogeneousLowRank_256x256");
        verify_layer_configuration(cfg_std, nse::GnoLayerCodecProfile::Heterogeneous3Codec,
                                   "Heterogeneous3Codec_256x256");

        nse::GnoTransformerConfig cfg_ff2x{};
        cfg_ff2x.d_model = 128u;
        cfg_ff2x.d_ff = 256u;
        cfg_ff2x.num_heads = 4u;
        cfg_ff2x.max_rank = 2u;

        verify_layer_configuration(cfg_ff2x, nse::GnoLayerCodecProfile::HomogeneousLowRank,
                                   "HomogeneousLowRank_128x256");
        verify_layer_configuration(cfg_ff2x, nse::GnoLayerCodecProfile::Heterogeneous3Codec,
                                   "Heterogeneous3Codec_128x256");

        test_two_layer_chained_decoder();

        std::cout << "test_gno_transformer_block: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_gno_transformer_block FAIL: " << e.what() << '\n';
        return 1;
    }
}
