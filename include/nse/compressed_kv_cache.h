#pragma once

#include "storage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nse {

struct KvCacheConfig {
    uint32_t max_seq_len = 0;
    uint32_t d_head = 0;
    uint32_t caller_asid = 1;
    StructuredDispatchOptions dispatch_opts{};
};

struct KvAttentionConfig {
    bool causal = false;
    // When causal == true:
    // If causal_offset == UINT32_MAX, aligns the final query column with active_seq_len - 1:
    //   base = (active_seq_len >= q_tokens) ? (active_seq_len - q_tokens) : 0
    //   causal_limit(q) = min(active_seq_len - 1, base + q)
    // Otherwise:
    //   causal_limit(q) = min(active_seq_len - 1, causal_offset + q)
    uint32_t causal_offset = std::numeric_limits<uint32_t>::max();
    bool apply_relu = true;
    uint32_t shift_right = 4;
    uint32_t top_k = 0; // 0 = disabled; >0 keeps top_k largest logits in [0, valid_len)
};

struct KvAppendStats {
    uint32_t tokens_appended = 0;
    uint32_t active_seq_len = 0;
    uint64_t incremental_patches_k = 0;
    uint64_t incremental_patches_v = 0;

    uint64_t total_incremental_patches() const noexcept {
        return incremental_patches_k + incremental_patches_v;
    }
};

struct KvAttentionResult {
    std::vector<int64_t> scores_i64;  // (active_seq_len x q_tokens), row-major
    std::vector<int64_t> context_i64; // (d_head x q_tokens), row-major
    StructuredRoute route_k = StructuredRoute::Dense;
    StructuredRoute route_v = StructuredRoute::Dense;
    bool k_cache_hit = false;
    bool v_cache_hit = false;
    uint32_t active_seq_len = 0;
    bool zero_dense_kv_decompression = false;
};

struct DenseKvAttentionResult {
    std::vector<int64_t> scores_i64;  // (active_seq_len x q_tokens), row-major
    std::vector<int64_t> context_i64; // (d_head x q_tokens), row-major
};

namespace kv_detail {

inline uint32_t valid_key_len_for_query(uint32_t active_seq_len,
                                        uint32_t q_tokens,
                                        uint32_t q_idx,
                                        const KvAttentionConfig& acfg) noexcept {
    if (active_seq_len == 0) {
        return 0;
    }
    if (!acfg.causal) {
        return active_seq_len;
    }
    uint64_t base = 0;
    if (acfg.causal_offset == std::numeric_limits<uint32_t>::max()) {
        base = (active_seq_len >= q_tokens) ? uint64_t(active_seq_len - q_tokens) : 0;
    } else {
        base = uint64_t(acfg.causal_offset);
    }
    const uint64_t limit = std::min<uint64_t>(uint64_t(active_seq_len) - 1, base + uint64_t(q_idx));
    return static_cast<uint32_t>(limit + 1);
}

inline int8_t requantize_logit(int64_t logit, bool apply_relu, uint32_t shift_right) noexcept {
    int64_t v = logit;
    if (apply_relu && v < 0) {
        v = 0;
    }
    const int64_t shifted = v >> shift_right;
    const int64_t clamped = std::clamp<int64_t>(shifted, int64_t(-128), int64_t(127));
    return static_cast<int8_t>(clamped);
}

// Requantizes row-major int64_t scores (score_rows x q_tokens, with score_rows >= active_seq_len)
// into row-major uint8_t (int8_t bit-pattern) P_i8 of shape (out_rows x q_tokens).
// Rows >= valid_len (including rows >= active_seq_len) are zeroed.
inline std::vector<uint8_t> requantize_attention_scores(
    const int64_t* scores,
    uint32_t score_rows,
    uint32_t active_seq_len,
    uint32_t out_rows,
    uint32_t q_tokens,
    const KvAttentionConfig& acfg) {
    if (acfg.shift_right >= 63u) {
        throw std::invalid_argument("CompressedKvCache: shift_right must be < 63");
    }
    if (active_seq_len > score_rows || active_seq_len > out_rows) {
        throw std::invalid_argument("CompressedKvCache: active_seq_len exceeds score/output rows");
    }
    std::vector<uint8_t> p_i8(size_t(out_rows) * q_tokens, 0);
    if (active_seq_len == 0 || q_tokens == 0) {
        return p_i8;
    }

    std::vector<uint32_t> indices;
    if (acfg.top_k > 0) {
        indices.reserve(active_seq_len);
    }

    for (uint32_t q = 0; q < q_tokens; ++q) {
        const uint32_t valid_len = valid_key_len_for_query(active_seq_len, q_tokens, q, acfg);
        if (valid_len == 0) {
            continue;
        }
        if (acfg.top_k > 0 && acfg.top_k < valid_len) {
            indices.resize(valid_len);
            for (uint32_t r = 0; r < valid_len; ++r) {
                indices[r] = r;
            }
            const auto cmp = [&](uint32_t lhs, uint32_t rhs) {
                const int64_t lv = scores[size_t(lhs) * q_tokens + q];
                const int64_t rv = scores[size_t(rhs) * q_tokens + q];
                if (lv != rv) {
                    return lv > rv;
                }
                return lhs < rhs;
            };
            std::nth_element(indices.begin(), indices.begin() + acfg.top_k, indices.end(), cmp);
            for (uint32_t i = 0; i < acfg.top_k; ++i) {
                const uint32_t r = indices[i];
                const int8_t w = requantize_logit(scores[size_t(r) * q_tokens + q],
                                                  acfg.apply_relu, acfg.shift_right);
                p_i8[size_t(r) * q_tokens + q] = struct_detail::from_i8(w);
            }
        } else {
            for (uint32_t r = 0; r < valid_len; ++r) {
                const int8_t w = requantize_logit(scores[size_t(r) * q_tokens + q],
                                                  acfg.apply_relu, acfg.shift_right);
                p_i8[size_t(r) * q_tokens + q] = struct_detail::from_i8(w);
            }
        }
    }
    return p_i8;
}

inline std::vector<uint8_t> build_padded_k(const std::vector<uint8_t>& k_rows,
                                           uint32_t seq_len,
                                           uint32_t max_seq_len,
                                           uint32_t d_head) {
    const uint64_t total = struct_detail::checked_mul64(max_seq_len, d_head);
    std::vector<uint8_t> buf(size_t(total), 0);
    if (seq_len > 0) {
        std::copy(k_rows.begin(), k_rows.end(), buf.begin());
    }
    return buf;
}

inline std::vector<uint8_t> build_padded_v_t(const std::vector<uint8_t>& v_rows,
                                             uint32_t seq_len,
                                             uint32_t max_seq_len,
                                             uint32_t d_head) {
    const uint64_t total = struct_detail::checked_mul64(d_head, max_seq_len);
    std::vector<uint8_t> buf(size_t(total), 0);
    for (uint32_t t = 0; t < seq_len; ++t) {
        const size_t src_row = size_t(t) * d_head;
        for (uint32_t d = 0; d < d_head; ++d) {
            buf[size_t(d) * max_seq_len + t] = v_rows[src_row + d];
        }
    }
    return buf;
}

} // namespace kv_detail

// Exact dense int8 -> int64 attention oracle matching CompressedKvCache::attend().
inline DenseKvAttentionResult dense_kv_attention_reference(
    const std::vector<uint8_t>& k_rows,
    const std::vector<uint8_t>& v_rows,
    uint32_t active_seq_len,
    uint32_t d_head,
    const std::vector<uint8_t>& q_t_bytes,
    uint32_t q_tokens,
    const KvAttentionConfig& acfg = {}) {
    if (d_head == 0 || q_tokens == 0) {
        throw std::invalid_argument("dense_kv_attention_reference: d_head and q_tokens must be positive");
    }
    if (acfg.shift_right >= 63u) {
        throw std::invalid_argument("dense_kv_attention_reference: shift_right must be < 63");
    }
    const uint64_t kv_bytes = struct_detail::checked_mul64(active_seq_len, d_head);
    const uint64_t q_bytes = struct_detail::checked_mul64(d_head, q_tokens);
    if (k_rows.size() != kv_bytes || v_rows.size() != kv_bytes) {
        throw std::invalid_argument("dense_kv_attention_reference: K/V shape mismatch");
    }
    if (q_t_bytes.size() != q_bytes) {
        throw std::invalid_argument("dense_kv_attention_reference: Q^T shape mismatch");
    }

    DenseKvAttentionResult out;
    out.scores_i64.assign(size_t(active_seq_len) * q_tokens, 0);
    out.context_i64.assign(size_t(d_head) * q_tokens, 0);
    if (active_seq_len == 0) {
        return out;
    }

    // Phase 1: S = K * Q^T  (active_seq_len x d_head) * (d_head x q_tokens)
    for (uint32_t t = 0; t < active_seq_len; ++t) {
        const size_t k_off = size_t(t) * d_head;
        for (uint32_t d = 0; d < d_head; ++d) {
            const int64_t kv = int64_t(struct_detail::to_i8(k_rows[k_off + d]));
            if (kv == 0) {
                continue;
            }
            const size_t q_off = size_t(d) * q_tokens;
            const size_t s_off = size_t(t) * q_tokens;
            for (uint32_t q = 0; q < q_tokens; ++q) {
                const int64_t qv = int64_t(struct_detail::to_i8(q_t_bytes[q_off + q]));
                out.scores_i64[s_off + q] += kv * qv;
            }
        }
    }

    // Phase 2: Requantize S -> P_i8 (active_seq_len x q_tokens)
    const auto p_i8 = kv_detail::requantize_attention_scores(
        out.scores_i64.data(), active_seq_len, active_seq_len, active_seq_len, q_tokens, acfg);

    // Phase 3: C = V^T * P_i8  (d_head x active_seq_len) * (active_seq_len x q_tokens)
    for (uint32_t d = 0; d < d_head; ++d) {
        const size_t c_off = size_t(d) * q_tokens;
        for (uint32_t t = 0; t < active_seq_len; ++t) {
            const int64_t vv = int64_t(struct_detail::to_i8(v_rows[size_t(t) * d_head + d]));
            if (vv == 0) {
                continue;
            }
            const size_t p_off = size_t(t) * q_tokens;
            for (uint32_t q = 0; q < q_tokens; ++q) {
                const int64_t pv = int64_t(struct_detail::to_i8(p_i8[p_off + q]));
                out.context_i64[c_off + q] += vv * pv;
            }
        }
    }
    return out;
}

// H13a: Zero-Decompression Streaming Compressed KV-Cache & Direct Integer Attention.
// Stores K (max_seq_len x d_head) and V^T (d_head x max_seq_len) as StorageService handles
// so both QK^T and PV execute as direct compressed GEMMs with zero transposition and zero
// dense KV decompression.
class CompressedKvCache {
    StorageService* store_ = nullptr;
    KvCacheConfig cfg_{};
    StorageCapability k_cap_{};
    StorageCapability vt_cap_{};
    bool has_handles_ = false;
    uint32_t active_seq_len_ = 0;

    static void validate_config(const KvCacheConfig& cfg) {
        if (cfg.max_seq_len == 0 || cfg.d_head == 0) {
            throw std::invalid_argument("CompressedKvCache: max_seq_len and d_head must be positive");
        }
        (void)struct_detail::checked_mul64(cfg.max_seq_len, cfg.d_head);
    }

    std::shared_ptr<ComputeJob> run_gemm_job(const StorageCapability& cap,
                                             const std::vector<uint8_t>& input,
                                             uint32_t k_cols) const {
        auto job = store_->submit_gemm(cap, cfg_.caller_asid, input, k_cols, cfg_.dispatch_opts);
        job->step();
        if (job->status() != JobStatus::Prepared) {
            throw std::runtime_error("CompressedKvCache prepare failed: " + job->error());
        }
        job->step();
        if (job->status() != JobStatus::Computed) {
            throw std::runtime_error("CompressedKvCache compute failed: " + job->error());
        }
        job->step();
        if (job->status() != JobStatus::Completed) {
            throw std::runtime_error("CompressedKvCache publish failed: " + job->error());
        }
        return job;
    }

    CompressedKvCache(StorageService& store,
                      const KvCacheConfig& cfg,
                      StorageCapability k_cap,
                      StorageCapability vt_cap,
                      uint32_t active_seq_len)
        : store_(&store),
          cfg_(cfg),
          k_cap_(k_cap),
          vt_cap_(vt_cap),
          has_handles_(true),
          active_seq_len_(active_seq_len) {
        validate_config(cfg_);
        if (active_seq_len_ > cfg_.max_seq_len) {
            throw std::invalid_argument("CompressedKvCache: active_seq_len exceeds max_seq_len");
        }
        const auto k_info = store_->info(k_cap_, cfg_.caller_asid);
        const auto v_info = store_->info(vt_cap_, cfg_.caller_asid);
        if (k_info.rows != cfg_.max_seq_len || k_info.cols != cfg_.d_head) {
            throw std::invalid_argument("CompressedKvCache: K handle shape mismatch");
        }
        if (v_info.rows != cfg_.d_head || v_info.cols != cfg_.max_seq_len) {
            throw std::invalid_argument("CompressedKvCache: V_T handle shape mismatch");
        }
    }

public:
    CompressedKvCache(StorageService& store, const KvCacheConfig& cfg)
        : store_(&store), cfg_(cfg) {
        validate_config(cfg_);
        const size_t total = size_t(struct_detail::checked_mul64(cfg_.max_seq_len, cfg_.d_head));
        const std::vector<uint8_t> zeros(total, 0);
        k_cap_ = store_->create_bytes(zeros, cfg_.max_seq_len, cfg_.d_head, cfg_.caller_asid);
        vt_cap_ = store_->create_bytes(zeros, cfg_.d_head, cfg_.max_seq_len, cfg_.caller_asid);
        has_handles_ = true;
        active_seq_len_ = 0;
    }

    CompressedKvCache(StorageService& store,
                      const KvCacheConfig& cfg,
                      const std::vector<uint8_t>& k_rows,
                      const std::vector<uint8_t>& v_rows,
                      uint32_t seq_len)
        : store_(&store), cfg_(cfg) {
        validate_config(cfg_);
        prefill(k_rows, v_rows, seq_len);
    }

    static CompressedKvCache attach(StorageService& store,
                                    const KvCacheConfig& cfg,
                                    StorageCapability k_cap,
                                    StorageCapability vt_cap,
                                    uint32_t active_seq_len) {
        return CompressedKvCache(store, cfg, k_cap, vt_cap, active_seq_len);
    }

    void prefill(const std::vector<uint8_t>& k_rows,
                 const std::vector<uint8_t>& v_rows,
                 uint32_t seq_len) {
        if (seq_len > cfg_.max_seq_len) {
            throw std::invalid_argument("CompressedKvCache::prefill: seq_len exceeds max_seq_len");
        }
        const uint64_t expected = struct_detail::checked_mul64(seq_len, cfg_.d_head);
        if (k_rows.size() != expected || v_rows.size() != expected) {
            throw std::invalid_argument("CompressedKvCache::prefill: K/V buffer size mismatch");
        }
        const auto k_buf = kv_detail::build_padded_k(k_rows, seq_len, cfg_.max_seq_len, cfg_.d_head);
        const auto vt_buf = kv_detail::build_padded_v_t(v_rows, seq_len, cfg_.max_seq_len, cfg_.d_head);

        if (has_handles_) {
            store_->erase(k_cap_, cfg_.caller_asid);
            store_->erase(vt_cap_, cfg_.caller_asid);
            has_handles_ = false;
        }
        k_cap_ = store_->create_bytes(k_buf, cfg_.max_seq_len, cfg_.d_head, cfg_.caller_asid);
        vt_cap_ = store_->create_bytes(vt_buf, cfg_.d_head, cfg_.max_seq_len, cfg_.caller_asid);
        has_handles_ = true;
        active_seq_len_ = seq_len;
    }

    KvAppendStats append_tokens(const std::vector<uint8_t>& new_k_rows,
                                const std::vector<uint8_t>& new_v_rows,
                                uint32_t num_new_tokens) {
        if (!has_handles_) {
            throw std::logic_error("CompressedKvCache::append_tokens: handles not initialized");
        }
        if (num_new_tokens > cfg_.max_seq_len - active_seq_len_) {
            throw std::invalid_argument("CompressedKvCache::append_tokens: exceeds max_seq_len");
        }
        const uint64_t expected = struct_detail::checked_mul64(num_new_tokens, cfg_.d_head);
        if (new_k_rows.size() != expected || new_v_rows.size() != expected) {
            throw std::invalid_argument("CompressedKvCache::append_tokens: K/V buffer size mismatch");
        }
        KvAppendStats stats{};
        stats.tokens_appended = num_new_tokens;
        if (num_new_tokens == 0) {
            stats.active_seq_len = active_seq_len_;
            return stats;
        }

        // 1. Append contiguous rows to K at offset active_seq_len * d_head (triggers H9a incremental patching)
        const uint64_t k_offset = struct_detail::checked_mul64(active_seq_len_, cfg_.d_head);
        const uint64_t patches_before_k = store_->incremental_plan_patches();
        k_cap_ = store_->write(k_cap_, cfg_.caller_asid, k_offset, new_k_rows);
        stats.incremental_patches_k = store_->incremental_plan_patches() - patches_before_k;

        // 2. Append columns [active_seq_len, active_seq_len + num_new_tokens) across all d_head rows of V_T
        //    in a single compact dirty-span write so H9a patches only the newly appended entries.
        const uint64_t span_start = uint64_t(active_seq_len_);
        const uint64_t span_end =
            struct_detail::checked_mul64(cfg_.d_head - 1, cfg_.max_seq_len) +
            uint64_t(active_seq_len_) + uint64_t(num_new_tokens);
        const uint64_t span_len = span_end - span_start;
        auto span = store_->read(vt_cap_, cfg_.caller_asid, span_start, span_len);
        for (uint32_t t = 0; t < num_new_tokens; ++t) {
            const size_t src_row = size_t(t) * cfg_.d_head;
            for (uint32_t d = 0; d < cfg_.d_head; ++d) {
                span[size_t(d) * cfg_.max_seq_len + t] = new_v_rows[src_row + d];
            }
        }
        const uint64_t patches_before_v = store_->incremental_plan_patches();
        vt_cap_ = store_->write(vt_cap_, cfg_.caller_asid, span_start, span);
        stats.incremental_patches_v = store_->incremental_plan_patches() - patches_before_v;

        active_seq_len_ += num_new_tokens;
        stats.active_seq_len = active_seq_len_;
        return stats;
    }

    KvAttentionResult attend(const std::vector<uint8_t>& q_t_bytes,
                             uint32_t q_tokens,
                             const KvAttentionConfig& acfg = {}) const {
        if (!has_handles_) {
            throw std::logic_error("CompressedKvCache::attend: handles not initialized");
        }
        if (q_tokens == 0) {
            throw std::invalid_argument("CompressedKvCache::attend: q_tokens must be positive");
        }
        if (acfg.shift_right >= 63u) {
            throw std::invalid_argument("CompressedKvCache::attend: shift_right must be < 63");
        }
        const uint64_t expected_q = struct_detail::checked_mul64(cfg_.d_head, q_tokens);
        if (q_t_bytes.size() != expected_q) {
            throw std::invalid_argument("CompressedKvCache::attend: q_t_bytes shape mismatch");
        }

        // Phase 1: S = K * Q^T  (max_seq_len x d_head) * (d_head x q_tokens)
        auto job_k = run_gemm_job(k_cap_, q_t_bytes, q_tokens);
        const auto& scores_full = job_k->result();

        // Phase 2: Causal mask + optional top_k + ReLU + arithmetic right shift + int8 clamp -> P_i8
        const auto p_i8 = kv_detail::requantize_attention_scores(
            scores_full.data(), cfg_.max_seq_len, active_seq_len_, cfg_.max_seq_len, q_tokens, acfg);

        // Phase 3: C = V_T * P_i8  (d_head x max_seq_len) * (max_seq_len x q_tokens)
        auto job_v = run_gemm_job(vt_cap_, p_i8, q_tokens);

        KvAttentionResult res;
        res.scores_i64.assign(scores_full.begin(),
                              scores_full.begin() + std::ptrdiff_t(size_t(active_seq_len_) * q_tokens));
        res.context_i64 = job_v->result();
        res.route_k = job_k->structured_route();
        res.route_v = job_v->structured_route();
        res.k_cache_hit = job_k->reused_preparation();
        res.v_cache_hit = job_v->reused_preparation();
        res.active_seq_len = active_seq_len_;
        res.zero_dense_kv_decompression =
            (res.route_k != StructuredRoute::Dense && res.route_v != StructuredRoute::Dense);
        return res;
    }

    uint32_t compact(double max_residual_ratio = 0.08, uint32_t max_rank = 16) {
        return static_cast<uint32_t>(
            store_->compact_drifted_plans(max_rank, max_residual_ratio, cfg_.dispatch_opts));
    }

    uint32_t save_checkpoint(const std::string& sidecar_path) const {
        return static_cast<uint32_t>(store_->save_plan_cache(sidecar_path));
    }

    uint32_t load_checkpoint(const std::string& sidecar_path) {
        return static_cast<uint32_t>(store_->load_plan_cache(sidecar_path));
    }

    uint32_t active_seq_len() const noexcept { return active_seq_len_; }
    uint32_t max_seq_len() const noexcept { return cfg_.max_seq_len; }
    uint32_t d_head() const noexcept { return cfg_.d_head; }
    const KvCacheConfig& config() const noexcept { return cfg_; }
    StorageCapability k_capability() const noexcept { return k_cap_; }
    StorageCapability v_t_capability() const noexcept { return vt_cap_; }
};

} // namespace nse
