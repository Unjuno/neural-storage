#pragma once
#include "dispatch.h"
#include "structured_compute.h"
#include <array>
#include <deque>
#include <filesystem>
#include <memory>
#include <string>

namespace nse {
enum StorageRight : uint32_t { Read=1, Write=2, Compute=4, Manage=8, AllRights=15 };
// Flat simulation boundary: no pointer-bearing field. The service checks the
// caller ASID supplied by its trusted scheduler; these are not secret tokens or
// a process sandbox. Session IDs distinguish instances within this process.
// Capabilities are ephemeral and must be reacquired after reopen/restart;
// only object handles and content/access versions are persisted.
struct StorageCapability {
    uint64_t session,handle,content_version,access_epoch;
    uint32_t asid,rights;
};
static_assert(sizeof(StorageCapability)==40,"storage capability ABI");
struct StorageInfo {
    uint64_t handle,content_version,logical_bytes,stored_bytes,arena_offset;
    uint32_t rows,cols,owner,reserved;
};
static_assert(sizeof(StorageInfo)==56,"storage info ABI");
struct StorageOptions {
    uint64_t arena_bytes=64ull*1024*1024;
    uint64_t max_logical_bytes=64ull*1024*1024;
    uint32_t max_objects=1024,max_grants=64;
    // Optional bounded multi-entry LRU immutable execution-plan cache (holding
    // PreparedDispatch and/or StructuredDispatch entries). Charges the sum of
    // selected logical working-set estimates (including input/output/scratch).
    // Zero disables retention. This is not a total process/VRAM memory cap.
    uint64_t max_prepared_cache_bytes=0;
};
struct StructuredStats {
    uint64_t incremental_plan_patches=0;
    uint64_t lowrank_factor_patches=0;
    uint64_t lowrank_collinear_merges=0;
    uint64_t auto_dense_lowrank_patches=0;
    uint64_t content_dedup_hits=0;
    uint64_t sidecar_loaded_plans=0;
    uint64_t multi_gemm_calls=0;
    uint64_t multi_gemm_projections=0;
    uint64_t shared_vx_cache_hits=0;
    uint64_t fused_mlp_calls=0;
    uint64_t drift_compactions=0;
};
struct MultiGemmResult {
    std::vector<std::vector<int64_t>> outputs;
    std::vector<StructuredRoute> routes;
    std::vector<StructuredGemmStats> stats;
    uint32_t cache_hits=0;
    uint32_t shared_vx_hits=0;
};
struct FusedMlpResult {
    std::vector<int64_t> output;
    StructuredRoute route_w1=StructuredRoute::Dense;
    StructuredRoute route_w2=StructuredRoute::Dense;
    uint32_t cache_hits=0;
};
enum class JobStatus { Queued, Prepared, Computed, Completed, Cancelled, Failed };
namespace storage_detail { struct Control;struct Job; }

class ComputeJob {
    std::shared_ptr<storage_detail::Job> job_;
    explicit ComputeJob(std::shared_ptr<storage_detail::Job>);
    friend class StorageService;
public:
    ComputeJob(const ComputeJob&)=delete;
    ComputeJob& operator=(const ComputeJob&)=delete;
    // Each call advances one CPU phase: prepare, compute, then publication.
    // Cancellation/revocation is checked between phases. A phase is synchronous
    // and is not a preemptible GPU page kernel or a calibrated time slice.
    void step();
    void cancel() noexcept;
    JobStatus status() const noexcept;
    bool terminal() const noexcept;
    const std::vector<int64_t>& result() const;
    const std::string& error() const noexcept;
    ComputeRoute route() const;
    bool is_structured() const noexcept;
    StructuredRoute structured_route() const;
    uint32_t batch_cols() const noexcept;
    StructuredGemmStats gemm_stats() const;
    uint64_t content_version() const noexcept;
    bool reused_preparation() const noexcept;
};

// Single-thread functional storage service. Compressed object bytes reside in
// a fixed arena. Native model/directory metadata is host simulation control
// state. Computation candidates, host metadata and preparation peaks are outside
// the arena-byte budget and are priced separately by PreparedDispatch and
// StructuredDispatch.
class StorageService {
    std::shared_ptr<storage_detail::Control> control_;
public:
    explicit StorageService(StorageOptions options={},const std::filesystem::path& journal_path={});
    ~StorageService();
    StorageService(const StorageService&)=delete;
    StorageService& operator=(const StorageService&)=delete;
    StorageService(StorageService&&) noexcept;
    StorageService& operator=(StorageService&&) noexcept;
    StorageCapability create(const PackedMatrix&,uint32_t rows,uint32_t cols,uint32_t owner_asid);
    // A one-feature coordinate model is fitted on at most the first 4 KiB.
    // Its complete payload+401-byte bank must beat raw storage to be retained.
    StorageCapability create_bytes(const std::vector<uint8_t>&,uint32_t rows,uint32_t cols,uint32_t owner_asid);
    StorageCapability capability(uint64_t handle,uint32_t caller_asid) const;
    std::vector<StorageCapability> list(uint32_t caller_asid) const;
    StorageInfo info(const StorageCapability&,uint32_t caller_asid) const;
    std::vector<uint8_t> read(const StorageCapability&,uint32_t caller_asid,uint64_t offset,uint64_t length) const;
    // Copy-on-write: changed pages are re-encoded using the existing model bank.
    // Old jobs pin their admitted version; new readers must obtain the new cap.
    StorageCapability write(const StorageCapability&,uint32_t caller_asid,uint64_t offset,const std::vector<uint8_t>&);
    // Online algebraic low-rank update: validates old_w + delta_U * delta_V^T in [-128, 127],
    // commits a new CoW version, and incrementally patches cached ExactLowRank plans in
    // O((M + N) * delta_r) with collinear factor merging.
    StorageCapability write_lowrank_delta(const StorageCapability&,uint32_t caller_asid,
                                          int32_t delta_r,const int32_t* delta_u,const int32_t* delta_v,
                                          const ExactLowRankLowRankPatchConfig& cfg={});
    // Refit a bounded coordinate candidate; replace only if packed arrays shrink.
    StorageCapability optimize(const StorageCapability&,uint32_t caller_asid);
    StorageCapability grant(const StorageCapability&,uint32_t caller_asid,uint32_t target_asid,uint32_t rights);
    void revoke(const StorageCapability&,uint32_t caller_asid,uint32_t target_asid);
    void erase(const StorageCapability&,uint32_t caller_asid);
    std::shared_ptr<ComputeJob> submit(const StorageCapability&,uint32_t caller_asid,
                                       const std::vector<uint8_t>& input,DispatchOptions options={});
    // Batched structured GEMM using 6-route StructuredDispatch (SparseCSR,
    // ExactLowRank, BytePlane, Direct, Dictionary, Dense) with optional
    // version-pinned plan caching bounded by max_prepared_cache_bytes.
    std::shared_ptr<ComputeJob> submit_gemm(const StorageCapability&,uint32_t caller_asid,
                                            const std::vector<uint8_t>& input,uint32_t k_cols,
                                            StructuredDispatchOptions options={});
    // Shared-input multi-projection GEMM: validates all capabilities and dimensions
    // upfront, pins versions under CoW, and runs all projections against shared_input
    // with per-projection LRU and cross-handle content-addressed plan reuse.
    MultiGemmResult execute_multi_gemm(const std::vector<StorageCapability>& caps,uint32_t caller_asid,
                                       const std::vector<uint8_t>& shared_input,uint32_t k_cols,
                                       StructuredDispatchOptions options={});
    // Zero-decompression 2-layer fused MLP: Layer 1 (W1 * X) -> exact integer ReLU +
    // arithmetic right-shift requantization + [-128, 127] clamp -> Layer 2 (W2 * H).
    FusedMlpResult execute_fused_mlp(const StorageCapability& cap_w1,const StorageCapability& cap_w2,
                                     uint32_t caller_asid,const std::vector<uint8_t>& input_x,
                                     uint32_t k_cols,uint32_t requant_shift=4,bool apply_relu=true,
                                     StructuredDispatchOptions options={});
    // Adaptive plan-cache drift compaction: re-prepares drifted cached plans from live
    // object bytes and atomically replaces cache entries while preserving CoW immutability.
    size_t compact_drifted_plans(uint32_t max_rank_threshold=8,double max_residual_ratio=0.08,
                                 StructuredDispatchOptions options={});
    // Persistent CRC-32 verified binary plan sidecar (atomic write via .tmp + rename).
    size_t save_plan_cache(const std::string& path) const;
    size_t load_plan_cache(const std::string& path);
    uint64_t arena_used_bytes() const;
    uint64_t current_object_bytes() const;
    // Conservative logical charge of retained LRU cache entries, not allocation/RSS.
    uint64_t prepared_cache_charge() const;
    size_t prepared_cache_entries() const;
    uint64_t incremental_plan_patches() const;
    StructuredStats structured_stats() const;
    uint64_t journal_sequence() const;
    bool repaired_tail() const;
};

// Bounded four-priority phase scheduler; priority zero is highest. Round-robin
// within each priority. Strict priorities can starve lower-priority work.
class StorageScheduler {
    std::array<std::deque<std::shared_ptr<ComputeJob>>,4> queues_;
    size_t capacity_;
public:
    explicit StorageScheduler(size_t capacity=32):capacity_(capacity){
        if(!capacity)throw std::invalid_argument("zero scheduler capacity");
    }
    size_t pending() const;
    void submit(std::shared_ptr<ComputeJob>,uint32_t priority=1);
    bool tick();
};
}
