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
struct StorageStats {
    uint64_t read_ops=0,write_ops=0,compute_jobs=0,compute_cols=0;
};
static_assert(sizeof(StorageStats)==32,"storage stats ABI");
struct StorageOptions {
    uint64_t arena_bytes=64ull*1024*1024;
    uint64_t max_logical_bytes=64ull*1024*1024;
    uint32_t max_objects=1024,max_grants=64;
    // Optional bounded multi-entry LRU immutable execution-plan cache (holding
    // PreparedDispatch and/or StructuredDispatch entries). Charges the sum of
    // selected logical working-set estimates (including input/output/scratch).
    // Zero disables retention. This is not a total process/VRAM memory cap.
    uint64_t max_prepared_cache_bytes=0;
    // Optional page-granular Copy-on-Write and content-addressed compressed
    // page deduplication in StorageArena. Default false preserves v0.2
    // monolithic object-image arena accounting; true shares immutable clean
    // compressed pages across versions and objects with exact byte equality.
    bool enable_page_cow_dedup=false;
    // Optional integer neural entropy (rANS) candidate during create_bytes/optimize.
    // Default false avoids paying ~35 ms CPU training and 26x read-latency overhead
    // when entropy coding yields marginal (<15%) savings on unstructured text/random data.
    bool enable_entropy_codec=false;
    // Phase B.5 compute-aware Pareto codec weight (per-mille of logical page
    // bytes, 0..1000). Default 0 minimizes exact stored bytes. Positive values
    // add (lambda/1000)*page_len cost to non-direct codecs so compute-heavy
    // matrices retain direct-computable Coordinate pages unless another codec
    // saves more than lambda/1000 of the page size.
    uint32_t direct_compute_bonus_permille=0;
    // Adaptive Phase B.5 auto-promotion during optimize()/write(): when an
    // object's observed cumulative compute_cols reaches this threshold
    // (default 0 = disabled), optimize() and write() apply at least
    // adaptive_compute_bonus_permille (0..1000) so compute-hot objects
    // self-promote to direct-computable Coordinate pages while cold/read-only
    // objects remain storage-minimal.
    uint64_t adaptive_compute_col_threshold=0;
    uint32_t adaptive_compute_bonus_permille=250;
    // Phase C.5: enable ComputeRoute::PageFused in submit()/submit_gemm() so
    // tight working-set budgets stream 4 KiB tile decodes directly into INT64
    // GEMM accumulation without O(M*N) dense materialization.
    bool enable_page_fused_compute=false;
    // Phase B.7: max sampled bit-cost overhead (permille, 0..1000) for reusing a
    // pooled BLSH shared Huffman model across objects when enable_page_cow_dedup is true.
    // Default 10 (1.0%); 0 disables pooled BLSH reuse.
    uint32_t blsh_reuse_tolerance_permille=10;
    // Phase C.6: opt-in rho-aware PageFused pricing threshold (permille, 0 = disabled).
    uint32_t page_fused_min_rho_permille=0;
    // When true (default), mutating/erasing handle H invalidates only cached
    // plans belonging to H, preserving hot plans for untouched handles.
    // When false, every committed mutation flushes the entire plan cache.
    bool selective_cache_invalidation=true;
    // When true (default, requires selective_cache_invalidation), small
    // localized mutations via write()/patch_region() patch hot structured plans
    // (ExactLowRank, SparseCSR, BytePlane, Dense) in-place instead of evicting
    // them, falling back to selective invalidation if diff count exceeds
    // incremental_patch_max_fraction or the Pareto work/memory bound.
    bool incremental_plan_patching=true;
    double incremental_patch_max_fraction=0.02;
};
struct PlanCacheLoadStats {
    size_t loaded=0;
    size_t skipped_stale=0;
    size_t skipped_budget=0;
    size_t skipped_corrupt=0;
    bool header_valid=false;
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
    uint64_t working_bytes() const;
    bool single_pass_eligible() const;
    uint64_t partials_bytes_saved() const;
    bool is_structured() const noexcept;
    StructuredRoute structured_route() const;
    StructuredGemmStats gemm_stats() const;
    uint64_t content_version() const noexcept;
    bool reused_preparation() const noexcept;
    uint32_t batch_cols() const noexcept;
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
    // Bounded hybrid codec selector: compares raw, leading/sampled coordinate
    // models, and integer neural entropy (rANS) models, choosing the exact
    // minimum total-byte subset (401 B per retained model + page payloads).
    StorageCapability create_bytes(const std::vector<uint8_t>&,uint32_t rows,uint32_t cols,uint32_t owner_asid);
    StorageCapability capability(uint64_t handle,uint32_t caller_asid) const;
    std::vector<StorageCapability> list(uint32_t caller_asid) const;
    StorageInfo info(const StorageCapability&,uint32_t caller_asid) const;
    StorageStats object_stats(const StorageCapability&,uint32_t caller_asid) const;
    std::vector<uint8_t> read(const StorageCapability&,uint32_t caller_asid,uint64_t offset,uint64_t length) const;
    // Copy-on-write: changed pages are re-encoded using the existing model bank.
    // Old jobs pin their admitted version; new readers must obtain the new cap.
    StorageCapability write(const StorageCapability&,uint32_t caller_asid,uint64_t offset,const std::vector<uint8_t>&);
    // Localized CoW byte-region mutation with incremental plan patching when eligible.
    StorageCapability patch_region(const StorageCapability&,uint32_t caller_asid,uint64_t offset,const uint8_t* data,size_t len);
    // Refit bounded hybrid codec candidates; replace only if packed arrays shrink.
    StorageCapability optimize(const StorageCapability&,uint32_t caller_asid);
    StorageCapability grant(const StorageCapability&,uint32_t caller_asid,uint32_t target_asid,uint32_t rights);
    void revoke(const StorageCapability&,uint32_t caller_asid,uint32_t target_asid);
    void erase(const StorageCapability&,uint32_t caller_asid);
    std::shared_ptr<ComputeJob> submit(const StorageCapability&,uint32_t caller_asid,
                                       const std::vector<uint8_t>& input,DispatchOptions options={});
    // Batched GEMM using PreparedDispatch (Direct / Dictionary / PageFused / Dense).
    std::shared_ptr<ComputeJob> submit_gemm(const StorageCapability&,uint32_t caller_asid,
                                            const std::vector<uint8_t>& input,uint32_t batch_cols,
                                            DispatchOptions options);
    // Batched structured GEMM using 6-route StructuredDispatch (SparseCSR,
    // ExactLowRank, BytePlane, Direct, Dictionary, Dense) with optional
    // version-pinned plan caching bounded by max_prepared_cache_bytes.
    std::shared_ptr<ComputeJob> submit_gemm(const StorageCapability&,uint32_t caller_asid,
                                            const std::vector<uint8_t>& input,uint32_t k_cols,
                                            StructuredDispatchOptions options);
    // Default 4-arg overload: routes to PreparedDispatch when Phase A.5/B/C
    // options (CoW/dedup, PageFused, Pareto/adaptive compute) are enabled,
    // otherwise routes to 6-route StructuredDispatch.
    std::shared_ptr<ComputeJob> submit_gemm(const StorageCapability&,uint32_t caller_asid,
                                            const std::vector<uint8_t>& input,uint32_t k_cols);
    uint64_t arena_used_bytes() const;
    uint64_t current_object_bytes() const;
    // Exact payload bytes saved by page-granular CoW/deduplication across live
    // published objects (zero when enable_page_cow_dedup is false).
    uint64_t dedup_saved_bytes() const;
    uint64_t unique_page_blocks() const;
    // Conservative logical charge of retained LRU cache entries, not allocation/RSS.
    uint64_t prepared_cache_charge() const;
    uint64_t prepared_cache_bytes() const;
    size_t prepared_cache_entries() const;
    uint64_t incremental_plan_patches() const;
    uint64_t incremental_plan_fallbacks() const;
    // Persistent plan-sidecar serialization bound to (handle, content_version, raw_crc32)
    // with header + payload + per-entry CRC-32 verification (fail-closed on mismatch/corruption).
    std::vector<uint8_t> serialize_plan_cache() const;
    size_t save_plan_cache(const std::filesystem::path& path) const;
    PlanCacheLoadStats load_plan_cache_bytes(const std::vector<uint8_t>& bytes);
    PlanCacheLoadStats load_plan_cache(const std::filesystem::path& path);
    uint64_t journal_sequence() const;
    bool repaired_tail() const;
    StorageOptions options() const;
    std::vector<uint8_t> serialize_state() const;
    void detach_journal();
    void attach_journal(const std::filesystem::path& path);
    void recover_from_journal(const std::filesystem::path& path, uint64_t expected_sequence = UINT64_MAX);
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
