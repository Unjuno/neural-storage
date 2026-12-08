#pragma once
#include "multi.h"
#include "compute.h"
#include <filesystem>
#include <fstream>
#include <ostream>
#include <vector>
namespace nse {
struct ArchiveInfo {
    uint64_t original_bytes=0, archive_bytes=0, pages=0, neural_pages=0, payload_bytes=0;
    uint32_t format_version=1, model_count=1;
    uint64_t model_bank_bytes=kModelBytes;
    uint64_t coordinate_pages=0, zero_residual_pages=0;
    uint64_t header_bytes=48, directory_bytes=0;
    uint32_t directory_encoding=0;
};
// Training uses the first train_pages pages of this input; 0 uses zero weights.
// Refuses an existing output. Input must remain unchanged during packing.
ArchiveInfo pack(const std::filesystem::path& input, const std::filesystem::path& output,
                 uint32_t train_pages=16);
struct OptimizationReport {
    ArchiveInfo archive;
    uint64_t baseline_payload_bytes=0, selected_payload_bytes=0;
    uint32_t evaluations=0, accepted_moves=0;
    uint64_t charged_score_bytes=0;
};
// Exact whole-input byte scoring; trials is a bounded search budget, not a global optimum.
// max_score_bytes caps charged input bytes over all scoring passes, including baseline.
// Training/final encoding, OS memory and time are not covered by this budget.
// The input must be immutable throughout every pass. v1 decoder compatibility is preserved.
OptimizationReport pack_optimized(const std::filesystem::path& input, const std::filesystem::path& output,
                                  uint32_t train_pages=16,uint32_t trials=16,uint64_t max_score_bytes=UINT64_MAX);
struct MultiReport {
    ArchiveInfo archive;
    uint64_t baseline_archive_bytes=0, selected_archive_bytes=0, charged_score_bytes=0;
    uint32_t candidates=0, evaluated_subsets=0, selected_mask=0;
    uint64_t dense_alternative_bytes=0, entropy_alternative_bytes=0;
    uint64_t memory_alternative_bytes=0;
};
// v2: exact subset selection for a deterministic finite model bank; raw is always eligible.
// Score budget counts N bytes per candidate; does not limit training, subset DP or final writes.
// Input must remain immutable. Reader below supports both v1 and v2.
MultiReport pack_multi(const std::filesystem::path& input,const std::filesystem::path& output,
                       uint32_t candidates=4,uint32_t train_pages=16,uint64_t max_score_bytes=UINT64_MAX);
// v2/v3 auto: architecture variants and variable-cost model records.
// Exact finite-bank subset optimization, no worse than dense v2 on this same bank.
// Does not imply global architecture optimality or sparse GPU execution.
MultiReport pack_arch(const std::filesystem::path& input,const std::filesystem::path& output,
                      uint32_t candidates=8,uint32_t train_pages=16,uint64_t max_score_bytes=UINT64_MAX);
// Auto-select v2/v3 entropy-only or v4 mixed coordinate/entropy model bank.
MultiReport pack_memory(const std::filesystem::path& input,const std::filesystem::path& output,
                        uint32_t candidates=8,uint32_t train_pages=16,uint64_t max_score_bytes=UINT64_MAX);
// Same model/page selection as pack_memory; compact the directory in v5 only
// when the complete archive is strictly smaller. Above kMaxCompactPages use
// the unchanged legacy format. This is not joint model/index optimization.
MultiReport pack_index(const std::filesystem::path& input,const std::filesystem::path& output,
                       uint32_t candidates=8,uint32_t train_pages=16,uint64_t max_score_bytes=UINT64_MAX);
class ArchiveReader {
public:
    explicit ArchiveReader(const std::filesystem::path& path);
    const ArchiveInfo& info() const { return info_; }
    // Only pages intersecting the requested range are decoded/checked.
    void write_range(std::ostream& output, uint64_t offset, uint64_t length);
    void verify();
    // Stage packed payload and expanded metadata/model bank without plaintext decoding.
    // Shape is provided separately by the caller; archive format is unchanged.
    PackedMatrix packed_matrix();
private:
    struct Entry { uint64_t offset; PageMeta meta; };
    std::ifstream input_;
    ArchiveInfo info_;
    std::vector<Model> models_;
    std::vector<uint8_t> model_types_;
    std::vector<Entry> entries_;
    uint32_t page_length(uint64_t i) const;
    void read_page(uint64_t i, uint8_t* output);
};
void extract(const std::filesystem::path& input, const std::filesystem::path& output,
             uint64_t offset, uint64_t length);
}

