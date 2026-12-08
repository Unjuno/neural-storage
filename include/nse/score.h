#pragma once
#include "codec.h"
#include <stdexcept>
namespace nse {
using ScoreTotal = unsigned long long; // exact type for CUDA atomicAdd
static_assert(sizeof(ScoreTotal)==8, "64-bit score total required");
constexpr uint32_t kMaxScoreModels=129;
struct ScoreBatchPlan {
    uint32_t pages;
    uint64_t device_buffer_bytes;
};
// Sum of explicitly owned buffer sizes, not driver/context/allocator overhead.
// One shared input batch, one length per page, one total per model, one error flag.
// No global temporary payload buffers. Refuse infeasible requests.
inline ScoreBatchPlan plan_score_batch(uint32_t model_count,uint32_t page_count,uint64_t max_device_bytes) {
    if(!model_count || model_count>kMaxScoreModels) throw std::invalid_argument("invalid score model count");
    const uint64_t fixed=uint64_t(model_count)*(sizeof(Model)+sizeof(ScoreTotal))+sizeof(uint32_t);
    const uint64_t per_page=kPageSize+sizeof(uint32_t);
    if(max_device_bytes<fixed) throw std::invalid_argument("score buffer budget too small for models");
    const uint64_t capacity=(max_device_bytes-fixed)/per_page;
    const uint32_t pages=capacity<page_count?uint32_t(capacity):page_count;
    if(page_count && !pages) throw std::invalid_argument("score buffer budget cannot fit one page");
    return {pages,fixed+uint64_t(pages)*per_page};
}
}
