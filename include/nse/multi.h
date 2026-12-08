#pragma once
#include "codec.h"
#include <array>
#include <limits>
#include <stdexcept>
#include <algorithm>
namespace nse {
constexpr uint32_t kMaxMultiCandidates=8;
constexpr uint32_t kMaxMultiSubsets=1u<<kMaxMultiCandidates;
inline uint32_t model_popcount(uint32_t x) {
    uint32_t n=0; for(;x;x&=x-1) ++n; return n;
}
// Exact facility selection for a fixed candidate bank, streaming one page's scores.
// All subset costs include model bytes, but exclude the fixed header/directory.
class SubsetSearch {
public:
    using Costs=std::array<uint32_t,kMaxMultiCandidates>;
    static Costs dense_costs(){Costs c{};c.fill(kModelBytes);return c;}
    explicit SubsetSearch(uint32_t candidates):SubsetSearch(candidates,dense_costs()) {}
    SubsetSearch(uint32_t candidates,const Costs& model_costs):k_(candidates) {
        if(k_>kMaxMultiCandidates) throw std::invalid_argument("too many candidate models");
        for(uint32_t k=0;k<k_;++k){
            const uint32_t bit=1u<<k;
            for(uint32_t prev=0;prev<bit;++prev)costs_[prev+bit]=costs_[prev]+model_costs[k];
        }
    }
    uint32_t subsets() const { return 1u<<k_; }
    void add_page(uint32_t raw,const std::array<uint32_t,kMaxMultiCandidates>& scores) {
        if(!raw || raw>kPageSize) throw std::invalid_argument("invalid page length");
        for(uint32_t k=0;k<k_;++k)
            if(scores[k]>raw) throw std::invalid_argument("invalid candidate score");
        // Preflight overflow using the largest possible increment for every subset.
        for(uint32_t mask=0;mask<subsets();++mask)
            if(costs_[mask]>UINT64_MAX-raw) throw std::overflow_error("subset cost overflow");
        std::array<uint32_t,kMaxMultiSubsets> best{};
        best[0]=raw;
        for(uint32_t k=0;k<k_;++k) {
            const uint32_t bit=1u<<k;
            for(uint32_t prev=0;prev<bit;++prev) best[prev+bit]=std::min(best[prev],scores[k]);
        }
        for(uint32_t mask=0;mask<subsets();++mask) costs_[mask]+=best[mask];
    }
    uint64_t cost(uint32_t mask) const {
        if(mask>=subsets()) throw std::out_of_range("invalid subset mask");
        return costs_[mask];
    }
    uint32_t best_mask(uint32_t allowed=UINT32_MAX) const {
        uint32_t best=0;
        for(uint32_t mask=1;mask<subsets();++mask)
            if(!(mask&~allowed) && (costs_[mask]<costs_[best] ||
               (costs_[mask]==costs_[best] && model_popcount(mask)<model_popcount(best)))) best=mask;
        return best; // identical costs/counts retain lowest mask
    }
private:
    uint32_t k_;
    std::array<uint64_t,kMaxMultiSubsets> costs_{};
};
// Model score budget charges full input per candidate. Empty input needs no model.
// For nonempty input the global baseline must fit, otherwise reject.
inline uint32_t budgeted_candidates(uint64_t bytes,uint64_t pages,uint32_t requested,uint64_t budget,bool variants=false) {
    if(!requested || requested>kMaxMultiCandidates) throw std::invalid_argument("candidate count out of range");
    if(!bytes) return 0;
    if(budget<bytes) throw std::invalid_argument("candidate budget cannot cover baseline");
    uint64_t k=std::min<uint64_t>(requested,budget/bytes);
    // At most one global model plus one model per nonempty page segment.
    if(!variants&&pages<k-1) k=pages+1;
    return uint32_t(k);
}
}
