#pragma once
#include "codec.h"
#include <stdexcept>
namespace nse {
constexpr uint32_t kMaxOptimizationTrials=128;
// Count the full input size once per model evaluation, including the baseline.
// Reject a budget too small for the baseline. Division before multiplication avoids overflow.
inline uint32_t budgeted_trials(uint64_t input_bytes,uint32_t trials,uint64_t max_score_bytes) {
    if(trials>kMaxOptimizationTrials) throw std::invalid_argument("optimization trial limit exceeded");
    if(!input_bytes) return trials;
    const uint64_t passes=max_score_bytes/input_bytes;
    if(!passes) throw std::invalid_argument("score budget cannot cover baseline evaluation");
    return passes-1<trials?uint32_t(passes-1):trials;
}
struct ModelSearchResult {
    Model model;
    uint64_t baseline_bytes, selected_bytes;
    uint32_t evaluations, accepted_moves;
};
// Deterministic bounded discrete search on the actual byte objective.
// Score must be deterministic for a fixed model and unchanged input.
template<class Score>
ModelSearchResult optimize_model(Model initial,uint32_t trials,Score score) {
    if(trials>kMaxOptimizationTrials) throw std::invalid_argument("optimization trial limit exceeded");
    const uint64_t base=score(initial);
    ModelSearchResult best{initial,base,base,1,0};
    uint32_t state=0x9e3779b9u;
    auto next=[&](){state=1664525u*state+1013904223u;return state;};
    auto clamp=[](int w){return int16_t(w < -4096 ? -4096 : w > 4096 ? 4096 : w);};
    constexpr int factors[]={2,3,5,6};
    constexpr int steps[]={32,128,512,1024};
    for(uint32_t t=0;t<trials;++t) {
        Model candidate=best.model;
        if(t<4) {
            for(auto& row:candidate.w) for(auto& w:row) w=clamp(int(w)*factors[t]/4);
        } else {
            const uint32_t index=(next()>>8)%(kBits*kFeatures);
            const int step=steps[(next()>>16)%4];
            const int sign=(next()>>31)?1:-1;
            auto& w=candidate.w[index/kFeatures][index%kFeatures];
            w=clamp(int(w)+sign*step);
        }
        const uint64_t cost=score(candidate);
        ++best.evaluations;
        if(cost<best.selected_bytes) {
            best.model=candidate; best.selected_bytes=cost; ++best.accepted_moves;
        }
    }
    return best;
}
}
