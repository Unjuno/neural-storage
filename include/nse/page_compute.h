#pragma once
#include "compute_plan.h"
#include "tile_fast.h"
#include <algorithm>
#ifdef __CUDACC__
#define NSE_PAGE_HD __host__ __device__
#else
#define NSE_PAGE_HD
#endif
namespace nse {
constexpr uint32_t kPageComputeThreads=128,kPageComputeWarps=4;
struct PageSharedPlan {
    uint64_t partial_slots,partial_bytes,page_status_bytes,total_bytes;
};
// Consecutive row/page intervals partition the same logical byte line.
// Their nonempty intersections have distinct (row+page) indices.
// Simultaneous row/page boundaries leave an unused slot, never a collision.
NSE_PAGE_HD inline uint64_t partial_index(uint64_t row,uint64_t page){return row+page;}
NSE_PAGE_HD inline uint64_t partial_slots(uint32_t rows,uint64_t pages){
    return rows&&pages?uint64_t(rows)+pages-1:0;
}
inline PageSharedPlan plan_page_shared(const MatvecPlan& p,uint32_t rows){
    if(!rows||!p.page_count||p.page_count>UINT64_MAX-rows)
        throw std::invalid_argument("invalid page shared plan");
    const uint64_t slots=partial_slots(rows,p.page_count);
    if(slots>SIZE_MAX/sizeof(int64_t)||p.page_count>SIZE_MAX)
        throw std::overflow_error("page shared scratch exceeds addressable size");
    const uint64_t bytes=slots*sizeof(int64_t);
    return {slots,bytes,p.page_count,checked_byte_add(checked_byte_add(p.fused_bytes,bytes),p.page_count)};
}
inline PageSharedPlan plan_page_shared(uint32_t rows,uint32_t cols,uint64_t payload,uint32_t models){
    return plan_page_shared(plan_matvec(rows,cols,payload,models),rows);
}
// Functional CPU simulation of the two GPU phases, including the exact
// scratch addressing. Reconstruct each page once, then collect each row.
// No dense matrix is allocated. Invalid pages invalidate every intersecting row.
inline bool matvec_page_shared_cpu(const PackedView& v,const uint8_t* x,uint32_t rows,uint32_t cols,
                                  int64_t* y,uint8_t* row_status){
    if(!valid_packed_view(v,rows,cols)||!x||!y||!row_status)
        throw std::invalid_argument("invalid page shared matvec arguments");
    const auto plan=plan_page_shared(rows,cols,v.payload_bytes,v.model_count);
    std::vector<int64_t> partials(size_t(plan.partial_slots),0);
    std::vector<uint8_t> page_ok(size_t(v.page_count),0);
    uint8_t tile[kPageSize];
    for(uint64_t p=0;p<v.page_count;++p){
        TileAccess a{};
        if(!access_tile(v,p,a)||!decode_tile_fast_cpu(a,tile))continue;
        const uint64_t end=a.address+a.length;
        for(uint64_t row=a.address/cols;row<=(end-1)/cols;++row){
            const uint64_t start=row*cols,lo=std::max(start,a.address),hi=std::min(start+cols,end);
            int64_t sum=0;
            for(uint64_t i=lo;i<hi;++i)
                sum+=int64_t(signed_byte(tile[i-a.address]))*signed_byte(x[i-start]);
            partials[size_t(partial_index(row,p))]=sum;
        }
        page_ok[size_t(p)]=1;
    }
    bool all=true;
    for(uint64_t row=0;row<rows;++row){
        const uint64_t start=row*cols,end=start+cols;
        int64_t sum=0;bool ok=true;
        for(uint64_t p=start/kPageSize;p<=(end-1)/kPageSize;++p){
            if(!page_ok[size_t(p)]){ok=false;break;}
            sum+=partials[size_t(partial_index(row,p))];
        }
        y[row]=ok?sum:0;row_status[row]=ok?1:0;all=all&&ok;
    }
    return all;
}
}
#undef NSE_PAGE_HD
