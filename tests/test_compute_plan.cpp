#include "compute_fixture.h"
#include "nse/compute_plan.h"
#include <iostream>
using namespace compute_test;
template<class F>void reject(F f){
    bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}
    check(rejected,"expected planner rejection");
}
int main(){
    try{
        const auto p=nse::plan_matvec(16,4096,0,1);
        check(p.logical_bytes==65536&&p.page_count==16&&p.descriptor_bytes==384,"shape accounting");
        check(p.packed_bytes==785&&p.vector_bytes==4096&&p.output_bytes==128,"packed accounting");
        check(p.fused_bytes==5025&&p.dense_bytes==69760&&p.expanded_bytes==70561,"whole-path accounting");
        const auto f=weight_only();
        auto b=nse::plan_upload(f.packed,f.rows,f.cols);
        check(b.packed_bytes==449&&b.fused_bytes==4563,"zero payload allocation");
        auto mixed_f=mixed();auto q=nse::plan_upload(mixed_f.packed,mixed_f.rows,mixed_f.cols);
        check(q.packed_bytes==mixed_f.packed.payload.size()+mixed_f.packed.pages.size()*24+802,"mixed upload");
        auto bad=mixed_f.packed;bad.pages[1].offset--;reject([&]{nse::plan_upload(bad,mixed_f.rows,mixed_f.cols);});
        bad=mixed_f.packed;bad.pages[2].offset++;reject([&]{nse::plan_upload(bad,mixed_f.rows,mixed_f.cols);});
        bad=mixed_f.packed;bad.payload.push_back(0);reject([&]{nse::plan_upload(bad,mixed_f.rows,mixed_f.cols);});
        bad=mixed_f.packed;bad.types[0]=7;reject([&]{nse::plan_upload(bad,mixed_f.rows,mixed_f.cols);});
        bad=mixed_f.packed;bad.pages[0].reserved=1;reject([&]{nse::plan_upload(bad,mixed_f.rows,mixed_f.cols);});
        reject([&]{nse::plan_upload(f.packed,f.rows,f.cols+1);});
        reject([]{nse::plan_matvec(0,1,0,0);});reject([]{nse::plan_matvec(1,1,2,0);});
        reject([]{nse::plan_matvec(1,1,0,9);});
        reject([]{nse::plan_matvec(UINT32_MAX,UINT32_MAX,uint64_t(UINT32_MAX)*UINT32_MAX,8);});
        reject([]{nse::checked_byte_add(UINT64_MAX,1);});
        std::mt19937 rng(971);
        for(int i=0;i<1000;++i){
            const uint32_t rows=1+rng()%65535,cols=1+rng()%65535,k=rng()%9;
            const uint64_t n=uint64_t(rows)*cols,pages=(n+4095)/4096,payload=rng()%n;
            auto a=nse::plan_matvec(rows,cols,payload,k);
            const uint64_t packed=payload+24*pages+401*k,common=uint64_t(cols)+uint64_t(rows)*8;
            check(a.packed_bytes==packed&&a.fused_bytes==packed+common+rows&&
                  a.expanded_bytes==packed+common+n+pages&&a.dense_bytes==common+n,"independent byte sum");
        }
        std::cout<<"compute plan: 1000 exact byte sums, canonical packed upload, shape and overflow rejection PASS\n";
        std::cout<<"PLAN dense="<<p.dense_bytes<<" fused="<<p.fused_bytes<<" expanded="<<p.expanded_bytes<<" packed="<<p.packed_bytes<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
