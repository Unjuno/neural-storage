#include "compute_fixture.h"
#include "nse/simulate.h"
#include <iostream>
using namespace compute_test;
template<class F>void reject(F f){bool bad=false;try{f();}catch(const std::exception&){bad=true;}check(bad,"expected simulator rejection");}
int main(){
    try{
        nse::SimConfig c;
        c.slots=1;c.bandwidth_B_ns=1;c.decode_B_ns={{1,1,1,1}};c.crc_B_ns=1;c.mac_ns=1;c.tile_ns=0;c.row_ns=0;c.launch_ns=0;
        nse::SimInput tiny{2,2,0,{{4,nse::SimCodec::Raw}}};
        auto t=nse::simulate_matvec(tiny,c);
        check(t.tile_visits==2&&t.decoded_bytes==8,"tiny repeated tile");
        check(t.dense.traffic_bytes==24&&t.fused.traffic_bytes==78&&t.unpack.traffic_bytes==33,"tiny traffic accounting");
        check(t.dense.schedule_ns==4&&t.fused.schedule_ns==20&&t.unpack.schedule_ns==8,"tiny exact schedule");
        check(t.dense.overlap_ns==24&&t.fused.overlap_ns==78&&t.expanded_overlap_ns==57,"tiny overlap");
        check(t.fused.additive_ns==98&&t.expanded_additive_ns==69,"tiny additive");
        c.slots=2;auto u=nse::simulate_matvec(tiny,c);
        check(u.fused.schedule_ns==10&&u.dense.schedule_ns==2,"two-slot schedule");
        const auto f=mixed();
        auto in=nse::sim_input(f.packed,f.rows,f.cols);
        auto m=nse::simulate_matvec(in,nse::SimConfig{});
        check(m.page_modes==std::array<uint64_t,4>{2,1,1,2},"mixed mode counts");
        check(m.plan.packed_bytes==nse::plan_upload(f.packed,f.rows,f.cols).packed_bytes,"upload plan parity");
        const auto z=weight_only();auto zero=nse::simulate_matvec(nse::sim_input(z.packed,z.rows,z.cols),nse::SimConfig{});
        check(zero.decoded_bytes==8192&&zero.tile_visits==2&&zero.visit_modes[2]==2,"zero residual visit counts");
        std::mt19937 rng(2026);
        for(int trial=0;trial<300;++trial){
            const uint32_t rows=1+rng()%100,cols=1+rng()%10000;
            const uint64_t n=uint64_t(rows)*cols,pages=(n+4095)/4096;
            nse::SimInput s{rows,cols,0,{}};
            uint64_t visits=0,bytes=0;
            for(uint64_t p=0;p<pages;++p){
                const uint64_t begin=p*4096,end=std::min(n,begin+4096);
                const uint64_t touches=(end-1)/cols-begin/cols+1;
                visits+=touches;bytes+=touches*(end-begin);
                s.pages.push_back({uint32_t(end-begin),nse::SimCodec::Raw});
            }
            auto a=nse::simulate_matvec(s,nse::SimConfig{});
            check(a.tile_visits==visits&&a.decoded_bytes==bytes&&a.fused.traffic_bytes==bytes+24*visits+n+9ull*rows,"independent page-centric count");
            check(a.fused.additive_ns>=a.fused.overlap_ns&&a.expanded_additive_ns>=a.expanded_overlap_ns,"timing model ordering");
        }
        auto bad=tiny;bad.pages[0].bytes=3;reject([&]{nse::simulate_matvec(bad,c);});
        bad=tiny;bad.pages[0].codec=nse::SimCodec::CoordinateZero;reject([&]{nse::simulate_matvec(bad,c);});
        bad=tiny;bad.rows=0;reject([&]{nse::simulate_matvec(bad,c);});
        auto invalid=c;invalid.crc_B_ns=0;reject([&]{nse::simulate_matvec(tiny,invalid);});
        invalid=c;invalid.bandwidth_B_ns=std::numeric_limits<double>::infinity();reject([&]{nse::simulate_matvec(tiny,invalid);});
        std::cout<<"simulator: exact hand fixtures, mixed codec counts, 300 independent page-centric schedules and parameter rejection PASS\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
