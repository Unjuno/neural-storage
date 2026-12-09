#pragma once
#include "page_compute.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <queue>
namespace nse {
// Analytical/discrete CTA scheduling model, NOT a CUDA instruction simulator.
// All rates are explicit hypothetical effective rates, not GPU specifications.
enum class SimCodec : uint8_t { Raw=0,Entropy=1,CoordinateZero=2,CoordinatePatch=3 };
struct SimPage {uint32_t bytes;SimCodec codec;};
struct SimInput {
    uint32_t rows,cols,models;
    std::vector<SimPage> pages;
};
struct SimConfig {
    uint32_t slots=128;
    double bandwidth_B_ns=1000;
    std::array<double,4> decode_B_ns{{32,0.04,2,0.10}};
    double crc_B_ns=0.10,mac_ns=32,tile_ns=100,row_ns=200,launch_ns=3000;
};
inline SimConfig improved_sim_config(){
    SimConfig c;c.decode_B_ns={{32,2,32,8}};c.crc_B_ns=32;return c;
}
// Illustrative cooperative scenario, not calibrated against kernel timings.
// Entropy remains serial; CRC and sparse coordinate reconstruction are varied.
inline SimConfig cooperative_sim_config(){
    SimConfig c;c.decode_B_ns={{32,0.04,16,4}};c.crc_B_ns=6.4;return c;
}
constexpr uint32_t kMaxSimTasks=1u<<20;
inline void validate_sim_config(const SimConfig& c){
    auto rate=[](double v){return std::isfinite(v)&&v>=1e-9&&v<=1e12;};
    auto delay=[](double v){return std::isfinite(v)&&v>=0&&v<=1e12;};
    if(!c.slots||c.slots>65536||!rate(c.bandwidth_B_ns)||!rate(c.crc_B_ns)||!rate(c.mac_ns)||
       !delay(c.tile_ns)||!delay(c.row_ns)||!delay(c.launch_ns))
        throw std::invalid_argument("invalid simulated device parameters");
    for(double v:c.decode_B_ns)if(!rate(v))throw std::invalid_argument("invalid simulated codec rate");
}
inline SimInput sim_input(const PackedMatrix& p,uint32_t rows,uint32_t cols){
    plan_upload(p,rows,cols);
    SimInput s{rows,cols,uint32_t(p.models.size()),{}};
    s.pages.reserve(p.pages.size());
    for(const auto& d:p.pages){
        SimCodec kind=SimCodec::Raw;
        if(d.selector)kind=p.types[d.selector-1]==kEntropyModel?SimCodec::Entropy:
                           d.size?SimCodec::CoordinatePatch:SimCodec::CoordinateZero;
        s.pages.push_back({d.size,kind});
    }
    return s;
}
struct SimPhase {
    uint64_t traffic_bytes=0; // idealized explicit-byte traffic, not HBM transactions
    double schedule_ns=0,overlap_ns=0,additive_ns=0;
};
struct SimResult {
    MatvecPlan plan{};
    uint64_t tile_visits=0,decoded_bytes=0;
    std::array<uint64_t,4> page_modes{},visit_modes{};
    SimPhase dense,unpack,fused,page_compute,collect;
    PageSharedPlan shared_plan{};
    double expanded_overlap_ns=0,expanded_additive_ns=0,shared_overlap_ns=0,shared_additive_ns=0;
    uint64_t shared_decoded_bytes=0,shared_partial_count=0;
};
namespace sim_detail {
inline uint32_t page_length(uint64_t logical,uint64_t p){
    return uint32_t(std::min<uint64_t>(kPageSize,logical-p*kPageSize));
}
// Nonpreemptive idealized CTA list scheduling onto identical effective slots.
// This does not emulate physical SM placement, warp issue, or grid-stride affinity.
class Scheduler {
public:
    explicit Scheduler(uint32_t slots){
        for(uint32_t i=0;i<slots;++i)free_.push(0.0);
    }
    void add(double duration){
        const double end=free_.top()+duration;free_.pop();free_.push(end);
        max_=std::max(max_,end);
    }
    double finish()const{return max_;}
private:
    std::priority_queue<double,std::vector<double>,std::greater<double>> free_;
    double max_=0;
};
inline void phase(SimPhase& p,const Scheduler& s,const SimConfig& c){
    p.schedule_ns=s.finish();
    const double io=double(p.traffic_bytes)/c.bandwidth_B_ns;
    p.overlap_ns=c.launch_ns+std::max(p.schedule_ns,io);
    p.additive_ns=c.launch_ns+p.schedule_ns+io;
}
inline uint64_t tile_traffic(const SimPage& p){
    // One descriptor and (if needed) one model/type fetch per tile visit.
    // Vector read once per MAC; no modeled inter-CTA cache reuse.
    return uint64_t(p.bytes)+24+(p.codec==SimCodec::Raw?0:401);
}
inline double tile_time(const SimPage& p,uint32_t n,const SimConfig& c){
    return double(n)/c.decode_B_ns[uint8_t(p.codec)]+double(n)/c.crc_B_ns+c.tile_ns;
}
}
inline SimResult simulate_matvec(const SimInput& in,const SimConfig& c){
    using namespace sim_detail;
    validate_sim_config(c);
    if(!in.rows||!in.cols||in.rows>kMaxSimTasks||in.models>8)
        throw std::invalid_argument("simulator shape/row limit");
    const uint64_t n=uint64_t(in.rows)*in.cols,pages=n/kPageSize+(n%kPageSize!=0);
    if(pages>kMaxSimTasks||in.pages.size()!=pages)
        throw std::invalid_argument("simulator page limit or count mismatch");
    SimResult r;
    uint64_t payload=0;
    Scheduler unpack(c.slots),dense(c.slots),fused(c.slots),page_compute(c.slots),collect(c.slots);
    for(uint64_t p=0;p<pages;++p){
        const auto& a=in.pages[size_t(p)];const uint32_t len=page_length(n,p);
        const auto kind=uint8_t(a.codec);
        if(kind>3||a.bytes>len||(kind==0?a.bytes!=len:!in.models||a.bytes>=len)||
           (kind==1&&a.bytes<4)||(kind==2&&a.bytes!=0)||(kind==3&&a.bytes<3))
            throw std::invalid_argument("invalid simulated page");
        payload+=a.bytes;++r.page_modes[kind];
        unpack.add(tile_time(a,len,c));
        r.unpack.traffic_bytes+=tile_traffic(a)+len+1; // dense write and page status
        // Page CTA: waves of four independent warp-level row segments.
        const uint64_t begin=p*kPageSize,end=begin+len,first=begin/in.cols,last=(end-1)/in.cols;
        double duration=tile_time(a,len,c);
        for(uint64_t row=first;row<=last;){
            uint64_t longest=0;
            for(uint32_t w=0;w<kPageComputeWarps&&row<=last;++w,++row){
                const uint64_t start=row*in.cols;
                const uint64_t width=std::min(end,start+in.cols)-std::max(begin,start);
                longest=std::max(longest,width);
            }
            duration+=double(longest)*kPageComputeWarps/c.mac_ns+c.row_ns;
        }
        const uint64_t parts=last-first+1;
        r.shared_partial_count+=parts;r.shared_decoded_bytes+=len;
        r.page_compute.traffic_bytes+=tile_traffic(a)+len+8*parts+1;
        page_compute.add(duration);
    }
    r.plan=plan_matvec(in.rows,in.cols,payload,in.models);
    r.shared_plan=plan_page_shared(r.plan,in.rows);
    // No-cache explicit traffic convention: A and x once per multiply, y once per row.
    r.dense.traffic_bytes=2*n+uint64_t(in.rows)*8;
    r.fused.traffic_bytes=n+uint64_t(in.rows)*9;
    for(uint64_t row=0;row<in.rows;++row){
        const uint64_t start=row*in.cols,end=start+in.cols;
        const double dot=double(in.cols)/c.mac_ns+c.row_ns;
        dense.add(dot);
        double duration=dot;
        for(uint64_t p=start/kPageSize;p<=(end-1)/kPageSize;++p){
            const auto& a=in.pages[size_t(p)];const uint32_t len=page_length(n,p);
            ++r.tile_visits;++r.visit_modes[uint8_t(a.codec)];r.decoded_bytes+=len;
            r.fused.traffic_bytes+=tile_traffic(a);
            duration+=tile_time(a,len,c);
        }
        fused.add(duration);
    }
    // Collection CTA has one row per lane. Longest row determines its
    // modeled duration; use the scalar share of the MAC rate as add-rate proxy.
    for(uint64_t first=0;first<in.rows;first+=kPageComputeThreads){
        uint64_t longest=0;
        for(uint64_t row=first;row<std::min<uint64_t>(in.rows,first+kPageComputeThreads);++row){
            const uint64_t start=row*in.cols,end=start+in.cols;
            longest=std::max(longest,(end-1)/kPageSize-start/kPageSize+1);
        }
        collect.add(double(longest)*kPageComputeThreads/c.mac_ns+c.row_ns);
    }
    r.collect.traffic_bytes=9*r.shared_partial_count+9ull*in.rows;
    phase(r.dense,dense,c);phase(r.unpack,unpack,c);phase(r.fused,fused,c);
    phase(r.page_compute,page_compute,c);phase(r.collect,collect,c);
    r.shared_overlap_ns=r.page_compute.overlap_ns+r.collect.overlap_ns;
    r.shared_additive_ns=r.page_compute.additive_ns+r.collect.additive_ns;
    // Two serial kernel phases; host validation/readback overhead is not modeled.
    r.expanded_overlap_ns=r.unpack.overlap_ns+r.dense.overlap_ns;
    r.expanded_additive_ns=r.unpack.additive_ns+r.dense.additive_ns;
    return r;
}
}
