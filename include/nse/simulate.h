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

// Hypothetical batched GEMM (Y = A * X, batch width K >= 1) analytical/discrete
// GPU performance model. Explicitly distinguishes CPU measurements from
// hypothetical simulated GPU timings. Supports sensitivity sweeps over
// bandwidth, decode throughput, Tensor-Core-class MAC throughput, L2 reuse of X,
// occupancy/slots, launch latency, and barrier sync overhead.
struct GemmSimConfig {
    SimConfig base{};
    double tensor_mac_ns=256.0; // Effective INT8 batched MACs/ns (hypothetical)
    double x_l2_hit_ratio=0.5;  // Fraction of X traffic served from L2 cache
    double sync_ns=150.0;       // Phase/CTA synchronization overhead
};
struct DirectGemmSummary {
    uint64_t resident_bytes=0,query_count=0,correction_count=0;
    uint64_t prefix_elements=0,interval_sums=0,coefficient_macs=0;
    uint64_t correction_macs=0,fallback_macs=0,decoded_bytes=0;
    uint64_t partials=0,collect_reads=0;
    bool needs_collection=false;
};
struct GemmSimResult {
    uint32_t rows=0,cols=0,batch_cols=0;
    SimPhase dense,unpack,page_fused,collect,direct_prefix,direct_pages,direct_collect;
    double dense_overlap_ns=0,expanded_overlap_ns=0,page_fused_overlap_ns=0,direct_overlap_ns=0;
    double dense_additive_ns=0,expanded_additive_ns=0,page_fused_additive_ns=0,direct_additive_ns=0;
    uint64_t dense_traffic_B=0,expanded_traffic_B=0,page_fused_traffic_B=0,direct_traffic_B=0;
};
inline void validate_gemm_sim_config(const GemmSimConfig& c){
    validate_sim_config(c.base);
    if(!std::isfinite(c.tensor_mac_ns)||c.tensor_mac_ns<1e-9||c.tensor_mac_ns>1e12||
       !std::isfinite(c.x_l2_hit_ratio)||c.x_l2_hit_ratio<0.0||c.x_l2_hit_ratio>1.0||
       !std::isfinite(c.sync_ns)||c.sync_ns<0.0||c.sync_ns>1e12)
        throw std::invalid_argument("invalid simulated GEMM device parameters");
}
inline GemmSimResult simulate_gemm(const SimInput& in,const DirectGemmSummary& direct,
                                   uint32_t batch_cols,const GemmSimConfig& gc){
    using namespace sim_detail;
    validate_gemm_sim_config(gc);
    if(!batch_cols||batch_cols>65536)throw std::invalid_argument("invalid simulated batch width");
    if(!in.rows||!in.cols||in.rows>kMaxSimTasks||in.models>8)
        throw std::invalid_argument("simulator shape/row limit");
    const uint64_t n=uint64_t(in.rows)*in.cols,pages=n/kPageSize+(n%kPageSize!=0);
    if(pages>kMaxSimTasks||in.pages.size()!=pages)
        throw std::invalid_argument("simulator page limit or count mismatch");
    const SimConfig& c=gc.base;
    const double eff_mac=batch_cols>=4?gc.tensor_mac_ns:c.mac_ns;
    const double x_miss=1.0-gc.x_l2_hit_ratio;
    GemmSimResult r{};
    r.rows=in.rows;r.cols=in.cols;r.batch_cols=batch_cols;

    Scheduler unpack(c.slots),dense(c.slots),page_fused(c.slots),collect(c.slots);
    uint64_t total_partials=0;
    for(uint64_t p=0;p<pages;++p){
        const auto& a=in.pages[size_t(p)];const uint32_t len=page_length(n,p);
        const auto kind=uint8_t(a.codec);
        if(kind>3||a.bytes>len||(kind==0?a.bytes!=len:!in.models||a.bytes>=len)||
           (kind==1&&a.bytes<4)||(kind==2&&a.bytes!=0)||(kind==3&&a.bytes<3))
            throw std::invalid_argument("invalid simulated page");
        unpack.add(tile_time(a,len,c));
        r.unpack.traffic_bytes+=tile_traffic(a)+len+1;
        // Page-fused GEMM: decode+CRC page ONCE, then multiply against all K columns.
        const uint64_t begin=p*kPageSize,end=begin+len,first=begin/in.cols,last=(end-1)/in.cols;
        double duration=tile_time(a,len,c)+gc.sync_ns;
        for(uint64_t row=first;row<=last;){
            uint64_t longest=0;
            for(uint32_t w=0;w<kPageComputeWarps&&row<=last;++w,++row){
                const uint64_t start=row*in.cols;
                const uint64_t width=std::min(end,start+in.cols)-std::max(begin,start);
                longest=std::max(longest,width);
            }
            duration+=double(longest)*double(batch_cols)*kPageComputeWarps/eff_mac+c.row_ns;
        }
        const uint64_t parts=last-first+1;
        total_partials+=parts;
        r.page_fused.traffic_bytes+=tile_traffic(a)+uint64_t(double(len)*batch_cols*x_miss)+8ull*parts*batch_cols+1;
        page_fused.add(duration);
    }
    // Dense GEMM: read A once, X with L2 reuse factor, write Y (8*M*K bytes).
    r.dense.traffic_bytes=n+uint64_t(double(n)*batch_cols*x_miss)+8ull*in.rows*batch_cols;
    for(uint64_t row=0;row<in.rows;++row)
        dense.add(double(in.cols)*double(batch_cols)/eff_mac+c.row_ns);
    for(uint64_t first=0;first<in.rows;first+=kPageComputeThreads){
        uint64_t longest=0;
        for(uint64_t row=first;row<std::min<uint64_t>(in.rows,first+kPageComputeThreads);++row){
            const uint64_t start=row*in.cols,end=start+in.cols;
            longest=std::max(longest,(end-1)/kPageSize-start/kPageSize+1);
        }
        collect.add(double(longest)*double(batch_cols)*kPageComputeThreads/c.mac_ns+c.row_ns);
    }
    r.collect.traffic_bytes=8ull*total_partials*batch_cols+8ull*in.rows*batch_cols;

    // Direct compressed GEMM (admitted snapshot: zero per-call CRC on direct pages).
    // Phase 1: prefix scan of X + shared query interval evaluations.
    Scheduler d_prefix(c.slots),d_pages(c.slots),d_collect(c.slots);
    r.direct_prefix.traffic_bytes=uint64_t(in.cols)*batch_cols+8ull*(uint64_t(in.cols)+1)*batch_cols+8ull*direct.query_count*batch_cols;
    if(direct.prefix_elements||direct.query_count){
        const double work_ops=double(direct.prefix_elements+2*direct.interval_sums+direct.coefficient_macs)*double(batch_cols);
        d_prefix.add(work_ops/c.mac_ns+gc.sync_ns);
    }
    // Phase 2: direct page corrections + fused fallback page decode & multiply.
    r.direct_pages.traffic_bytes=direct.resident_bytes+
        uint64_t(double(direct.fallback_macs+direct.correction_macs)*batch_cols*x_miss)+
        8ull*direct.partials*batch_cols;
    const double corr_ops=double(direct.correction_macs+direct.partials)*double(batch_cols);
    const double fb_mac_ops=double(direct.fallback_macs)*double(batch_cols);
    const double fb_decode_ns=double(direct.decoded_bytes)/c.decode_B_ns[1]; // conservative entropy decode rate
    // Distribute page work across available CTA slots.
    const uint64_t active_tasks=std::max<uint64_t>(1,std::min<uint64_t>(pages,c.slots));
    const double per_slot_ns=(corr_ops/c.mac_ns+fb_mac_ops/eff_mac+fb_decode_ns)/double(active_tasks)+c.tile_ns;
    for(uint64_t t=0;t<active_tasks;++t)d_pages.add(per_slot_ns);

    // Phase 3: collection (omitted when every row belongs to one page).
    if(direct.needs_collection){
        r.direct_collect.traffic_bytes=8ull*direct.collect_reads*batch_cols+8ull*in.rows*batch_cols;
        d_collect.add(double(direct.collect_reads)*double(batch_cols)/c.mac_ns+gc.sync_ns);
    }

    phase(r.dense,dense,c);phase(r.unpack,unpack,c);phase(r.page_fused,page_fused,c);phase(r.collect,collect,c);
    phase(r.direct_prefix,d_prefix,c);phase(r.direct_pages,d_pages,c);
    if(direct.needs_collection)phase(r.direct_collect,d_collect,c);

    r.dense_overlap_ns=r.dense.overlap_ns;
    r.dense_additive_ns=r.dense.additive_ns;
    r.expanded_overlap_ns=r.unpack.overlap_ns+r.dense.overlap_ns+gc.sync_ns;
    r.expanded_additive_ns=r.unpack.additive_ns+r.dense.additive_ns+gc.sync_ns;
    r.page_fused_overlap_ns=r.page_fused.overlap_ns+r.collect.overlap_ns+gc.sync_ns;
    r.page_fused_additive_ns=r.page_fused.additive_ns+r.collect.additive_ns+gc.sync_ns;
    r.direct_overlap_ns=r.direct_prefix.overlap_ns+r.direct_pages.overlap_ns+(direct.needs_collection?r.direct_collect.overlap_ns:0.0);
    r.direct_additive_ns=r.direct_prefix.additive_ns+r.direct_pages.additive_ns+(direct.needs_collection?r.direct_collect.additive_ns:0.0);
    r.dense_traffic_B=r.dense.traffic_bytes;
    r.expanded_traffic_B=r.unpack.traffic_bytes+r.dense.traffic_bytes;
    r.page_fused_traffic_B=r.page_fused.traffic_bytes+r.collect.traffic_bytes;
    r.direct_traffic_B=r.direct_prefix.traffic_bytes+r.direct_pages.traffic_bytes+r.direct_collect.traffic_bytes;
    return r;
}
}
