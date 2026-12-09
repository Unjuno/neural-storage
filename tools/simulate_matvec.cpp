#include "nse/archive.h"
#include "nse/simulate.h"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
namespace {
uint64_t number(std::string_view s){
    uint64_t v=0;auto r=std::from_chars(s.data(),s.data()+s.size(),v);
    if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::invalid_argument("invalid unsigned integer");
    return v;
}
double real(const std::string& s){
    size_t used=0;double v=std::stod(s,&used);
    if(used!=s.size())throw std::invalid_argument("invalid rate");
    return v;
}
void row(const std::string& name,const nse::SimInput& in,const nse::SimConfig& c,uint64_t budget){
    const auto s=nse::simulate_matvec(in,c);
    std::cout<<name<<','<<in.rows<<','<<in.cols<<','<<s.plan.payload_bytes<<','<<s.plan.packed_bytes<<','
             <<s.plan.fused_bytes<<','<<s.plan.dense_bytes<<','<<s.plan.expanded_bytes<<','
             <<s.tile_visits<<','<<s.decoded_bytes<<','<<s.fused.traffic_bytes<<','<<s.dense.traffic_bytes<<','
             <<s.dense.overlap_ns/1000<<','<<s.expanded_overlap_ns/1000<<','<<s.fused.overlap_ns/1000<<','
             <<s.dense.additive_ns/1000<<','<<s.expanded_additive_ns/1000<<','<<s.fused.additive_ns/1000<<','
             <<(s.plan.fused_bytes<=budget)<<','<<(s.plan.dense_bytes<=budget)<<','<<(s.plan.expanded_bytes<=budget)<<','
             <<s.shared_plan.total_bytes<<','<<s.shared_plan.partial_bytes<<','<<s.shared_partial_count<<','
             <<s.plan.page_count<<','<<s.shared_decoded_bytes<<','<<s.page_compute.traffic_bytes+s.collect.traffic_bytes<<','
             <<s.shared_overlap_ns/1000<<','<<s.shared_additive_ns/1000<<','<<(s.shared_plan.total_bytes<=budget)<<'\n';
}
nse::SimInput uniform(uint32_t rows,uint32_t cols,nse::SimCodec kind){
    const uint64_t n=uint64_t(rows)*cols,pages=(n+4095)/4096;
    nse::SimInput s{rows,cols,kind==nse::SimCodec::Raw?0u:1u,{}};
    for(uint64_t i=0;i<pages;++i){
        const uint32_t len=uint32_t(std::min<uint64_t>(4096,n-i*4096));
        const uint32_t bytes=kind==nse::SimCodec::Raw?len:kind==nse::SimCodec::CoordinateZero?0:
                             kind==nse::SimCodec::Entropy?len/4:len/32;
        s.pages.push_back({bytes,kind});
    }
    return s;
}
}
int main(int argc,char** argv){
    try{
        if(argc<2){std::cerr<<"nse_sim_matvec --demo | ARCHIVE ROWS COLS [--profile reference|cooperative|improved] [--slots N] [--bandwidth B/ns] [--raw-rate B/ns] [--entropy-rate B/ns] [--coordinate-rate B/ns] [--patch-rate B/ns] [--crc-rate B/ns] [--mac-rate MAC/ns] [--tile-ns N] [--row-ns N] [--launch-ns N] [--budget B]\n";return 2;}
        const bool demo=std::string_view(argv[1])=="--demo";
        if(!demo&&argc<4)throw std::invalid_argument("archive and shape required");
        nse::SimConfig c;uint64_t budget=UINT64_MAX;std::string profile="reference";
        // Profile chosen before overrides; command-line order does not matter.
        for(int i=demo?2:4;i<argc;i+=2){
            if(i+1>=argc)throw std::invalid_argument("missing option value");
            if(std::string_view(argv[i])=="--profile")profile=argv[i+1];
        }
        if(profile=="improved")c=nse::improved_sim_config();
        else if(profile=="cooperative")c=nse::cooperative_sim_config();
        else if(profile!="reference")throw std::invalid_argument("unknown profile");
        for(int i=demo?2:4;i<argc;i+=2){
            const std::string key=argv[i],v=argv[i+1];
            if(key=="--profile")continue;
            if(key=="--slots"){auto n=number(v);if(n>65536)throw std::invalid_argument("slot limit");c.slots=uint32_t(n);}
            else if(key=="--bandwidth")c.bandwidth_B_ns=real(v);
            else if(key=="--raw-rate")c.decode_B_ns[0]=real(v);
            else if(key=="--entropy-rate")c.decode_B_ns[1]=real(v);
            else if(key=="--coordinate-rate")c.decode_B_ns[2]=real(v);
            else if(key=="--patch-rate")c.decode_B_ns[3]=real(v);
            else if(key=="--crc-rate")c.crc_B_ns=real(v);
            else if(key=="--mac-rate")c.mac_ns=real(v);
            else if(key=="--tile-ns")c.tile_ns=real(v);
            else if(key=="--row-ns")c.row_ns=real(v);
            else if(key=="--launch-ns")c.launch_ns=real(v);
            else if(key=="--budget")budget=number(v);
            else throw std::invalid_argument("unknown simulator option: "+key);
        }
        nse::validate_sim_config(c);
        std::cout<<std::setprecision(10)<<"# SIMULATED_NOT_MEASURED profile="<<profile<<" slots="<<c.slots
                 <<" bandwidth_B_ns="<<c.bandwidth_B_ns<<" raw_B_ns="<<c.decode_B_ns[0]<<" entropy_B_ns="<<c.decode_B_ns[1]
                 <<" coordinate_B_ns="<<c.decode_B_ns[2]<<" patch_B_ns="<<c.decode_B_ns[3]<<" crc_B_ns="<<c.crc_B_ns
                 <<" mac_per_ns="<<c.mac_ns<<" tile_ns="<<c.tile_ns<<" row_ns="<<c.row_ns<<" launch_ns="<<c.launch_ns
                 <<" budget_B="<<budget<<"\n";
        std::cout<<"case,rows,cols,payload_B,packed_B,fused_arrays_B,dense_arrays_B,expanded_arrays_B,tile_visits,decoded_B,fused_traffic_B,dense_traffic_B,dense_overlap_us,expanded_overlap_us,fused_overlap_us,dense_additive_us,expanded_additive_us,fused_additive_us,fused_fits,dense_fits,expanded_fits,page_shared_arrays_B,partial_scratch_B,partial_count,page_shared_visits,page_shared_decoded_B,page_shared_traffic_B,page_shared_overlap_us,page_shared_additive_us,page_shared_fits\n";
        if(demo){
            for(auto cols:{4096u,256u}){
                const uint32_t rows=(1u<<24)/cols;
                row("raw",uniform(rows,cols,nse::SimCodec::Raw),c,budget);
                row("entropy_4x",uniform(rows,cols,nse::SimCodec::Entropy),c,budget);
                row("coordinate_zero",uniform(rows,cols,nse::SimCodec::CoordinateZero),c,budget);
                row("coordinate_patch",uniform(rows,cols,nse::SimCodec::CoordinatePatch),c,budget);
            }
        }else{
            const auto rows=number(argv[2]),cols=number(argv[3]);
            if(!rows||!cols||rows>nse::kMaxSimTasks||cols>UINT32_MAX||
               (rows*cols+4095)/4096>nse::kMaxSimTasks)throw std::invalid_argument("simulator shape limit");
            nse::ArchiveReader r(argv[1]);
            if(r.info().original_bytes!=rows*cols)throw std::invalid_argument("archive shape mismatch");
            auto p=r.packed_matrix();
            row("archive",nse::sim_input(p,uint32_t(rows),uint32_t(cols)),c,budget);
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"nse_sim_matvec: "<<e.what()<<'\n';return 1;}
}
