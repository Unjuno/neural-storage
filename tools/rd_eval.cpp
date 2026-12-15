#include "nse/storage.h"
#include "nse/simulate.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
double ms_since(Clock::time_point t){
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
std::vector<uint8_t> read_file(const std::string& path){
    std::ifstream f(path,std::ios::binary);
    if(!f)throw std::runtime_error("cannot open "+path);
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
std::vector<int64_t> gemm_oracle(const std::vector<uint8_t>& A,uint32_t M,uint32_t N,
                                 const std::vector<uint8_t>& X,uint32_t K){
    std::vector<int64_t> Y(size_t(uint64_t(M)*K),0);
    for(uint32_t r=0;r<M;++r)for(uint32_t c=0;c<N;++c){
        const int a=A[size_t(r)*N+c];
        const int64_t sa=a<128?a:a-256;
        for(uint32_t k=0;k<K;++k){
            const int x=X[size_t(c)*K+k];
            Y[size_t(r)*K+k]+=sa*(x<128?x:x-256);
        }
    }
    return Y;
}
void eval_dataset(const std::string& name,const std::vector<uint8_t>& data,uint32_t rows,uint32_t cols,
                  bool enable_entropy,bool run_gemm,bool run_cow){
    nse::StorageOptions opt;
    opt.arena_bytes=16ull*1024*1024;
    opt.max_logical_bytes=8ull*1024*1024;
    opt.enable_page_cow_dedup=false;
    opt.enable_entropy_codec=enable_entropy;
    opt.max_prepared_cache_bytes=8ull*1024*1024;

    nse::StorageService mono(opt);
    const auto t0=Clock::now();
    auto cap=mono.create_bytes(data,rows,cols,1);
    const double create_ms=ms_since(t0);
    const auto info=mono.info(cap,1);
    if(mono.read(cap,1,0,data.size())!=data)throw std::runtime_error("roundtrip mismatch: "+name);

    // Measure Page-Granular CoW + Dedup arena footprint under 1-page pinned update + clone.
    uint64_t mono_pinned_arena=0,paged_pinned_arena=0,dedup_saved=0;
    double mono_write_ms=0,paged_write_ms=0;
    if(run_cow){
        std::vector<uint8_t> x1(cols,7);
        auto jmono=mono.submit(cap,1,x1);
        const auto tw0=Clock::now();
        (void)mono.write(cap,1,0,{uint8_t(data[0]^0xffu)});
        mono_write_ms=ms_since(tw0);
        mono_pinned_arena=mono.arena_used_bytes();
        jmono->cancel();

        auto popt=opt;popt.enable_page_cow_dedup=true;
        nse::StorageService paged(popt);
        auto pcap=paged.create_bytes(data,rows,cols,1);
        auto jp=paged.submit(pcap,1,x1);
        const auto tw1=Clock::now();
        auto pcap2=paged.write(pcap,1,0,{uint8_t(data[0]^0xffu)});
        paged_write_ms=ms_since(tw1);
        paged_pinned_arena=paged.arena_used_bytes();
        jp->cancel();
        // Clone second object to measure cross-object dedup
        auto updated=data;updated[0]^=0xffu;
        (void)paged.create_bytes(updated,rows,cols,2);
        dedup_saved=paged.dedup_saved_bytes();
        (void)pcap2;
    }

    std::cout<<"DATASET name="<<name<<" logical_B="<<data.size()<<" rows="<<rows<<" cols="<<cols
             <<" entropy_opt="<<(enable_entropy?1:0)<<" stored_B="<<info.stored_bytes
             <<" ratio="<<std::fixed<<std::setprecision(4)<<(double(info.stored_bytes)/double(data.size()))
             <<" create_ms="<<std::setprecision(3)<<create_ms
             <<" mono_pinned_arena_B="<<mono_pinned_arena<<" paged_pinned_arena_B="<<paged_pinned_arena
             <<" dedup_saved_B="<<dedup_saved<<" mono_write_ms="<<mono_write_ms
             <<" paged_write_ms="<<paged_write_ms<<"\n";

    if(run_gemm){
        std::mt19937 rng(20261210);
        nse::StorageService s(opt);
        auto c=s.create_bytes(data,rows,cols,1);
        for(uint32_t K:{1u,4u,16u,32u}){
            std::vector<uint8_t> X(size_t(uint64_t(cols)*K));
            for(auto& b:X)b=uint8_t(rng());
            auto job=s.submit_gemm(c,1,X,K,nse::DispatchOptions{});
            const auto tg0=Clock::now();
            for(int step=0;step<3;++step)job->step();
            const double cold_ms=ms_since(tg0);
            if(job->status()!=nse::JobStatus::Completed)throw std::runtime_error("gemm job failed");
            if(job->result()!=gemm_oracle(data,rows,cols,X,K))throw std::runtime_error("gemm oracle mismatch");
            X[0]^=0xffu;
            auto job2=s.submit_gemm(c,1,X,K,nse::DispatchOptions{});
            const auto tg1=Clock::now();
            for(int step=0;step<3;++step)job2->step();
            const double hot_ms=ms_since(tg1);
            if(job2->result()!=gemm_oracle(data,rows,cols,X,K))throw std::runtime_error("hot gemm oracle mismatch");
            std::cout<<"GEMM_CPU name="<<name<<" K="<<K<<" route="<<nse::compute_route_name(job->route())
                     <<" reused="<<(job2->reused_preparation()?1:0)<<" cold_ms="<<cold_ms
                     <<" hot_ms="<<hot_ms<<" hot_ms_per_col="<<(hot_ms/double(K))<<"\n";
        }
    }
}

void run_gpu_sim_sensitivity(){
    // Explicitly hypothetical GPU GEMM simulation + parameter sensitivity sweep.
    // NOT physical GPU measurement.
    std::mt19937 rng(42);
    const uint32_t rows=1024,cols=256; // 256 KiB matrix (64 pages)
    std::vector<uint8_t> ramp(rows*cols),mixed(rows*cols);
    for(size_t i=0;i<ramp.size();++i){
        ramp[i]=uint8_t(i);
        mixed[i]=(i<16384)?uint8_t(rng()):uint8_t(i); // 4 random pages + 60 ramp pages
    }
    auto make_packed=[&](const std::vector<uint8_t>& buf){
        nse::Model m{};for(uint32_t b=0;b<8;++b)m.w[b][8-b]=1;
        nse::PackedMatrix p;p.logical_bytes=buf.size();p.models={m};p.types={nse::kCoordinateModel};
        uint8_t coded[nse::kPageSize];
        for(uint64_t at=0;at<buf.size();at+=nse::kPageSize){
            const uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,buf.size()-at));
            const auto meta=nse::encode_coordinate(m,at,buf.data()+at,n,coded);
            const uint32_t sel=meta.mode==nse::kNeural?1u:0u;
            p.pages.push_back({p.payload.size(),meta.size,sel,meta.crc,0});
            const uint8_t* src=sel?coded:(buf.data()+at);
            if(meta.size)p.payload.insert(p.payload.end(),src,src+meta.size);
        }
        return p;
    };
    for(const auto& item:std::vector<std::pair<std::string,std::vector<uint8_t>>>{{"ramp_256k",ramp},{"mixed_256k",mixed}}){
        const auto packed=make_packed(item.second);
        const auto prep=nse::PreparedMatvec::prepare(packed,rows,cols);
        nse::DirectStats s1{};
        (void)prep.matvec(std::vector<uint8_t>(cols,1),&s1);
        nse::DirectGemmSummary sum{
            prep.preparation().resident_bytes,prep.preparation().queries,prep.preparation().corrections,
            s1.prefix_elements,s1.interval_sums,s1.coefficient_macs,s1.correction_macs,
            s1.fallback_macs,s1.decoded_bytes,s1.partials,s1.collect_reads,s1.collect_reads!=0
        };
        const auto in=nse::sim_input(packed,rows,cols);
        for(double bw:{500.0,1000.0,3000.0}){
            for(uint32_t K:{1u,4u,16u,64u}){
                nse::GemmSimConfig cfg{};
                cfg.base=nse::cooperative_sim_config();
                cfg.base.bandwidth_B_ns=bw;
                const auto res=nse::simulate_gemm(in,sum,K,cfg);
                std::cout<<"GPU_SIM_HYPOTHETICAL name="<<item.first<<" bw_GBs="<<bw<<" K="<<K
                         <<" dense_ns="<<res.dense_overlap_ns<<" expanded_ns="<<res.expanded_overlap_ns
                         <<" page_fused_ns="<<res.page_fused_overlap_ns<<" direct_ns="<<res.direct_overlap_ns
                         <<" dense_B="<<res.dense_traffic_B<<" page_fused_B="<<res.page_fused_traffic_B
                         <<" direct_B="<<res.direct_traffic_B<<"\n";
            }
        }
    }
}
void run_pareto_sweep(const std::string& path,const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols){
    const uint32_t K=32;
    std::mt19937_64 rng(0x51a7c0de12345678ull);
    std::vector<uint8_t> X(size_t(cols)*K);
    for(auto& b:X)b=uint8_t(rng());
    for(uint32_t lam:{0u,100u,250u,500u}){
        nse::StorageOptions opt{};
        opt.arena_bytes=32ull*1024*1024;
        opt.max_logical_bytes=16ull*1024*1024;
        opt.max_prepared_cache_bytes=16ull*1024*1024;
        opt.direct_compute_bonus_permille=lam;
        nse::StorageService svc(opt);
        const auto cap=svc.create_bytes(bytes,rows,cols,1);
        const auto info=svc.info(cap,1);
        auto j1=svc.submit_gemm(cap,1,X,K,nse::DispatchOptions{});while(!j1->terminal())j1->step();
        const auto route=(j1->route()==nse::ComputeRoute::Direct?"direct":(j1->route()==nse::ComputeRoute::Dictionary?"dictionary":"dense"));
        const auto t0=std::chrono::steady_clock::now();
        auto j2=svc.submit_gemm(cap,1,X,K,nse::DispatchOptions{});while(!j2->terminal())j2->step();
        const double hot_ms=ms_since(t0);
        std::cout<<"PARETO_B5 file="<<path<<" lambda_permille="<<lam
                 <<" stored_B="<<info.stored_bytes<<" route="<<route
                 <<" K="<<K<<" hot_ms="<<std::fixed<<std::setprecision(4)<<hot_ms
                 <<" hot_ms_per_col="<<(hot_ms/double(K))<<"\n";
    }
}
}

void run_page_fused_bench(const std::string& path,const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols){
    const uint32_t K=32;
    std::mt19937_64 rng(0x61a7f00d12345678ull);
    std::vector<uint8_t> X(size_t(cols)*K);
    for(auto& b:X)b=uint8_t(rng());
    const auto ref=gemm_oracle(bytes,rows,cols,X,K);

    // 1. Dense / unconstrained baseline (enable_page_fused_compute=false)
    nse::StorageOptions opt_d{};
    opt_d.arena_bytes=32ull*1024*1024;
    opt_d.max_logical_bytes=16ull*1024*1024;
    opt_d.max_prepared_cache_bytes=16ull*1024*1024;
    opt_d.enable_page_fused_compute=false;
    nse::StorageService svc_d(opt_d);
    const auto cap_d=svc_d.create_bytes(bytes,rows,cols,1);
    const auto info_d=svc_d.info(cap_d,1);
    auto jd1=svc_d.submit_gemm(cap_d,1,X,K,nse::DispatchOptions{});while(!jd1->terminal())jd1->step();
    if(jd1->result()!=ref)throw std::runtime_error("dense bench mismatch");
    const auto td0=Clock::now();
    auto jd2=svc_d.submit_gemm(cap_d,1,X,K,nse::DispatchOptions{});while(!jd2->terminal())jd2->step();
    const double dense_hot_ms=ms_since(td0);
    const uint64_t dense_wb=jd2->working_bytes();

    // 2. PageFused under tight working-set budget (just below Dense working_bytes)
    nse::StorageOptions opt_p=opt_d;
    opt_p.enable_page_fused_compute=true;
    nse::StorageService svc_p(opt_p);
    const auto cap_p=svc_p.create_bytes(bytes,rows,cols,1);
    const uint64_t xy_b_tmp=uint64_t(cols)*K+uint64_t(rows)*sizeof(int64_t)*K;
    const uint64_t tight_budget=xy_b_tmp+info_d.stored_bytes+4096ull;
    nse::DispatchOptions dopt_p{tight_budget,K,true};
    auto jp1=svc_p.submit_gemm(cap_p,1,X,K,dopt_p);while(!jp1->terminal())jp1->step();
    if(jp1->result()!=ref)throw std::runtime_error("page_fused bench mismatch");
    const auto tp0=Clock::now();
    auto jp2=svc_p.submit_gemm(cap_p,1,X,K,dopt_p);while(!jp2->terminal())jp2->step();
    const double pf_hot_ms=ms_since(tp0);
    const uint64_t pf_wb=jp2->working_bytes();

    // Matrix-resident working-set bytes (excluding X and Y which are identical across routes)
    const uint64_t xy_b=uint64_t(cols)*K+uint64_t(rows)*sizeof(int64_t)*K;
    const uint64_t dense_mat_wb=dense_wb>xy_b?(dense_wb-xy_b):0;
    const uint64_t pf_mat_wb=pf_wb>xy_b?(pf_wb-xy_b):0;

    std::cout<<"PAGE_FUSED file="<<path<<" stored_B="<<info_d.stored_bytes<<" K="<<K
             <<" dense_route="<<nse::compute_route_name(jd2->route())
             <<" dense_wb_B="<<dense_wb<<" dense_mat_wb_B="<<dense_mat_wb
             <<" dense_hot_ms="<<std::fixed<<std::setprecision(4)<<dense_hot_ms
             <<" pf_route="<<nse::compute_route_name(jp2->route())
             <<" pf_wb_B="<<pf_wb<<" pf_mat_wb_B="<<pf_mat_wb
             <<" pf_hot_ms="<<pf_hot_ms
             <<" single_pass="<<(jp2->single_pass_eligible()?1:0)
             <<" partials_saved_B="<<jp2->partials_bytes_saved()<<"\n";
}

int main(int argc,char** argv){
    try{
        if(argc!=3&&!(argc==4&&(std::string(argv[1])=="--pareto"||std::string(argv[1])=="--page-fused"))){
            std::cerr<<"usage: nse_rd_eval FILE ROWS_OR_AUTO\n"
                     <<"   or: nse_rd_eval --sim 0\n";
            return 2;
        }
        if(std::string(argv[1])=="--sim"){
            run_gpu_sim_sensitivity();
            return 0;
        }
        if(argc==4&&std::string(argv[1])=="--pareto"){
            const std::string path=argv[2];
            const auto bytes=read_file(path);
            const uint32_t cols=uint32_t(std::stoul(argv[3]));
            const uint32_t eff_cols=(cols&&bytes.size()%cols==0)?cols:uint32_t(bytes.size());
            const uint32_t rows=uint32_t(bytes.size()/eff_cols);
            run_pareto_sweep(path,bytes,rows,eff_cols);
            return 0;
        }
        if(argc==4&&std::string(argv[1])=="--page-fused"){
            const std::string path=argv[2];
            const auto bytes=read_file(path);
            const uint32_t cols=uint32_t(std::stoul(argv[3]));
            const uint32_t eff_cols=(cols&&bytes.size()%cols==0)?cols:uint32_t(bytes.size());
            const uint32_t rows=uint32_t(bytes.size()/eff_cols);
            run_page_fused_bench(path,bytes,rows,eff_cols);
            return 0;
        }
        const std::string path=argv[1];
        const auto bytes=read_file(path);
        const uint32_t cols=uint32_t(std::stoul(argv[2]));
        const uint32_t eff_cols=(cols&&bytes.size()%cols==0)?cols:uint32_t(bytes.size());
        const uint32_t rows=uint32_t(bytes.size()/eff_cols);
        eval_dataset(path,bytes,rows,eff_cols,false,rows<=512&&eff_cols<=512,true);
        eval_dataset(path,bytes,rows,eff_cols,true,false,false);
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"rd_eval FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
