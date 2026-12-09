#include "nse/storage.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
namespace {
void check(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
struct Temp{
    fs::path path;
    Temp(){std::string pattern=(fs::temp_directory_path()/"nse-workload-XXXXXX").string();
        std::vector<char> p(pattern.begin(),pattern.end());p.push_back('\0');
        const char* r=::mkdtemp(p.data());if(!r)throw std::runtime_error("mkdtemp");path=r;}
    ~Temp(){std::error_code ec;fs::remove_all(path,ec);}
};
std::vector<uint8_t> load(const fs::path& path){
    std::ifstream f(path,std::ios::binary);check(bool(f),"open corpus");
    auto size=fs::file_size(path);check(size&&size<=131072,"corpus limit");
    std::vector<uint8_t> out(size_t(size),0);
    check(bool(f.read(reinterpret_cast<char*>(out.data()),std::streamsize(size))),"read corpus");
    return out;
}
std::vector<int64_t> oracle(const std::vector<uint8_t>& a,const std::vector<uint8_t>& x,uint32_t rows,uint32_t cols){
    std::vector<int64_t> y(rows);
    for(uint32_t r=0;r<rows;++r)for(uint32_t c=0;c<cols;++c){
        int v=a[size_t(r)*cols+c],w=x[c];
        y[r]+=int64_t(v<128?v:v-256)*(w<128?w:w-256);
    }
    return y;
}
template<class F> double timed(F f){const auto t=Clock::now();f();return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void report(const char* key,std::vector<double> samples){
    std::sort(samples.begin(),samples.end());
    std::cout<<','<<key<<'='<<samples[samples.size()/2]<<'['<<samples.front()<<','<<samples.back()<<']';
}
void finish(const std::shared_ptr<nse::ComputeJob>& j){
    for(int i=0;i<3;++i)j->step();
    check(j->status()==nse::JobStatus::Completed,"job did not publish");
}
void run(const char* name,const std::vector<uint8_t>& data,uint32_t rows,uint32_t cols){
    Temp temp;auto path=temp.path/"store";
    nse::StorageOptions opt;opt.arena_bytes=4ull*1024*1024;opt.max_logical_bytes=131072;
    opt.max_prepared_cache_bytes=2ull*1024*1024;
    std::vector<double> create,read,write,reopen,cold,hot;
    uint64_t stored=0,append=0,charge=0;unsigned hits=0;std::string route;
    constexpr unsigned reps=3;
    for(unsigned trial=0;trial<reps;++trial){
        const auto journal=path.string()+std::to_string(trial);
        auto plain=data;std::vector<uint8_t> x(cols,0);
        std::mt19937 rng(20261210u+trial);for(auto& b:x)b=uint8_t(rng());
        nse::StorageCapability cap{};uint64_t handle=0;
        {
            nse::StorageService store(opt,journal);
            const uint64_t prior=fs::file_size(journal);
            create.push_back(timed([&]{cap=store.create_bytes(plain,rows,cols,7);}));
            const auto info=store.info(cap,7);
            if(trial==0){stored=info.stored_bytes;append=fs::file_size(journal)-prior;}
            else check(stored==info.stored_bytes&&append==fs::file_size(journal)-prior,"deterministic create bytes");
            handle=cap.handle;
            check(store.read(cap,7,0,plain.size())==plain,"full read mismatch");
            // 32 deterministic random range reads; report the sample mean per
            // read for this trial, then median/range across three trials.
            std::vector<std::pair<uint64_t,uint64_t>> ranges;
            for(unsigned k=0;k<32;++k){uint64_t at=rng()%plain.size();
                ranges.emplace_back(at,std::min<uint64_t>(257,plain.size()-at));}
            std::vector<std::vector<uint8_t>> outputs(ranges.size());
            read.push_back(timed([&]{for(size_t k=0;k<ranges.size();++k)outputs[k]=store.read(cap,7,ranges[k].first,ranges[k].second);})/ranges.size());
            for(size_t k=0;k<ranges.size();++k){
                const auto [at,n]=ranges[k];check(outputs[k]==std::vector<uint8_t>(plain.begin()+at,plain.begin()+at+n),"range mismatch");}
            const auto first=store.submit(cap,7,x);
            cold.push_back(timed([&]{finish(first);}));
            check(!first->reused_preparation()&&first->result()==oracle(plain,x,rows,cols),"cold matvec mismatch");
            route=nse::compute_route_name(first->route());charge=store.prepared_cache_charge();
            // A different current input vector must be evaluated afresh.
            x[0]^=255;
            const auto again=store.submit(cap,7,x);
            hot.push_back(timed([&]{finish(again);}));
            check(again->result()==oracle(plain,x,rows,cols),"hot matvec mismatch");
            hits+=again->reused_preparation();
            check(again->reused_preparation()==(charge!=0),"unexpected cache result");
            const uint64_t at=std::min<uint64_t>(4094,plain.size()-1);
            std::vector<uint8_t> patch(std::min<uint64_t>(17,plain.size()-at));
            for(size_t k=0;k<patch.size();++k)patch[k]=uint8_t(plain[at+k]^0xa5);
            write.push_back(timed([&]{cap=store.write(cap,7,at,patch);}));
            std::copy(patch.begin(),patch.end(),plain.begin()+at);
            check(!store.prepared_cache_charge()&&store.read(cap,7,0,plain.size())==plain,"update/cache mismatch");
        }
        std::unique_ptr<nse::StorageService> recovered;
        reopen.push_back(timed([&]{recovered=std::make_unique<nse::StorageService>(opt,journal);}));
        auto fresh=recovered->capability(handle,7);
        check(recovered->read(fresh,7,0,plain.size())==plain,"reopen mismatch");
        auto job=recovered->submit(fresh,7,x);finish(job);
        check(job->result()==oracle(plain,x,rows,cols)&&!job->reused_preparation(),"recovered compute mismatch");
    }
    std::cout<<"WORKLOAD name="<<name<<",logical_B="<<data.size()<<",rows="<<rows<<",cols="<<cols
             <<",stored_image_B="<<stored<<",create_append_B="<<append
             <<",old_layout_append_B="<<append+40*1023<<",cache_charge_B="<<charge
             <<",cache_hits="<<hits<<",route="<<route;
    report("create_ms",create);report("range_read_ms_per_read",read);report("write_ms",write);
    report("reopen_ms",reopen);report("cold_matvec_ms",cold);report("repeat_matvec_ms",hot);
    std::cout<<",verified=1\n"<<std::flush;
}
}
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::invalid_argument("nse_workload_bench SOURCE_ROOT");
        std::cout<<std::setprecision(9)<<"# CPU_MEASURED_NOT_GPU build="<<
#ifdef NDEBUG
            "Release"
#else
            "Debug"
#endif
            <<" compiler="<<__VERSION__<<" repetitions=3 range_reads_per_trial=32 seed=20261210+trial threads=1 batch=1 clocks=uncontrolled\n";
        std::ifstream cpu("/proc/cpuinfo");std::string line;
        bool model=false,mhz=false;
        while(std::getline(cpu,line)&&(!model||!mhz)){
            if(!model&&line.find("model name")==0){std::cout<<"# "<<line<<'\n';model=true;}
            if(!mhz&&line.find("cpu MHz")==0){std::cout<<"# observed "<<line<<" (not controlled or sampled during operations)\n";mhz=true;}
        }
        for(const auto& name:{"src/archive.cpp","docs/direct-compute.md"}){
            auto bytes=load(fs::path(argv[1])/name);
            run(name,bytes,1,uint32_t(bytes.size()));
        }
        std::mt19937 rng(871);
        std::vector<uint8_t> ramp(16384),random(ramp.size()),mixed(ramp.size());
        for(size_t i=0;i<ramp.size();++i){ramp[i]=uint8_t(i);random[i]=uint8_t(rng());mixed[i]=i<4096?random[i]:ramp[i];}
        run("synthetic_ramp",ramp,64,256);run("synthetic_random",random,64,256);run("synthetic_mixed",mixed,64,256);
        std::cout<<"workload benchmark: all byte ranges, updates, reopen and cold/repeated exact matvec PASS\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"workload FAIL: "<<e.what()<<'\n';return 1;}
}
