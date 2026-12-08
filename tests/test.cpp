#include "nse/archive.h"
#include "nse/train.h"
#include "nse/optimize.h"
#include "nse/score.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
using B=std::vector<uint8_t>;
void check(bool b,const char* message) { if(!b) throw std::runtime_error(message); }
template<class F> void reject(F f) { bool failed=false; try{f();}catch(const std::exception&){failed=true;} check(failed,"expected rejection"); }
struct Temp {
    fs::path p=fs::temp_directory_path()/("nse-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp(){fs::create_directory(p);} ~Temp(){std::error_code e;fs::remove_all(p,e);}
};
void save(const fs::path& path,const B& data) {std::ofstream s(path,std::ios::binary);if(!data.empty())s.write(reinterpret_cast<const char*>(data.data()),data.size());check(bool(s),"save");}
B load(const fs::path& path) {std::ifstream s(path,std::ios::binary);return B(std::istreambuf_iterator<char>(s),{});}
B range(nse::ArchiveReader& r,uint64_t off,uint64_t len) {std::ostringstream s;r.write_range(s,off,len);auto str=s.str();return B(str.begin(),str.end());}
void codec_tests(){
    nse::Model m{}; std::mt19937 gen(12345);
    std::array<uint8_t,nse::kPageSize> src{},enc{},dst{};
    const std::array<uint32_t,11> lengths={1,2,4,5,16,31,63,255,1024,4095,4096};
    uint32_t trials=0,neural=0,raw=0;
    for(uint32_t pattern=0;pattern<5;++pattern){
        for(uint32_t i=0;i<src.size();++i) src[i]=uint8_t(pattern==0?0:pattern==1?255:pattern==2?i%7:pattern==3?i/16:gen());
        for(int k=0;k<3;++k)nse::train_page(m,src.data(),src.size());
        for(uint32_t len:lengths){
            auto meta=nse::encode_page(m,src.data(),len,enc.data());
            check(meta.size<=len,"page expansion");
            check(nse::score_page(m,src.data(),len)==meta.size,"score differs from encoded bytes");
            check(nse::decode_page(m,enc.data(),meta,dst.data(),len),"decode failed");
            check(std::equal(src.begin(),src.begin()+len,dst.begin()),"byte mismatch");
            auto bad=meta;bad.crc^=1;check(!nse::decode_page(m,enc.data(),bad,dst.data(),len),"CRC failed to reject");
            bad=meta;bad.size=len+1;check(!nse::decode_page(m,enc.data(),bad,dst.data(),len),"size failed to reject");
            bad=meta;bad.mode=9;check(!nse::decode_page(m,enc.data(),bad,dst.data(),len),"mode failed to reject");
            neural+=meta.mode==nse::kNeural;raw+=meta.mode==nse::kRaw;++trials;
        }
    }
    for(uint32_t t=0;t<100;++t){
        uint32_t len=1+gen()%nse::kPageSize;
        for(auto& head:m.w)for(auto& w:head)w=int16_t(int(gen()%65536)-32768);
        for(uint32_t i=0;i<len;++i)src[i]=uint8_t(gen());
        auto meta=nse::encode_page(m,src.data(),len,enc.data());
        check(nse::score_page(m,src.data(),len)==meta.size,"random model score mismatch");
        check(nse::decode_page(m,enc.data(),meta,dst.data(),len),"random model decode");
        check(std::equal(src.begin(),src.begin()+len,dst.begin()),"random model mismatch");++trials;
    }
    check(neural>0&&raw>0,"both codec modes must be exercised");
    std::cout<<"page round trips: "<<trials<<" (raw and neural exercised)\n";
}
void archive_tests(){
    Temp tmp;std::mt19937 gen(7);B data(4096*5+17);
    for(size_t i=0;i<data.size();++i)data[i]=i<4096*3?uint8_t(i%8):uint8_t(gen());
    auto input=tmp.p/"input",archive=tmp.p/"archive",output=tmp.p/"output";save(input,data);
    auto info=nse::pack(input,archive,3);check(info.pages==6&&info.neural_pages>0,"archive modes");
    nse::ArchiveReader r(archive);r.verify();check(range(r,0,data.size())==data,"full restore");
    for(auto off:{uint64_t(0),uint64_t(4095),uint64_t(4096),uint64_t(data.size()-1),uint64_t(data.size())}) {
        auto len=std::min<uint64_t>(data.size()-off,4101);check(range(r,off,len)==B(data.begin()+off,data.begin()+off+len),"partial restore");
    }
    reject([&]{range(r,data.size(),1);});reject([&]{range(r,UINT64_MAX,1);});
    nse::extract(archive,output,0,data.size());check(load(output)==data,"extract");
    reject([&]{nse::pack(input,archive);});reject([&]{nse::extract(archive,output,0,1);});check(load(output)==data,"overwrite guard");
    B file=load(archive);auto bad=tmp.p/"bad";
    for(size_t i:{size_t(0),size_t(36),size_t(48),size_t(448),file.size()-1}){
        auto b=file;b[i]^=1;save(bad,b);reject([&]{nse::ArchiveReader rr(bad);rr.verify();});
    }
    auto b=file;b.pop_back();save(bad,b);reject([&]{nse::ArchiveReader rr(bad);});
    b=file;b.push_back(0);save(bad,b);reject([&]{nse::ArchiveReader rr(bad);});
    // Deterministic archive: same input and training configuration.
    auto second=tmp.p/"second";nse::pack(input,second,3);check(load(second)==file,"non-deterministic archive");
    // Empty, tiny, and boundary-size files.
    for(size_t len:{size_t(0),size_t(1),size_t(4),size_t(4096),size_t(4097)}){
        auto a=tmp.p/("a"+std::to_string(len));B d(len,42);save(input,d);nse::pack(input,a);
        nse::ArchiveReader rr(a);rr.verify();check(range(rr,0,len)==d,"edge archive round trip");
    }
    std::cout<<"archive: full/partial/edge restore, corruption, bounds, deterministic output, overwrite guard PASS\n";
}
void optimization_tests(){
    Temp tmp;std::mt19937 gen(15);
    for(uint32_t kind=0;kind<4;++kind){
        B data(kind==0?0:kind==1?17:8197);
        for(size_t i=0;i<data.size();++i) data[i]=uint8_t(kind==3?gen():i%11);
        auto prefix=std::to_string(kind);
        auto in=tmp.p/(prefix+"in"),base=tmp.p/(prefix+"base"),zero=tmp.p/(prefix+"zero"),opt=tmp.p/(prefix+"opt"),again=tmp.p/(prefix+"again");
        save(in,data); const auto b=nse::pack(in,base,1);
        auto z=nse::pack_optimized(in,zero,1,0);check(z.evaluations==1&&load(base)==load(zero),"zero-trial equivalence");
        auto r=nse::pack_optimized(in,opt,1,8);
        check(r.evaluations==9&&r.accepted_moves<=8,"search accounting");
        check(r.baseline_payload_bytes==b.payload_bytes&&r.selected_payload_bytes==r.archive.payload_bytes,"objective mismatch");
        check(r.archive.archive_bytes<=b.archive_bytes&&r.selected_payload_bytes<=r.baseline_payload_bytes,"objective regression");
        nse::ArchiveReader reader(opt);reader.verify();check(range(reader,0,data.size())==data,"optimized full restore");
        if(data.size()>4096)check(range(reader,4095,2)==B(data.begin()+4095,data.begin()+4097),"optimized partial restore");
        nse::pack_optimized(in,again,1,8);check(load(opt)==load(again),"optimized determinism");
        reject([&]{nse::pack_optimized(in,opt,1,129);});
    }
    // Exact baseline-inclusive work budget, including overflow boundary and empty input.
    check(nse::budgeted_trials(100,16,100)==0,"baseline-only budget");
    check(nse::budgeted_trials(100,16,299)==1,"budget rounding");
    check(nse::budgeted_trials(100,16,1700)==16,"full budget");
    check(nse::budgeted_trials(0,128,0)==128,"empty budget");
    check(nse::budgeted_trials(UINT64_MAX,128,UINT64_MAX)==0,"budget overflow boundary");
    reject([]{nse::budgeted_trials(1,1,0);});
    auto in=tmp.p/"budget-in",out=tmp.p/"budget-out",ref=tmp.p/"budget-ref",bad=tmp.p/"budget-bad";
    B data(8197,42);save(in,data);
    auto budgeted=nse::pack_optimized(in,out,1,16,uint64_t(data.size())*3+1);
    check(budgeted.evaluations==3&&budgeted.charged_score_bytes==uint64_t(data.size())*3,"charged budget");
    nse::pack_optimized(in,ref,1,2);check(load(out)==load(ref),"budget vs trials");
    reject([&]{nse::pack_optimized(in,bad,1,16,data.size()-1);});check(!fs::exists(bad),"infeasible budget output");
    nse::ArchiveReader budget_reader(out);check(range(budget_reader,0,data.size())==data,"budgeted restore");
    nse::Model m{};m.w[0][0]=1024;
    auto r=nse::optimize_model(m,4,[](const nse::Model& v){return uint64_t(v.w[0][0]*v.w[0][0]);});
    check(r.accepted_moves>0&&r.selected_bytes<r.baseline_bytes,"strict descent not exercised");
    std::cout<<"optimization: exact byte objective, zero-trial parity, non-regression, restore, deterministic search PASS\n";
}
void score_plan_tests(){
    const uint64_t fixed=2*(400+8)+4, per=4096+4;
    auto p=nse::plan_score_batch(2,100,fixed+7*per+1);check(p.pages==7&&p.device_buffer_bytes==fixed+7*per,"GPU score budget");
    p=nse::plan_score_batch(2,3,UINT64_MAX);check(p.pages==3&&p.device_buffer_bytes==fixed+3*per,"GPU short batch");
    p=nse::plan_score_batch(2,0,fixed);check(!p.pages&&p.device_buffer_bytes==fixed,"GPU empty batch");
    reject([&]{nse::plan_score_batch(2,1,fixed+per-1);});reject([&]{nse::plan_score_batch(2,0,fixed-1);});
    reject([]{nse::plan_score_batch(0,1,UINT64_MAX);});reject([]{nse::plan_score_batch(130,1,UINT64_MAX);});
    p=nse::plan_score_batch(129,UINT32_MAX,UINT64_MAX);check(p.pages==UINT32_MAX&&p.device_buffer_bytes==uint64_t(129)*408+4+uint64_t(UINT32_MAX)*4100,"GPU planner overflow boundary");
    std::cout<<"GPU score buffer planning PASS (CPU arithmetic only)\n";
}
int main(){try{codec_tests();archive_tests();optimization_tests();score_plan_tests();std::cout<<"PASS\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
