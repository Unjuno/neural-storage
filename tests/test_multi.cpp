#include "nse/archive.h"
#include <algorithm>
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
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F> void reject(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
struct Temp {
    fs::path p=fs::temp_directory_path()/("nse-multi-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp(){fs::create_directory(p);} ~Temp(){std::error_code ec;fs::remove_all(p,ec);}
};
void save(const fs::path& p,const B& b){std::ofstream o(p,std::ios::binary);if(!b.empty())o.write(reinterpret_cast<const char*>(b.data()),b.size());check(bool(o),"save");}
B load(const fs::path& p){std::ifstream f(p,std::ios::binary);check(bool(f),"load");return B(std::istreambuf_iterator<char>(f),{});}
B range(nse::ArchiveReader& r,uint64_t off,uint64_t n){std::ostringstream o;r.write_range(o,off,n);auto s=o.str();return B(s.begin(),s.end());}
uint32_t u32(const B& b,size_t p){uint32_t v=0;for(int j=0;j<4;++j)v|=uint32_t(b.at(p+j))<<(8*j);return v;}
void put32(B& b,size_t p,uint32_t v){for(int j=0;j<4;++j)b.at(p+j)=uint8_t(v>>(8*j));}
void test_solver(){
    using Scores=std::array<uint32_t,nse::kMaxMultiCandidates>;
    std::mt19937 rng(2026);
    for(uint32_t k=0;k<=8;++k) for(int t=0;t<16;++t){
        nse::SubsetSearch s(k);std::vector<Scores> matrix;
        for(int i=0;i<9;++i){Scores a{};for(uint32_t j=0;j<k;++j)a[j]=1+rng()%4096;matrix.push_back(a);s.add_page(4096,a);}
        uint32_t winner=0;uint64_t mincost=UINT64_MAX;
        for(uint32_t mask=0;mask<(1u<<k);++mask){
            uint32_t pop=0;for(uint32_t j=0;j<k;++j)if(mask&(1u<<j))++pop;
            uint64_t cost=400ull*pop;
            for(auto& row:matrix){uint32_t best=4096;for(uint32_t j=0;j<k;++j)if(mask&(1u<<j))best=std::min(best,row[j]);cost+=best;}
            check(cost==s.cost(mask),"brute force subset cost");
            if(cost<mincost||(cost==mincost&&pop<nse::model_popcount(winner))){winner=mask;mincost=cost;}
        }
        check(winner==s.best_mask(),"brute force winner");
    }
    nse::SubsetSearch s(2);
    Scores a{};a[0]=100;a[1]=4096;s.add_page(4096,a);
    a[0]=4096;a[1]=100;s.add_page(4096,a);
    check(s.best_mask()==3&&s.cost(3)==1000,"two specialists must win");
    nse::SubsetSearch tie(1);a[0]=100;tie.add_page(500,a);check(tie.best_mask()==0,"equal cost prefers raw");
    reject([]{nse::SubsetSearch too_many(9);});reject([&]{s.add_page(0,a);});
    check(nse::budgeted_candidates(100,5,8,300)==3,"score budget");
    check(nse::budgeted_candidates(100,1,8,800)==2,"page count cap");
    check(nse::budgeted_candidates(0,0,8,0)==0,"empty budget");
    reject([]{nse::budgeted_candidates(100,1,8,99);});
    check(nse::budgeted_candidates(UINT64_MAX,1,8,UINT64_MAX)==1,"overflow boundary");
    std::cout<<"144 fixed-bank instances matched independent brute force enumeration\n";
}
void test_archive(){
    Temp t;std::mt19937 rng(17);
    for(uint32_t kind=0;kind<5;++kind){
        B data(kind==0?0:kind==1?17:kind==2?4096*4+17:4096*32);
        for(size_t i=0;i<data.size();++i)
            data[i]=uint8_t(kind==4?rng():kind==3?(i<data.size()/2?0:255):i%7);
        auto pre=t.p/std::to_string(kind);auto path=[&](const char* s){return fs::path(pre.string()+s);};
        auto input=path("in"),base=path("base"),out=path("multi"),again=path("again"),one=path("one"),bad=path("bad");
        save(input,data);
        const auto b=nse::pack(input,base,4);const auto r=nse::pack_multi(input,out,4,4);
        check(r.baseline_archive_bytes==b.archive_bytes,"baseline exact cost");
        check(r.selected_archive_bytes==r.archive.archive_bytes&&r.archive.archive_bytes<=b.archive_bytes,"multi objective");
        check(r.archive.archive_bytes==48+400ull*r.archive.model_count+12*r.archive.pages+r.archive.payload_bytes,"serialized size accounting");
        check(r.evaluated_subsets==(1u<<r.candidates)&&r.charged_score_bytes==data.size()*r.candidates,"budget accounting");
        nse::ArchiveReader old(base),reader(out);check(old.info().format_version==1&&old.info().model_count==1,"v1 compatibility");
        check(reader.info().format_version==2&&reader.info().model_count==r.archive.model_count,"v2 info");
        old.verify();reader.verify();check(range(old,0,data.size())==data&&range(reader,0,data.size())==data,"full restore");
        if(data.size()>4096)check(range(reader,4095,2)==B(data.begin()+4095,data.begin()+4097),"cross-page range");
        reject([&]{range(reader,data.size(),1);});
        nse::pack_multi(input,again,4,4);check(load(again)==load(out),"determinism");
        if(data.empty())check(r.archive.archive_bytes==48&&r.archive.model_count==0,"empty v2");
        if(kind==4)check(r.archive.model_count==0,"random raw-only bank");
        if(kind==3)check(r.archive.model_count>=2,"heterogeneous input should use specialists");
        auto limited=nse::pack_multi(input,one,8,4,data.size());
        check(limited.candidates==(data.empty()?0u:1u),"one evaluation budget");
        check(limited.archive.archive_bytes>=r.archive.archive_bytes,"baseline included in larger candidate pool");
        if(!data.empty()){reject([&]{nse::pack_multi(input,bad,4,4,data.size()-1);});check(!fs::exists(bad),"rejected budget output");}
        B wire=load(out);
        for(size_t index:{size_t(0),size_t(36),wire.size()-1}){
            auto altered=wire;altered[index]^=1;save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);rr.verify();});
        }
        if(r.archive.pages){
            const size_t dir=48+u32(wire,32);
            auto altered=wire;
            put32(altered,dir+4,r.archive.model_count+1); // invalid selector, CRCs recomputed
            put32(altered,40,nse::crc32(altered.data()+dir,uint32_t(12*r.archive.pages)));
            put32(altered,44,nse::crc32(altered.data(),44));
            save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
            altered=wire;altered.pop_back();save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
        }
        if(r.archive.model_count){
            auto altered=wire;altered[48]^=1;save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
        }
        std::cout<<"case="<<kind<<" input="<<data.size()<<" baseline="<<b.archive_bytes
                 <<" multi="<<r.archive.archive_bytes<<" candidates="<<r.candidates
                 <<" selected_models="<<r.archive.model_count<<'\n';
    }
}
int main(){try{test_solver();test_archive();std::cout<<"multi-model PASS\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
