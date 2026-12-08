#include "nse/archive.h"
#include "nse/model_record.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
namespace fs=std::filesystem;
using B=std::vector<uint8_t>;
void check(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class F> void reject(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
bool same(const nse::Model& a,const nse::Model& b){
    for(uint32_t i=0;i<nse::kWeightCount;++i)if(nse::model_weight(a,i)!=nse::model_weight(b,i))return false;
    return true;
}
void test_records(){
    nse::Model dense16{},dense8{},sparse16{},sparse8{},zero{};
    for(uint32_t i=0;i<nse::kWeightCount;++i){
        nse::set_model_weight(dense16,i,i%2?1001:-1001);
        nse::set_model_weight(dense8,i,i%2?4096:-4096);
    }
    nse::set_model_weight(sparse16,0,32767);nse::set_model_weight(sparse16,199,-32768);
    nse::set_model_weight(sparse8,0,32512);nse::set_model_weight(sparse8,199,-32768);
    auto round=[](const nse::Model& m){
        auto r=nse::encode_model_record(m);size_t used=0;
        check(same(m,nse::decode_model_record(r.data(),r.size(),used))&&used==r.size(),"record round trip");
        check(r.size()<=nse::kMaxModelRecord,"record bound");
        return r;
    };
    auto a=round(dense16),b=round(dense8),c=round(sparse16),d=round(sparse8);
    check(a[0]==nse::Dense16&&a.size()==404,"dense16 format");
    check(b[0]==nse::Dense8&&b[1]==6&&b.size()==204,"dense8 format");
    check(c[0]==nse::Sparse16&&c.size()==33,"sparse16 format");
    check(d[0]==nse::Sparse8&&d[1]==8&&d.size()==31,"sparse8 format");
    check(round(zero).size()==29,"zero model format");
    std::mt19937 rng(1701);
    for(int t=0;t<500;++t){
        nse::Model m{};
        for(auto& row:m.w)for(auto& w:row)w=int16_t(t%2&&rng()%4?0:int(rng()%65536)-32768);
        if(t%3==0)m=nse::quantized_model(m,uint32_t(t%9));
        round(m);
    }
    auto short_m=nse::short_context_model(dense16);
    auto q=nse::quantized_model(short_m,6);
    for(uint32_t i=0;i<nse::kWeightCount;++i){
        const auto f=i%nse::kFeatures;int w=nse::model_weight(q,i);
        check(w%64==0,"quantized grid");
        if((f>=9&&f<=16)||f>=23)check(!w,"pruned connection");
    }
    size_t used=0;auto bad=d;bad[0]=9;reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    bad=d;bad[1]=9;reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    bad=c;bad[1]=1;reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    bad=d;bad.pop_back();reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    bad=d;bad[29]=0;reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    bad=d;bad.push_back(0);++bad[2];reject([&]{nse::decode_model_record(bad.data(),bad.size(),used);});
    std::cout<<"505 exact record round trips; 4 record types and malformed inputs checked\n";
}
void test_weighted(){
    std::mt19937 rng(75);
    for(uint32_t k=0;k<=8;++k)for(uint32_t trial=0;trial<16;++trial){
        nse::SubsetSearch::Costs weights{};
        for(uint32_t j=0;j<k;++j)weights[j]=29+rng()%376;
        nse::SubsetSearch search(k,weights);
        std::array<nse::SubsetSearch::Costs,8> matrix{};
        for(auto& row:matrix){for(uint32_t j=0;j<k;++j)row[j]=1+rng()%4096;search.add_page(4096,row);}
        uint64_t best=UINT64_MAX;uint32_t winner=0;
        for(uint32_t mask=0;mask<(1u<<k);++mask){
            uint64_t cost=0;uint32_t pop=0;
            for(uint32_t j=0;j<k;++j)if(mask&(1u<<j)){cost+=weights[j];++pop;}
            for(const auto& row:matrix){uint32_t v=4096;for(uint32_t j=0;j<k;++j)if(mask&(1u<<j))v=std::min(v,row[j]);cost+=v;}
            check(cost==search.cost(mask),"weighted brute force cost");
            if(cost<best||(cost==best&&pop<nse::model_popcount(winner))){best=cost;winner=mask;}
        }
        check(winner==search.best_mask(),"weighted optimum");
    }
    check(nse::budgeted_candidates(100,1,8,800,true)==8,"variant budget");
    check(nse::budgeted_candidates(100,1,8,299,true)==2,"variant budget rounding");
    std::cout<<"144 weighted subset instances matched independent brute force\n";
}
struct Temp{
    fs::path p=fs::temp_directory_path()/("nse-arch-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp(){fs::create_directory(p);}~Temp(){std::error_code ec;fs::remove_all(p,ec);}
};
void save(const fs::path& p,const B& data){std::ofstream f(p,std::ios::binary);if(!data.empty())f.write(reinterpret_cast<const char*>(data.data()),data.size());check(bool(f),"save");}
B load(const fs::path& p){std::ifstream f(p,std::ios::binary);check(bool(f),"load");return B(std::istreambuf_iterator<char>(f),{});}
B range(nse::ArchiveReader& r,uint64_t off,uint64_t n){std::ostringstream o;r.write_range(o,off,n);auto s=o.str();return B(s.begin(),s.end());}
uint32_t get32(const B& b,size_t p){uint32_t v=0;for(int i=0;i<4;++i)v|=uint32_t(b.at(p+i))<<(8*i);return v;}
void put32(B& b,size_t p,uint32_t v){for(int i=0;i<4;++i)b.at(p+i)=uint8_t(v>>(8*i));}
void fix_bank_crc(B& b){put32(b,36,nse::crc32(b.data()+48,get32(b,32)));put32(b,44,nse::crc32(b.data(),44));}
void test_archives(){
    Temp t;std::mt19937 rng(132);
    const char* names[]={"empty","tiny","zeros","periodic","heterogeneous","random"};
    bool saw_v3=false,saw_v2=false;
    for(uint32_t kind=0;kind<6;++kind){
        B data(kind==0?0:kind==1?17:kind==4?4096*32+17:4096*32);
        for(size_t i=0;i<data.size();++i)data[i]=uint8_t(kind==5?rng():kind==2?0:kind==4?(i<data.size()/2?0:255):i%8);
        auto path=[&](const char* s){return t.p/(std::to_string(kind)+s);};
        auto in=path("in"),base=path("base"),out=path("arch"),again=path("again"),v2=path("v2"),limited=path("limited"),bad=path("bad");
        save(in,data);
        auto b=nse::pack(in,base,16);auto m=nse::pack_multi(in,v2,8,16);auto a=nse::pack_arch(in,out,8,16);
        check(a.baseline_archive_bytes==b.archive_bytes,"global baseline");
        check(a.archive.archive_bytes<=a.dense_alternative_bytes&&a.dense_alternative_bytes<=b.archive_bytes,"dense fallback guarantee");
        check(a.selected_archive_bytes==a.archive.archive_bytes&&a.archive.archive_bytes==48+a.archive.model_bank_bytes+12*a.archive.pages+a.archive.payload_bytes,"exact v3 objective");
        check(a.charged_score_bytes==data.size()*a.candidates,"architecture budget accounting");
        nse::ArchiveReader r(out),old(base),prior(v2);
        r.verify();old.verify();prior.verify();
        check(range(r,0,data.size())==data&&range(old,0,data.size())==data&&range(prior,0,data.size())==data,"v1/v2/v3 restore");
        check(r.info().model_bank_bytes==a.archive.model_bank_bytes&&r.info().model_count==a.archive.model_count,"record bank metadata");
        if(data.size()>4096)check(range(r,4095,2)==B(data.begin()+4095,data.begin()+4097),"partial restore");
        nse::pack_arch(in,again,8,16);check(load(out)==load(again),"architecture determinism");
        auto l=nse::pack_arch(in,limited,8,16,data.size());
        check(l.candidates==(data.empty()?0u:1u),"limited candidates");
        if(!data.empty()){reject([&]{nse::pack_arch(in,bad,8,16,data.size()-1);});check(!fs::exists(bad),"rejection output absence");}
        B bytes=load(out);
        if(a.archive.format_version==3){
            saw_v3=true;check(a.archive.archive_bytes<a.dense_alternative_bytes&&a.archive.model_count>0,"v3 strict improvement");
            auto altered=bytes;altered[48]=9;fix_bank_crc(altered);save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
            altered=bytes;altered[49]=9;fix_bank_crc(altered);save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
            altered=bytes;altered[50]=255;altered[51]=255;fix_bank_crc(altered);save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
        }else{saw_v2=true;check(a.archive.format_version==2&&a.archive.archive_bytes==a.dense_alternative_bytes,"dense fallback version");}
        if(!data.empty()){
            auto altered=bytes;altered.pop_back();save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
        }
        if(kind==0||kind==5)check(a.archive.model_count==0&&a.archive.format_version==2,"raw-only fallback");
        std::cout<<"ARCH_SIZE case="<<names[kind]<<" input="<<data.size()<<" v1="<<b.archive_bytes
                 <<" v2="<<m.archive.archive_bytes<<" same_bank_dense="<<a.dense_alternative_bytes
                 <<" auto="<<a.archive.archive_bytes<<" wire="<<a.archive.format_version
                 <<" models="<<a.archive.model_count<<" model_bytes="<<a.archive.model_bank_bytes
                 <<" candidates="<<a.candidates<<'\n';
    }
    check(saw_v3&&saw_v2,"both wire formats must be exercised");
}
int main(){try{test_records();test_weighted();test_archives();std::cout<<"architecture PASS\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
