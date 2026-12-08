#include "nse/archive.h"
#include "nse/coordinate.h"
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
template<class F>void reject(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
void test_coordinate(){
    nse::Model ramp{};
    for(uint32_t b=0;b<8;++b)ramp.w[b][8-b]=1;
    B input(4096),coded(4096),out(4096);
    const uint64_t address=0x123456789abcdef0ull;
    auto reset=[&]{for(uint32_t i=0;i<input.size();++i)input[i]=uint8_t(address+i);};
    auto round=[&](const nse::Model& m,uint32_t n,uint64_t a){
        auto meta=nse::encode_coordinate(m,a,input.data(),n,coded.data());
        check(meta.size==nse::score_coordinate(m,a,input.data(),n),"coordinate score parity");
        check(nse::decode_coordinate(m,a,coded.data(),meta,out.data(),n),"coordinate decode");
        check(std::equal(input.begin(),input.begin()+n,out.begin()),"coordinate byte mismatch");
        auto bad=meta;bad.crc^=1;
        check(!nse::decode_coordinate(m,a,coded.data(),bad,out.data(),n),"CRC mismatch rejection");
        return meta;
    };
    reset();
    nse::CoordinateTrainer trainer;trainer.add(address,input.data(),4096);
    auto learned=trainer.fit();
    for(uint32_t i=0;i<input.size();++i)check(nse::coordinate_predict(learned,address+i)==input[i],"trained ramp");
    auto exact=round(learned,4096,address);
    check(exact.size==0&&exact.mode==nse::kNeural,"zero residual payload");
    check(nse::decode_coordinate(learned,address,nullptr,exact,out.data(),4096),"zero payload null input");
    input[10]^=3;input[2000]^=7;
    auto list=round(learned,4096,address);check(list.size==7&&coded[0]==nse::kPatchList,"sparse list");
    auto bad=coded;bad[2]=255;check(!nse::decode_coordinate(learned,address,bad.data(),list,out.data(),4096),"bad residual position");
    bad=coded;bad[4]=bad[1];bad[5]=bad[2];check(!nse::decode_coordinate(learned,address,bad.data(),list,out.data(),4096),"duplicate residual position");
    bad=coded;bad[3]=0;check(!nse::decode_coordinate(learned,address,bad.data(),list,out.data(),4096),"zero residual");
    bad=coded;bad[0]=9;check(!nse::decode_coordinate(learned,address,bad.data(),list,out.data(),4096),"bad residual tag");
    reset();for(uint32_t i=0;i<512;++i)input[i*2]^=1;
    auto bitmap=round(learned,4096,address);check(bitmap.size==1025&&coded[0]==nse::kPatchBitmap,"bitmap residual");
    auto truncated=bitmap;--truncated.size;check(!nse::decode_coordinate(learned,address,coded.data(),truncated,out.data(),4096),"truncated bitmap");
    reset();for(uint32_t i=0;i<100;++i)input[i]^=1;
    auto partial=round(learned,1001,address);check(coded[0]==nse::kPatchBitmap,"partial bitmap");
    bad=coded;bad[(1001+7)/8]|=128;check(!nse::decode_coordinate(learned,address,bad.data(),partial,out.data(),1001),"nonzero bitmap padding");
    reset();for(auto& v:input)v^=255;
    auto raw=round(learned,4096,address);check(raw.mode==nse::kRaw&&raw.size==4096,"raw fallback");
    reset();round(learned,1,address);
    reject([&]{trainer.add(UINT64_MAX,input.data(),2);});
    std::mt19937 rng(3801);
    for(uint32_t t=0;t<128;++t){
        const uint32_t n=1+rng()%4096;const uint64_t a=(uint64_t(rng())<<32)|rng();
        nse::Model m{};
        for(auto& row:m.w)for(auto& w:row)w=int16_t(int(rng()%65536)-32768);
        for(uint32_t i=0;i<n;++i)input[i]=uint8_t(nse::coordinate_predict(m,a+i)^((rng()%4==0)?(1+rng()%255):0));
        round(m,n,a);
    }
    std::cout<<"coordinate: trained address ramp, all residual modes and 128 randomized model/page round trips PASS\n";
}
void test_subset(){
    nse::SubsetSearch::Costs costs{};costs[0]=50;costs[1]=30;
    nse::SubsetSearch s(2,costs);
    nse::SubsetSearch::Costs scores{};scores[0]=100;scores[1]=0;
    s.add_page(4096,scores);
    check(s.best_mask()==2&&s.cost(2)==30,"zero residual model selection");
    check(s.best_mask(1)==1&&s.cost(1)==150,"entropy-only restriction");
    check(s.best_mask(0)==0,"raw-only restriction");
}
struct Temp{
    fs::path p=fs::temp_directory_path()/("nse-memory-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp(){fs::create_directory(p);}~Temp(){std::error_code ec;fs::remove_all(p,ec);}
};
void save(const fs::path& p,const B& b){std::ofstream f(p,std::ios::binary);if(!b.empty())f.write(reinterpret_cast<const char*>(b.data()),b.size());check(bool(f),"save");}
B load(const fs::path& p){std::ifstream f(p,std::ios::binary);check(bool(f),"load");return B(std::istreambuf_iterator<char>(f),{});}
B range(nse::ArchiveReader& r,uint64_t off,uint64_t n){std::ostringstream o;r.write_range(o,off,n);auto s=o.str();return B(s.begin(),s.end());}
uint32_t u32(const B& b,size_t p){uint32_t v=0;for(int i=0;i<4;++i)v|=uint32_t(b.at(p+i))<<(8*i);return v;}
void p32(B& b,size_t p,uint32_t v){for(int i=0;i<4;++i)b.at(p+i)=uint8_t(v>>(8*i));}
void test_archives(){
    Temp t;std::mt19937 rng(876);
    const char* names[]={"empty","zeros","address-ramp","sparse-edits","mixed","random"};
    for(uint32_t kind=0;kind<6;++kind){
        B data(kind==0?0:kind==3?4096*16+17:4096*16);
        for(size_t i=0;i<data.size();++i){
            data[i]=uint8_t(kind==5?rng():kind==1?0:kind==4&&i>=data.size()/2?rng():i);
            if(kind==3&&i%997==0)data[i]^=0xa5;
        }
        auto path=[&](const char* s){return t.p/(std::to_string(kind)+s);};
        auto in=path("in"),base=path("base"),prior=path("arch"),out=path("mem"),again=path("again"),limited=path("limit"),bad=path("bad");
        save(in,data);auto b=nse::pack(in,base,4);
        auto a=nse::pack_arch(in,prior,4,4);
        auto m=nse::pack_memory(in,out,8,4);
        check(m.baseline_archive_bytes==b.archive_bytes,"baseline accounting");
        // At eight candidates the entropy prefix is exactly pack-arch's four candidates.
        check(m.entropy_alternative_bytes==a.archive.archive_bytes,"same-bank entropy fallback");
        check(m.archive.archive_bytes<=m.entropy_alternative_bytes&&m.archive.archive_bytes<=b.archive_bytes,"memory objective guarantee");
        check(m.archive.archive_bytes==48+m.archive.model_bank_bytes+12*m.archive.pages+m.archive.payload_bytes,"wire accounting");
        check(m.selected_archive_bytes==m.archive.archive_bytes&&m.charged_score_bytes==data.size()*m.candidates,"report accounting");
        nse::ArchiveReader r(out),old(base),entropy(prior);r.verify();old.verify();entropy.verify();
        check(range(r,0,data.size())==data&&range(old,0,data.size())==data&&range(entropy,0,data.size())==data,"full restore");
        check(r.info().coordinate_pages==m.archive.coordinate_pages&&r.info().zero_residual_pages==m.archive.zero_residual_pages,"reader coordinate counts");
        if(data.size()>4096)check(range(r,4095,3)==B(data.begin()+4095,data.begin()+4098),"partial restore");
        if(kind==1||kind==2)check(m.archive.format_version==4&&m.archive.zero_residual_pages==m.archive.pages&&m.archive.payload_bytes==0,"exact coordinate memory");
        if(kind==3)check(m.archive.format_version==4&&m.archive.coordinate_pages>0&&m.archive.payload_bytes>0,"residual memory");
        if(kind==0||kind==5)check(m.archive.format_version==2&&m.archive.model_count==0,"raw fallback");
        nse::pack_memory(in,again,8,4);check(load(again)==load(out),"deterministic archive");
        auto l=nse::pack_memory(in,limited,8,4,data.size());check(l.candidates==(data.empty()?0u:1u),"one candidate budget");
        if(!data.empty()){reject([&]{nse::pack_memory(in,bad,8,4,data.size()-1);});check(!fs::exists(bad),"budget rejection");}
        auto wire=load(out);
        if(m.archive.format_version==4){
            auto altered=wire;altered[48]=7;
            p32(altered,36,nse::crc32(altered.data()+48,u32(altered,32)));p32(altered,44,nse::crc32(altered.data(),44));
            save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});
            const size_t dir=48+u32(wire,32);
            altered=wire;altered[dir+8]^=1;
            p32(altered,40,nse::crc32(altered.data()+dir,uint32_t(12*m.archive.pages)));p32(altered,44,nse::crc32(altered.data(),44));
            save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);rr.verify();});
            if(m.archive.payload_bytes){altered=wire;altered.back()^=1;save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);rr.verify();});}
        }
        if(!data.empty()){auto altered=wire;altered.pop_back();save(bad,altered);reject([&]{nse::ArchiveReader rr(bad);});}
        std::cout<<"MEM_SIZE case="<<names[kind]<<" input="<<data.size()<<" v1="<<b.archive_bytes
                 <<" entropy="<<m.entropy_alternative_bytes<<" memory="<<m.archive.archive_bytes
                 <<" wire="<<m.archive.format_version<<" model_bytes="<<m.archive.model_bank_bytes
                 <<" payload="<<m.archive.payload_bytes<<" coordinate_pages="<<m.archive.coordinate_pages
                 <<" zero_residual_pages="<<m.archive.zero_residual_pages<<'\n';
    }
}
int main(){try{test_coordinate();test_subset();test_archives();std::cout<<"memory PASS\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
