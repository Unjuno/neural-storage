#include "nse/archive.h"
#include "nse/directory.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
void check(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
template<class F> void reject(F f,const char* message) {
    bool failed=false;
    try { f(); } catch(const std::exception&) { failed=true; }
    check(failed,message);
}
struct Temp {
    fs::path path=fs::temp_directory_path()/("nse-index-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() { check(fs::create_directory(path),"temporary directory"); }
    ~Temp() { std::error_code error; fs::remove_all(path,error); }
};
void save(const fs::path& path,const Bytes& bytes) {
    std::ofstream out(path,std::ios::binary);
    if(!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
    check(bool(out),"save fixture");
}
Bytes load(const fs::path& path) {
    std::ifstream in(path,std::ios::binary); check(bool(in),"load fixture");
    return Bytes(std::istreambuf_iterator<char>(in),{});
}
uint64_t get(const Bytes& bytes,size_t offset,size_t count) {
    uint64_t value=0;
    for(size_t i=0;i<count;++i) value|=uint64_t(bytes.at(offset+i))<<(8*i);
    return value;
}
void put(Bytes& bytes,size_t offset,uint64_t value,size_t count) {
    for(size_t i=0;i<count;++i) bytes.at(offset+i)=uint8_t(value>>(8*i));
}
void refresh_header(Bytes& bytes) {
    put(bytes,44,nse::crc32(bytes.data(),44),4);
    put(bytes,60,nse::crc32(bytes.data(),60),4);
}
void refresh_directory(Bytes& bytes) {
    const size_t offset=64+size_t(get(bytes,32,4));
    const uint32_t size=uint32_t(get(bytes,48,8));
    check(offset<=bytes.size()&&size<=bytes.size()-offset,"fixture directory bounds");
    put(bytes,40,nse::crc32(bytes.data()+offset,size),4);
    refresh_header(bytes);
}
Bytes range(nse::ArchiveReader& reader,uint64_t offset,uint64_t length) {
    std::ostringstream out; reader.write_range(out,offset,length);
    auto text=out.str(); return Bytes(text.begin(),text.end());
}
void reject_archive(const fs::path& path,const Bytes& bytes,const char* message) {
    save(path,bytes); reject([&] { nse::ArchiveReader reader(path); },message);
}

// Build a literal-column raw v5 archive independently of the new encoder.
Bytes raw_fixture(const Bytes& plain) {
    const uint64_t pages=plain.size()/4096+(plain.size()%4096!=0);
    Bytes bytes(64+size_t(pages)*7,0);
    const uint8_t magic[]={'N','S','E','5','\r','\n',0x1a,'\n'};
    std::copy(std::begin(magic),std::end(magic),bytes.begin());
    put(bytes,8,5,4); put(bytes,12,4096,4);
    put(bytes,16,plain.size(),8); put(bytes,24,pages,8);
    put(bytes,36,nse::crc32(nullptr,0),4);
    put(bytes,48,pages*7,8); put(bytes,56,0,4);
    for(uint64_t page=0;page<pages;++page) {
        const size_t offset=size_t(page)*4096;
        const uint32_t length=uint32_t(std::min<size_t>(4096,plain.size()-offset));
        put(bytes,64+size_t(page)*3,length,2);
        put(bytes,64+size_t(pages)*3+size_t(page)*4,nse::crc32(plain.data()+offset,length),4);
    }
    refresh_directory(bytes);
    bytes.insert(bytes.end(),plain.begin(),plain.end());
    return bytes;
}

void test_independent_fixture() {
    Temp temp; const auto good=temp.path/"literal",bad=temp.path/"bad";
    Bytes plain(4099);
    for(size_t i=0;i<plain.size();++i) plain[i]=uint8_t(i*29+7);
    const auto fixture=raw_fixture(plain); save(good,fixture);
    nse::ArchiveReader reader(good); reader.verify();
    check(range(reader,0,plain.size())==plain,"independent literal fixture restore");
    check(range(reader,4095,4)==Bytes(plain.begin()+4095,plain.end()),"independent tail boundary read");
    check(reader.info().header_bytes==64&&reader.info().directory_bytes==14&&reader.info().directory_encoding==0,"independent fixture accounting");
    check(range(reader,plain.size(),0).empty(),"empty end range");
    reject([&] { range(reader,plain.size(),1); },"reject out-of-range read");

    auto altered=fixture; altered[60]^=1;
    reject_archive(bad,altered,"reject extension CRC");
    altered=fixture; altered[44]^=1;
    put(altered,60,nse::crc32(altered.data(),60),4);
    reject_archive(bad,altered,"reject base CRC even with valid extension CRC");
    altered=fixture; put(altered,48,UINT64_MAX,8); refresh_header(altered);
    reject_archive(bad,altered,"reject overflowing directory length");
    altered=fixture; put(altered,48,15,8); refresh_header(altered);
    reject_archive(bad,altered,"reject directory larger than seven bytes per page");
    altered=fixture; put(altered,56,4,4); refresh_header(altered);
    reject_archive(bad,altered,"reject unknown directory flags");
    altered=fixture; altered[64]^=1;
    reject_archive(bad,altered,"reject stored directory CRC");
    altered=fixture; altered[66]=1; refresh_directory(altered);
    reject_archive(bad,altered,"reject selector without model");
    altered=fixture; put(altered,67,4,2); refresh_directory(altered);
    reject_archive(bad,altered,"reject wrong raw tail length");
    altered=fixture; altered[70]^=1; refresh_directory(altered); save(bad,altered);
    { nse::ArchiveReader corrupt(bad); reject([&] { corrupt.verify(); },"verify stored page CRC despite repaired metadata CRC"); }
    altered=fixture; altered.back()^=1; save(bad,altered);
    { nse::ArchiveReader corrupt(bad); reject([&] { corrupt.verify(); },"reject corrupted raw payload"); }
    altered=fixture; altered.pop_back();
    reject_archive(bad,altered,"reject truncated tail payload");
    altered=fixture; altered.push_back(0);
    reject_archive(bad,altered,"reject trailing data");
    altered=fixture; altered.resize(63);
    reject_archive(bad,altered,"reject truncated extension");
    altered=fixture;
    const uint64_t too_many=nse::kMaxCompactPages+1;
    put(altered,16,too_many*4096,8); put(altered,24,too_many,8); refresh_header(altered);
    save(bad,altered);
    bool limited=false;
    try { nse::ArchiveReader excessive(bad); }
    catch(const std::runtime_error& error) { limited=std::string(error.what())=="v5 page limit exceeded"; }
    check(limited,"reject excessive expansion through the page-limit check");
    const auto empty_path=temp.path/"empty-v5";
    save(empty_path,raw_fixture(Bytes{}));
    nse::ArchiveReader empty(empty_path); empty.verify();
    check(empty.info().format_version==5&&empty.info().archive_bytes==64&&empty.info().pages==0&&
          empty.info().model_bank_bytes==0&&empty.info().directory_bytes==0&&range(empty,0,0).empty(),
          "independent empty v5 fixture");
    std::cout<<"index fixtures: independent v5 decode, tail ranges, metadata/payload corruption and expansion cap PASS\n";
}

void test_entropy_bank_conversion() {
    Temp temp; const auto input=temp.path/"input",legacy=temp.path/"memory",output=temp.path/"indexed";
    const Bytes plain(4096*16,0); save(input,plain);
    const auto old=nse::pack_memory(input,legacy,1,4);
    const auto result=nse::pack_index(input,output,1,4);
    const auto& info=result.archive;
    check(old.archive.model_count>0&&old.archive.format_version<=3,"entropy-only legacy bank selected");
    check(info.format_version==5&&info.model_count==old.archive.model_count,"entropy bank converted to v5");
    check(result.memory_alternative_bytes==old.archive.archive_bytes&&info.archive_bytes<old.archive.archive_bytes,
          "entropy conversion complete-size improvement");
    check(info.coordinate_pages==0&&info.zero_residual_pages==0&&info.neural_pages==16,"entropy pages retain their semantics");
    const auto wire=load(output),old_wire=load(legacy);
    check(wire.at(64)==0,"converted v5 bank stores entropy type zero");
    const size_t offset=size_t(info.header_bytes+info.model_bank_bytes+info.directory_bytes);
    const size_t old_offset=size_t(old.archive.header_bytes+old.archive.model_bank_bytes+old.archive.directory_bytes);
    check(Bytes(wire.begin()+offset,wire.end())==Bytes(old_wire.begin()+old_offset,old_wire.end()),
          "entropy conversion preserves payload bytes");
    nse::ArchiveReader reader(output); reader.verify();
    check(range(reader,0,plain.size())==plain,"typed entropy v5 full restore");
    std::cout<<"index entropy conversion: legacy_v="<<old.archive.format_version
             <<" memory="<<old.archive.archive_bytes<<" indexed="<<info.archive_bytes
             <<" model_bytes="<<info.model_bank_bytes<<" directory="<<info.directory_bytes<<" PASS\n";
}

void test_zero_residual_corruption(const fs::path& bad,const Bytes& wire) {
    check(get(wire,8,4)==5&&get(wire,56,4)==3,"zero fixture uses two RLE streams");
    const size_t dir=64+size_t(get(wire,32,4));
    check(get(wire,48,8)==9,"zero fixture has nine-byte directory");
    auto altered=wire; altered[dir]=0; refresh_directory(altered);
    reject_archive(bad,altered,"reject zero metadata run");
    altered=wire; altered[dir]=17; refresh_directory(altered);
    reject_archive(bad,altered,"reject metadata run beyond page count");
    altered=wire; altered[dir+4]=0; refresh_directory(altered);
    reject_archive(bad,altered,"reject zero CRC run");
    altered=wire; altered[dir+3]=8; refresh_directory(altered);
    reject_archive(bad,altered,"reject RLE selector beyond actual bank");
    altered=wire; altered[dir+5]^=1; refresh_directory(altered); save(bad,altered);
    { nse::ArchiveReader corrupt(bad); reject([&] { corrupt.verify(); },"zero residual page CRC still checked"); }
    altered=wire; altered[64]=7;
    put(altered,36,nse::crc32(altered.data()+64,uint32_t(get(altered,32,4))),4); refresh_header(altered);
    reject_archive(bad,altered,"reject invalid v5 model type");
}

void test_archive_selection() {
    Temp temp; std::mt19937 rng(876);
    const char* names[]={"empty","zeros","address-ramp","sparse-edits","mixed","random","tiny"};
    for(uint32_t kind=0;kind<7;++kind) {
        Bytes plain(kind==0?0:kind==6?17:kind==3?4096*16+17:4096*16);
        for(size_t i=0;i<plain.size();++i) {
            plain[i]=uint8_t(kind==5?rng():kind==1?0:kind==4&&i>=plain.size()/2?rng():kind==6?i*17:i);
            if(kind==3&&i%997==0) plain[i]^=0xa5;
        }
        auto path=[&](const char* suffix) { return temp.path/(std::to_string(kind)+suffix); };
        const auto input=path("input"),legacy=path("memory"),output=path("index"),bad=path("bad");
        save(input,plain);
        const auto old=nse::pack_memory(input,legacy,8,4);
        const auto result=nse::pack_index(input,output,8,4);
        const auto& info=result.archive;
        check(result.memory_alternative_bytes==old.archive.archive_bytes,"exact same-bank memory alternative");
        check(info.archive_bytes<=old.archive.archive_bytes,"whole-archive non-regression");
        check(result.selected_archive_bytes==info.archive_bytes,"selected byte objective");
        check(info.archive_bytes==info.header_bytes+info.model_bank_bytes+info.directory_bytes+info.payload_bytes,"complete wire accounting");
        check(result.selected_mask==old.selected_mask&&result.candidates==old.candidates,"unchanged model selection");
        check(result.charged_score_bytes==plain.size()*result.candidates,"score budget accounting");
        check(info.payload_bytes==old.archive.payload_bytes,"unchanged payload size");
        check(result.entropy_alternative_bytes==old.entropy_alternative_bytes&&result.baseline_archive_bytes==old.baseline_archive_bytes,"unchanged legacy alternatives");
        nse::ArchiveReader reader(output),old_reader(legacy); reader.verify(); old_reader.verify();
        check(range(reader,0,plain.size())==plain,"full indexed restore");
        const auto& parsed=reader.info();
        check(parsed.archive_bytes==info.archive_bytes&&parsed.header_bytes==info.header_bytes&&parsed.directory_bytes==info.directory_bytes&&parsed.directory_encoding==info.directory_encoding,"reader/writer layout agreement");
        check(parsed.coordinate_pages==info.coordinate_pages&&parsed.zero_residual_pages==info.zero_residual_pages,"reader/writer coordinate counts");
        if(plain.size()>4096) check(range(reader,4095,3)==Bytes(plain.begin()+4095,plain.begin()+4098),"cross-page indexed read");
        if(!plain.empty()) check(range(reader,plain.size()-1,1)==Bytes(plain.end()-1,plain.end()),"last-byte indexed read");
        const auto wire=load(output),old_wire=load(legacy);
        check(wire.size()==info.archive_bytes,"physical archive size");
        const size_t offset=size_t(info.header_bytes+info.model_bank_bytes+info.directory_bytes);
        const size_t old_offset=size_t(old.archive.header_bytes+old.archive.model_bank_bytes+old.archive.directory_bytes);
        check(Bytes(wire.begin()+offset,wire.end())==Bytes(old_wire.begin()+old_offset,old_wire.end()),"identical legacy and indexed payload bytes");
        if(kind==0||kind==6) {
            check(info.format_version!=5&&wire==old_wire,"empty/tiny exact legacy fallback");
        } else {
            check(info.format_version==5&&info.archive_bytes<old.archive.archive_bytes,"strict v5 size improvement");
            check(info.header_bytes==64&&info.directory_bytes<=7*info.pages,"compact directory bounds");
        }
        if(kind==1||kind==2) {
            check(old.archive.archive_bytes==278&&info.archive_bytes==111,"known zero-residual total bytes");
            check(info.directory_bytes==9&&info.payload_bytes==0&&info.zero_residual_pages==16,"zero-residual directory compression");
        }
        if(kind==1) {
            const auto again=path("again"); nse::pack_index(input,again,8,4);
            check(load(again)==wire,"deterministic v5 bytes");
            test_zero_residual_corruption(bad,wire);
        }
        if(kind==6) {
            const auto limited=path("limited"),budget_bad=path("budget-bad");
            const auto limited_result=nse::pack_index(input,limited,8,4,plain.size());
            check(limited_result.candidates==1&&limited_result.charged_score_bytes==plain.size(),"one-candidate budget");
            reject([&] { nse::pack_index(input,budget_bad,8,4,plain.size()-1); },"reject insufficient score budget");
            check(!fs::exists(budget_bad),"rejected budget leaves no output");
            reject([&] { nse::pack_index(input,output,8,4); },"refuse existing index output");
            check(load(output)==wire,"existing output preserved");
        }
        std::cout<<"INDEX_SIZE case="<<names[kind]<<" input="<<plain.size()
                 <<" memory="<<old.archive.archive_bytes<<" indexed="<<info.archive_bytes
                 <<" wire="<<info.format_version<<" header="<<info.header_bytes
                 <<" model_bytes="<<info.model_bank_bytes<<" directory="<<info.directory_bytes
                 <<" flags="<<info.directory_encoding<<" payload="<<info.payload_bytes<<'\n';
    }
}
}

int main() {
    try { test_independent_fixture(); test_entropy_bank_conversion(); test_archive_selection(); std::cout<<"index archives PASS\n"; return 0; }
    catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
