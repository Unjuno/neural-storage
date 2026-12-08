#include "nse/directory.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
using B=std::vector<uint8_t>;
using Entries=std::vector<nse::PageMeta>;
void check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
template<class F>void reject(F f){
    bool rejected=false;
    try{f();}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"expected malformed directory rejection");
}
bool same(const Entries& a,const Entries& b){
    if(a.size()!=b.size())return false;
    for(size_t i=0;i<a.size();++i)
        if(a[i].size!=b[i].size||a[i].mode!=b[i].mode||a[i].crc!=b[i].crc)return false;
    return true;
}
nse::CompactDirectory round(const Entries& entries){
    auto encoded=nse::encode_directory(entries);
    const auto decoded=nse::decode_directory(encoded.bytes.data(),encoded.bytes.size(),entries.size(),encoded.flags);
    check(same(decoded,entries),"directory round trip");
    check(encoded.bytes.size()<=7*entries.size(),"literal size upper bound");
    const auto again=nse::encode_directory(decoded);
    check(again.flags==encoded.flags&&again.bytes==encoded.bytes,"deterministic directory serialization");
    return encoded;
}
void fixture(const Entries& entries,uint32_t flags,const B& expected){
    const auto encoded=round(entries);
    check(encoded.flags==flags&&encoded.bytes==expected,"independent directory wire fixture");
    check(same(nse::decode_directory(expected.data(),expected.size(),entries.size(),flags),entries),"fixture decode");
}
void fixtures(){
    fixture({},0,{});
    fixture({{4096,8,0x78563412u}},0,{0,16,8,0x12,0x34,0x56,0x78});
    fixture({{17,2,1},{17,2,2},{17,2,3}},1,
            {3,17,0,2,1,0,0,0,2,0,0,0,3,0,0,0});
    fixture({{1,0,0x04030201},{2,1,0x04030201},{3,8,0x04030201}},2,
            {1,0,0,2,0,1,3,0,8,3,1,2,3,4});
    fixture(Entries(3,{17,2,0x04030201}),3,{3,17,0,2,3,1,2,3,4});
    Entries mixed(11);
    for(size_t i=0;i<mixed.size();++i)mixed[i]={i<5?10u:20u,i<5?1u:2u,i<8?0x04030201u:0x08070605u};
    fixture(mixed,3,{5,10,0,1,6,20,0,2,8,1,2,3,4,3,5,6,7,8});
    // Three metadata runs cost 12 bytes, equal to four literal descriptors.
    auto meta_tie=round({{1,0,9},{1,0,9},{2,0,9},{3,0,9}});
    check(meta_tie.flags==2,"metadata cost tie retains literal");
    // Four CRC runs cost 20 bytes, equal to five literal CRC values.
    auto crc_tie=round({{1,0,1},{1,0,1},{1,0,2},{1,0,3},{1,0,4}});
    check(crc_tie.flags==1,"CRC cost tie retains literal");
    for(uint32_t n:{127u,128u,16383u,16384u}){
        const B count=n==127?B{127}:n==128?B{128,1}:n==16383?B{255,127}:B{128,128,1};
        B expected=count;expected.insert(expected.end(),{0,16,8});
        expected.insert(expected.end(),count.begin(),count.end());
        expected.insert(expected.end(),{0x12,0x34,0x56,0x78});
        fixture(Entries(n,{4096,8,0x78563412}),3,expected);
    }
    const auto maximum=round(Entries(size_t(nse::kMaxCompactPages),{0,1,0}));
    check(maximum.flags==3&&maximum.bytes==B({128,128,64,0,0,1,128,128,64,0,0,0,0}),"maximum bounded run");
    std::cout<<"directory: all 4 column modes, independent bytes, run boundaries and maximum page count PASS\n";
}
void malformed(){
    auto bad=[](const B& bytes,uint64_t pages,uint32_t flags){
        reject([&]{nse::decode_directory(bytes.data(),bytes.size(),pages,flags);});
    };
    bad({},0,1);bad({},0,4);bad({0},0,0);bad({},1,0);
    reject([&]{nse::decode_directory(nullptr,7,1,0);});
    reject([&]{nse::decode_directory(nullptr,0,nse::kMaxCompactPages+1,0);});
    bad({0,16,9,1,2,3,4},1,0); // selector does not fit the codec range
    bad({1,16,0,1,2,3,4},1,0); // size 4097
    bad({0,16,8,1,2,3,4},1,4);
    reject([&]{nse::encode_directory({{4097,0,0}});});
    reject([&]{nse::encode_directory({{0,9,0}});});
    const B valid={16,17,0,2,16,1,2,3,4};
    for(size_t size=0;size<valid.size();++size)bad(B(valid.begin(),valid.begin()+size),16,3);
    B altered(valid.size()+1,0);std::copy(valid.begin(),valid.end(),altered.begin());bad(altered,16,3);
    altered=valid;altered[0]=0;bad(altered,16,3);
    altered=valid;altered[0]=17;bad(altered,16,3);
    altered=valid;altered[4]=0;bad(altered,16,3);
    altered=valid;altered[4]=17;bad(altered,16,3);
    altered=valid;altered[3]=9;bad(altered,16,3);
    altered=valid;altered[1]=1;altered[2]=16;bad(altered,16,3);
    auto prefix=[&](B first){first.insert(first.end(),valid.begin()+1,valid.end());bad(first,16,3);};
    prefix({0x90,0}); // 16 in a noncanonical two-byte representation
    prefix({0x80,0}); // noncanonical zero
    prefix({0xff,0xff,0xff,0xff,0x10}); // uint32 overflow
    prefix({0x80,0x80,0x80,0x80,0x80}); // missing termination
    prefix({0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,2});
    altered={16,17,0,2,0x90,0,1,2,3,4};bad(altered,16,3); // CRC run overlong
    // Adjacent equal runs must have been coalesced, even if total storage is smaller.
    bad({2,17,0,2,2,17,0,2,4,1,2,3,4},4,3);
    bad({4,17,0,2,2,1,2,3,4,2,1,2,3,4},4,3);
    // A flagged run stream must be strictly smaller than its literal stream.
    bad({2,1,0,0,1,2,0,0,1,3,0,0,4,9,0,0,0},4,3);
    bad({5,1,0,0,2,1,0,0,0,1,2,0,0,0,1,3,0,0,0,1,4,0,0,0},5,3);
    // The CRC stream must itself produce exactly the declared page count.
    bad({16,17,0,2,15,1,2,3,4},16,3);
    std::cout<<"directory: malformed counts, encodings, bounds, truncations and expansion limit PASS\n";
}
void randomized(){
    std::mt19937 rng(29031);
    for(unsigned trial=0;trial<500;++trial){
        Entries entries(rng()%513);
        for(size_t i=0;i<entries.size();++i){
            entries[i]={uint32_t(rng()%4097),uint32_t(rng()%9),uint32_t(rng())};
            if(i&&rng()%4){entries[i].size=entries[i-1].size;entries[i].mode=entries[i-1].mode;}
            if(i&&rng()%3)entries[i].crc=entries[i-1].crc;
        }
        round(entries);
    }
    std::cout<<"directory: 500 seeded randomized round trips PASS\n";
}
int main(){
    try{fixtures();malformed();randomized();std::cout<<"directory PASS\n";return 0;}
    catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
