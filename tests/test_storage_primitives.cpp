#include "compute_fixture.h"
#include "nse/storage_arena.h"
#include "nse/storage_image.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using compute_test::check;
template<class F> void rejects(F&& call,const char* message){
    bool rejected=false;
    try{call();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}
void put(std::vector<uint8_t>& image,size_t at,uint64_t value,unsigned width){
    for(unsigned i=0;i<width;++i)image.at(at+i)=uint8_t(value>>(8*i));
}
void reseal(std::vector<uint8_t>& image){
    // Independent original codec CRC routine, not storage_image_detail::crc.
    put(image,56,nse::crc32(image.data()+64,uint32_t(image.size()-64)),4);
    put(image,60,nse::crc32(image.data(),60),4);
}
std::vector<uint8_t> from_hex(const char* text){
    std::vector<uint8_t> bytes;
    const auto digit=[](char c){return c<='9'?c-'0':c-'a'+10;};
    while(*text){bytes.push_back(uint8_t(16*digit(text[0])+digit(text[1])));text+=2;}
    return bytes;
}
nse::PackedMatrix one_byte(){
    nse::PackedMatrix packed;packed.logical_bytes=1;packed.payload={128};
    packed.pages.push_back({0,1,0,0x3fba6cadu,0});return packed;
}
void same_matrix(const nse::PackedMatrix& a,const nse::PackedMatrix& b){
    check(a.logical_bytes==b.logical_bytes&&a.payload==b.payload&&a.types==b.types&&
          a.pages.size()==b.pages.size()&&a.models.size()==b.models.size(),"packed image array identity");
    for(size_t i=0;i<a.pages.size();++i){
        const auto& x=a.pages[i];const auto& y=b.pages[i];
        check(x.offset==y.offset&&x.size==y.size&&x.selector==y.selector&&x.crc==y.crc&&x.reserved==y.reserved,
              "packed image descriptor identity");
    }
    for(size_t i=0;i<a.models.size();++i)for(uint32_t bit=0;bit<8;++bit)for(uint32_t f=0;f<25;++f)
        check(a.models[i].w[bit][f]==b.models[i].w[bit][f],"packed image signed weight identity");
}

void image_round_trips(){
    // This literal was constructed using Python struct's explicit little-
    // endian fields and zlib.crc32, independently of the C++ image encoder.
    const auto expected=from_hex(
        "4e5345494d473100010000004000000001000000010000000100000000000000"
        "01000000000000000100000000000000000000000000000035335760cee0af3d"
        "00000000000000000100000000000000ad6cba3f0000000080");
    const auto encoded=nse::encode_packed_image(one_byte(),1,1);
    check(encoded==expected&&encoded.size()==89,"independent packed image wire fixture");
    const auto golden=nse::decode_packed_image(expected);
    check(golden.rows==1&&golden.cols==1&&golden.payload_offset==88,"golden image shape/payload offset");
    same_matrix(golden.packed,one_byte());

    for(auto fixture:{compute_test::mixed(),compute_test::weight_only()}){
        auto image=nse::encode_packed_image(fixture.packed,fixture.rows,fixture.cols);
        auto decoded=nse::decode_packed_image(image,fixture.plain.size());
        same_matrix(decoded.packed,fixture.packed);
        check(decoded.rows==fixture.rows&&decoded.cols==fixture.cols,"image shape identity");
        check(decoded.payload_offset==64+401*fixture.packed.models.size()+24*fixture.packed.pages.size(),
              "image payload offset is explicit metadata length");
        check(std::equal(decoded.packed.payload.begin(),decoded.packed.payload.end(),image.begin()+decoded.payload_offset),
              "serialized payload is contiguous exact bytes");
        check(nse::encode_packed_image(decoded.packed,decoded.rows,decoded.cols)==image,"canonical image re-encoding");
        std::vector<int64_t> output(fixture.rows);std::vector<uint8_t> status(fixture.rows);
        check(nse::matvec_packed_cpu(decoded.packed.view(),fixture.x.data(),fixture.rows,fixture.cols,
                                    output.data(),status.data())&&output==compute_test::dense_oracle(fixture),
              "decoded image exact mixed-codec matvec");
        rejects([&]{nse::decode_packed_image(image,fixture.plain.size()-1);},"logical image limit enforced");
    }

    auto extremes=one_byte();extremes.models.resize(1);extremes.types={nse::kCoordinateModel};
    for(uint32_t b=0;b<8;++b)for(uint32_t f=0;f<25;++f)
        extremes.models[0].w[b][f]=(b+f)%2?int16_t(-32768):int16_t(32767);
    auto decoded=nse::decode_packed_image(nse::encode_packed_image(extremes,1,1));
    same_matrix(decoded.packed,extremes);
    std::cout<<"image: independent 89-byte wire fixture, all codecs, zero payload, INT16 extrema PASS\n";
}

void image_rejections(){
    const auto golden=nse::encode_packed_image(one_byte(),1,1);
    for(size_t length=0;length<golden.size();++length){
        const std::vector<uint8_t> cut(golden.begin(),golden.begin()+length);
        rejects([&]{nse::decode_packed_image(cut);},"truncated image accepted");
    }
    for(size_t i=0;i<golden.size();++i){
        auto bad=golden;bad[i]^=1;
        rejects([&]{nse::decode_packed_image(bad);},"single-byte corruption accepted");
    }
    auto bad=golden;bad.push_back(0);rejects([&]{nse::decode_packed_image(bad);},"trailing image bytes accepted");
    const auto header_failure=[&](size_t at,uint64_t value,unsigned width){
        auto wrong=golden;put(wrong,at,value,width);reseal(wrong);
        rejects([&]{nse::decode_packed_image(wrong);},"canonical header violation accepted");
    };
    header_failure(8,2,4);header_failure(12,63,4);header_failure(16,0,4);
    header_failure(20,2,4);header_failure(24,2,8);header_failure(32,2,8);
    header_failure(40,2,8);header_failure(48,9,4);header_failure(52,1,4);
    bad=golden;put(bad,16,UINT32_MAX,4);put(bad,20,UINT32_MAX,4);
    const uint64_t huge=uint64_t(UINT32_MAX)*UINT32_MAX;
    put(bad,24,huge,8);put(bad,32,huge/4096+(huge%4096!=0),8);put(bad,40,0,8);reseal(bad);
    rejects([&]{nse::decode_packed_image(bad);},"oversized dimensions bypassed default allocation limit");
    rejects([&]{nse::decode_packed_image(bad,UINT64_MAX);},"false enormous directory length accepted");

    const auto fixture=compute_test::mixed();
    const auto image=nse::encode_packed_image(fixture.packed,fixture.rows,fixture.cols);
    const size_t directory=64+fixture.packed.models.size()*401;
    const auto body_failure=[&](size_t at,uint64_t value,unsigned width){
        auto wrong=image;put(wrong,at,value,width);reseal(wrong);
        rejects([&]{nse::decode_packed_image(wrong);},"corrupt page/model with valid outer CRC accepted");
    };
    body_failure(64,99,1);
    body_failure(directory,1,8);body_failure(directory+8,4097,4);
    body_failure(directory+12,3,4);body_failure(directory+20,1,4);
    body_failure(directory+16,uint64_t(fixture.packed.pages[0].crc^1),4);
    const size_t payload=directory+fixture.packed.pages.size()*24;
    body_failure(payload,image[payload]^1,1);
    const size_t list=payload+size_t(fixture.packed.pages[3].offset);
    body_failure(list,99,1);body_failure(list+3,0,1);

    auto native=fixture.packed;native.pages[0].crc^=1;
    rejects([&]{nse::encode_packed_image(native,fixture.rows,fixture.cols);},"encoder accepted bad plaintext CRC");
    native=fixture.packed;native.types[0]=99;
    rejects([&]{nse::encode_packed_image(native,fixture.rows,fixture.cols);},"encoder accepted bad model type");
    rejects([&]{nse::encode_packed_image(fixture.packed,0,fixture.cols);},"encoder accepted zero shape");
    std::cout<<"image rejection: every golden truncation/byte flip, canonical metadata, residual and page CRC PASS\n";
}

void arena_edges(){
    nse::StorageArena arena(32);
    std::vector<uint8_t> bytes(8,7);
    const auto a=arena.allocate(bytes),b=arena.allocate(std::vector<uint8_t>(8,9));
    const auto* stable=arena.data(b);
    const auto c=arena.allocate(std::vector<uint8_t>(8,11)),d=arena.allocate(std::vector<uint8_t>(8,13));
    bytes[0]=99;check(arena.read(a)==std::vector<uint8_t>(8,7),"arena owns source bytes");
    arena.release(a);arena.release(c);
    rejects([&]{arena.allocate(std::vector<uint8_t>(16,1));},"fragmentation ignored");
    check(arena.used_bytes()==16&&arena.data(b)==stable&&*stable==9,"failed allocation preserves data and address");
    auto forged=b;++forged.token;rejects([&]{arena.read(forged);},"forged token accepted");
    forged=b;++forged.offset;rejects([&]{arena.data(forged);},"interior extent accepted");
    forged=b;--forged.length;rejects([&]{arena.release(forged);},"wrong extent length released");
    check(arena.used_bytes()==16,"failed release changed accounting");
    arena.release(b);
    const auto merged=arena.allocate(std::vector<uint8_t>(24,17));
    check(merged.offset==0&&merged.length==24,"release coalesces both neighbors");
    rejects([&]{arena.read(a);},"stale token aliases reused offset");
    rejects([&]{arena.release(b);},"double free accepted");
    arena.release(merged);arena.release(d);
    const auto full=arena.allocate(std::vector<uint8_t>(32,3));
    check(full.offset==0&&arena.used_bytes()==32,"full coalescing restores capacity");
    rejects([&]{arena.allocate(std::vector<uint8_t>(1));},"arena over-allocation accepted");
    rejects([&]{arena.allocate({});},"zero allocation accepted");
    nse::StorageArena foreign(32);const auto other=foreign.allocate(std::vector<uint8_t>(32,4));
    check(other.token!=full.token,"tokens are unique across arena instances");
    rejects([&]{foreign.read(full);},"foreign-arena extent accepted");
    arena.release(full);
    nse::StorageArena empty(0);check(empty.capacity()==0&&!empty.used_bytes(),"zero capacity arena state");
    rejects([&]{empty.allocate(std::vector<uint8_t>(1));},"zero capacity allocated bytes");
    std::cout<<"arena boundaries: coalescing, fragmentation, lifetime, foreign handles and fixed pointers PASS\n";
}

void arena_random(){
    constexpr size_t capacity=257;
    nse::StorageArena arena(capacity);
    struct Live {nse::StorageArena::Extent extent;std::vector<uint8_t> bytes;};
    std::vector<Live> live;std::array<bool,capacity> occupied{};
    std::mt19937 rng(714203);uint64_t used=0;
    for(unsigned step=0;step<2048;++step){
        if(!live.empty()&&rng()%3==0){
            const size_t pick=rng()%live.size();const auto e=live[pick].extent;
            arena.release(e);for(size_t i=size_t(e.offset);i<e.offset+e.length;++i)occupied[i]=false;
            used-=e.length;live.erase(live.begin()+pick);
            rejects([&]{arena.read(e);},"released random extent readable");
        }else{
            std::vector<uint8_t> data(1+rng()%41);for(auto& byte:data)byte=uint8_t(rng());
            size_t first=capacity;
            for(size_t i=0;i+data.size()<=capacity;++i){
                bool free=true;for(size_t j=0;j<data.size();++j)free=free&&!occupied[i+j];
                if(free){first=i;break;}
            }
            if(first==capacity)rejects([&]{arena.allocate(data);},"first-fit oracle predicts exhaustion");
            else{
                const auto e=arena.allocate(data);check(e.offset==first&&e.length==data.size(),"independent first-fit position");
                for(size_t i=first;i<first+data.size();++i)occupied[i]=true;
                used+=data.size();live.push_back({e,std::move(data)});
            }
        }
        check(arena.used_bytes()==used&&arena.capacity()==capacity,"random arena accounting");
        for(const auto& item:live)check(arena.read(item.extent)==item.bytes,"random allocation overlaps/corrupts live bytes");
    }
    for(const auto& item:live)arena.release(item.extent);
    check(!arena.used_bytes()&&arena.allocate(std::vector<uint8_t>(capacity)).offset==0,"random release leaves one full span");
    std::cout<<"arena oracle: 2048 seeded allocation/release steps, every live payload checked PASS\n";
}

void arena_backed_view(){
    const auto fixture=compute_test::mixed();
    const auto image=nse::encode_packed_image(fixture.packed,fixture.rows,fixture.cols);
    nse::StorageArena arena(image.size()*2);
    const auto lease=arena.allocate(image);
    auto decoded=nse::decode_packed_image(arena.read(lease));
    const uint64_t payload_bytes=decoded.packed.payload.size();
    std::vector<uint8_t>().swap(decoded.packed.payload);
    auto view=decoded.packed.view();
    view.payload=payload_bytes?arena.data(lease)+decoded.payload_offset:nullptr;
    view.payload_bytes=payload_bytes;
    const auto second=arena.allocate(image);
    std::vector<int64_t> y(fixture.rows);std::vector<uint8_t> status(fixture.rows);
    check(nse::matvec_packed_cpu(view,fixture.x.data(),fixture.rows,fixture.cols,y.data(),status.data())&&
          y==compute_test::dense_oracle(fixture),"arena payload with separate native metadata view");
    arena.release(second);arena.release(lease);
    std::cout<<"arena image view: native metadata plus pinned immutable serialized payload PASS\n";
}

void arena_best_fit_and_compaction(){
    using Policy=nse::StorageArena::AllocationPolicy;

    // 1. Edge cases: zero-capacity, empty, already-packed, overlapping self-move,
    // prefix pointer stability, and stale old-offset rejection after compaction.
    {
        nse::StorageArena zero(0,Policy::BestFit);
        check(zero.policy()==Policy::BestFit,"best-fit policy reported");
        const auto zstats=zero.stats();
        check(!zstats.capacity_bytes&&!zstats.free_bytes&&zstats.external_fragmentation_ratio()==0.0,
              "zero capacity stats");
        const auto zc=zero.compact();
        check(!zc.moved_chunks&&!zc.moved_bytes&&zc.relocations.empty(),"zero capacity compact no-op");
    }
    {
        nse::StorageArena arena(48,Policy::BestFit);
        check(arena.compact().moved_chunks==0,"empty arena compact no-op");
        std::vector<uint8_t> p0(8,0x11),p1(4,0x22),p2(20,0x33);
        for(size_t i=0;i<p2.size();++i)p2[i]=uint8_t(0x40+i);
        const auto e0=arena.allocate(p0); // [0,8)
        const auto e1=arena.allocate(p1); // [8,12)
        const auto e2=arena.allocate(p2); // [12,32)
        const auto* stable0=arena.data(e0);
        check(arena.compact().moved_chunks==0&&arena.data(e0)==stable0,"already-packed compact no-op");

        // Free e1 ([8,12)), creating a 4-byte hole before 20-byte e2 -> overlapping memmove!
        arena.release(e1);
        const auto before=arena.stats();
        check(before.free_bytes==20&&before.largest_free_extent==16&&before.free_chunk_count==2&&
              before.live_chunk_count==2&&std::fabs(before.external_fragmentation_ratio()-0.2)<1e-12,
              "pre-compaction fragmentation telemetry");
        rejects([&]{arena.allocate(std::vector<uint8_t>(20,0xaa));},"fragmented 20-byte allocation fails before compact");

        const auto res=arena.compact();
        check(res.moved_chunks==1&&res.moved_bytes==20&&res.reclaimed_free_chunks==1&&
              res.relocations.size()==1,"exact compaction telemetry");
        const auto& rel=res.relocations[0];
        check(rel.token==e2.token&&rel.old_offset==12&&rel.new_offset==8&&rel.length==20,
              "overlapping relocation descriptor");
        check(arena.data(e0)==stable0&&arena.read(e0)==p0,"unmoved prefix keeps pointer and bytes");
        rejects([&]{arena.read(e2);},"stale pre-compaction offset rejected");
        const nse::StorageArena::Extent e2_new{e2.token,rel.new_offset,e2.length};
        check(arena.read(e2_new)==p2,"overlapping memmove preserves exact bytes");
        const auto after=arena.stats();
        check(after.free_bytes==20&&after.largest_free_extent==20&&after.free_chunk_count==1&&
              after.external_fragmentation_ratio()==0.0,"post-compaction zero external fragmentation");

        const auto e3=arena.allocate(std::vector<uint8_t>(20,0xbb));
        check(e3.offset==28&&e3.length==20&&arena.used_bytes()==48,"full capacity usable after compact");
        check(arena.compact().moved_chunks==0,"full arena compact no-op");
        arena.release(e0);arena.release(e2_new);arena.release(e3);
        check(arena.used_bytes()==0&&arena.stats().largest_free_extent==48,"clean release after compaction");
    }

    // 2. Independent Best-Fit oracle over 2048 seeded variable-size steps.
    {
        constexpr size_t capacity=257;
        nse::StorageArena arena(capacity,Policy::BestFit);
        struct Live {nse::StorageArena::Extent extent;std::vector<uint8_t> bytes;};
        std::vector<Live> live;std::array<bool,capacity> occupied{};
        std::mt19937 rng(982451);uint64_t used=0;
        for(unsigned step=0;step<2048;++step){
            if(!live.empty()&&rng()%3==0){
                const size_t pick=rng()%live.size();const auto e=live[pick].extent;
                arena.release(e);for(size_t i=size_t(e.offset);i<e.offset+e.length;++i)occupied[i]=false;
                used-=e.length;live.erase(live.begin()+pick);
                rejects([&]{arena.read(e);},"released best-fit extent readable");
            }else{
                std::vector<uint8_t> data(1+rng()%41);for(auto& byte:data)byte=uint8_t(rng());
                // Independent best-fit scan over maximal contiguous free runs.
                size_t best_pos=capacity,best_len=capacity+1;
                size_t i=0;
                while(i<capacity){
                    if(occupied[i]){++i;continue;}
                    size_t j=i;while(j<capacity&&!occupied[j])++j;
                    const size_t run=j-i;
                    if(run>=data.size()&&run<best_len){best_pos=i;best_len=run;}
                    i=j;
                }
                if(best_pos==capacity)rejects([&]{arena.allocate(data);},"best-fit oracle predicts exhaustion");
                else{
                    const auto e=arena.allocate(data);
                    check(e.offset==best_pos&&e.length==data.size(),"independent best-fit position");
                    for(size_t k=best_pos;k<best_pos+data.size();++k)occupied[k]=true;
                    used+=data.size();live.push_back({e,std::move(data)});
                }
            }
            check(arena.used_bytes()==used,"best-fit arena accounting");
            for(const auto& item:live)check(arena.read(item.extent)==item.bytes,"best-fit payload integrity");
        }
        const auto c=arena.compact();
        for(const auto& rel:c.relocations){
            for(auto& item:live){
                if(item.extent.token==rel.token){item.extent.offset=rel.new_offset;break;}
            }
        }
        check(arena.stats().external_fragmentation_ratio()==0.0,"post-random compaction zero fragmentation");
        for(const auto& item:live)check(arena.read(item.extent)==item.bytes,"post-random compaction payload integrity");
        for(const auto& item:live)arena.release(item.extent);
        check(!arena.used_bytes()&&arena.stats().largest_free_extent==capacity,"best-fit final coalescing");
    }

    // 3. Paired variable-size compressed page churn evaluation:
    // Compare FirstFit vs BestFit vs BestFit + on-demand compact() on identical
    // seeded request trace (bimodal neural residual sizes 64..4096 B).
    {
        constexpr uint64_t kCap=64*1024; // 64 KiB arena
        struct RunSummary {
            uint64_t frag_failures=0;
            uint64_t compactions=0;
            uint64_t moved_bytes=0;
            double peak_frag=0.0;
        };
        const auto run_trace=[&](Policy policy,bool enable_compact)->RunSummary{
            nse::StorageArena arena(kCap,policy);
            struct Entry {nse::StorageArena::Extent ext;uint8_t tag;};
            std::vector<Entry> live;
            std::mt19937 rng(20261210);
            RunSummary s{};
            for(unsigned step=0;step<1500;++step){
                const double occ=double(arena.used_bytes())/double(kCap);
                if(!live.empty()&&(occ>0.82||(occ>0.55&&rng()%2==0))){
                    const size_t idx=rng()%live.size();
                    arena.release(live[idx].ext);
                    live.erase(live.begin()+idx);
                }else{
                    // Variable compressed page sizes: small neural residuals + medium + full raw pages.
                    const unsigned bucket=rng()%10;
                    const size_t sz=bucket<4?(64+(rng()%512)):(bucket<8?(512+(rng()%1536)):(2048+(rng()%2049)));
                    if(sz>arena.capacity()-arena.used_bytes())continue;
                    const uint8_t tag=uint8_t(step&255);
                    std::vector<uint8_t> payload(sz,tag);
                    try{
                        live.push_back({arena.allocate(payload),tag});
                    }catch(const std::runtime_error&){
                        if(enable_compact){
                            const auto c=arena.compact();
                            ++s.compactions;
                            s.moved_bytes+=c.moved_bytes;
                            for(const auto& rel:c.relocations){
                                for(auto& item:live){
                                    if(item.ext.token==rel.token){item.ext.offset=rel.new_offset;break;}
                                }
                            }
                            live.push_back({arena.allocate(payload),tag});
                        }else{
                            ++s.frag_failures;
                        }
                    }
                }
                const double frag=arena.stats().external_fragmentation_ratio();
                if(frag>s.peak_frag)s.peak_frag=frag;
            }
            for(const auto& item:live){
                const auto got=arena.read(item.ext);
                check(!got.empty()&&got.front()==item.tag&&got.back()==item.tag,"churn payload integrity");
            }
            return s;
        };
        const auto ff=run_trace(Policy::FirstFit,false);
        const auto bf=run_trace(Policy::BestFit,false);
        const auto bfc=run_trace(Policy::BestFit,true);
        check(bfc.frag_failures==0,"on-demand compaction eliminates all fragmentation OOMs");
        check(bf.frag_failures<=ff.frag_failures,"best-fit does not worsen fragmentation failures on churn trace");
        std::cout<<"arena defrag churn (64KiB, 1500 steps): "
                 <<"FirstFit fails="<<ff.frag_failures<<" peak_frag="<<ff.peak_frag
                 <<" | BestFit fails="<<bf.frag_failures<<" peak_frag="<<bf.peak_frag
                 <<" | BestFit+Compact fails="<<bfc.frag_failures<<" compactions="<<bfc.compactions
                 <<" moved_bytes="<<bfc.moved_bytes<<" PASS\n";
    }
}
}
int main(){
    try{image_round_trips();image_rejections();arena_edges();arena_random();arena_backed_view();
        arena_best_fit_and_compaction();
        std::cout<<"storage primitives PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<"storage primitives FAIL: "<<e.what()<<'\n';return 1;}
}
