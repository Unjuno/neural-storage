#include "nse/storage.h"
#include "nse/page_pool.h"
#include "compute_fixture.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <vector>

namespace {
using compute_test::check;
using nse::JobStatus;
using nse::StorageCapability;
using nse::StorageService;

template<class F> void rejects(F&& f,const char* message){
    bool rejected=false;
    try{f();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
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

void finish(const std::shared_ptr<nse::ComputeJob>& j){
    for(int i=0;i<3;++i)j->step();
    check(j->status()==JobStatus::Completed,"job did not complete");
}

struct TempDir {
    std::filesystem::path path;
    TempDir(){
        std::string pattern=(std::filesystem::temp_directory_path()/"nse-cow-test-XXXXXX").string();
        std::vector<char> p(pattern.begin(),pattern.end());p.push_back('\0');
        const char* r=::mkdtemp(p.data());
        if(!r)throw std::runtime_error("mkdtemp failed");
        path=r;
    }
    ~TempDir(){std::error_code ec;std::filesystem::remove_all(path,ec);}
};

void test_page_cow_and_dedup(){
    // 16 pages (64 KiB) of incompressible random data so each page is 4096 B raw.
    std::mt19937 rng(20261210);
    std::vector<uint8_t> data(65536);
    for(auto& b:data)b=uint8_t(rng());

    nse::StorageOptions opt;
    opt.arena_bytes=256*1024;
    opt.max_logical_bytes=128*1024;
    opt.enable_page_cow_dedup=true;
    opt.max_prepared_cache_bytes=256*1024;

    StorageService store(opt);
    auto cap=store.create_bytes(data,256,256,1);
    check(store.arena_used_bytes()==65536,"initial 16 unique raw pages must occupy 65536 B");
    check(store.unique_page_blocks()==16,"16 unique page blocks");
    check(store.dedup_saved_bytes()==0,"no duplicates yet");

    // Pin version 1 with a compute job, then modify ONLY 1 byte on page 0.
    std::vector<uint8_t> X(256*8);for(auto& b:X)b=uint8_t(rng());
    auto pinned=store.submit_gemm(cap,1,X,8);
    check(pinned->batch_cols()==8,"job batch_cols");

    std::vector<uint8_t> updated=data;
    updated[17]^=0xffu;
    auto cap2=store.write(cap,1,17,{updated[17]});
    // O(K_dirty) CoW proof: arena increases by ONLY 1 page (4096 B), NOT 16 pages (65536 B)!
    check(store.arena_used_bytes()==65536+4096,"page-granular CoW must only allocate 1 dirty page while old version is pinned");
    check(store.unique_page_blocks()==17,"15 shared + 1 old dirty + 1 new dirty = 17 unique blocks");
    check(store.read(cap2,1,0,updated.size())==updated,"CoW read mismatch");

    // Complete pinned job -> old dirty page released -> arena returns to 65536 B.
    finish(pinned);
    check(pinned->result()==gemm_oracle(data,256,256,X,8),"pinned GEMM result mismatch");
    check(store.arena_used_bytes()==65536,"releasing pinned version must free old dirty page");
    check(store.unique_page_blocks()==16,"16 unique blocks after pin release");

    // Cross-object compressed page deduplication: create an identical second object.
    auto clone=store.create_bytes(updated,256,256,2);
    check(store.arena_used_bytes()==65536,"identical second object must consume 0 additional arena bytes");
    check(store.unique_page_blocks()==16,"shared blocks across objects");
    check(store.dedup_saved_bytes()==65536,"exact 65536 B saved by cross-object dedup");

    // Modify 1 page of clone -> shares 15 pages, allocates 1 new page (4096 B).
    auto clone_bytes=updated;clone_bytes[8192]^=0x5au;
    clone=store.write(clone,2,8192,{clone_bytes[8192]});
    check(store.arena_used_bytes()==65536+4096,"partial cross-object dedup allocates only 1 unique page");
    check(store.dedup_saved_bytes()==15*4096,"15 shared pages saved");
    check(store.read(clone,2,0,clone_bytes.size())==clone_bytes,"clone read mismatch");
    check(store.read(cap2,1,0,updated.size())==updated,"original object unaffected by clone write");

    // Batched GEMM plan cache isolation across different batch_cols (K=4 vs K=8).
    std::vector<uint8_t> X4(256*4);for(auto& b:X4)b=uint8_t(rng());
    auto j8a=store.submit_gemm(cap2,1,X,8);finish(j8a);
    check(!j8a->reused_preparation()&&j8a->result()==gemm_oracle(updated,256,256,X,8),"cold K=8 GEMM");
    auto j8b=store.submit_gemm(cap2,1,X,8);finish(j8b);
    check(j8b->reused_preparation()&&j8b->result()==gemm_oracle(updated,256,256,X,8),"cached K=8 GEMM");
    auto j4=store.submit_gemm(cap2,1,X4,4);finish(j4);
    check(!j4->reused_preparation()&&j4->result()==gemm_oracle(updated,256,256,X4,4),"different K must not reuse K=8 plan");

    // Zero-residual coordinate object consumes 0 physical arena bytes in paged mode!
    std::vector<uint8_t> ramp(16384);
    for(size_t i=0;i<ramp.size();++i)ramp[i]=uint8_t(i);
    const uint64_t arena_before=store.arena_used_bytes();
    auto rcap=store.create_bytes(ramp,64,256,3);
    check(store.arena_used_bytes()==arena_before,"zero-residual coordinate pages must use 0 arena bytes");
    check(store.read(rcap,3,0,ramp.size())==ramp,"zero-residual ramp read mismatch");

    std::cout<<"page CoW & dedup: O(K_dirty) pinning, cross-object dedup, zero-residual 0 B, GEMM cache PASS\n";
}

void test_page_pool_oom_rollback(){
    // Verify that arena exhaustion inside PagePool::intern never corrupts
    // unique_page_blocks() or leaks arena bytes across failed create/write.
    std::mt19937 rng(9911);
    nse::StorageOptions opt;
    opt.arena_bytes=8192; // fits at most 2 incompressible 4 KiB pages
    opt.max_logical_bytes=16384;
    opt.enable_page_cow_dedup=true;

    StorageService store(opt);
    std::vector<uint8_t> one_page(4096);
    for(auto& b:one_page)b=uint8_t(rng());
    auto cap=store.create_bytes(one_page,16,256,1);
    check(store.arena_used_bytes()==4096&&store.unique_page_blocks()==1,"initial 1-page arena accounting");

    // Attempt to create a 2-page incompressible object (needs 8192 B; only 4096 B free).
    std::vector<uint8_t> two_pages(8192);
    for(auto& b:two_pages)b=uint8_t(rng());
    rejects([&]{(void)store.create_bytes(two_pages,32,256,2);},"arena overflow on create_bytes must throw");
    check(store.arena_used_bytes()==4096,"failed create_bytes must roll back partial page allocations");
    check(store.unique_page_blocks()==1,"failed PagePool::intern must not decrement unique_page_blocks");
    check(store.read(cap,1,0,one_page.size())==one_page,"existing object intact after OOM create");

    // Fill remaining 4096 B, pin cap, then attempt a write that requires a 3rd page -> OOM.
    std::vector<uint8_t> second_page(4096);
    for(auto& b:second_page)b=uint8_t(rng());
    auto cap2=store.create_bytes(second_page,16,256,2);
    check(store.arena_used_bytes()==8192&&store.unique_page_blocks()==2,"2-page full arena accounting");

    std::vector<uint8_t> x(256,1);
    auto pinned=store.submit(cap,1,x);
    rejects([&]{(void)store.write(cap,1,0,{uint8_t(one_page[0]^0xffu)});},"arena overflow on pinned write must throw");
    check(store.arena_used_bytes()==8192,"failed write must preserve arena usage");
    check(store.unique_page_blocks()==2,"failed write must preserve unique_page_blocks");
    check(store.read(cap,1,0,one_page.size())==one_page,"pinned object intact after OOM write");
    pinned->cancel();

    store.erase(cap,1);
    store.erase(cap2,2);
    check(store.arena_used_bytes()==0&&store.unique_page_blocks()==0,"clean zero state after OOM recovery");
    std::cout<<"page pool OOM rollback: exact unique_page_blocks and arena accounting PASS\n";
}

void test_page_pool_compaction_and_churn(){
    using Policy=nse::StorageArena::AllocationPolicy;

    // 1. Unit test: overlapping self-move, prefix pointer stability, live Block::extent
    // relocation, and 100% capacity usability after PagePool::compact().
    {
        auto arena=std::make_shared<nse::StorageArena>(96,Policy::BestFit);
        auto pool=std::make_shared<nse::PagePool>(arena,/*auto_compact=*/false);
        std::vector<uint8_t> p0(16),p1(8),p2(40),p3(40);
        for(size_t i=0;i<p0.size();++i)p0[i]=uint8_t(0x10+i);
        for(size_t i=0;i<p1.size();++i)p1[i]=uint8_t(0x20+i);
        for(size_t i=0;i<p2.size();++i)p2[i]=uint8_t(0x40+i);
        for(size_t i=0;i<p3.size();++i)p3[i]=uint8_t(0x80+i);

        auto b0=pool->intern(p0.data(),uint32_t(p0.size())); // [0,16)
        auto b1=pool->intern(p1.data(),uint32_t(p1.size())); // [16,24)
        auto b2=pool->intern(p2.data(),uint32_t(p2.size())); // [24,64)
        const uint8_t* stable0=b0->data();

        // Free b1 -> 8-byte hole at [16,24) + 32-byte tail at [64,96) => 40 B total free,
        // max contiguous = 32 B. Allocating 40 B must fail with auto_compact=false.
        b1.reset();
        check(pool->arena_stats().free_bytes==40&&pool->arena_stats().largest_free_extent==32,
              "pre-compact fragmentation state");
        check(pool->arena_stats().external_fragmentation_ratio()>0.19,"non-zero external fragmentation");
        rejects([&]{(void)pool->intern(p3.data(),uint32_t(p3.size()));},
                "fragmented intern must fail when auto_compact is false");

        // Compact via PagePool -> b2 slides from offset 24 to 16 (overlapping memmove!).
        const auto res=pool->compact();
        check(res.moved_chunks==1&&res.moved_bytes==40&&pool->compactions()==1,
              "exact PagePool compaction telemetry");
        check(pool->arena_stats().external_fragmentation_ratio()==0.0,"zero fragmentation after compact");
        check(b0->data()==stable0&&std::memcmp(b0->data(),p0.data(),p0.size())==0,
              "unmoved prefix retains pointer stability and exact bytes");
        check(b2->extent.offset==16&&std::memcmp(b2->data(),p2.data(),p2.size())==0,
              "relocated block updates extent.offset and preserves overlapping bytes");

        // Dedup lookup on moved block must still hit without allocating.
        auto b2_dup=pool->intern(p2.data(),uint32_t(p2.size()));
        check(b2_dup.get()==b2.get()&&pool->unique_blocks()==2,"dedup works seamlessly after compact");
        b2_dup.reset();

        // Now full 96 B capacity is usable.
        auto b3=pool->intern(p3.data(),uint32_t(p3.size()));
        check(b3->extent.offset==56&&pool->arena_used_bytes()==96,"full capacity usable after compact");
        check(std::memcmp(b3->data(),p3.data(),p3.size())==0,"new block payload intact");

        // Proactive threshold helper no-op when fragmentation is 0.
        check(pool->compact_if_fragmented(0.05).moved_chunks==0,"threshold compact no-op when unfragmented");

        b0.reset();b2.reset();b3.reset();
        check(pool->arena_used_bytes()==0&&pool->unique_blocks()==0,"clean zero state after compact release");
    }

    // 2. Paired 1,500-step bimodal compressed-page churn (Issue #10 H/T/D/C/U):
    // Arena capacity = 64 KiB (~1.15x peak live bytes under 85% occupancy target).
    {
        constexpr uint64_t kCap=64*1024;
        struct ChurnSummary {
            uint64_t frag_failures=0;
            uint64_t compactions=0;
            uint64_t moved_bytes=0;
            double peak_frag=0.0;
        };
        const auto run_churn=[&](bool enable_auto_compact)->ChurnSummary{
            auto arena=std::make_shared<nse::StorageArena>(kCap,Policy::BestFit);
            auto pool=std::make_shared<nse::PagePool>(arena,enable_auto_compact);
            struct Live { nse::PagePool::BlockPtr blk; std::vector<uint8_t> oracle; };
            std::vector<Live> live;
            std::mt19937 rng(20261211);
            ChurnSummary s{};
            for(unsigned step=0;step<1500;++step){
                const double occ=double(pool->arena_used_bytes())/double(kCap);
                if(!live.empty()&&(occ>0.85||(occ>0.60&&rng()%2==0))){
                    const size_t idx=rng()%live.size();
                    live.erase(live.begin()+idx);
                }else{
                    const unsigned bucket=rng()%10;
                    const uint32_t sz=bucket<4?(64u+(rng()%512u))
                                     :(bucket<8?(512u+(rng()%1536u)):(2048u+(rng()%2049u)));
                    if(uint64_t(sz)>kCap-pool->arena_used_bytes())continue;
                    std::vector<uint8_t> payload(sz);
                    const uint8_t tag=uint8_t((step*31u+7u)&255u);
                    for(uint32_t i=0;i<sz;++i)payload[i]=uint8_t(tag^uint8_t(i*13u));
                    try{
                        auto blk=pool->intern(payload.data(),sz);
                        live.push_back({std::move(blk),std::move(payload)});
                    }catch(const std::runtime_error&){
                        ++s.frag_failures;
                    }
                }
                const double frag=pool->arena_stats().external_fragmentation_ratio();
                if(frag>s.peak_frag)s.peak_frag=frag;
            }
            for(const auto& item:live){
                check(item.blk->size()==item.oracle.size()&&
                      std::memcmp(item.blk->data(),item.oracle.data(),item.oracle.size())==0,
                      "churn live block oracle mismatch");
            }
            if(enable_auto_compact){
                (void)pool->compact();
                check(pool->arena_stats().external_fragmentation_ratio()==0.0,
                      "post-churn compact must reach F = 0.0");
                for(const auto& item:live){
                    check(std::memcmp(item.blk->data(),item.oracle.data(),item.oracle.size())==0,
                          "post-churn compact oracle mismatch");
                }
            }
            s.compactions=pool->compactions();
            s.moved_bytes=pool->compacted_bytes();
            live.clear();
            check(pool->arena_used_bytes()==0&&pool->unique_blocks()==0,"churn leaked arena or pool blocks");
            return s;
        };

        const auto without_c=run_churn(false);
        const auto with_c=run_churn(true);
        check(with_c.frag_failures==0,"PagePool auto-compact must eliminate 100% of fragmentation OOMs");
        std::cout<<"page pool compaction churn (64KiB, 1500 steps): "
                 <<"no_compact fails="<<without_c.frag_failures<<" peak_F="<<without_c.peak_frag
                 <<" | auto_compact fails="<<with_c.frag_failures<<" compactions="<<with_c.compactions
                 <<" moved_B="<<with_c.moved_bytes<<" PASS\n";
    }
}

void test_storage_service_tight_arena_compaction(){
    // End-to-end StorageService test under tight arena with variable-size
    // compressed pages (kBlockLzModel, kCoordinateModel, kRaw), pinned GEMM
    // jobs, and repeated updates/erases that fragment the backing arena.
    std::mt19937 rng(20261212);
    nse::StorageOptions opt;
    opt.arena_bytes=32*1024;
    opt.max_logical_bytes=16*1024;
    opt.max_objects=8;
    opt.max_grants=4;
    opt.enable_page_cow_dedup=true;

    StorageService store(opt);
    struct Obj { StorageCapability cap; uint32_t rows,cols; std::vector<uint8_t> oracle; };
    std::vector<Obj> objs;

    // Create 4 objects of varying compressibility (2x 8 KiB structured/INT8 + 2x 4 KiB random).
    for(int i=0;i<4;++i){
        const uint32_t rows=(i<2)?32u:16u,cols=256u;
        std::vector<uint8_t> buf(size_t(rows)*cols);
        if(i==0){
            for(size_t k=0;k<buf.size();++k)buf[k]=uint8_t(int8_t(int(rng()%15u)-7));
        }else if(i==1){
            for(size_t k=0;k<buf.size();++k)buf[k]=(k%19==0)?uint8_t(rng()):0u;
        }else{
            for(auto& b:buf)b=uint8_t(rng());
        }
        auto cap=store.create_bytes(buf,rows,cols,1);
        objs.push_back({cap,rows,cols,std::move(buf)});
    }

    // Pin object 0 with a batched GEMM job (K=4), then churn writes & creates
    // to force variable-size compressed page fragmentation and auto-compaction.
    std::vector<uint8_t> X(256*4);for(auto& b:X)b=uint8_t(rng());
    const auto pinned_oracle=objs[0].oracle;
    auto pinned_job=store.submit_gemm(objs[0].cap,1,X,4);

    for(unsigned step=0;step<24;++step){
        const size_t idx=step%objs.size();
        const size_t off=rng()%(objs[idx].oracle.size()-64);
        std::vector<uint8_t> patch(64);
        for(auto& b:patch)b=uint8_t(rng());
        objs[idx].cap=store.write(objs[idx].cap,1,off,patch);
        std::copy(patch.begin(),patch.end(),objs[idx].oracle.begin()+off);
        check(store.read(objs[idx].cap,1,0,objs[idx].oracle.size())==objs[idx].oracle,
              "tight-arena write readback mismatch");
    }

    // Verify pinned old-version GEMM and latest-version GEMM both match dense oracle.
    finish(pinned_job);
    check(pinned_job->result()==gemm_oracle(pinned_oracle,objs[0].rows,objs[0].cols,X,4),
          "pinned GEMM mismatch after tight-arena churn");
    auto latest_job=store.submit_gemm(objs[0].cap,1,X,4);
    finish(latest_job);
    check(latest_job->result()==gemm_oracle(objs[0].oracle,objs[0].rows,objs[0].cols,X,4),
          "latest GEMM mismatch after tight-arena churn");

    for(const auto& o:objs)store.erase(o.cap,1);
    check(store.arena_used_bytes()==0&&store.unique_page_blocks()==0,
          "tight-arena StorageService leaked arena or page blocks");
    std::cout<<"storage service tight-arena compaction: pinned GEMM + 24 variable-size CoW churn steps PASS\n";
}

void test_hybrid_codec_and_persistence(){
    TempDir tmp;
    const auto jpath=tmp.path/"paged.journal";
    nse::StorageOptions opt;
    opt.arena_bytes=256*1024;opt.max_logical_bytes=128*1024;
    opt.enable_page_cow_dedup=true;

    std::mt19937 rng(871);
    std::vector<uint8_t> mixed(16384);
    for(size_t i=0;i<mixed.size();++i)mixed[i]=i<4096?uint8_t(rng()):uint8_t(i);
    uint64_t handle=0;
    {
        StorageService store(opt,jpath);
        auto cap=store.create_bytes(mixed,64,256,7);
        const auto info=store.info(cap,7);
        // Sampled coordinate model discovers ramp in pages 1..3: total image < 5000 B (vs 16544 B raw)!
        check(info.stored_bytes<5000,"hybrid coordinate selector must compress mixed object >70%");
        check(store.arena_used_bytes()==4096,"only raw page 0 occupies arena; 3 zero-residual pages use 0 B");
        check(store.read(cap,7,0,mixed.size())==mixed,"mixed hybrid read mismatch");
        cap=store.write(cap,7,5000,{0x7f,0x80});
        mixed[5000]=0x7f;mixed[5001]=0x80;
        handle=cap.handle;
    }
    // Reopen with BOTH paged mode and default v0.2 mode to verify 100% wire compatibility!
    {
        StorageService reopened_paged(opt,jpath);
        auto cap=reopened_paged.capability(handle,7);
        check(reopened_paged.read(cap,7,0,mixed.size())==mixed,"paged reopen mismatch");
    }
    {
        auto legacy_opt=opt;legacy_opt.enable_page_cow_dedup=false;
        StorageService reopened_legacy(legacy_opt,jpath);
        auto cap=reopened_legacy.capability(handle,7);
        check(reopened_legacy.read(cap,7,0,mixed.size())==mixed,"cross-mode v0.2 reopen mismatch");
    }
    // Optional entropy codec mode roundtrip
    {
        auto ent_opt=opt;ent_opt.enable_entropy_codec=true;
        StorageService store(ent_opt);
        std::vector<uint8_t> text(8192);
        const char* pat="GPU-native neural storage exact lossless verification line.\n";
        const size_t plen=std::char_traits<char>::length(pat);
        for(size_t i=0;i<text.size();++i)text[i]=uint8_t(pat[i%plen]);
        auto cap=store.create_bytes(text,32,256,1);
        check(store.info(cap,1).stored_bytes<text.size(),"entropy mode should compress repetitive text");
        check(store.read(cap,1,0,text.size())==text,"entropy mode read mismatch");
    }
    std::cout<<"hybrid codec & persistence: >70% mixed compression, cross-mode journal reopen, entropy mode PASS\n";
}

void test_seeded_paged_lifecycle(){
    uint64_t steps=0;
    for(uint32_t trace=0;trace<128;++trace){
        std::mt19937 rng(0x51a7u+trace);
        nse::StorageOptions opt;
        opt.arena_bytes=64*1024;opt.max_logical_bytes=16384;
        opt.max_objects=4;opt.max_grants=4;opt.enable_page_cow_dedup=true;
        StorageService store(opt);
        struct Obj { StorageCapability cap; uint32_t rows,cols; std::vector<uint8_t> plain; };
        std::map<uint64_t,Obj> live;
        for(uint32_t s=0;s<6;++s,++steps){
            const uint32_t op=live.empty()?0:(rng()%4);
            if(op==0&&live.size()<4){
                const uint32_t rows=16,cols=256;
                std::vector<uint8_t> buf(rows*cols);
                if(rng()&1)for(size_t i=0;i<buf.size();++i)buf[i]=uint8_t(i);
                else for(auto& b:buf)b=uint8_t(rng());
                auto cap=store.create_bytes(buf,rows,cols,1);
                live.emplace(cap.handle,Obj{cap,rows,cols,std::move(buf)});
            }else if(op==1){
                auto it=live.begin();std::advance(it,rng()%live.size());
                const size_t off=rng()%it->second.plain.size();
                const uint8_t val=uint8_t(rng());
                it->second.cap=store.write(it->second.cap,1,off,{val});
                it->second.plain[off]=val;
                check(store.read(it->second.cap,1,0,it->second.plain.size())==it->second.plain,"trace read");
            }else if(op==2){
                auto it=live.begin();std::advance(it,rng()%live.size());
                const uint32_t K=1+(rng()%4);
                std::vector<uint8_t> X(it->second.cols*K);for(auto& b:X)b=uint8_t(rng());
                auto job=store.submit_gemm(it->second.cap,1,X,K);finish(job);
                check(job->result()==gemm_oracle(it->second.plain,it->second.rows,it->second.cols,X,K),"trace gemm");
            }else{
                auto it=live.begin();std::advance(it,rng()%live.size());
                store.erase(it->second.cap,1);
                live.erase(it);
            }
        }
        for(const auto& kv:live)store.erase(kv.second.cap,1);
        check(store.arena_used_bytes()==0&&store.unique_page_blocks()==0,"arena/page_pool leaked blocks");
    }
    std::cout<<"paged lifecycle: 128 seeded traces ("<<steps<<" steps), zero leaks, exact GEMM PASS\n";
}
}

int main(){
    try{
        test_page_cow_and_dedup();
        test_page_pool_oom_rollback();
        test_page_pool_compaction_and_churn();
        test_storage_service_tight_arena_compaction();
        test_hybrid_codec_and_persistence();
        test_seeded_paged_lifecycle();
        std::cout<<"page cow dedup suite PASS\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"page cow dedup suite FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
