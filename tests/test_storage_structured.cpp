#include "nse/storage.h"
#include "nse/compressed_kv_cache.h"
#include "compute_fixture.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

namespace {
using compute_test::check;
using nse::JobStatus;
using nse::StorageCapability;
using nse::StorageOptions;
using nse::StorageService;
using nse::StructuredDispatchOptions;
using nse::StructuredRoute;

template<class F> void rejects(F&& f,const char* message){
    bool rejected=false;
    try{f();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}

StorageOptions make_options(uint64_t arena=4ull<<20,uint64_t logical=4ull<<20,
                            uint64_t cache=4ull<<20,uint32_t objects=16,uint32_t grants=8){
    StorageOptions out;
    out.arena_bytes=arena;out.max_logical_bytes=logical;
    out.max_objects=objects;out.max_grants=grants;
    out.max_prepared_cache_bytes=cache;
    return out;
}

std::vector<int64_t> gemm_oracle(const std::vector<uint8_t>& a,uint32_t rows,uint32_t cols,
                                 const std::vector<uint8_t>& x,uint32_t k_cols){
    check(a.size()==uint64_t(rows)*cols&&x.size()==uint64_t(cols)*k_cols,"gemm oracle shape");
    std::vector<int64_t> y(size_t(rows)*k_cols,0);
    for(uint32_t r=0;r<rows;++r){
        for(uint32_t c=0;c<cols;++c){
            const int av=int(a[size_t(r)*cols+c]);
            const int64_t ai=av<128?av:av-256;
            for(uint32_t k=0;k<k_cols;++k){
                const int bv=int(x[size_t(c)*k_cols+k]);
                const int64_t bi=bv<128?bv:bv-256;
                y[size_t(r)*k_cols+k]+=ai*bi;
            }
        }
    }
    return y;
}

std::vector<uint8_t> random_x(uint32_t cols,uint32_t k_cols,uint32_t seed){
    std::mt19937 rng(seed);
    std::vector<uint8_t> x(size_t(cols)*k_cols);
    for(auto& b:x)b=uint8_t(rng()&0xFFu);
    return x;
}

std::vector<uint8_t> make_sparse_matrix(uint32_t rows,uint32_t cols,uint32_t nnz,uint32_t seed){
    std::mt19937 rng(seed);
    std::vector<uint8_t> a(size_t(rows)*cols,0);
    for(uint32_t i=0;i<nnz;++i)a[rng()%(size_t(rows)*cols)]=uint8_t(1+(rng()%120));
    return a;
}

void complete_structured(const std::shared_ptr<nse::ComputeJob>& job,
                         const std::vector<int64_t>& expected,
                         uint32_t expected_k){
    check(job->is_structured()&&job->batch_cols()==expected_k,"structured job metadata mismatch");
    check(job->status()==JobStatus::Queued&&!job->terminal(),"new structured job must be queued");
    rejects([&]{(void)job->route();},"legacy route() must reject structured job");
    rejects([&]{(void)job->structured_route();},"structured_route exposed before prepare");
    rejects([&]{(void)job->result();},"result exposed before prepare");
    rejects([&]{(void)job->gemm_stats();},"gemm_stats exposed before completion");
    job->step();
    check(job->status()==JobStatus::Prepared,"structured prepare phase failed");
    (void)job->structured_route();
    rejects([&]{(void)job->result();},"result exposed after prepare");
    rejects([&]{(void)job->gemm_stats();},"gemm_stats exposed after prepare");
    job->step();
    check(job->status()==JobStatus::Computed,"structured compute phase failed");
    rejects([&]{(void)job->result();},"unpublished computed result exposed");
    rejects([&]{(void)job->gemm_stats();},"unpublished gemm_stats exposed");
    job->step();
    check(job->status()==JobStatus::Completed&&job->terminal(),"structured publish phase failed");
    check(job->result()==expected&&job->error().empty(),"structured GEMM output differs from oracle");
    const auto st=job->gemm_stats();
    check(st.dense_macs>0,"gemm_stats dense_macs must be positive");
    job->step();job->cancel();
    check(job->status()==JobStatus::Completed&&job->result()==expected,"terminal structured job mutated");
}

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory(){
        std::string pattern=(std::filesystem::temp_directory_path()/"nse-struct-store-XXXXXX").string();
        std::vector<char> name(pattern.begin(),pattern.end());name.push_back('\0');
        const auto res=::mkdtemp(name.data());
        if(!res)throw std::runtime_error("cannot create temp directory");
        path=res;
    }
    ~TemporaryDirectory(){std::error_code ignored;std::filesystem::remove_all(path,ignored);}
};

void test_all_six_routes_through_service(){
    StorageService store(make_options());

    // 1. SparseCSR: 98% zeros
    {
        const uint32_t R=64,C=64,K=8;
        auto a=make_sparse_matrix(R,C,60,101);
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,201);
        auto job=store.submit_gemm(cap,1,x,K);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::SparseCSR,"expected SparseCSR route");
        check(!job->reused_preparation(),"cold SparseCSR should not report reuse");
    }

    // 2. ExactLowRank: rank-2 integer matrix + tiny sparse residual
    {
        const uint32_t R=64,C=64,K=8;
        std::vector<int8_t> u(R*2),v(2*C);
        std::mt19937 rng(102);
        for(auto& e:u)e=int8_t(int(rng()%7)-3);
        for(auto& e:v)e=int8_t(int(rng()%7)-3);
        std::vector<uint8_t> a(R*C);
        for(uint32_t r=0;r<R;++r){
            for(uint32_t c=0;c<C;++c){
                int val=int(u[r*2])*int(v[c])+int(u[r*2+1])*int(v[C+c]);
                a[r*C+c]=uint8_t(int8_t(val));
            }
        }
        a[5*C+7]^=0x33u;
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,202);
        auto job=store.submit_gemm(cap,1,x,K);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank route");
    }

    // 3. BytePlane: realistic BF16 tensor (full-rank random mantissa + constant exponent)
    {
        const uint32_t R=64,C=64,K=8; // 32 BF16 elements per row
        std::vector<uint8_t> a(R*C,0);
        std::mt19937 rng(103);
        for(uint32_t r=0;r<R;++r){
            for(uint32_t e=0;e<C/2;++e){
                a[r*C+2*e]=uint8_t(1+(rng()%250)); // full-rank mantissa low byte
                a[r*C+2*e+1]=0x3Fu; // constant exponent high byte
            }
        }
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,203);
        auto job=store.submit_gemm(cap,1,x,K);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::BytePlane,"expected BytePlane route");
    }

    // 4. Dictionary: 4 unique dense rows repeated across 64 rows
    {
        const uint32_t R=64,C=64,K=4;
        std::mt19937 rng(104);
        std::vector<uint8_t> uniq(4*C);
        for(auto& b:uniq)b=uint8_t(rng()&0xFFu);
        std::vector<uint8_t> a(R*C);
        for(uint32_t r=0;r<R;++r){
            std::copy_n(uniq.data()+size_t(r%4)*C,C,a.data()+size_t(r)*C);
        }
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,204);
        StructuredDispatchOptions opt;
        opt.allow_lowrank=false;opt.allow_sparse=false;opt.allow_byte_plane=false;
        auto job=store.submit_gemm(cap,1,x,K,opt);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::Dictionary,"expected Dictionary route");
    }

    // 5. Direct: coordinate-encoded PackedMatrix with structured candidates disabled
    {
        const uint32_t R=64,C=64,K=2;
        std::vector<uint8_t> a(R*C);
        for(uint32_t i=0;i<R*C;++i)a[i]=uint8_t((i*3+7)&0xFFu);
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,205);
        StructuredDispatchOptions opt;
        opt.allow_lowrank=false;opt.allow_sparse=false;opt.allow_byte_plane=false;opt.allow_dictionary=false;
        auto job=store.submit_gemm(cap,1,x,K,opt);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::Direct||
              job->structured_route()==StructuredRoute::Dense,"expected Direct or Dense");
    }

    // 6. Dense fallback: incompressible random bytes
    {
        const uint32_t R=32,C=64,K=4;
        std::mt19937 rng(106);
        std::vector<uint8_t> a(R*C);
        for(auto& b:a)b=uint8_t(rng()&0xFFu);
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,206);
        auto job=store.submit_gemm(cap,1,x,K);
        complete_structured(job,gemm_oracle(a,R,C,x,K),K);
        check(job->structured_route()==StructuredRoute::Dense,"expected Dense fallback for random bytes");
    }
    std::cout<<"storage structured: all 6 routes exact GEMM parity PASS\n";
}

void test_cache_reuse_invalidation_and_cow(){
    auto cfg=make_options(4ull<<20,4ull<<20,2ull<<20);
    StorageService store(cfg);
    const uint32_t R=64,C=64;
    auto a=make_sparse_matrix(R,C,40,301);
    auto cap=store.create_bytes(a,R,C,1);

    // Cold admission
    auto x1=random_x(C,8,302);
    auto j1=store.submit_gemm(cap,1,x1,8);
    complete_structured(j1,gemm_oracle(a,R,C,x1,8),8);
    check(!j1->reused_preparation(),"first structured job cannot reuse");
    const uint64_t charge1=store.prepared_cache_charge();
    check(charge1>0&&charge1<=cfg.max_prepared_cache_bytes,"structured cache charge out of bounds");
    check(store.prepared_cache_entries()==1,"expected 1 cached plan after cold admission");

    // Hot cache hit with fresh X
    auto x2=random_x(C,8,303);
    auto j2=store.submit_gemm(cap,1,x2,8);
    complete_structured(j2,gemm_oracle(a,R,C,x2,8),8);
    check(j2->reused_preparation(),"same-version structured plan not reused");
    check(j2->structured_route()==StructuredRoute::SparseCSR,"cached route mismatch");

    // Pre-sized batch_cols allows smaller k_cols to hit the same plan
    StructuredDispatchOptions presized;
    presized.batch_cols=16;
    auto x_k4=random_x(C,4,304);
    auto j_pre1=store.submit_gemm(cap,1,x_k4,4,presized);
    complete_structured(j_pre1,gemm_oracle(a,R,C,x_k4,4),4);
    check(!j_pre1->reused_preparation(),"different batch_cols should miss cache");
    auto x_k16=random_x(C,16,305);
    auto j_pre2=store.submit_gemm(cap,1,x_k16,16,presized);
    complete_structured(j_pre2,gemm_oracle(a,R,C,x_k16,16),16);
    check(j_pre2->reused_preparation(),"pre-sized batch_cols=16 plan not reused for k_cols=16");

    // Failed tight-budget job must not bypass or destroy valid cache
    StructuredDispatchOptions tight;
    tight.max_working_bytes=1;
    auto j_fail=store.submit_gemm(cap,1,x_k16,16,tight);
    j_fail->step();
    check(j_fail->status()==JobStatus::Failed&&!j_fail->reused_preparation()&&!j_fail->error().empty(),
          "tight budget structured job did not fail");
    auto j_after_fail=store.submit_gemm(cap,1,x_k16,16,presized);
    complete_structured(j_after_fail,gemm_oracle(a,R,C,x_k16,16),16);
    check(j_after_fail->reused_preparation(),"failed job destroyed valid structured cache");

    // Multi-entry LRU: interleaving legacy submit() coexists with structured plans within budget
    auto x_vec=random_x(C,1,306);
    auto j_leg=store.submit(cap,1,x_vec);
    rejects([&]{(void)j_leg->structured_route();},"structured_route must reject legacy job");
    rejects([&]{(void)j_leg->gemm_stats();},"gemm_stats must reject legacy job");
    j_leg->step();j_leg->step();j_leg->step();
    check(j_leg->status()==JobStatus::Completed&&!j_leg->is_structured()&&j_leg->batch_cols()==1,
          "legacy job broken by structured integration");
    check(store.prepared_cache_charge()<=cfg.max_prepared_cache_bytes,"interleaved cache exceeded budget");
    check(store.prepared_cache_entries()>=2,"multi-entry LRU should retain both structured and legacy plans");
    auto j_rewarm=store.submit_gemm(cap,1,x_k16,16,presized);
    complete_structured(j_rewarm,gemm_oracle(a,R,C,x_k16,16),16);
    check(j_rewarm->reused_preparation(),"structured slot should remain cached alongside legacy plan under 2 MiB budget");

    // CoW: pin old version in queued job, dense-overwrite new version (>6.25% mutated -> full invalidation),
    // verify old finishes without polluting cache
    auto pinned=store.submit_gemm(cap,1,x_k16,16,presized);
    auto old_a=a;
    std::vector<uint8_t> patch(512,42);
    std::copy(patch.begin(),patch.end(),a.begin()+100);
    auto new_cap=store.write(cap,1,100,patch);
    check(!store.prepared_cache_charge()&&store.prepared_cache_entries()==0,"write did not invalidate structured cache");
    check(store.arena_used_bytes()>store.current_object_bytes(),"queued structured job did not pin old version");
    complete_structured(pinned,gemm_oracle(old_a,R,C,x_k16,16),16);
    check(!pinned->reused_preparation()&&!store.prepared_cache_charge(),
          "old-version structured job polluted cache");
    check(store.arena_used_bytes()==store.current_object_bytes(),"old extent leaked after structured job");

    // New version computes updated result
    auto j_new=store.submit_gemm(new_cap,1,x_k16,16,presized);
    complete_structured(j_new,gemm_oracle(a,R,C,x_k16,16),16);
    check(!j_new->reused_preparation()&&store.prepared_cache_charge()>0&&store.prepared_cache_entries()==1,
          "new version cache admission failed");

    // Disabled / tiny cache never retains
    auto no_cache_cfg=make_options(4ull<<20,4ull<<20,0);
    StorageService no_cache(no_cache_cfg);
    auto nc=no_cache.create_bytes(a,R,C,1);
    for(int i=0;i<2;++i){
        auto j=no_cache.submit_gemm(nc,1,x1,8);
        complete_structured(j,gemm_oracle(a,R,C,x1,8),8);
        check(!j->reused_preparation()&&!no_cache.prepared_cache_charge()&&no_cache.prepared_cache_entries()==0,
              "disabled cache retained structured plan");
    }
    std::cout<<"storage structured: cache reuse, pre-sized K, budget isolation, CoW pinning PASS\n";
}

void test_multi_entry_lru_eviction(){
    const uint32_t R=64,C=64,K=8;
    auto a=make_sparse_matrix(R,C,45,501);
    auto b=make_sparse_matrix(R,C,45,502);
    auto c=make_sparse_matrix(R,C,45,503);
    auto d=make_sparse_matrix(R,C,45,504);
    auto x=random_x(C,K,510);

    // 1. 4-object interleaved hot reuse under generous budget
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto ca=store.create_bytes(a,R,C,1);
        auto cb=store.create_bytes(b,R,C,1);
        auto cc=store.create_bytes(c,R,C,1);
        auto cd=store.create_bytes(d,R,C,1);
        const std::vector<StorageCapability> caps={ca,cb,cc,cd};
        const std::vector<std::vector<uint8_t>> mats={a,b,c,d};
        // Cold pass
        for(size_t i=0;i<4;++i){
            auto j=store.submit_gemm(caps[i],1,x,K);
            complete_structured(j,gemm_oracle(mats[i],R,C,x,K),K);
            check(!j->reused_preparation(),"cold layer unexpectedly reported hit");
        }
        check(store.prepared_cache_entries()==4,"expected 4 distinct layers cached simultaneously");
        // Interleaved hot pass: 3 rounds x 4 layers = 12/12 hits
        for(uint32_t round=0;round<3;++round){
            auto xr=random_x(C,K,600+round);
            for(size_t i=0;i<4;++i){
                auto j=store.submit_gemm(caps[i],1,xr,K);
                complete_structured(j,gemm_oracle(mats[i],R,C,xr,K),K);
                check(j->reused_preparation(),"interleaved 4-layer hot pass missed cache");
            }
        }
        check(store.prepared_cache_entries()==4,"entry count drifted during hot interleaved pass");
    }

    // 2. Exact 2-entry budget LRU eviction: admit A, B -> touch A -> admit C (evicts B) -> A & C hit, B misses
    {
        // First measure single-entry charge on A
        uint64_t single_charge=0;
        {
            StorageService probe(make_options());
            auto ca=probe.create_bytes(a,R,C,1);
            auto j=probe.submit_gemm(ca,1,x,K);
            complete_structured(j,gemm_oracle(a,R,C,x,K),K);
            single_charge=probe.prepared_cache_charge();
            check(single_charge>0,"probe charge must be positive");
        }
        // Budget fits 2 entries (A + B), NOT 3 (A + B + C)
        const uint64_t two_entry_budget=single_charge*2+512;
        StorageService store(make_options(4ull<<20,4ull<<20,two_entry_budget));
        auto ca=store.create_bytes(a,R,C,1);
        auto cb=store.create_bytes(b,R,C,1);
        auto cc=store.create_bytes(c,R,C,1);

        // Admit A, then B -> order [B (MRU), A (LRU)]
        auto ja=store.submit_gemm(ca,1,x,K);
        complete_structured(ja,gemm_oracle(a,R,C,x,K),K);
        auto jb=store.submit_gemm(cb,1,x,K);
        complete_structured(jb,gemm_oracle(b,R,C,x,K),K);
        check(store.prepared_cache_entries()==2&&store.prepared_cache_charge()<=two_entry_budget,
              "A and B should both fit in 2-entry LRU budget");

        // Touch A -> order becomes [A (MRU), B (LRU)]
        auto x2=random_x(C,K,511);
        auto ja_hit=store.submit_gemm(ca,1,x2,K);
        complete_structured(ja_hit,gemm_oracle(a,R,C,x2,K),K);
        check(ja_hit->reused_preparation(),"touching A must hit cache");

        // Admit C -> must evict B (LRU), keeping [C (MRU), A]
        auto jc=store.submit_gemm(cc,1,x2,K);
        complete_structured(jc,gemm_oracle(c,R,C,x2,K),K);
        check(!jc->reused_preparation(),"cold C must miss");
        check(store.prepared_cache_entries()==2&&store.prepared_cache_charge()<=two_entry_budget,
              "eviction after admitting C failed to maintain 2-entry budget");

        // Verify A still hits (was refreshed before C arrived)
        auto x3=random_x(C,K,512);
        auto ja_still=store.submit_gemm(ca,1,x3,K);
        complete_structured(ja_still,gemm_oracle(a,R,C,x3,K),K);
        check(ja_still->reused_preparation(),"A was wrongly evicted instead of LRU B");

        // Verify C still hits
        auto jc_still=store.submit_gemm(cc,1,x3,K);
        complete_structured(jc_still,gemm_oracle(c,R,C,x3,K),K);
        check(jc_still->reused_preparation(),"C was wrongly evicted");

        // Verify B was evicted (misses)
        auto jb_miss=store.submit_gemm(cb,1,x3,K);
        complete_structured(jb_miss,gemm_oracle(b,R,C,x3,K),K);
        check(!jb_miss->reused_preparation(),"B should have been evicted as LRU");
        check(store.prepared_cache_entries()==2&&store.prepared_cache_charge()<=two_entry_budget,
              "cache exceeded budget after B re-admission");
    }
    std::cout<<"storage structured: multi-entry LRU coexistence & eviction PASS\n";
}

void test_revocation_scheduler_validation_and_journal(){
    TemporaryDirectory temp;
    const auto path=temp.path/"struct.journal";
    auto cfg=make_options(4ull<<20,4ull<<20,2ull<<20);
    const uint32_t R=32,C=32,K=4;
    std::vector<uint8_t> a(R*C,0);
    for(uint32_t i=0;i<R;++i)a[i*C+(i%C)]=uint8_t(5+i);
    auto x=random_x(C,K,401);
    const auto expected=gemm_oracle(a,R,C,x,K);
    uint64_t handle=0;
    {
        StorageService store(cfg,path);
        auto owner=store.create_bytes(a,R,C,1);
        handle=owner.handle;
        auto guest=store.grant(owner,1,7,nse::Compute);

        // Input validation
        rejects([&]{store.submit_gemm(owner,1,x,0);},"zero k_cols accepted");
        StructuredDispatchOptions bad_opt;bad_opt.batch_cols=0;
        rejects([&]{store.submit_gemm(owner,1,x,K,bad_opt);},"zero options.batch_cols accepted");
        rejects([&]{store.submit_gemm(owner,1,std::vector<uint8_t>(C*K-1),K);},"short input accepted");
        rejects([&]{store.submit_gemm(guest,1,x,K);},"caller ASID mismatch accepted");

        // Mid-flight revocation after Computed suppresses publication
        auto j_rev=store.submit_gemm(guest,7,x,K);
        j_rev->step();j_rev->step();
        check(j_rev->status()==JobStatus::Computed,"revocation fixture not computed");
        store.revoke(owner,1,7);
        check(!store.prepared_cache_charge()&&store.prepared_cache_entries()==0,
              "revoke did not invalidate structured cache");
        j_rev->step();
        check(j_rev->status()==JobStatus::Cancelled&&!j_rev->error().empty(),"revoked structured job published");
        rejects([&]{(void)j_rev->result();},"revoked structured result exposed");
        rejects([&]{(void)j_rev->gemm_stats();},"revoked structured stats exposed");

        // Mixed legacy + structured jobs in StorageScheduler
        nse::StorageScheduler sched(8);
        auto low_s=store.submit_gemm(owner,1,x,K);
        auto high_s=store.submit_gemm(owner,1,x,K);
        auto x1=random_x(C,1,402);
        auto mid_l=store.submit(owner,1,x1);
        sched.submit(low_s,3);
        sched.submit(mid_l,1);
        sched.submit(high_s,0);
        while(sched.tick()){}
        check(high_s->status()==JobStatus::Completed&&high_s->result()==expected,"high priority structured failed");
        check(mid_l->status()==JobStatus::Completed&&mid_l->result()==gemm_oracle(a,R,C,x1,1),"mid priority legacy failed");
        check(low_s->status()==JobStatus::Completed&&low_s->result()==expected,"low priority structured failed");
    }
    {
        // Reopen journal and run structured GEMM cleanly
        StorageService reopened(cfg,path);
        check(!reopened.prepared_cache_charge()&&reopened.prepared_cache_entries()==0,
              "cache leaked across reopen");
        auto cap=reopened.capability(handle,1);
        auto j=reopened.submit_gemm(cap,1,x,K);
        complete_structured(j,expected,K);
        check(!j->reused_preparation()&&j->structured_route()==StructuredRoute::SparseCSR,
              "post-reopen structured GEMM mismatch");
    }
    std::cout<<"storage structured: revocation, validation, mixed scheduler, journal reopen PASS\n";
}
void test_selective_handle_invalidation(){
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
    const uint32_t R=64,C=64,K=8;
    auto a=make_sparse_matrix(R,C,50,701);
    auto b=make_sparse_matrix(R,C,50,702);
    auto m=make_sparse_matrix(R,C,50,703);

    auto cap_a=store.create_bytes(a,R,C,1);
    auto cap_b=store.create_bytes(b,R,C,1);
    auto cap_m=store.create_bytes(m,R,C,1);

    // 1. Warm A, B, M into the LRU cache
    auto x1=random_x(C,K,710);
    {
        auto ja=store.submit_gemm(cap_a,1,x1,K);
        complete_structured(ja,gemm_oracle(a,R,C,x1,K),K);
        check(!ja->reused_preparation(),"cold A should miss");
        auto jb=store.submit_gemm(cap_b,1,x1,K);
        complete_structured(jb,gemm_oracle(b,R,C,x1,K),K);
        check(!jb->reused_preparation(),"cold B should miss");
        auto jm=store.submit_gemm(cap_m,1,x1,K);
        complete_structured(jm,gemm_oracle(m,R,C,x1,K),K);
        check(!jm->reused_preparation(),"cold M should miss");
    }
    check(store.prepared_cache_entries()==3,"expected A, B, M all cached");
    const uint64_t charge_all3=store.prepared_cache_charge();
    check(charge_all3>0,"expected positive cache charge for 3 handles");

    // 2. dense write() to M (>6.25% mutated) -> evicts ONLY M; A and B still hit with exact oracle parity
    std::vector<uint8_t> patch(512,37);
    std::copy(patch.begin(),patch.end(),m.begin()+64);
    cap_m=store.write(cap_m,1,64,patch);
    check(store.prepared_cache_entries()==2,"write(M) must evict only M, keeping A and B");
    check(store.prepared_cache_charge()<charge_all3,"cache charge did not decrease after write(M)");

    auto x2=random_x(C,K,711);
    {
        auto ja=store.submit_gemm(cap_a,1,x2,K);
        complete_structured(ja,gemm_oracle(a,R,C,x2,K),K);
        check(ja->reused_preparation(),"A must remain cached after write(M)");
        auto jb=store.submit_gemm(cap_b,1,x2,K);
        complete_structured(jb,gemm_oracle(b,R,C,x2,K),K);
        check(jb->reused_preparation(),"B must remain cached after write(M)");
        auto jm=store.submit_gemm(cap_m,1,x2,K);
        complete_structured(jm,gemm_oracle(m,R,C,x2,K),K);
        check(!jm->reused_preparation(),"mutated M must miss and recompute");
    }
    check(store.prepared_cache_entries()==3,"M should be re-admitted alongside A and B");

    // 3. create_bytes() a new object D -> does NOT invalidate existing handles
    auto d=make_sparse_matrix(R,C,40,704);
    (void)store.create_bytes(d,R,C,1);
    check(store.prepared_cache_entries()==3,"create_bytes(D) must not invalidate A, B, or M");
    auto x3=random_x(C,K,712);
    {
        auto ja=store.submit_gemm(cap_a,1,x3,K);
        complete_structured(ja,gemm_oracle(a,R,C,x3,K),K);
        check(ja->reused_preparation(),"A must remain cached after create_bytes(D)");
        auto jb=store.submit_gemm(cap_b,1,x3,K);
        complete_structured(jb,gemm_oracle(b,R,C,x3,K),K);
        check(jb->reused_preparation(),"B must remain cached after create_bytes(D)");
        auto jm=store.submit_gemm(cap_m,1,x3,K);
        complete_structured(jm,gemm_oracle(m,R,C,x3,K),K);
        check(jm->reused_preparation(),"M must remain cached after create_bytes(D)");
    }

    // 4. grant() on M -> invalidates ONLY M; A and B still hit
    auto guest_m=store.grant(cap_m,1,7,nse::Compute);
    check(store.prepared_cache_entries()==2,"grant(M) must invalidate only M");
    auto x4=random_x(C,K,713);
    {
        auto ja=store.submit_gemm(cap_a,1,x4,K);
        complete_structured(ja,gemm_oracle(a,R,C,x4,K),K);
        check(ja->reused_preparation(),"A must remain cached after grant(M)");
        auto jb=store.submit_gemm(cap_b,1,x4,K);
        complete_structured(jb,gemm_oracle(b,R,C,x4,K),K);
        check(jb->reused_preparation(),"B must remain cached after grant(M)");
        // Re-warm M via guest capability
        auto jm=store.submit_gemm(guest_m,7,x4,K);
        complete_structured(jm,gemm_oracle(m,R,C,x4,K),K);
        check(!jm->reused_preparation(),"M must miss after grant(M)");
    }
    check(store.prepared_cache_entries()==3,"M should be cached again after guest run");

    // 5. revoke() on M -> invalidates ONLY M; A and B still hit
    store.revoke(cap_m,1,7);
    check(store.prepared_cache_entries()==2,"revoke(M) must invalidate only M");
    auto x5=random_x(C,K,714);
    {
        auto ja=store.submit_gemm(cap_a,1,x5,K);
        complete_structured(ja,gemm_oracle(a,R,C,x5,K),K);
        check(ja->reused_preparation(),"A must remain cached after revoke(M)");
        auto jb=store.submit_gemm(cap_b,1,x5,K);
        complete_structured(jb,gemm_oracle(b,R,C,x5,K),K);
        check(jb->reused_preparation(),"B must remain cached after revoke(M)");
        // Re-warm M as owner before erase
        auto jm=store.submit_gemm(cap_m,1,x5,K);
        complete_structured(jm,gemm_oracle(m,R,C,x5,K),K);
        check(!jm->reused_preparation(),"M must miss after revoke(M)");
    }
    check(store.prepared_cache_entries()==3,"M should be cached again before erase");

    // 6. erase() M -> invalidates ONLY M; A and B still hit
    store.erase(cap_m,1);
    check(store.prepared_cache_entries()==2,"erase(M) must invalidate only M");
    auto x6=random_x(C,K,715);
    {
        auto ja=store.submit_gemm(cap_a,1,x6,K);
        complete_structured(ja,gemm_oracle(a,R,C,x6,K),K);
        check(ja->reused_preparation(),"A must remain cached after erase(M)");
        auto jb=store.submit_gemm(cap_b,1,x6,K);
        complete_structured(jb,gemm_oracle(b,R,C,x6,K),K);
        check(jb->reused_preparation(),"B must remain cached after erase(M)");
    }
    check(store.prepared_cache_entries()==2,"only A and B should remain cached after erase(M)");
    std::cout<<"storage structured: per-handle selective LRU invalidation PASS\n";
}

std::vector<uint8_t> make_lowrank_matrix(uint32_t rows,uint32_t cols,uint32_t seed){
    std::vector<int8_t> u(size_t(rows)*2),v(size_t(cols)*2);
    std::mt19937 rng(seed);
    for(auto& e:u)e=int8_t(int(rng()%7)-3);
    for(auto& e:v)e=int8_t(int(rng()%7)-3);
    std::vector<uint8_t> a(size_t(rows)*cols);
    for(uint32_t r=0;r<rows;++r){
        for(uint32_t c=0;c<cols;++c){
            int val=int(u[size_t(r)*2])*int(v[c])+int(u[size_t(r)*2+1])*int(v[size_t(cols)+c]);
            a[size_t(r)*cols+c]=uint8_t(int8_t(val));
        }
    }
    return a;
}

void test_h9a_sparse_delta_primitives(){
    const uint32_t R=32,C=32,K=4;
    const auto x=random_x(C,K,801);

    // 1. SparseCsrMatrix::try_apply_sparse_delta unit checks
    {
        auto a=make_sparse_matrix(R,C,30,802);
        auto csr=nse::SparseCsrMatrix::encode(a.data(),R,C);
        auto b=a;
        std::vector<nse::SparseDeltaEntry> deltas;
        // Zero out first 5 nonzeros, mutate next 5, insert 5 new nonzeros
        uint32_t zeroed=0,mutated=0,inserted=0;
        for(uint32_t r=0;r<R;++r){
            for(uint32_t c=0;c<C;++c){
                const size_t idx=size_t(r)*C+c;
                const int8_t old_v=nse::struct_detail::to_i8(a[idx]);
                if(old_v!=0&&zeroed<5){
                    b[idx]=0;
                    deltas.push_back({r,c,int16_t(-old_v)});
                    ++zeroed;
                }else if(old_v!=0&&mutated<5){
                    const int8_t nv=(old_v>0)?int8_t(-old_v):int8_t(17);
                    b[idx]=nse::struct_detail::from_i8(nv);
                    deltas.push_back({r,c,int16_t(int(nv)-int(old_v))});
                    ++mutated;
                }else if(old_v==0&&inserted<5&&(r+c)%7==0){
                    const int8_t nv=-42;
                    b[idx]=nse::struct_detail::from_i8(nv);
                    deltas.push_back({r,c,int16_t(nv)});
                    ++inserted;
                }
            }
        }
        nse::SparseCsrMatrix patched;
        check(csr.try_apply_sparse_delta(deltas,size_t(R)*C/4,&patched),"SparseCsrMatrix delta patch failed");
        check(patched.reconstruct()==b,"SparseCsrMatrix patched reconstruct mismatch");
        check(patched.gemm(x.data(),K)==gemm_oracle(b,R,C,x,K),"SparseCsrMatrix patched gemm mismatch");
        const auto blob=patched.serialize();
        const auto rt=nse::SparseCsrMatrix::deserialize(blob.data(),blob.size());
        check(rt.reconstruct()==b&&rt.nnz()==patched.nnz(),"SparseCsrMatrix patched blob roundtrip mismatch");

        // Reject out-of-range int8_t sum
        nse::SparseCsrMatrix bad;
        check(!patched.try_apply_sparse_delta({{0,0,200}},1000,&bad),"SparseCsrMatrix accepted >127 delta");
        // Reject max_nnz cap
        check(!csr.try_apply_sparse_delta(deltas,1,&bad),"SparseCsrMatrix ignored max_nnz cap");
        // Reject unsorted deltas
        check(!csr.try_apply_sparse_delta({{1,2,1},{0,5,1}},1000,&bad),"SparseCsrMatrix accepted unsorted deltas");
    }

    // 2. ExactLowRankMatrix::try_apply_sparse_delta unit checks
    {
        auto a=make_lowrank_matrix(R,C,803);
        nse::ExactLowRankMatrix lr;
        check(nse::ExactLowRankMatrix::try_encode(a.data(),R,C,lr,4),"ExactLowRankMatrix encode failed");
        check(lr.nnz_residual()==0,"clean low-rank fixture should have 0 residual");

        auto b=a;
        std::vector<nse::SparseDeltaEntry> d1;
        for(uint32_t i=0;i<10;++i){
            const uint32_t r=(i*3)%R,c=(i*5+1)%C;
            const size_t idx=size_t(r)*C+c;
            const int8_t ov=nse::struct_detail::to_i8(b[idx]);
            const int8_t nv=int8_t((ov>=0)?(ov-40):(ov+40));
            b[idx]=nse::struct_detail::from_i8(nv);
            d1.push_back({r,c,int16_t(int(nv)-int(ov))});
        }
        std::sort(d1.begin(),d1.end(),[](const auto& l,const auto& r){
            return l.row<r.row||(l.row==r.row&&l.col<r.col);
        });
        nse::ExactLowRankMatrix lr1;
        check(lr.try_apply_sparse_delta(d1,size_t(R)*C/6,&lr1),"ExactLowRankMatrix delta patch 1 failed");
        check(lr1.rank()==lr.rank()&&lr1.denominator()==lr.denominator(),"ExactLowRankMatrix factors not frozen");
        check(lr1.nnz_residual()==d1.size(),"ExactLowRankMatrix residual nnz mismatch");
        check(lr1.reconstruct()==b,"ExactLowRankMatrix patched reconstruct mismatch");
        check(lr1.gemm(x.data(),K)==gemm_oracle(b,R,C,x,K),"ExactLowRankMatrix patched gemm mismatch");
        const auto blob1=lr1.serialize();
        const auto rt1=nse::ExactLowRankMatrix::deserialize(blob1.data(),blob1.size());
        check(rt1.reconstruct()==b&&rt1.nnz_residual()==lr1.nnz_residual(),"ExactLowRankMatrix blob roundtrip mismatch");

        // Inverse deltas must zero out all residuals cleanly back to nnz_residual()==0
        std::vector<nse::SparseDeltaEntry> inv=d1;
        for(auto& e:inv)e.delta=int16_t(-e.delta);
        nse::ExactLowRankMatrix lr2;
        check(lr1.try_apply_sparse_delta(inv,size_t(R)*C/6,&lr2),"ExactLowRankMatrix inverse delta failed");
        check(lr2.nnz_residual()==0,"ExactLowRankMatrix inverse delta did not drop zeros");
        check(lr2.reconstruct()==a,"ExactLowRankMatrix inverse reconstruct mismatch");
        check(lr2.gemm(x.data(),K)==gemm_oracle(a,R,C,x,K),"ExactLowRankMatrix inverse gemm mismatch");
        const auto blob2=lr2.serialize();
        const auto rt2=nse::ExactLowRankMatrix::deserialize(blob2.data(),blob2.size());
        check(rt2.nnz_residual()==0&&rt2.reconstruct()==a,"ExactLowRankMatrix zero-residual blob roundtrip mismatch");

        // Reject exceeding max_residual_nnz
        nse::ExactLowRankMatrix bad;
        check(!lr.try_apply_sparse_delta(d1,3,&bad),"ExactLowRankMatrix ignored max_residual_nnz cap");
    }
    std::cout<<"storage structured: H9a SparseCSR & ExactLowRank delta primitives PASS\n";
}

void test_h9a_incremental_plan_patching_lifecycle(){
    const uint32_t R=64,C=64,K=8;

    // (a) ExactLowRank sparse write (~1% entries mutated) + CoW safety on queued AND prepared old-version jobs
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_lowrank_matrix(R,C,901);
        auto cap=store.create_bytes(a,R,C,1);
        auto x1=random_x(C,K,902);
        auto j_cold=store.submit_gemm(cap,1,x1,K);
        complete_structured(j_cold,gemm_oracle(a,R,C,x1,K),K);
        check(!j_cold->reused_preparation(),"ExactLowRank cold job should miss");
        check(j_cold->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank route");
        check(store.incremental_plan_patches()==0,"initial incremental_plan_patches must be 0");

        // Pin two CoW jobs on old_ver: one Queued, one already Prepared
        const auto old_a=a;
        auto x_cow=random_x(C,K,903);
        const auto expected_old=gemm_oracle(old_a,R,C,x_cow,K);
        auto cow_queued=store.submit_gemm(cap,1,x_cow,K);
        auto cow_prepared=store.submit_gemm(cap,1,x_cow,K);
        cow_prepared->step(); // Prepared on old_ver cached plan
        check(cow_prepared->status()==JobStatus::Prepared&&cow_prepared->reused_preparation(),
              "cow_prepared should hit old_ver cache before write");

        // Mutate ~1% (40 entries out of 4096) in a contiguous write
        std::vector<uint8_t> patch(40);
        for(size_t i=0;i<patch.size();++i)patch[i]=uint8_t(a[200+i]^0x2Au);
        std::copy(patch.begin(),patch.end(),a.begin()+200);
        auto new_cap=store.write(cap,1,200,patch);

        check(store.incremental_plan_patches()==1,"ExactLowRank sparse write must increment incremental_plan_patches");
        check(store.prepared_cache_entries()==1,"patched ExactLowRank plan should be admitted to cache");

        // Next submit_gemm on new_cap must reuse the incrementally patched plan with bit-exact parity
        auto x2=random_x(C,K,904);
        auto j_patched=store.submit_gemm(new_cap,1,x2,K);
        complete_structured(j_patched,gemm_oracle(a,R,C,x2,K),K);
        check(j_patched->reused_preparation(),"next submit_gemm after ExactLowRank sparse write must hit patched plan");
        check(j_patched->structured_route()==StructuredRoute::ExactLowRank,"patched plan route must stay ExactLowRank");

        // Both CoW jobs pinned to old_ver must still produce bit-exact old_ver output
        complete_structured(cow_queued,expected_old,K);
        check(!cow_queued->reused_preparation(),"queued old_ver job must not reuse new_ver plan");
        cow_prepared->step();
        check(cow_prepared->status()==JobStatus::Computed,"cow_prepared compute failed");
        cow_prepared->step();
        check(cow_prepared->status()==JobStatus::Completed&&cow_prepared->result()==expected_old,
              "cow_prepared old_ver output corrupted by incremental patch");
        check(store.arena_used_bytes()==store.current_object_bytes(),"old_ver extent leaked after CoW jobs");
    }

    // (b) SparseCSR sparse write (~1% entries mutated, zeroing existing entries + inserting new ones)
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_sparse_matrix(R,C,50,910);
        auto cap=store.create_bytes(a,R,C,1);
        auto x1=random_x(C,K,911);
        auto j_cold=store.submit_gemm(cap,1,x1,K);
        complete_structured(j_cold,gemm_oracle(a,R,C,x1,K),K);
        check(j_cold->structured_route()==StructuredRoute::SparseCSR,"expected SparseCSR route");

        // Find a 40-byte slice containing at least one existing nonzero, zero existing nonzeros & insert new ones
        size_t off=0;
        for(size_t i=0;i+40<=a.size();++i){
            if(a[i]!=0){off=i;break;}
        }
        std::vector<uint8_t> patch(40,0);
        for(size_t i=0;i<40;++i){
            if(a[off+i]!=0)patch[i]=0; // zero existing entry
            else if(i%2==0)patch[i]=uint8_t(11+i); // insert new entry
        }
        std::copy(patch.begin(),patch.end(),a.begin()+off);
        auto new_cap=store.write(cap,1,off,patch);
        check(store.incremental_plan_patches()==1,"SparseCSR sparse write must increment incremental_plan_patches");

        auto x2=random_x(C,K,912);
        auto j_patched=store.submit_gemm(new_cap,1,x2,K);
        complete_structured(j_patched,gemm_oracle(a,R,C,x2,K),K);
        check(j_patched->reused_preparation(),"next submit_gemm after SparseCSR sparse write must hit patched plan");
        check(j_patched->structured_route()==StructuredRoute::SparseCSR,"patched SparseCSR route mismatch");
    }

    // (c) Dense overwrite (50% entries mutated) -> clean fallback, no stale hit, bit-exact parity
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_lowrank_matrix(R,C,920);
        auto cap=store.create_bytes(a,R,C,1);
        auto x1=random_x(C,K,921);
        auto j_cold=store.submit_gemm(cap,1,x1,K);
        complete_structured(j_cold,gemm_oracle(a,R,C,x1,K),K);
        check(j_cold->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank before dense overwrite");

        std::mt19937 rng(922);
        std::vector<uint8_t> dense_half(a.size()/2);
        for(auto& b:dense_half)b=uint8_t(rng()&0xFFu);
        std::copy(dense_half.begin(),dense_half.end(),a.begin());
        auto new_cap=store.write(cap,1,0,dense_half);

        check(store.incremental_plan_patches()==0,"dense 50% overwrite must not trigger incremental patch");
        check(store.prepared_cache_entries()==0&&store.prepared_cache_charge()==0,
              "dense overwrite must invalidate old cached plan");
        auto x2=random_x(C,K,923);
        auto j_new=store.submit_gemm(new_cap,1,x2,K);
        complete_structured(j_new,gemm_oracle(a,R,C,x2,K),K);
        check(!j_new->reused_preparation(),"dense overwrite must cold re-prepare");
    }

    // (d) Cumulative sparse writes pushing ExactLowRank residual past cap (nbytes/6 = 682) -> clean fallback
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_lowrank_matrix(R,C,930);
        auto cap=store.create_bytes(a,R,C,1);
        auto x=random_x(C,K,931);
        auto j_cold=store.submit_gemm(cap,1,x,K);
        complete_structured(j_cold,gemm_oracle(a,R,C,x,K),K);
        check(j_cold->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank for cumulative test");

        // Each write mutates 200 distinct entries (< max_deltas=256).
        // Writes 1..3 produce residual 200, 400, 600 (<= 682 -> incremental patch succeeds).
        // Write 4 pushes residual to 800 (> 682 -> must reject patch & invalidate).
        for(uint32_t w=0;w<4;++w){
            const uint64_t off=uint64_t(w)*200;
            std::vector<uint8_t> patch(200);
            for(size_t i=0;i<200;++i)patch[i]=uint8_t(a[off+i]^0x55u);
            std::copy(patch.begin(),patch.end(),a.begin()+off);
            cap=store.write(cap,1,off,patch);
            if(w<3){
                check(store.incremental_plan_patches()==uint64_t(w+1),
                      "cumulative sparse write within cap should patch incrementally");
            }else{
                check(store.incremental_plan_patches()==3,
                      "cumulative sparse write exceeding residual cap must fall back");
                check(store.prepared_cache_entries()==0,
                      "exceeding residual cap must invalidate stale plan");
            }
        }
        auto x2=random_x(C,K,932);
        auto j_after=store.submit_gemm(cap,1,x2,K);
        complete_structured(j_after,gemm_oracle(a,R,C,x2,K),K);
        check(!j_after->reused_preparation(),"after residual cap overflow, next job must cold re-prepare");
    }

    // (e) Tight max_prepared_cache_bytes budget: never violated when patched plan grows past budget
    {
        auto a=make_lowrank_matrix(R,C,940);
        auto x=random_x(C,K,941);
        uint64_t initial_charge=0;
        {
            StorageService probe(make_options(4ull<<20,4ull<<20,2ull<<20));
            auto cap=probe.create_bytes(a,R,C,1);
            auto j=probe.submit_gemm(cap,1,x,K);
            complete_structured(j,gemm_oracle(a,R,C,x,K),K);
            check(j->structured_route()==StructuredRoute::ExactLowRank,"probe expected ExactLowRank");
            initial_charge=probe.prepared_cache_charge();
            check(initial_charge>0,"probe charge must be positive");
        }
        // Set cache budget to EXACTLY initial_charge so adding any residual CSR overflows budget
        StorageService store(make_options(4ull<<20,4ull<<20,initial_charge));
        auto cap=store.create_bytes(a,R,C,1);
        auto j0=store.submit_gemm(cap,1,x,K);
        complete_structured(j0,gemm_oracle(a,R,C,x,K),K);
        check(store.prepared_cache_charge()==initial_charge&&store.prepared_cache_entries()==1,
              "initial plan should fit exact tight budget");

        // Sparse write adds 32 residual entries -> patched working_bytes > initial_charge
        std::vector<uint8_t> patch(32);
        for(size_t i=0;i<32;++i)patch[i]=uint8_t(a[100+i]^0x1Fu);
        std::copy(patch.begin(),patch.end(),a.begin()+100);
        auto new_cap=store.write(cap,1,100,patch);

        check(store.prepared_cache_charge()<=initial_charge,
              "tight cache budget violated after sparse write");
        check(store.incremental_plan_patches()==0&&store.prepared_cache_entries()==0,
              "oversized patched plan must not be admitted under tight budget");

        auto x2=random_x(C,K,942);
        auto j1=store.submit_gemm(new_cap,1,x2,K);
        complete_structured(j1,gemm_oracle(a,R,C,x2,K),K);
        check(!j1->reused_preparation(),"oversized plan must cold-prepare without cache reuse");
        check(store.prepared_cache_charge()<=initial_charge,
              "tight cache budget violated after cold re-prepare");
    }
    std::cout<<"storage structured: H9a incremental sparse-delta plan patching lifecycle PASS\n";
}

void test_h10a_lowrank_factor_and_dense_delta_primitives(){
    const uint32_t R=48,C=48,K=6;
    const auto x=random_x(C,K,1001);

    // Build a clean rank-2 base matrix with values in [-20, 20] so LoRA deltas stay in [-128, 127]
    std::vector<int8_t> base_i8(size_t(R)*C);
    std::vector<uint8_t> base_u8(size_t(R)*C);
    {
        std::mt19937 rng(1002);
        std::vector<int32_t> u0(R),u1(R),v0(C),v1(C);
        for(auto& e:u0)e=int32_t(int(rng()%5)-2);
        for(auto& e:u1)e=int32_t(int(rng()%5)-2);
        for(auto& e:v0)e=int32_t(int(rng()%5)-2);
        for(auto& e:v1)e=int32_t(int(rng()%5)-2);
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t val=u0[i]*v0[j]+u1[i]*v1[j];
                base_i8[size_t(i)*C+j]=int8_t(val);
                base_u8[size_t(i)*C+j]=nse::struct_detail::from_i8(val);
            }
        }
    }
    nse::ExactLowRankMatrix base_lr;
    check(nse::ExactLowRankMatrix::try_encode(base_u8.data(),R,C,base_lr,4),"H10a base encode failed");
    const uint32_t base_rank=base_lr.rank();
    check(base_rank<=2,"H10a base rank should be <= 2");

    // 1. patch_exact_lowrank_factors: rank-2 append + collinear merge + zero-column drop
    {
        std::mt19937 rng(1003);
        std::vector<int32_t> du(size_t(R)*2),dv(size_t(C)*2);
        for(uint32_t i=0;i<R;++i){du[i*2]=int32_t((i%3)-1);du[i*2+1]=int32_t(int(rng()%3)-1);}
        for(uint32_t j=0;j<C;++j){dv[j*2]=int32_t(((j+1)%3)-1);dv[j*2+1]=int32_t(int(rng()%3)-1);}
        // Ensure non-zero columns
        du[0]=2;du[1]=1;dv[0]=2;dv[1]=-2;

        auto expected_u8=base_u8;
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t v=int32_t(base_i8[size_t(i)*C+j])+du[i*2]*dv[j*2]+du[i*2+1]*dv[j*2+1];
                check(v>=-128&&v<=127,"test fixture overflow");
                expected_u8[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
            }
        }

        nse::ExactLowRankLowRankPatchConfig cfg{};
        nse::ExactLowRankMatrix lr1;
        nse::ExactLowRankLowRankPatchResult st1{};
        check(nse::patch_exact_lowrank_factors(base_lr,2,du.data(),dv.data(),cfg,&lr1,&st1),
              "patch_exact_lowrank_factors rank-2 failed");
        check(st1.patched&&st1.new_rank==int32_t(lr1.rank()),"patch result rank mismatch");
        check(lr1.reconstruct()==expected_u8,"patch_exact_lowrank_factors reconstruct mismatch");
        check(lr1.gemm(x.data(),K)==gemm_oracle(expected_u8,R,C,x,K),"patch_exact_lowrank_factors gemm mismatch");
        const auto blob=lr1.serialize();
        const auto rt=nse::ExactLowRankMatrix::deserialize(blob.data(),blob.size());
        check(rt.reconstruct()==expected_u8,"patched lowrank serialize/deserialize mismatch");

        // Negate the exact same rank-2 update -> collinear merge + zero-column drop back to base_lr!
        std::vector<int32_t> neg_dv=dv;
        for(auto& e:neg_dv)e=-e;
        nse::ExactLowRankMatrix lr2;
        nse::ExactLowRankLowRankPatchResult st2{};
        check(nse::patch_exact_lowrank_factors(lr1,2,du.data(),neg_dv.data(),cfg,&lr2,&st2),
              "inverse collinear merge failed");
        check(st2.merged_cols==2&&st2.dropped_zero_cols>=2,"expected 2 collinear merges and zero-col drops");
        check(lr2.rank()==base_rank,"rank should return to base_rank after cancelling columns");
        check(lr2.reconstruct()==base_u8,"reconstruct after cancellation must equal base");

        // Tight max_rank budget must reject cleanly
        nse::ExactLowRankLowRankPatchConfig tight_cfg{};
        tight_cfg.max_rank=int32_t(base_rank);
        tight_cfg.enable_collinear_merge=false;
        nse::ExactLowRankMatrix bad;
        check(!nse::patch_exact_lowrank_factors(base_lr,1,du.data(),dv.data(),tight_cfg,&bad),
              "patch_exact_lowrank_factors must reject when max_rank exceeded");
    }

    // 2. try_patch_exact_lowrank_dense_delta: rank-1 + sparse outliers AND rank-2 delta
    {
        std::vector<int32_t> du(R),dv(C);
        for(uint32_t i=0;i<R;++i)du[i]=int32_t((i%5)-2);
        for(uint32_t j=0;j<C;++j)dv[j]=int32_t(((j+2)%5)-2);
        du[0]=2;dv[0]=2;

        std::vector<int8_t> new_i8=base_i8;
        std::vector<uint8_t> new_u8(size_t(R)*C);
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                int32_t val=int32_t(base_i8[size_t(i)*C+j])+du[i]*dv[j];
                new_i8[size_t(i)*C+j]=int8_t(val);
            }
        }
        // Inject ~3% sparse outliers across rows & cols
        std::mt19937 rng(1004);
        for(uint32_t t=0;t<60;++t){
            const uint32_t r=rng()%R,c=rng()%C;
            int32_t val=int32_t(new_i8[size_t(r)*C+c])+((t%2==0)?15:-15);
            val=std::clamp(val,-128,127);
            new_i8[size_t(r)*C+c]=int8_t(val);
        }
        for(size_t idx=0;idx<new_i8.size();++idx)new_u8[idx]=nse::struct_detail::from_i8(new_i8[idx]);

        nse::ExactLowRankLowRankPatchConfig cfg{};
        nse::ExactLowRankMatrix patched;
        nse::ExactLowRankLowRankPatchResult st{};
        check(nse::try_patch_exact_lowrank_dense_delta(base_lr,base_i8.data(),new_i8.data(),cfg,&patched,&st),
              "try_patch_exact_lowrank_dense_delta rank-1+outliers failed");
        check(st.patched&&st.residual_delta_nnz<=60,"expected sparse outlier residual <= 60");
        check(patched.reconstruct()==new_u8,"dense_delta rank-1+outliers reconstruct mismatch");
        check(patched.gemm(x.data(),K)==gemm_oracle(new_u8,R,C,x,K),"dense_delta rank-1+outliers gemm mismatch");

        // Clean rank-2 delta (Stage 2 skeleton fallback)
        std::vector<int8_t> new2_i8=base_i8;
        std::vector<uint8_t> new2_u8(size_t(R)*C);
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t d1=int32_t((i%3)-1)*int32_t(((j+1)%3)-1);
                const int32_t d2=int32_t(((i+1)%4)-1)*int32_t((j%4)-1);
                const int32_t val=int32_t(base_i8[size_t(i)*C+j])+d1+d2;
                new2_i8[size_t(i)*C+j]=int8_t(val);
                new2_u8[size_t(i)*C+j]=nse::struct_detail::from_i8(val);
            }
        }
        nse::ExactLowRankMatrix patched2;
        nse::ExactLowRankLowRankPatchResult st2{};
        check(nse::try_patch_exact_lowrank_dense_delta(base_lr,base_i8.data(),new2_i8.data(),cfg,&patched2,&st2),
              "try_patch_exact_lowrank_dense_delta rank-2 failed");
        check(st2.patched&&st2.residual_delta_nnz==0,"rank-2 clean delta should have 0 residual");
        check(patched2.reconstruct()==new2_u8,"dense_delta rank-2 reconstruct mismatch");
        check(patched2.gemm(x.data(),K)==gemm_oracle(new2_u8,R,C,x,K),"dense_delta rank-2 gemm mismatch");

        // High-rank random dense delta must be rejected
        std::vector<int8_t> rand_i8(size_t(R)*C);
        for(auto& e:rand_i8)e=int8_t(int(rng()%201)-100);
        nse::ExactLowRankMatrix bad;
        check(!nse::try_patch_exact_lowrank_dense_delta(base_lr,base_i8.data(),rand_i8.data(),cfg,&bad),
              "try_patch_exact_lowrank_dense_delta must reject random dense delta");
    }
    std::cout<<"storage structured: H10a low-rank factor & dense-delta primitives PASS\n";
}

void test_h10a_online_lowrank_storage_lifecycle(){
    const uint32_t R=64,C=64,K=8;

    auto make_bounded_lowrank=[&](uint32_t seed){
        std::mt19937 rng(seed);
        std::vector<int32_t> u0(R),u1(R),v0(C),v1(C);
        for(auto& e:u0)e=int32_t(int(rng()%5)-2);
        for(auto& e:u1)e=int32_t(int(rng()%5)-2);
        for(auto& e:v0)e=int32_t(int(rng()%5)-2);
        for(auto& e:v1)e=int32_t(int(rng()%5)-2);
        std::vector<uint8_t> a(size_t(R)*C);
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t val=u0[i]*v0[j]+u1[i]*v1[j];
                a[size_t(i)*C+j]=nse::struct_detail::from_i8(val);
            }
        }
        return a;
    };

    // (a) Explicit write_lowrank_delta (rank-1 & rank-2 LoRA updates) + CoW immutability
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_bounded_lowrank(1101);
        auto cap=store.create_bytes(a,R,C,1);
        auto x1=random_x(C,K,1102);
        auto j_cold=store.submit_gemm(cap,1,x1,K);
        complete_structured(j_cold,gemm_oracle(a,R,C,x1,K),K);
        check(!j_cold->reused_preparation()&&j_cold->structured_route()==StructuredRoute::ExactLowRank,
              "H10a cold job must prepare ExactLowRank");
        check(store.structured_stats().lowrank_factor_patches==0,"initial lowrank_factor_patches must be 0");

        // Pin two CoW jobs on old version (one Queued, one Prepared)
        const auto old_a=a;
        auto x_cow=random_x(C,K,1103);
        const auto expected_old=gemm_oracle(old_a,R,C,x_cow,K);
        auto cow_queued=store.submit_gemm(cap,1,x_cow,K);
        auto cow_prepared=store.submit_gemm(cap,1,x_cow,K);
        cow_prepared->step();
        check(cow_prepared->status()==JobStatus::Prepared&&cow_prepared->reused_preparation(),
              "cow_prepared must hit old_ver cache before write_lowrank_delta");

        // Rank-1 LoRA update
        std::vector<int32_t> du1(R),dv1(C);
        for(uint32_t i=0;i<R;++i)du1[i]=int32_t((i%3)-1);
        for(uint32_t j=0;j<C;++j)dv1[j]=int32_t(((j+1)%3)-1);
        du1[0]=2;dv1[0]=2;
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t v=int32_t(nse::struct_detail::to_i8(a[size_t(i)*C+j]))+du1[i]*dv1[j];
                a[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
            }
        }
        auto cap1=store.write_lowrank_delta(cap,1,1,du1.data(),dv1.data());
        check(store.structured_stats().lowrank_factor_patches==1,
              "rank-1 write_lowrank_delta must increment lowrank_factor_patches");
        check(store.read(cap1,1,0,a.size())==a,"write_lowrank_delta stored bytes mismatch");

        auto x2=random_x(C,K,1104);
        auto j1=store.submit_gemm(cap1,1,x2,K);
        complete_structured(j1,gemm_oracle(a,R,C,x2,K),K);
        check(j1->reused_preparation(),"post rank-1 write_lowrank_delta submit_gemm must be a cache hit");
        check(j1->structured_route()==StructuredRoute::ExactLowRank,"route must stay ExactLowRank");

        // Rank-2 LoRA update
        std::vector<int32_t> du2(size_t(R)*2),dv2(size_t(C)*2);
        for(uint32_t i=0;i<R;++i){du2[i*2]=int32_t(((i+1)%3)-1);du2[i*2+1]=int32_t((i%2)?1:-1);}
        for(uint32_t j=0;j<C;++j){dv2[j*2]=int32_t((j%3)-1);dv2[j*2+1]=int32_t((j%2)?1:-1);}
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t v=int32_t(nse::struct_detail::to_i8(a[size_t(i)*C+j]))+
                                du2[i*2]*dv2[j*2]+du2[i*2+1]*dv2[j*2+1];
                a[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
            }
        }
        auto cap2=store.write_lowrank_delta(cap1,1,2,du2.data(),dv2.data());
        check(store.structured_stats().lowrank_factor_patches==2,
              "rank-2 write_lowrank_delta must increment lowrank_factor_patches");

        auto x3=random_x(C,K,1105);
        auto j2=store.submit_gemm(cap2,1,x3,K);
        complete_structured(j2,gemm_oracle(a,R,C,x3,K),K);
        check(j2->reused_preparation(),"post rank-2 write_lowrank_delta submit_gemm must be a cache hit");
        check(j2->structured_route()==StructuredRoute::ExactLowRank,"route must stay ExactLowRank after rank-2");

        // Both CoW jobs pinned to old_ver must still produce exact old_ver output
        complete_structured(cow_queued,expected_old,K);
        check(!cow_queued->reused_preparation(),"queued old_ver job must not reuse new_ver plan");
        cow_prepared->step();
        check(cow_prepared->status()==JobStatus::Computed,"cow_prepared compute failed");
        cow_prepared->step();
        check(cow_prepared->status()==JobStatus::Completed&&cow_prepared->result()==expected_old,
              "cow_prepared old_ver output corrupted by write_lowrank_delta");
        check(store.arena_used_bytes()==store.current_object_bytes(),"old_ver extent leaked after write_lowrank_delta CoW");
    }

    // (b) Collinear factor merging: 8 consecutive LoRA steps sharing delta_u -> >= 7 merges, rank stays constant
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_bounded_lowrank(1110);
        auto cap=store.create_bytes(a,R,C,1);
        auto x0=random_x(C,K,1111);
        auto j0=store.submit_gemm(cap,1,x0,K);
        complete_structured(j0,gemm_oracle(a,R,C,x0,K),K);
        check(j0->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank before collinear steps");

        std::vector<int32_t> shared_u(R);
        for(uint32_t i=0;i<R;++i)shared_u[i]=int32_t((i%3)-1);
        shared_u[0]=1;shared_u[1]=-1;

        uint64_t rank_after_step1=0;
        for(uint32_t step=0;step<8;++step){
            std::vector<int32_t> dv(C);
            for(uint32_t j=0;j<C;++j)dv[j]=int32_t(((j+step)%3)-1);
            dv[0]=1;
            for(uint32_t i=0;i<R;++i){
                for(uint32_t j=0;j<C;++j){
                    const int32_t v=int32_t(nse::struct_detail::to_i8(a[size_t(i)*C+j]))+shared_u[i]*dv[j];
                    check(v>=-128&&v<=127,"collinear test fixture overflow");
                    a[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
                }
            }
            cap=store.write_lowrank_delta(cap,1,1,shared_u.data(),dv.data());
            auto xs=random_x(C,K,1120+step);
            auto js=store.submit_gemm(cap,1,xs,K);
            complete_structured(js,gemm_oracle(a,R,C,xs,K),K);
            check(js->reused_preparation(),"collinear step must hit patched plan");
            const uint64_t cur_rank=js->gemm_stats().factor_proj_macs/(uint64_t(C)*K);
            if(step==0)rank_after_step1=cur_rank;
            else check(cur_rank==rank_after_step1,"plan rank must NOT grow during collinear LoRA merges");
        }
        const auto st=store.structured_stats();
        check(st.lowrank_factor_patches==8,"expected 8 lowrank_factor_patches");
        check(st.lowrank_collinear_merges>=7,"expected >= 7 lowrank_collinear_merges across 8 collinear steps");
    }

    // (c) Plain StorageService::write with 100%-mutated rank-1 + sparse-outlier LoRA delta
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_bounded_lowrank(1130);
        auto cap=store.create_bytes(a,R,C,1);
        auto x0=random_x(C,K,1131);
        auto j0=store.submit_gemm(cap,1,x0,K);
        complete_structured(j0,gemm_oracle(a,R,C,x0,K),K);
        check(j0->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank before auto-delta write");

        // Construct a 100%-mutated rank-1 delta (non-zero everywhere!) + 40 sparse outliers
        std::vector<int32_t> du(R),dv(C);
        for(uint32_t i=0;i<R;++i)du[i]=(i%2==0)?2:-1;
        for(uint32_t j=0;j<C;++j)dv[j]=(j%2==0)?1:-2;
        auto new_a=a;
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t v=int32_t(nse::struct_detail::to_i8(a[size_t(i)*C+j]))+du[i]*dv[j];
                new_a[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
            }
        }
        std::mt19937 rng(1132);
        for(uint32_t t=0;t<40;++t){
            const size_t idx=rng()%new_a.size();
            int32_t v=int32_t(nse::struct_detail::to_i8(new_a[idx]))+((t%2==0)?19:-19);
            v=std::clamp(v,-128,127);
            new_a[idx]=nse::struct_detail::from_i8(v);
        }

        auto new_cap=store.write(cap,1,0,new_a);
        const auto st=store.structured_stats();
        check(st.auto_dense_lowrank_patches>=1,"plain write with rank-1+outliers must trigger auto_dense_lowrank_patches");

        auto x1=random_x(C,K,1133);
        auto j1=store.submit_gemm(new_cap,1,x1,K);
        complete_structured(j1,gemm_oracle(new_a,R,C,x1,K),K);
        check(j1->reused_preparation(),"post auto-dense-lowrank write submit_gemm must be a cache hit");
        check(j1->structured_route()==StructuredRoute::ExactLowRank,"auto-patched route must stay ExactLowRank");
    }

    // (d) Overflow / out-of-range write_lowrank_delta rejected cleanly without corrupting state;
    //     high-rank random dense write cleanly falls back to invalidation + cold re-prepare
    {
        StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto a=make_bounded_lowrank(1140);
        auto cap=store.create_bytes(a,R,C,1);
        auto x0=random_x(C,K,1141);
        auto j0=store.submit_gemm(cap,1,x0,K);
        complete_structured(j0,gemm_oracle(a,R,C,x0,K),K);
        check(j0->structured_route()==StructuredRoute::ExactLowRank,"expected ExactLowRank before overflow test");

        std::vector<int32_t> big_u(R,20),big_v(C,20); // 20*20 = 400 -> exceeds 127
        rejects([&]{(void)store.write_lowrank_delta(cap,1,1,big_u.data(),big_v.data());},
                "out-of-range write_lowrank_delta must throw");
        rejects([&]{(void)store.write_lowrank_delta(cap,1,-1,big_u.data(),big_v.data());},
                "negative delta_r must throw");
        rejects([&]{(void)store.write_lowrank_delta(cap,1,1,nullptr,big_v.data());},
                "null delta_u must throw");

        // State, version, and cached plan must be completely intact
        check(store.read(cap,1,0,a.size())==a,"rejected write_lowrank_delta corrupted object bytes");
        check(store.structured_stats().lowrank_factor_patches==0,"rejected write_lowrank_delta bumped stats");
        auto x1=random_x(C,K,1142);
        auto j1=store.submit_gemm(cap,1,x1,K);
        complete_structured(j1,gemm_oracle(a,R,C,x1,K),K);
        check(j1->reused_preparation(),"rejected write_lowrank_delta invalidated valid cache");

        // High-rank random dense write -> clean fallback to invalidation + cold re-prepare
        std::mt19937 rng(1143);
        std::vector<uint8_t> rand_a(size_t(R)*C);
        for(auto& b:rand_a)b=uint8_t(rng()&0xFFu);
        auto cap_rand=store.write(cap,1,0,rand_a);
        check(store.structured_stats().auto_dense_lowrank_patches==0,
              "random dense write must not trigger auto_dense_lowrank_patches");
        check(store.prepared_cache_entries()==0,"random dense write must invalidate cached plan");
        auto x2=random_x(C,K,1144);
        auto j2=store.submit_gemm(cap_rand,1,x2,K);
        complete_structured(j2,gemm_oracle(rand_a,R,C,x2,K),K);
        check(!j2->reused_preparation(),"random dense write must cold re-prepare");
    }
    std::cout<<"storage structured: H10a online low-rank append, collinear merge, CoW & auto-delta PASS\n";
}


void test_h11a_plan_serialization_all_six_routes(){
    // 0. Content hash determinism & sensitivity
    {
        std::vector<uint8_t> buf(256);
        for(size_t i=0;i<buf.size();++i)buf[i]=uint8_t((i*37+11)&0xFFu);
        const uint64_t h1=nse::structured_content_hash64(buf.data(),buf.size());
        const uint64_t h2=nse::structured_content_hash64(buf.data(),buf.size());
        check(h1==h2,"structured_content_hash64 must be deterministic");
        buf[123]^=0x01u;
        const uint64_t h3=nse::structured_content_hash64(buf.data(),buf.size());
        check(h3!=h1,"structured_content_hash64 must change on single-bit flip");
        const uint64_t h_short=nse::structured_content_hash64(buf.data(),buf.size()-1);
        check(h_short!=h3,"structured_content_hash64 must change on length change");
    }

    auto verify_roundtrip=[&](const nse::StructuredDispatch& orig,
                              const std::vector<uint8_t>& dense,
                              uint32_t R,uint32_t C,uint32_t K,
                              StructuredRoute expected_route,
                              uint32_t x_seed){
        check(orig.route()==expected_route,"unexpected route in serialize_plan fixture");
        const auto blob=orig.serialize_plan();
        check(blob.size()>=72,"serialized plan too small");

        nse::StructuredDispatch rt;
        check(nse::StructuredDispatch::deserialize_plan(blob.data(),blob.size(),&rt),
              "deserialize_plan failed on valid blob");
        check(rt.route()==orig.route()&&rt.rows()==R&&rt.cols()==C&&
              rt.working_bytes()==orig.working_bytes()&&rt.stored_bytes()==orig.stored_bytes()&&
              rt.work_estimate()==orig.work_estimate(),
              "deserialized plan metadata mismatch");

        const auto x=random_x(C,K,x_seed);
        const auto y_orig=orig.gemm(x.data(),K);
        const auto y_rt=rt.gemm(x.data(),K);
        const auto y_oracle=gemm_oracle(dense,R,C,x,K);
        check(y_orig==y_oracle&&y_rt==y_orig,"deserialized plan GEMM not bit-exact");

        // Re-serialization stability
        check(rt.serialize_plan()==blob,"re-serialized plan blob diverged");

        // Truncation rejection
        nse::StructuredDispatch bad;
        check(!nse::StructuredDispatch::deserialize_plan(nullptr,blob.size(),&bad),"nullptr blob accepted");
        check(!nse::StructuredDispatch::deserialize_plan(blob.data(),0,&bad),"0-len blob accepted");
        check(!nse::StructuredDispatch::deserialize_plan(blob.data(),67,&bad),"short header accepted");
        check(!nse::StructuredDispatch::deserialize_plan(blob.data(),blob.size()-1,&bad),"truncated blob accepted");

        // Trailing byte rejection
        auto extra=blob;
        extra.push_back(0);
        check(!nse::StructuredDispatch::deserialize_plan(extra.data(),extra.size(),&bad),"trailing byte accepted");

        // Single-bit corruption rejection across header, payload, and CRC trailer
        const std::vector<size_t> flip_positions={0,4,16,60,68,blob.size()/2,blob.size()-1};
        for(size_t pos:flip_positions){
            if(pos>=blob.size())continue;
            auto corrupted=blob;
            corrupted[pos]^=0x04u;
            check(!nse::StructuredDispatch::deserialize_plan(corrupted.data(),corrupted.size(),&bad),
                  "single-bit corrupted plan blob accepted");
        }
    };

    // 1. SparseCSR
    {
        const uint32_t R=64,C=64,K=8;
        auto a=make_sparse_matrix(R,C,55,1201);
        StructuredDispatchOptions opt;opt.batch_cols=K;
        auto plan=nse::StructuredDispatch::prepare_raw(a,R,C,opt);
        verify_roundtrip(plan,a,R,C,K,StructuredRoute::SparseCSR,1301);
    }

    // 2. ExactLowRank
    {
        const uint32_t R=64,C=64,K=8;
        auto a=make_lowrank_matrix(R,C,1202);
        a[3*C+9]^=0x25u;
        StructuredDispatchOptions opt;opt.batch_cols=K;
        auto plan=nse::StructuredDispatch::prepare_raw(a,R,C,opt);
        verify_roundtrip(plan,a,R,C,K,StructuredRoute::ExactLowRank,1302);
    }

    // 3. BytePlane
    {
        const uint32_t R=64,C=64,K=8;
        std::vector<uint8_t> a(R*C,0);
        std::mt19937 rng(1203);
        for(uint32_t r=0;r<R;++r){
            for(uint32_t e=0;e<C/2;++e){
                a[r*C+2*e]=uint8_t(1+(rng()%250));
                a[r*C+2*e+1]=0x3Fu;
            }
        }
        StructuredDispatchOptions opt;opt.batch_cols=K;
        auto plan=nse::StructuredDispatch::prepare_raw(a,R,C,opt);
        verify_roundtrip(plan,a,R,C,K,StructuredRoute::BytePlane,1303);
    }

    // 4. Dictionary
    {
        const uint32_t R=64,C=64,K=4;
        std::mt19937 rng(1204);
        std::vector<uint8_t> uniq(4*C);
        for(auto& b:uniq)b=uint8_t(rng()&0xFFu);
        std::vector<uint8_t> a(R*C);
        for(uint32_t r=0;r<R;++r)std::copy_n(uniq.data()+size_t(r%4)*C,C,a.data()+size_t(r)*C);
        StructuredDispatchOptions opt;
        opt.batch_cols=K;opt.allow_lowrank=false;opt.allow_sparse=false;opt.allow_byte_plane=false;
        auto plan=nse::StructuredDispatch::prepare_raw(a,R,C,opt);
        verify_roundtrip(plan,a,R,C,K,StructuredRoute::Dictionary,1304);
    }

    // 5. Direct (coordinate-encoded PackedMatrix where Direct beats Dense)
    {
        const uint32_t R=16,C=512,K=2;
        nse::PackedMatrix packed;
        packed.logical_bytes=uint64_t(R)*C;
        packed.models.resize(1);
        packed.types={nse::kCoordinateModel};
        // High-bit + bias coordinate model: period = 256 -> tiny interval query count per row
        packed.models[0].w[0][0]=1;
        packed.models[0].w[2][1]=1;
        packed.models[0].w[5][0]=1;
        std::vector<uint8_t> plain(size_t(R)*C);
        uint8_t coded[nse::kPageSize];
        for(uint64_t at=0;at<plain.size();at+=nse::kPageSize){
            const auto n=uint32_t(std::min<uint64_t>(nse::kPageSize,plain.size()-at));
            nse::PageHead heads[nse::kBits];
            for(uint32_t b=0;b<nse::kBits;++b)heads[b]=nse::make_page_head(packed.models[0],b,at);
            for(uint32_t i=0;i<n;++i)plain[at+i]=nse::predict_page(heads,i);
            const auto meta=nse::encode_coordinate(packed.models[0],at,plain.data()+at,n,coded);
            check(meta.mode==nse::kNeural,"Direct fixture must encode as neural coordinate");
            packed.pages.push_back({packed.payload.size(),meta.size,1u,meta.crc,0});
            if(meta.size)packed.payload.insert(packed.payload.end(),coded,coded+meta.size);
        }
        StructuredDispatchOptions opt;
        opt.batch_cols=K;
        opt.allow_lowrank=false;opt.allow_sparse=false;opt.allow_byte_plane=false;opt.allow_dictionary=false;
        auto plan=nse::StructuredDispatch::prepare(packed,R,C,opt);
        verify_roundtrip(plan,plain,R,C,K,StructuredRoute::Direct,1305);
    }

    // 6. Dense
    {
        const uint32_t R=32,C=64,K=4;
        std::mt19937 rng(1206);
        std::vector<uint8_t> a(R*C);
        for(auto& b:a)b=uint8_t(rng()&0xFFu);
        StructuredDispatchOptions opt;opt.batch_cols=K;
        auto plan=nse::StructuredDispatch::prepare_raw(a,R,C,opt);
        verify_roundtrip(plan,a,R,C,K,StructuredRoute::Dense,1306);
    }
    std::cout<<"storage structured: H11a binary plan serialization round-trip & corruption rejection (all 6 routes) PASS\n";
}

void test_h11a_persistent_plan_sidecar(){
    TemporaryDirectory temp;
    const std::string sidecar_path=(temp.path/"plans.nses").string();
    const uint32_t R=64,C=64,K=8;

    auto m_sparse=make_sparse_matrix(R,C,50,1401);
    auto m_lr=make_lowrank_matrix(R,C,1402);
    std::vector<uint8_t> m_bp(R*C,0);
    {
        std::mt19937 rng(1403);
        for(uint32_t r=0;r<R;++r){
            for(uint32_t e=0;e<C/2;++e){
                m_bp[r*C+2*e]=uint8_t(1+(rng()%250));
                m_bp[r*C+2*e+1]=0x3Fu;
            }
        }
    }
    const auto x1=random_x(C,K,1410);
    const auto x2=random_x(C,K,1411);

    // Cold service: warm 3 plans and save sidecar
    {
        StorageService store1(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto c_sp=store1.create_bytes(m_sparse,R,C,1);
        auto c_lr=store1.create_bytes(m_lr,R,C,1);
        auto c_bp=store1.create_bytes(m_bp,R,C,1);
        auto j1=store1.submit_gemm(c_sp,1,x1,K);complete_structured(j1,gemm_oracle(m_sparse,R,C,x1,K),K);
        auto j2=store1.submit_gemm(c_lr,1,x1,K);complete_structured(j2,gemm_oracle(m_lr,R,C,x1,K),K);
        auto j3=store1.submit_gemm(c_bp,1,x1,K);complete_structured(j3,gemm_oracle(m_bp,R,C,x1,K),K);
        check(j1->structured_route()==StructuredRoute::SparseCSR,"sidecar fixture 1 not SparseCSR");
        check(j2->structured_route()==StructuredRoute::ExactLowRank,"sidecar fixture 2 not ExactLowRank");
        check(j3->structured_route()==StructuredRoute::BytePlane,"sidecar fixture 3 not BytePlane");

        const size_t saved=store1.save_plan_cache(sidecar_path);
        check(saved==3,"save_plan_cache should save all 3 cached plans");
    }

    // Simulated restart: fresh StorageService with same tensors (in different order!)
    {
        StorageService store2(make_options(4ull<<20,4ull<<20,2ull<<20));
        auto c_bp=store2.create_bytes(m_bp,R,C,1);
        auto c_sp=store2.create_bytes(m_sparse,R,C,1);
        auto c_lr=store2.create_bytes(m_lr,R,C,1);

        const size_t loaded=store2.load_plan_cache(sidecar_path);
        check(loaded==3,"load_plan_cache should restore all 3 plans");
        check(store2.structured_stats().sidecar_loaded_plans==3,"sidecar_loaded_plans stat mismatch");
        check(store2.prepared_cache_entries()==3,"prepared_cache_entries after sidecar load mismatch");

        // First submit_gemm on every handle must immediately hit cache with bit-exact parity!
        auto j_bp=store2.submit_gemm(c_bp,1,x2,K);
        complete_structured(j_bp,gemm_oracle(m_bp,R,C,x2,K),K);
        check(j_bp->reused_preparation()&&j_bp->structured_route()==StructuredRoute::BytePlane,
              "BytePlane plan not reused after sidecar load");

        auto j_sp=store2.submit_gemm(c_sp,1,x2,K);
        complete_structured(j_sp,gemm_oracle(m_sparse,R,C,x2,K),K);
        check(j_sp->reused_preparation()&&j_sp->structured_route()==StructuredRoute::SparseCSR,
              "SparseCSR plan not reused after sidecar load");

        auto j_lr=store2.submit_gemm(c_lr,1,x2,K);
        complete_structured(j_lr,gemm_oracle(m_lr,R,C,x2,K),K);
        check(j_lr->reused_preparation()&&j_lr->structured_route()==StructuredRoute::ExactLowRank,
              "ExactLowRank plan not reused after sidecar load");
    }

    // Tampered / truncated / missing sidecar rejection (no partial corrupt cache)
    {
        StorageService store3(make_options(4ull<<20,4ull<<20,2ull<<20));
        (void)store3.create_bytes(m_sparse,R,C,1);
        (void)store3.create_bytes(m_lr,R,C,1);

        // Missing file
        check(store3.load_plan_cache((temp.path/"does_not_exist.nses").string())==0,
              "missing sidecar must return 0");

        // Read original bytes and flip a single bit in the middle
        std::vector<uint8_t> raw;
        {
            std::ifstream ifs(sidecar_path,std::ios::binary|std::ios::ate);
            const size_t sz=size_t(ifs.tellg());
            ifs.seekg(0,std::ios::beg);
            raw.resize(sz);
            ifs.read(reinterpret_cast<char*>(raw.data()),std::streamsize(sz));
        }
        const std::string bad_path=(temp.path/"tampered.nses").string();
        {
            auto tampered=raw;
            tampered[tampered.size()/2]^=0x10u;
            std::ofstream ofs(bad_path,std::ios::binary|std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(tampered.data()),std::streamsize(tampered.size()));
        }
        check(store3.load_plan_cache(bad_path)==0,"tampered sidecar must return 0");
        check(store3.prepared_cache_entries()==0&&store3.structured_stats().sidecar_loaded_plans==0,
              "tampered sidecar polluted cache or stats");

        // Truncated sidecar
        const std::string trunc_path=(temp.path/"trunc.nses").string();
        {
            std::ofstream ofs(trunc_path,std::ios::binary|std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(raw.data()),std::streamsize(raw.size()-5));
        }
        check(store3.load_plan_cache(trunc_path)==0,"truncated sidecar must return 0");
        check(store3.prepared_cache_entries()==0,"truncated sidecar polluted cache");
    }
    std::cout<<"storage structured: H11a persistent binary plan sidecar save/load & tamper rejection PASS\n";
}

void test_h11a_cross_handle_content_dedup(){
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
    const uint32_t R=64,C=64,K=8;
    const auto x1=random_x(C,K,1501);
    const auto x2=random_x(C,K,1502);

    // 1. Identical ExactLowRank handles
    auto lr_bytes=make_lowrank_matrix(R,C,1503);
    auto cap_lr1=store.create_bytes(lr_bytes,R,C,1);
    auto cap_lr2=store.create_bytes(lr_bytes,R,C,1);
    check(cap_lr1.handle!=cap_lr2.handle,"handles must be distinct");

    auto j_lr1=store.submit_gemm(cap_lr1,1,x1,K);
    complete_structured(j_lr1,gemm_oracle(lr_bytes,R,C,x1,K),K);
    check(!j_lr1->reused_preparation()&&j_lr1->structured_route()==StructuredRoute::ExactLowRank,
          "handle 1 cold ExactLowRank should miss");
    const uint64_t charge_after_lr1=store.prepared_cache_charge();
    check(charge_after_lr1>0,"charge after handle 1 must be positive");

    auto j_lr2=store.submit_gemm(cap_lr2,1,x2,K);
    complete_structured(j_lr2,gemm_oracle(lr_bytes,R,C,x2,K),K);
    check(j_lr2->reused_preparation(),"handle 2 with identical ExactLowRank bytes must dedup-hit");
    check(j_lr2->structured_route()==StructuredRoute::ExactLowRank,"handle 2 dedup route mismatch");
    check(store.structured_stats().content_dedup_hits==1,"expected content_dedup_hits == 1");
    check(store.prepared_cache_charge()==charge_after_lr1,
          "cross-handle dedup must incur 0 duplicate plan RAM charge");

    // 2. Identical SparseCSR handles
    auto sp_bytes=make_sparse_matrix(R,C,48,1504);
    auto cap_sp1=store.create_bytes(sp_bytes,R,C,1);
    auto cap_sp2=store.create_bytes(sp_bytes,R,C,1);
    auto j_sp1=store.submit_gemm(cap_sp1,1,x1,K);
    complete_structured(j_sp1,gemm_oracle(sp_bytes,R,C,x1,K),K);
    check(!j_sp1->reused_preparation()&&j_sp1->structured_route()==StructuredRoute::SparseCSR,
          "handle 1 cold SparseCSR should miss");
    const uint64_t charge_after_sp1=store.prepared_cache_charge();

    auto j_sp2=store.submit_gemm(cap_sp2,1,x2,K);
    complete_structured(j_sp2,gemm_oracle(sp_bytes,R,C,x2,K),K);
    check(j_sp2->reused_preparation(),"handle 2 with identical SparseCSR bytes must dedup-hit");
    check(store.structured_stats().content_dedup_hits==2,"expected content_dedup_hits == 2");
    check(store.prepared_cache_charge()==charge_after_sp1,
          "SparseCSR dedup must incur 0 duplicate plan RAM charge");

    // 3. Erasing handle 1 must transfer charge to handle 2 and keep handle 2 hot!
    store.erase(cap_lr1,1);
    check(store.prepared_cache_charge()==charge_after_sp1,
          "erasing handle 1 should transfer shared plan charge to handle 2");
    auto x3=random_x(C,K,1505);
    auto j_lr2_hot=store.submit_gemm(cap_lr2,1,x3,K);
    complete_structured(j_lr2_hot,gemm_oracle(lr_bytes,R,C,x3,K),K);
    check(j_lr2_hot->reused_preparation(),"handle 2 must stay hot after erasing handle 1");
    std::cout<<"storage structured: H11a cross-handle content-addressed plan deduplication PASS\n";
}

void test_h11a_execute_multi_gemm(){
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
    const uint32_t C=64,K=8;
    const uint32_t R_q=64,R_k=32,R_v=48;

    auto w_q=make_lowrank_matrix(R_q,C,1601);
    auto w_k=make_sparse_matrix(R_k,C,28,1602);
    std::vector<uint8_t> w_v(R_v*C,0);
    {
        std::mt19937 rng(1603);
        for(uint32_t r=0;r<R_v;++r){
            for(uint32_t e=0;e<C/2;++e){
                w_v[r*C+2*e]=uint8_t(1+(rng()%250));
                w_v[r*C+2*e+1]=0x3Fu;
            }
        }
    }

    auto cap_q=store.create_bytes(w_q,R_q,C,1);
    auto cap_k=store.create_bytes(w_k,R_k,C,1);
    auto cap_v=store.create_bytes(w_v,R_v,C,1);
    const std::vector<StorageCapability> qkv={cap_q,cap_k,cap_v};

    // Cold execute_multi_gemm
    const auto x1=random_x(C,K,1610);
    const auto res1=store.execute_multi_gemm(qkv,1,x1,K);
    check(res1.outputs.size()==3&&res1.routes.size()==3&&res1.stats.size()==3,"multi_gemm result size mismatch");
    check(res1.cache_hits==0,"cold multi_gemm should report 0 cache hits");
    check(res1.routes[0]==StructuredRoute::ExactLowRank,"Q projection route mismatch");
    check(res1.routes[1]==StructuredRoute::SparseCSR,"K projection route mismatch");
    check(res1.routes[2]==StructuredRoute::BytePlane,"V projection route mismatch");
    check(res1.outputs[0]==gemm_oracle(w_q,R_q,C,x1,K),"Q cold multi_gemm output mismatch");
    check(res1.outputs[1]==gemm_oracle(w_k,R_k,C,x1,K),"K cold multi_gemm output mismatch");
    check(res1.outputs[2]==gemm_oracle(w_v,R_v,C,x1,K),"V cold multi_gemm output mismatch");
    check(store.structured_stats().multi_gemm_calls==1&&store.structured_stats().multi_gemm_projections==3,
          "multi_gemm stats mismatch after cold call");

    // Hot execute_multi_gemm with fresh shared_input -> 3/3 cache hits + bit-exact parity vs independent submit_gemm
    const auto x2=random_x(C,K,1611);
    const auto res2=store.execute_multi_gemm(qkv,1,x2,K);
    check(res2.cache_hits==3,"hot multi_gemm must hit all 3 cached projections");
    check(res2.routes==res1.routes,"hot multi_gemm routes diverged");
    check(store.structured_stats().multi_gemm_calls==2&&store.structured_stats().multi_gemm_projections==6,
          "multi_gemm stats mismatch after hot call");

    auto jq=store.submit_gemm(cap_q,1,x2,K);complete_structured(jq,res2.outputs[0],K);
    auto jk=store.submit_gemm(cap_k,1,x2,K);complete_structured(jk,res2.outputs[1],K);
    auto jv=store.submit_gemm(cap_v,1,x2,K);complete_structured(jv,res2.outputs[2],K);
    check(jq->reused_preparation()&&jk->reused_preparation()&&jv->reused_preparation(),
          "independent submit_gemm should also reuse multi_gemm cached plans");

    // Validation & rejection checks
    rejects([&]{(void)store.execute_multi_gemm({},1,x2,K);},"empty caps accepted");
    rejects([&]{(void)store.execute_multi_gemm(qkv,1,x2,0);},"zero k_cols accepted");
    rejects([&]{(void)store.execute_multi_gemm(qkv,1,std::vector<uint8_t>(C*K-1),K);},"short shared_input accepted");
    rejects([&]{(void)store.execute_multi_gemm(qkv,99,x2,K);},"wrong caller ASID accepted");

    // Dimension mismatch: 32x32 projection mixed with 64-col projections
    auto w_bad=make_sparse_matrix(32,32,10,1604);
    auto cap_bad=store.create_bytes(w_bad,32,32,1);
    rejects([&]{(void)store.execute_multi_gemm({cap_q,cap_bad},1,x2,K);},"cols dimension mismatch accepted");

    // Revoked / stale capability rejected
    auto guest_k=store.grant(cap_k,1,7,nse::Compute);
    auto guest_q=store.grant(cap_q,1,7,nse::Compute);
    store.revoke(cap_k,1,7);
    rejects([&]{(void)store.execute_multi_gemm({guest_q,guest_k},7,x2,K);},"revoked capability accepted in multi_gemm");
    check(store.structured_stats().multi_gemm_calls==2,"rejected multi_gemm must not bump multi_gemm_calls");
    std::cout<<"storage structured: H11a execute_multi_gemm shared-input QKV & validation PASS\n";
}

std::vector<int64_t> fused_mlp_oracle(const std::vector<uint8_t>& w1,uint32_t m1,uint32_t n1,
                                      const std::vector<uint8_t>& w2,uint32_t m2,
                                      const std::vector<uint8_t>& x,uint32_t k_cols,
                                      uint32_t requant_shift,bool apply_relu){
    const auto h_i64=gemm_oracle(w1,m1,n1,x,k_cols);
    std::vector<uint8_t> h_u8(h_i64.size());
    for(size_t i=0;i<h_i64.size();++i){
        int64_t v=h_i64[i];
        if(apply_relu&&v<0)v=0;
        const int64_t q=v>>requant_shift;
        const int64_t clamped=std::clamp<int64_t>(q,int64_t(-128),int64_t(127));
        h_u8[i]=static_cast<uint8_t>(static_cast<int8_t>(clamped));
    }
    return gemm_oracle(w2,m2,m1,h_u8,k_cols);
}

void test_h12a_shared_basis_vx_cache(){
    const uint32_t R=64,C=64,K=8;
    // Shared rank-2 right basis V (C x 2) with bounded entries in [-4, 4] and strong orthogonal pivots at cols 0, 1
    std::mt19937 rng(2101);
    std::vector<int32_t> v_shared(size_t(C)*2,0);
    for(uint32_t j=0;j<C;++j){
        v_shared[size_t(j)*2]=int32_t(int(rng()%9)-4);
        v_shared[size_t(j)*2+1]=int32_t(int(rng()%9)-4);
    }
    v_shared[0]=5;v_shared[1]=0;
    v_shared[2]=0;v_shared[3]=5;

    // Build 3 distinct ExactLowRank matrices sharing the exact same V basis, with distinct U and distinct sparse residuals R
    auto make_shared_v_matrix=[&](uint32_t u_seed,uint32_t res_row_base){
        std::mt19937 ur(u_seed);
        std::vector<uint8_t> a(size_t(R)*C,0);
        for(uint32_t i=0;i<R;++i){
            int32_t u0=0,u1=0;
            if(i==0){u0=10;u1=0;}
            else if(i==1){u0=0;u1=10;}
            else{
                u0=int32_t(int(ur()%5)-2);
                u1=int32_t(int(ur()%5)-2);
            }
            for(uint32_t j=0;j<C;++j){
                const int32_t val=u0*v_shared[size_t(j)*2]+u1*v_shared[size_t(j)*2+1];
                a[size_t(i)*C+j]=nse::struct_detail::from_i8(val);
            }
        }
        // Distinct sparse residuals on rows >= 2 (small magnitude so rows 0, 1 remain the exact pivots)
        for(uint32_t t=0;t<12;++t){
            const uint32_t r=res_row_base+(t*3)%(R-2);
            const uint32_t c=(t*5+res_row_base)%C;
            const int32_t cur=int32_t(nse::struct_detail::to_i8(a[size_t(r)*C+c]));
            const int32_t delta=(t%2==0)?11:-11;
            a[size_t(r)*C+c]=nse::struct_detail::from_i8(std::clamp<int32_t>(cur+delta,-128,127));
        }
        return a;
    };

    const auto w0=make_shared_v_matrix(2102,2);
    const auto w1=make_shared_v_matrix(2103,5);
    const auto w2=make_shared_v_matrix(2104,9);
    check(w0!=w1&&w1!=w2&&w0!=w2,"shared-V fixtures must be distinct matrices");

    StructuredDispatchOptions opts;
    opts.max_rank=2;
    opts.batch_cols=K;

    // Unit-level verification on StructuredDispatch & ExactLowRankMatrix
    {
        auto d0=nse::StructuredDispatch::prepare_raw(w0,R,C,opts);
        auto d1=nse::StructuredDispatch::prepare_raw(w1,R,C,opts);
        check(d0.route()==StructuredRoute::ExactLowRank&&d1.route()==StructuredRoute::ExactLowRank,
              "shared-V unit fixtures must select ExactLowRank");
        check(d0.lowrank_v_basis_hash64()!=0,"ExactLowRank v_basis_hash64 must be non-zero");
        check(d0.lowrank_v_basis_hash64()==d1.lowrank_v_basis_hash64(),"shared-V hashes must match");
        check(d0.shares_lowrank_v_basis(d1),"shared-V plans must satisfy shares_lowrank_v_basis");

        auto sp=nse::StructuredDispatch::prepare_raw(make_sparse_matrix(R,C,40,2105),R,C,opts);
        check(sp.lowrank_v_basis_hash64()==0,"non-ExactLowRank v_basis_hash64 must be 0");
        check(!d0.shares_lowrank_v_basis(sp),"ExactLowRank must not share basis with SparseCSR");

        for(uint32_t kk:{1u,K}){
            const auto x=random_x(C,kk,2110+kk);
            std::vector<int64_t> z_rk;
            d0.compute_lowrank_vx(reinterpret_cast<const int8_t*>(x.data()),kk,&z_rk);
            std::vector<int64_t> y1_pre(size_t(R)*kk,0);
            d1.gemm_i8_i64_with_precomputed_z(reinterpret_cast<const int8_t*>(x.data()),kk,z_rk.data(),y1_pre.data());
            check(y1_pre==d1.gemm(x.data(),kk),"precomputed-Z GEMM must be bit-exact with standard gemm");
            check(y1_pre==gemm_oracle(w1,R,C,x,kk),"precomputed-Z GEMM must match dense oracle");
        }
    }

    // Service E2E verification in execute_multi_gemm
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
    auto cap0=store.create_bytes(w0,R,C,1);
    auto cap1=store.create_bytes(w1,R,C,1);
    auto cap2=store.create_bytes(w2,R,C,1);
    const std::vector<StorageCapability> caps={cap0,cap1,cap2};

    const auto x1=random_x(C,K,2120);
    const auto res1=store.execute_multi_gemm(caps,1,x1,K,opts);
    check(res1.routes[0]==StructuredRoute::ExactLowRank&&
          res1.routes[1]==StructuredRoute::ExactLowRank&&
          res1.routes[2]==StructuredRoute::ExactLowRank,
          "all 3 shared-V projections must use ExactLowRank");
    check(res1.shared_vx_hits==2,"expected shared_vx_hits == 2 across 3 shared-V projections");
    check(store.structured_stats().shared_vx_cache_hits==2,"expected structured_stats().shared_vx_cache_hits == 2");
    check(res1.stats[0].factor_proj_macs>0&&res1.stats[1].factor_proj_macs==0&&res1.stats[2].factor_proj_macs==0,
          "reused projections must skip V*X projection MACs");
    check(res1.outputs[0]==gemm_oracle(w0,R,C,x1,K),"proj 0 shared-V output mismatch");
    check(res1.outputs[1]==gemm_oracle(w1,R,C,x1,K),"proj 1 shared-V output mismatch");
    check(res1.outputs[2]==gemm_oracle(w2,R,C,x1,K),"proj 2 shared-V output mismatch");

    // Hot call with fresh input: both plan cache hits == 3 and shared_vx_hits == 2
    const auto x2=random_x(C,K,2121);
    const auto res2=store.execute_multi_gemm(caps,1,x2,K,opts);
    check(res2.cache_hits==3,"hot shared-V multi_gemm must hit all 3 plans");
    check(res2.shared_vx_hits==2,"hot shared-V multi_gemm must hit shared V*X cache twice");
    check(store.structured_stats().shared_vx_cache_hits==4,"cumulative shared_vx_cache_hits mismatch");
    check(res2.outputs[0]==gemm_oracle(w0,R,C,x2,K),"hot proj 0 output mismatch");
    check(res2.outputs[1]==gemm_oracle(w1,R,C,x2,K),"hot proj 1 output mismatch");
    check(res2.outputs[2]==gemm_oracle(w2,R,C,x2,K),"hot proj 2 output mismatch");
    std::cout<<"storage structured: H12a shared-basis low-rank V*X cache in execute_multi_gemm PASS\n";
}

void test_h12a_execute_fused_mlp(){
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));
    const uint32_t N_in=64,N_hid=48,N_out=32,K=8;

    // Case 1: ExactLowRank W1 (48x64) + SparseCSR W2 (32x48)
    const auto w1_lr=make_lowrank_matrix(N_hid,N_in,2201);
    const auto w2_sp=make_sparse_matrix(N_out,N_hid,40,2202);
    auto cap_w1_lr=store.create_bytes(w1_lr,N_hid,N_in,1);
    auto cap_w2_sp=store.create_bytes(w2_sp,N_out,N_hid,1);

    const auto x1=random_x(N_in,K,2210);
    const auto r_cold_relu=store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,1,x1,K,4,true);
    check(r_cold_relu.route_w1==StructuredRoute::ExactLowRank,"MLP case 1 W1 route mismatch");
    check(r_cold_relu.route_w2==StructuredRoute::SparseCSR,"MLP case 1 W2 route mismatch");
    check(r_cold_relu.cache_hits==0,"cold fused_mlp must report 0 cache hits");
    check(r_cold_relu.output==fused_mlp_oracle(w1_lr,N_hid,N_in,w2_sp,N_out,x1,K,4,true),
          "MLP case 1 (ReLU=true) output mismatch vs dense oracle");
    check(store.structured_stats().fused_mlp_calls==1,"fused_mlp_calls mismatch after call 1");

    // Hot call with apply_relu = false and different requant_shift
    const auto x2=random_x(N_in,K,2211);
    const auto r_hot_norelu=store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,1,x2,K,2,false);
    check(r_hot_norelu.cache_hits==2,"hot fused_mlp must hit both cached weight plans");
    check(r_hot_norelu.route_w1==StructuredRoute::ExactLowRank&&r_hot_norelu.route_w2==StructuredRoute::SparseCSR,
          "hot MLP case 1 routes diverged");
    check(r_hot_norelu.output==fused_mlp_oracle(w1_lr,N_hid,N_in,w2_sp,N_out,x2,K,2,false),
          "MLP case 1 (ReLU=false) output mismatch vs dense oracle");
    check(store.structured_stats().fused_mlp_calls==2,"fused_mlp_calls mismatch after call 2");

    // Case 2: BytePlane W1 (48x64) + ExactLowRank W2 (32x48)
    std::vector<uint8_t> w1_bp(size_t(N_hid)*N_in,0);
    {
        std::mt19937 rng(2203);
        for(uint32_t r=0;r<N_hid;++r){
            for(uint32_t e=0;e<N_in/2;++e){
                w1_bp[size_t(r)*N_in+2*e]=uint8_t(1+(rng()%250));
                w1_bp[size_t(r)*N_in+2*e+1]=0x3Fu;
            }
        }
    }
    const auto w2_lr=make_lowrank_matrix(N_out,N_hid,2204);
    auto cap_w1_bp=store.create_bytes(w1_bp,N_hid,N_in,1);
    auto cap_w2_lr=store.create_bytes(w2_lr,N_out,N_hid,1);

    const auto r2_relu=store.execute_fused_mlp(cap_w1_bp,cap_w2_lr,1,x1,K,4,true);
    check(r2_relu.route_w1==StructuredRoute::BytePlane,"MLP case 2 W1 route mismatch");
    check(r2_relu.route_w2==StructuredRoute::ExactLowRank,"MLP case 2 W2 route mismatch");
    check(r2_relu.cache_hits==0,"cold MLP case 2 must report 0 cache hits");
    check(r2_relu.output==fused_mlp_oracle(w1_bp,N_hid,N_in,w2_lr,N_out,x1,K,4,true),
          "MLP case 2 (ReLU=true) output mismatch vs dense oracle");

    const auto r2_norelu=store.execute_fused_mlp(cap_w1_bp,cap_w2_lr,1,x2,K,3,false);
    check(r2_norelu.cache_hits==2,"hot MLP case 2 must hit both cached weight plans");
    check(r2_norelu.output==fused_mlp_oracle(w1_bp,N_hid,N_in,w2_lr,N_out,x2,K,3,false),
          "MLP case 2 (ReLU=false) output mismatch vs dense oracle");
    check(store.structured_stats().fused_mlp_calls==4,"fused_mlp_calls mismatch after call 4");

    // Validation & shape-mismatch rejection checks
    auto cap_bad_w2=store.create_bytes(make_sparse_matrix(16,32,12,2205),16,32,1); // cols=32 != w1.rows=48
    rejects([&]{(void)store.execute_fused_mlp(cap_w1_lr,cap_bad_w2,1,x1,K);},"w2.cols != w1.rows accepted");
    rejects([&]{(void)store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,1,std::vector<uint8_t>(N_in*K-1),K);},
            "input_x size mismatch accepted");
    rejects([&]{(void)store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,1,x1,0);},"zero k_cols accepted");
    rejects([&]{(void)store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,1,x1,K,63);},"requant_shift >= 63 accepted");
    rejects([&]{(void)store.execute_fused_mlp(cap_w1_lr,cap_w2_sp,99,x1,K);},"wrong caller ASID accepted");
    check(store.structured_stats().fused_mlp_calls==4,"rejected fused_mlp must not bump fused_mlp_calls");
    std::cout<<"storage structured: H12a zero-decompression 2-layer execute_fused_mlp PASS\n";
}

void test_h12a_compact_drifted_plans(){
    const uint32_t R=64,C=64,K=8;
    StorageService store(make_options(4ull<<20,4ull<<20,2ull<<20));

    // Create a bounded rank-2 ExactLowRank matrix
    std::mt19937 rng(2301);
    std::vector<int32_t> u0(R),u1(R),v0(C),v1(C);
    for(auto& e:u0)e=int32_t(int(rng()%3)-1);
    for(auto& e:u1)e=int32_t(int(rng()%3)-1);
    for(auto& e:v0)e=int32_t(int(rng()%3)-1);
    for(auto& e:v1)e=int32_t(int(rng()%3)-1);
    u0[0]=2;v0[0]=2;u1[1]=2;v1[1]=2;
    std::vector<uint8_t> a(size_t(R)*C);
    for(uint32_t i=0;i<R;++i){
        for(uint32_t j=0;j<C;++j){
            a[size_t(i)*C+j]=nse::struct_detail::from_i8(u0[i]*v0[j]+u1[i]*v1[j]);
        }
    }

    auto cap=store.create_bytes(a,R,C,1);
    const auto x0=random_x(C,K,2302);
    auto j0=store.submit_gemm(cap,1,x0,K);
    complete_structured(j0,gemm_oracle(a,R,C,x0,K),K);
    check(j0->structured_route()==StructuredRoute::ExactLowRank,"drift test fixture must start ExactLowRank");
    check(store.compact_drifted_plans(8,0.08)==0,"clean rank-2 plan must not be compacted");
    check(store.structured_stats().drift_compactions==0,"drift_compactions must stay 0 when nothing drifted");

    // Apply 7 non-collinear rank-1 updates so cached plan rank drifts past threshold (2 + 7 = 9 > 8)
    for(uint32_t step=0;step<7;++step){
        std::vector<int32_t> du(R,0),dv(C,0);
        for(uint32_t i=0;i<R;++i)du[i]=((i+step)%5==0)?1:(((i+step)%7==0)?-1:0);
        for(uint32_t j=0;j<C;++j)dv[j]=((j+step*2)%5==0)?1:(((j+step*2)%7==0)?-1:0);
        du[2+step]=1;
        dv[2+step]=1;
        for(uint32_t i=0;i<R;++i){
            for(uint32_t j=0;j<C;++j){
                const int32_t v=int32_t(nse::struct_detail::to_i8(a[size_t(i)*C+j]))+du[i]*dv[j];
                check(v>=-128&&v<=127,"drift fixture overflow");
                a[size_t(i)*C+j]=nse::struct_detail::from_i8(v);
            }
        }
        nse::ExactLowRankLowRankPatchConfig cfg{};
        cfg.max_rank=16;
        cap=store.write_lowrank_delta(cap,1,1,du.data(),dv.data(),cfg);
    }

    // Verify rank actually drifted > 8 before compaction
    const auto x_pre=random_x(C,K,2310);
    auto j_pre=store.submit_gemm(cap,1,x_pre,K);
    complete_structured(j_pre,gemm_oracle(a,R,C,x_pre,K),K);
    check(j_pre->reused_preparation(),"drifted patched plan should still be in cache before compaction");
    const uint64_t pre_rank=j_pre->gemm_stats().factor_proj_macs/(uint64_t(C)*K);
    check(pre_rank>8,"expected rank to drift > 8 before compaction");

    // Pin a Prepared job on the pre-compaction plan to verify CoW immutability during compaction
    const auto x_cow=random_x(C,K,2311);
    auto j_cow=store.submit_gemm(cap,1,x_cow,K);
    j_cow->step();
    check(j_cow->status()==JobStatus::Prepared&&j_cow->reused_preparation(),
          "j_cow must prepare on drifted plan before compaction");

    // Run adaptive plan-cache drift compaction
    const size_t compacted=store.compact_drifted_plans(8,0.08);
    check(compacted>=1,"compact_drifted_plans must compact drifted plan");
    check(store.structured_stats().drift_compactions>=1,"drift_compactions stat must increment");
    check(store.prepared_cache_entries()==1,"compacted plan must remain in cache");
    check(store.prepared_cache_charge()>0,"prepared_cache_charge must remain positive after compaction");

    // Post-compaction submit_gemm must be a cache hit and 100% bit-exact
    const auto x_post=random_x(C,K,2312);
    auto j_post=store.submit_gemm(cap,1,x_post,K);
    complete_structured(j_post,gemm_oracle(a,R,C,x_post,K),K);
    check(j_post->reused_preparation(),"post-compaction submit_gemm must be a cache hit");

    // Pinned pre-compaction job must still finish cleanly with bit-exact output (CoW immutability)
    j_cow->step();
    check(j_cow->status()==JobStatus::Computed,"j_cow compute failed after compaction");
    j_cow->step();
    check(j_cow->status()==JobStatus::Completed&&j_cow->result()==gemm_oracle(a,R,C,x_cow,K),
          "j_cow output corrupted by compaction");

    // Also test residual-ratio drift trigger on a fresh ExactLowRank handle
    {
        auto b=make_lowrank_matrix(R,C,2320);
        auto cap_b=store.create_bytes(b,R,C,1);
        auto jb0=store.submit_gemm(cap_b,1,x0,K);
        complete_structured(jb0,gemm_oracle(b,R,C,x0,K),K);
        check(jb0->structured_route()==StructuredRoute::ExactLowRank,"residual drift fixture must be ExactLowRank");

        // Mutate 60 entries (~1.46% > 1% threshold) via sparse write
        std::vector<uint8_t> sp_patch(60);
        for(size_t i=0;i<sp_patch.size();++i)sp_patch[i]=uint8_t(b[128+i]^0x1Fu);
        std::copy(sp_patch.begin(),sp_patch.end(),b.begin()+128);
        cap_b=store.write(cap_b,1,128,sp_patch);

        const uint64_t prev_comp=store.structured_stats().drift_compactions;
        const size_t res_comp=store.compact_drifted_plans(8,0.01);
        check(res_comp>=1,"compact_drifted_plans must trigger on residual ratio drift");
        check(store.structured_stats().drift_compactions==prev_comp+res_comp,"drift_compactions mismatch");

        auto jb1=store.submit_gemm(cap_b,1,x_post,K);
        complete_structured(jb1,gemm_oracle(b,R,C,x_post,K),K);
        check(jb1->reused_preparation(),"post residual-compaction submit_gemm must be a cache hit");
    }
    std::cout<<"storage structured: H12a adaptive plan-cache drift compaction PASS\n";
}


const char* route_label(StructuredRoute r){
    switch(r){
        case StructuredRoute::SparseCSR: return "SparseCSR";
        case StructuredRoute::ExactLowRank: return "ExactLowRank";
        case StructuredRoute::BytePlane: return "BytePlane";
        case StructuredRoute::Direct: return "Direct";
        case StructuredRoute::Dictionary: return "Dictionary";
        case StructuredRoute::Dense: return "Dense";
    }
    return "Unknown";
}

void test_h13a_compressed_kv_prefill_and_direct_attention(){
    StorageService store(make_options(8ull<<20,8ull<<20,4ull<<20));
    const uint32_t max_seq=256,prefill_seq=128,d_head=64,q_tokens=4;

    const auto k_prefill=make_lowrank_matrix(prefill_seq,d_head,2401);
    const auto v_prefill=make_sparse_matrix(prefill_seq,d_head,300,2402);

    nse::KvCacheConfig cfg{};
    cfg.max_seq_len=max_seq;
    cfg.d_head=d_head;
    cfg.caller_asid=1;
    cfg.dispatch_opts.batch_cols=q_tokens;

    nse::CompressedKvCache kv(store,cfg);
    kv.prefill(k_prefill,v_prefill,prefill_seq);
    check(kv.active_seq_len()==prefill_seq,"prefill active_seq_len mismatch");

    // 1. Cold dense causal attention
    const auto q1=random_x(d_head,q_tokens,2410);
    nse::KvAttentionConfig dense_causal{};
    dense_causal.causal=true;
    dense_causal.apply_relu=true;
    dense_causal.shift_right=4;
    dense_causal.top_k=0;

    const auto r_cold=kv.attend(q1,q_tokens,dense_causal);
    const auto ref_cold=nse::dense_kv_attention_reference(
        k_prefill,v_prefill,prefill_seq,d_head,q1,q_tokens,dense_causal);
    check(r_cold.active_seq_len==prefill_seq,"cold attend active_seq_len mismatch");
    check(r_cold.route_k!=StructuredRoute::Dense&&r_cold.route_v!=StructuredRoute::Dense,
          "H13a prefill K and V_T must use non-Dense compressed routes");
    check(r_cold.zero_dense_kv_decompression,"expected zero_dense_kv_decompression=true");
    check(!r_cold.k_cache_hit&&!r_cold.v_cache_hit,"cold attend should not report cache hits");
    check(r_cold.scores_i64==ref_cold.scores_i64,"cold causal scores_i64 mismatch vs dense reference");
    check(r_cold.context_i64==ref_cold.context_i64,"cold causal context_i64 mismatch vs dense reference");

    // 2. Hot causal top_k=16 sparse attention
    const auto q2=random_x(d_head,q_tokens,2411);
    nse::KvAttentionConfig topk_causal{};
    topk_causal.causal=true;
    topk_causal.apply_relu=true;
    topk_causal.shift_right=4;
    topk_causal.top_k=16;

    const auto r_hot_topk=kv.attend(q2,q_tokens,topk_causal);
    const auto ref_hot_topk=nse::dense_kv_attention_reference(
        k_prefill,v_prefill,prefill_seq,d_head,q2,q_tokens,topk_causal);
    check(r_hot_topk.k_cache_hit&&r_hot_topk.v_cache_hit,"hot attend must hit both K and V_T plans");
    check(r_hot_topk.zero_dense_kv_decompression,"hot attend lost compressed route");
    check(r_hot_topk.scores_i64==ref_hot_topk.scores_i64,"hot top_k=16 scores_i64 mismatch vs dense reference");
    check(r_hot_topk.context_i64==ref_hot_topk.context_i64,"hot top_k=16 context_i64 mismatch vs dense reference");

    // 3. Hot non-causal signed (ReLU=false) attention
    const auto q3=random_x(d_head,q_tokens,2412);
    nse::KvAttentionConfig noncausal_signed{};
    noncausal_signed.causal=false;
    noncausal_signed.apply_relu=false;
    noncausal_signed.shift_right=5;
    noncausal_signed.top_k=0;

    const auto r_hot_nc=kv.attend(q3,q_tokens,noncausal_signed);
    const auto ref_hot_nc=nse::dense_kv_attention_reference(
        k_prefill,v_prefill,prefill_seq,d_head,q3,q_tokens,noncausal_signed);
    check(r_hot_nc.k_cache_hit&&r_hot_nc.v_cache_hit,"hot non-causal attend must hit both caches");
    check(r_hot_nc.scores_i64==ref_hot_nc.scores_i64,"non-causal scores_i64 mismatch");
    check(r_hot_nc.context_i64==ref_hot_nc.context_i64,"non-causal context_i64 mismatch");

    // 4. Validation rejections
    rejects([&]{(void)kv.attend(q1,0,dense_causal);},"zero q_tokens accepted");
    rejects([&]{(void)kv.attend(std::vector<uint8_t>(d_head*q_tokens-1),q_tokens,dense_causal);},
            "mismatched q_t_bytes accepted");
    nse::KvAttentionConfig bad_shift=dense_causal;
    bad_shift.shift_right=63;
    rejects([&]{(void)kv.attend(q1,q_tokens,bad_shift);},"shift_right>=63 accepted");

    std::cout<<"storage structured: H13a prefill & direct integer attention PASS"
             <<" (route_k="<<route_label(r_cold.route_k)
             <<", route_v="<<route_label(r_cold.route_v)
             <<", hot_hits="<<(r_hot_topk.k_cache_hit?1:0)+(r_hot_topk.v_cache_hit?1:0)<<")\n";
}

void test_h13a_streaming_token_append_hot_cache_and_compaction(){
    StorageService store(make_options(8ull<<20,8ull<<20,4ull<<20));
    const uint32_t max_seq=256,prefill_seq=128,d_head=64;

    auto k_oracle=make_lowrank_matrix(prefill_seq,d_head,2501);
    auto v_oracle=make_sparse_matrix(prefill_seq,d_head,280,2502);

    nse::KvCacheConfig cfg{};
    cfg.max_seq_len=max_seq;
    cfg.d_head=d_head;
    cfg.caller_asid=1;
    cfg.dispatch_opts.batch_cols=1;

    nse::CompressedKvCache kv(store,cfg,k_oracle,v_oracle,prefill_seq);

    // Warm both K and V_T plans before streaming decode
    nse::KvAttentionConfig acfg{};
    acfg.causal=true;
    acfg.apply_relu=true;
    acfg.shift_right=4;
    acfg.top_k=0;

    const auto q0=random_x(d_head,1,2510);
    const auto r_warm=kv.attend(q0,1,acfg);
    const auto ref_warm=nse::dense_kv_attention_reference(
        k_oracle,v_oracle,prefill_seq,d_head,q0,1,acfg);
    check(r_warm.zero_dense_kv_decompression,"warm streaming KV must use compressed routes");
    check(r_warm.scores_i64==ref_warm.scores_i64&&r_warm.context_i64==ref_warm.context_i64,
          "warm streaming attend mismatch");

    // Stream 8 single-token appends and verify hot cache + H9a incremental patches + 100% bit-exactness
    std::mt19937 rng(2520);
    uint64_t total_patches_k=0,total_patches_v=0;
    uint32_t streaming_hits=0;
    for(uint32_t step=0;step<8;++step){
        std::vector<uint8_t> new_k(d_head);
        for(uint32_t d=0;d<d_head;++d){
            const int8_t val=int8_t(int(rng()%21)-10);
            new_k[d]=nse::struct_detail::from_i8(val==0?1:val);
        }
        std::vector<uint8_t> new_v(d_head,0);
        for(uint32_t nz=0;nz<6;++nz){
            new_v[rng()%d_head]=uint8_t(1+(rng()%90));
        }

        const auto st=kv.append_tokens(new_k,new_v,1);
        const uint32_t expected_seq=prefill_seq+step+1;
        check(st.tokens_appended==1&&st.active_seq_len==expected_seq,"append_tokens seq_len mismatch");
        check(st.incremental_patches_k>=1&&st.incremental_patches_v>=1,
              "streaming single-token append must trigger H9a incremental patches on both K and V_T");
        total_patches_k+=st.incremental_patches_k;
        total_patches_v+=st.incremental_patches_v;

        k_oracle.insert(k_oracle.end(),new_k.begin(),new_k.end());
        v_oracle.insert(v_oracle.end(),new_v.begin(),new_v.end());

        nse::KvAttentionConfig step_cfg=acfg;
        step_cfg.top_k=(step%2==0)?0u:16u;
        const auto q_step=random_x(d_head,1,2530+step);
        const auto r_step=kv.attend(q_step,1,step_cfg);
        const auto ref_step=nse::dense_kv_attention_reference(
            k_oracle,v_oracle,expected_seq,d_head,q_step,1,step_cfg);
        check(r_step.k_cache_hit&&r_step.v_cache_hit,
              "streaming attend after append_tokens must hit both K and V_T hot plans");
        check(r_step.zero_dense_kv_decompression,"streaming attend fell back to Dense");
        check(r_step.active_seq_len==expected_seq,"streaming attend active_seq_len mismatch");
        check(r_step.scores_i64==ref_step.scores_i64,"streaming scores_i64 mismatch vs dense reference");
        check(r_step.context_i64==ref_step.context_i64,"streaming context_i64 mismatch vs dense reference");
        streaming_hits+=2;
    }
    check(total_patches_k==8&&total_patches_v==8,"expected 8 incremental patches each for K and V_T");

    // Compact drifted plans (8*64 = 512 residuals / 16384 = 3.125% > 1% threshold) and verify parity + hot hit
    const uint32_t compacted=kv.compact(0.01,16);
    check(compacted>=1,"kv.compact(0.01, 16) must compact drifted KV plan");
    const auto q_post=random_x(d_head,1,2590);
    const auto r_post=kv.attend(q_post,1,acfg);
    const auto ref_post=nse::dense_kv_attention_reference(
        k_oracle,v_oracle,kv.active_seq_len(),d_head,q_post,1,acfg);
    check(r_post.k_cache_hit&&r_post.v_cache_hit,"post-compaction attend must hit both K and V_T plans");
    check(r_post.zero_dense_kv_decompression,"post-compaction attend lost compressed route");
    check(r_post.scores_i64==ref_post.scores_i64,"post-compaction scores_i64 mismatch");
    check(r_post.context_i64==ref_post.context_i64,"post-compaction context_i64 mismatch");

    // Validation: append exceeding max_seq_len must throw
    rejects([&]{
        const uint32_t too_many=max_seq-kv.active_seq_len()+1;
        (void)kv.append_tokens(std::vector<uint8_t>(size_t(too_many)*d_head,1),
                               std::vector<uint8_t>(size_t(too_many)*d_head,1),too_many);
    },"append_tokens beyond max_seq_len accepted");

    std::cout<<"storage structured: H13a streaming append, hot cache & compaction PASS"
             <<" (route_k="<<route_label(r_post.route_k)
             <<", route_v="<<route_label(r_post.route_v)
             <<", patches_k="<<total_patches_k
             <<", patches_v="<<total_patches_v
             <<", streaming_hits="<<streaming_hits<<"/16"
             <<", compacted="<<compacted<<")\n";
}

void test_h13a_kv_sidecar_checkpoint_restart(){
    TemporaryDirectory temp;
    const auto journal_path=temp.path/"h13a_kv.journal";
    const std::string sidecar_path=(temp.path/"h13a_kv_plans.nses").string();
    const auto store_opts=make_options(8ull<<20,8ull<<20,4ull<<20);
    const uint32_t max_seq=256,prefill_seq=128,d_head=64,q_tokens=4;

    auto k_oracle=make_lowrank_matrix(prefill_seq,d_head,2601);
    auto v_oracle=make_sparse_matrix(prefill_seq,d_head,260,2602);

    nse::KvCacheConfig kv_cfg{};
    kv_cfg.max_seq_len=max_seq;
    kv_cfg.d_head=d_head;
    kv_cfg.caller_asid=1;
    kv_cfg.dispatch_opts.batch_cols=q_tokens;

    nse::KvAttentionConfig acfg{};
    acfg.causal=true;
    acfg.apply_relu=true;
    acfg.shift_right=4;
    acfg.top_k=16;

    uint64_t k_handle=0,vt_handle=0;
    uint32_t saved_seq_len=0;
    StructuredRoute saved_rk=StructuredRoute::Dense,saved_rv=StructuredRoute::Dense;

    // 1. Warm KV cache, stream 2 tokens, save plan sidecar checkpoint
    {
        StorageService store1(store_opts,journal_path);
        nse::CompressedKvCache kv1(store1,kv_cfg,k_oracle,v_oracle,prefill_seq);
        const auto q1=random_x(d_head,q_tokens,2610);
        const auto r1=kv1.attend(q1,q_tokens,acfg);
        check(r1.zero_dense_kv_decompression,"session 1 KV must be compressed");
        check(r1.scores_i64==nse::dense_kv_attention_reference(
            k_oracle,v_oracle,prefill_seq,d_head,q1,q_tokens,acfg).scores_i64,
            "session 1 scores mismatch");

        std::vector<uint8_t> new_k(2*d_head,3);
        std::vector<uint8_t> new_v(2*d_head,0);
        new_v[5]=17;new_v[d_head+11]=23;
        const auto st=kv1.append_tokens(new_k,new_v,2);
        check(st.incremental_patches_k>=1&&st.incremental_patches_v>=1,
              "session 1 append did not incrementally patch KV plans");
        k_oracle.insert(k_oracle.end(),new_k.begin(),new_k.end());
        v_oracle.insert(v_oracle.end(),new_v.begin(),new_v.end());

        const uint32_t saved=kv1.save_checkpoint(sidecar_path);
        check(saved==2,"save_checkpoint should persist both K and V_T plans");
        k_handle=kv1.k_capability().handle;
        vt_handle=kv1.v_t_capability().handle;
        saved_seq_len=kv1.active_seq_len();
        saved_rk=r1.route_k;
        saved_rv=r1.route_v;
    }

    const auto q_restart=random_x(d_head,q_tokens,2620);
    const auto ref_restart=nse::dense_kv_attention_reference(
        k_oracle,v_oracle,saved_seq_len,d_head,q_restart,q_tokens,acfg);

    // 2a. Reopen journaled StorageService, attach existing handles, load sidecar -> immediate first-call cache hits
    {
        StorageService store2(store_opts,journal_path);
        const auto k_cap=store2.capability(k_handle,1);
        const auto vt_cap=store2.capability(vt_handle,1);
        auto kv2=nse::CompressedKvCache::attach(store2,kv_cfg,k_cap,vt_cap,saved_seq_len);
        const uint32_t loaded=kv2.load_checkpoint(sidecar_path);
        check(loaded==2,"journal reopen load_checkpoint should restore both K and V_T plans");

        const auto r2=kv2.attend(q_restart,q_tokens,acfg);
        check(r2.k_cache_hit&&r2.v_cache_hit,"first attend after journal+sidecar restart must hit both caches");
        check(r2.route_k==saved_rk&&r2.route_v==saved_rv,"restarted routes diverged");
        check(r2.zero_dense_kv_decompression,"restarted KV lost compressed route");
        check(r2.scores_i64==ref_restart.scores_i64,"restarted scores_i64 mismatch");
        check(r2.context_i64==ref_restart.context_i64,"restarted context_i64 mismatch");
    }

    // 2b. Fresh in-memory StorageService with same KV content -> content-hash sidecar match & immediate hits
    {
        StorageService store3(store_opts);
        nse::CompressedKvCache kv3(store3,kv_cfg,k_oracle,v_oracle,saved_seq_len);
        const uint32_t loaded=kv3.load_checkpoint(sidecar_path);
        check(loaded==2,"fresh service load_checkpoint should match both K and V_T plans by content hash");

        const auto r3=kv3.attend(q_restart,q_tokens,acfg);
        check(r3.k_cache_hit&&r3.v_cache_hit,"first attend on fresh service after sidecar load must hit both caches");
        check(r3.route_k==saved_rk&&r3.route_v==saved_rv,"fresh service restarted routes diverged");
        check(r3.scores_i64==ref_restart.scores_i64,"fresh service restarted scores_i64 mismatch");
        check(r3.context_i64==ref_restart.context_i64,"fresh service restarted context_i64 mismatch");
    }

    std::cout<<"storage structured: H13a KV sidecar checkpoint restart PASS"
             <<" (route_k="<<route_label(saved_rk)
             <<", route_v="<<route_label(saved_rv)
             <<", restored_plans=2, first_call_hits=2/2)\n";
}

} // namespace

int main(){
    try{
        test_all_six_routes_through_service();
        test_cache_reuse_invalidation_and_cow();
        test_multi_entry_lru_eviction();
        test_revocation_scheduler_validation_and_journal();
        test_selective_handle_invalidation();
        test_h9a_sparse_delta_primitives();
        test_h9a_incremental_plan_patching_lifecycle();
        test_h10a_lowrank_factor_and_dense_delta_primitives();
        test_h10a_online_lowrank_storage_lifecycle();
        test_h11a_plan_serialization_all_six_routes();
        test_h11a_persistent_plan_sidecar();
        test_h11a_cross_handle_content_dedup();
        test_h11a_execute_multi_gemm();
        test_h12a_shared_basis_vx_cache();
        test_h12a_execute_fused_mlp();
        test_h12a_compact_drifted_plans();
        test_h13a_compressed_kv_prefill_and_direct_attention();
        test_h13a_streaming_token_append_hot_cache_and_compaction();
        test_h13a_kv_sidecar_checkpoint_restart();
        std::cout<<"storage_structured PASS\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"storage_structured FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
