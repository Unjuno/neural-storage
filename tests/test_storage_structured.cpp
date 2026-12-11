#include "nse/storage.h"
#include "compute_fixture.h"
#include <algorithm>
#include <cstdlib>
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

    // CoW: pin old version in queued job, write new version, verify old finishes without polluting cache
    auto pinned=store.submit_gemm(cap,1,x_k16,16,presized);
    auto old_a=a;
    std::vector<uint8_t> patch(16,42);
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

    // 2. write() to M -> evicts ONLY M; A and B still hit with exact oracle parity
    std::vector<uint8_t> patch(16,37);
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
} // namespace

int main(){
    try{
        test_all_six_routes_through_service();
        test_cache_reuse_invalidation_and_cow();
        test_multi_entry_lru_eviction();
        test_revocation_scheduler_validation_and_journal();
        test_selective_handle_invalidation();
        std::cout<<"storage_structured PASS\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"storage_structured FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
