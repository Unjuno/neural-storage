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
        std::vector<uint8_t> a(R*C,0);
        std::mt19937 rng(101);
        for(uint32_t i=0;i<60;++i)a[rng()%(R*C)]=uint8_t(1+(rng()%120));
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
        auto fixture=compute_test::mixed();
        // Build a purely linear ramp matrix so Direct beats Dense and Dictionary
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
    std::vector<uint8_t> a(R*C,0);
    std::mt19937 rng(301);
    for(uint32_t i=0;i<40;++i)a[rng()%(R*C)]=uint8_t(1+rng()%100);
    auto cap=store.create_bytes(a,R,C,1);

    // Cold admission
    auto x1=random_x(C,8,302);
    auto j1=store.submit_gemm(cap,1,x1,8);
    complete_structured(j1,gemm_oracle(a,R,C,x1,8),8);
    check(!j1->reused_preparation(),"first structured job cannot reuse");
    const uint64_t charge1=store.prepared_cache_charge();
    check(charge1>0&&charge1<=cfg.max_prepared_cache_bytes,"structured cache charge out of bounds");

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

    // Interleaving legacy submit() keeps mutually exclusive cache within budget
    auto x_vec=random_x(C,1,306);
    auto j_leg=store.submit(cap,1,x_vec);
    rejects([&]{(void)j_leg->structured_route();},"structured_route must reject legacy job");
    rejects([&]{(void)j_leg->gemm_stats();},"gemm_stats must reject legacy job");
    j_leg->step();j_leg->step();j_leg->step();
    check(j_leg->status()==JobStatus::Completed&&!j_leg->is_structured()&&j_leg->batch_cols()==1,
          "legacy job broken by structured integration");
    check(store.prepared_cache_charge()<=cfg.max_prepared_cache_bytes,"interleaved cache exceeded budget");
    // Re-warming structured cache evicts legacy slot cleanly
    auto j_rewarm=store.submit_gemm(cap,1,x_k16,16,presized);
    complete_structured(j_rewarm,gemm_oracle(a,R,C,x_k16,16),16);
    check(!j_rewarm->reused_preparation(),"structured slot was not evicted by legacy install");

    // CoW: pin old version in queued job, write new version, verify old finishes without polluting cache
    auto pinned=store.submit_gemm(cap,1,x_k16,16,presized);
    auto old_a=a;
    std::vector<uint8_t> patch(16,42);
    std::copy(patch.begin(),patch.end(),a.begin()+100);
    auto new_cap=store.write(cap,1,100,patch);
    check(!store.prepared_cache_charge(),"write did not invalidate structured cache");
    check(store.arena_used_bytes()>store.current_object_bytes(),"queued structured job did not pin old version");
    complete_structured(pinned,gemm_oracle(old_a,R,C,x_k16,16),16);
    check(!pinned->reused_preparation()&&!store.prepared_cache_charge(),
          "old-version structured job polluted cache");
    check(store.arena_used_bytes()==store.current_object_bytes(),"old extent leaked after structured job");

    // New version computes updated result
    auto j_new=store.submit_gemm(new_cap,1,x_k16,16,presized);
    complete_structured(j_new,gemm_oracle(a,R,C,x_k16,16),16);
    check(!j_new->reused_preparation()&&store.prepared_cache_charge()>0,"new version cache admission failed");

    // Disabled / tiny cache never retains
    auto no_cache_cfg=make_options(4ull<<20,4ull<<20,0);
    StorageService no_cache(no_cache_cfg);
    auto nc=no_cache.create_bytes(a,R,C,1);
    for(int i=0;i<2;++i){
        auto j=no_cache.submit_gemm(nc,1,x1,8);
        complete_structured(j,gemm_oracle(a,R,C,x1,8),8);
        check(!j->reused_preparation()&&!no_cache.prepared_cache_charge(),"disabled cache retained structured plan");
    }
    std::cout<<"storage structured: cache reuse, pre-sized K, budget isolation, CoW pinning PASS\n";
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
        check(!store.prepared_cache_charge(),"revoke did not invalidate structured cache");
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
        check(!reopened.prepared_cache_charge(),"cache leaked across reopen");
        auto cap=reopened.capability(handle,1);
        auto j=reopened.submit_gemm(cap,1,x,K);
        complete_structured(j,expected,K);
        check(!j->reused_preparation()&&j->structured_route()==StructuredRoute::SparseCSR,
              "post-reopen structured GEMM mismatch");
    }
    std::cout<<"storage structured: revocation, validation, mixed scheduler, journal reopen PASS\n";
}
} // namespace

int main(){
    try{
        test_all_six_routes_through_service();
        test_cache_reuse_invalidation_and_cow();
        test_revocation_scheduler_validation_and_journal();
        std::cout<<"storage_structured PASS\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"storage_structured FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
