#include "compute_fixture.h"
#include "nse/dispatch.h"
#include <iostream>
#include <random>

namespace {
using compute_test::check;
using compute_test::Fixture;
using nse::ComputeRoute;
enum class Pattern { Zero, SparseZero, Ramp, Nonlinear, Raw };

template<class F> void rejects(F&& f,const char* message){
    bool rejected=false;
    try{f();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}
Fixture fixture(uint32_t rows,uint32_t cols,Pattern pattern){
    Fixture f;f.rows=rows;f.cols=cols;
    f.plain.resize(size_t(rows)*cols);f.x.resize(cols);
    f.packed.logical_bytes=f.plain.size();
    std::mt19937 random(29631);
    for(auto& x:f.x)x=uint8_t(random());
    if(pattern!=Pattern::Raw){
        f.packed.models.resize(1);f.packed.types={nse::kCoordinateModel};
        if(pattern==Pattern::Ramp||pattern==Pattern::Nonlinear){
            for(uint32_t b=0;b<8;++b)f.packed.models[0].w[b][8-b]=1;
            if(pattern==Pattern::Nonlinear){
                for(auto& w:f.packed.models[0].w[0])w=0;
                f.packed.models[0].w[0][0]=-1;
                f.packed.models[0].w[0][1]=f.packed.models[0].w[0][2]=1;
            }
        }
    }
    for(size_t i=0;i<f.plain.size();++i){
        if(pattern==Pattern::Raw)f.plain[i]=uint8_t(random());
        else if(pattern==Pattern::Ramp)f.plain[i]=uint8_t(i);
        else if(pattern==Pattern::Nonlinear)f.plain[i]=uint8_t((i&127u)|((i&3u)==3u?128u:0u));
    }
    if(pattern==Pattern::SparseZero)f.plain[f.plain.size()/2]=255;
    if(pattern==Pattern::Raw&&rows<256)
        for(uint32_t r=0;r<rows;++r)f.plain[size_t(r)*cols]=uint8_t(r); // Guaranteed distinct rows.
    uint8_t encoded[nse::kPageSize];
    for(uint64_t address=0;address<f.plain.size();address+=nse::kPageSize){
        const uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,f.plain.size()-address));
        const auto* data=f.plain.data()+address;
        nse::PageMeta meta{n,nse::kRaw,nse::crc32(data,n)};
        uint32_t selector=0;
        if(pattern!=Pattern::Raw){
            meta=nse::encode_coordinate(f.packed.models[0],address,data,n,encoded);
            if(meta.mode==nse::kNeural)selector=1;
        }
        f.packed.pages.push_back({f.packed.payload.size(),meta.size,selector,meta.crc,0});
        const auto* bytes=selector?encoded:data;
        f.packed.payload.insert(f.packed.payload.end(),bytes,bytes+meta.size);
    }
    return f;
}
const nse::RouteEstimate& estimate(const nse::PreparedDispatch& p,ComputeRoute route){
    for(const auto& e:p.estimates())if(e.route==route)return e;
    throw std::runtime_error("missing route estimate");
}
void exact(const Fixture& f,uint64_t budget,ComputeRoute expected){
    auto selected=nse::PreparedDispatch::prepare(f.packed,f.rows,f.cols,{budget});
    check(selected.route()==expected,"unexpected budgeted execution route");
    check(selected.working_bytes()<=budget,"selected arrays exceed declared budget");
    check(selected.matvec(f.x)==compute_test::dense_oracle(f),"dispatch differs from independent dense oracle");
    check(selected.estimates().size()==3,"all three route estimates exposed");
    for(const auto& e:selected.estimates())check(e.fits==(e.working_bytes<=budget),"candidate fit flag mismatch");
    auto changed=f;
    for(auto& x:changed.x)x^=0xffu;
    check(selected.matvec(changed.x)==compute_test::dense_oracle(changed),"selected route retained stale input results");
    rejects([&]{selected.matvec({});},"empty input vector accepted");
    rejects([&]{selected.matvec(std::vector<uint8_t>(size_t(f.cols)+1));},"oversized input vector accepted");
}

void selection_and_budget(){
    const uint64_t metadata=3*sizeof(nse::RouteEstimate);
    // All-zero and sparsely corrected pages need no input prefix, while the
    // conventional dictionary must still evaluate at least one complete row.
    auto zero=fixture(512,256,Pattern::Zero);
    auto z=nse::PreparedDispatch::prepare(zero.packed,zero.rows,zero.cols);
    check(z.route()==ComputeRoute::Direct,"zero program must select direct work");
    check(estimate(z,ComputeRoute::Direct).work_units==512,"zero program work equals output segments");
    check(estimate(z,ComputeRoute::Dictionary).work_units==768,"zero dictionary proxy");
    check(estimate(z,ComputeRoute::Dictionary).working_bytes==256+4*512+8+256+8*512+metadata,
          "dictionary includes row IDs, values, results, input/output and estimates");
    exact(zero,z.working_bytes(),ComputeRoute::Direct);
    rejects([&]{nse::PreparedDispatch::prepare(zero.packed,zero.rows,zero.cols,{z.working_bytes()-1});},
            "below every zero-route budget must reject");
    auto sparse=fixture(512,256,Pattern::SparseZero);
    exact(sparse,UINT64_MAX,ComputeRoute::Direct);

    // Same rows: dictionary has fewer proxy operations, but at this tall shape
    // the direct representation is smaller. A tight budget changes the route.
    auto ramp=fixture(4096,256,Pattern::Ramp);
    const auto r=nse::PreparedDispatch::prepare(ramp.packed,ramp.rows,ramp.cols);
    const auto d=estimate(r,ComputeRoute::Direct),k=estimate(r,ComputeRoute::Dictionary),dense=estimate(r,ComputeRoute::Dense);
    check(r.route()==ComputeRoute::Dictionary,"repeating ramp should favor dictionary work");
    check(d.work_units==256+2*255+8+4096&&k.work_units==256+4096,"independent exact direct/dictionary proxies");
    check(d.working_bytes<k.working_bytes&&k.working_bytes<dense.working_bytes,"tall ramp memory tradeoff");
    exact(ramp,d.working_bytes,ComputeRoute::Direct);
    exact(ramp,k.working_bytes-1,ComputeRoute::Direct);
    exact(ramp,k.working_bytes,ComputeRoute::Dictionary);
    exact(ramp,UINT64_MAX,ComputeRoute::Dictionary);
    rejects([&]{nse::PreparedDispatch::prepare(ramp.packed,ramp.rows,ramp.cols,{d.working_bytes-1});},
            "budget below all ramp routes must reject");

    // Unsupported nonlinear predictor: a packed direct candidate remains exact
    // through fallback, while a dictionary exploits identical complete rows.
    auto nonlinear=fixture(256,256,Pattern::Nonlinear);
    const auto n=nse::PreparedDispatch::prepare(nonlinear.packed,nonlinear.rows,nonlinear.cols);
    const auto nd=estimate(n,ComputeRoute::Direct),nk=estimate(n,ComputeRoute::Dictionary);
    check(nd.work_units==2*65536+256&&nk.work_units==512,"nonlinear fallback and dictionary work counted");
    check(nd.working_bytes<nk.working_bytes,"nonlinear tight-budget direct fallback is smaller");
    exact(nonlinear,nd.working_bytes,ComputeRoute::Direct);
    exact(nonlinear,nk.working_bytes,ComputeRoute::Dictionary);

    // Guaranteed distinct raw rows: dense and dictionary do equal MAC/output
    // work, so the smaller dense allocation wins the documented tie break.
    auto raw=fixture(32,257,Pattern::Raw);
    const auto a=nse::PreparedDispatch::prepare(raw.packed,raw.rows,raw.cols);
    const auto ae=estimate(a,ComputeRoute::Dense),ak=estimate(a,ComputeRoute::Dictionary);
    check(a.route()==ComputeRoute::Dense&&ae.work_units==8224+32&&ak.work_units==ae.work_units,
          "distinct raw rows select dense on work tie");
    check(ae.working_bytes==8224+257+8*32+metadata&&ae.working_bytes<ak.working_bytes,
          "independent dense array accounting");
    exact(raw,ae.working_bytes,ComputeRoute::Dense);
    rejects([&]{nse::PreparedDispatch::prepare(raw.packed,raw.rows,raw.cols,{ae.working_bytes-1});},
            "below dense minimum must reject");
    std::cout<<"dispatch selection: direct/dictionary/dense, exact budgets and tie breaking PASS\n";
}

void boundaries_and_ownership(){
    const std::vector<std::pair<uint32_t,uint32_t>> shapes={{1,1},{4097,1},{19,31},{31,257},{3,8193}};
    for(const auto& shape:shapes){
        auto f=fixture(shape.first,shape.second,Pattern::Ramp);
        const auto p=nse::PreparedDispatch::prepare(f.packed,f.rows,f.cols);
        exact(f,UINT64_MAX,p.route());
    }
    auto mixed=compute_test::mixed();
    const auto m=nse::PreparedDispatch::prepare(mixed.packed,mixed.rows,mixed.cols);
    exact(mixed,UINT64_MAX,m.route());
    std::vector<Fixture> cases;
    cases.push_back(fixture(128,256,Pattern::SparseZero));
    cases.push_back(fixture(64,256,Pattern::Nonlinear));
    cases.push_back(fixture(17,193,Pattern::Raw));
    for(auto& f:cases){
        const auto expected=compute_test::dense_oracle(f);
        auto prepared=nse::PreparedDispatch::prepare(f.packed,f.rows,f.cols);
        const auto route=prepared.route();
        f.packed=nse::PackedMatrix{};
        check(prepared.matvec(f.x)==expected,"selected route borrows source memory");
        auto moved=std::move(prepared);
        check(moved.route()==route&&moved.matvec(f.x)==expected,"move loses selected representation");
        rejects([&]{prepared.matvec(f.x);},"moved-from dispatcher accepted execution");
        auto other=nse::PreparedDispatch::prepare(mixed.packed,mixed.rows,mixed.cols);
        other=std::move(moved);
        check(other.matvec(f.x)==expected,"move assignment loses selected representation");
        rejects([&]{moved.matvec(f.x);},"move-assigned source accepted execution");
    }
    std::cout<<"dispatch correctness: mixed codecs, odd/tail/long shapes, fresh inputs and ownership PASS\n";
}

void rejection_and_overflow(){
    const auto valid=compute_test::mixed();
    for(size_t page=0;page<valid.packed.pages.size();++page){
        auto bad=valid.packed;bad.pages[page].crc^=1;
        rejects([&]{nse::PreparedDispatch::prepare(bad,valid.rows,valid.cols);},"CRC failure bypassed by routing");
    }
    auto bad=valid.packed;bad.pages[0].offset=1;
    rejects([&]{nse::PreparedDispatch::prepare(bad,valid.rows,valid.cols);},"invalid layout admitted");
    bad=valid.packed;bad.types[0]=99;
    rejects([&]{nse::PreparedDispatch::prepare(bad,valid.rows,valid.cols);},"invalid model type admitted");
    rejects([&]{nse::PreparedDispatch::prepare(valid.packed,0,valid.cols);},"empty shape admitted");
    rejects([&]{nse::PreparedDispatch::prepare(valid.packed,valid.rows,valid.cols+1);},"mismatched shape admitted");
    rejects([&]{nse::PreparedDispatch::prepare(valid.packed,valid.rows,valid.cols,{0});},"zero budget accepted");
    check(nse::dispatch_detail::add(UINT64_MAX-1,1)==UINT64_MAX,"checked addition endpoint");
    check(nse::dispatch_detail::multiply(UINT64_MAX,1)==UINT64_MAX,"checked multiplication endpoint");
    check(nse::dispatch_detail::multiply(UINT64_MAX,0)==0,"checked zero product");
    rejects([]{nse::dispatch_detail::add(UINT64_MAX,1);},"work addition wrapped");
    rejects([]{nse::dispatch_detail::multiply(UINT64_MAX,2);},"work multiplication wrapped");
    nse::DirectStats work{};work.interval_sums=UINT64_MAX;
    rejects([&]{nse::dispatch_detail::direct_work(work);},"interval proxy wrapped");
    work={};work.decoded_bytes=UINT64_MAX;work.partials=1;
    rejects([&]{nse::dispatch_detail::direct_work(work);},"summed work proxy wrapped");
    std::cout<<"dispatch admission: all-page CRC, malformed input, infeasible budgets and overflow PASS\n";
}
}

int main(){
    try{
        selection_and_budget();boundaries_and_ownership();rejection_and_overflow();
        std::cout<<"dispatch PASS\n";return 0;
    }catch(const std::exception& error){std::cerr<<"dispatch FAIL: "<<error.what()<<'\n';return 1;}
}
