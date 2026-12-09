#include "compute_fixture.h"
#include "nse/page_compute.h"
#include "nse/simulate.h"
#include <iostream>
#include <set>
using namespace compute_test;
void round(const Fixture& f){
    const auto plan=nse::plan_page_shared(nse::plan_upload(f.packed,f.rows,f.cols),f.rows);
    const auto v=f.packed.view();
    std::vector<int64_t> y(f.rows);std::vector<uint8_t> status(f.rows);
    check(nse::matvec_page_shared_cpu(v,f.x.data(),f.rows,f.cols,y.data(),status.data()),"page-shared CPU result");
    check(y==dense_oracle(f)&&status==std::vector<uint8_t>(f.rows,1),"page-shared exact dot products");
    std::set<uint64_t> indices;
    for(uint64_t row=0;row<f.rows;++row){
        const uint64_t first=row*f.cols/nse::kPageSize,last=((row+1)*f.cols-1)/nse::kPageSize;
        for(uint64_t p=first;p<=last;++p){
            const auto i=nse::partial_index(row,p);
            check(i<plan.partial_slots&&indices.insert(i).second,"partial index injectivity");
        }
    }
    auto s=nse::simulate_matvec(nse::sim_input(f.packed,f.rows,f.cols),nse::SimConfig{});
    check(s.shared_partial_count==indices.size()&&s.shared_partial_count==s.tile_visits,"simulation intersection parity");
    check(s.shared_decoded_bytes==f.plain.size(),"decode each page once");
    check(s.shared_plan.total_bytes==plan.total_bytes&&plan.partial_slots==uint64_t(f.rows)+v.page_count-1,"scratch plan");
    check(s.shared_additive_ns>=s.shared_overlap_ns,"simulation timing order");
}
Fixture raw(uint32_t rows,uint32_t cols,std::mt19937& rng){
    Fixture f;f.rows=rows;f.cols=cols;f.plain.resize(size_t(rows)*cols);f.x.resize(cols);
    for(auto& a:f.plain)a=uint8_t(rng());
    for(auto& a:f.x)a=uint8_t(rng());
    f.packed.logical_bytes=f.plain.size();f.packed.payload=f.plain;
    for(uint64_t off=0;off<f.plain.size();off+=nse::kPageSize){
        uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,f.plain.size()-off));
        f.packed.pages.push_back({off,n,0,nse::crc32(f.plain.data()+off,n),0});
    }
    return f;
}
void invalid_pages(){
    const auto f=mixed();
    for(size_t page=0;page<f.packed.pages.size();++page){
        auto bad=f.packed;bad.pages[page].crc^=1;
        std::vector<int64_t> y(f.rows,123),reference(f.rows,456);
        std::vector<uint8_t> status(f.rows),expected(f.rows);
        check(!nse::matvec_page_shared_cpu(bad.view(),f.x.data(),f.rows,f.cols,y.data(),status.data()),"bad page detected");
        check(!nse::matvec_packed_cpu(bad.view(),f.x.data(),f.rows,f.cols,reference.data(),expected.data()),"row oracle rejected");
        check(y==reference&&status==expected,"invalid row semantics match");
    }
}
void fixed_sim(){
    nse::SimInput s{65536,256,1,std::vector<nse::SimPage>(4096,{0,nse::SimCodec::CoordinateZero})};
    auto q=nse::simulate_matvec(s,nse::improved_sim_config());
    check(q.tile_visits==65536&&q.shared_partial_count==65536&&q.shared_decoded_bytes==16777216&&q.decoded_bytes==268435456,"16x repeated decode removed");
    check(q.shared_plan.partial_slots==69631&&q.shared_plan.partial_bytes==557048&&q.shared_plan.total_bytes==1249929,"exact shared memory plan");
    // Independent arithmetic for a uniform aligned 16-segment page.
    const double compute=32.0*(4096.0/32+4096.0/32+100+4*(256.0*4/32+200));
    const uint64_t page_bytes=4096ull*(425+4096+16*8+1);
    const uint64_t collect_bytes=18ull*65536;
    const double collect_time=4.0*(128.0/32+200);
    const double expected=6000+std::max(compute,double(page_bytes)/1000)+std::max(collect_time,double(collect_bytes)/1000);
    check(std::abs(q.shared_overlap_ns-expected)<1e-8,"independent uniform scheduler");
    std::cout<<"PAGE_SHARED_SIM rows=65536 cols=256 old_visits="<<q.tile_visits
             <<" shared_visits="<<q.plan.page_count<<" old_us="<<q.fused.overlap_ns/1000
             <<" shared_us="<<q.shared_overlap_ns/1000<<" dense_us="<<q.dense.overlap_ns/1000
             <<" shared_additive_us="<<q.shared_additive_ns/1000
             <<" shared_bytes="<<q.shared_plan.total_bytes<<'\n';
}
int main(){
    try{
        auto f=mixed();round(f);round(weight_only());
        f.rows=3001;f.cols=7;f.x.resize(7);round(f);
        f.rows=1;f.cols=21007;f.x.resize(f.cols,128);round(f);
        std::mt19937 rng(9817);
        for(unsigned t=0;t<100;++t)round(raw(1+rng()%37,1+rng()%4500,rng));
        // 32-bit overflow boundary for exact signed accumulation.
        auto edge=raw(1,131073,rng);
        edge.plain.assign(edge.cols,128);edge.x=edge.plain;edge.packed.payload=edge.plain;
        for(auto& p:edge.packed.pages)p.crc=nse::crc32(edge.plain.data()+p.offset,p.size);
        round(edge);check(dense_oracle(edge)[0]>INT32_MAX,"requires int64 sum");
        invalid_pages();fixed_sim();
        std::cout<<"page shared: all codecs, 100 randomized shapes, disjoint slots, split rows, CRC rejection, int64 and independent simulation PASS\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
