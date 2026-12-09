#include "compute_fixture.h"
#include "nse/tile_fast.h"
#include "nse/simulate.h"
#include <iostream>
using namespace compute_test;
void crc_tests(){
    const uint8_t known[]={'1','2','3','4','5','6','7','8','9'};
    check(nse::crc_tree_page(known,9)==0xcbf43926u,"CRC-32 known answer");
    check(nse::crc_tree_page(nullptr,0)==0,"empty CRC");
    std::mt19937 rng(4126);
    uint8_t data[4096];for(auto& b:data)b=uint8_t(rng());
    // Every possible tail length, including empty and full 4096-byte pages.
    for(uint32_t n=0;n<=4096;++n)
        check(nse::crc_tree_page(data,n)==nse::crc32(data,n),"all page tail CRC parity");
    for(unsigned i=0;i<1000;++i){
        const uint32_t n=rng()%4097,split=rng()%(n+1);
        for(uint32_t j=0;j<n;++j)data[j]=uint8_t(rng());
        const auto a=nse::crc32(data,split),b=nse::crc32(data+split,n-split);
        check(nse::crc_concat_page(a,b,n-split)==nse::crc32(data,n),"independent concatenation CRC");
    }
    for(uint32_t k=1;k<=12;++k)
        check(nse::crc_byte_power(k)==nse::crc_poly_product(nse::crc_byte_power(k-1),nse::crc_byte_power(k-1)),"CRC factor squaring");
    std::cout<<"CRC: 4097 tail lengths, 1000 seeded concatenations, known answer and polynomial powers PASS\n";
}
void predictor_tests(){
    std::mt19937 rng(891);
    uint64_t evaluations=0;
    for(unsigned t=0;t<200;++t){
        nse::Model m{};
        for(auto& head:m.w)for(auto& w:head)
            w=t%3==0?0:t%3==1?(rng()%8?0:int16_t(int(rng()%65536)-32768)):int16_t(int(rng()%65536)-32768);
        if(t==0){m.w[0][0]=-32768;m.w[0][1]=-32768;m.w[1][24]=32767;}
        // Includes high-address bits, addresses beyond the 24-bit feature
        // period, and the final aligned page of the uint64 address space.
        const uint64_t address=t==1?(UINT64_MAX-4095):((uint64_t(rng())<<32)|rng())&~uint64_t(4095);
        nse::PageHead heads[nse::kBits];
        for(uint32_t b=0;b<nse::kBits;++b){
            heads[b]=nse::make_page_head(m,b,address);
            uint32_t count=0;for(uint32_t j=1;j<=12;++j)count+=m.w[b][j]!=0;
            check(heads[b].count==count,"sparse low head size");
        }
        for(uint32_t i=0;i<4096;++i){
            check(nse::predict_page(heads,i)==nse::coordinate_predict(m,address+i),"sparse predictor parity");
            ++evaluations;
        }
    }
    std::cout<<"coordinate: "<<evaluations<<" exact byte predictions, dense/sparse/zero/extreme weights PASS\n";
}
void tile_tests(){
    auto f=mixed();uint8_t original[4096],fast[4096];
    for(uint64_t p=0;p<f.packed.pages.size();++p){
        nse::TileAccess a{};
        check(nse::access_tile(f.packed.view(),p,a),"tile descriptor");
        check(nse::decode_tile(a,original)&&nse::decode_tile_fast_cpu(a,fast),"all codec paths checked");
        check(std::equal(original,original+a.length,fast),"fast/legacy tile parity");
        a.meta.crc^=1;
        check(!nse::decode_tile(a,original)&&!nse::decode_tile_fast_cpu(a,fast),"CRC failure parity");
        a.meta.crc^=1;
        if(a.meta.mode!=nse::kRaw&&a.meta.size){
            std::vector<uint8_t> data(a.payload,a.payload+a.meta.size);
            for(uint32_t i=0;i<std::min<uint32_t>(a.meta.size,32);++i){
                data[i]^=0x80;a.payload=data.data();
                const bool old=nse::decode_tile(a,original),now=nse::decode_tile_fast_cpu(a,fast);
                check(old==now&&(!old||std::equal(original,original+a.length,fast)),"malformed payload parity");
                data[i]^=0x80;
            }
        }
    }
    auto z=weight_only();auto v=z.packed.view();nse::TileAccess a{};
    check(nse::access_tile(v,0,a)&&!a.payload&&nse::decode_tile_fast_cpu(a,fast),"null zero payload");
    check(std::equal(fast,fast+4096,z.plain.begin()),"zero residual direct parity");
    std::cout<<"tile loader: mixed codecs, residual validation, CRC failures and zero payload PASS\n";
}
void simulation(){
    nse::SimInput s{65536,256,1,std::vector<nse::SimPage>(4096,{0,nse::SimCodec::CoordinateZero})};
    auto ref=nse::simulate_matvec(s,nse::SimConfig{}),next=nse::simulate_matvec(s,nse::cooperative_sim_config());
    check(ref.shared_plan.total_bytes==next.shared_plan.total_bytes&&ref.shared_decoded_bytes==next.shared_decoded_bytes,"same traffic/allocation scenario");
    check(next.shared_overlap_ns<ref.shared_overlap_ns&&next.fused_overlap_ns<ref.fused_overlap_ns,"cooperative hypothesis");
    std::cout<<"COOPERATIVE_SIM rows=65536 cols=256 dense_us="<<next.dense.overlap_ns/1000
             <<" old_page_us="<<ref.shared_overlap_ns/1000<<" new_page_us="<<next.shared_overlap_ns/1000
             <<" new_page_additive_us="<<next.shared_additive_ns/1000<<" new_row_us="<<next.fused.overlap_ns/1000<<'\n';
}
int main(){
    try{crc_tests();predictor_tests();tile_tests();simulation();std::cout<<"tile fast PASS\n";return 0;}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
