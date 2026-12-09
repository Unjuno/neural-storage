#include "compute_fixture.h"
#include "nse/bit_program.h"
#include "nse/direct_compute.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using compute_test::check;
using compute_test::Fixture;

template<class F> void rejects(F&& fn,const char* message){
    bool rejected=false;
    try{fn();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}

bool zero_program(const nse::BitProgram& p){
    if(p.constant||p.mask)return false;
    for(int16_t c:p.coefficient)if(c)return false;
    return true;
}

// This oracle uses the original full coordinate model, not PageHead or the
// compiler's interval logic. Every accepted program is checked on all 4096
// offsets, including the strict score==0 threshold and the signed high bit.
uint64_t check_program(const nse::Model& m,uint64_t address,bool must_compile){
    nse::BitProgram p{};
    p.constant=117;p.mask=4095;
    for(auto& c:p.coefficient)c=-219;
    const bool accepted=nse::compile_bit_program(m,address,p);
    check(!must_compile||accepted,"expected exact bit program");
    if(!accepted){check(zero_program(p),"unsupported compiler output must be zero");return 0;}
    int coefficient_sum=0;
    uint16_t mask=0;
    for(uint32_t k=0;k<12;++k){
        coefficient_sum+=p.coefficient[k]<0?-int(p.coefficient[k]):int(p.coefficient[k]);
        if(p.coefficient[k])mask|=uint16_t(1u<<k);
    }
    check(mask==p.mask&&coefficient_sum<=255,"compiled coefficients and active mask bounds");
    check(p.constant>=-128&&p.constant<=127,"compiled constant is signed byte");
    for(uint32_t i=0;i<nse::kPageSize;++i){
        const uint8_t predicted=nse::coordinate_predict(m,address+i);
        const int expected=predicted<128?int(predicted):int(predicted)-256;
        check(nse::eval_bit_program(p,i)==expected,"compiled program differs from full predictor");
    }
    return nse::kPageSize;
}

void compiler_tests(){
    uint64_t evaluations=0;
    nse::Model m{};
    evaluations+=check_program(m,0,true);
    // Scores at address-bit zero are exactly zero, so this is a bit, not 1.
    m.w[0][0]=1;m.w[0][1]=1;
    nse::BitProgram p{};
    check(nse::compile_bit_program(m,0,p)&&p.constant==0&&p.coefficient[0]==-128,
          "strict-zero threshold is not positive");
    evaluations+=check_program(m,0,true);
    m.w[0][0]=0;m.w[0][1]=-32768;
    check(nse::compile_bit_program(m,0,p)&&p.constant==-128&&p.coefficient[0]==128,
          "negative extreme weight produces inverted sign bit");
    evaluations+=check_program(m,0,true);
    m.w[0][0]=-1;m.w[0][1]=1;
    check(nse::compile_bit_program(m,0,p)&&p.constant==0&&!p.mask,"zero upper bound is constant zero");
    m.w[0][0]=2;
    check(nse::compile_bit_program(m,0,p)&&p.constant==-128&&!p.mask,"positive lower bound is constant one");

    // Combining eight heads on one address bit collapses to a single -1
    // coefficient (the sign head is -128, not +128).
    m=nse::Model{};
    for(auto& head:m.w)head[1]=1;
    check(nse::compile_bit_program(m,0,p)&&p.mask==1&&p.coefficient[0]==-1&&p.constant==0,
          "head coefficients combine with two's-complement sign");
    evaluations+=check_program(m,0,true);
    for(auto& head:m.w)head[1]=-1;
    check(nse::compile_bit_program(m,0,p)&&p.coefficient[0]==1&&p.constant==-1,
          "inverted heads combine exactly");
    evaluations+=check_program(m,0,true);

    m=nse::Model{};m.w[0][0]=-1;m.w[0][1]=1;m.w[0][2]=1;
    check(!nse::compile_bit_program(m,0,p)&&zero_program(p),"two-bit AND is not a one-bit head");
    m=nse::Model{};m.w[0][1]=1;m.w[0][2]=1;m.w[0][3]=1;
    check(!nse::compile_bit_program(m,0,p)&&zero_program(p),"majority head requires fallback");
    p.constant=99;
    check(!nse::compile_bit_program(m,1,p)&&zero_program(p),"unaligned compiler address rejected");

    std::mt19937 rng(60419);
    uint32_t accepted=0,rejected=0;
    for(uint32_t t=0;t<144;++t){
        m=nse::Model{};
        if(t<48){
            for(auto& head:m.w){
                const uint32_t feature=rng()%25;
                head[feature]=(rng()&1)?int16_t(32767):int16_t(-32768);
            }
        }else if(t<96){
            // Dense heads whose one dominant low feature still proves exact.
            for(auto& head:m.w){
                for(auto& w:head)w=int16_t(int(rng()%101)-50);
                head[1+rng()%12]=(rng()&1)?int16_t(32767):int16_t(-32768);
            }
        }else{
            for(auto& head:m.w)for(auto& w:head)w=int16_t(int(rng()%65536)-32768);
        }
        const uint64_t address=t==0?UINT64_MAX-4095:
            ((uint64_t(rng())<<32)|rng())&~uint64_t(4095);
        const uint64_t n=check_program(m,address,t<96);
        evaluations+=n;
        if(n)++accepted;else ++rejected;
    }
    check(accepted>=96&&rejected>0,"compiler coverage includes exact and unsupported models");
    std::cout<<"bit compiler: "<<evaluations<<" exhaustive offset comparisons, "
             <<accepted<<" seeded models accepted, "<<rejected<<" rejected PASS\n";
}

nse::Model ramp_model(){
    nse::Model m{};
    for(uint32_t b=0;b<8;++b)m.w[b][8-b]=1;
    return m;
}

Fixture coordinate_fixture(uint32_t rows,uint32_t cols,const std::vector<nse::Model>& models,
                           unsigned patches,std::mt19937& rng){
    Fixture f;f.rows=rows;f.cols=cols;
    f.plain.resize(size_t(rows)*cols);f.x.resize(cols);
    for(auto& x:f.x)x=uint8_t(rng());
    f.packed.logical_bytes=f.plain.size();f.packed.models=models;
    f.packed.types.assign(models.size(),nse::kCoordinateModel);
    std::array<uint8_t,nse::kPageSize> coded{};
    for(uint64_t at=0;at<f.plain.size();at+=nse::kPageSize){
        const uint32_t page=uint32_t(at/nse::kPageSize),model=page%uint32_t(models.size());
        const uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,f.plain.size()-at));
        auto* data=f.plain.data()+at;
        for(uint32_t i=0;i<n;++i)data[i]=nse::coordinate_predict(models[model],at+i);
        if(patches==1){
            data[0]^=255;
            if(n>1)data[n-1]^=128;
        }else if(patches==2){
            for(uint32_t i=0;i<std::min<uint32_t>(512,(n+1)/2);++i)data[2*i]^=1;
        }
        const auto meta=nse::encode_coordinate(models[model],at,data,n,coded.data());
        const uint32_t selector=meta.mode==nse::kNeural?model+1:0;
        f.packed.pages.push_back({f.packed.payload.size(),meta.size,selector,meta.crc,0});
        f.packed.payload.insert(f.packed.payload.end(),coded.begin(),coded.begin()+meta.size);
    }
    return f;
}

Fixture raw_fixture(uint32_t rows,uint32_t cols,std::mt19937& rng){
    Fixture f;f.rows=rows;f.cols=cols;
    f.plain.resize(size_t(rows)*cols);f.x.resize(cols);
    for(auto& x:f.x)x=uint8_t(rng());
    for(auto& a:f.plain)a=uint8_t(rng());
    f.packed.logical_bytes=f.plain.size();f.packed.payload=f.plain;
    for(uint64_t at=0;at<f.plain.size();at+=nse::kPageSize){
        const uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,f.plain.size()-at));
        f.packed.pages.push_back({at,n,0,nse::crc32(f.plain.data()+at,n),0});
    }
    return f;
}

void exact_matvec(const Fixture& f){
    const auto prepared=nse::PreparedMatvec::prepare(f.packed,f.rows,f.cols);
    const auto& admission=prepared.preparation();
    check(admission.verified_bytes==f.plain.size(),"all bytes verified at admission");
    check(admission.direct_pages+admission.fallback_pages==f.packed.pages.size(),"all pages classified");
    nse::DirectStats stats{};
    check(prepared.matvec(f.x,&stats)==compute_test::dense_oracle(f),"prepared matvec differs from independent dense dot");
    check(stats.dense_macs==f.plain.size(),"dense operation reference counts every matrix element");
    uint64_t intersections=0;
    for(uint64_t row=0;row<f.rows;++row){
        const uint64_t first=row*f.cols/nse::kPageSize,last=((row+1)*f.cols-1)/nse::kPageSize;
        intersections+=last-first+1;
    }
    check(stats.partials==intersections,"exact row/page intersection count");
    check(stats.collect_reads==(intersections==f.rows?0:intersections),
          "row collection exists only when a row spans pages");
    auto changed=f;
    for(auto& x:changed.x)x^=0xa5;
    const auto old=stats;
    check(prepared.matvec(changed.x,&stats)==compute_test::dense_oracle(changed),"new x invalidates every numerical summary");
    check(stats.dense_macs==old.dense_macs&&stats.coefficient_macs==old.coefficient_macs&&
          stats.correction_macs==old.correction_macs&&stats.interval_sums==old.interval_sums,
          "per-call counters reset instead of accumulating");
    rejects([&]{prepared.matvec(std::vector<uint8_t>());},"empty input vector rejected");
    rejects([&]{prepared.matvec(std::vector<uint8_t>(uint64_t(f.cols)+1));},"oversized input vector rejected");
}

void matvec_tests(){
    auto f=compute_test::mixed();exact_matvec(f);
    const auto prepared=nse::PreparedMatvec::prepare(f.packed,f.rows,f.cols);
    nse::DirectStats stats{};
    prepared.matvec(f.x,&stats);
    check(prepared.preparation().direct_pages==3&&prepared.preparation().fallback_pages==3,
          "mixed fixture has direct and all fallback codec types");
    check(prepared.preparation().corrections==514&&stats.correction_macs==514,"list and bitmap signed corrections counted");
    check(stats.fallback_macs==8719&&stats.decoded_bytes==8719,"fallback decodes each page once");
    f.rows=3001;f.cols=7;f.x.resize(7);exact_matvec(f);
    f.rows=1;f.cols=21007;f.x.resize(f.cols,128);exact_matvec(f);
    exact_matvec(compute_test::weight_only());

    std::mt19937 rng(9157);
    const std::vector<std::pair<uint32_t,uint32_t>> shapes={
        {1,1},{2,1},{4097,1},{4096,2},{4097,3},{3001,7},{31,255},{31,256},
        {31,257},{17,4095},{17,4096},{17,4097},{3,8193},{1,65537}};
    for(const auto& shape:shapes)exact_matvec(coordinate_fixture(shape.first,shape.second,{ramp_model()},0,rng));
    for(uint32_t trial=0;trial<64;++trial){
        std::vector<nse::Model> models(1+rng()%3);
        for(auto& model:models)for(auto& head:model.w){
            const uint32_t feature=rng()%25;
            head[feature]=(rng()&1)?int16_t(32767):int16_t(-32768);
            if(feature)head[0]=int16_t(int(rng()%101)-50);
        }
        const uint32_t rows=1+rng()%43,cols=1+rng()%4600;
        exact_matvec(coordinate_fixture(rows,cols,models,trial%3,rng));
    }
    exact_matvec(raw_fixture(19,1999,rng));

    nse::Model unsupported{};
    unsupported.w[0][1]=unsupported.w[0][2]=unsupported.w[0][3]=1;
    auto general=coordinate_fixture(23,501,{unsupported},1,rng);
    exact_matvec(general);
    const auto fallback=nse::PreparedMatvec::prepare(general.packed,general.rows,general.cols);
    fallback.matvec(general.x,&stats);
    check(!fallback.preparation().direct_pages&&stats.decoded_bytes==general.plain.size(),
          "valid unsupported coordinate model falls back exactly");

    // XOR flips 0x80 <-> 0x7f: arithmetic correction is +255 or -255,
    // which is neither a signed byte nor the XOR value interpreted as int8.
    nse::Model low{},high{};low.w[0][0]=1;
    for(uint32_t b=1;b<8;++b)high.w[b][0]=1;
    exact_matvec(coordinate_fixture(32,129,{low,high},1,rng));
    auto edge=coordinate_fixture(1,131073,{low},0,rng);
    edge.x.assign(edge.cols,128);
    exact_matvec(edge);
    check(compute_test::dense_oracle(edge)[0]>INT32_MAX,"direct accumulation exceeds signed int32 safely");
    std::cout<<"direct matvec: mixed codecs, 14 boundary shapes, 64 seeded cases, signed corrections and int64 PASS\n";
}

void ownership_and_rejection_tests(){
    auto f=compute_test::mixed();
    const auto expected=compute_test::dense_oracle(f);
    const auto prepared=nse::PreparedMatvec::prepare(f.packed,f.rows,f.cols);
    f.packed.payload.clear();f.packed.pages.clear();f.packed.models.clear();f.packed.types.clear();
    f.packed.logical_bytes=0;
    check(prepared.matvec(f.x)==expected,"prepared snapshot owns all source arrays");

    const auto valid=compute_test::mixed();
    auto moving=nse::PreparedMatvec::prepare(valid.packed,valid.rows,valid.cols);
    const auto moved=std::move(moving);
    check(moved.matvec(valid.x)==expected,"moved snapshot retains ownership");
    rejects([&]{moving.matvec(valid.x);},"moved-from snapshot cannot execute");
    const auto reject=[&](const nse::PackedMatrix& bad){
        rejects([&]{nse::PreparedMatvec::prepare(bad,valid.rows,valid.cols);},"invalid snapshot admitted");
    };
    for(size_t page=0;page<valid.packed.pages.size();++page){
        auto bad=valid.packed;bad.pages[page].crc^=1;reject(bad);
    }
    auto bad=valid.packed;bad.pages[0].offset=1;reject(bad);
    bad=valid.packed;bad.pages[0].size=4097;reject(bad);
    bad=valid.packed;bad.pages[0].selector=3;reject(bad);
    bad=valid.packed;bad.pages[0].reserved=1;reject(bad);
    bad=valid.packed;bad.types[0]=99;reject(bad);
    bad=valid.packed;bad.types.pop_back();reject(bad);
    bad=valid.packed;++bad.logical_bytes;reject(bad);
    bad=valid.packed;bad.payload.push_back(1);reject(bad);
    const uint64_t list=valid.packed.pages[3].offset;
    bad=valid.packed;bad.payload[size_t(list)]=99;reject(bad);
    bad=valid.packed;bad.payload[size_t(list)+4]=bad.payload[size_t(list)+1];
    bad.payload[size_t(list)+5]=bad.payload[size_t(list)+2];reject(bad);
    bad=valid.packed;bad.payload[size_t(list)+3]=0;reject(bad);
    bad=valid.packed;bad.models[1].w[0][0]=32767;reject(bad);
    rejects([&]{nse::PreparedMatvec::prepare(valid.packed,0,valid.cols);},"zero row shape rejected");
    rejects([&]{nse::PreparedMatvec::prepare(valid.packed,valid.rows,0);},"zero column shape rejected");
    rejects([&]{nse::PreparedMatvec::prepare(valid.packed,valid.rows,valid.cols+1);},"mismatched shape rejected");

    std::mt19937 rng(17);
    auto tail=coordinate_fixture(1,4093,{ramp_model()},2,rng);
    check(tail.packed.payload[0]==nse::kPatchBitmap,"partial-tail bitmap fixture");
    tail.packed.payload[(4093+7)/8]|=0x80;
    rejects([&]{nse::PreparedMatvec::prepare(tail.packed,tail.rows,tail.cols);},"bitmap tail padding rejected");
    std::cout<<"admission: CRC all pages, malformed metadata/residuals, shape and source lifetime PASS\n";
}

void reuse_counts(){
    // Finite synthetic work-count test, not a GPU timing estimate. The full
    // 16 MiB matrix is generated solely for an independent dense oracle.
    Fixture f;f.rows=65536;f.cols=256;
    f.plain.resize(size_t(f.rows)*f.cols);f.x.resize(f.cols);
    for(size_t i=0;i<f.plain.size();++i)f.plain[i]=uint8_t(i);
    for(uint32_t i=0;i<f.cols;++i)f.x[i]=uint8_t(37*i+11);
    f.packed.logical_bytes=f.plain.size();f.packed.models={ramp_model()};
    f.packed.types={nse::kCoordinateModel};
    const uint32_t crc=nse::crc32(f.plain.data(),4096);
    for(size_t p=0;p<f.plain.size()/4096;++p)f.packed.pages.push_back({0,0,1,crc,0});
    const auto prepared=nse::PreparedMatvec::prepare(f.packed,f.rows,f.cols);
    const auto& admission=prepared.preparation();
    nse::DirectStats stats{};
    check(prepared.matvec(f.x,&stats)==compute_test::dense_oracle(f),"reused query equals dense 16 MiB dot");
    check(admission.verified_bytes==16777216&&admission.direct_pages==4096&&!admission.fallback_pages,
          "preparation cost retained for all direct pages");
    check(admission.programs==1&&admission.queries==1&&!admission.corrections,"repeating query interned once");
    check(stats.dense_macs==16777216&&stats.prefix_elements==256&&stats.interval_sums==255&&
          stats.coefficient_macs==8&&!stats.correction_macs&&!stats.fallback_macs&&!stats.decoded_bytes&&
          !stats.crc_bytes&&stats.partials==65536,"exact reuse work counters");
    // Separate one-time admission, retained arrays and per-call workspace.
    // These are logical array bytes, not allocations rounded by an allocator.
    const uint64_t packed=4096ull*24+400+1;
    const uint64_t resident=packed+28+4096ull*16+16+16;
    const uint64_t workspace=8ull*257+8;
    check(admission.packed_bytes==packed&&admission.resident_bytes==resident&&
          admission.workspace_bytes==workspace&&
          admission.query_index_bytes==16&&admission.query_runs==1&&!stats.collect_reads&&
          admission.working_set_bytes==resident+workspace+256+8ull*65536&&
          admission.dense_working_set_bytes==16777216+256+8ull*65536,
          "independent logical-array byte accounting");
    std::cout<<"DIRECT_WORK rows=65536 cols=256 dense_macs="<<stats.dense_macs
             <<" prefix_elements="<<stats.prefix_elements<<" interval_sums="<<stats.interval_sums
             <<" coefficient_macs="<<stats.coefficient_macs<<" partials="<<stats.partials
             <<" verified_bytes="<<admission.verified_bytes<<" resident_bytes="<<admission.resident_bytes
             <<" workspace_bytes="<<admission.workspace_bytes<<'\n';
}

void query_index_and_collection_counts(){
    std::mt19937 rng(981);
    // 31 odd-stride rows have 31 distinct phases. Row 15 crosses the sole
    // interior page boundary, yielding 32 distinct range/phase queries and
    // 32 one-element runs. Flat uint32 indexes win over 16-byte runs.
    auto odd=coordinate_fixture(31,257,{ramp_model()},0,rng);
    const auto prepared=nse::PreparedMatvec::prepare(odd.packed,odd.rows,odd.cols);
    nse::DirectStats work{};
    check(prepared.matvec(odd.x,&work)==compute_test::dense_oracle(odd),"flat query index parity");
    const auto& info=prepared.preparation();
    check(info.programs==1&&info.queries==32&&info.query_index_bytes==128&&!info.query_runs,
          "flat query index chosen when runs cost more");
    check(work.partials==32&&work.collect_reads==32&&info.workspace_bytes==8ull*258+8ull*32+8ull*32,
          "split row requires collection and explicitly priced scratch");

    // Aligned wide rows still need two pages each. Simultaneous row/page
    // boundaries leave holes in row+page scratch indexes: six live partials,
    // eight reserved slots. They cannot use the direct-output shortcut.
    auto wide=coordinate_fixture(3,8192,{ramp_model()},0,rng);
    const auto split=nse::PreparedMatvec::prepare(wide.packed,wide.rows,wide.cols);
    check(split.matvec(wide.x,&work)==compute_test::dense_oracle(wide),"wide aligned row collection parity");
    check(split.preparation().queries==2&&work.partials==6&&work.collect_reads==6&&
          split.preparation().workspace_bytes==8ull*8193+8ull*2+8ull*8,
          "collection counts live entries while workspace includes index holes");

    // RLE lookup is used only by direct segments. A cursor must therefore
    // skip a leading fallback run and another intervening fallback run.
    auto mixed=coordinate_fixture(64,256,{ramp_model()},0,rng);
    mixed.packed.payload.clear();mixed.packed.pages.clear();
    for(uint32_t page=0;page<4;++page){
        auto* bytes=mixed.plain.data()+uint64_t(page)*4096;
        const bool raw=(page%2)==0;
        if(raw)for(uint32_t i=0;i<4096;++i)bytes[i]=uint8_t(rng());
        mixed.packed.pages.push_back({mixed.packed.payload.size(),raw?4096u:0u,raw?0u:1u,
                                      nse::crc32(bytes,4096),0});
        if(raw)mixed.packed.payload.insert(mixed.packed.payload.end(),bytes,bytes+4096);
    }
    const auto alternated=nse::PreparedMatvec::prepare(mixed.packed,mixed.rows,mixed.cols);
    check(alternated.matvec(mixed.x,&work)==compute_test::dense_oracle(mixed),
          "RLE cursor skips leading and intervening fallback runs");
    check(alternated.preparation().direct_pages==2&&alternated.preparation().fallback_pages==2&&
          alternated.preparation().queries==1&&alternated.preparation().query_runs==4&&
          alternated.preparation().query_index_bytes==64&&work.partials==64&&!work.collect_reads&&
          work.decoded_bytes==8192&&work.fallback_macs==8192&&work.coefficient_macs==8,
          "alternating direct/fallback RLE exact counts");
    std::cout<<"query indexes: profitable RLE, flat fallback, direct output and split-row collection PASS\n";
}
}

int main(){
    try{
        compiler_tests();matvec_tests();ownership_and_rejection_tests();reuse_counts();
        query_index_and_collection_counts();
        std::cout<<"direct compute PASS\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
